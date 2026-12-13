"""
Cosmic Engine Frontier Lab — BBN Bayesian Arena & Nuclear MC Covariance (`src/bbn_arena.py`)
=============================================================================================
Zero-external-dependency Bayesian inference, Model Evidence (ln Z via Laplace + Student-t
Importance Sampling), Affine-Invariant Stretch-Move MCMC, 63-reaction correlated nuclear
MC covariance estimation (PRIMAT & NACRE-II), and Cycle 5/6 Cross-Horizon Bridges.

All physical grids and MC draws are computed strictly from our compiled C99 BBN solver (`src/bbn.py`).
"""

from __future__ import annotations

import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import src.bbn as bbn

ROOT_DIR = Path(__file__).resolve().parents[1]
SCORECARD_06_PATH = ROOT_DIR / "results" / "exp06_inflation_quantum_to_cosmos" / "scorecard.json"


# =========================== PURE-PYTHON MATH & MATRIX HELPERS ===========================

def _cholesky(A: list[list[float]]) -> list[list[float]]:
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = A[i][i] - s
                if val <= 0.0:
                    val = 1e-18
                L[i][j] = math.sqrt(val)
            else:
                L[i][j] = (A[i][j] - s) / max(1e-18, L[j][j])
    return L


def _inv_spd(A: list[list[float]]) -> tuple[list[list[float]], float]:
    """Invert symmetric positive definite matrix A via Gauss-Jordan; returns (A_inv, log_det)."""
    n = len(A)
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
    log_det = 0.0
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-30:
            diag = 1e-30
            M[col][col] = diag
        log_det += math.log(abs(diag))
        inv = 1.0 / diag
        for j in range(2 * n):
            M[col][j] *= inv
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                fac = M[r][col]
                for j in range(2 * n):
                    M[r][j] -= fac * M[col][j]
    A_inv = [row[n:] for row in M]
    return A_inv, log_det


def _solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-24:
            diag = 1e-24 if diag >= 0 else -1e-24
        inv = 1.0 / diag
        for j in range(col, n + 1):
            M[col][j] *= inv
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    f = pos - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def summary_stats(vals: list[float]) -> dict:
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(max(0.0, sum((v - m) ** 2 for v in vals) / max(1, n - 1)))
    return {
        "mean": round(m, 7),
        "std": round(sd, 7),
        "median": round(quantile(vals, 0.5), 7),
        "q16": round(quantile(vals, 0.15865), 7),
        "q84": round(quantile(vals, 0.84135), 7),
        "q025": round(quantile(vals, 0.02275), 7),
        "q975": round(quantile(vals, 0.97725), 7),
    }


def _logsumexp(xs: list[float]) -> float:
    mx = max(xs)
    return mx + math.log(sum(math.exp(x - mx) for x in xs))


# =========================== CUBIC SPLINE & BICUBIC SURFACES ===========================

def _cubic_catmull_1d(vals: list[float], u: float) -> float:
    """Evaluate 1D uniform-grid values at normalized coordinate u in [0, n-1] with Catmull-Rom cubic."""
    n = len(vals)
    if u <= 0.0:
        return vals[0]
    if u >= n - 1:
        return vals[-1]
    i = min(n - 2, max(0, int(math.floor(u))))
    t = u - i
    p0 = vals[i - 1] if i > 0 else (2.0 * vals[0] - vals[1])
    p1 = vals[i]
    p2 = vals[i + 1]
    p3 = vals[i + 2] if (i + 2) < n else (2.0 * vals[-1] - vals[-2])
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


class GridSurface1D:
    def __init__(self, xs: list[float], fields: dict[str, list[float]]):
        self.xs = xs
        self.fields = fields
        self.dx = xs[1] - xs[0]
        self.n = len(xs)

    def eval(self, x: float) -> dict[str, float]:
        u = (x - self.xs[0]) / self.dx
        return {k: _cubic_catmull_1d(v, u) for k, v in self.fields.items()}


class GridSurface2D:
    def __init__(self, xs: list[float], ys: list[float], fields: dict[str, list[list[float]]]):
        self.xs = xs
        self.ys = ys
        self.fields = fields
        self.dx = xs[1] - xs[0]
        self.dy = ys[1] - ys[0]
        self.nx = len(xs)
        self.ny = len(ys)

    def eval(self, x: float, y: float) -> dict[str, float]:
        ux = (x - self.xs[0]) / self.dx
        uy = (y - self.ys[0]) / self.dy
        j = min(self.ny - 2, max(0, int(math.floor(uy))))
        t_y = max(0.0, min(1.0, uy - j))
        t2 = t_y * t_y
        t3 = t2 * t_y

        j_idx = [max(0, j - 1), j, min(self.ny - 1, j + 1), min(self.ny - 1, j + 2)]
        res = {}
        for k, mat in self.fields.items():
            c0 = _cubic_catmull_1d(mat[j_idx[0]], ux)
            c1 = _cubic_catmull_1d(mat[j_idx[1]], ux)
            c2 = _cubic_catmull_1d(mat[j_idx[2]], ux)
            c3 = _cubic_catmull_1d(mat[j_idx[3]], ux)
            if j == 0:
                c0 = 2.0 * c1 - c2
            if j == self.ny - 2:
                c3 = 2.0 * c2 - c1
            res[k] = 0.5 * (
                (2.0 * c1)
                + (-c0 + c2) * t_y
                + (2.0 * c0 - 5.0 * c1 + 4.0 * c2 - c3) * t2
                + (-c0 + 3.0 * c1 - 3.0 * c2 + c3) * t3
            )
        return res


# =========================== NUCLEAR COVARIANCE VIA 200 C99 MC DRAWS ===========================

def _eval_mc_worker(args):
    idx, omegabh2, compilation, seed = args
    rng = random.Random(seed + idx * 7919)
    q = [rng.gauss(0.0, 1.0) for _ in range(63)]
    res = bbn.solve_bbn(omegabh2=omegabh2, DeltaNeff=0.0, compilation=compilation, full_net=True, q_nuis=q)
    return {
        "Yp_CMB": res.Yp_CMB,
        "Yp_BBN": res.Yp_BBN,
        "DH_1e5": res.DH * 1e5,
        "He3H_1e5": res.He3H * 1e5,
        "Li7H_1e10": res.Li7H * 1e10,
    }


def compute_nuclear_mc_ensemble(
    compilation: str = "NACRE-II",
    omegabh2: float = 0.0224,
    n_draws: int = 200,
    seed: int = 202607,
) -> dict:
    """
    Run `n_draws` correlated 63-reaction Monte Carlo realizations in the C99 BBN engine
    (varying all 63 reactions simultaneously by Gaussian nuisance draws q_r ~ N(0, 1)).
    """
    nom = bbn.solve_bbn(omegabh2=omegabh2, DeltaNeff=0.0, compilation=compilation, full_net=True)
    nom_d = {
        "Yp_CMB": nom.Yp_CMB,
        "Yp_BBN": nom.Yp_BBN,
        "DH_1e5": nom.DH * 1e5,
        "He3H_1e5": nom.He3H * 1e5,
        "Li7H_1e10": nom.Li7H * 1e10,
    }
    tasks = [(i, omegabh2, compilation, seed) for i in range(n_draws)]
    n_workers = min(2, os.cpu_count() or 1)
    if n_workers > 1 and n_draws >= 20:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            draws = list(ex.map(_eval_mc_worker, tasks, chunksize=max(1, n_draws // 8)))
    else:
        draws = [_eval_mc_worker(t) for t in tasks]

    keys = ["Yp_CMB", "Yp_BBN", "DH_1e5", "He3H_1e5", "Li7H_1e10"]
    means = {k: sum(d[k] for d in draws) / n_draws for k in keys}
    stds = {
        k: math.sqrt(sum((d[k] - means[k]) ** 2 for d in draws) / max(1, n_draws - 1))
        for k in keys
    }
    # Shift deltas relative to nominal rate evaluation for exact MC mixture likelihood
    deltas = [{k: d[k] - nom_d[k] for k in ("Yp_CMB", "DH_1e5", "Li7H_1e10")} for d in draws]

    # Pearson correlations between Yp_CMB, DH_1e5, Li7H_1e10
    def _corr(ka: str, kb: str) -> float:
        ca = stds[ka]
        cb = stds[kb]
        if ca <= 0 or cb <= 0:
            return 0.0
        cov = sum((d[ka] - means[ka]) * (d[kb] - means[kb]) for d in draws) / max(1, n_draws - 1)
        return cov / (ca * cb)

    # Also compute neutron lifetime uncertainty propagation for SBBN_Standard vs Beam
    r_plus = bbn.solve_bbn(omegabh2=omegabh2, DeltaNeff=0.0, tau_n=878.4 + 1.0, compilation=compilation, full_net=True)
    r_minus = bbn.solve_bbn(omegabh2=omegabh2, DeltaNeff=0.0, tau_n=878.4 - 1.0, compilation=compilation, full_net=True)
    dYp_dtau = 0.5 * (r_plus.Yp_CMB - r_minus.Yp_CMB)
    dDH_dtau = 0.5 * (r_plus.DH * 1e5 - r_minus.DH * 1e5)

    return {
        "compilation": compilation,
        "omegabh2_ref": omegabh2,
        "n_draws": n_draws,
        "nominal": nom_d,
        "mc_mean": means,
        "mc_std": stds,
        "corr_Yp_DH": _corr("Yp_CMB", "DH_1e5"),
        "corr_Yp_Li7": _corr("Yp_CMB", "Li7H_1e10"),
        "corr_DH_Li7": _corr("DH_1e5", "Li7H_1e10"),
        "dYp_dtau_per_s": dYp_dtau,
        "dDH1e5_dtau_per_s": dDH_dtau,
        "draws": draws,
        "deltas": deltas,
    }


# =========================== GRID BUILDER (C99 ODE) ===========================

def _grid_worker_batch(tasks):
    out = []
    for kw in tasks:
        r = bbn.solve_bbn(**kw)
        out.append((r.Yp_CMB, r.DH * 1e5, r.Li7H * 1e10, r.Neff, r.Yp_BBN))
    return out


def _eval_grid_parallel(kwargs_list: list[dict]) -> list[tuple[float, float, float, float, float]]:
    n_workers = min(2, os.cpu_count() or 1)
    if n_workers > 1 and len(kwargs_list) >= 24:
        mid = len(kwargs_list) // 2
        with ProcessPoolExecutor(max_workers=2) as ex:
            r0, r1 = ex.map(_grid_worker_batch, [kwargs_list[:mid], kwargs_list[mid:]])
        return r0 + r1
    return _grid_worker_batch(kwargs_list)


def build_model_surfaces(compilation: str = "NACRE-II") -> dict:
    """
    Build high-resolution C99 BBN response surfaces across all Bayesian Arena models
    and verify spline interpolation accuracy directly against exact fresh C99 ODE evaluations.
    """
    obs = bbn.load_observations()
    omb_grid = [0.0170 + 0.0005 * i for i in range(23)]  # 0.0170 .. 0.0280 (23 pts, dx=0.0005)

    # 1. SBBN_Standard (1D: tau_n = 878.4)
    kw_sbbn = [dict(omegabh2=ob, DeltaNeff=0.0, tau_n=878.4, compilation=compilation, full_net=True) for ob in omb_grid]
    vals_sbbn = _eval_grid_parallel(kw_sbbn)
    surf_sbbn = GridSurface1D(omb_grid, {
        "Yp_CMB": [v[0] for v in vals_sbbn],
        "DH_1e5": [v[1] for v in vals_sbbn],
        "Li7H_1e10": [v[2] for v in vals_sbbn],
        "Neff": [v[3] for v in vals_sbbn],
    })

    # 2. BBN_BeamNeutron (1D: tau_n = 887.7 s Yue+2013 Beam)
    kw_beam = [dict(omegabh2=ob, DeltaNeff=0.0, tau_n=887.7, compilation=compilation, full_net=True) for ob in omb_grid]
    vals_beam = _eval_grid_parallel(kw_beam)
    surf_beam = GridSurface1D(omb_grid, {
        "Yp_CMB": [v[0] for v in vals_beam],
        "DH_1e5": [v[1] for v in vals_beam],
        "Li7H_1e10": [v[2] for v in vals_beam],
        "Neff": [v[3] for v in vals_beam],
    })

    # 3. BBN_Neff (2D: omb x DeltaNeff in [-1.0, +1.5])
    omb_2d = [0.0175 + 0.00075 * i for i in range(15)]  # 0.0175 .. 0.0280 (15 pts)
    dN_grid = [-1.00 + 0.125 * j for j in range(21)]    # -1.00 .. +1.50 (21 pts)
    kw_neff = [
        dict(omegabh2=ob, DeltaNeff=dN, tau_n=878.4, compilation=compilation, full_net=True)
        for dN in dN_grid for ob in omb_2d
    ]
    v_neff = _eval_grid_parallel(kw_neff)
    surf_neff = _pack_2d(omb_2d, dN_grid, v_neff)

    # 4. BBN_LeptonAsym (2D: omb x xi_nu in [-0.15, +0.15])
    xi_grid = [-0.15 + 0.015 * j for j in range(21)]    # 21 pts
    kw_xi = [
        dict(omegabh2=ob, DeltaNeff=0.0, xi_nu=xi, tau_n=878.4, compilation=compilation, full_net=True)
        for xi in xi_grid for ob in omb_2d
    ]
    v_xi = _eval_grid_parallel(kw_xi)
    surf_xi = _pack_2d(omb_2d, xi_grid, v_xi)

    # 5. BBN_NonUnitaryNu (2D: omb x alpha_22 in [0.0, 0.04])
    a22_grid = [0.0 + 0.0025 * j for j in range(17)]    # 17 pts
    kw_a22 = [
        dict(omegabh2=ob, DeltaNeff=0.0, alpha_22=a22, tau_n=878.4, compilation=compilation, full_net=True)
        for a22 in a22_grid for ob in omb_2d
    ]
    v_a22 = _eval_grid_parallel(kw_a22)
    surf_a22 = _pack_2d(omb_2d, a22_grid, v_a22)

    # 6. BBN_VaryG (2D: omb x G_ratio in [0.75, 1.25])
    G_grid = [0.75 + 0.03125 * j for j in range(17)]    # 17 pts
    kw_G = [
        dict(omegabh2=ob, DeltaNeff=0.0, G_ratio=G, tau_n=878.4, tau_n_norm=True, compilation=compilation, full_net=True)
        for G in G_grid for ob in omb_2d
    ]
    v_G = _eval_grid_parallel(kw_G)
    surf_G = _pack_2d(omb_2d, G_grid, v_G)

    # Direct accuracy check at mid-cell off-grid test points
    checks = []
    for name, surf, extra in [
        ("SBBN", surf_sbbn, {}),
        ("Neff", surf_neff, {"DeltaNeff": 0.187}),
        ("LeptonAsym", surf_xi, {"xi_nu": 0.037}),
        ("VaryG", surf_G, {"G_ratio": 1.015}),
    ]:
        ob_t = 0.02213
        exact = bbn.solve_bbn(omegabh2=ob_t, compilation=compilation, full_net=True, **extra)
        if isinstance(surf, GridSurface1D):
            pred = surf.eval(ob_t)
        else:
            val_y = list(extra.values())[0]
            pred = surf.eval(ob_t, val_y)
        err_yp = abs(pred["Yp_CMB"] - exact.Yp_CMB) / exact.Yp_CMB
        err_dh = abs(pred["DH_1e5"] - exact.DH * 1e5) / (exact.DH * 1e5)
        checks.append({"surface": name, "rel_err_Yp": err_yp, "rel_err_DH": err_dh})

    return {
        "compilation": compilation,
        "obs": obs,
        "SBBN_Standard": surf_sbbn,
        "BBN_BeamNeutron": surf_beam,
        "BBN_Neff": surf_neff,
        "BBN_LeptonAsym": surf_xi,
        "BBN_NonUnitaryNu": surf_a22,
        "BBN_VaryG": surf_G,
        "interp_checks": checks,
    }


def _pack_2d(xs: list[float], ys: list[float], flat_vals: list[tuple]) -> GridSurface2D:
    nx, ny = len(xs), len(ys)
    keys = ["Yp_CMB", "DH_1e5", "Li7H_1e10", "Neff"]
    fields = {k: [[0.0] * nx for _ in range(ny)] for k in keys}
    for j in range(ny):
        for i in range(nx):
            t = flat_vals[j * nx + i]
            fields["Yp_CMB"][j][i] = t[0]
            fields["DH_1e5"][j][i] = t[1]
            fields["Li7H_1e10"][j][i] = t[2]
            fields["Neff"][j][i] = t[3]
    return GridSurface2D(xs, ys, fields)


# =========================== LIKELIHOOD + PRIOR MODELS ===========================

@dataclass
class BBNModelSpec:
    name: str
    ndim: int
    param_names: list[str]
    bounds: list[tuple[float, float]]
    log_prior_vol: float
    sigma_tau_n: float
    eval_fn: Callable[[list[float]], dict[str, float]]


def build_model_specs(surfaces: dict) -> dict[str, BBNModelSpec]:
    specs = {}
    omb_bounds = (0.018, 0.027)
    specs["SBBN_Standard"] = BBNModelSpec(
        name="SBBN_Standard", ndim=1, param_names=["omega_b_h2"],
        bounds=[omb_bounds], log_prior_vol=-math.log(omb_bounds[1] - omb_bounds[0]),
        sigma_tau_n=0.5,
        eval_fn=lambda th: surfaces["SBBN_Standard"].eval(th[0]),
    )
    specs["BBN_BeamNeutron"] = BBNModelSpec(
        name="BBN_BeamNeutron", ndim=1, param_names=["omega_b_h2"],
        bounds=[omb_bounds], log_prior_vol=-math.log(omb_bounds[1] - omb_bounds[0]),
        sigma_tau_n=2.2,
        eval_fn=lambda th: surfaces["BBN_BeamNeutron"].eval(th[0]),
    )
    for mname, pname, bnds in [
        ("BBN_Neff", "DeltaNeff", (-1.0, 1.5)),
        ("BBN_LeptonAsym", "xi_nu", (-0.15, 0.15)),
        ("BBN_NonUnitaryNu", "alpha_22", (0.0, 0.04)),
        ("BBN_VaryG", "G_ratio", (0.75, 1.25)),
    ]:
        vol = (omb_bounds[1] - omb_bounds[0]) * (bnds[1] - bnds[0])
        sref = surfaces[mname]
        specs[mname] = BBNModelSpec(
            name=mname, ndim=2, param_names=["omega_b_h2", pname],
            bounds=[omb_bounds, bnds], log_prior_vol=-math.log(vol),
            sigma_tau_n=0.5,
            eval_fn=lambda th, s=sref: s.eval(th[0], th[1]),
        )
    return specs


def build_dataset_configs(obs: dict, sc6_path: Path = SCORECARD_06_PATH) -> dict[str, dict]:
    """Assemble the exact suite combinations crossing {LBT26, PDG26, EMPRESS26} x CMB priors."""
    sc6 = json.loads(sc6_path.read_text(encoding="utf-8"))
    spa_lcdm = sc6["part_c"]["suites"]["SPA_BK18+DESI2+Dovekie+CC+RSD"]["LCDM"]["posterior_68"]["omega_b_h2"]
    omb_spa = (float(spa_lcdm["mean"]), float(spa_lcdm["std"]))
    omb_p18 = (obs["cmb_priors"]["Planck18_base"]["omega_b_h2"], obs["cmb_priors"]["Planck18_base"]["sigma"])

    # Joint ACT DR6 + SPT-3G Neff weighted mean
    a = obs["cmb_priors"]["ACT_DR6_Neff"]
    s = obs["cmb_priors"]["SPT3G_Neff"]
    wa, ws = 1.0 / (a["Neff_sigma"] ** 2), 1.0 / (s["Neff_sigma"] ** 2)
    neff_actspt_mean = (a["Neff"] * wa + s["Neff"] * ws) / (wa + ws)
    neff_actspt_sig = math.sqrt(1.0 / (wa + ws))

    dh_mean = obs["dh_summaries"]["PDG_2026_reported"]["DH_1e5"]
    dh_sig = obs["dh_summaries"]["PDG_2026_reported"]["sigma_1e5"]

    configs = {}
    he_map = {
        "LBT26": (obs["helium4_Yp_CMB"]["LBT_2026"]["Yp"], obs["helium4_Yp_CMB"]["LBT_2026"]["sigma"]),
        "PDG26": (obs["helium4_Yp_CMB"]["PDG_2026"]["Yp"], obs["helium4_Yp_CMB"]["PDG_2026"]["sigma"]),
        "EMPRESS26": (obs["helium4_Yp_CMB"]["EMPRESS_XV_2026"]["Yp"], obs["helium4_Yp_CMB"]["EMPRESS_XV_2026"]["sigma"]),
    }
    cmb_map = {
        "BBN_only": (None, None),
        "BBN+Planck18": (omb_p18, None),
        "BBN+SPA_DESI2": (omb_spa, None),
        "BBN+SPA+ACTSPT": (omb_spa, (neff_actspt_mean, neff_actspt_sig)),
    }
    for h_key, (yp_m, yp_s) in he_map.items():
        for c_key, (omb_p, neff_p) in cmb_map.items():
            cname = f"{c_key}[{h_key}]"
            configs[cname] = {
                "name": cname,
                "he_survey": h_key,
                "cmb_prior": c_key,
                "yp_obs": yp_m,
                "yp_sig": yp_s,
                "dh_obs": dh_mean,
                "dh_sig": dh_sig,
                "omb_prior": omb_p,
                "neff_prior": neff_p,
            }
    return configs


def make_log_posterior(
    model: BBNModelSpec,
    data: dict,
    mc_cov: Optional[dict],
    marginalize_mc_exact: bool = False,
) -> Callable[[list[float]], tuple[float, float]]:
    """
    Return log_post(theta) -> (log_post, chi2) with consistent Gaussian likelihood + normalization.
    Supports:
      - mc_cov=None -> Fixed nuclear rates (plus neutron lifetime uncertainty!)
      - mc_cov={...}, marginalize_mc_exact=False -> Gaussian 2x2 nuclear+obs covariance + tau_n var
      - mc_cov={...}, marginalize_mc_exact=True -> Exact Bayesian sum over 200 correlated C99 MC draws
    """
    bnds = model.bounds
    lpv = model.log_prior_vol
    yp_o, yp_s = data["yp_obs"], data["yp_sig"]
    dh_o, dh_s = data["dh_obs"], data["dh_sig"]
    omb_p = data["omb_prior"]
    neff_p = data["neff_prior"]

    # Precompute 2x2 inverse covariance for fixed-rate or Gaussian-MC mode
    tau_var_yp = (mc_cov["dYp_dtau_per_s"] * model.sigma_tau_n) ** 2 if mc_cov else 0.0
    tau_var_dh = (mc_cov["dDH1e5_dtau_per_s"] * model.sigma_tau_n) ** 2 if mc_cov else 0.0
    tau_cov_yd = (mc_cov["dYp_dtau_per_s"] * mc_cov["dDH1e5_dtau_per_s"] * (model.sigma_tau_n ** 2)) if mc_cov else 0.0

    if mc_cov is not None and not marginalize_mc_exact:
        sy_n = mc_cov["mc_std"]["Yp_CMB"]
        sd_n = mc_cov["mc_std"]["DH_1e5"]
        rho = mc_cov["corr_Yp_DH"]
        c00 = yp_s ** 2 + sy_n ** 2 + tau_var_yp
        c11 = dh_s ** 2 + sd_n ** 2 + tau_var_dh
        c01 = rho * sy_n * sd_n + tau_cov_yd
    else:
        c00 = yp_s ** 2 + tau_var_yp
        c11 = dh_s ** 2 + tau_var_dh
        c01 = tau_cov_yd

    det = c00 * c11 - c01 * c01
    inv00 = c11 / det
    inv11 = c00 / det
    inv01 = -c01 / det
    log_norm_2d = -math.log(2.0 * math.pi) - 0.5 * math.log(det)

    log_norm_extra = 0.0
    if omb_p is not None:
        log_norm_extra += -0.5 * math.log(2.0 * math.pi * (omb_p[1] ** 2))
    if neff_p is not None:
        log_norm_extra += -0.5 * math.log(2.0 * math.pi * (neff_p[1] ** 2))

    mc_deltas = mc_cov["deltas"] if (mc_cov is not None and marginalize_mc_exact) else None

    def log_post(theta: list[float]) -> tuple[float, float]:
        for k, (lo, hi) in enumerate(bnds):
            if theta[k] < lo or theta[k] > hi:
                return (-1e30, 1e30)
        pred = model.eval_fn(theta)
        chi2_extra = 0.0
        if omb_p is not None:
            chi2_extra += ((theta[0] - omb_p[0]) / omb_p[1]) ** 2
        if neff_p is not None:
            chi2_extra += ((pred["Neff"] - neff_p[0]) / neff_p[1]) ** 2

        if mc_deltas is None:
            dy = pred["Yp_CMB"] - yp_o
            dd = pred["DH_1e5"] - dh_o
            chi2_bbn = dy * dy * inv00 + 2.0 * dy * dd * inv01 + dd * dd * inv11
            chi2 = chi2_bbn + chi2_extra
            logL = log_norm_2d + log_norm_extra - 0.5 * chi2
            return (lpv + logL, chi2)
        else:
            # Exact Bayesian mixture averaging over correlated MC rate realizations
            lterms = []
            yp_base = pred["Yp_CMB"]
            dh_base = pred["DH_1e5"]
            for dl in mc_deltas:
                dy = (yp_base + dl["Yp_CMB"]) - yp_o
                dd = (dh_base + dl["DH_1e5"]) - dh_o
                c2 = dy * dy * inv00 + 2.0 * dy * dd * inv01 + dd * dd * inv11
                lterms.append(-0.5 * c2)
            logL_bbn = log_norm_2d + (_logsumexp(lterms) - math.log(len(lterms)))
            logL = logL_bbn + log_norm_extra - 0.5 * chi2_extra
            chi2_eq = -2.0 * (logL - log_norm_2d - log_norm_extra)
            return (lpv + logL, chi2_eq)

    return log_post


# =========================== OPTIMIZER + MCMC + STUDENT-T EVIDENCE ===========================

def _optimize_map(model: BBNModelSpec, log_post_fn: Callable) -> tuple[list[float], float, float]:
    """Grid search + Pattern-Search / Nelder-Mead polish to locate exact global MAP."""
    bnds = model.bounds
    ndim = model.ndim
    if ndim == 1:
        lo, hi = bnds[0]
        grid_x = [lo + (hi - lo) * i / 48.0 for i in range(49)]
        best = max(((log_post_fn([x]), x) for x in grid_x), key=lambda t: t[0][0])
        cx = best[1]
        step = (hi - lo) / 48.0
        for _ in range(28):
            cands = [cx - step, cx, cx + step]
            best_c = max(((log_post_fn([x]), x) for x in cands), key=lambda t: t[0][0])
            cx = best_c[1]
            step *= 0.65
        lp, c2 = log_post_fn([cx])
        return [cx], lp, c2

    # 2D global coarse grid -> coordinate refinement
    x0, x1 = bnds[0]
    y0, y1 = bnds[1]
    bx, by, blp = x0, y0, -1e30
    for i in range(25):
        xv = x0 + (x1 - x0) * i / 24.0
        for j in range(25):
            yv = y0 + (y1 - y0) * j / 24.0
            lp, _ = log_post_fn([xv, yv])
            if lp > blp:
                blp, bx, by = lp, xv, yv
    sx, sy = (x1 - x0) / 20.0, (y1 - y0) / 20.0
    for _ in range(30):
        improved = False
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)]:
            tx, ty = bx + dx * sx, by + dy * sy
            lp, _ = log_post_fn([tx, ty])
            if lp > blp:
                blp, bx, by = lp, tx, ty
                improved = True
        if not improved:
            sx *= 0.62
            sy *= 0.62
    lp, c2 = log_post_fn([bx, by])
    return [bx, by], lp, c2


def run_mcmc_and_evidence(
    model: BBNModelSpec,
    data: dict,
    mc_cov: Optional[dict],
    marginalize_mc_exact: bool = False,
    n_walkers: int = 24,
    n_burn: int = 120,
    n_steps: int = 220,
    n_is: int = 3500,
    seed: int = 42,
) -> dict:
    """
    Run affine-invariant Goodman-Weare stretch-move MCMC + Laplace & Multivariate Student-t
    Importance Sampling to obtain exact posteriors and unbiased Bayesian Evidence ln Z.
    """
    log_post = make_log_posterior(model, data, mc_cov, marginalize_mc_exact=marginalize_mc_exact)
    x_map, lp_map, chi2_min = _optimize_map(model, log_post)
    ndim = model.ndim
    rng = random.Random(seed)

    # Initialize walkers in a tight cloud around MAP
    walkers = []
    w_lps = []
    for _ in range(n_walkers):
        pt = []
        for d in range(ndim):
            lo, hi = model.bounds[d]
            span = hi - lo
            v = min(hi - 1e-6 * span, max(lo + 1e-6 * span, x_map[d] + rng.gauss(0.0, 0.02 * span)))
            pt.append(v)
        walkers.append(pt)
        w_lps.append(log_post(pt)[0])

    # Goodman-Weare stretch move
    a_par = 2.0
    chain = []
    acc_cnt = 0
    tot_cnt = 0
    half = n_walkers // 2

    for st in range(n_burn + n_steps):
        for group_idx in (0, 1):
            a_slice = range(0, half) if group_idx == 0 else range(half, n_walkers)
            b_list = walkers[half:] if group_idx == 0 else walkers[:half]
            for i in a_slice:
                partner = b_list[rng.randrange(len(b_list))]
                u = rng.random()
                z = ((a_par - 1.0) * u + 1.0) ** 2 / a_par
                prop = [partner[d] + z * (walkers[i][d] - partner[d]) for d in range(ndim)]
                lp_p, _ = log_post(prop)
                tot_cnt += 1
                if lp_p > -1e25:
                    log_acc = (ndim - 1) * math.log(z) + lp_p - w_lps[i]
                    if log_acc >= 0.0 or math.log(max(1e-300, rng.random())) < log_acc:
                        walkers[i] = prop
                        w_lps[i] = lp_p
                        acc_cnt += 1
        if st >= n_burn:
            for w in walkers:
                chain.append(w[:])

    # Posterior summary & covariance
    means = [sum(s[d] for s in chain) / len(chain) for d in range(ndim)]
    cov = [[0.0] * ndim for _ in range(ndim)]
    for s in chain:
        for i in range(ndim):
            for j in range(ndim):
                cov[i][j] += (s[i] - means[i]) * (s[j] - means[j])
    for i in range(ndim):
        for j in range(ndim):
            cov[i][j] /= max(1, len(chain) - 1)
        cov[i][i] += 1e-18

    cov_inv, log_det_cov = _inv_spd(cov)
    L_cov = _cholesky(cov)
    # Slightly inflate scale for heavy-tailed Student-t (df=5) IS coverage
    nu_t = 5.0
    scale_fac = 1.15
    L_is = [[L_cov[i][j] * scale_fac for j in range(ndim)] for i in range(ndim)]
    cov_is_inv = [[cov_inv[i][j] / (scale_fac * scale_fac) for j in range(ndim)] for i in range(ndim)]
    log_det_is = log_det_cov + 2.0 * ndim * math.log(scale_fac)

    # Multivariate Student-t log density constant
    log_c_t = (
        math.lgamma(0.5 * (nu_t + ndim))
        - math.lgamma(0.5 * nu_t)
        - 0.5 * ndim * math.log(nu_t * math.pi)
        - 0.5 * log_det_is
    )

    log_ws = []
    chi2_gamma = 0.0
    for _ in range(n_is):
        # Sample g ~ chi2(nu_t) using exact sum of nu_t=5 squared normals
        g = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(int(nu_t)))
        t_scale = math.sqrt(nu_t / max(1e-12, g))
        z_vec = [rng.gauss(0.0, 1.0) for _ in range(ndim)]
        delta = [t_scale * sum(L_is[i][j] * z_vec[j] for j in range(i + 1)) for i in range(ndim)]
        th = [means[i] + delta[i] for i in range(ndim)]
        lp_th, _ = log_post(th)
        if lp_th <= -1e25:
            continue
        quad = sum(delta[i] * cov_is_inv[i][j] * delta[j] for i in range(ndim) for j in range(ndim))
        log_q = log_c_t - 0.5 * (nu_t + ndim) * math.log(1.0 + quad / nu_t)
        log_ws.append(lp_th - log_q)

    if not log_ws:
        logZ = lp_map + 0.5 * ndim * math.log(2.0 * math.pi) + 0.5 * log_det_cov
        logZ_err = 0.5
        ess = 1.0
    else:
        logZ = _logsumexp(log_ws) - math.log(n_is)
        # Compute ESS & Monte Carlo std error of logZ cleanly in shifted weights
        mx = max(log_ws)
        ws = [math.exp(w - mx) for w in log_ws]
        w_sum = sum(ws)
        w2_sum = sum(w * w for w in ws)
        ess = (w_sum * w_sum) / max(1e-300, w2_sum)
        # Note zeros from out-of-bounds samples included in total denominator n_is:
        mean_w = w_sum / n_is
        var_w = (sum((w - mean_w) ** 2 for w in ws) + (n_is - len(ws)) * (mean_w ** 2)) / max(1, n_is - 1)
        rel_se = math.sqrt(var_w / n_is) / max(1e-300, mean_w)
        logZ_err = min(1.0, rel_se)

    laplace_logZ = lp_map + 0.5 * ndim * math.log(2.0 * math.pi) + 0.5 * log_det_cov

    # Posterior derived observables
    deriv_Yp, deriv_DH, deriv_Neff = [], [], []
    stride = max(1, len(chain) // 600)
    chain_sub = chain[::stride]
    for s in chain_sub:
        p = model.eval_fn(s)
        deriv_Yp.append(p["Yp_CMB"])
        deriv_DH.append(p["DH_1e5"])
        deriv_Neff.append(p["Neff"])

    post = {model.param_names[d]: summary_stats([s[d] for s in chain]) for d in range(ndim)}
    map_dict = {model.param_names[d]: round(x_map[d], 7) for d in range(ndim)}
    map_obs = model.eval_fn(x_map)

    return {
        "model": model.name,
        "dataset": data["name"],
        "ndim": ndim,
        "logZ": round(logZ, 4),
        "logZ_err": round(logZ_err, 4),
        "laplace_logZ": round(laplace_logZ, 4),
        "IS_ESS": round(ess, 1),
        "chi2_min": round(chi2_min, 4),
        "acceptance": round(acc_cnt / max(1, tot_cnt), 3),
        "best_fit": map_dict,
        "best_fit_obs": {k: round(v, 7) for k, v in map_obs.items()},
        "posterior_68": post,
        "derived_68": {
            "Yp_CMB": summary_stats(deriv_Yp),
            "DH_1e5": summary_stats(deriv_DH),
            "Neff": summary_stats(deriv_Neff),
        },
        "chain_plot": chain_sub,
        "derived_Neff_plot": deriv_Neff,
    }


# =========================== CYCLE 5 & 6 CROSS-HORIZON BRIDGES ===========================

def evaluate_cross_horizon_bridges(obs: dict, compilation: str = "NACRE-II") -> dict:
    """
    Link Phase 6 (Inflation + CMB + BAO) directly into Phase 7 (Ab-initio BBN yields):
      1. PGW DeltaNeff ceiling & surviving spectral-tilt reheating bounds mapped onto (Yp, D/H).
      2. Shift in baryon density omega_b h^2 from LCDM -> SR_Best_1p -> w0waCDM -> Planck18.
    """
    sc6 = json.loads(SCORECARD_06_PATH.read_text(encoding="utf-8"))
    spa = sc6["part_c"]["suites"]["SPA_BK18+DESI2+Dovekie+CC+RSD"]
    omb_lcdm = float(spa["LCDM"]["posterior_68"]["omega_b_h2"]["mean"])
    sig_lcdm = float(spa["LCDM"]["posterior_68"]["omega_b_h2"]["std"])

    # 1. Cosmic models' omega_b_h2 shifts evaluated directly in C99 BBN
    cosmo_models = {}
    for mkey in ("LCDM", "SR_Best_1p", "SR_Best_0p", "w0waCDM", "DS_Noon_Thawing"):
        p68 = spa[mkey]["posterior_68"]["omega_b_h2"]
        ob_m = float(p68["mean"])
        ob_s = float(p68["std"])
        r = bbn.solve_bbn(omegabh2=ob_m, DeltaNeff=0.0, compilation=compilation, full_net=True)
        r_hi = bbn.solve_bbn(omegabh2=ob_m + ob_s, DeltaNeff=0.0, compilation=compilation, full_net=True)
        cosmo_models[mkey] = {
            "omega_b_h2": ob_m,
            "omega_b_h2_std": ob_s,
            "Yp_CMB": round(r.Yp_CMB, 6),
            "DH_1e5": round(r.DH * 1e5, 5),
            "Li7H_1e10": round(r.Li7H * 1e10, 5),
            "sigma_Yp_from_omb": round(abs(r_hi.Yp_CMB - r.Yp_CMB), 6),
            "sigma_DH_from_omb": round(abs(r_hi.DH * 1e5 - r.DH * 1e5), 5),
        }

    # Add Planck18 baseline & Cycle 5 PGW-BBN ceiling (DeltaNeff <= 0.17 / 0.25)
    ob_p18 = obs["cmb_priors"]["Planck18_base"]["omega_b_h2"]
    r_p18 = bbn.solve_bbn(omegabh2=ob_p18, DeltaNeff=0.0, compilation=compilation, full_net=True)
    cosmo_models["Planck18_base"] = {
        "omega_b_h2": ob_p18,
        "omega_b_h2_std": obs["cmb_priors"]["Planck18_base"]["sigma"],
        "Yp_CMB": round(r_p18.Yp_CMB, 6),
        "DH_1e5": round(r_p18.DH * 1e5, 5),
        "Li7H_1e10": round(r_p18.Li7H * 1e10, 5),
    }

    # 2. Cycle 5/6 Primordial Gravitational Wave (PGW) DeltaNeff trajectory impact at omb_lcdm
    pgw_dN_grid = [0.0, 0.01, 0.05, 0.10, 0.17, 0.28, 0.40]
    pgw_curve = []
    for dN in pgw_dN_grid:
        r = bbn.solve_bbn(omegabh2=omb_lcdm, DeltaNeff=dN, compilation=compilation, full_net=True)
        pgw_curve.append({
            "DeltaNeff_PGW": dN,
            "Neff": round(r.Neff, 5),
            "Yp_CMB": round(r.Yp_CMB, 6),
            "DH_1e5": round(r.DH * 1e5, 5),
            "Li7H_1e10": round(r.Li7H * 1e10, 5),
            "delta_Yp": round(r.Yp_CMB - cosmo_models["LCDM"]["Yp_CMB"], 6),
            "delta_DH_1e5": round(r.DH * 1e5 - cosmo_models["LCDM"]["DH_1e5"], 5),
        })

    d2 = sc6["part_d"]["D2_reheating_pincer"]["models"]
    pgw_bounds = {
        k: {
            "pgw_bbn_max_n_s": v["pgw_bbn_max_n_s"],
            "pgw_bbn_min_n_s": v["pgw_bbn_min_n_s"],
            "frac_grid_surviving": v["frac_grid_surviving"],
        }
        for k, v in d2.items()
    }

    return {
        "cosmo_omega_b_models": cosmo_models,
        "pgw_delta_neff_bbn_curve": pgw_curve,
        "phase6_pgw_reheating_bounds": pgw_bounds,
        "LCDM_sigma_omb": sig_lcdm,
    }
