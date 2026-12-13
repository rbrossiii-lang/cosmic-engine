"""
Experiment 06 (Cycle 5 / Phase 6): Quantum Seeds of Creation — Cosmic Inflation & the Micro-to-Macro Bridge.

Compounds Phases 1-5 of `cosmic-engine` by uniting public CMB/B-mode/BAO archives
(Planck 2018, ACT DR6, SPT-3G D1, BICEP/Keck BK18, DESI DR2) with our Horizon I
dark-energy & structure-growth pipelines across four comprehensive modules:

  Part A — Cosmological Inflation Arena & Running Spectral Index:
    Exact Klein-Gordon + 2nd-order horizon-flow Gauss-Legendre Bayesian Evidence (ln Z)
    for 16 benchmark inflation models across all 9 empirical (n_s, r) dataset suites,
    plus running spectral index alpha_s tests on Planck-LB / P-ACT / P-ACT-LB.

  Part B — Autonomous Symbolic Inflaton Potential Discovery & Quantum-to-Galaxy Bridge:
    Screens 150 autonomous symbolic V(phi) expressions (103 0p + 47 1p), computes full
    Bayesian Evidence for the top frontier candidates, verifies Bunch-Davies quantum
    mode evolution via exact Mukhanov-Sasaki ODEs, and maps (logA, n_s, alpha_s) into
    S8 & RSD f*sigma8(z) predictions via Poisson-calibrated linear growth.

  Part C — Cross-Horizon Dark-Energy <-> Inflation Synthesis:
    Tests whether Cycle 4 late-time dynamical dark energy (w0waCDM, SR_Best_0p,
    SR_Best_1p, DS_Noon_Thawing) resolves the SPA+BK+DESI vs Starobinsky R^2 tension
    under exact Early-CMB likelihoods + DESI DR2 + Dovekie/Pantheon+/Union3 + CC + RSD.

  Part D — 4-Pronged Adversarial Red-Team Battery:
    D1: tau_reio optical-depth ridge & prior-replacement tests.
    D2: (w_re, T_re) reheating grid bounded by BBN (T_re >= 4 MeV) + PGW Delta N_eff < 0.30.
    D3: Leave-One-CMB-Experiment-Out jackknife across Planck, ACT, SPT, +DESI, +LB.
    D4: 200 synthetic Starobinsky null injections & Look-Elsewhere calibration for 150 symbolic laws.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import chi2 as chi2_dist, norm

from src.cosmology import E_flat_general, OMEGA_R_H2
from src.datasets import (
    load_cosmic_chronometers,
    load_des_sn5yr,
    load_desi_dr2_bao,
    load_growth_rsd,
    load_pantheon_plus,
    load_union3,
)
from src.growth import PLANCK18_LOGA, chi2_growth_rsd, compute_uncoupled_growth
from src.inflation import (
    MODEL_REGISTRY,
    PotentialSpec,
    build_symbolic_inflaton_library,
    compute_ms_spectrum_and_tilts,
    solve_inflation_observables,
    solve_mukhanov_sasaki_mode,
    solve_reheating_from_w_tre,
)
from src.inflation_arena import (
    INFLATION_BENCHMARK_MODELS,
    EarlyCMBJointLikelihood,
    InflationArchive,
    InflationModelConfig,
    precompute_inflation_surface,
    run_early_cmb_bayesian,
    score_surface_on_dataset,
)

ROOT = Path(".")
OUT_DIR = ROOT / "results" / "exp06_inflation_quantum_to_cosmos"
CACHE_DIR = OUT_DIR / "cache"

_WORKER_ARCHIVE: InflationArchive | None = None
_WORKER_SYM_LIB: list[tuple[PotentialSpec, list[tuple[float, float]], int]] | None = None


def _get_worker_archive() -> InflationArchive:
    global _WORKER_ARCHIVE
    if _WORKER_ARCHIVE is None:
        _WORKER_ARCHIVE = InflationArchive(ROOT)
    return _WORKER_ARCHIVE


def _get_worker_sym_lib() -> list[tuple[PotentialSpec, list[tuple[float, float]], int]]:
    global _WORKER_SYM_LIB
    if _WORKER_SYM_LIB is None:
        _WORKER_SYM_LIB = build_symbolic_inflaton_library()
    return _WORKER_SYM_LIB


def _json_clean(obj):
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_clean(data), f, indent=2)


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 240,
            "savefig.dpi": 240,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
        }
    )


# =============================================================================
# Worker Functions (Top-Level Picklable)
# =============================================================================

def _worker_part_a_surface(args: tuple[str, int, int]) -> tuple[str, dict]:
    model_id, n_q_sh, n_q_n = args
    cfg = next(c for c in INFLATION_BENCHMARK_MODELS if c.model_id == model_id)
    surf = precompute_inflation_surface(cfg, n_quad_shape=n_q_sh, n_quad_nstar=n_q_n)
    return model_id, surf


def _worker_sym_screen(args: tuple[int, bool, bool]) -> dict:
    idx, quick, fresh = args
    sub_dir = CACHE_DIR / ("sym_screen_quick" if quick else "sym_screen_full")
    item_cache = sub_dir / f"sym_{idx:03d}.json"
    if not fresh and item_cache.exists():
        return json.loads(item_cache.read_text())

    lib = _get_worker_sym_lib()
    arch = _get_worker_archive()
    spec, bounds, n_shape = lib[idx]

    target_main = "SPA_BK18_DESI2"
    target_ref = "Planck18_BK18_r002_conv"

    def eval_pt(phys_p: np.ndarray, n_st: float) -> tuple[float, float, object | None]:
        obs = solve_inflation_observables(spec, phys_p, n_star=float(n_st), compute_running=False)
        if not obs.is_valid:
            return -1e9, -1e9, None
        ll_spa = float(arch.eval_logL_ns_r(target_main, obs.n_s, obs.r_005))
        ll_p18 = float(arch.eval_logL_ns_r(target_ref, obs.n_s, obs.r_005))
        return ll_spa, ll_p18, obs

    best_ll = -1e9
    best_obs = None
    best_p0 = np.nan
    best_nstar = 55.0

    if n_shape == 0:
        n_grid = np.array([50.0, 55.0, 60.0]) if quick else np.linspace(50.0, 60.0, 6)
        for nst in n_grid:
            ll, _, obs = eval_pt(np.array([]), float(nst))
            if ll > best_ll and obs is not None:
                best_ll, best_obs, best_nstar = ll, obs, float(nst)
        if not quick and best_obs is not None:
            def neg_ll_n(nst_val: float) -> float:
                ll0, _, _ = eval_pt(np.array([]), float(nst_val))
                return -ll0
            res = minimize_scalar(neg_ll_n, bounds=(50.0, 60.0), method="bounded", options={"xatol": 0.12, "maxiter": 9})
            if -res.fun > best_ll:
                ll_opt, _, obs_opt = eval_pt(np.array([]), float(res.x))
                if obs_opt is not None:
                    best_ll, best_obs, best_nstar = ll_opt, obs_opt, float(res.x)
    else:
        lo0, hi0 = float(bounds[0][0]), float(bounds[0][1])
        # Choose linear or log grid depending on positivity and dynamic range
        if lo0 > 0.0 and hi0 / lo0 > 8.0:
            p_cand = np.geomspace(lo0 * 1.05, hi0 * 0.95, 5 if quick else 6)
        else:
            p_cand = np.linspace(lo0 + 0.05 * (hi0 - lo0), hi0 - 0.05 * (hi0 - lo0), 5 if quick else 6)
        n_cand = np.array([55.0]) if quick else np.array([53.0, 57.0])
        for p0 in p_cand:
            for nst in n_cand:
                ll, _, obs = eval_pt(np.array([float(p0)]), float(nst))
                if ll > best_ll and obs is not None:
                    best_ll, best_obs, best_p0, best_nstar = ll, obs, float(p0), float(nst)

        if best_obs is not None:
            def neg_obj(x: np.ndarray) -> float:
                p0_v, n_v = float(x[0]), float(x[1])
                if p0_v <= lo0 or p0_v >= hi0 or n_v < 50.0 or n_v > 60.0:
                    return 1e9
                ll0, _, _ = eval_pt(np.array([p0_v]), n_v)
                return -ll0

            maxit = 18 if quick else 20
            res = minimize(
                neg_obj,
                np.array([best_p0, best_nstar]),
                method="Nelder-Mead",
                options={"maxfev": maxit, "xatol": 1e-2, "fatol": 1e-2},
            )
            if -res.fun > best_ll:
                p0_c = float(np.clip(res.x[0], lo0 + 1e-5, hi0 - 1e-5))
                ns_c = float(np.clip(res.x[1], 50.0, 60.0))
                ll_opt, _, obs_opt = eval_pt(np.array([p0_c]), ns_c)
                if obs_opt is not None:
                    best_ll, best_obs, best_p0, best_nstar = ll_opt, obs_opt, p0_c, ns_c

    if best_obs is None:
        res_row = {
            "idx": idx,
            "name": spec.name,
            "expr": spec.expr_str,
            "n_shape": n_shape,
            "is_valid": False,
            "chi2_spa_desi": 1e9,
        }
        _save_json(item_cache, res_row)
        return res_row

    # Final exact eval with running at optimum
    phys_opt = np.array([]) if n_shape == 0 else np.array([best_p0])
    obs_fin = solve_inflation_observables(spec, phys_opt, n_star=best_nstar, compute_running=True)
    if not obs_fin.is_valid:
        obs_fin = best_obs
    ll_spa = float(arch.eval_logL_ns_r(target_main, obs_fin.n_s, obs_fin.r_005))
    ll_p18 = float(arch.eval_logL_ns_r(target_ref, obs_fin.n_s, obs_fin.r_005))
    ll_pact_lb = float(arch.eval_logL_ns_r("P_ACT_LB_BK18", obs_fin.n_s, obs_fin.r_005))

    res_row = {
        "idx": idx,
        "name": spec.name,
        "expr": spec.expr_str,
        "n_shape": int(n_shape),
        "is_valid": True,
        "chi2_spa_desi": round(-2.0 * ll_spa, 4),
        "chi2_p18_bk": round(-2.0 * ll_p18, 4),
        "chi2_pact_lb": round(-2.0 * ll_pact_lb, 4),
        "n_s": round(float(obs_fin.n_s), 5),
        "r_005": round(float(obs_fin.r_005), 6),
        "alpha_s": round(float(obs_fin.alpha_s), 6),
        "dphi_mpl": round(float(obs_fin.delta_phi_mpl), 3),
        "v14_gev": float(f"{obs_fin.v_star_quarter_gev:.3e}"),
        "best_p0": None if n_shape == 0 else round(float(best_p0), 5),
        "best_n_star": round(float(best_nstar), 3),
    }
    _save_json(item_cache, res_row)
    return res_row


def _worker_sym_gl(args: tuple[int, int, int, bool, bool]) -> tuple[int, dict]:
    idx, n_q_sh, n_q_n, quick, fresh = args
    gl_dir = CACHE_DIR / ("sym_gl_quick" if quick else "sym_gl_full")
    gl_cache = gl_dir / f"gl_{idx:03d}.json"
    if not fresh and gl_cache.exists():
        raw = json.loads(gl_cache.read_text())
        for fld in ("sh_pts", "n_pts", "weights", "ns", "r", "alpha_s", "dphi", "v14_gev"):
            raw[fld] = np.asarray(raw[fld], dtype=float)
        raw["valid"] = np.asarray(raw["valid"], dtype=bool)
        return idx, raw

    lib = _get_worker_sym_lib()
    spec, bounds, n_shape = lib[idx]
    if n_shape == 0:
        cfg = InflationModelConfig(
            spec.name,
            spec.name,
            [],
            [],
            lambda p: np.array([]),
            n_star_bounds=(50.0, 60.0),
            label=spec.expr_str,
            category="Symbolic (0p)",
        )
    else:
        cfg = InflationModelConfig(
            spec.name,
            spec.name,
            ["p0"],
            [bounds[0]],
            lambda p: np.array([float(p[0])]),
            n_star_bounds=(50.0, 60.0),
            label=spec.expr_str,
            category="Symbolic (1p)",
        )
    surf = precompute_inflation_surface(cfg, spec_override=spec, n_quad_shape=n_q_sh, n_quad_nstar=n_q_n)
    _save_json(gl_cache, surf)
    return idx, surf


def _worker_reheat_point(args: tuple[str, list[float], float, float]) -> tuple[float, float, float, float, bool, bool, bool]:
    spec_name, params, w_re, log10_tre = args
    sol = solve_reheating_from_w_tre(spec_name, np.array(params, dtype=float), float(w_re), float(log10_tre))
    return (
        float(sol.n_star),
        float(sol.n_s),
        float(sol.r_005),
        float(sol.delta_neff_pgw),
        bool(sol.passes_bbn),
        bool(sol.passes_pgw),
        bool(sol.is_valid),
    )


def _worker_part_c_task(args: tuple[int, str, str, str, str | None, bool, bool, bool, bool, bool]) -> dict:
    seed_off, suite_label, model_name, cmb_key, sn_key, has_bao, has_cc, has_rsd, quick, fresh = args
    sub_dir = CACHE_DIR / ("part_c_runs_quick" if quick else "part_c_runs_full")
    safe_suite = suite_label.replace("+", "_")
    item_cache = sub_dir / f"{safe_suite}__{model_name}.json"
    if not fresh and item_cache.exists():
        return json.loads(item_cache.read_text())

    arch = _get_worker_archive()
    prior = arch.get_early_cmb_prior(cmb_key)
    bao = load_desi_dr2_bao(ROOT) if has_bao else None
    cc = load_cosmic_chronometers(ROOT) if has_cc else None
    rsd = load_growth_rsd(ROOT, subset="primary_24") if has_rsd else None
    sn = None
    if sn_key == "dovekie":
        sn = load_des_sn5yr(ROOT)
    elif sn_key == "panplus":
        sn = load_pantheon_plus(ROOT)
    elif sn_key == "union3":
        sn = load_union3(ROOT)

    like = EarlyCMBJointLikelihood(model_name, prior, bao=bao, sn=sn, cc=cc, growth_rsd=rsd)
    if quick:
        nw, ns_steps, disc, n_is = max(18, 3 * like.ndim), 150, 55, 250
    elif model_name == "DS_Noon_Thawing":
        nw, ns_steps, disc, n_is = 20, 260, 100, 800
    else:
        nw, ns_steps, disc, n_is = 22, 320, 110, 1000

    summ, _, _ = run_early_cmb_bayesian(like, n_walkers=nw, n_steps=ns_steps, discard=disc, n_is=n_is, seed=42 + seed_off)
    ns_stat = summ["derived"]["n_s"]
    dist = 0.0 if 0.9619 <= ns_stat["mean"] <= 0.9681 else min(abs(ns_stat["mean"] - 0.9619), abs(ns_stat["mean"] - 0.9681))
    star_compat = {
        "sigma_to_starobinsky_band": round(dist / max(ns_stat["std"], 1e-6), 3),
        "prob_in_starobinsky_N50_60": round(float(norm.cdf((0.9681 - ns_stat["mean"]) / ns_stat["std"]) - norm.cdf((0.9619 - ns_stat["mean"]) / ns_stat["std"])), 5),
        "sigma_to_N55_center": round(abs(ns_stat["mean"] - 0.9649) / max(ns_stat["std"], 1e-6), 3),
    }
    row = {"suite": suite_label, **summ, "starobinsky_compat": star_compat}
    _save_json(item_cache, row)
    s8_str = f"{summ['derived']['S8']['mean']:.4f}" if "S8" in summ["derived"] else "N/A"
    print(
        f"  [Part C] {suite_label:28s} | {model_name:15s}: "
        f"chi2={summ['chi2_min']:6.2f}, lnZ={summ['logZ']:7.2f}+-{summ['logZ_err']:.2f}, "
        f"n_s={ns_stat['mean']:.5f}+-{ns_stat['std']:.5f} ({star_compat['sigma_to_starobinsky_band']:.2f}sig from R^2), "
        f"tau={summ['derived']['tau_reio']['mean']:.4f}, Om={summ['derived']['Omega_m']['mean']:.4f}, S8={s8_str}",
        flush=True,
    )
    return row


# =============================================================================
# Part A: Cosmological Inflation Arena & Running alpha_s
# =============================================================================

def run_part_a(quick: bool = False, fresh: bool = False) -> dict:
    cache_path = CACHE_DIR / ("part_a_quick.json" if quick else "part_a_full.json")
    surf_cache = CACHE_DIR / ("surfaces_a_quick.npz" if quick else "surfaces_a_full.npz")
    if not fresh and cache_path.exists() and surf_cache.exists():
        print("[Part A] Loaded cached results.", flush=True)
        return json.loads(cache_path.read_text())

    t0 = time.perf_counter()
    arch = InflationArchive(ROOT)
    n_q_sh = 10 if quick else 24
    n_q_n = 8 if quick else 18

    print(f"[Part A] Computing GL ({n_q_sh}x{n_q_n}) inflation surfaces for {len(INFLATION_BENCHMARK_MODELS)} models...", flush=True)
    tasks = [(cfg.model_id, n_q_sh, n_q_n) for cfg in INFLATION_BENCHMARK_MODELS]
    surfaces: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for mid, surf in pool.map(_worker_part_a_surface, tasks):
            surfaces[mid] = surf

    # Persist lightweight surface grids for Part D null injections & fig1
    npz_payload = {}
    for mid, surf in surfaces.items():
        for fld in ("ns", "r", "alpha_s", "weights", "valid"):
            npz_payload[f"{mid}__{fld}"] = np.asarray(surf[fld])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(surf_cache, **npz_payload)

    # Score all 9 (n_s, r) datasets
    ds_keys = list(arch.dataset_keys_2d)
    scores_by_dataset: dict[str, dict[str, dict]] = {}
    for dk in ds_keys:
        ds_scores = {}
        star_lnz = None
        for cfg in INFLATION_BENCHMARK_MODELS:
            res = score_surface_on_dataset(surfaces[cfg.model_id], arch, dk)
            ds_scores[cfg.model_id] = res
            if cfg.model_id == "Starobinsky_R2":
                star_lnz = res["lnZ"]
        for mid, res in ds_scores.items():
            res["dlnZ_vs_Starobinsky"] = round(float(res["lnZ"] - star_lnz), 4) if star_lnz is not None else 0.0
        scores_by_dataset[dk] = ds_scores

    # Extract running spectral index (n_s, alpha_s) tests across 3 nrun archives
    nrun_keys = ["Planck_LB_nrun", "P_ACT_nrun", "P_ACT_LB_nrun"]
    nrun_data_stats = {}
    for nk in nrun_keys:
        cs = arch.summaries["chain_summaries"][nk]["params"]
        nrun_data_stats[nk] = {
            "n_s_mean": cs["n_s"]["mean"],
            "n_s_std": cs["n_s"]["std"],
            "alpha_s_mean": cs["alpha_s"]["mean"],
            "alpha_s_std": cs["alpha_s"]["std"],
        }

    nrun_model_eval = {}
    for cfg in INFLATION_BENCHMARK_MODELS:
        surf = surfaces[cfg.model_id]
        val = surf["valid"]
        w = surf["weights"]
        ns = surf["ns"]
        al = surf["alpha_s"]
        per_nk = {}
        for nk in nrun_keys:
            ll_r = np.full_like(ns, -1e9)
            ll_a = np.full_like(ns, -1e9)
            if np.any(val):
                # Use P_ACT_LB_BK18 as r-constraint partner when comparing alpha_s running models
                r_partner = "Planck_LB_BK18" if nk == "Planck_LB_nrun" else ("P_ACT_BK18" if nk == "P_ACT_nrun" else "P_ACT_LB_BK18")
                ll_a[val] = arch.eval_logL_ns_alpha(nk, ns[val], al[val])
                ll_r[val] = arch.eval_logL_ns_r(r_partner, ns[val], surf["r"][val])
                # Avoid double counting identical n_s marginal width approximately via alpha_s + BK18 r
                ll_bk = np.full_like(ns, -1e9)
                ll_bk[val] = arch.eval_logL_bk18_1d(surf["r"][val])
                ll_comb = ll_a + ll_bk
            else:
                ll_comb = ll_a
            terms = np.where(val & (w > 0.0), np.log(np.maximum(w, 1e-300)) + ll_comb, -np.inf)
            fin = np.isfinite(terms)
            lnz_nr = float(logsumexp(terms[fin])) if np.any(fin) else -1e9
            best_ij = np.unravel_index(int(np.argmax(np.where(val, ll_comb, -1e12))), ll_comb.shape)
            per_nk[nk] = {
                "lnZ_ns_alpha_plus_BK": round(lnz_nr, 4),
                "chi2_ns_alpha_plus_BK": round(float(-2.0 * ll_comb[best_ij]), 4),
                "map_n_s": round(float(ns[best_ij]), 5),
                "map_alpha_s": round(float(al[best_ij]), 6),
                "map_r_005": round(float(surf["r"][best_ij]), 6),
            }
        nrun_model_eval[cfg.model_id] = per_nk

    # Reference dataset empirical (n_s, r_005) summaries
    dataset_summaries = {}
    for dk in ds_keys:
        if dk in arch.summaries["chain_summaries"]:
            p = arch.summaries["chain_summaries"][dk]["params"]
            dataset_summaries[dk] = {
                "n_s_mean": p["n_s"]["mean"],
                "n_s_std": p["n_s"]["std"],
                "r_005_q95": p.get("r", {}).get("upper_95"),
            }
        elif dk in arch.summaries["r002_to_r005_conversions"]:
            r_info = arch.summaries["r002_to_r005_conversions"][dk]
            dataset_summaries[dk] = {
                "n_s_mean": r_info["ns_mean"],
                "n_s_std": r_info["ns_std"],
                "r_005_q95": r_info["r005_upper95"],
            }

    dt = time.perf_counter() - t0
    out = {
        "runtime_sec": round(dt, 2),
        "n_quad_shape": n_q_sh,
        "n_quad_nstar": n_q_n,
        "dataset_keys": ds_keys,
        "dataset_summaries": dataset_summaries,
        "models": [
            {"model_id": c.model_id, "label": c.label, "category": c.category, "n_shape": len(c.param_names)}
            for c in INFLATION_BENCHMARK_MODELS
        ],
        "scores_by_dataset": scores_by_dataset,
        "nrun_data_stats": nrun_data_stats,
        "nrun_model_eval": nrun_model_eval,
    }
    _save_json(cache_path, out)
    print(f"[Part A] Finished in {dt:.1f}s.", flush=True)
    return out


# =============================================================================
# Part B: 150 Symbolic Potentials, Bunch-Davies MS ODE, & Quantum-to-Galaxy Growth
# =============================================================================

def run_part_b(part_a: dict, quick: bool = False, fresh: bool = False) -> dict:
    cache_path = CACHE_DIR / ("part_b_quick.json" if quick else "part_b_full.json")
    if not fresh and cache_path.exists():
        print("[Part B] Loaded cached results.", flush=True)
        return json.loads(cache_path.read_text())

    t0 = time.perf_counter()
    arch = InflationArchive(ROOT)
    lib = build_symbolic_inflaton_library()
    print(f"[Part B] Screening all {len(lib)} symbolic potentials across 0p and 1p families...", flush=True)

    with ProcessPoolExecutor(max_workers=2) as pool:
        screen_rows = list(pool.map(_worker_sym_screen, [(i, quick, fresh) for i in range(len(lib))]))

    valid_rows = [r for r in screen_rows if r.get("is_valid", False)]
    valid_rows.sort(key=lambda x: x["chi2_spa_desi"])

    # Select top mathematically distinct candidates: top 6 0p and top 6 1p
    n_top_per_grp = 3 if quick else 6
    seen_sigs: set[tuple] = set()
    top_0p, top_1p = [], []
    for r in valid_rows:
        sig = (r["n_shape"], round(float(r["n_s"]), 4), round(float(r["r_005"]), 5), round(float(r["chi2_spa_desi"]), 3))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        if r["n_shape"] == 0 and len(top_0p) < n_top_per_grp:
            top_0p.append(r)
        elif r["n_shape"] == 1 and len(top_1p) < n_top_per_grp:
            top_1p.append(r)
        if len(top_0p) >= n_top_per_grp and len(top_1p) >= n_top_per_grp:
            break
    top_indices = [r["idx"] for r in (top_0p + top_1p)]

    n_q_sh = 10 if quick else 20
    n_q_n = 8 if quick else 16
    print(f"[Part B] Computing exact GL ({n_q_sh}x{n_q_n}) Bayesian Evidence for top {len(top_indices)} distinct symbolic candidates...", flush=True)

    eval_datasets = ["Planck18_BK18_r002_conv", "P_ACT_BK18", "P_ACT_LB_BK18", "SPA_BK18", "SPA_BK18_DESI2"]
    star_lnz_map = {dk: part_a["scores_by_dataset"][dk]["Starobinsky_R2"]["lnZ"] for dk in eval_datasets}

    sym_gl_results = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for idx, surf in pool.map(_worker_sym_gl, [(idx, n_q_sh, n_q_n, quick, fresh) for idx in top_indices]):
            row = next(r for r in valid_rows if r["idx"] == idx)
            ds_scores = {}
            for dk in eval_datasets:
                sc = score_surface_on_dataset(surf, arch, dk)
                sc["dlnZ_vs_Starobinsky"] = round(float(sc["lnZ"] - star_lnz_map[dk]), 4)
                ds_scores[dk] = sc
            sym_gl_results.append({**row, "gl_scores": ds_scores})

    sym_gl_results.sort(key=lambda x: x["gl_scores"]["SPA_BK18_DESI2"]["lnZ"], reverse=True)

    # Record V(phi)/V_* curves for plotting top 0p/1p vs Starobinsky
    spec_star = MODEL_REGISTRY["Starobinsky_R2"]
    obs_star = solve_inflation_observables(spec_star, np.array([]), n_star=55.0)
    top0_row = top_0p[0] if top_0p else None
    top1_row = top_1p[0] if top_1p else None

    v_profiles = {}
    profile_specs = [("Starobinsky_R2", spec_star, np.array([]), obs_star.phi_star, obs_star.phi_end)]
    if top0_row is not None:
        sp0 = lib[top0_row["idx"]][0]
        ob0 = solve_inflation_observables(sp0, np.array([]), n_star=55.0)
        if ob0.is_valid:
            profile_specs.append((sp0.name, sp0, np.array([]), ob0.phi_star, ob0.phi_end))
    if top1_row is not None:
        sp1 = lib[top1_row["idx"]][0]
        p1_opt = np.array([top1_row["best_p0"]])
        ob1 = solve_inflation_observables(sp1, p1_opt, n_star=55.0)
        if ob1.is_valid:
            profile_specs.append((sp1.name, sp1, p1_opt, ob1.phi_star, ob1.phi_end))

    for nm, sp, pp, ph_st, ph_en in profile_specs:
        v_st, _, _ = sp.eval_v_dv_d2v(ph_st, pp)
        dphi_grid = np.linspace(-0.2, abs(ph_st - ph_en) + 0.8, 120)
        phi_pts = ph_en + np.sign(ph_st - ph_en) * dphi_grid
        v_vals = []
        for ph in phi_pts:
            vv, _, _ = sp.eval_v_dv_d2v(float(ph), pp)
            v_vals.append(max(float(vv / max(v_st, 1e-30)), 0.0))
        v_profiles[nm] = {
            "expr": sp.expr_str,
            "dphi_from_end": np.round(dphi_grid, 4).tolist(),
            "v_norm": np.round(v_vals, 5).tolist(),
            "dphi_star": round(abs(ph_st - ph_en), 4),
        }

    # B2: Exact Bunch-Davies Mukhanov-Sasaki quantum evolution for Starobinsky, Poly-k2, IExp
    print("[Part B] Solving exact Bunch-Davies Mukhanov-Sasaki quantum trajectories...", flush=True)
    ms_models = [
        ("Starobinsky_R2", np.array([])),
        ("PolyAlphaAttractor_k2", np.array([3.162])),
        ("InverseExp_IExp", np.array([2.512])),
    ]
    ms_results = {}
    for m_name, m_par in ms_models:
        kg = solve_inflation_observables(m_name, m_par, n_star=55.0, compute_running=True)
        ms_tilts = compute_ms_spectrum_and_tilts(m_name, m_par, n_star=55.0)
        traj = solve_mukhanov_sasaki_mode(m_name, m_par, n_star_target=55.0, k_ratio_to_pivot=1.0, return_trajectory=True)
        n_g = np.asarray(traj["n_grid"], dtype=float)
        # Thin trajectory cleanly for JSON & plots; n_grid = 0 marks exact horizon crossing at N_* = 55.0
        step = max(1, len(n_g) // 220)
        ms_results[m_name] = {
            "kg_n_s": round(kg.n_s, 6),
            "ms_n_s": round(ms_tilts["n_s_ms"], 6),
            "kg_r": round(kg.r_005, 6),
            "ms_r": round(ms_tilts["r_ms"], 6),
            "kg_alpha_s": round(kg.alpha_s, 6),
            "ms_alpha_s": round(ms_tilts["alpha_s_ms"], 6),
            "abs_diff_ns": round(abs(kg.n_s - ms_tilts["n_s_ms"]), 7),
            "abs_diff_r": round(abs(kg.r_005 - ms_tilts["r_ms"]), 7),
            "n_before_end": np.round(55.0 - n_g[::step], 4).tolist(),
            "k_over_aH": np.asarray(traj["k_over_aH"][::step], dtype=float).tolist(),
            "pr_over_hpiv2": np.asarray(traj["pr_over_hpiv2_traj"][::step], dtype=float).tolist(),
            "ph_over_hpiv2": np.asarray(traj["ph_over_hpiv2_traj"][::step], dtype=float).tolist(),
            "n_cross": round(float(traj["n_cross"]), 3),
        }

    # B3: Quantum-to-Galaxy Macro Bridge (Poisson-calibrated growth & RSD f*sigma8)
    print("[Part B] Tracing primordial (logA, n_s, alpha_s) -> S8 & RSD_24 growth bridge...", flush=True)
    rsd24 = load_growth_rsd(ROOT, subset="primary_24")
    rsd17 = load_growth_rsd(ROOT, subset="gold_17")
    ec_spa_desi = arch.get_early_cmb_prior("SPA_BK18_DESI2")["mean"]
    # Fiducial late-time background anchored to SPA_BK18_DESI2 mean
    ob_ref = float(ec_spa_desi[0])
    om_ref = 0.3045
    h_ref = 0.6810
    logA_ref = float(ec_spa_desi[3])
    or_ref = OMEGA_R_H2 / (h_ref * h_ref)
    e_ref = lambda z: E_flat_general(z, om_ref, omega_r=or_ref)

    growth_scenarios = [
        ("Planck18_Starobinsky_N55", 0.9649, -0.00062, PLANCK18_LOGA),
        ("Starobinsky_SPA_logA", 0.9649, -0.00062, logA_ref),
        ("AlphaAttractor_T_N55", 0.9636, -0.00066, logA_ref),
        ("PolyAlphaAttractor_k2", 0.9723, -0.00050, logA_ref),
        ("InverseExp_IExp_N55", 0.9752, -0.00045, logA_ref),
        ("SPA_BK_DESI_Central", float(ec_spa_desi[4]), 0.0, logA_ref),
        ("P_ACT_LB_Running_Pos", 0.9741, +0.0063, logA_ref),
    ]
    if top0_row is not None:
        growth_scenarios.append((f"Sym0_{top0_row['name']}", float(top0_row["n_s"]), float(top0_row["alpha_s"]), logA_ref))
    if top1_row is not None:
        growth_scenarios.append((f"Sym1_{top1_row['name']}", float(top1_row["n_s"]), float(top1_row["alpha_s"]), logA_ref))

    k_grid = np.geomspace(1e-3, 1.0, 80)
    growth_bridge = []
    pk_tilt_ratios = {}
    gh_base = compute_uncoupled_growth(om_ref, h_ref, ob_ref, e_ref, logA=logA_ref, n_s=0.9649, alpha_s=-0.00062, poisson_norm=True)

    for s_name, ns_v, al_v, lA_v in growth_scenarios:
        gh = compute_uncoupled_growth(om_ref, h_ref, ob_ref, e_ref, logA=lA_v, n_s=ns_v, alpha_s=al_v, poisson_norm=True)
        c2_24 = chi2_growth_rsd(rsd24, gh, e_ref, apply_ap=True)
        c2_17 = chi2_growth_rsd(rsd17, gh, e_ref, apply_ap=True)
        # Dimensionless primordial ratio P_R(k)/P_R_Starobinsky(k) at Poisson scale (in k_Mpc = k_grid * h_ref)
        k_mpc = k_grid * h_ref
        ln_k = np.log(k_mpc / 0.05)
        pr_ratio = np.exp((lA_v - logA_ref) + (ns_v - 0.9649) * ln_k + 0.5 * (al_v - (-0.00062)) * (ln_k ** 2))
        pk_tilt_ratios[s_name] = np.round(pr_ratio, 5).tolist()
        growth_bridge.append(
            {
                "scenario": s_name,
                "n_s": round(ns_v, 5),
                "alpha_s": round(al_v, 6),
                "logA": round(lA_v, 5),
                "sigma8": round(float(gh.sigma8_0), 5),
                "S8": round(float(gh.S8), 5),
                "delta_S8_vs_Starobinsky": round(float(gh.S8 - gh_base.S8), 5),
                "chi2_RSD_24": round(float(c2_24), 3),
                "chi2_RSD_17": round(float(c2_17), 3),
            }
        )

    dt = time.perf_counter() - t0
    out = {
        "runtime_sec": round(dt, 2),
        "n_symbolic_total": len(lib),
        "n_symbolic_valid": len(valid_rows),
        "n_symbolic_0p_valid": sum(1 for r in valid_rows if r["n_shape"] == 0),
        "n_symbolic_1p_valid": sum(1 for r in valid_rows if r["n_shape"] == 1),
        "screen_top30": valid_rows[:30],
        "symbolic_gl_top": sym_gl_results,
        "potential_profiles": v_profiles,
        "mukhanov_sasaki": ms_results,
        "growth_bridge": growth_bridge,
        "pk_k_h_mpc": np.round(k_grid, 6).tolist(),
        "pk_tilt_ratios": pk_tilt_ratios,
    }
    _save_json(cache_path, out)
    print(f"[Part B] Finished in {dt:.1f}s ({len(valid_rows)}/{len(lib)} valid symbolic laws).", flush=True)
    return out


# =============================================================================
# Part C: Cross-Horizon Dark Energy / Dark Sector <-> Inflation Synthesis
# =============================================================================

def _starobinsky_ns_compatibility(ns_mean: float, ns_std: float, ns_lo: float = 0.9619, ns_hi: float = 0.9681) -> dict:
    """Distance in sigma from Gaussian n_s posterior to Starobinsky R^2 plateau interval [N*=50, 60]."""
    dist = 0.0 if ns_lo <= ns_mean <= ns_hi else min(abs(ns_mean - ns_lo), abs(ns_mean - ns_hi))
    sigma_edge = dist / max(ns_std, 1e-6)
    p_in_band = float(norm.cdf((ns_hi - ns_mean) / ns_std) - norm.cdf((ns_lo - ns_mean) / ns_std))
    return {
        "sigma_to_starobinsky_band": round(sigma_edge, 3),
        "prob_in_starobinsky_N50_60": round(p_in_band, 5),
        "sigma_to_N55_center": round(abs(ns_mean - 0.9649) / max(ns_std, 1e-6), 3),
    }


def _run_mcmc_cached_list(
    tasks: list[tuple[str, str, str, object, object, object, object]],
    quick: bool,
) -> list[dict]:
    results = []
    for i, (suite_label, model_name, cmb_key, bao, sn, cc, rsd) in enumerate(tasks):
        arch = InflationArchive(ROOT)
        prior = arch.get_early_cmb_prior(cmb_key)
        like = EarlyCMBJointLikelihood(model_name, prior, bao=bao, sn=sn, cc=cc, growth_rsd=rsd)
        if quick:
            nw, ns_steps, disc, n_is = max(18, 3 * like.ndim), 150, 55, 250
        elif model_name == "DS_Noon_Thawing":
            nw, ns_steps, disc, n_is = 20, 320, 120, 1000
        else:
            nw, ns_steps, disc, n_is = 24, 400, 140, 1200

        summ, _, _ = run_early_cmb_bayesian(like, n_walkers=nw, n_steps=ns_steps, discard=disc, n_is=n_is, seed=42 + i)
        ns_stat = summ["derived"]["n_s"]
        star_compat = _starobinsky_ns_compatibility(ns_stat["mean"], ns_stat["std"])
        row = {
            "suite": suite_label,
            **summ,
            "starobinsky_compat": star_compat,
        }
        s8_str = f"{summ['derived']['S8']['mean']:.4f}" if "S8" in summ["derived"] else "N/A"
        print(
            f"  [Part C] {suite_label:28s} | {model_name:15s}: "
            f"chi2={summ['chi2_min']:6.2f}, lnZ={summ['logZ']:7.2f}+-{summ['logZ_err']:.2f}, "
            f"n_s={ns_stat['mean']:.5f}+-{ns_stat['std']:.5f} ({star_compat['sigma_to_starobinsky_band']:.2f}sig from R^2), "
            f"tau={summ['derived']['tau_reio']['mean']:.4f}, Om={summ['derived']['Omega_m']['mean']:.4f}, S8={s8_str}",
            flush=True,
        )
        results.append(row)
    return results


def run_part_c(quick: bool = False, fresh: bool = False) -> dict:
    cache_path = CACHE_DIR / ("part_c_quick.json" if quick else "part_c_full.json")
    if not fresh and cache_path.exists():
        print("[Part C] Loaded cached results.", flush=True)
        return json.loads(cache_path.read_text())

    t0 = time.perf_counter()
    print("[Part C] Running parallel Cross-Horizon Early-CMB <-> Late-Time Dark-Energy Synthesis...", flush=True)

    models_all = ["LCDM", "w0waCDM", "SR_Best_0p", "SR_Best_1p", "DS_Noon_Thawing"]
    models_sn_swap = ["LCDM", "w0waCDM", "SR_Best_1p"]

    raw_specs = []
    # Suite 1: Cleanest geometric Early CMB + BAO baseline
    for m in models_all:
        raw_specs.append(("SPA_BK18+DESI2", m, "SPA_BK18", None, True, False, False))
    # Suite 2: Full Multi-Messenger Dovekie synthesis
    for m in models_all:
        raw_specs.append(("SPA_BK18+DESI2+Dovekie+CC+RSD", m, "SPA_BK18", "dovekie", True, True, True))
    # Suite 3: P-ACT + BK18 cross-check
    for m in models_all:
        raw_specs.append(("PACT_BK18+DESI2+Dovekie+CC+RSD", m, "P_ACT_BK18", "dovekie", True, True, True))
    # Suite 4: SN systematic invariance sweep (Pantheon+ & Union3)
    for m in models_sn_swap:
        raw_specs.append(("SPA_BK18+DESI2+PanPlus+CC+RSD", m, "SPA_BK18", "panplus", True, True, True))
    for m in models_sn_swap:
        raw_specs.append(("SPA_BK18+DESI2+Union3+CC+RSD", m, "SPA_BK18", "union3", True, True, True))

    task_args = [
        (i, sl, m, ck, snk, b_f, cc_f, r_f, quick, fresh)
        for i, (sl, m, ck, snk, b_f, cc_f, r_f) in enumerate(raw_specs)
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(_worker_part_c_task, task_args))

    # Compute dlnZ_vs_LCDM within each suite
    suites: dict[str, dict[str, dict]] = {}
    for r in runs:
        suites.setdefault(r["suite"], {})[r["model"]] = r
    for sname, mdict in suites.items():
        lcdm_lnz = mdict["LCDM"]["logZ"]
        lcdm_chi2 = mdict["LCDM"]["chi2_min"]
        for r in mdict.values():
            r["dlnZ_vs_LCDM"] = round(float(r["logZ"] - lcdm_lnz), 3)
            r["dchi2_vs_LCDM"] = round(float(r["chi2_min"] - lcdm_chi2), 3)

    dt = time.perf_counter() - t0
    out = {"runtime_sec": round(dt, 2), "suites": suites}
    _save_json(cache_path, out)
    print(f"[Part C] Finished in {dt:.1f}s across {len(runs)} joint Bayesian runs.", flush=True)
    return out


# =============================================================================
# Part D: 4-Pronged Adversarial Red-Team Battery
# =============================================================================

def run_part_d(part_a: dict, part_b: dict, quick: bool = False, fresh: bool = False) -> dict:
    cache_path = CACHE_DIR / ("part_d_quick.json" if quick else "part_d_full.json")
    surf_cache = CACHE_DIR / ("surfaces_a_quick.npz" if quick else "surfaces_a_full.npz")
    if not fresh and cache_path.exists():
        print("[Part D] Loaded cached results.", flush=True)
        return json.loads(cache_path.read_text())

    t0 = time.perf_counter()
    arch = InflationArchive(ROOT)
    bao = load_desi_dr2_bao(ROOT)

    # -------------------------------------------------------------------------
    # D1: tau_reio Optical-Depth Illusion Test & Analytic Ridge
    # -------------------------------------------------------------------------
    print("[Part D1] Auditing tau_reio <-> n_s correlation & precision prior swaps...", flush=True)
    spa_ec = arch.get_early_cmb_prior("SPA_BK18")
    pact_ec = arch.get_early_cmb_prior("P_ACT_BK18")

    def _corr_row(ec: dict) -> dict:
        c = ec["cov"]
        s = np.sqrt(np.diag(c))
        corr = c / np.outer(s, s)
        # Params: [0:ob, 1:oc, 2:theta_100, 3:logA, 4:n_s, 5:tau]
        # Slope d(n_s)/d(tau) fixing theta_100 via conditional normal covariance ratio or direct cov[4,5]/cov[5,5]
        return {
            "corr_ns_tau": round(float(corr[4, 5]), 4),
            "corr_ns_oc": round(float(corr[4, 1]), 4),
            "corr_ns_logA": round(float(corr[4, 3]), 4),
            "corr_tau_logA": round(float(corr[5, 3]), 4),
            "marginal_slope_dns_dtau": round(float(c[4, 5] / c[5, 5]), 4),
        }

    tau_priors = [
        ("SPA_Baseline_0.051", (0.051, 0.006)),
        ("Planck_PR3_0.054", (0.054, 0.007)),
        ("BeyondPlanck_0.062", (0.062, 0.006)),
        ("Sailer_HighTau_0.090", (0.090, 0.008)),
    ]
    tau_sweep_mcmc = []
    for label, tp in tau_priors:
        like_t = EarlyCMBJointLikelihood("LCDM", spa_ec, bao=bao, tau_reprior=tp, tau_baseline=(0.051, 0.006))
        nw, ns_st, disc, n_is = (18, 140, 50, 250) if quick else (22, 340, 120, 900)
        summ, _, _ = run_early_cmb_bayesian(like_t, n_walkers=nw, n_steps=ns_st, discard=disc, n_is=n_is, seed=101)
        tau_sweep_mcmc.append(
            {
                "prior_label": label,
                "tau_prior_mean": tp[0],
                "tau_prior_sig": tp[1],
                "chi2_min": summ["chi2_min"],
                "tau_post_mean": summ["derived"]["tau_reio"]["mean"],
                "tau_post_std": summ["derived"]["tau_reio"]["std"],
                "n_s_mean": summ["derived"]["n_s"]["mean"],
                "n_s_std": summ["derived"]["n_s"]["std"],
                "logA_mean": summ["derived"]["logA"]["mean"],
                "H0_mean": summ["derived"]["H0"]["mean"],
                "Omega_m_mean": summ["derived"]["Omega_m"]["mean"],
                "starobinsky_compat": _starobinsky_ns_compatibility(summ["derived"]["n_s"]["mean"], summ["derived"]["n_s"]["std"]),
            }
        )

    # Analytic ridge over tau in [0.045, 0.105] on SPA_BK18 + DESI2 precision
    spa_desi_ec = arch.get_early_cmb_prior("SPA_BK18_DESI2")
    inv_c_sd = spa_desi_ec["inv_cov"].copy()
    m_sd = spa_desi_ec["mean"]
    # Remove baseline N(0.051, 0.006) tau prior cleanly, then condition on exact fixed tau
    inv_c_no_tau = inv_c_sd.copy()
    inv_c_no_tau[5, 5] -= 1.0 / (0.006 ** 2)
    tau_grid_line = np.linspace(0.045, 0.105, 25)
    # Using exact Schur complement conditional mean of [ob,oc,theta,logA,ns] | tau = tau_val:
    A_bb = inv_c_sd[:5, :5]
    b_vec = inv_c_sd[:5, 5]
    cov_cond = np.linalg.inv(A_bb)
    ridge_ns_mean = []
    ridge_ns_std = float(np.sqrt(cov_cond[4, 4]))
    ridge_tau_chi2_penalty = []
    for tv in tau_grid_line:
        dx5 = tv - m_sd[5]
        cond_mu = m_sd[:5] - cov_cond @ (b_vec * dx5)
        ridge_ns_mean.append(round(float(cond_mu[4]), 5))
        # Penalty relative to low-l Planck tau ~ N(0.054, 0.007)
        ridge_tau_chi2_penalty.append(round(float(((tv - 0.054) / 0.007) ** 2), 2))

    # -------------------------------------------------------------------------
    # D2: BBN + Primordial GW (Delta N_eff < 0.30) Reheating Pincer
    # -------------------------------------------------------------------------
    print("[Part D2] Evaluating (w_re, T_re) reheating pincer across 4 models...", flush=True)
    n_w = 9 if quick else 21
    n_t = 9 if quick else 21
    w_grid = np.linspace(-0.20, 0.90, n_w)
    log10_tre_grid = np.linspace(-2.5, 14.5, n_t)

    reheat_models = [
        ("Starobinsky_R2", []),
        ("AlphaAttractor_T", [1.0]),
        ("PolyAlphaAttractor_k2", [3.162]),
        ("InverseExp_IExp", [2.512]),
    ]
    reheat_results = {}
    for m_nm, m_p in reheat_models:
        pts_args = [(m_nm, m_p, float(w_v), float(lt_v)) for w_v in w_grid for lt_v in log10_tre_grid]
        with ProcessPoolExecutor(max_workers=2) as pool:
            res_pts = list(pool.map(_worker_reheat_point, pts_args))
        nstar_g = np.array([x[0] for x in res_pts]).reshape(n_w, n_t)
        ns_g = np.array([x[1] for x in res_pts]).reshape(n_w, n_t)
        r_g = np.array([x[2] for x in res_pts]).reshape(n_w, n_t)
        dneff_g = np.array([x[3] for x in res_pts]).reshape(n_w, n_t)
        p_bbn = np.array([x[4] for x in res_pts], dtype=bool).reshape(n_w, n_t)
        p_pgw = np.array([x[5] for x in res_pts], dtype=bool).reshape(n_w, n_t)
        val_g = np.array([x[6] for x in res_pts], dtype=bool).reshape(n_w, n_t)

        both_ok = val_g & p_bbn & p_pgw
        n50_65 = val_g & p_bbn
        reheat_results[m_nm] = {
            "unconstrained_max_n_s": round(float(np.nanmax(ns_g[n50_65])), 5) if np.any(n50_65) else None,
            "unconstrained_max_n_star": round(float(np.nanmax(nstar_g[n50_65])), 3) if np.any(n50_65) else None,
            "pgw_bbn_max_n_s": round(float(np.nanmax(ns_g[both_ok])), 5) if np.any(both_ok) else None,
            "pgw_bbn_min_n_s": round(float(np.nanmin(ns_g[both_ok])), 5) if np.any(both_ok) else None,
            "pgw_bbn_max_n_star": round(float(np.nanmax(nstar_g[both_ok])), 3) if np.any(both_ok) else None,
            "max_delta_neff_in_grid": round(float(np.nanmax(dneff_g[n50_65])), 3) if np.any(n50_65) else None,
            "frac_grid_surviving": round(float(np.mean(both_ok)), 4),
            "grids": {
                "n_star": np.round(nstar_g, 3).tolist(),
                "n_s": np.round(ns_g, 5).tolist(),
                "r_005": np.round(r_g, 6).tolist(),
                "delta_neff_pgw": np.round(dneff_g, 5).tolist(),
                "passes_bbn": p_bbn.tolist(),
                "passes_pgw": p_pgw.tolist(),
            },
        }

    # -------------------------------------------------------------------------
    # D3: Leave-One-CMB-Experiment-Out Jackknife
    # -------------------------------------------------------------------------
    print("[Part D3] Running Leave-One-Experiment-Out CMB jackknife...", flush=True)
    jk_datasets = [
        "Planck18_only_r002_conv",
        "Planck18_BK18_r002_conv",
        "Planck_cut_BK18",
        "ACT_DR6_BK18",
        "SPA_BK18",
        "P_ACT_BK18",
        "Planck_LB_BK18",
        "SPA_BK18_DESI2",
        "P_ACT_LB_BK18",
    ]
    jk_models = ["Starobinsky_R2", "AlphaAttractor_T", "PolyAlphaAttractor_k2", "CurvatureR3_Starobinsky", "InverseExp_IExp"]
    jackknife = []
    for dk in jk_datasets:
        row = {"dataset": dk, "n_s_data": part_a["dataset_summaries"].get(dk, {}).get("n_s_mean")}
        for mid in jk_models:
            sc = part_a["scores_by_dataset"][dk][mid]
            row[mid] = {
                "dlnZ_vs_Starobinsky": sc["dlnZ_vs_Starobinsky"],
                "chi2_eff": sc["chi2_eff"],
                "sigma_vs_peak_1d": sc["sigma_vs_peak_1d"],
            }
        jackknife.append(row)

    # -------------------------------------------------------------------------
    # D4: 200 Synthetic Starobinsky Null Injections + Symbolic Look-Elsewhere
    # -------------------------------------------------------------------------
    n_null = 30 if quick else 200
    print(f"[Part D4] Running {n_null} synthetic Starobinsky null injections & Look-Elsewhere calibration...", flush=True)
    surf_npz = np.load(surf_cache)
    rng = np.random.default_rng(20261213)

    def _load_s(mid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v = surf_npz[f"{mid}__valid"].astype(bool)
        w = surf_npz[f"{mid}__weights"]
        ns_ = surf_npz[f"{mid}__ns"]
        r_ = surf_npz[f"{mid}__r"]
        return ns_[v], r_[v], np.log(np.maximum(w[v], 1e-300)), v

    star_ns, star_r, star_lw, _ = _load_s("Starobinsky_R2")
    pk2_ns, pk2_r, pk2_lw, _ = _load_s("PolyAlphaAttractor_k2")
    iexp_ns, iexp_r, iexp_lw, _ = _load_s("InverseExp_IExp")
    rad_ns, rad_r, rad_lw, _ = _load_s("RadCorr_Plateau")

    # Also build deterministic point bank of all valid symbolic laws for fast Look-Elsewhere null trials!
    top_sym_pts_ns = np.array([r["n_s"] for r in part_b["screen_top30"]], dtype=float)
    top_sym_pts_r = np.array([r["r_005"] for r in part_b["screen_top30"]], dtype=float)
    # Include all 150 symbolic library N*=55 / MAP points if valid
    all_sym_pts = []
    lib = build_symbolic_inflaton_library()
    for row in part_b["screen_top30"]:
        all_sym_pts.append((float(row["n_s"]), float(row["r_005"])))
    for sp, bnd, nsh in lib:
        if nsh == 0:
            ob = solve_inflation_observables(sp, np.array([]), n_star=55.0, compute_running=False)
            if ob.is_valid:
                all_sym_pts.append((ob.n_s, ob.r_005))
    sym_bank_ns = np.array([p[0] for p in all_sym_pts], dtype=float)
    sym_bank_r = np.array([p[1] for p in all_sym_pts], dtype=float)

    # Real observed SPA_BK18_DESI2 + BK18 calibration: sigma_ns = 0.00290, realistic BK18 1D r scatter
    # Sample true Starobinsky realizations with N_* ~ U(50, 60)
    sig_ns_spa = 0.00290
    obs_dlnz_pk2 = part_a["scores_by_dataset"]["SPA_BK18_DESI2"]["PolyAlphaAttractor_k2"]["dlnZ_vs_Starobinsky"]
    obs_dlnz_iexp = part_a["scores_by_dataset"]["SPA_BK18_DESI2"]["InverseExp_IExp"]["dlnZ_vs_Starobinsky"]
    obs_dlnz_rad = part_a["scores_by_dataset"]["SPA_BK18_DESI2"]["RadCorr_Plateau"]["dlnZ_vs_Starobinsky"]
    obs_best_sym_dchi2 = part_a["scores_by_dataset"]["SPA_BK18_DESI2"]["Starobinsky_R2"]["chi2_eff"] - part_b["symbolic_gl_top"][0]["chi2_spa_desi"]

    # Draw r_hat fluctuations centered near true r_* with realistic sigma_r = 0.015 (clipped >= 0) matching BK18 width
    sig_r_bk = 0.015
    dlnz_pk2_null = np.empty(n_null)
    dlnz_iexp_null = np.empty(n_null)
    dlnz_rad_null = np.empty(n_null)
    lee_dchi2_null = np.empty(n_null)
    rng_sym_best = rng.uniform(50.0, 60.0, size=n_null)

    for k in range(n_null):
        ob_t = solve_inflation_observables("Starobinsky_R2", np.array([]), n_star=float(rng_sym_best[k]), compute_running=False)
        ns_hat = ob_t.n_s + rng.normal(0.0, sig_ns_spa)
        r_hat = max(0.0, ob_t.r_005 + rng.normal(0.0, sig_r_bk))

        def _synth_lnz(ns_v: np.ndarray, r_v: np.ndarray, lw_v: np.ndarray) -> tuple[float, float]:
            c2 = ((ns_v - ns_hat) / sig_ns_spa) ** 2 + ((r_v - r_hat) / sig_r_bk) ** 2
            ll = -0.5 * c2
            return float(logsumexp(lw_v + ll)), float(np.min(c2))

        lnz_st, c2_st_min = _synth_lnz(star_ns, star_r, star_lw)
        lnz_p2, _ = _synth_lnz(pk2_ns, pk2_r, pk2_lw)
        lnz_ie, _ = _synth_lnz(iexp_ns, iexp_r, iexp_lw)
        lnz_rd, _ = _synth_lnz(rad_ns, rad_r, rad_lw)

        dlnz_pk2_null[k] = lnz_p2 - lnz_st
        dlnz_iexp_null[k] = lnz_ie - lnz_st
        dlnz_rad_null[k] = lnz_rd - lnz_st

        # Look-Elsewhere max Delta chi2 over the symbolic model bank
        c2_bank = ((sym_bank_ns - ns_hat) / sig_ns_spa) ** 2 + ((sym_bank_r - r_hat) / sig_r_bk) ** 2
        lee_dchi2_null[k] = max(0.0, c2_st_min - float(np.min(c2_bank)))

    null_summary = {
        "n_null": n_null,
        "sigma_ns_sim": sig_ns_spa,
        "sigma_r_sim": sig_r_bk,
        "PolyAlphaAttractor_k2": {
            "observed_dlnZ": obs_dlnz_pk2,
            "null_median": round(float(np.median(dlnz_pk2_null)), 3),
            "null_q95": round(float(np.percentile(dlnz_pk2_null, 95)), 3),
            "p_val_exceed": round(float(np.mean(dlnz_pk2_null >= obs_dlnz_pk2)), 4),
            "samples": np.round(dlnz_pk2_null, 4).tolist(),
        },
        "InverseExp_IExp": {
            "observed_dlnZ": obs_dlnz_iexp,
            "null_median": round(float(np.median(dlnz_iexp_null)), 3),
            "null_q95": round(float(np.percentile(dlnz_iexp_null, 95)), 3),
            "p_val_exceed": round(float(np.mean(dlnz_iexp_null >= obs_dlnz_iexp)), 4),
            "samples": np.round(dlnz_iexp_null, 4).tolist(),
        },
        "RadCorr_Plateau": {
            "observed_dlnZ": obs_dlnz_rad,
            "null_median": round(float(np.median(dlnz_rad_null)), 3),
            "null_q95": round(float(np.percentile(dlnz_rad_null, 95)), 3),
            "p_val_exceed": round(float(np.mean(dlnz_rad_null >= obs_dlnz_rad)), 4),
            "samples": np.round(dlnz_rad_null, 4).tolist(),
        },
        "symbolic_look_elsewhere": {
            "n_bank_laws": len(sym_bank_ns),
            "observed_max_dchi2": round(float(obs_best_sym_dchi2), 3),
            "null_median_max_dchi2": round(float(np.median(lee_dchi2_null)), 3),
            "null_q95_max_dchi2": round(float(np.percentile(lee_dchi2_null, 95)), 3),
            "look_elsewhere_p_val": round(float(np.mean(lee_dchi2_null >= obs_best_sym_dchi2)), 4),
            "samples": np.round(lee_dchi2_null, 4).tolist(),
        },
    }

    dt = time.perf_counter() - t0
    out = {
        "runtime_sec": round(dt, 2),
        "D1_tau_illusion": {
            "SPA_BK18_correlations": _corr_row(spa_ec),
            "P_ACT_BK18_correlations": _corr_row(pact_ec),
            "tau_prior_sweep_mcmc": tau_sweep_mcmc,
            "analytic_ridge": {
                "tau_grid": np.round(tau_grid_line, 4).tolist(),
                "cond_ns_mean": ridge_ns_mean,
                "cond_ns_std": round(ridge_ns_std, 5),
                "planck_tau_chi2_penalty": ridge_tau_chi2_penalty,
            },
        },
        "D2_reheating_pincer": {
            "w_re_grid": np.round(w_grid, 4).tolist(),
            "log10_T_re_GeV_grid": np.round(log10_tre_grid, 4).tolist(),
            "models": reheat_results,
        },
        "D3_leave_one_cmb_out": jackknife,
        "D4_synthetic_starobinsky_nulls": null_summary,
    }
    _save_json(cache_path, out)
    print(f"[Part D] Finished Red-Team Battery in {dt:.1f}s.", flush=True)
    return out


# =============================================================================
# Publication-Grade Figures (5 Multi-Panel PNG Charts)
# =============================================================================

def make_figures(part_a: dict, part_b: dict, part_c: dict, part_d: dict) -> list[str]:
    _set_pub_style()
    arch = InflationArchive(ROOT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    # -------------------------------------------------------------------------
    # Figure 1: Iconic (n_s, r_005) Cosmic Inflation Arena & Bayesian Leaderboard
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Empirical 68%/95% contours from archive npz grids (dchi2 = 2.30, 6.18)
    ns_g = arch.ns_grid_r
    r_g = arch.r_grid
    NS_M, R_M = np.meshgrid(ns_g, r_g, indexing="ij")
    contour_defs = [
        ("Planck18_BK18_r002_conv", "#7f8c8d", "-", "Planck18 + BK18", 0.16),
        ("P_ACT_BK18", "#2980b9", "--", "P-ACT + BK18", 0.12),
        ("SPA_BK18", "#e67e22", "-", "SPA (SPT+P18+ACT) + BK18", 0.18),
        ("SPA_BK18_DESI2", "#c0392b", "-", "SPA + BK18 + DESI DR2", 0.25),
        ("P_ACT_LB_BK18", "#8e44ad", ":", "P-ACT + LB + BK18", 0.12),
    ]
    legend_handles = []
    for key, col, ls, lbl, alpha_f in contour_defs:
        logl = np.asarray(arch.npz[f"logL_{key}"], dtype=float)
        dchi2 = -2.0 * logl
        dchi2 = np.where(np.isfinite(dchi2), dchi2, 999.0)
        if key in ("Planck18_BK18_r002_conv", "SPA_BK18_DESI2"):
            ax1.contourf(NS_M, R_M, dchi2, levels=[0.0, 2.30, 6.18], colors=[col, col], alpha=[alpha_f, alpha_f * 0.45])
        ax1.contour(NS_M, R_M, dchi2, levels=[2.30, 6.18], colors=[col], linestyles=[ls, ls], linewidths=[2.1, 1.2])
        legend_handles.append(Patch(facecolor=col, edgecolor=col, alpha=0.5, label=lbl))

    # Theory N_* in [50, 60] bands & lines
    n_line = np.linspace(50.0, 60.0, 22)
    def _track(model_nm: str, params: list[float]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for nv in n_line:
            ob = solve_inflation_observables(model_nm, np.array(params), n_star=float(nv), compute_running=False)
            if ob.is_valid:
                xs.append(ob.n_s)
                ys.append(ob.r_005)
        return np.array(xs), np.array(ys)

    star_x, star_y = _track("Starobinsky_R2", [])
    ax1.plot(star_x, star_y, color="#1b7837", lw=3.2, zorder=8)
    ax1.scatter([star_x[0], star_x[-1]], [star_y[0], star_y[-1]], color="#1b7837", s=[38, 65], zorder=9)
    ax1.annotate(r"Starobinsky $R^2$ / Higgs" + "\n" + r"($N_*=50\to 60$)", xy=(star_x[8], star_y[8]), xytext=(0.9555, 0.0115),
                 color="#1b7837", fontweight="bold", fontsize=8.8, arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.1))

    # Other iconic theory tracks
    tracks_extra = [
        ("AlphaAttractor_T", [1.0], "#16a085", "-", r"T-Model ($\alpha=1$)"),
        ("PolyAlphaAttractor_k2", [3.162], "#d35400", "-", r"Poly-$\alpha$ ($k=2$)"),
        ("CurvatureR3_Starobinsky", [-1.2e-3], "#27ae60", "-.", r"$R+R^2+\delta R^3$"),
        ("RadCorr_Plateau", [0.009], "#2ecc71", "--", r"Quantum-Tilted Plateau"),
        ("InverseExp_IExp", [2.512], "#b03a2e", "-", r"Inverse-Exp $e^{-\alpha/\phi}$"),
        ("Natural_Axion", [7.0], "#5b2c6f", ":", r"Natural Axion"),
        ("Hilltop_Quartic", [12.0], "#34495e", "-.", r"Quartic Hilltop"),
    ]
    for mnm, mp, mc, mls, mlbl in tracks_extra:
        tx, ty = _track(mnm, mp)
        if len(tx) > 2:
            ax1.plot(tx, ty, color=mc, ls=mls, lw=2.0, label=mlbl, zorder=7)
            ax1.scatter([tx[-1]], [ty[-1]], color=mc, s=36, zorder=8)

    # Mark chaotic phi^2 outside r-axis cleanly with arrow (placed in clean mid-left whitespace)
    ax1.annotate(r"Quadratic $\phi^2$ ($r\approx 0.13$)" + "\n" + r"EXCLUDED $>10\sigma$", xy=(0.9628, 0.0492), xytext=(0.9528, 0.0255),
                 color="#555555", fontsize=8.3, arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))

    # Plot top Symbolic Discovery winner
    sym_top = part_b["symbolic_gl_top"][0]
    ax1.scatter([sym_top["n_s"]], [sym_top["r_005"]], marker="*", s=220, color="#f1c40f", edgecolor="#111111", lw=1.0, zorder=12,
                label=f"Symbolic Winner: {sym_top['expr']}")

    ax1.set_xlim(0.952, 0.985)
    ax1.set_ylim(0.0, 0.050)
    ax1.set_xlabel(r"Scalar Spectral Index $n_s$ ($k_* = 0.05\,\mathrm{Mpc}^{-1}$)")
    ax1.set_ylabel(r"Tensor-to-Scalar Ratio $r_{0.05}$")
    ax1.set_title("Cosmic Inflation Frontier: Empirical Contours vs. Theory")
    leg1 = ax1.legend(handles=legend_handles, loc="upper left", frameon=True, framealpha=0.92, title="68% & 95% CMB Archives", fontsize=7.8)
    ax1.add_artist(leg1)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B: Diverging dlnZ leaderboard across P18+BK18 vs SPA+BK18+DESI2
    bench_order = [
        "PolyAlphaAttractor_k2",
        "InverseExp_IExp",
        "PolyAlphaAttractor_k1",
        "RadCorr_Plateau",
        "PolyAlphaAttractor_k4",
        "CurvatureR3_Starobinsky",
        "Hilltop_Quartic",
        "Starobinsky_R2",
        "AlphaAttractor_T",
        "AlphaAttractor_E",
        "Natural_Axion",
        "Monomial_PhiP",
    ]
    labels_b = [next(c.label for c in INFLATION_BENCHMARK_MODELS if c.model_id == m) for m in bench_order]
    y_pos = np.arange(len(bench_order))[::-1]
    h_b = 0.25
    d_p18 = [part_a["scores_by_dataset"]["Planck18_BK18_r002_conv"][m]["dlnZ_vs_Starobinsky"] for m in bench_order]
    d_spa = [part_a["scores_by_dataset"]["SPA_BK18"][m]["dlnZ_vs_Starobinsky"] for m in bench_order]
    d_spd = [part_a["scores_by_dataset"]["SPA_BK18_DESI2"][m]["dlnZ_vs_Starobinsky"] for m in bench_order]

    ax2.barh(y_pos + h_b, d_p18, height=h_b, color="#7f8c8d", alpha=0.85, label="Planck18 + BK18")
    ax2.barh(y_pos, d_spa, height=h_b, color="#e67e22", alpha=0.88, label="SPA + BK18 (CMB-only)")
    ax2.barh(y_pos - h_b, d_spd, height=h_b, color="#c0392b", alpha=0.92, label="SPA + BK18 + DESI DR2")
    ax2.axvline(0.0, color="#1b7837", lw=1.6, ls="--")
    ax2.axvline(+2.5, color="#c0392b", lw=1.0, ls=":")
    ax2.axvline(-2.5, color="#555555", lw=1.0, ls=":")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_b, fontsize=8.3)
    ax2.set_xlim(-6.5, 4.2)
    ax2.set_xlabel(r"Bayes Factor $\Delta \ln Z$ Relative to Starobinsky $R^2$")
    ax2.set_title(r"Bayesian Evidence Shift: P18 $\to$ SPA $\to$ SPA+DESI2")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.tight_layout()
    p1 = OUT_DIR / "fig1_r_ns_inflation_arena.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # -------------------------------------------------------------------------
    # Figure 2: Autonomous Symbolic Potential Discovery & Quantum Mukhanov-Sasaki
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8))

    top30 = part_b["screen_top30"]
    c2_0p = [r["chi2_spa_desi"] for r in top30 if r["n_shape"] == 0]
    c2_1p = [r["chi2_spa_desi"] for r in top30 if r["n_shape"] == 1]
    ax1.scatter(np.zeros(len(c2_0p)) + np.linspace(-0.08, 0.08, len(c2_0p)) if c2_0p else [], c2_0p,
                color="#2980b9", s=60, alpha=0.85, label="Symbolic 0-Param Laws")
    ax1.scatter(np.ones(len(c2_1p)) + np.linspace(-0.08, 0.08, len(c2_1p)) if c2_1p else [], c2_1p,
                color="#c0392b", s=70, alpha=0.88, marker="D", label="Symbolic 1-Param Laws")
    star_c2 = part_a["scores_by_dataset"]["SPA_BK18_DESI2"]["Starobinsky_R2"]["chi2_eff"]
    ax1.scatter([0.0], [star_c2], color="#1b7837", s=160, marker="s", edgecolor="#111111", zorder=10,
                label=rf"Starobinsky $R^2$ ($\chi^2={star_c2:.2f}$)")

    top0_gl = [r for r in part_b["symbolic_gl_top"] if r["n_shape"] == 0][:2]
    top1_gl = [r for r in part_b["symbolic_gl_top"] if r["n_shape"] == 1][:2]
    for i_r, r_row in enumerate(top0_gl):
        ax1.annotate(
            f"{r_row['expr']}\n(lnZ={r_row['gl_scores']['SPA_BK18_DESI2']['lnZ']:.2f})",
            xy=(0.0, float(r_row["chi2_spa_desi"])),
            xytext=(0.12, 0.85 + 0.95 * i_r),
            fontsize=7.6,
            arrowprops=dict(arrowstyle="->", lw=0.9, color="#2980b9"),
        )
    for i_r, r_row in enumerate(top1_gl):
        ax1.annotate(
            f"{r_row['expr']}\n(lnZ={r_row['gl_scores']['SPA_BK18_DESI2']['lnZ']:.2f})",
            xy=(1.0, float(r_row["chi2_spa_desi"])),
            xytext=(0.55, 0.45 + 0.95 * i_r),
            fontsize=7.6,
            arrowprops=dict(arrowstyle="->", lw=0.9, color="#c0392b"),
        )

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["0 Free Shape Params (0p)", "1 Free Shape Param (1p)"])
    ax1.set_xlim(-0.35, 1.45)
    ax1.set_ylim(-0.2, min(14.0, max(c2_0p + c2_1p + [star_c2]) + 1.8))
    ax1.set_ylabel(r"Effective $\chi^2$ on SPA + BK18 + DESI DR2")
    ax1.set_title(f"Autonomous Inflaton Discovery ({part_b['n_symbolic_valid']}/{part_b['n_symbolic_total']} Valid Laws)")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Inset showing V(phi)/V_* profiles
    ax_in = ax1.inset_axes([0.36, 0.43, 0.58, 0.34])
    for nm, prof in part_b["potential_profiles"].items():
        col_p = "#1b7837" if "Starobinsky" in nm else ("#2980b9" if "SYM0" in nm else "#c0392b")
        ax_in.plot(prof["dphi_from_end"], prof["v_norm"], color=col_p, lw=1.7, label=prof["expr"])
        ax_in.axvline(prof["dphi_star"], color=col_p, ls=":", lw=1.0)
    ax_in.set_xlabel(r"$|\phi - \phi_{\rm end}|\,[M_{\rm Pl}]$", fontsize=7.5)
    ax_in.set_ylabel(r"$V(\phi)/V_*$", fontsize=7.5)
    ax_in.set_title(r"Plateau vs. Steeper Roll $V(\phi)$", fontsize=8.0)
    ax_in.tick_params(labelsize=7.0)
    ax_in.set_ylim(0.0, 1.45)
    ax_in.legend(loc="upper left", fontsize=6.4, frameon=True)

    # Panel B: Exact Bunch-Davies Mukhanov-Sasaki quantum trajectory (aligned on N_rem)
    ms_st = part_b["mukhanov_sasaki"]["Starobinsky_R2"]
    ms_pk = part_b["mukhanov_sasaki"]["PolyAlphaAttractor_k2"]
    ax2.semilogy(ms_st["n_before_end"], ms_st["pr_over_hpiv2"], color="#1b7837", lw=2.5,
                 label=rf"Starobinsky $|\mathcal{{R}}_k|^2$ (MS $n_s={ms_st['ms_n_s']:.5f}$, KG $\Delta={ms_st['abs_diff_ns']:.1e}$)")
    ax2.semilogy(ms_st["n_before_end"], ms_st["ph_over_hpiv2"], color="#1b7837", lw=1.8, ls="--",
                 label=rf"Starobinsky Tensor $|h_k|^2$ ($r={ms_st['ms_r']:.5f}$)")
    ax2.semilogy(ms_pk["n_before_end"], ms_pk["pr_over_hpiv2"], color="#d35400", lw=2.3,
                 label=rf"Poly-$\alpha$ ($k=2$) $|\mathcal{{R}}_k|^2$ (MS $n_s={ms_pk['ms_n_s']:.5f}$)")
    ax2.semilogy(ms_pk["n_before_end"], ms_pk["ph_over_hpiv2"], color="#d35400", lw=1.6, ls="--",
                 label=rf"Poly-$\alpha$ Tensor $|h_k|^2$ ($r={ms_pk['ms_r']:.5f}$)")

    ax2.axvline(55.0, color="#111111", ls=":", lw=1.6)
    n_st_arr = np.asarray(ms_st["n_before_end"], dtype=float)
    idx_55 = int(np.argmin(np.abs(n_st_arr - 55.0)))
    ax2.annotate(r"Horizon Crossing $k = aH$ ($N_* = 55$)" + "\n" + r"Quantum $\to$ Classical Freeze-out",
                 xy=(55.0, ms_st["pr_over_hpiv2"][idx_55]),
                 xytext=(53.4, ms_st["pr_over_hpiv2"][idx_55] * 25.0),
                 fontsize=8.3, arrowprops=dict(arrowstyle="->", color="#111111", lw=1.2))
    ax2.invert_xaxis()
    ax2.set_xlabel(r"$e$-folds Before Inflation Ends ($N_{\rm rem}$)")
    ax2.set_ylabel(r"Normalized Vacuum Variance $\mathcal{P}(k) / (H_{\rm cross}/M_{\rm Pl})^2$")
    ax2.set_title("Bunch-Davies Quantum Fluctuations Freezing Into Cosmic Seeds")
    ax2.legend(loc="lower left", frameon=True, fontsize=7.6)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_symbolic_inflaton_discovery_and_ms.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # -------------------------------------------------------------------------
    # Figure 3: Quantum-to-Galaxy Macro Bridge (S8, P(k) tilt, Running alpha_s)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.7))
    k_vec = np.array(part_b["pk_k_h_mpc"], dtype=float)
    ratio_styles = [
        ("Starobinsky_SPA_logA", "#1b7837", "-", "Starobinsky (ns=0.9649, alpha=-0.0006)"),
        ("PolyAlphaAttractor_k2", "#d35400", "-", "Poly-alpha k=2 (ns=0.9723)"),
        ("InverseExp_IExp_N55", "#b03a2e", "--", "Inverse-Exp (ns=0.9752)"),
        ("SPA_BK_DESI_Central", "#2980b9", "-.", "SPA+DESI2 Central (ns=0.9728)"),
        ("P_ACT_LB_Running_Pos", "#8e44ad", "-", "P-ACT-LB Running (ns=0.9741, alpha=+0.0063)"),
    ]
    for snm, col, ls, lbl in ratio_styles:
        if snm in part_b["pk_tilt_ratios"]:
            ax1.semilogx(k_vec, part_b["pk_tilt_ratios"][snm], color=col, ls=ls, lw=2.3, label=lbl)
    ax1.axhline(1.0, color="#444444", lw=1.0, ls=":")
    ax1.axvspan(0.05, 0.35, color="#f39c12", alpha=0.14, label=r"Galaxy Cluster $\sigma_8$ Scale ($8\,h^{-1}\,\mathrm{Mpc}$)")
    ax1.set_xlabel(r"Comoving Wavenumber $k\,[h\,\mathrm{Mpc}^{-1}]$")
    ax1.set_ylabel(r"Primordial Power Ratio $P_{\mathcal{R}}(k) / P_{\mathcal{R}}^{\mathrm{Starobinsky}}(k)$")
    ax1.set_title(r"Micro-to-Macro Bridge: Inflaton Tilt $\to$ Small-Scale Galaxy Power")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.8)

    # Panel B: Running alpha_s contours (P_ACT_LB_nrun vs Planck_LB_nrun) + S8 annotations
    ns_nrun = arch.ns_grid_nrun
    al_nrun = arch.alpha_s_grid
    NS_N, AL_N = np.meshgrid(ns_nrun, al_nrun, indexing="ij")
    for nk, col, ls, lbl in [
        ("Planck_LB_nrun", "#7f8c8d", "-", "Planck + LB (nrun)"),
        ("P_ACT_nrun", "#2980b9", "--", "P-ACT (nrun)"),
        ("P_ACT_LB_nrun", "#8e44ad", "-", "P-ACT + LB (nrun)"),
    ]:
        dchi2_nr = np.where(np.isfinite(arch.npz[f"logL_{nk}"]), -2.0 * arch.npz[f"logL_{nk}"], 999.0)
        if nk == "P_ACT_LB_nrun":
            ax2.contourf(NS_N, AL_N, dchi2_nr, levels=[0.0, 2.30, 6.18], colors=[col, col], alpha=[0.22, 0.10])
        ax2.contour(NS_N, AL_N, dchi2_nr, levels=[2.30, 6.18], colors=[col], linestyles=[ls, ls], linewidths=[2.0, 1.2])
        ax2.plot([], [], color=col, ls=ls, lw=2.0, label=lbl)

    # Plot inflation models' (n_s, alpha_s) & annotate Poisson S8
    gb_map = {g["scenario"]: g for g in part_b["growth_bridge"]}
    mod_markers = [
        ("Starobinsky_R2", "Starobinsky_SPA_logA", "#1b7837", "s", r"Starobinsky $R^2$"),
        ("PolyAlphaAttractor_k2", "PolyAlphaAttractor_k2", "#d35400", "^", r"Poly-$\alpha$ ($k=2$)"),
        ("InverseExp_IExp", "InverseExp_IExp_N55", "#b03a2e", "D", r"Inverse-Exp"),
    ]
    for mid, gkey, col, mk, lbl in mod_markers:
        ev = part_a["nrun_model_eval"][mid]["P_ACT_LB_nrun"]
        s8v = gb_map[gkey]["S8"]
        c2v = gb_map[gkey]["chi2_RSD_24"]
        ax2.scatter([ev["map_n_s"]], [ev["map_alpha_s"]], color=col, marker=mk, s=95, edgecolor="#111111", zorder=10,
                    label=rf"{lbl} ($S_8={s8v:.3f}, \chi^2_{{\mathrm{{RSD}}}}={c2v:.1f}$)")

    ax2.axhline(0.0, color="#333333", ls=":", lw=1.0)
    ax2.set_xlim(0.956, 0.984)
    ax2.set_ylim(-0.015, 0.022)
    ax2.set_xlabel(r"Scalar Spectral Index $n_s$")
    ax2.set_ylabel(r"Running of Spectral Index $\alpha_s = \mathrm{d}n_s/\mathrm{d}\ln k$")
    ax2.set_title(r"Running Tilt $\alpha_s$ & Poisson $S_8$ / RSD Growth ($N=24$)")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.6)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_quantum_to_galaxy_growth_bridge.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # -------------------------------------------------------------------------
    # Figure 4: Cross-Horizon Dark-Energy <-> Inflation Synthesis
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.9))
    full_suite = part_c["suites"]["SPA_BK18+DESI2+Dovekie+CC+RSD"]
    m_order = ["LCDM", "SR_Best_0p", "DS_Noon_Thawing", "SR_Best_1p", "w0waCDM"]
    m_colors = {
        "LCDM": "#7f8c8d",
        "SR_Best_0p": "#2980b9",
        "DS_Noon_Thawing": "#8e44ad",
        "SR_Best_1p": "#1b7837",
        "w0waCDM": "#e67e22",
    }
    m_labels = {
        "LCDM": r"$\Lambda$CDM (Standard Cosmology)",
        "SR_Best_0p": r"Cycle 4 Sym-0p $(1+z)^{e^{-(1+z)}}$",
        "DS_Noon_Thawing": r"Cycle 4 Dark-Sector Noon Thawing",
        "SR_Best_1p": r"Cycle 4 Sym-1p $(p/(1+z))^{1+z}/p$",
        "w0waCDM": r"CPL $w_0 w_a$CDM",
    }

    ax1.axvspan(0.9619, 0.9681, color="#1b7837", alpha=0.18, label=r"Starobinsky $R^2$ Theory Band ($N_*\in[50,60]$)")
    ax1.axvline(0.9649, color="#1b7837", lw=1.6, ls="--")

    for mid in m_order:
        r = full_suite[mid]
        ns_m = r["derived"]["n_s"]["mean"]
        ns_s = r["derived"]["n_s"]["std"]
        om_m = r["derived"]["Omega_m"]["mean"]
        om_s = r["derived"]["Omega_m"]["std"]
        s8_m = r["derived"]["S8"]["mean"]
        sig_st = r["starobinsky_compat"]["sigma_to_starobinsky_band"]
        ax1.errorbar([ns_m], [om_m], xerr=[ns_s], yerr=[om_s], fmt="o", markersize=8.5, capsize=4, lw=2.0,
                     color=m_colors[mid], label=f"{m_labels[mid]} ($S_8={s8_m:.3f}, {sig_st:.1f}\\sigma$ to $R^2$)")

    ax1.annotate("Dark Energy Evolving Away\nFrom Cosmological Constant\nRESCUES Starobinsky $R^2$!",
                 xy=(full_suite["SR_Best_1p"]["derived"]["n_s"]["mean"], full_suite["SR_Best_1p"]["derived"]["Omega_m"]["mean"]),
                 xytext=(0.9585, 0.340), fontsize=8.4, fontweight="bold", color="#b03a2e",
                 arrowprops=dict(arrowstyle="->", color="#b03a2e", lw=1.4))
    ax1.set_xlim(0.9575, 0.9785)
    ax1.set_ylim(0.264, 0.355)
    ax1.set_xlabel(r"Posterior Scalar Spectral Index $n_s$")
    ax1.set_ylabel(r"Present Matter Density $\Omega_m$")
    ax1.set_title("Cross-Horizon Bridge: Late Dark Energy Controls Early $n_s$")
    ax1.legend(loc="lower left", frameon=True, fontsize=7.6)

    # Panel B: Bayesian Evidence dlnZ_vs_LCDM across probes + SN surveys
    suite_names = [
        ("SPA_BK18+DESI2", "SPA + DESI2 (Clean)"),
        ("SPA_BK18+DESI2+Dovekie+CC+RSD", "SPA+DESI2+Dovekie+CC+RSD"),
        ("PACT_BK18+DESI2+Dovekie+CC+RSD", "P-ACT+DESI2+Dovekie+CC+RSD"),
    ]
    x_idx = np.arange(len(suite_names))
    bar_models = ["SR_Best_0p", "DS_Noon_Thawing", "SR_Best_1p", "w0waCDM"]
    w_b = 0.19
    for j, bm in enumerate(bar_models):
        vals = [part_c["suites"][sk][bm]["dlnZ_vs_LCDM"] for sk, _ in suite_names]
        errs = [part_c["suites"][sk][bm]["logZ_err"] for sk, _ in suite_names]
        ax2.bar(x_idx + (j - 1.5) * w_b, vals, width=w_b, yerr=errs, capsize=3, color=m_colors[bm], alpha=0.9, label=m_labels[bm])

    ax2.axhline(0.0, color="#111111", lw=1.4, ls="--")
    ax2.axhline(2.5, color="#1b7837", lw=1.0, ls=":")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([sl for _, sl in suite_names], fontsize=8.4)
    ax2.set_ylabel(r"Joint Early+Late Bayes Factor $\Delta\ln Z$ vs. $\Lambda$CDM")
    ax2.set_title("Joint Multi-Messenger Evidence Across Early CMB + Late Probes")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.6)

    fig.tight_layout()
    p4 = OUT_DIR / "fig4_cross_horizon_de_inflation_bridge.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # -------------------------------------------------------------------------
    # Figure 5: 4-Pronged Adversarial Red-Team Forensics
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.6))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) tau_reio illusion ridge + MCMC sweeps
    ridge = part_d["D1_tau_illusion"]["analytic_ridge"]
    tg = np.array(ridge["tau_grid"], dtype=float)
    ns_r_m = np.array(ridge["cond_ns_mean"], dtype=float)
    ns_r_s = float(ridge["cond_ns_std"])
    ax_a.fill_between(tg, ns_r_m - ns_r_s, ns_r_m + ns_r_s, color="#2980b9", alpha=0.22, label=r"Analytic $1\sigma$ Ridge ($n_s \mid \tau$)")
    ax_a.plot(tg, ns_r_m, color="#2980b9", lw=2.0)
    sw = part_d["D1_tau_illusion"]["tau_prior_sweep_mcmc"]
    ax_a.errorbar([x["tau_post_mean"] for x in sw], [x["n_s_mean"] for x in sw],
                  xerr=[x["tau_post_std"] for x in sw], yerr=[x["n_s_std"] for x in sw],
                  fmt="o", color="#c0392b", markersize=7, capsize=4, lw=1.8, label="MCMC Prior-Swap Runs (SPA+DESI2)")
    ax_a.axhspan(0.9619, 0.9681, color="#1b7837", alpha=0.18, label=r"Starobinsky $R^2$ Band")
    ax_a.axvline(0.054, color="#555555", ls="--", lw=1.2, label=r"Planck low-$\ell$ EE ($\tau=0.054$)")
    ax_a.text(0.072, 0.9648, r"Higher $\tau$ WORSENS $n_s$ ($2.6\sigma$)" + "\n" + r"Lowering $n_s$ needs $\tau<0.025$ (excluded)",
              fontsize=8.0, color="#1b7837", fontweight="bold",
              bbox=dict(boxstyle="round", fc="white", alpha=0.88, ec="#1b7837"))
    ax_a.set_xlabel(r"Reionization Optical Depth $\tau_{\rm reio}$")
    ax_a.set_ylabel(r"Scalar Spectral Index $n_s$")
    ax_a.set_title(r"Red-Team D1: Optical Depth ($\tau_{\rm reio}$) Fails to Rescue $R^2$")
    ax_a.legend(loc="upper left", frameon=True, fontsize=7.6)

    # (b) Reheating (w_re, log10 T_re) Pincer for Starobinsky_R2
    rh = part_d["D2_reheating_pincer"]
    wg = np.array(rh["w_re_grid"], dtype=float)
    tg_r = np.array(rh["log10_T_re_GeV_grid"], dtype=float)
    WG, TG_R = np.meshgrid(wg, tg_r, indexing="ij")
    st_g = rh["models"]["Starobinsky_R2"]["grids"]
    ns_mat = np.array(st_g["n_s"], dtype=float)
    nstar_mat = np.array(st_g["n_star"], dtype=float)
    dneff_mat = np.array(st_g["delta_neff_pgw"], dtype=float)
    cf = ax_b.contourf(WG, TG_R, ns_mat, levels=np.linspace(0.955, 0.971, 17), cmap="YlGnBu", extend="both")
    plt.colorbar(cf, ax=ax_b, label=r"Starobinsky $n_s(w_{\rm re}, T_{\rm re})$")
    # Constant N_* contours for physical intuition
    cs_n = ax_b.contour(WG, TG_R, nstar_mat, levels=[50.0, 55.0, 60.0], colors=["#333333"], linewidths=[0.9], linestyles=[":"])
    ax_b.clabel(cs_n, fmt={50.0: "N=50", 55.0: "N=55", 60.0: "N=60"}, fontsize=7.5)
    # PGW Delta N_eff = 0.30 boundary + shading/hatching
    ax_b.contour(WG, TG_R, dneff_mat, levels=[0.30], colors=["#c0392b"], linewidths=[2.4], linestyles=["-"])
    ax_b.contourf(WG, TG_R, np.log10(np.maximum(dneff_mat, 1e-6)), levels=[np.log10(0.30), 6.0], colors=["#c0392b"], hatches=["////"], alpha=0.18)
    # BBN floor T_re >= 4 MeV (log10(0.004) = -2.398)
    ax_b.axhline(np.log10(0.004), color="#111111", lw=1.8, ls="--")
    ax_b.text(0.42, 4.5, r"PGW $\Delta N_{\rm eff} > 0.30$" + "\nBBN EXCLUDED", color="#c0392b", fontweight="bold", fontsize=8.5,
              bbox=dict(boxstyle="round", fc="white", alpha=0.88, ec="#c0392b"))
    max_pgw_ns = rh["models"]["Starobinsky_R2"]["pgw_bbn_max_n_s"]
    max_pgw_str = f"{max_pgw_ns:.4f}" if max_pgw_ns is not None else "N/A"
    ax_b.set_xlabel(r"Reheating Equation of State $w_{\rm re}$")
    ax_b.set_ylabel(r"$\log_{10}(T_{\rm re}\,/\,\mathrm{GeV})$")
    ax_b.set_title(rf"Red-Team D2: Reheating+PGW Pincer (Max Starobinsky $n_s={max_pgw_str}$)")

    # (c) Leave-One-Experiment-Out Jackknife
    jk = part_d["D3_leave_one_cmb_out"]
    x_jk = np.arange(len(jk))
    jk_labels = [row["dataset"].replace("_r002_conv", "").replace("_", "\n") for row in jk]
    for mid, col, mk, lbl in [
        ("AlphaAttractor_T", "#16a085", "o", "T-Model"),
        ("CurvatureR3_Starobinsky", "#27ae60", "^", r"$R+R^2+\delta R^3$"),
        ("PolyAlphaAttractor_k2", "#d35400", "s", r"Poly-$\alpha$ ($k=2$)"),
        ("InverseExp_IExp", "#b03a2e", "D", r"Inverse-Exp"),
    ]:
        ys = [row[mid]["dlnZ_vs_Starobinsky"] for row in jk]
        ax_c.plot(x_jk, ys, color=col, marker=mk, lw=2.0, markersize=6, label=lbl)
    ax_c.axhline(0.0, color="#1b7837", lw=1.5, ls="--")
    ax_c.axhline(2.5, color="#c0392b", lw=1.0, ls=":")
    ax_c.set_xticks(x_jk)
    ax_c.set_xticklabels(jk_labels, fontsize=7.0)
    ax_c.set_ylabel(r"$\Delta \ln Z$ vs. Starobinsky $R^2$")
    ax_c.set_title("Red-Team D3: Leave-One-CMB-Experiment-Out Jackknife")
    ax_c.legend(loc="upper left", frameon=True, fontsize=7.6)

    # (d) Synthetic Starobinsky Null Injections + Look-Elsewhere
    d4 = part_d["D4_synthetic_starobinsky_nulls"]
    s_pk2 = np.array(d4["PolyAlphaAttractor_k2"]["samples"], dtype=float)
    s_ie = np.array(d4["InverseExp_IExp"]["samples"], dtype=float)
    ax_d.hist(s_pk2, bins=22, alpha=0.62, color="#d35400", edgecolor="white", label=rf"Null $\Delta\ln Z$ Poly-$\alpha$ k=2 (p={d4['PolyAlphaAttractor_k2']['p_val_exceed']:.3f})")
    ax_d.hist(s_ie, bins=22, alpha=0.45, color="#8e44ad", edgecolor="white", label=rf"Null $\Delta\ln Z$ Inverse-Exp (p={d4['InverseExp_IExp']['p_val_exceed']:.3f})")
    ax_d.axvline(d4["PolyAlphaAttractor_k2"]["observed_dlnZ"], color="#d35400", lw=2.5, ls="--",
                 label=rf"Obs. SPA+DESI2 Poly-$\alpha$ k=2 ($\Delta\ln Z={d4['PolyAlphaAttractor_k2']['observed_dlnZ']:.2f}$)")
    ax_d.axvline(d4["InverseExp_IExp"]["observed_dlnZ"], color="#8e44ad", lw=2.2, ls=":",
                 label=rf"Obs. SPA+DESI2 Inverse-Exp ($\Delta\ln Z={d4['InverseExp_IExp']['observed_dlnZ']:.2f}$)")
    lee = d4["symbolic_look_elsewhere"]
    ax_d.text(0.03, 0.94,
              f"150-Law Look-Elsewhere:\nObs max dchi2 = {lee['observed_max_dchi2']:.2f}\nNull 95% dchi2 = {lee['null_q95_max_dchi2']:.2f}\nGlobal LEE p = {lee['look_elsewhere_p_val']:.3f}",
              transform=ax_d.transAxes, va="top", fontsize=7.8,
              bbox=dict(boxstyle="round", fc="#fdfefe", ec="#555555", alpha=0.9))
    ax_d.set_xlabel(r"Simulated $\Delta \ln Z$ Relative to True Starobinsky $R^2$ Universe")
    ax_d.set_ylabel("Null Realizations")
    ax_d.set_title(f"Red-Team D4: {d4['n_null']} True-Starobinsky Null Injections + LEE")
    ax_d.legend(loc="upper right", frameon=True, fontsize=7.2)

    fig.tight_layout()
    p5 = OUT_DIR / "fig5_redteam_tau_reheating_and_nulls.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 06: Cosmic Inflation & Micro-to-Macro Bridge")
    parser.add_argument("--quick", action="store_true", help="Run compact smoke-test resolution")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing cache files")
    parser.add_argument("--stage", choices=["all", "A", "B", "C", "D", "plots"], default="all")
    args = parser.parse_args()

    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    part_a = run_part_a(quick=args.quick, fresh=args.fresh and args.stage in ("all", "A"))
    if args.stage == "A":
        return

    part_b = run_part_b(part_a, quick=args.quick, fresh=args.fresh and args.stage in ("all", "B"))
    if args.stage == "B":
        return

    part_c = run_part_c(quick=args.quick, fresh=args.fresh and args.stage in ("all", "C"))
    if args.stage == "C":
        return

    part_d = run_part_d(part_a, part_b, quick=args.quick, fresh=args.fresh and args.stage in ("all", "D"))
    if args.stage == "D":
        return

    plots = make_figures(part_a, part_b, part_c, part_d)
    total_dt = time.perf_counter() - t_start

    scorecard = {
        "experiment": "exp06_inflation_quantum_to_cosmos",
        "quick_mode": bool(args.quick),
        "total_runtime_sec": round(total_dt, 2),
        "part_a": part_a,
        "part_b": part_b,
        "part_c": part_c,
        "part_d": part_d,
        "figures": plots,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\n[DONE] Experiment 06 completed in {total_dt:.1f}s -> {OUT_DIR / 'scorecard.json'}", flush=True)


if __name__ == "__main__":
    main()
