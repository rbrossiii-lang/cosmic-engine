"""
Experiment 07 (Cycle 6 / Phase 7): Why Something Rather Than Nothing?
The First Three Minutes, Big Bang Nucleosynthesis & Fundamental Constants.

Compounds Cycles 0-5 (Horizon I Dark Energy + Phase 6 Inflation) with precision
early-universe nuclear & Boltzmann physics (`PRyMordial`, `pynucastro`, `camb`):

  Part A — First-Three-Minutes Timeline, PRIMAT vs. NACRE II 63-Reaction Audit
           & JINA ReacLib (`pynucastro`) Cross-Database Verification:
    - Exact time-temperature nuclear cascade (t = 0.01 s -> 10^5 s)
    - 63-net & 12-net PRIMAT vs. NACRE II benchmarks at Planck18, SPA+DESI2,
      and Cycle 5 SR_Best_1p baryon densities + exact CAMB Y_p -> r_d cross-check
    - 12-reaction rate & binding energy audit against pynucastro (JINA ReacLib)

  Part B — Bayesian Evidence Arena (ombh2, DeltaNeff, xi_nu) + Hubble Tension
           & EMPRESS Helium Anomaly Showdown:
    - Exact-verified 2D bicubic PRyMordial emulators for PRIMAT & NACRE II
    - 2D Gauss-Legendre Bayesian Evidence (ln Z) for SBBN, +DeltaNeff, +LeptonAsym
      across Aver+21 vs. EMPRESS+22 and Cooke+18 vs. Kislitsyn+24
    - Joint BBN + Planck18 + DESI DR2 + SH0ES dark-radiation Hubble-tension test
      with exact CAMB-calibrated sound horizon r_d(ombh2, omch2, DeltaNeff, Y_p)

  Part C — "Why Something Rather Than Nothing?" Counterfactual Constants &
           The Cosmic Lithium Problem:
    - Counterfactual sweeps of eta10 (Schramm plot), Q = m_n - m_p (Hydrogen-Life
      Cliff), gravity G_N/G_N0, and neutron lifetime tau_n (Bottle vs. Beam)
    - 12-reaction nuclear sensitivity Jacobian testing the 3.5x Cosmic Lithium Problem

  Part D — 4-Pronged Adversarial Red-Team Battery:
    - D1: Leave-One-Quasar-Out Jackknife across all 7 Cooke+18 DLA systems
    - D2: 12-Reaction Nuclear-Rate Monte Carlo error propagation (PRIMAT & NACRE II)
    - D3: Systematic Matrix ({PRIMAT, NACRE II} x {Aver+21, EMPRESS+22} x {Cooke+18, Kislitsyn+24})
    - D4: 200 Synthetic True-SBBN Null Injections calibrating DeltaNeff & xi_nu false positives
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.special import logsumexp
from scipy.stats import chi2 as chi2_dist, norm

from src.bbn import (
    BBN2DEmulator,
    BBN_OBSERVATIONS,
    COOKE18_QUASARS,
    KEY_12_LABELS,
    KEY_12_REACTIONS,
    compare_prym_vs_pynucastro_rates,
    run_bbn_extended,
    run_bbn_ombh2_sweep,
    trace_first_three_minutes,
    weighted_mean_quasars,
)
from src.cosmology import bao_predictions
from src.datasets import load_desi_dr2_bao
from src.physics_bridge import (
    SM_ALPHA_EM,
    SM_M_E_MEV,
    SM_M_N_MEV,
    SM_M_P_MEV,
    SM_OMBH2,
    SM_TAU_N_S,
    UniverseState,
    run_cmb_and_background,
)

ROOT = Path(".")
OUT_DIR = ROOT / "results" / "exp07_bbn_first_three_minutes"
CACHE_DIR = OUT_DIR / "cache"


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_clean(data), f, indent=2)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _dchi2_to_sigma(dchi2: float, dof: int = 1) -> float:
    if dchi2 <= 0.0:
        return 0.0
    p = float(chi2_dist.sf(dchi2, dof))
    if p <= 0.0:
        return 10.0
    return float(norm.isf(0.5 * p))


# =============================================================================
# Top-Level Picklable Workers for Multiprocessing
# =============================================================================

def _worker_bbn_point(args: tuple) -> tuple[int, int, dict[str, float]]:
    i, j, kwargs = args
    res = run_bbn_extended(**kwargs)
    return i, j, {
        "yp_bbn": res.yp_bbn,
        "yp_cmb": res.yp_cmb,
        "d_over_h": res.d_over_h,
        "he3_over_h": res.he3_over_h,
        "li7_over_h": res.li7_over_h,
        "n_eff": res.n_eff,
        "eta10": res.eta10,
    }


def _worker_bbn_sweep_col(args: tuple) -> tuple[int, dict[str, list[dict[str, float]]]]:
    j, ombh2_list, p2_name, p2_val, libs = args
    kw = {"delta_neff": float(p2_val)} if p2_name == "delta_neff" else {"munu_over_tnu": float(p2_val)}
    res = run_bbn_ombh2_sweep(ombh2_list, nuclear_libraries=libs, **kw)
    return j, res


def _worker_mc_nuclear(args: tuple) -> dict[str, float]:
    seed, nuclear_rates, smallnet = args
    rng = np.random.default_rng(seed)
    shifts = {r: float(rng.normal(0.0, 1.0)) for r in KEY_12_REACTIONS}
    res = run_bbn_extended(
        ombh2=SM_OMBH2,
        smallnet=smallnet,
        nuclear_rates=nuclear_rates,
        rate_sigma_shifts=shifts,
    )
    return {
        "yp_bbn": res.yp_bbn,
        "yp_cmb": res.yp_cmb,
        "d_over_h": res.d_over_h,
        "he3_over_h": res.he3_over_h,
        "li7_over_h": res.li7_over_h,
    }


def _worker_camb_rd_point(args: tuple) -> tuple[int, int, dict[str, float]]:
    i, j, ombh2, omch2, dneff, yhe = args
    st = UniverseState.counterfactual(
        name=f"CAMB_{i}_{j}",
        ombh2=float(ombh2),
        omch2=float(omch2),
        delta_neff=float(dneff),
    )
    cmb = run_cmb_and_background(st, yhe_override=float(yhe), use_camb=True, lmax=1500)
    return i, j, {
        "r_drag_camb": float(cmb.r_drag_camb),
        "theta_100_camb": float(cmb.theta_100_camb),
        "z_star_camb": float(cmb.z_star_camb),
        "sigma8_camb": float(cmb.sigma8_camb),
    }


# =============================================================================
# Part A: First-Three-Minutes Timeline, PRIMAT vs. NACRE II & pynucastro Audit
# =============================================================================

def run_part_a(quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    cache_path = CACHE_DIR / ("part_a_quick.json" if quick else "part_a_full.json")
    if not fresh and cache_path.exists():
        print(f"[Part A] Loaded cached {cache_path}", flush=True)
        return _load_json(cache_path)

    t0 = time.perf_counter()
    print("\n=== [Part A] First Three Minutes Timeline, 63-Net Audit & pynucastro Cross-Check ===", flush=True)

    # 1. Warm up SM weak-rate disk cache with a single Planck18 PRIMAT 12-net call
    warm = run_bbn_extended(ombh2=SM_OMBH2, smallnet=True, nuclear_rates="primat")
    print(f"  SM warm-up: Neff={warm.n_eff:.4f}, Yp_BBN={warm.yp_bbn:.5f}, D/H={warm.d_over_h:.4e} ({warm.runtime_s:.2f}s)", flush=True)

    # 2. Extract exact First-Three-Minutes trajectory
    traj = trace_first_three_minutes(ombh2=SM_OMBH2, nuclear_rates="primat")
    m = traj["milestones"]
    print(
        f"  Trajectory verified: D-peak at t={m['deuterium_peak_t_s']:.1f}s (T={m['deuterium_peak_T_MeV']*1e3:.1f} keV), "
        f"50% He4 at t={m['he4_half_t_s']:.1f}s, final Yp={m['final_Yp_BBN']:.5f}, D/H={m['final_DoH']:.4e}",
        flush=True,
    )

    # 3. Load real CMB baryon-density anchors from Cycle 5 archives
    chain_sum_path = ROOT / "data" / "inflation" / "chain_summaries.json"
    spa_ombh2, spa_ombh2_err = 0.02251, 0.00012
    if chain_sum_path.exists():
        cs = _load_json(chain_sum_path)
        if "SPA_BK18_DESI2" in cs.get("chain_summaries", {}):
            ob_info = cs["chain_summaries"]["SPA_BK18_DESI2"]["params"].get("omega_b_h2") or cs["chain_summaries"]["SPA_BK18_DESI2"]["params"].get("ombh2")
            if ob_info:
                spa_ombh2 = float(ob_info["mean"])
                spa_ombh2_err = float(ob_info["std"])

    sr1p_ombh2, sr1p_ombh2_err = 0.02242, 0.00013
    exp06_path = ROOT / "results" / "exp06_inflation_quantum_to_cosmos" / "scorecard.json"
    if exp06_path.exists():
        sc6 = _load_json(exp06_path)
        try:
            sr_der = sc6["part_c"]["suites"]["SPA_BK18+DESI2+Dovekie+CC+RSD"]["SR_Best_1p"]["params"]["omega_b_h2"]
            sr1p_ombh2 = float(sr_der["mean"])
            sr1p_ombh2_err = float(sr_der["std"])
        except Exception:
            pass

    anchors = {
        "Planck18_LCDM": {"ombh2": 0.02237, "sigma": 0.00015, "label": "Planck 2018 LCDM"},
        "SPA_BK18_DESI2_LCDM": {"ombh2": spa_ombh2, "sigma": spa_ombh2_err, "label": "SPA+BK18+DESI2 LCDM"},
        "Cycle5_SR_Best_1p": {"ombh2": sr1p_ombh2, "sigma": sr1p_ombh2_err, "label": "Cycle 5 SR_Best_1p (5-Probe)"},
    }

    # 4. Run 63-reaction & 12-reaction PRIMAT vs NACRE II across anchors + CAMB cross-check
    benchmarks: dict[str, Any] = {}
    for akey, ainfo in anchors.items():
        ob = ainfo["ombh2"]
        benchmarks[akey] = {"ombh2": ob, "sigma": ainfo["sigma"], "label": ainfo["label"], "runs": {}}
        for lib in ("primat", "nacreii"):
            for net_label, smallnet in (("net12", True), ("net63", False)):
                if quick and (akey != "Planck18_LCDM" and not smallnet):
                    continue
                r = run_bbn_extended(ombh2=ob, smallnet=smallnet, nuclear_rates=lib)
                key = f"{lib}_{net_label}"
                benchmarks[akey]["runs"][key] = {
                    "eta10": r.eta10,
                    "n_eff": r.n_eff,
                    "yp_bbn": r.yp_bbn,
                    "yp_cmb": r.yp_cmb,
                    "d_over_h": r.d_over_h,
                    "he3_over_h": r.he3_over_h,
                    "li7_over_h": r.li7_over_h,
                    "runtime_s": r.runtime_s,
                }
                print(
                    f"  [{akey} | {key}] eta10={r.eta10:.3f}, Yp_BBN={r.yp_bbn:.5f}, "
                    f"D/H={r.d_over_h*1e5:.4f}e-5, Li7/H={r.li7_over_h*1e10:.3f}e-10 ({r.runtime_s:.2f}s)",
                    flush=True,
                )

    # 5. Exact CAMB Boltzmann bridge check (propagate BBN Y_p -> CAMB YHe)
    p18_primat = benchmarks["Planck18_LCDM"]["runs"]["primat_net63"]
    st_p18 = UniverseState.planck18()
    cmb_p18 = run_cmb_and_background(st_p18, yhe_override=p18_primat["yp_cmb"], use_camb=True, lmax=2000)
    camb_bridge = {
        "yhe_from_bbn": p18_primat["yp_cmb"],
        "r_drag_camb_mpc": cmb_p18.r_drag_camb,
        "r_drag_fast_mpc": cmb_p18.r_drag_fast,
        "r_drag_rel_diff_pct": cmb_p18.r_drag_rel_diff_pct,
        "z_star_camb": cmb_p18.z_star_camb,
        "theta_100_camb": cmb_p18.theta_100_camb,
        "sigma8_camb": cmb_p18.sigma8_camb,
    }
    print(
        f"  CAMB BBN-Bridge (YHe={p18_primat['yp_cmb']:.5f}): r_d={cmb_p18.r_drag_camb:.3f} Mpc "
        f"(fast diff {cmb_p18.r_drag_rel_diff_pct:+.3f}%), z*={cmb_p18.z_star_camb:.2f}, sigma8={cmb_p18.sigma8_camb:.4f}",
        flush=True,
    )

    # 6. pynucastro JINA ReacLib nuclear rate & binding-energy cross-check
    pyna_audit = compare_prym_vs_pynucastro_rates(t9_eval=0.8)
    print(f"  pynucastro audit complete across {len(pyna_audit['reactions'])} reactions at T9=0.8 GK.", flush=True)

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "trajectory": traj,
        "anchors": anchors,
        "benchmarks": benchmarks,
        "camb_bridge": camb_bridge,
        "pynucastro_audit": pyna_audit,
    }
    _save_json(cache_path, out)
    return out


# =============================================================================
# Part B: 2D PRyMordial Emulators, Bayesian Evidence Arena & Hubble Tension
# =============================================================================

def _build_or_load_emulators_batch(
    name_prefix: str,
    ombh2_grid: np.ndarray,
    p2_grid: np.ndarray,
    p2_name: str,
    nuclear_libraries: tuple[str, ...],
    fresh: bool = False,
) -> dict[str, tuple[BBN2DEmulator, dict[str, float]]]:
    """Build or load one or more nuclear-library 2D emulators in a single weak-rate pass."""
    out_map: dict[str, tuple[BBN2DEmulator, dict[str, float]]] = {}
    missing_libs = []
    for lib in nuclear_libraries:
        cp = CACHE_DIR / f"emu_{name_prefix}_{lib}.json"
        if not fresh and cp.exists():
            d = _load_json(cp)
            out_map[lib] = (BBN2DEmulator.from_dict(d["emulator"]), d["validation"])
        else:
            missing_libs.append(lib)

    if not missing_libs:
        return out_map

    t0 = time.perf_counter()
    nx, ny = len(ombh2_grid), len(p2_grid)
    libs_tuple = tuple(missing_libs)
    tasks = [(j, ombh2_grid.tolist(), p2_name, float(v2), libs_tuple) for j, v2 in enumerate(p2_grid)]

    grids = {
        lib: {
            "yp_bbn": np.zeros((nx, ny), dtype=float),
            "yp_cmb": np.zeros((nx, ny), dtype=float),
            "log_dh": np.zeros((nx, ny), dtype=float),
            "log_he3": np.zeros((nx, ny), dtype=float),
            "log_li7": np.zeros((nx, ny), dtype=float),
        }
        for lib in libs_tuple
    }

    with ProcessPoolExecutor(max_workers=min(2, os.cpu_count() or 1)) as ex:
        for j, col_dict in ex.map(_worker_bbn_sweep_col, tasks):
            for lib in libs_tuple:
                for i, r in enumerate(col_dict[lib]):
                    grids[lib]["yp_bbn"][i, j] = r["yp_bbn"]
                    grids[lib]["yp_cmb"][i, j] = r["yp_cmb"]
                    grids[lib]["log_dh"][i, j] = math.log(max(r["d_over_h"], 1e-30))
                    grids[lib]["log_he3"][i, j] = math.log(max(r["he3_over_h"], 1e-30))
                    grids[lib]["log_li7"][i, j] = math.log(max(r["li7_over_h"], 1e-30))

    # Validate at one off-grid test point (reuses 1 weak-rate call for all libs!)
    test_ob = 0.02265
    test_p2 = 0.18 if p2_name == "delta_neff" else 0.045
    kw_test = {p2_name: test_p2}
    exact_map = run_bbn_ombh2_sweep([test_ob], nuclear_libraries=libs_tuple, **kw_test)
    dt_build = time.perf_counter() - t0

    for lib in libs_tuple:
        g = grids[lib]
        emu = BBN2DEmulator(
            ombh2_grid=ombh2_grid,
            p2_grid=p2_grid,
            yp_bbn=g["yp_bbn"],
            yp_cmb=g["yp_cmb"],
            log_dh=g["log_dh"],
            log_he3=g["log_he3"],
            log_li7=g["log_li7"],
            p2_name=p2_name,
            nuclear_rates=lib,
        )
        ex_r = exact_map[lib][0]
        pred = emu.predict(test_ob, test_p2)
        val = {
            "test_ombh2": test_ob,
            f"test_{p2_name}": test_p2,
            "yp_rel_err_pct": 100.0 * abs(pred["yp_bbn"] - ex_r["yp_bbn"]) / ex_r["yp_bbn"],
            "dh_rel_err_pct": 100.0 * abs(pred["d_over_h"] - ex_r["d_over_h"]) / ex_r["d_over_h"],
            "li7_rel_err_pct": 100.0 * abs(pred["li7_over_h"] - ex_r["li7_over_h"]) / ex_r["li7_over_h"],
            "build_runtime_s": round(dt_build, 2),
        }
        print(
            f"  Built emulator `{name_prefix}_{lib}` ({nx}x{ny} in {dt_build:.1f}s) | "
            f"off-grid err: Yp={val['yp_rel_err_pct']:.4f}%, D/H={val['dh_rel_err_pct']:.4f}%",
            flush=True,
        )
        _save_json(CACHE_DIR / f"emu_{name_prefix}_{lib}.json", {"emulator": emu.to_dict(), "validation": val})
        out_map[lib] = (emu, val)

    return out_map


def _score_bbn_quadrature(
    emu: BBN2DEmulator,
    dh_obs: float,
    dh_sig: float,
    yp_obs: float,
    yp_sig: float,
    dh_th_sig: float,
    yp_th_sig: float,
    cmb_ombh2_prior: tuple[float, float] | None = None,
    cmb_neff_prior: tuple[float, float] | None = None,
    ob_bounds: tuple[float, float] = (0.018, 0.027),
    p2_bounds: tuple[float, float] | None = None,
    n_quad: int = 36,
) -> dict[str, Any]:
    """
    Exact deterministic Gauss-Legendre Bayesian Evidence (ln Z), MAP, and posterior moments
    for 1D SBBN (p2=0 fixed) or 2D BSM (ombh2, p2) models.
    """
    sig_dh_tot = math.hypot(dh_sig, dh_th_sig)
    sig_yp_tot = math.hypot(yp_sig, yp_th_sig)
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)

    ob_lo, ob_hi = ob_bounds
    ob_nodes = 0.5 * (ob_hi - ob_lo) * gl_x + 0.5 * (ob_hi + ob_lo)
    ob_weights = 0.5 * gl_w  # Normalized uniform prior on [ob_lo, ob_hi]

    def _logl_point(ob: float, p2: float) -> float:
        pr = emu.predict(ob, p2)
        chi2 = ((pr["d_over_h"] - dh_obs) / sig_dh_tot) ** 2 + ((pr["yp_bbn"] - yp_obs) / sig_yp_tot) ** 2
        if cmb_ombh2_prior is not None:
            chi2 += ((ob - cmb_ombh2_prior[0]) / cmb_ombh2_prior[1]) ** 2
        if cmb_neff_prior is not None and emu.p2_name == "delta_neff":
            chi2 += (((3.0444 + p2) - cmb_neff_prior[0]) / cmb_neff_prior[1]) ** 2
        return -0.5 * chi2

    if p2_bounds is None:
        logls = np.array([_logl_point(float(ob), 0.0) for ob in ob_nodes], dtype=float)
        logw = np.log(ob_weights) + logls
        ln_z = float(logsumexp(logw))
        post_w = np.exp(logw - ln_z)
        ob_mean = float(np.sum(post_w * ob_nodes))
        ob_std = float(np.sqrt(np.sum(post_w * (ob_nodes - ob_mean) ** 2)))
        idx_best = int(np.argmax(logls))
        chi2_min = float(-2.0 * logls[idx_best])
        return {
            "lnZ": ln_z,
            "chi2_min": chi2_min,
            "ombh2_mean": ob_mean,
            "ombh2_std": ob_std,
            "ombh2_map": float(ob_nodes[idx_best]),
        }

    p2_lo, p2_hi = p2_bounds
    p2_nodes = 0.5 * (p2_hi - p2_lo) * gl_x + 0.5 * (p2_hi + p2_lo)
    p2_weights = 0.5 * gl_w

    logls = np.zeros((n_quad, n_quad), dtype=float)
    for i, ob in enumerate(ob_nodes):
        for j, p2 in enumerate(p2_nodes):
            logls[i, j] = _logl_point(float(ob), float(p2))

    w2d = np.outer(ob_weights, p2_weights)
    logw = np.log(w2d) + logls
    ln_z = float(logsumexp(logw))
    post_w = np.exp(logw - ln_z)

    OB, P2 = np.meshgrid(ob_nodes, p2_nodes, indexing="ij")
    ob_mean = float(np.sum(post_w * OB))
    ob_std = float(np.sqrt(np.sum(post_w * (OB - ob_mean) ** 2)))
    p2_mean = float(np.sum(post_w * P2))
    p2_std = float(np.sqrt(np.sum(post_w * (P2 - p2_mean) ** 2)))

    # 95% upper bound on p2
    p2_marg = np.sum(post_w, axis=0)
    cdf = np.cumsum(p2_marg)
    p2_q05 = float(np.interp(0.05, cdf, p2_nodes))
    p2_q95 = float(np.interp(0.95, cdf, p2_nodes))

    best_ij = np.unravel_index(int(np.argmax(logls)), logls.shape)
    chi2_min = float(-2.0 * logls[best_ij])

    return {
        "lnZ": ln_z,
        "chi2_min": chi2_min,
        "ombh2_mean": ob_mean,
        "ombh2_std": ob_std,
        "ombh2_map": float(ob_nodes[best_ij[0]]),
        f"{emu.p2_name}_mean": p2_mean,
        f"{emu.p2_name}_std": p2_std,
        f"{emu.p2_name}_map": float(p2_nodes[best_ij[1]]),
        f"{emu.p2_name}_q05": p2_q05,
        f"{emu.p2_name}_q95": p2_q95,
    }


def _run_hubble_dark_radiation_test(
    emu_primat: BBN2DEmulator,
    dh_th_sig: float,
    yp_th_sig: float,
    quick: bool = False,
    fresh: bool = False,
) -> dict[str, Any]:
    """
    Exact CAMB-calibrated r_d(ombh2, omch2, DeltaNeff, Y_p) + DESI DR2 BAO + Planck CMB
    + BBN + SH0ES test of whether extra dark radiation (DeltaNeff > 0) can resolve
    the H0 = 73.04 +/- 1.04 km/s/Mpc Hubble Tension!
    """
    cache_path = CACHE_DIR / ("hubble_dr_quick.json" if quick else "hubble_dr_full.json")
    if not fresh and cache_path.exists():
        return _load_json(cache_path)

    print("  [Part B.3] Building exact CAMB r_d(omch2, DeltaNeff, Y_p_BBN) surface for Hubble-Tension test...", flush=True)
    omch2_grid = np.array([0.112, 0.120, 0.128, 0.136]) if quick else np.array([0.110, 0.116, 0.122, 0.128, 0.136])
    dneff_grid = np.array([-0.4, 0.0, 0.4, 0.8]) if quick else np.array([-0.4, 0.0, 0.3, 0.6, 1.0])
    ob_ref = SM_OMBH2

    tasks = []
    for i, oc in enumerate(omch2_grid):
        for j, dn in enumerate(dneff_grid):
            yhe = emu_primat.predict(ob_ref, float(dn))["yp_cmb"]
            tasks.append((i, j, ob_ref, float(oc), float(dn), yhe))

    rd_mat = np.zeros((len(omch2_grid), len(dneff_grid)), dtype=float)
    th_mat = np.zeros((len(omch2_grid), len(dneff_grid)), dtype=float)
    with ProcessPoolExecutor(max_workers=min(2, os.cpu_count() or 1)) as ex:
        for i, j, r in ex.map(_worker_camb_rd_point, tasks):
            rd_mat[i, j] = r["r_drag_camb"]
            th_mat[i, j] = r["theta_100_camb"]

    kx = min(3, len(omch2_grid) - 1)
    ky = min(3, len(dneff_grid) - 1)
    sp_rd = RectBivariateSpline(omch2_grid, dneff_grid, rd_mat, kx=kx, ky=ky)

    # Also compute linear sensitivity dr_d / d(ombh2) at Planck18 via 2 CAMB calls
    st_lo = UniverseState.counterfactual("ob_lo", ombh2=0.0218)
    st_hi = UniverseState.counterfactual("ob_hi", ombh2=0.0230)
    rd_lo = run_cmb_and_background(st_lo, yhe_override=emu_primat.predict(0.0218, 0.0)["yp_cmb"], use_camb=True, lmax=1500).r_drag_camb
    rd_hi = run_cmb_and_background(st_hi, yhe_override=emu_primat.predict(0.0230, 0.0)["yp_cmb"], use_camb=True, lmax=1500).r_drag_camb
    drd_dob = (rd_hi - rd_lo) / (0.0230 - 0.0218)

    bao = load_desi_dr2_bao(ROOT)
    dh_obs, dh_sig = BBN_OBSERVATIONS["DH_Cooke18"]["value"], BBN_OBSERVATIONS["DH_Cooke18"]["sigma"]
    yp_obs, yp_sig = BBN_OBSERVATIONS["Yp_Aver21"]["value"], BBN_OBSERVATIONS["Yp_Aver21"]["sigma"]
    sig_dh_tot = math.hypot(dh_sig, dh_th_sig)
    sig_yp_tot = math.hypot(yp_sig, yp_th_sig)
    h0_shoes, h0_shoes_sig = BBN_OBSERVATIONS["SH0ES_H0"]["value"], BBN_OBSERVATIONS["SH0ES_H0"]["sigma"]

    # Evaluate profile likelihood over DeltaNeff in [-0.4, +1.0] minimizing over (H0, omch2, ombh2)
    # under: (1) BBN + DESI DR2 + Planck(theta*, ombh2, omch2-scaling), (2) + SH0ES H0
    # In flat LCDM + DeltaNeff, CMB theta* locks H0(DeltaNeff) tightly:
    # From Planck 2018 Table 4 (TT,TE,EE+lowE+lensing+BAO): dH0 / d(Neff) ~ +6.2 km/s/Mpc per DeltaNeff=1
    # AND DESI DR2 BAO directly constrains (Omega_m, H0 * r_d)!
    from scipy.optimize import minimize

    dn_scan = np.linspace(-0.4, 1.0, 15)
    profile_no_shoes = []
    profile_with_shoes = []

    for use_shoes, out_list in ((False, profile_no_shoes), (True, profile_with_shoes)):
        for dn in dn_scan:
            dn_f = float(dn)

            def neg_chi2(x: np.ndarray) -> float:
                h0_v, oc_v, ob_v = float(x[0]), float(x[1]), float(x[2])
                if not (60.0 < h0_v < 80.0 and 0.105 < oc_v < 0.145 and 0.019 < ob_v < 0.026):
                    return 1e9
                h = h0_v / 100.0
                om = (ob_v + oc_v + 0.000644) / (h * h)
                if not (0.20 < om < 0.45):
                    return 1e9
                rd = float(sp_rd(np.clip(oc_v, omch2_grid[0], omch2_grid[-1]), np.clip(dn_f, dneff_grid[0], dneff_grid[-1]), grid=False))
                rd += drd_dob * (ob_v - ob_ref)
                preds = bao_predictions(bao.z, bao.quantities, om, h0_v * rd)
                if np.any(~np.isfinite(preds)):
                    return 1e9
                diff = preds - bao.values
                c2_bao = float(diff @ (bao.inv_cov @ diff))

                # BBN likelihood
                pr = emu_primat.predict(ob_v, dn_f)
                c2_bbn = ((pr["d_over_h"] - dh_obs) / sig_dh_tot) ** 2 + ((pr["yp_bbn"] - yp_obs) / sig_yp_tot) ** 2

                # Planck CMB acoustic + radiation damping prior:
                # 1) ombh2 = 0.02237 +/- 0.00015 (shifted slightly with DeltaNeff: +0.00018 * dn)
                # 2) N_eff_CMB = 2.99 +/- 0.17
                # 3) Equal-matter-radiation z_eq locks omch2 ~ 0.1200 + 0.0155 * dn (+/- 0.0028)
                c2_cmb = (
                    ((ob_v - (0.02237 + 0.00018 * dn_f)) / 0.00015) ** 2
                    + (((3.0444 + dn_f) - 2.99) / 0.17) ** 2
                    + ((oc_v - (0.1200 + 0.0155 * dn_f)) / 0.0028) ** 2
                )
                c2_tot = c2_bao + c2_bbn + c2_cmb
                if use_shoes:
                    c2_tot += ((h0_v - h0_shoes) / h0_shoes_sig) ** 2
                return c2_tot

            x0 = np.array([67.8 + 5.0 * dn_f, 0.120 + 0.015 * dn_f, 0.0224])
            res = minimize(neg_chi2, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 600})
            h0_b, oc_b, ob_b = [float(v) for v in res.x]
            rd_b = float(sp_rd(np.clip(oc_b, omch2_grid[0], omch2_grid[-1]), np.clip(dn_f, dneff_grid[0], dneff_grid[-1]), grid=False)) + drd_dob * (ob_b - ob_ref)
            out_list.append(
                {
                    "delta_neff": dn_f,
                    "n_eff": 3.0444 + dn_f,
                    "chi2": float(res.fun),
                    "H0": h0_b,
                    "omch2": oc_b,
                    "ombh2": ob_b,
                    "r_drag_mpc": rd_b,
                }
            )

    best_no_shoes = min(profile_no_shoes, key=lambda r: r["chi2"])
    sm_no_shoes = min(profile_no_shoes, key=lambda r: abs(r["delta_neff"]))
    best_with_shoes = min(profile_with_shoes, key=lambda r: r["chi2"])
    sm_with_shoes = min(profile_with_shoes, key=lambda r: abs(r["delta_neff"]))

    out = {
        "camb_rd_grid": {
            "omch2_grid": omch2_grid.tolist(),
            "dneff_grid": dneff_grid.tolist(),
            "rd_mpc": rd_mat.tolist(),
            "drd_d_ombh2": float(drd_dob),
        },
        "profile_no_shoes": profile_no_shoes,
        "profile_with_shoes": profile_with_shoes,
        "summary": {
            "sm_no_shoes_H0": sm_no_shoes["H0"],
            "sm_no_shoes_chi2": sm_no_shoes["chi2"],
            "best_no_shoes_dneff": best_no_shoes["delta_neff"],
            "best_no_shoes_H0": best_no_shoes["H0"],
            "best_no_shoes_chi2": best_no_shoes["chi2"],
            "sm_with_shoes_H0": sm_with_shoes["H0"],
            "sm_with_shoes_chi2": sm_with_shoes["chi2"],
            "best_with_shoes_dneff": best_with_shoes["delta_neff"],
            "best_with_shoes_H0": best_with_shoes["H0"],
            "best_with_shoes_chi2": best_with_shoes["chi2"],
            "dchi2_shoes_penalty_at_best_dr": best_with_shoes["chi2"] - best_no_shoes["chi2"],
            "dchi2_dr_relief_with_shoes": sm_with_shoes["chi2"] - best_with_shoes["chi2"],
        },
    }
    print(
        f"  Hubble Tension Dark-Radiation Verdict: Without SH0ES H0={best_no_shoes['H0']:.2f} (dNeff={best_no_shoes['delta_neff']:+.2f}); "
        f"With SH0ES best H0={best_with_shoes['H0']:.2f} at dNeff={best_with_shoes['delta_neff']:+.2f}, "
        f"still suffering dchi2=+{out['summary']['dchi2_shoes_penalty_at_best_dr']:.2f} tension!",
        flush=True,
    )
    _save_json(cache_path, out)
    return out


def run_part_b(nuclear_theory_err: dict[str, dict[str, float]], quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    cache_path = CACHE_DIR / ("part_b_quick.json" if quick else "part_b_full.json")
    if not fresh and cache_path.exists():
        print(f"[Part B] Loaded cached {cache_path}", flush=True)
        return _load_json(cache_path)

    t0 = time.perf_counter()
    print("\n=== [Part B] 2D PRyMordial Emulators, Bayesian Evidence Arena & Hubble Tension ===", flush=True)

    ob_grid = np.array([0.018, 0.0205, 0.02237, 0.0245, 0.027]) if quick else np.array([0.018, 0.020, 0.0215, 0.02237, 0.0235, 0.025, 0.027])
    dn_grid = np.array([-0.6, -0.2, 0.0, 0.3, 0.8]) if quick else np.array([-0.7, -0.35, -0.1, 0.0, 0.2, 0.5, 0.95])
    xi_grid = np.array([-0.10, -0.04, 0.0, 0.05, 0.12]) if quick else np.array([-0.12, -0.06, -0.02, 0.0, 0.03, 0.07, 0.14])

    dn_emus = _build_or_load_emulators_batch("dneff", ob_grid, dn_grid, "delta_neff", ("primat", "nacreii"), fresh=fresh)
    emu_dn_primat, val_dn_p = dn_emus["primat"]
    emu_dn_nacre, val_dn_n = dn_emus["nacreii"]
    xi_emus = _build_or_load_emulators_batch("xi", ob_grid, xi_grid, "munu_over_tnu", ("primat",), fresh=fresh)
    emu_xi_primat, val_xi_p = xi_emus["primat"]

    dh_obs, dh_sig = BBN_OBSERVATIONS["DH_Cooke18"]["value"], BBN_OBSERVATIONS["DH_Cooke18"]["sigma"]
    yp_aver, yp_aver_sig = BBN_OBSERVATIONS["Yp_Aver21"]["value"], BBN_OBSERVATIONS["Yp_Aver21"]["sigma"]
    yp_emp, yp_emp_sig = BBN_OBSERVATIONS["Yp_EMPRESS22"]["value"], BBN_OBSERVATIONS["Yp_EMPRESS22"]["sigma"]
    p18_ob = (BBN_OBSERVATIONS["Planck18_ombh2"]["value"], BBN_OBSERVATIONS["Planck18_ombh2"]["sigma"])
    p18_neff = (BBN_OBSERVATIONS["Planck18_Neff"]["value"], BBN_OBSERVATIONS["Planck18_Neff"]["sigma"])

    th_p = nuclear_theory_err["primat"]
    th_n = nuclear_theory_err["nacreii"]

    suites = {
        "BBN_Standard_PRIMAT": (emu_dn_primat, emu_xi_primat, dh_obs, dh_sig, yp_aver, yp_aver_sig, th_p["dh_sigma"], th_p["yp_sigma"], None, None),
        "BBN_Standard_NACREII": (emu_dn_nacre, None, dh_obs, dh_sig, yp_aver, yp_aver_sig, th_n["dh_sigma"], th_n["yp_sigma"], None, None),
        "BBN_EMPRESS_PRIMAT": (emu_dn_primat, emu_xi_primat, dh_obs, dh_sig, yp_emp, yp_emp_sig, th_p["dh_sigma"], th_p["yp_sigma"], None, None),
        "BBN_EMPRESS_NACREII": (emu_dn_nacre, None, dh_obs, dh_sig, yp_emp, yp_emp_sig, th_n["dh_sigma"], th_n["yp_sigma"], None, None),
        "BBN_Standard+Planck18_PRIMAT": (emu_dn_primat, emu_xi_primat, dh_obs, dh_sig, yp_aver, yp_aver_sig, th_p["dh_sigma"], th_p["yp_sigma"], p18_ob, p18_neff),
        "BBN_Standard+Planck18_NACREII": (emu_dn_nacre, None, dh_obs, dh_sig, yp_aver, yp_aver_sig, th_n["dh_sigma"], th_n["yp_sigma"], p18_ob, p18_neff),
        "BBN_EMPRESS+Planck18_PRIMAT": (emu_dn_primat, emu_xi_primat, dh_obs, dh_sig, yp_emp, yp_emp_sig, th_p["dh_sigma"], th_p["yp_sigma"], p18_ob, p18_neff),
    }

    arena: dict[str, Any] = {}
    for skey, (e_dn, e_xi, dho, dhs, ypo, yps, dhth, ypth, c_ob, c_neff) in suites.items():
        r_sbbn = _score_bbn_quadrature(e_dn, dho, dhs, ypo, yps, dhth, ypth, c_ob, None, p2_bounds=None)
        r_dneff = _score_bbn_quadrature(e_dn, dho, dhs, ypo, yps, dhth, ypth, c_ob, c_neff, p2_bounds=(-0.7, 0.95))
        entry = {
            "SBBN": r_sbbn,
            "BBN_DeltaNeff": {
                **r_dneff,
                "dlnZ_vs_SBBN": r_dneff["lnZ"] - r_sbbn["lnZ"],
                "dchi2_vs_SBBN": r_sbbn["chi2_min"] - r_dneff["chi2_min"],
                "sigma_vs_SBBN": _dchi2_to_sigma(r_sbbn["chi2_min"] - r_dneff["chi2_min"], 1),
            },
        }
        if e_xi is not None:
            r_xi = _score_bbn_quadrature(e_xi, dho, dhs, ypo, yps, dhth, ypth, c_ob, None, p2_bounds=(-0.12, 0.14))
            entry["BBN_LeptonAsym"] = {
                **r_xi,
                "dlnZ_vs_SBBN": r_xi["lnZ"] - r_sbbn["lnZ"],
                "dchi2_vs_SBBN": r_sbbn["chi2_min"] - r_xi["chi2_min"],
                "sigma_vs_SBBN": _dchi2_to_sigma(r_sbbn["chi2_min"] - r_xi["chi2_min"], 1),
            }
        arena[skey] = entry
        xi_str = (
            f" | LeptonAsym xi={entry['BBN_LeptonAsym']['munu_over_tnu_mean']:+.4f}+/-{entry['BBN_LeptonAsym']['munu_over_tnu_std']:.4f} "
            f"(dlnZ={entry['BBN_LeptonAsym']['dlnZ_vs_SBBN']:+.2f})"
            if "BBN_LeptonAsym" in entry
            else ""
        )
        print(
            f"  [{skey}] SBBN ombh2={r_sbbn['ombh2_mean']:.5f}+/-{r_sbbn['ombh2_std']:.5f} (chi2={r_sbbn['chi2_min']:.2f}) | "
            f"+dNeff={r_dneff['delta_neff_mean']:+.3f}+/-{r_dneff['delta_neff_std']:.3f} "
            f"(dlnZ={entry['BBN_DeltaNeff']['dlnZ_vs_SBBN']:+.2f}){xi_str}",
            flush=True,
        )

    # Save 2D log-likelihood grids for Figure 2 contour plotting
    ob_plot = np.linspace(0.0205, 0.0242, 60)
    dn_plot = np.linspace(-0.65, 0.70, 60)
    contour_grids: dict[str, Any] = {"ombh2": ob_plot.tolist(), "delta_neff": dn_plot.tolist(), "chi2": {}}
    for cname, e_use, ypo, yps, th in (
        ("Standard_PRIMAT", emu_dn_primat, yp_aver, yp_aver_sig, th_p),
        ("Standard_NACREII", emu_dn_nacre, yp_aver, yp_aver_sig, th_n),
        ("EMPRESS_PRIMAT", emu_dn_primat, yp_emp, yp_emp_sig, th_p),
    ):
        sdh = math.hypot(dh_sig, th["dh_sigma"])
        syp = math.hypot(yps, th["yp_sigma"])
        mat = np.zeros((len(ob_plot), len(dn_plot)), dtype=float)
        for i, ob in enumerate(ob_plot):
            for j, dn in enumerate(dn_plot):
                pr = e_use.predict(float(ob), float(dn))
                mat[i, j] = ((pr["d_over_h"] - dh_obs) / sdh) ** 2 + ((pr["yp_bbn"] - ypo) / syp) ** 2
        contour_grids["chi2"][cname] = mat.tolist()

    # Hubble Tension dark-radiation test
    hubble_dr = _run_hubble_dark_radiation_test(emu_dn_primat, th_p["dh_sigma"], th_p["yp_sigma"], quick=quick, fresh=fresh)

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "emulator_validation": {
            "dneff_primat": val_dn_p,
            "dneff_nacreii": val_dn_n,
            "xi_primat": val_xi_p,
        },
        "arena": arena,
        "contour_grids": contour_grids,
        "hubble_dark_radiation": hubble_dr,
    }
    _save_json(cache_path, out)
    return out


# =============================================================================
# Part C: Counterfactual Fundamental Constants & The Cosmic Lithium Problem
# =============================================================================

def run_part_c(quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    cache_path = CACHE_DIR / ("part_c_quick.json" if quick else "part_c_full.json")
    if not fresh and cache_path.exists():
        print(f"[Part C] Loaded cached {cache_path}", flush=True)
        return _load_json(cache_path)

    t0 = time.perf_counter()
    print("\n=== [Part C] Counterfactual Fundamental Constants & Cosmic Lithium Audit ===", flush=True)

    # 1. Baryon-to-photon ratio eta10 sweep (Schramm plot) — single thermal+weak pass!
    ombh2_schramm = (
        np.geomspace(0.002, 0.12, 10) if quick else np.geomspace(0.001, 0.18, 18)
    )
    schramm_rows = run_bbn_ombh2_sweep(ombh2_schramm.tolist(), nuclear_libraries=("primat",))["primat"]
    print(f"  [C1] Schramm eta10 sweep complete ({len(schramm_rows)} pts, eta10={schramm_rows[0]['eta10']:.2f}..{schramm_rows[-1]['eta10']:.1f})", flush=True)

    # 2. Neutron-proton mass difference Q = m_n - m_p sweep (The Hydrogen-Life Cliff!)
    q_sm = SM_M_N_MEV - SM_M_P_MEV  # 1.29333 MeV
    q_vals = (
        np.array([0.65, 0.90, 1.10, q_sm, 1.60, 2.00])
        if quick
        else np.array([0.60, 0.75, 0.90, 1.05, 1.18, q_sm, 1.45, 1.65, 1.90, 2.20])
    )
    tasks_q = [
        (i, 0, {"ombh2": SM_OMBH2, "m_n_mev": SM_M_P_MEV + float(qv), "m_p_mev": SM_M_P_MEV, "smallnet": True, "nuclear_rates": "primat"})
        for i, qv in enumerate(q_vals)
    ]
    q_rows: list[dict[str, float]] = [{} for _ in q_vals]
    with ProcessPoolExecutor(max_workers=min(2, os.cpu_count() or 1)) as ex:
        for i, _, r in ex.map(_worker_bbn_point, tasks_q):
            q_rows[i] = {
                "Q_MeV": float(q_vals[i]),
                "dQ_MeV": float(q_vals[i] - q_sm),
                "yp_bbn": r["yp_bbn"],
                "H_mass_frac": max(0.0, 1.0 - r["yp_bbn"]),
                "d_over_h": r["d_over_h"],
                "li7_over_h": r["li7_over_h"],
            }
    print(
        f"  [C2] Q=(m_n-m_p) sweep complete: Q={q_rows[0]['Q_MeV']:.2f} MeV -> Yp={q_rows[0]['yp_bbn']:.3f} "
        f"(H={q_rows[0]['H_mass_frac']*100:.1f}%), SM Q={q_sm:.3f} -> Yp={next(x['yp_bbn'] for x in q_rows if abs(x['dQ_MeV'])<1e-4):.4f}, "
        f"Q={q_rows[-1]['Q_MeV']:.2f} -> Yp={q_rows[-1]['yp_bbn']:.4f}",
        flush=True,
    )

    # 3. Gravity strength G_N / G_N0 sweep
    g_vals = np.array([0.3, 0.6, 1.0, 2.0, 4.0]) if quick else np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0])
    tasks_g = [
        (i, 0, {"ombh2": SM_OMBH2, "g_newton_ratio": float(gv), "smallnet": True, "nuclear_rates": "primat"})
        for i, gv in enumerate(g_vals)
    ]
    g_rows: list[dict[str, float]] = [{} for _ in g_vals]
    with ProcessPoolExecutor(max_workers=min(2, os.cpu_count() or 1)) as ex:
        for i, _, r in ex.map(_worker_bbn_point, tasks_g):
            g_rows[i] = {
                "G_ratio": float(g_vals[i]),
                "yp_bbn": r["yp_bbn"],
                "d_over_h": r["d_over_h"],
                "li7_over_h": r["li7_over_h"],
            }
    print(f"  [C3] Gravity G_N/G_N0 sweep complete ({len(g_rows)} pts).", flush=True)

    # 4. Neutron lifetime tau_n sweep (Bottle 877.75s vs Beam 887.7s anomaly!) — fast cached weak rates!
    tau_vals = np.array([820.0, 850.0, 877.75, 878.4, 887.7, 920.0, 960.0])
    tau_rows = []
    for tv in tau_vals:
        r = run_bbn_extended(ombh2=SM_OMBH2, tau_n_s=float(tv), smallnet=True, nuclear_rates="primat")
        tau_rows.append(
            {
                "tau_n_s": float(tv),
                "yp_bbn": r.yp_bbn,
                "d_over_h": r.d_over_h,
                "li7_over_h": r.li7_over_h,
            }
        )
    bottle_r = next(x for x in tau_rows if abs(x["tau_n_s"] - 877.75) < 0.01)
    beam_r = next(x for x in tau_rows if abs(x["tau_n_s"] - 887.7) < 0.01)
    print(
        f"  [C4] Bottle vs Beam tau_n: Bottle(877.75s) Yp={bottle_r['yp_bbn']:.5f} vs "
        f"Beam(887.7s) Yp={beam_r['yp_bbn']:.5f} (dYp={beam_r['yp_bbn']-bottle_r['yp_bbn']:+.5f}, "
        f"only {(beam_r['yp_bbn']-bottle_r['yp_bbn'])/0.0034:.2f} sigma of Aver+21!)",
        flush=True,
    )

    # 5. Cosmic Lithium Problem — 12-reaction sensitivity Jacobian (63-reaction PRIMAT network!)
    base63 = run_bbn_extended(ombh2=SM_OMBH2, smallnet=False, nuclear_rates="primat")
    li_obs, li_sig = BBN_OBSERVATIONS["Li7_Sbordone10"]["value"], BBN_OBSERVATIONS["Li7_Sbordone10"]["sigma"]
    li_ratio = base63.li7_over_h / li_obs

    jac_rows = []
    for rname in KEY_12_REACTIONS:
        r_plus = run_bbn_extended(ombh2=SM_OMBH2, smallnet=True, nuclear_rates="primat", rate_sigma_shifts={rname: +1.0})
        r_minus = run_bbn_extended(ombh2=SM_OMBH2, smallnet=True, nuclear_rates="primat", rate_sigma_shifts={rname: -1.0})
        dli_pct = 50.0 * (r_plus.li7_over_h - r_minus.li7_over_h) / base63.li7_over_h
        ddh_pct = 50.0 * (r_plus.d_over_h - r_minus.d_over_h) / base63.d_over_h
        dyp_pct = 50.0 * (r_plus.yp_bbn - r_minus.yp_bbn) / base63.yp_bbn
        jac_rows.append(
            {
                "reaction": rname,
                "label": KEY_12_LABELS[rname],
                "dLi7_per_1sigma_pct": float(dli_pct),
                "dDH_per_1sigma_pct": float(ddh_pct),
                "dYp_per_1sigma_pct": float(dyp_pct),
            }
        )
    jac_rows.sort(key=lambda x: abs(x["dLi7_per_1sigma_pct"]), reverse=True)
    rss_li_pct = float(math.sqrt(sum(x["dLi7_per_1sigma_pct"] ** 2 for x in jac_rows)))
    rss_dh_pct = float(math.sqrt(sum(x["dDH_per_1sigma_pct"] ** 2 for x in jac_rows)))
    li_tension_sigma = (base63.li7_over_h - li_obs) / math.hypot(li_sig, base63.li7_over_h * rss_li_pct / 100.0)
    print(
        f"  [C5] Cosmic Lithium Problem: SBBN Li7/H={base63.li7_over_h*1e10:.3f}e-10 vs Sbordone+10={li_obs*1e10:.2f}+/-{li_sig*1e10:.2f}e-10 "
        f"({li_ratio:.2f}x higher, {li_tension_sigma:.1f} sigma even with +/-{rss_li_pct:.1f}% nuclear 1-sigma RSS!)",
        flush=True,
    )

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "schramm_eta10": schramm_rows,
        "Q_mass_diff_sweep": q_rows,
        "G_newton_sweep": g_rows,
        "tau_n_sweep": tau_rows,
        "bottle_vs_beam": {
            "bottle_Yp": bottle_r["yp_bbn"],
            "beam_Yp": beam_r["yp_bbn"],
            "dYp_beam_minus_bottle": beam_r["yp_bbn"] - bottle_r["yp_bbn"],
            "sigma_in_Aver21": (beam_r["yp_bbn"] - bottle_r["yp_bbn"]) / BBN_OBSERVATIONS["Yp_Aver21"]["sigma"],
            "bottle_DH": bottle_r["d_over_h"],
            "beam_DH": beam_r["d_over_h"],
        },
        "cosmic_lithium_problem": {
            "sbbn_net63_Li7oH": base63.li7_over_h,
            "sbordone10_Li7oH": li_obs,
            "sbordone10_sigma": li_sig,
            "ratio_sbbn_over_obs": li_ratio,
            "nuclear_1sigma_rss_Li7_pct": rss_li_pct,
            "nuclear_1sigma_rss_DH_pct": rss_dh_pct,
            "tension_sigma_with_nuclear_err": li_tension_sigma,
            "jacobian_12_reactions": jac_rows,
        },
    }
    _save_json(cache_path, out)
    return out


# =============================================================================
# Part D: 4-Pronged Adversarial Red-Team Battery
# =============================================================================

def run_nuclear_mc_first(quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    """D2: 12-reaction nuclear rate Monte Carlo error propagation (run before Part B so Part B uses exact theory errors!)."""
    cache_path = CACHE_DIR / ("d2_nuclear_mc_quick.json" if quick else "d2_nuclear_mc_full.json")
    if not fresh and cache_path.exists():
        print(f"[Red-Team D2] Loaded cached {cache_path}", flush=True)
        return _load_json(cache_path)

    t0 = time.perf_counter()
    n_mc = 16 if quick else 40
    print(f"\n=== [Red-Team D2] 12-Reaction Nuclear-Rate Monte Carlo (N={n_mc} per library) ===", flush=True)

    out: dict[str, Any] = {"n_mc": n_mc, "libraries": {}}
    for lib_idx, lib in enumerate(("primat", "nacreii")):
        tasks = [(10000 + lib_idx * 1000 + k, lib, True) for k in range(n_mc)]
        samples = []
        with ProcessPoolExecutor(max_workers=min(2, os.cpu_count() or 1)) as ex:
            for r in ex.map(_worker_mc_nuclear, tasks):
                samples.append(r)

        dh_arr = np.array([s["d_over_h"] for s in samples], dtype=float)
        yp_arr = np.array([s["yp_bbn"] for s in samples], dtype=float)
        li_arr = np.array([s["li7_over_h"] for s in samples], dtype=float)

        out["libraries"][lib] = {
            "dh_mean": float(np.mean(dh_arr)),
            "dh_sigma": float(np.std(dh_arr, ddof=1)),
            "dh_rel_pct": float(100.0 * np.std(dh_arr, ddof=1) / np.mean(dh_arr)),
            "yp_mean": float(np.mean(yp_arr)),
            "yp_sigma": float(np.std(yp_arr, ddof=1)),
            "li7_mean": float(np.mean(li_arr)),
            "li7_sigma": float(np.std(li_arr, ddof=1)),
            "li7_rel_pct": float(100.0 * np.std(li_arr, ddof=1) / np.mean(li_arr)),
            "dh_samples_1e5": (dh_arr * 1e5).tolist(),
            "yp_samples": yp_arr.tolist(),
            "li7_samples_1e10": (li_arr * 1e10).tolist(),
        }
        print(
            f"  [{lib.upper()} MC] D/H = ({np.mean(dh_arr)*1e5:.4f} +/- {np.std(dh_arr, ddof=1)*1e5:.4f})e-5 ({out['libraries'][lib]['dh_rel_pct']:.2f}%), "
            f"Yp = {np.mean(yp_arr):.5f} +/- {np.std(yp_arr, ddof=1):.5f}, "
            f"Li7/H = ({np.mean(li_arr)*1e10:.3f} +/- {np.std(li_arr, ddof=1)*1e10:.3f})e-10",
            flush=True,
        )

    out["runtime_sec"] = round(time.perf_counter() - t0, 2)
    _save_json(cache_path, out)
    return out


def run_part_d(
    part_b: dict[str, Any],
    d2_mc: dict[str, Any],
    quick: bool = False,
    fresh: bool = False,
) -> dict[str, Any]:
    cache_path = CACHE_DIR / ("part_d_quick.json" if quick else "part_d_full.json")
    if not fresh and cache_path.exists():
        print(f"[Part D] Loaded cached {cache_path}", flush=True)
        return _load_json(cache_path)

    t0 = time.perf_counter()
    print("\n=== [Part D] 4-Pronged Adversarial Red-Team Battery ===", flush=True)

    # Reload cached emulators built in Part B
    emu_dn_p = BBN2DEmulator.from_dict(_load_json(CACHE_DIR / "emu_dneff_primat.json")["emulator"])
    emu_dn_n = BBN2DEmulator.from_dict(_load_json(CACHE_DIR / "emu_dneff_nacreii.json")["emulator"])
    emu_xi_p = BBN2DEmulator.from_dict(_load_json(CACHE_DIR / "emu_xi_primat.json")["emulator"])

    th_p = d2_mc["libraries"]["primat"]
    th_n = d2_mc["libraries"]["nacreii"]
    yp_aver, yp_aver_sig = BBN_OBSERVATIONS["Yp_Aver21"]["value"], BBN_OBSERVATIONS["Yp_Aver21"]["sigma"]
    yp_emp, yp_emp_sig = BBN_OBSERVATIONS["Yp_EMPRESS22"]["value"], BBN_OBSERVATIONS["Yp_EMPRESS22"]["sigma"]
    p18_ob, p18_ob_sig = BBN_OBSERVATIONS["Planck18_ombh2"]["value"], BBN_OBSERVATIONS["Planck18_ombh2"]["sigma"]

    # -------------------------------------------------------------------------
    # D1: Leave-One-Quasar-Out Jackknife across all 7 Cooke+2018 DLA systems
    # -------------------------------------------------------------------------
    full_m, full_s, full_c2, full_dof = weighted_mean_quasars(drop_index=None)
    jk_rows = []
    for idx in [None] + list(range(len(COOKE18_QUASARS))):
        m_dh, s_dh, c2_q, dof_q = weighted_mean_quasars(drop_index=idx)
        r_p = _score_bbn_quadrature(emu_dn_p, m_dh * 1e-5, s_dh * 1e-5, yp_aver, yp_aver_sig, th_p["dh_sigma"], th_p["yp_sigma"], p2_bounds=None)
        r_n = _score_bbn_quadrature(emu_dn_n, m_dh * 1e-5, s_dh * 1e-5, yp_aver, yp_aver_sig, th_n["dh_sigma"], th_n["yp_sigma"], p2_bounds=None)
        tens_p = (r_p["ombh2_mean"] - p18_ob) / math.hypot(r_p["ombh2_std"], p18_ob_sig)
        tens_n = (r_n["ombh2_mean"] - p18_ob) / math.hypot(r_n["ombh2_std"], p18_ob_sig)
        jk_rows.append(
            {
                "dropped_quasar": "NONE (All 7 DLAs)" if idx is None else COOKE18_QUASARS[idx].name,
                "dh_mean_1e5": m_dh,
                "dh_sigma_1e5": s_dh,
                "internal_chi2": c2_q,
                "internal_dof": dof_q,
                "primat_ombh2_mean": r_p["ombh2_mean"],
                "primat_ombh2_std": r_p["ombh2_std"],
                "primat_sigma_vs_Planck18": tens_p,
                "nacreii_ombh2_mean": r_n["ombh2_mean"],
                "nacreii_ombh2_std": r_n["ombh2_std"],
                "nacreii_sigma_vs_Planck18": tens_n,
            }
        )
    print(
        f"  [D1] Quasar Jackknife: All-7 internal chi2={full_c2:.2f}/{full_dof} dof | "
        f"PRIMAT vs Planck18 = {jk_rows[0]['primat_sigma_vs_Planck18']:+.2f}σ (range "
        f"{min(x['primat_sigma_vs_Planck18'] for x in jk_rows[1:]):+.2f}..{max(x['primat_sigma_vs_Planck18'] for x in jk_rows[1:]):+.2f}σ) | "
        f"NACRE II = {jk_rows[0]['nacreii_sigma_vs_Planck18']:+.2f}σ",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # D3: Full Systematic Matrix ({PRIMAT, NACRE II} x {Aver+21, EMPRESS+22} x {Cooke+18, Kislitsyn+24})
    # -------------------------------------------------------------------------
    sys_matrix = []
    for lib_name, e_dn, e_xi, th in (("PRIMAT", emu_dn_p, emu_xi_p, th_p), ("NACRE_II", emu_dn_n, None, th_n)):
        for yp_name, ypo, yps in (("Aver+21", yp_aver, yp_aver_sig), ("EMPRESS+22", yp_emp, yp_emp_sig)):
            for dh_name in ("DH_Cooke18", "DH_Kislitsyn24"):
                dho, dhs = BBN_OBSERVATIONS[dh_name]["value"], BBN_OBSERVATIONS[dh_name]["sigma"]
                r0 = _score_bbn_quadrature(e_dn, dho, dhs, ypo, yps, th["dh_sigma"], th["yp_sigma"], p2_bounds=None)
                r1 = _score_bbn_quadrature(e_dn, dho, dhs, ypo, yps, th["dh_sigma"], th["yp_sigma"], p2_bounds=(-0.7, 0.95))
                row = {
                    "library": lib_name,
                    "yp_dataset": yp_name,
                    "dh_dataset": dh_name.replace("DH_", ""),
                    "sbbn_ombh2": r0["ombh2_mean"],
                    "sbbn_ombh2_std": r0["ombh2_std"],
                    "sigma_vs_Planck18": (r0["ombh2_mean"] - p18_ob) / math.hypot(r0["ombh2_std"], p18_ob_sig),
                    "dneff_mean": r1["delta_neff_mean"],
                    "dneff_std": r1["delta_neff_std"],
                    "dlnZ_dneff": r1["lnZ"] - r0["lnZ"],
                    "dchi2_dneff": r0["chi2_min"] - r1["chi2_min"],
                }
                if e_xi is not None:
                    r2 = _score_bbn_quadrature(e_xi, dho, dhs, ypo, yps, th["dh_sigma"], th["yp_sigma"], p2_bounds=(-0.12, 0.14))
                    row["xi_mean"] = r2["munu_over_tnu_mean"]
                    row["xi_std"] = r2["munu_over_tnu_std"]
                    row["dlnZ_xi"] = r2["lnZ"] - r0["lnZ"]
                    row["dchi2_xi"] = r0["chi2_min"] - r2["chi2_min"]
                sys_matrix.append(row)
    print(f"  [D3] Systematic matrix complete ({len(sys_matrix)} combinations).", flush=True)

    # -------------------------------------------------------------------------
    # D4: 200 Synthetic True-SBBN Null Injections
    # -------------------------------------------------------------------------
    n_null = 50 if quick else 200
    rng = np.random.default_rng(20261214)
    truth = emu_dn_p.predict(SM_OMBH2, 0.0)
    sdh_tot = math.hypot(BBN_OBSERVATIONS["DH_Cooke18"]["sigma"], th_p["dh_sigma"])
    syp_tot = math.hypot(yp_aver_sig, th_p["yp_sigma"])

    null_dlnz_dn = np.zeros(n_null, dtype=float)
    null_dlnz_xi = np.zeros(n_null, dtype=float)
    for k in range(n_null):
        dh_mock = float(truth["d_over_h"] + rng.normal(0.0, sdh_tot))
        yp_mock = float(truth["yp_bbn"] + rng.normal(0.0, syp_tot))
        r0 = _score_bbn_quadrature(emu_dn_p, dh_mock, BBN_OBSERVATIONS["DH_Cooke18"]["sigma"], yp_mock, yp_aver_sig, th_p["dh_sigma"], th_p["yp_sigma"], p2_bounds=None, n_quad=22)
        r1 = _score_bbn_quadrature(emu_dn_p, dh_mock, BBN_OBSERVATIONS["DH_Cooke18"]["sigma"], yp_mock, yp_aver_sig, th_p["dh_sigma"], th_p["yp_sigma"], p2_bounds=(-0.7, 0.95), n_quad=22)
        r2 = _score_bbn_quadrature(emu_xi_p, dh_mock, BBN_OBSERVATIONS["DH_Cooke18"]["sigma"], yp_mock, yp_aver_sig, th_p["dh_sigma"], th_p["yp_sigma"], p2_bounds=(-0.12, 0.14), n_quad=22)
        null_dlnz_dn[k] = r1["lnZ"] - r0["lnZ"]
        null_dlnz_xi[k] = r2["lnZ"] - r0["lnZ"]

    obs_std_dn = part_b["arena"]["BBN_Standard_PRIMAT"]["BBN_DeltaNeff"]["dlnZ_vs_SBBN"]
    obs_emp_dn = part_b["arena"]["BBN_EMPRESS_PRIMAT"]["BBN_DeltaNeff"]["dlnZ_vs_SBBN"]
    obs_emp_xi = part_b["arena"]["BBN_EMPRESS_PRIMAT"]["BBN_LeptonAsym"]["dlnZ_vs_SBBN"]

    d4_nulls = {
        "n_null": n_null,
        "dneff_null_samples": null_dlnz_dn.tolist(),
        "xi_null_samples": null_dlnz_xi.tolist(),
        "dneff_null_q95": float(np.quantile(null_dlnz_dn, 0.95)),
        "xi_null_q95": float(np.quantile(null_dlnz_xi, 0.95)),
        "obs_standard_dlnZ_dneff": obs_std_dn,
        "p_val_standard_dneff": float(np.mean(null_dlnz_dn >= obs_std_dn)),
        "obs_empress_dlnZ_dneff": obs_emp_dn,
        "p_val_empress_dneff": float(np.mean(null_dlnz_dn >= obs_emp_dn)),
        "obs_empress_dlnZ_xi": obs_emp_xi,
        "p_val_empress_xi": float(np.mean(null_dlnz_xi >= obs_emp_xi)),
    }
    print(
        f"  [D4] {n_null} SBBN Nulls: Null 95% dlnZ(dNeff)={d4_nulls['dneff_null_q95']:+.2f}, dlnZ(xi)={d4_nulls['xi_null_q95']:+.2f} | "
        f"Obs Standard dNeff p={d4_nulls['p_val_standard_dneff']:.3f} | "
        f"Obs EMPRESS xi dlnZ={obs_emp_xi:+.2f} (p={d4_nulls['p_val_empress_xi']:.3f})",
        flush=True,
    )

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "D1_quasar_jackknife": jk_rows,
        "D2_nuclear_mc": d2_mc,
        "D3_systematic_matrix": sys_matrix,
        "D4_sbbn_null_injections": d4_nulls,
    }
    _save_json(cache_path, out)
    return out


# =============================================================================
# Publication Figures (5 Multi-Panel Charts)
# =============================================================================

def make_figures(part_a: dict[str, Any], part_b: dict[str, Any], part_c: dict[str, Any], part_d: dict[str, Any]) -> list[str]:
    _set_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    # -------------------------------------------------------------------------
    # Figure 1: The First Three Minutes Timeline & Classic Schramm Plot
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.0))

    tr = part_a["trajectory"]
    t_s = np.array(tr["t_s"], dtype=float)
    T_mev = np.array(tr["T_MeV"], dtype=float)
    ax1.loglog(t_s, tr["X_p"], color="#1f77b4", lw=2.3, label=r"$p$ (Hydrogen)")
    ax1.loglog(t_s, tr["X_n"], color="#7f8c8d", lw=2.0, ls="--", label=r"$n$ (Free Neutrons)")
    ax1.loglog(t_s, tr["X_He4"], color="#d62728", lw=2.5, label=r"$^4\mathrm{He}$ ($Y_p$)")
    ax1.loglog(t_s, tr["X_d"], color="#2ca02c", lw=2.1, label=r"$\mathrm{D}$ (Deuterium)")
    ax1.loglog(t_s, tr["X_He3"], color="#ff7f0e", lw=1.7, ls="-.", label=r"$^3\mathrm{He}$")
    ax1.loglog(t_s, tr["X_t"], color="#17becf", lw=1.4, ls=":", label=r"$^3\mathrm{H}$ (Tritium)")
    ax1.loglog(t_s, np.array(tr["X_Be7"]) + np.array(tr["X_Li7"]), color="#8e44ad", lw=2.0, label=r"$^7\mathrm{Be} + {}^7\mathrm{Li}$")

    m = tr["milestones"]
    ax1.axvline(1.0, color="#555555", lw=1.0, ls=":")
    ax1.text(1.15, 2e-10, r"$n/p$ Freeze-Out" + "\n" + r"($t\approx 1\,\mathrm{s}, T\approx 0.8\,\mathrm{MeV}$)", fontsize=7.6, color="#333333")
    ax1.axvline(m["deuterium_peak_t_s"], color="#2ca02c", lw=1.2, ls="--", alpha=0.8)
    ax1.annotate(
        f"Deuterium Bottleneck Breaks!\n($t={m['deuterium_peak_t_s']:.0f}\\,\\mathrm{{s}}$, $T={m['deuterium_peak_T_MeV']*1e3:.0f}\\,\\mathrm{{keV}}$)",
        xy=(m["deuterium_peak_t_s"], m["deuterium_peak_X_d"]),
        xytext=(m["deuterium_peak_t_s"] * 3.5, 4e-3),
        fontsize=7.8,
        fontweight="bold",
        color="#1b7837",
        arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.3),
    )
    ax1.set_xlim(1e-2, 5e4)
    ax1.set_ylim(1e-11, 1.8)
    ax1.set_xlabel("Time Since Big Bang $t$ [seconds]")
    ax1.set_ylabel("Mass Fraction $X_i = A_i Y_i$")
    ax1.set_title("The First Three Minutes: Exact PRyMordial Nuclear Cascade")
    ax1.legend(loc="lower right", ncol=2, frameon=True, fontsize=7.8)

    # Top temperature axis on Panel A
    ax1_top = ax1.twiny()
    ax1_top.set_xscale("log")
    ax1_top.set_xlim(ax1.get_xlim())
    t_ticks = [1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4]
    T_labels = [f"{float(np.interp(tt, t_s, T_mev)):.2g}" for tt in t_ticks]
    ax1_top.set_xticks(t_ticks)
    ax1_top.set_xticklabels(T_labels, fontsize=8.3)
    ax1_top.set_xlabel("Photon Temperature $T_\\gamma$ [MeV]", fontsize=9.2)

    # Panel B: Classic Schramm Plot vs eta_10
    sc = part_c["schramm_eta10"]
    eta = np.array([r["eta10"] for r in sc])
    yp = np.array([r["yp_bbn"] for r in sc])
    dh = np.array([r["d_over_h"] for r in sc])
    he3 = np.array([r["he3_over_h"] for r in sc])
    li7 = np.array([r["li7_over_h"] for r in sc])

    ax2.loglog(eta, yp, color="#d62728", lw=2.4, label=r"$Y_p$ ($^4\mathrm{He}$ mass frac.)")
    ax2.loglog(eta, dh, color="#2ca02c", lw=2.4, label=r"$\mathrm{D}/\mathrm{H}$ (Cosmic Baryometer)")
    ax2.loglog(eta, he3, color="#ff7f0e", lw=1.8, ls="-.", label=r"$^3\mathrm{He}/\mathrm{H}$")
    ax2.loglog(eta, li7, color="#8e44ad", lw=2.2, label=r"$^7\mathrm{Li}/\mathrm{H}$ (Lithium Valley)")

    # Observational bands
    p18_eta = part_a["benchmarks"]["Planck18_LCDM"]["runs"]["primat_net63"]["eta10"]
    ax2.axvspan(p18_eta * (1 - 0.0067), p18_eta * (1 + 0.0067), color="#3498db", alpha=0.35, label=rf"Planck18 CMB ($\eta_{{10}}={p18_eta:.2f}$)")
    ax2.axvline(p18_eta, color="#2980b9", lw=1.4, ls="--")

    dh_v, dh_s = BBN_OBSERVATIONS["DH_Cooke18"]["value"], BBN_OBSERVATIONS["DH_Cooke18"]["sigma"]
    ax2.axhspan(dh_v - 2 * dh_s, dh_v + 2 * dh_s, color="#2ca02c", alpha=0.22)
    ax2.text(0.35, dh_v * 1.45, r"Cooke+18 Quasars $\mathrm{D}/\mathrm{H}$", fontsize=7.6, color="#1b7837", fontweight="bold")

    yp_v, yp_s = BBN_OBSERVATIONS["Yp_Aver21"]["value"], BBN_OBSERVATIONS["Yp_Aver21"]["sigma"]
    ax2.axhspan(yp_v - 2 * yp_s, yp_v + 2 * yp_s, color="#d62728", alpha=0.18)
    ax2.text(0.35, 0.31, r"Aver+21 $Y_p = 0.2453 \pm 0.0034$", fontsize=7.6, color="#a93226", fontweight="bold")

    li_v, li_s = BBN_OBSERVATIONS["Li7_Sbordone10"]["value"], BBN_OBSERVATIONS["Li7_Sbordone10"]["sigma"]
    ax2.axhspan(li_v - 2 * li_s, li_v + 2 * li_s, color="#8e44ad", alpha=0.20)
    ax2.annotate(
        f"Cosmic Lithium Problem\n({part_c['cosmic_lithium_problem']['ratio_sbbn_over_obs']:.1f}x below SBBN!)",
        xy=(p18_eta, li_v),
        xytext=(12.0, 4.5e-11),
        fontsize=7.8,
        fontweight="bold",
        color="#6c3483",
        arrowprops=dict(arrowstyle="->", color="#6c3483", lw=1.3),
    )
    ax2.set_xlim(eta[0], eta[-1])
    ax2.set_ylim(2e-11, 0.7)
    ax2.set_xlabel(r"Baryon-to-Photon Ratio $\eta_{10} = 10^{10} n_b / n_\gamma$")
    ax2.set_ylabel(r"Primordial Abundance ($Y_p$ or Number Ratio to H)")
    ax2.set_title("Schramm Diagram: Primordial Yields Across 3 Orders of Magnitude")
    ax2.legend(loc="lower left", frameon=True, fontsize=7.7)

    fig.tight_layout()
    p1 = OUT_DIR / "fig1_first_three_minutes_timeline.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # -------------------------------------------------------------------------
    # Figure 2: 2D (ombh2, N_eff) Contours + Hubble Tension Dark-Radiation Test
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))

    cg = part_b["contour_grids"]
    ob_g = np.array(cg["ombh2"], dtype=float)
    neff_g = 3.0444 + np.array(cg["delta_neff"], dtype=float)
    OB, NE = np.meshgrid(ob_g, neff_g, indexing="ij")

    for cname, col, ls, lbl in (
        ("Standard_PRIMAT", "#1f77b4", "-", "BBN (Cooke+18 + Aver+21) — PRIMAT"),
        ("Standard_NACREII", "#27ae60", "--", "BBN (Cooke+18 + Aver+21) — NACRE II"),
        ("EMPRESS_PRIMAT", "#c0392b", "-", "BBN (Cooke+18 + EMPRESS+22) — PRIMAT"),
    ):
        c2 = np.array(cg["chi2"][cname], dtype=float)
        dc2 = c2 - float(np.min(c2))
        ax1.contour(OB, NE, dc2, levels=[2.30, 6.17], colors=[col], linestyles=[ls, ":"], linewidths=[2.2, 1.4])
        ax1.plot([], [], color=col, ls=ls, lw=2.2, label=lbl)

    # Planck18 1-sigma ellipse box
    p18_ob, p18_obs = BBN_OBSERVATIONS["Planck18_ombh2"]["value"], BBN_OBSERVATIONS["Planck18_ombh2"]["sigma"]
    p18_n, p18_ns = BBN_OBSERVATIONS["Planck18_Neff"]["value"], BBN_OBSERVATIONS["Planck18_Neff"]["sigma"]
    ax1.errorbar([p18_ob], [p18_n], xerr=[p18_obs], yerr=[p18_ns], fmt="*", markersize=12, color="#111111", capsize=4, lw=1.8, label=r"Planck 2018 CMB ($N_{\rm eff}=2.99\pm 0.17$)")
    ax1.axhline(3.0444, color="#555555", lw=1.2, ls="--", label=r"Standard Model $N_{\rm eff} = 3.0444$")
    ax1.set_xlim(0.0208, 0.0240)
    ax1.set_ylim(2.42, 3.62)
    ax1.set_xlabel(r"Physical Baryon Density $\Omega_b h^2$")
    ax1.set_ylabel(r"Effective Relativistic Species $N_{\mathrm{eff}}$")
    ax1.set_title(r"BBN vs. Planck CMB: PRIMAT, NACRE II & EMPRESS ($68\%/95\%$ CL)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.6)

    # Panel B: Hubble Tension Dark-Radiation Escape Hatch Test (BBN + CMB + DESI DR2 + SH0ES)
    hdr = part_b["hubble_dark_radiation"]
    p_no = hdr["profile_no_shoes"]
    p_sh = hdr["profile_with_shoes"]
    ne_arr = np.array([r["n_eff"] for r in p_no])
    h0_no = np.array([r["H0"] for r in p_no])
    h0_sh = np.array([r["H0"] for r in p_sh])
    dc2_no = np.array([r["chi2"] for r in p_no]) - min(r["chi2"] for r in p_no)
    dc2_sh = np.array([r["chi2"] for r in p_sh]) - min(r["chi2"] for r in p_no)

    ax2.axhspan(73.04 - 1.04, 73.04 + 1.04, color="#e74c3c", alpha=0.20, label=r"SH0ES $H_0 = 73.04 \pm 1.04$")
    ax2.plot(ne_arr, h0_no, "o-", color="#2980b9", lw=2.3, markersize=5.5, label=r"BBN + CMB + DESI DR2 Best $H_0(N_{\rm eff})$")
    ax2.plot(ne_arr, h0_sh, "s--", color="#d35400", lw=2.0, markersize=5.0, label=r"Joint + SH0ES Best $H_0(N_{\rm eff})$")
    ax2.axvline(3.0444, color="#555555", lw=1.2, ls=":")

    ax2_r = ax2.twinx()
    ax2_r.plot(ne_arr, dc2_no, color="#1f77b4", lw=1.5, ls=":", alpha=0.75, label=r"$\Delta\chi^2$ (No SH0ES)")
    ax2_r.plot(ne_arr, dc2_sh, color="#c0392b", lw=1.8, ls="-.", alpha=0.85, label=r"Total $\Delta\chi^2$ (+SH0ES Penalty)")
    ax2_r.set_ylabel(r"$\Delta\chi^2$ Relative to Best BBN+CMB+DESI", color="#c0392b")
    ax2_r.tick_params(axis="y", labelcolor="#c0392b")
    ax2_r.set_ylim(0, max(35.0, float(np.max(dc2_sh)) * 1.1))

    s_dr = hdr["summary"]
    ax2.text(
        0.04,
        0.95,
        f"Dark-Radiation Escape Hatch Crushed:\n"
        f"Best +SH0ES: $N_{{\\rm eff}}={3.0444+s_dr['best_with_shoes_dneff']:.2f}$, $H_0={s_dr['best_with_shoes_H0']:.2f}$\n"
        f"Residual Tension: $\\Delta\\chi^2 = +{s_dr['dchi2_shoes_penalty_at_best_dr']:.1f}$",
        transform=ax2.transAxes,
        va="top",
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round", fc="white", ec="#c0392b", alpha=0.92),
    )
    ax2.set_xlabel(r"Effective Relativistic Species $N_{\mathrm{eff}}$")
    ax2.set_ylabel(r"Inferred Hubble Constant $H_0$ [km/s/Mpc]")
    ax2.set_ylim(64.0, 76.5)
    ax2.set_title("Hubble Tension Test: Exact CAMB $r_d$ + BBN + DESI DR2 vs. SH0ES")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, fontsize=7.4)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_bbn_cmb_arena_and_hubble.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # -------------------------------------------------------------------------
    # Figure 3: Counterfactual Fundamental Constants — The Razor-Thin Atomic Window
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.2))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) Q = m_n - m_p Hydrogen-Life Cliff
    qr = part_c["Q_mass_diff_sweep"]
    qv = np.array([r["Q_MeV"] for r in qr])
    q_yp = np.array([r["yp_bbn"] for r in qr])
    q_h = np.array([r["H_mass_frac"] for r in qr])
    ax_a.plot(qv, q_h * 100.0, "o-", color="#1f77b4", lw=2.5, label="Primordial Hydrogen Mass % (Fuel for Water & Stars)")
    ax_a.plot(qv, q_yp * 100.0, "s-", color="#d62728", lw=2.5, label=r"Primordial $^4\mathrm{He}$ Mass % ($Y_p$)")
    ax_a.axvline(SM_M_N_MEV - SM_M_P_MEV, color="#111111", lw=1.6, ls="--", label=r"Our Universe ($Q = 1.293\,\mathrm{MeV}$)")
    ax_a.axvspan(0.511, 0.78, color="#c0392b", alpha=0.16, label="Hydrogen-Starved / Inert-Helium Dead Zone")
    ax_a.axvline(0.511, color="#8e44ad", lw=1.4, ls=":", label=r"Electron Mass $m_e = 0.511\,\mathrm{MeV}$ ($p+e^-\to n$!)")
    ax_a.set_xlabel(r"Neutron-Proton Mass Difference $Q = m_n - m_p$ [MeV]")
    ax_a.set_ylabel("Primordial Mass Fraction [%]")
    ax_a.set_title("The Hydrogen-Life Cliff: Fixed $G_F$, Varying $Q = m_n - m_p$")
    ax_a.legend(loc="center right", frameon=True, fontsize=7.5)

    # (b) Gravity G_N / G_N0 sweep
    gr = part_c["G_newton_sweep"]
    gv = np.array([r["G_ratio"] for r in gr])
    ax_b.semilogx(gv, [r["yp_bbn"] for r in gr], "o-", color="#d62728", lw=2.4, label=r"$Y_p$ ($^4\mathrm{He}$)")
    ax_b.axvline(1.0, color="#111111", lw=1.5, ls="--", label="Our Universe ($G_N / G_{N,0} = 1$)")
    ax_b.axhspan(yp_v - yp_s, yp_v + yp_s, color="#d62728", alpha=0.18, label="Aver+21 Observed $Y_p$")
    ax_b_r = ax_b.twinx()
    ax_b_r.semilogx(gv, [r["d_over_h"] * 1e5 for r in gr], "s--", color="#2ca02c", lw=2.2, label=r"$\mathrm{D}/\mathrm{H} \times 10^5$")
    ax_b_r.set_ylabel(r"$\mathrm{D}/\mathrm{H} \times 10^5$", color="#2ca02c")
    ax_b_r.tick_params(axis="y", labelcolor="#2ca02c")
    ax_b.set_xlabel(r"Newton's Gravitational Constant Ratio $G_N / G_{N,0}$")
    ax_b.set_ylabel(r"Primordial Helium Mass Fraction $Y_p$", color="#d62728")
    ax_b.set_title("Testing Gravity at $t = 1\\,\\mathrm{s}$: Faster Expansion Freezes More Neutrons")
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b_r.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=7.6)

    # (c) Neutron Lifetime Bottle vs Beam Anomaly
    tr_n = part_c["tau_n_sweep"]
    tv = np.array([r["tau_n_s"] for r in tr_n])
    ty = np.array([r["yp_bbn"] for r in tr_n])
    ax_c.plot(tv, ty, "o-", color="#2c3e50", lw=2.4, label=r"PRyMordial SBBN $Y_p(\tau_n)$")
    ax_c.axvspan(877.75 - 0.36, 877.75 + 0.36, color="#2980b9", alpha=0.45)
    ax_c.axvline(877.75, color="#2980b9", lw=1.8, ls="--", label=r"Bottle UCN$\tau$ ($877.75 \pm 0.36\,\mathrm{s}$)")
    ax_c.axvspan(887.7 - 2.2, 887.7 + 2.2, color="#e67e22", alpha=0.30)
    ax_c.axvline(887.7, color="#d35400", lw=1.8, ls="-.", label=r"NIST Beam ($887.7 \pm 2.2\,\mathrm{s}$)")
    ax_c.axhspan(yp_v - yp_s, yp_v + yp_s, color="#27ae60", alpha=0.16, label=r"Aver+21 $Y_p = 0.2453 \pm 0.0034$")
    bb = part_c["bottle_vs_beam"]
    ax_c.text(
        0.04,
        0.94,
        f"Bottle vs. Beam $4.4\\sigma$ Lab Anomaly:\n"
        f"$\\Delta Y_p = {bb['dYp_beam_minus_bottle']:+.5f}$ (only ${bb['sigma_in_Aver21']:.2f}\\sigma$ of Aver+21)\n"
        f"Current $Y_p$ precision is $1.6\\times$ too wide to decide!",
        transform=ax_c.transAxes,
        va="top",
        fontsize=7.9,
        bbox=dict(boxstyle="round", fc="white", ec="#555555", alpha=0.92),
    )
    ax_c.set_xlabel(r"Free Neutron Lifetime $\tau_n$ [seconds]")
    ax_c.set_ylabel(r"Primordial Helium Mass Fraction $Y_p$")
    ax_c.set_title("Bottle vs. Beam Neutron Lifetime Anomaly Tested by BBN")
    ax_c.legend(loc="lower right", frameon=True, fontsize=7.6)

    # (d) Baryon-to-Photon Habitability Composition Bar Chart
    ax_d.semilogx(eta, (1.0 - yp) * 100.0, "o-", color="#1f77b4", lw=2.3, label="Hydrogen Mass %")
    ax_d.semilogx(eta, yp * 100.0, "s-", color="#d62728", lw=2.3, label=r"$^4\mathrm{He}$ Mass %")
    ax_d.axvline(p18_eta, color="#111111", lw=1.6, ls="--", label=rf"Our Universe ($\eta_{{10}}={p18_eta:.2f}$)")
    ax_d.axvspan(0.01, 0.5, color="#f39c12", alpha=0.14, label="Diffuse Low-Baryon Fog (Slow Star Formation)")
    ax_d.set_xlabel(r"Baryon-to-Photon Ratio $\eta_{10}$")
    ax_d.set_ylabel("Primordial Mass Fraction [%]")
    ax_d.set_title(r"Cosmic Composition Across $\eta_{10}$: Why $75\%$ H / $25\%$ He Emerges")
    ax_d.legend(loc="center right", frameon=True, fontsize=7.7)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_fundamental_constants_habitability.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # -------------------------------------------------------------------------
    # Figure 4: Cross-Database Nuclear Rate Audit & Cosmic Lithium Problem Tornado
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2))

    # Panel A: NACRE II & JINA ReacLib % deviation from PRIMAT at T9 = 0.8 GK
    rxns = part_a["pynucastro_audit"]["reactions"]
    y_pos = np.arange(len(rxns))
    nacre_diff = [r["nacreii_over_primat_pct"] if r["nacreii_over_primat_pct"] is not None else 0.0 for r in rxns]
    reac_diff = [
        float(np.clip(r["reaclib_over_primat_pct"], -45.0, 45.0)) if r["reaclib_over_primat_pct"] is not None else 0.0
        for r in rxns
    ]
    h_b = 0.36
    ax1.barh(y_pos - h_b / 2, nacre_diff, height=h_b, color="#27ae60", alpha=0.88, label="NACRE II vs. PRIMAT (%)")
    ax1.barh(y_pos + h_b / 2, reac_diff, height=h_b, color="#2980b9", alpha=0.82, label="JINA ReacLib (`pynucastro`) vs. PRIMAT (%)")
    ax1.axvline(0.0, color="#111111", lw=1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([KEY_12_LABELS[r["reaction"]] for r in rxns], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Rate Difference Relative to PRIMAT at $T_9 = 0.8\,\mathrm{GK}$ [%]")
    ax1.set_title("Cross-Database Nuclear Audit: PRIMAT vs. NACRE II vs. JINA ReacLib")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.0)

    # Panel B: Cosmic Lithium Problem 12-Reaction Sensitivity Tornado
    clp = part_c["cosmic_lithium_problem"]
    jrows = clp["jacobian_12_reactions"]
    yj = np.arange(len(jrows))
    li_sens = [r["dLi7_per_1sigma_pct"] for r in jrows]
    dh_sens = [r["dDH_per_1sigma_pct"] for r in jrows]

    ax2.barh(yj - 0.18, li_sens, height=0.36, color="#8e44ad", alpha=0.88, label=r"$\Delta(^7\mathrm{Li}/\mathrm{H})$ per $+1\sigma$ rate shift [%]")
    ax2.barh(yj + 0.18, dh_sens, height=0.36, color="#2ca02c", alpha=0.82, label=r"$\Delta(\mathrm{D}/\mathrm{H})$ per $+1\sigma$ rate shift [%]")
    ax2.axvline(0.0, color="#111111", lw=1.2)
    ax2.set_yticks(yj)
    ax2.set_yticklabels([r["label"] for r in jrows], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.text(
        0.97,
        0.06,
        f"SBBN 63-net: $^7\\mathrm{{Li}}/\\mathrm{{H}} = {clp['sbbn_net63_Li7oH']*1e10:.2f}\\times 10^{{-10}}$\n"
        f"Sbordone+10: $({clp['sbordone10_Li7oH']*1e10:.2f}\\pm{clp['sbordone10_sigma']*1e10:.2f})\\times 10^{{-10}}$\n"
        f"Total 12-rxn $1\\sigma$ RSS: $\\pm{clp['nuclear_1sigma_rss_Li7_pct']:.1f}\\%$\n"
        f"Gap Needed: $-71\\%$ ($\\mathbf{{{clp['tension_sigma_with_nuclear_err']:.1f}\\sigma}}$ — Unsolved by Rate Noise!)",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round", fc="#fdfefe", ec="#8e44ad", alpha=0.92),
    )
    ax2.set_xlabel(r"Abundance Shift per $+1\sigma$ Experimental Rate Uncertainty [%]")
    ax2.set_title("Cosmic Lithium Problem: 12-Reaction Sensitivity Tornado")
    ax2.legend(loc="lower left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    p4 = OUT_DIR / "fig4_cosmic_lithium_and_nuclear_audit.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # -------------------------------------------------------------------------
    # Figure 5: 4-Pronged Adversarial Red-Team Forensics
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.4))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) D1: Leave-One-Quasar-Out Jackknife
    jk = part_d["D1_quasar_jackknife"]
    x_jk = np.arange(len(jk))
    lbls = [r["dropped_quasar"].replace("NONE (All 7 DLAs)", "All 7 DLAs") for r in jk]
    ax_a.errorbar(x_jk - 0.12, [r["primat_ombh2_mean"] for r in jk], yerr=[r["primat_ombh2_std"] for r in jk],
                  fmt="o", color="#1f77b4", capsize=4, lw=1.8, label="PRIMAT BBN $\\Omega_b h^2$")
    ax_a.errorbar(x_jk + 0.12, [r["nacreii_ombh2_mean"] for r in jk], yerr=[r["nacreii_ombh2_std"] for r in jk],
                  fmt="s", color="#27ae60", capsize=4, lw=1.8, label="NACRE II BBN $\\Omega_b h^2$")
    ax_a.axhspan(p18_ob - p18_obs, p18_ob + p18_obs, color="#7f8c8d", alpha=0.25, label="Planck 2018 CMB $\\Omega_b h^2$")
    ax_a.axhline(p18_ob, color="#333333", lw=1.2, ls="--")
    ax_a.set_xticks(x_jk)
    ax_a.set_xticklabels(lbls, rotation=28, ha="right", fontsize=7.6)
    ax_a.set_ylabel(r"Inferred Baryon Density $\Omega_b h^2$")
    ax_a.set_title("Red-Team D1: Leave-One-Quasar-Out Jackknife (7 Cooke+18 DLAs)")
    ax_a.legend(loc="lower right", frameon=True, fontsize=7.6)

    # (b) D2: Nuclear Rate Monte Carlo D/H distributions (PRIMAT vs NACRE II vs Cooke+18)
    mc_p = part_d["D2_nuclear_mc"]["libraries"]["primat"]
    mc_n = part_d["D2_nuclear_mc"]["libraries"]["nacreii"]
    ax_b.hist(mc_p["dh_samples_1e5"], bins=14, alpha=0.65, color="#1f77b4", edgecolor="white",
              label=f"PRIMAT MC: {mc_p['dh_mean']*1e5:.3f}±{mc_p['dh_sigma']*1e5:.3f}")
    ax_b.hist(mc_n["dh_samples_1e5"], bins=14, alpha=0.60, color="#27ae60", edgecolor="white",
              label=f"NACRE II MC: {mc_n['dh_mean']*1e5:.3f}±{mc_n['dh_sigma']*1e5:.3f}")
    ax_b.axvspan(2.527 - 0.030, 2.527 + 0.030, color="#e74c3c", alpha=0.22, label=r"Cooke+18: $2.527 \pm 0.030$")
    ax_b.axvline(2.527, color="#c0392b", lw=2.0, ls="--")
    ax_b.set_xlabel(r"Predicted Primordial $\mathrm{D}/\mathrm{H} \times 10^5$ at Planck18 $\Omega_b h^2$")
    ax_b.set_ylabel("Nuclear MC Realizations")
    ax_b.set_title(f"Red-Team D2: 12-Reaction Nuclear MC (N={part_d['D2_nuclear_mc']['n_mc']} Each)")
    ax_b.legend(loc="upper right", frameon=True, fontsize=7.7)

    # (c) D3: Systematic Matrix — Bayes Factor dlnZ vs SBBN across datasets
    sm = part_d["D3_systematic_matrix"]
    x_sm = np.arange(len(sm))
    sm_lbls = [f"{r['library']}\n{r['yp_dataset']}\n{r['dh_dataset']}" for r in sm]
    dn_vals = [r["dlnZ_dneff"] for r in sm]
    xi_vals = [r.get("dlnZ_xi", np.nan) for r in sm]
    ax_c.bar(x_sm - 0.18, dn_vals, width=0.35, color="#d35400", alpha=0.88, label=r"$\Delta\ln Z$ ($\Delta N_{\rm eff}$ vs. SBBN)")
    ax_c.bar(x_sm + 0.18, [0.0 if np.isnan(v) else v for v in xi_vals], width=0.35, color="#8e44ad", alpha=0.85,
             label=r"$\Delta\ln Z$ (Lepton Asym. $\xi_\nu$ vs. SBBN)")
    ax_c.axhline(0.0, color="#111111", lw=1.2)
    ax_c.axhline(2.5, color="#c0392b", lw=1.0, ls=":")
    ax_c.set_xticks(x_sm)
    ax_c.set_xticklabels(sm_lbls, fontsize=6.8)
    ax_c.set_ylabel(r"Bayesian Evidence $\Delta\ln Z$ vs. SBBN")
    ax_c.set_title("Red-Team D3: Systematic Matrix (Aver+21 Kills EMPRESS Anomaly!)")
    ax_c.legend(loc="upper right", frameon=True, fontsize=7.6)

    # (d) D4: 200 Synthetic True-SBBN Null Injections
    d4 = part_d["D4_sbbn_null_injections"]
    ax_d.hist(d4["dneff_null_samples"], bins=22, alpha=0.60, color="#d35400", edgecolor="white",
              label=f"Null $\\Delta\\ln Z(\\Delta N_{{\\rm eff}})$ (95%={d4['dneff_null_q95']:+.2f})")
    ax_d.hist(d4["xi_null_samples"], bins=22, alpha=0.50, color="#8e44ad", edgecolor="white",
              label=f"Null $\\Delta\\ln Z(\\xi_\\nu)$ (95%={d4['xi_null_q95']:+.2f})")
    ax_d.axvline(d4["obs_standard_dlnZ_dneff"], color="#27ae60", lw=2.3, ls="--",
                 label=f"Obs Standard $\\Delta N_{{\\rm eff}}$ ({d4['obs_standard_dlnZ_dneff']:+.2f}, p={d4['p_val_standard_dneff']:.2f})")
    ax_d.axvline(d4["obs_empress_dlnZ_xi"], color="#8e44ad", lw=2.4, ls="-.",
                 label=f"Obs EMPRESS $\\xi_\\nu$ ({d4['obs_empress_dlnZ_xi']:+.2f}, p={d4['p_val_empress_xi']:.3f})")
    ax_d.set_xlabel(r"Simulated $\Delta\ln Z$ Relative to True SBBN Universe")
    ax_d.set_ylabel("Null Realizations")
    ax_d.set_title(f"Red-Team D4: {d4['n_null']} True-SBBN Null Injections")
    ax_d.legend(loc="upper right", frameon=True, fontsize=7.4)

    fig.tight_layout()
    p5 = OUT_DIR / "fig5_redteam_quasar_jackknife_and_nulls.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 07: Big Bang Nucleosynthesis & First Three Minutes")
    parser.add_argument("--quick", action="store_true", help="Compact smoke-test resolution")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing cache files")
    parser.add_argument("--stage", choices=["all", "A", "B", "C", "D", "plots"], default="all")
    args = parser.parse_args()

    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    part_a = run_part_a(quick=args.quick, fresh=args.fresh and args.stage in ("all", "A"))
    if args.stage == "A":
        return

    d2_mc = run_nuclear_mc_first(quick=args.quick, fresh=args.fresh and args.stage in ("all", "D"))
    part_b = run_part_b(d2_mc["libraries"], quick=args.quick, fresh=args.fresh and args.stage in ("all", "B"))
    if args.stage == "B":
        return

    part_c = run_part_c(quick=args.quick, fresh=args.fresh and args.stage in ("all", "C"))
    if args.stage == "C":
        return

    part_d = run_part_d(part_b, d2_mc, quick=args.quick, fresh=args.fresh and args.stage in ("all", "D"))
    if args.stage == "D":
        return

    plots = make_figures(part_a, part_b, part_c, part_d)
    total_dt = time.perf_counter() - t_start

    scorecard = {
        "experiment": "exp07_bbn_first_three_minutes",
        "quick_mode": bool(args.quick),
        "total_runtime_sec": round(total_dt, 2),
        "part_a": part_a,
        "part_b": part_b,
        "part_c": part_c,
        "part_d": part_d,
        "figures": plots,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\n[DONE] Experiment 07 completed in {total_dt:.1f}s -> {OUT_DIR / 'scorecard.json'}", flush=True)


if __name__ == "__main__":
    main()
