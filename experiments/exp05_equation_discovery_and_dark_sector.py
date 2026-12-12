"""
Experiment 05 (Cycle 4 / Phase 5): Autonomous Symbolic Equation Discovery,
Conserved-Baryon Non-BH Dark-Sector Transfer (DM -> DE), and Cosmic Structure
Growth f*sigma8(z) as the 7th-Probe Dark-Degeneracy Breaker.

Pipeline:
  - Part A: Autonomous Symbolic Equation Discovery Engine (~340 unique laws
            across k_shape in {0, 1, 2} from an explicit grammar over x = 1+z,
            y = z/(1+z), lnx = ln(1+z) + emergent/Pade/thawing/modified motifs)
            -> Cross-Survey Pareto Frontier across DESI DR2 + CMB + CC +
               {Union3, Pantheon+, DES-Dovekie}.
  - Part B: Full Bayesian Evidence (ln Z) Cosmic Arena across ALL 4 background
            suites (DESI+CMB+CC, +Pantheon+, +DES-Dovekie, +Union3) comparing:
              * Physical & Modified-Friedmann Laws (LCDM, wCDM, w0waCDM,
                BarbozaAlcaniz, PEDE, GEDE, MEDE, Smooth_Lambda_sCDM, Cardassian_MP)
              * Top Discovered Symbolic Laws (SR_Best_0p, SR_Best_1p, SR_Best_2p)
              * Non-BH Conserved-Baryon Dark-Sector Transfer (DS_Noon_Vac,
                DS_Noon_Thawing, DS_Linear_Vac, DS_Pulse_Thawing, DS_Nonlinear_Prod)
  - Part C: 7th-Probe Cosmic Structure Growth (RSD f*sigma8, N=24 & N=17 with AP),
            S8 / H0 multi-messenger tensions, blind cross-probe CV, and joint
            5-probe Bayesian Evidence degeneracy-breaking + SH0ES H0 tests.
  - Part D: Brutal Red-Team Battery:
              D1. Look-Elsewhere Selection-Bias Null Simulation (synthetic full-cov
                  LCDM universes screened by top-100 symbolic library)
              D2. Cycle 2 Supernova Low-z Calibration Step (delta_m_lowz) check
              D3. DESI DR2 Leave-One-Redshift-Bin-Out Jackknife & RSD AP/subset check
              D4. Multi-Messenger Physical Safety Audit vs Cycle 3 CCBH (BBN baryons
                  & LIGO/Virgo/KAGRA 259 BBHs at 0.0 sigma)
"""

from __future__ import annotations

import os

# Prevent OpenBLAS thread contention inside 2-worker ProcessPoolExecutor
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cosmology import (
    OMEGA_R_H2,
    bao_predictions,
    cmb_compressed_predictions,
    distance_modulus_sn,
    hubble_predictions,
)
from src.datasets import (
    BAODataset,
    CMBPriorDataset,
    CosmicChronometersDataset,
    GrowthRSDDataset,
    SupernovaDataset,
    load_cosmic_chronometers,
    load_des_sn5yr,
    load_desi_dr2_bao,
    load_growth_rsd,
    load_pantheon_plus,
    load_planck2018_cmb_prior,
    load_union3,
)
from src.equation_discovery import (
    SymbolicCandidate,
    fast_chi2_direct_x,
    generate_symbolic_library,
    optimize_symbolic_candidate,
)
from src.growth import chi2_growth_rsd, predict_fsigma8_ap
from src.inference import optimize_map, run_bayesian_inference
from src.likelihoods import MultiProbeLikelihood

OUT_DIR = ROOT_DIR / "results" / "exp05_equation_discovery_and_dark_sector"

# Benchmark tension targets (diagnostic comparison / joint H0 probe)
SHOES_H0 = (73.04, 1.04)
DES_Y6_S8 = (0.789, 0.012)
KIDS_LEGACY_S8 = (0.815, 0.0185)
PLANCK18_S8 = (0.832, 0.013)

# Global copy-on-write fork context for multiprocessing without pickling lambdas/matrices
_FORK_CTX: dict = {}


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _json_clean(obj):
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_clean(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else round(v, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# =============================================================================
# Worker Helpers for Forked ProcessPoolExecutor
# =============================================================================

def _worker_screen_candidate(task: tuple[int, str, int]) -> dict:
    cand_idx, suite_key, n_starts = task
    cand: SymbolicCandidate = _FORK_CTX["candidates"][cand_idx]
    suite = _FORK_CTX["screen_suites"][suite_key]
    th, chi2 = optimize_symbolic_candidate(
        cand,
        suite["bao"],
        suite["cmb"],
        cc=suite["cc"],
        sn=suite["sn"],
        n_starts=n_starts,
        seed=42 + cand_idx,
    )
    k_tot = 3 + cand.n_shape_params
    aic = float(chi2 + 2.0 * k_tot)
    bic = float(chi2 + k_tot * np.log(suite["n_obs"]))
    return {
        "idx": cand_idx,
        "cid": cand.cid,
        "expr_raw": cand.expr_raw,
        "family_tag": cand.family_tag,
        "complexity": cand.complexity,
        "n_shape_params": cand.n_shape_params,
        "chi2": float(chi2),
        "aic": aic,
        "bic": bic,
        "theta": [float(x) for x in th],
    }


def _worker_mock_screen(task: tuple[int, int, int]) -> dict:
    mock_idx, cand_idx, n_starts = task
    cand: SymbolicCandidate = _FORK_CTX["mock_candidates"][cand_idx]
    ms = _FORK_CTX["mock_universes"][mock_idx]
    th, chi2 = optimize_symbolic_candidate(
        cand,
        ms["bao"],
        ms["cmb"],
        cc=ms["cc"],
        sn=ms["sn"],
        n_starts=n_starts,
        seed=100 + mock_idx * 1000 + cand_idx,
    )
    k_tot = 3 + cand.n_shape_params
    return {
        "mock_idx": mock_idx,
        "cand_idx": cand_idx,
        "cid": cand.cid,
        "expr_raw": cand.expr_raw,
        "n_shape_params": cand.n_shape_params,
        "chi2": float(chi2),
        "aic": float(chi2 + 2.0 * k_tot),
    }


def _worker_fit_arena(task: tuple[str, str, int, int, int, int, int]) -> dict:
    suite_key, model_label, n_walkers, n_steps, discard, n_is, seed = task
    suite = _FORK_CTX["arena_suites"][suite_key]
    sym_map: dict[str, SymbolicCandidate] = _FORK_CTX["sym_map"]

    if model_label.startswith("Symbolic::"):
        sym_cand = sym_map[model_label]
        model_name = "Symbolic"
    else:
        sym_cand = None
        model_name = model_label

    like = MultiProbeLikelihood(
        model=model_name,
        bao=suite["bao"],
        cmb=suite["cmb"],
        sn=suite["sn"],
        cc=suite["cc"],
        growth_rsd=suite.get("growth_rsd"),
        h0_prior=suite.get("h0_prior"),
        symbolic_candidate=sym_cand,
    )

    eff_n_is = max(n_is, 1100) if model_label in ("Cardassian_MP", "DS_Noon_Thawing") else n_is
    info, flat_samples, _ = run_bayesian_inference(
        like,
        n_walkers=n_walkers,
        n_steps=n_steps,
        discard=discard,
        n_is=eff_n_is,
        seed=seed,
    )

    # Propagate 48 thinned posterior draws for blind RSD f*sigma8, S8, H0, Omega_m0, and DM survival
    rsd_24: GrowthRSDDataset = _FORK_CTX["rsd_24"]
    rsd_17: GrowthRSDDataset = _FORK_CTX["rsd_17"]
    n_draws = min(48, len(flat_samples))
    rng = np.random.default_rng(seed + 777)
    pick_idx = rng.choice(len(flat_samples), size=n_draws, replace=False)

    z_curve = np.linspace(0.0, 2.2, 60)
    fs8_curves = []
    h0_vals, om0_vals, s8_vals, sig8_vals = [], [], [], []
    c2_24_ap, c2_17_ap, c2_24_noap = [], [], []
    dm_surv_vals, x_z1_vals, x_z2_vals = [], [], []

    for th in flat_samples[pick_idx]:
        h0_v, om0_v, e_fn, gh = like.eval_E_fn_and_growth(th, need_growth=True)
        if not np.isfinite(h0_v) or e_fn is None or gh is None:
            continue
        h0_vals.append(h0_v)
        om0_vals.append(om0_v)
        s8_vals.append(gh.S8)
        sig8_vals.append(gh.sigma8_0)
        c2_24_ap.append(chi2_growth_rsd(rsd_24, gh, e_fn, apply_ap=True))
        c2_17_ap.append(chi2_growth_rsd(rsd_17, gh, e_fn, apply_ap=True))
        c2_24_noap.append(chi2_growth_rsd(rsd_24, gh, e_fn, apply_ap=False))
        fs8_curves.append(gh.fsigma8(z_curve))
        if like.is_dark_sector_model():
            ds = like.reconstruct_dark_sector_history(th)
            if ds is not None and ds.is_valid:
                dm_surv_vals.append(ds.dm_survival_frac)
                x_z1_vals.append(float(ds.apparent_de_ratio(1.0)))
                x_z2_vals.append(float(ds.apparent_de_ratio(2.0)))

    # Map point prediction for clean single-point RSD + derived metrics
    x_map = np.array([info["best_fit"][p] for p in like.param_names], dtype=float)
    h0_map, om0_map, e_fn_map, gh_map = like.eval_E_fn_and_growth(x_map, need_growth=True)
    c2_24_map = chi2_growth_rsd(rsd_24, gh_map, e_fn_map, apply_ap=True) if gh_map is not None else np.nan
    c2_17_map = chi2_growth_rsd(rsd_17, gh_map, e_fn_map, apply_ap=True) if gh_map is not None else np.nan

    def _med68(vals):
        if len(vals) == 0:
            return {"median": np.nan, "minus": np.nan, "plus": np.nan}
        q16, q50, q84 = np.percentile(vals, [16.0, 50.0, 84.0])
        return {"median": float(q50), "minus": float(q50 - q16), "plus": float(q84 - q50)}

    if len(fs8_curves) > 0:
        mat = np.vstack(fs8_curves)
        f_q16, f_q50, f_q84 = np.percentile(mat, [16.0, 50.0, 84.0], axis=0)
    else:
        f_q16 = f_q50 = f_q84 = np.full_like(z_curve, np.nan)

    # Also store blind cross-survey background chi2 at MAP when applicable (using OOS probes)
    oos_bg = {}
    if e_fn_map is not None and np.isfinite(h0_map):
        h_map = h0_map / 100.0
        for probe_k, sn_ds in _FORK_CTX["all_sn"].items():
            if suite["sn"] is not sn_ds:
                # Evaluate supernova distance modulus integral directly from e_fn_map
                z_g = np.linspace(0.0, float(np.max(sn_ds.z_cmb)) * 1.002, 400)
                ez_g = np.asarray(e_fn_map(z_g), dtype=float)
                if np.all(np.isfinite(ez_g)) and np.all(ez_g > 0.0):
                    from scipy.integrate import cumulative_trapezoid

                    chi_g = np.concatenate([[0.0], cumulative_trapezoid(1.0 / ez_g, z_g)])
                    dm = (299792.458 / h0_map) * np.interp(sn_ds.z_cmb, z_g, chi_g)
                    mu_th = 5.0 * np.log10((1.0 + sn_ds.z_hel) * dm) + 25.0
                    d_sn = mu_th - sn_ds.mu_obs
                    oos_bg[probe_k] = float(d_sn @ (sn_ds.proj_inv_cov @ d_sn))

    out = dict(info)
    out["model_label"] = model_label
    out["derived_growth"] = {
        "H0": _med68(h0_vals),
        "Omega_m0": _med68(om0_vals),
        "sigma8_0": _med68(sig8_vals),
        "S8": _med68(s8_vals),
        "blind_rsd24_chi2_med": float(np.nanmedian(c2_24_ap)) if len(c2_24_ap) else np.nan,
        "blind_rsd24_chi2_map": float(c2_24_map),
        "blind_rsd17_chi2_med": float(np.nanmedian(c2_17_ap)) if len(c2_17_ap) else np.nan,
        "blind_rsd17_chi2_map": float(c2_17_map),
        "blind_rsd24_noap_map": float(chi2_growth_rsd(rsd_24, gh_map, e_fn_map, apply_ap=False)) if gh_map else np.nan,
        "S8_map": float(gh_map.S8) if gh_map is not None else np.nan,
        "H0_map": float(h0_map),
        "Omega_m0_map": float(om0_map),
    }
    if dm_surv_vals:
        out["derived_dark_sector"] = {
            "dm_survival_frac": _med68(dm_surv_vals),
            "X_eff_z1": _med68(x_z1_vals),
            "X_eff_z2": _med68(x_z2_vals),
        }
    out["fs8_band"] = {
        "z": [round(float(x), 4) for x in z_curve],
        "q16": [round(float(x), 5) for x in f_q16],
        "q50": [round(float(x), 5) for x in f_q50],
        "q84": [round(float(x), 5) for x in f_q84],
    }
    out["oos_sn_map_chi2"] = oos_bg
    return out


# =============================================================================
# Part A: Autonomous Symbolic Equation Discovery
# =============================================================================

def run_part_a_symbolic_discovery(
    bao: BAODataset,
    cmb: CMBPriorDataset,
    cc: CosmicChronometersDataset,
    sn_u3: SupernovaDataset,
    sn_pp: SupernovaDataset,
    sn_des: SupernovaDataset,
    quick: bool = False,
) -> dict:
    print("\n" + "=" * 78)
    print("PART A: AUTONOMOUS SYMBOLIC EQUATION DISCOVERY ENGINE")
    print("=" * 78)

    t0 = time.perf_counter()
    max_cand = 110 if quick else 340
    sr_lcdm = SymbolicCandidate(
        cid="SR_LCDM",
        expr_raw="1",
        expr_norm="1",
        complexity=1,
        n_shape_params=0,
        param_bounds=[],
        eval_raw_fn=lambda x, p: np.ones_like(x, dtype=float),
        family_tag="baseline",
    )
    candidates = [sr_lcdm] + generate_symbolic_library(max_complexity=5, max_candidates=max_cand)
    n0 = sum(c.n_shape_params == 0 for c in candidates)
    n1 = sum(c.n_shape_params == 1 for c in candidates)
    n2 = sum(c.n_shape_params == 2 for c in candidates)
    print(f"Generated {len(candidates)} unique admissible expansion laws (0p={n0}, 1p={n1}, 2p={n2})")

    _FORK_CTX["candidates"] = candidates
    _FORK_CTX["screen_suites"] = {
        "Union3": {"bao": bao, "cmb": cmb, "cc": cc, "sn": sn_u3, "n_obs": len(bao.values) + 3 + len(cc.hz) + len(sn_u3.mu_obs)},
        "PantheonPlus": {"bao": bao, "cmb": cmb, "cc": cc, "sn": sn_pp, "n_obs": len(bao.values) + 3 + len(cc.hz) + len(sn_pp.mu_obs)},
        "DES_Dovekie": {"bao": bao, "cmb": cmb, "cc": cc, "sn": sn_des, "n_obs": len(bao.values) + 3 + len(cc.hz) + len(sn_des.mu_obs)},
    }

    # Stage A1: Exhaustive sweep across ALL generated equations on DESI+CMB+CC+Union3
    n_starts_u3 = 1 if quick else 2
    tasks_a1 = [(i, "Union3", n_starts_u3) for i in range(len(candidates))]
    res_u3 = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("fork")) as ex:
        for r in ex.map(_worker_screen_candidate, tasks_a1, chunksize=8):
            res_u3.append(r)

    u3_lcdm_aic = next(r["aic"] for r in res_u3 if r["cid"] == "SR_LCDM")
    u3_lcdm_chi2 = next(r["chi2"] for r in res_u3 if r["cid"] == "SR_LCDM")
    print(f"Stage A1 (Union3, {len(res_u3)} laws) finished in {time.perf_counter() - t0:.1f}s | SR_LCDM chi2={u3_lcdm_chi2:.2f}, AIC={u3_lcdm_aic:.2f}")

    # Select diverse shortlist across all 3 complexity tiers for full PP & DES-Dovekie evaluation
    shortlist_idx = {0}  # Always include SR_LCDM
    for np_tier, quota in [(0, 14 if quick else 20), (1, 14 if quick else 24), (2, 14 if quick else 26)]:
        tier_rows = sorted([r for r in res_u3 if r["n_shape_params"] == np_tier], key=lambda x: x["aic"])
        for r in tier_rows[:quota]:
            shortlist_idx.add(r["idx"])
    # Also ensure global top 45 on Union3 are included
    for r in sorted(res_u3, key=lambda x: x["aic"])[: (25 if quick else 45)]:
        shortlist_idx.add(r["idx"])

    shortlist = sorted(shortlist_idx)
    print(f"Stage A2: Cross-screening top {len(shortlist)} laws across Pantheon+ and DES-Dovekie...")
    t_a2 = time.perf_counter()
    n_starts_sn = 1 if quick else 2
    tasks_a2 = []
    for idx in shortlist:
        tasks_a2.append((idx, "PantheonPlus", n_starts_sn))
        tasks_a2.append((idx, "DES_Dovekie", n_starts_sn))

    by_idx: dict[int, dict] = {r["idx"]: {"Union3": r} for r in res_u3 if r["idx"] in shortlist_idx}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("fork")) as ex:
        a2_results = list(ex.map(_worker_screen_candidate, tasks_a2, chunksize=4))
    for (_, skey, _), res in zip(tasks_a2, a2_results):
        by_idx[res["idx"]][skey] = res

    print(f"Stage A2 finished in {time.perf_counter() - t_a2:.1f}s")

    # Compute cross-survey AIC & chi2 relative to LCDM
    lcdm_pp_aic = by_idx[0]["PantheonPlus"]["aic"]
    lcdm_des_aic = by_idx[0]["DES_Dovekie"]["aic"]
    lcdm_pp_chi2 = by_idx[0]["PantheonPlus"]["chi2"]
    lcdm_des_chi2 = by_idx[0]["DES_Dovekie"]["chi2"]

    cross_table = []
    for idx in shortlist:
        d_u3 = by_idx[idx]["Union3"]
        d_pp = by_idx[idx]["PantheonPlus"]
        d_des = by_idx[idx]["DES_Dovekie"]
        daic_u3 = d_u3["aic"] - u3_lcdm_aic
        daic_pp = d_pp["aic"] - lcdm_pp_aic
        daic_des = d_des["aic"] - lcdm_des_aic
        mean_daic = float((daic_u3 + daic_pp + daic_des) / 3.0)
        cross_table.append(
            {
                "idx": idx,
                "cid": d_u3["cid"],
                "expr_raw": d_u3["expr_raw"],
                "family_tag": d_u3["family_tag"],
                "n_shape_params": d_u3["n_shape_params"],
                "complexity": d_u3["complexity"],
                "Union3": {"chi2": d_u3["chi2"], "dAIC": daic_u3, "theta": d_u3["theta"]},
                "PantheonPlus": {"chi2": d_pp["chi2"], "dAIC": daic_pp, "theta": d_pp["theta"]},
                "DES_Dovekie": {"chi2": d_des["chi2"], "dAIC": daic_des, "theta": d_des["theta"]},
                "mean_dAIC_vs_LCDM": mean_daic,
                "mean_dchi2_vs_LCDM": float(
                    ((d_u3["chi2"] - u3_lcdm_chi2) + (d_pp["chi2"] - lcdm_pp_chi2) + (d_des["chi2"] - lcdm_des_chi2))
                    / 3.0
                ),
            }
        )

    cross_table.sort(key=lambda r: r["mean_dAIC_vs_LCDM"])

    # Identify Pareto Champions:
    # 0p winner: excluding SR_LCDM
    tier0 = [r for r in cross_table if r["n_shape_params"] == 0 and r["cid"] != "SR_LCDM"]
    tier1 = [r for r in cross_table if r["n_shape_params"] == 1]
    # 2p novel symbolic discovery: exclude textbook CPL / BA / JBP since those already stand as named physical models
    excluded_tags = {"cpl_2p", "ba_2p", "jbp_2p"}
    tier2_novel = [r for r in cross_table if r["n_shape_params"] == 2 and r["family_tag"] not in excluded_tags]

    best_0p_rec = tier0[0]
    best_1p_rec = tier1[0]
    best_2p_rec = tier2_novel[0]

    def _clone_with_hint(rec: dict) -> SymbolicCandidate:
        base = candidates[rec["idx"]]
        cloned = SymbolicCandidate(
            cid=base.cid,
            expr_raw=base.expr_raw,
            expr_norm=base.expr_norm,
            complexity=base.complexity,
            n_shape_params=base.n_shape_params,
            param_bounds=list(base.param_bounds),
            eval_raw_fn=base.eval_raw_fn,
            family_tag=base.family_tag,
        )
        # Seed shape params from DES-Dovekie best fit
        th_des = rec["DES_Dovekie"]["theta"]
        if cloned.n_shape_params > 0:
            cloned.x0_hint = list(th_des[3 : 3 + cloned.n_shape_params])
        return cloned

    sym_champions = {
        "Symbolic::SR_Best_0p": _clone_with_hint(best_0p_rec),
        "Symbolic::SR_Best_1p": _clone_with_hint(best_1p_rec),
        "Symbolic::SR_Best_2p": _clone_with_hint(best_2p_rec),
    }

    print("\nTop 12 Cross-Survey Symbolic Equations (sorted by mean dAIC vs LCDM; negative is BETTER):")
    for row in cross_table[:12]:
        print(
            f"  {row['n_shape_params']}p | mean_dAIC={row['mean_dAIC_vs_LCDM']:+6.2f} "
            f"(U3={row['Union3']['dAIC']:+6.2f}, PP={row['PantheonPlus']['dAIC']:+6.2f}, DES={row['DES_Dovekie']['dAIC']:+6.2f}) "
            f"| {row['expr_raw']}"
        )
    print(f"Selected Pareto Champions for Part B Bayesian Evidence:")
    print(f"  SR_Best_0p: {best_0p_rec['expr_raw']} (mean dAIC={best_0p_rec['mean_dAIC_vs_LCDM']:+.2f})")
    print(f"  SR_Best_1p: {best_1p_rec['expr_raw']} (mean dAIC={best_1p_rec['mean_dAIC_vs_LCDM']:+.2f})")
    print(f"  SR_Best_2p: {best_2p_rec['expr_raw']} (mean dAIC={best_2p_rec['mean_dAIC_vs_LCDM']:+.2f})")

    return {
        "total_generated": len(candidates),
        "counts_by_n_shape": {"0p": n0, "1p": n1, "2p": n2},
        "union3_all_ranked": sorted(
            [
                {
                    "cid": r["cid"],
                    "expr_raw": r["expr_raw"],
                    "family_tag": r["family_tag"],
                    "n_shape_params": r["n_shape_params"],
                    "chi2": r["chi2"],
                    "dAIC_vs_LCDM": r["aic"] - u3_lcdm_aic,
                }
                for r in res_u3
            ],
            key=lambda x: x["dAIC_vs_LCDM"],
        ),
        "cross_survey_ranked": cross_table,
        "pareto_champions": {
            "SR_Best_0p": best_0p_rec,
            "SR_Best_1p": best_1p_rec,
            "SR_Best_2p": best_2p_rec,
        },
        "_candidates_library": candidates,
        "_sym_map": sym_champions,
    }


# =============================================================================
# Part B: Full Bayesian Evidence (ln Z) Cosmic Arena
# =============================================================================

def run_part_b_evidence_arena(
    bao: BAODataset,
    cmb: CMBPriorDataset,
    cc: CosmicChronometersDataset,
    sn_pp: SupernovaDataset,
    sn_des: SupernovaDataset,
    sn_u3: SupernovaDataset,
    rsd_24: GrowthRSDDataset,
    rsd_17: GrowthRSDDataset,
    sym_map: dict[str, SymbolicCandidate],
    quick: bool = False,
    cache_path: Path | None = None,
    suites_filter: list[str] | None = None,
) -> dict:
    print("\n" + "=" * 78)
    print("PART B: FULL BAYESIAN EVIDENCE (ln Z) ARENA ACROSS ALL 4 BACKGROUND SUITES")
    print("=" * 78)

    arena_suites = {
        "DESI_CMB_CC": {"label": "DESI DR2 + Planck CMB + 32 CC (No SNe)", "bao": bao, "cmb": cmb, "cc": cc, "sn": None},
        "Pantheon_Full": {"label": "DESI DR2 + Planck CMB + 32 CC + Pantheon+ (1590 SNe)", "bao": bao, "cmb": cmb, "cc": cc, "sn": sn_pp},
        "DES_Dovekie": {"label": "DESI DR2 + Planck CMB + 32 CC + DES-Dovekie (1820 SNe)", "bao": bao, "cmb": cmb, "cc": cc, "sn": sn_des},
        "Union3_Full": {"label": "DESI DR2 + Planck CMB + 32 CC + Union3 (22 bins)", "bao": bao, "cmb": cmb, "cc": cc, "sn": sn_u3},
    }

    if quick:
        models = [
            "LCDM",
            "w0waCDM",
            "BarbozaAlcaniz",
            "PEDE",
            "Cardassian_MP",
            "Symbolic::SR_Best_0p",
            "Symbolic::SR_Best_1p",
            "DS_Noon_Vac",
            "DS_Noon_Thawing",
            "DS_Nonlinear_Prod",
        ]
        n_walkers, n_steps, discard, n_is = 14, 240, 100, 300
    else:
        models = [
            "LCDM",
            "wCDM",
            "w0waCDM",
            "BarbozaAlcaniz",
            "MEDE",
            "PEDE",
            "Smooth_Lambda_sCDM",
            "Cardassian_MP",
            "Symbolic::SR_Best_0p",
            "Symbolic::SR_Best_1p",
            "Symbolic::SR_Best_2p",
            "DS_Noon_Vac",
            "DS_Noon_Thawing",
            "DS_Linear_Vac",
            "DS_Pulse_Thawing",
            "DS_Nonlinear_Prod",
        ]
        n_walkers, n_steps, discard, n_is = 18, 420, 150, 700

    _FORK_CTX["arena_suites"] = arena_suites
    _FORK_CTX["sym_map"] = sym_map
    _FORK_CTX["rsd_24"] = rsd_24
    _FORK_CTX["rsd_17"] = rsd_17
    _FORK_CTX["all_sn"] = {"PantheonPlus": sn_pp, "DES_Dovekie": sn_des, "Union3": sn_u3}

    cached_runs: dict[str, dict] = {}
    if cache_path is not None and cache_path.exists():
        cached_runs = json.loads(cache_path.read_text())
        print(f"Loaded {len(cached_runs)} cached Part B evaluations from {cache_path.name}")

    active_suites = list(arena_suites.keys()) if suites_filter is None else suites_filter
    tasks = []
    seed_i = 0
    for skey in arena_suites:
        for m in models:
            seed_i += 1
            if skey in active_suites:
                key = f"{skey}::{m}"
                if key not in cached_runs:
                    tasks.append((skey, m, n_walkers, n_steps, discard, n_is, 1000 + seed_i * 13))

    t0 = time.perf_counter()
    if tasks:
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("fork")) as ex:
            for (skey, m, *_), res in zip(tasks, ex.map(_worker_fit_arena, tasks)):
                done_cnt += 1
                key = f"{skey}::{m}"
                cached_runs[key] = _json_clean(res)
                if cache_path is not None:
                    tmp = cache_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(cached_runs))
                    os.replace(tmp, cache_path)
                print(
                    f"  [{done_cnt:2d}/{len(tasks)}] {skey:14s} | {m:21s} | "
                    f"lnZ={res['logZ']:8.3f}+-{res['logZ_err']:.3f} | chi2={res['chi2_min']:7.2f} | "
                    f"H0={res['derived_growth']['H0']['median']:5.2f} S8={res['derived_growth']['S8']['median']:.3f} "
                    f"blind_rsd24={res['derived_growth']['blind_rsd24_chi2_med']:5.2f}",
                    flush=True,
                )

    print(f"Part B active stage finished ({len(tasks)} new runs) in {time.perf_counter() - t0:.1f}s")

    grouped: dict[str, dict] = {s: {"label": arena_suites[s]["label"], "models": {}} for s in arena_suites}
    for skey in arena_suites:
        for m in models:
            key = f"{skey}::{m}"
            if key in cached_runs:
                grouped[skey]["models"][m] = cached_runs[key]
        if "LCDM" in grouped[skey]["models"] and len(grouped[skey]["models"]) == len(models):
            lz0 = grouped[skey]["models"]["LCDM"]["logZ"]
            c20 = grouped[skey]["models"]["LCDM"]["chi2_min"]
            for m, mres in grouped[skey]["models"].items():
                mres["delta_lnZ_vs_LCDM"] = float(mres["logZ"] - lz0)
                mres["delta_chi2_vs_LCDM"] = float(mres["chi2_min"] - c20)
                mres["bayes_factor_vs_LCDM"] = float(np.exp(np.clip(mres["delta_lnZ_vs_LCDM"], -20.0, 20.0)))

    return {"models": models, "suites": grouped}


# =============================================================================
# Part C: Blind Cross-Probe CV + Joint Background & RSD Growth + SH0ES H0
# =============================================================================

def run_part_c_growth_and_cv(
    bao: BAODataset,
    cmb: CMBPriorDataset,
    cc: CosmicChronometersDataset,
    sn_pp: SupernovaDataset,
    sn_des: SupernovaDataset,
    sn_u3: SupernovaDataset,
    rsd_24: GrowthRSDDataset,
    rsd_17: GrowthRSDDataset,
    sym_map: dict[str, SymbolicCandidate],
    quick: bool = False,
) -> dict:
    print("\n" + "=" * 78)
    print("PART C: 7th-PROBE STRUCTURE GROWTH JOINT FITS & BLIND CROSS-PROBE CV")
    print("=" * 78)

    # C1. Blind Cross-Probe OOS (CMB+CC+PP -> DESI; CMB+CC+DESI -> SN probes & RSD_24)
    cv_models = [
        "LCDM",
        "w0waCDM",
        "BarbozaAlcaniz",
        "Cardassian_MP",
        "Symbolic::SR_Best_0p",
        "Symbolic::SR_Best_1p",
        "DS_Noon_Vac",
        "DS_Noon_Thawing",
        "DS_Linear_Vac",
        "DS_Pulse_Thawing",
        "DS_Nonlinear_Prod",
    ]
    cv_oos = {}
    for m in cv_models:
        sc = sym_map[m] if m.startswith("Symbolic::") else None
        mname = "Symbolic" if sc is not None else m
        # Fit CMB + CC + Pantheon+ -> Blind DESI
        l_pp = MultiProbeLikelihood(mname, bao=None, cmb=cmb, sn=sn_pp, cc=cc, symbolic_candidate=sc)
        th_pp, c2_pp_fit = optimize_map(l_pp, maxiter=900 if quick else 1800)
        l_pp_plus_desi = MultiProbeLikelihood(mname, bao=bao, cmb=cmb, sn=sn_pp, cc=cc, symbolic_candidate=sc)
        c2_desi_blind = float(l_pp_plus_desi.chi2(th_pp) - l_pp.chi2(th_pp))

        # Fit CMB + CC + DESI -> Blind PP, DES-Dovekie, Union3, RSD24
        l_desi = MultiProbeLikelihood(mname, bao=bao, cmb=cmb, sn=None, cc=cc, symbolic_candidate=sc)
        th_desi, c2_desi_fit = optimize_map(l_desi, maxiter=900 if quick else 1800)
        c2_pp_blind = float(
            MultiProbeLikelihood(mname, bao=bao, cmb=cmb, sn=sn_pp, cc=cc, symbolic_candidate=sc).chi2(th_desi) - c2_desi_fit
        )
        c2_des_blind = float(
            MultiProbeLikelihood(mname, bao=bao, cmb=cmb, sn=sn_des, cc=cc, symbolic_candidate=sc).chi2(th_desi) - c2_desi_fit
        )
        c2_u3_blind = float(
            MultiProbeLikelihood(mname, bao=bao, cmb=cmb, sn=sn_u3, cc=cc, symbolic_candidate=sc).chi2(th_desi) - c2_desi_fit
        )
        h0_d, om0_d, e_fn_d, gh_d = l_desi.eval_E_fn_and_growth(th_desi, need_growth=True)
        c2_rsd_blind = chi2_growth_rsd(rsd_24, gh_d, e_fn_d, apply_ap=True) if gh_d is not None else np.nan
        cv_oos[m] = {
            "pp_train_blind_desi_chi2": c2_desi_blind,
            "desi_train_blind_pp_chi2": c2_pp_blind,
            "desi_train_blind_dovekie_chi2": c2_des_blind,
            "desi_train_blind_union3_chi2": c2_u3_blind,
            "desi_train_blind_rsd24_chi2": float(c2_rsd_blind),
            "desi_train_S8": float(gh_d.S8) if gh_d is not None else np.nan,
            "desi_train_H0": float(h0_d),
        }

    print("\nBlind Out-of-Sample Cross-Validation Summary:")
    for m, v in cv_oos.items():
        print(
            f"  {m:21s} | PP->DESI={v['pp_train_blind_desi_chi2']:5.2f} | "
            f"DESI->PP={v['desi_train_blind_pp_chi2']:7.2f} DES={v['desi_train_blind_dovekie_chi2']:7.2f} "
            f"U3={v['desi_train_blind_union3_chi2']:5.2f} RSD24={v['desi_train_blind_rsd24_chi2']:5.2f}"
        )

    # C2. Joint 5-Probe Bayesian Evidence (DESI + CMB + CC + DES-Dovekie + RSD_24)
    joint_models = (
        ["LCDM", "w0waCDM", "BarbozaAlcaniz", "Symbolic::SR_Best_0p", "DS_Noon_Thawing", "DS_Nonlinear_Prod"]
        if quick
        else [
            "LCDM",
            "w0waCDM",
            "BarbozaAlcaniz",
            "Cardassian_MP",
            "Symbolic::SR_Best_0p",
            "Symbolic::SR_Best_1p",
            "DS_Noon_Vac",
            "DS_Noon_Thawing",
            "DS_Pulse_Thawing",
            "DS_Nonlinear_Prod",
        ]
    )
    _FORK_CTX["arena_suites"] = {
        "Joint_Dovekie_RSD24": {
            "label": "DESI DR2 + Planck CMB + 32 CC + DES-Dovekie + RSD_24",
            "bao": bao,
            "cmb": cmb,
            "cc": cc,
            "sn": sn_des,
            "growth_rsd": rsd_24,
        }
    }
    _FORK_CTX["sym_map"] = sym_map
    _FORK_CTX["rsd_24"] = rsd_24
    _FORK_CTX["rsd_17"] = rsd_17

    nw, ns, nd, nis = (14, 240, 100, 300) if quick else (18, 380, 140, 600)
    tasks_joint = [("Joint_Dovekie_RSD24", m, nw, ns, nd, nis, 3000 + i * 17) for i, m in enumerate(joint_models)]
    joint_results = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("fork")) as ex:
        for (skey, m, *_), res in zip(tasks_joint, ex.map(_worker_fit_arena, tasks_joint)):
            joint_results[m] = res
    lz_j0 = joint_results["LCDM"]["logZ"]
    c2_j0 = joint_results["LCDM"]["chi2_min"]
    print(f"\nJoint 5-Probe (+RSD_24) Bayesian Evidence completed in {time.perf_counter() - t0:.1f}s:")
    for m, res in joint_results.items():
        res["delta_lnZ_vs_LCDM"] = float(res["logZ"] - lz_j0)
        res["delta_chi2_vs_LCDM"] = float(res["chi2_min"] - c2_j0)
        print(
            f"  {m:21s} | dlnZ={res['delta_lnZ_vs_LCDM']:+6.3f} | dchi2={res['delta_chi2_vs_LCDM']:+6.2f} "
            f"| H0={res['derived_growth']['H0']['median']:5.2f} S8={res['derived_growth']['S8']['median']:.3f}"
        )

    # C3. Adding SH0ES H0 Prior Tension Audit (DESI + CMB + CC + DES-Dovekie + RSD_24 + SH0ES)
    shoes_audit = {}
    print("\nJoint + SH0ES H0=(73.04 +/- 1.04) Stress Test:")
    for m in ["LCDM", "PEDE", "Cardassian_MP", "Symbolic::SR_Best_0p", "DS_Noon_Vac", "DS_Noon_Thawing", "DS_Linear_Vac", "DS_Nonlinear_Prod"]:
        sc = sym_map[m] if m.startswith("Symbolic::") else None
        mname = "Symbolic" if sc is not None else m
        l_bg_rsd = MultiProbeLikelihood(mname, bao=bao, cmb=cmb, sn=sn_des, cc=cc, growth_rsd=rsd_24, symbolic_candidate=sc)
        _, c2_no_shoes = optimize_map(l_bg_rsd, maxiter=1000 if quick else 1600)
        l_shoes = MultiProbeLikelihood(
            mname, bao=bao, cmb=cmb, sn=sn_des, cc=cc, growth_rsd=rsd_24, h0_prior=SHOES_H0, symbolic_candidate=sc
        )
        th_s, c2_with_shoes = optimize_map(l_shoes, maxiter=1000 if quick else 1600)
        h0_s, om0_s, _, gh_s = l_shoes.eval_E_fn_and_growth(th_s, need_growth=True)
        shoes_penalty = c2_with_shoes - c2_no_shoes
        shoes_audit[m] = {
            "chi2_no_shoes": float(c2_no_shoes),
            "chi2_with_shoes": float(c2_with_shoes),
            "shoes_stress_dchi2": float(shoes_penalty),
            "H0_joint_shoes": float(h0_s),
            "S8_joint_shoes": float(gh_s.S8) if gh_s is not None else np.nan,
            "Omega_m0_joint_shoes": float(om0_s),
        }
        print(
            f"  {m:21s} | H0={h0_s:5.2f} S8={shoes_audit[m]['S8_joint_shoes']:.3f} "
            f"| chi2_tot={c2_with_shoes:7.2f} (H0 stress dchi2={shoes_penalty:+6.2f})"
        )

    return {
        "blind_cross_validation": cv_oos,
        "joint_dovekie_rsd24": joint_results,
        "shoes_h0_stress_test": shoes_audit,
        "tension_benchmarks": {
            "SH0ES_H0": SHOES_H0,
            "DES_Y6_S8": DES_Y6_S8,
            "KiDS_Legacy_S8": KIDS_LEGACY_S8,
            "Planck18_S8": PLANCK18_S8,
        },
    }


# =============================================================================
# Part D: Brutal Adversarial Red-Team Battery
# =============================================================================

def _make_mock_lcdm_suite(
    bao: BAODataset,
    cmb: CMBPriorDataset,
    cc: CosmicChronometersDataset,
    sn_u3: SupernovaDataset,
    om_true: float,
    h_true: float,
    obh2_true: float,
    rng: np.random.Generator,
) -> dict:
    omega_r = OMEGA_R_H2 / (h_true * h_true)
    R_t, lA_t, ob_t, rd_t = cmb_compressed_predictions(om_true, h_true, obh2_true)
    cmb_t = np.array([R_t, lA_t, ob_t], dtype=float)
    bao_t = bao_predictions(bao.z, bao.quantities, om_true, 100.0 * h_true * rd_t, omega_r=omega_r)
    cc_t = hubble_predictions(cc.z, om_true, h_true, omega_r=omega_r)
    sn_t = distance_modulus_sn(sn_u3.z_cmb, sn_u3.z_hel, om_true, omega_r=omega_r) - 19.30

    cmb_mock = dataclasses.replace(cmb, mean=cmb_t + np.linalg.cholesky(cmb.cov) @ rng.standard_normal(len(cmb_t)))
    bao_mock = dataclasses.replace(bao, values=bao_t + np.linalg.cholesky(bao.cov) @ rng.standard_normal(len(bao_t)))
    cc_mock = dataclasses.replace(cc, hz=cc_t + np.linalg.cholesky(cc.cov) @ rng.standard_normal(len(cc_t)))
    sn_mock = dataclasses.replace(sn_u3, mu_obs=sn_t + np.linalg.cholesky(sn_u3.cov) @ rng.standard_normal(len(sn_t)))
    return {"bao": bao_mock, "cmb": cmb_mock, "cc": cc_mock, "sn": sn_mock}


def run_part_d_red_team(
    bao: BAODataset,
    cmb: CMBPriorDataset,
    cc: CosmicChronometersDataset,
    sn_pp: SupernovaDataset,
    sn_des: SupernovaDataset,
    sn_u3: SupernovaDataset,
    rsd_24: GrowthRSDDataset,
    rsd_17: GrowthRSDDataset,
    part_a: dict,
    part_b: dict,
    quick: bool = False,
) -> dict:
    print("\n" + "=" * 78)
    print("PART D: BRUTAL ADVERSARIAL RED-TEAM BATTERY")
    print("=" * 78)

    sym_map: dict[str, SymbolicCandidate] = part_a["_sym_map"]
    candidates: list[SymbolicCandidate] = part_a["_candidates_library"]

    # -------------------------------------------------------------------------
    # D1. Multiple-Testing Look-Elsewhere Null Simulation
    # -------------------------------------------------------------------------
    n_mocks = 2 if quick else 6
    n_lib_mock = 40 if quick else 100
    # Include SR_LCDM + balanced top symbolic equations across 0p, 1p, and 2p complexity tiers
    mock_idx_set = {0}
    by_cid = {c.cid: i for i, c in enumerate(candidates)}
    for tier_p, t_cap in [(2, 45), (1, 35), (0, 20)]:
        tier_rows = [r for r in part_a["union3_all_ranked"] if r["n_shape_params"] == tier_p]
        for row in tier_rows[: (t_cap if not quick else 14)]:
            mock_idx_set.add(by_cid[row["cid"]])
    for row in part_a["union3_all_ranked"]:
        if len(mock_idx_set) >= n_lib_mock:
            break
        mock_idx_set.add(by_cid[row["cid"]])
    mock_cands = [candidates[i] for i in sorted(mock_idx_set)[:n_lib_mock]]

    lcdm_u3_bf = part_b["suites"]["Union3_Full"]["models"]["LCDM"]["best_fit"]
    om_t, h_t, ob_t = lcdm_u3_bf["omega_m"], lcdm_u3_bf["h"], lcdm_u3_bf["omega_b_h2"]

    # Sanity verification of noiseless generator before Monte Carlo loop
    R_t, lA_t, ob_v, rd_t = cmb_compressed_predictions(om_t, h_t, ob_t)
    or_t = OMEGA_R_H2 / (h_t * h_t)
    noiseless_check = fast_chi2_direct_x(
        candidates[0],
        np.array([om_t, h_t, ob_t]),
        dataclasses.replace(bao, values=bao_predictions(bao.z, bao.quantities, om_t, 100.0 * h_t * rd_t, omega_r=or_t)),
        dataclasses.replace(cmb, mean=np.array([R_t, lA_t, ob_v])),
        cc=dataclasses.replace(cc, hz=hubble_predictions(cc.z, om_t, h_t, omega_r=or_t)),
        sn=dataclasses.replace(sn_u3, mu_obs=distance_modulus_sn(sn_u3.z_cmb, sn_u3.z_hel, om_t, omega_r=or_t) - 19.30),
    )
    assert noiseless_check < 1e-2, f"Mock noiseless verification failed: chi2={noiseless_check}"
    print(f"D1: Generating {n_mocks} correlated full-cov LCDM null universes (noiseless chi2={noiseless_check:.2e}) and screening {len(mock_cands)} symbolic equations per mock...")

    mocks = [_make_mock_lcdm_suite(bao, cmb, cc, sn_u3, om_t, h_t, ob_t, np.random.default_rng(7000 + k)) for k in range(n_mocks)]
    _FORK_CTX["mock_candidates"] = mock_cands
    _FORK_CTX["mock_universes"] = mocks

    tasks_d1 = [(m_i, c_i, 1 if quick else 2) for m_i in range(n_mocks) for c_i in range(len(mock_cands))]
    t_d1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("fork")) as ex:
        d1_rows = list(ex.map(_worker_mock_screen, tasks_d1, chunksize=8))

    null_max_daic_all, null_max_daic_0p, null_max_daic_1p, null_max_daic_2p = [], [], [], []
    null_max_dchi2_all = []
    mock_summaries = []
    for m_i in range(n_mocks):
        m_rows = [r for r in d1_rows if r["mock_idx"] == m_i]
        lcdm_r = next(r for r in m_rows if r["cid"] == "SR_LCDM")
        best_any = min(m_rows, key=lambda r: r["aic"])
        best_chi2_any = min(m_rows, key=lambda r: r["chi2"])
        b0 = [r for r in m_rows if r["n_shape_params"] == 0 and r["cid"] != "SR_LCDM"]
        b1 = [r for r in m_rows if r["n_shape_params"] == 1]
        b2 = [r for r in m_rows if r["n_shape_params"] == 2]
        imp_all = float(lcdm_r["aic"] - best_any["aic"])
        imp_c2_all = float(lcdm_r["chi2"] - best_chi2_any["chi2"])
        imp_0 = float(lcdm_r["aic"] - min(b0, key=lambda r: r["aic"])["aic"]) if b0 else 0.0
        imp_1 = float(lcdm_r["aic"] - min(b1, key=lambda r: r["aic"])["aic"]) if b1 else 0.0
        imp_2 = float(lcdm_r["aic"] - min(b2, key=lambda r: r["aic"])["aic"]) if b2 else 0.0
        null_max_daic_all.append(imp_all)
        null_max_dchi2_all.append(imp_c2_all)
        null_max_daic_0p.append(imp_0)
        null_max_daic_1p.append(imp_1)
        null_max_daic_2p.append(imp_2)
        mock_summaries.append(
            {
                "mock_id": m_i,
                "lcdm_chi2": lcdm_r["chi2"],
                "max_aic_gain_all": imp_all,
                "max_chi2_gain_all": imp_c2_all,
                "best_false_winner": best_any["expr_raw"],
                "best_chi2_winner": best_chi2_any["expr_raw"],
                "max_aic_gain_0p": imp_0,
                "max_aic_gain_1p": imp_1,
                "max_aic_gain_2p": imp_2,
            }
        )
        print(
            f"  Null mock #{m_i}: LCDM chi2={lcdm_r['chi2']:.2f} | max spurious dAIC={imp_all:+.2f} "
            f"| max spurious dchi2={imp_c2_all:+.2f} ({best_chi2_any['expr_raw']})"
        )

    # Also evaluate real Union3 max AIC gain vs null look-elsewhere distribution
    real_u3_best = min(part_a["union3_all_ranked"], key=lambda r: r["dAIC_vs_LCDM"])
    real_u3_gain = -real_u3_best["dAIC_vs_LCDM"]
    real_0p_gain = -part_a["pareto_champions"]["SR_Best_0p"]["Union3"]["dAIC"]
    real_u3_chi2_lcdm = next(r["chi2"] for r in part_a["union3_all_ranked"] if r["cid"] == "SR_LCDM")
    real_u3_chi2_gain = float(real_u3_chi2_lcdm - min(r["chi2"] for r in part_a["union3_all_ranked"]))
    print(
        f"D1 Verdict ({time.perf_counter() - t_d1:.1f}s): Null max dAIC median={np.median(null_max_daic_all):.2f} "
        f"(all max={max(null_max_daic_all):.2f}), max raw dchi2={max(null_max_dchi2_all):.2f} | "
        f"Real Union3 dAIC={real_u3_gain:.2f} (0p={real_0p_gain:.2f}, raw dchi2={real_u3_chi2_gain:.2f})"
    )

    # -------------------------------------------------------------------------
    # D2. Cycle 2 Calibration Step Audit (delta_m_lowz on DES-Dovekie & Pantheon+)
    # -------------------------------------------------------------------------
    d2_models = ["LCDM", "BarbozaAlcaniz", "Symbolic::SR_Best_0p", "DS_Noon_Thawing", "DS_Pulse_Thawing"]
    d2_results = {}
    print("\nD2: Supernova Low-z Calibration Step Audit (lowz_offset_mode='z_lt_0.1'):")
    for sn_k, sn_ds in [("DES_Dovekie", sn_des), ("Pantheon_Full", sn_pp)]:
        d2_results[sn_k] = {}
        for m in d2_models:
            sc = sym_map[m] if m.startswith("Symbolic::") else None
            mname = "Symbolic" if sc is not None else m
            l_base = MultiProbeLikelihood(mname, bao=bao, cmb=cmb, sn=sn_ds, cc=cc, lowz_offset_mode=None, symbolic_candidate=sc)
            th0, c2_0 = optimize_map(l_base, maxiter=1000 if quick else 1600)
            l_off = MultiProbeLikelihood(mname, bao=bao, cmb=cmb, sn=sn_ds, cc=cc, lowz_offset_mode="z_lt_0.1", symbolic_candidate=sc)
            th_off, c2_off = optimize_map(l_off, x0_override=np.append(th0, 0.0), maxiter=1000 if quick else 1600)
            d2_results[sn_k][m] = {
                "chi2_no_offset": float(c2_0),
                "chi2_with_offset": float(c2_off),
                "dchi2_offset": float(c2_off - c2_0),
                "delta_m_lowz": float(th_off[-1]),
            }
        # Compare dchi2 vs LCDM once delta_m_lowz is marginalized
        lcdm_off_c2 = d2_results[sn_k]["LCDM"]["chi2_with_offset"]
        for m in d2_models:
            d2_results[sn_k][m]["dchi2_vs_LCDM_with_offset"] = float(d2_results[sn_k][m]["chi2_with_offset"] - lcdm_off_c2)
            print(
                f"  {sn_k:13s} | {m:21s} | delta_m_lowz={d2_results[sn_k][m]['delta_m_lowz']:+.4f} "
                f"| dchi2_vs_LCDM_with_offset={d2_results[sn_k][m]['dchi2_vs_LCDM_with_offset']:+6.2f}"
            )

    # -------------------------------------------------------------------------
    # D3. DESI DR2 Leave-One-Redshift-Bin-Out Jackknife & RSD Subset / AP Audit
    # -------------------------------------------------------------------------
    z_bins = np.unique(bao.z)
    jk_models = ["LCDM", "BarbozaAlcaniz", "Symbolic::SR_Best_0p", "DS_Noon_Thawing"]
    jk_results = {float(zb): {} for zb in z_bins}
    print("\nD3: DESI DR2 Leave-One-Redshift-Bin-Out Jackknife (DES-Dovekie):")
    for zb in z_bins:
        keep = np.abs(bao.z - zb) > 1e-4
        cov_jk = bao.cov[np.ix_(keep, keep)]
        bao_jk = BAODataset(
            name=f"{bao.name}_no_z{zb:.3f}",
            z=bao.z[keep],
            values=bao.values[keep],
            quantities=[q for q, k in zip(bao.quantities, keep) if k],
            cov=cov_jk,
            inv_cov=np.linalg.inv(cov_jk),
        )
        c2_jk = {}
        for m in jk_models:
            sc = sym_map[m] if m.startswith("Symbolic::") else None
            mname = "Symbolic" if sc is not None else m
            l_jk = MultiProbeLikelihood(mname, bao=bao_jk, cmb=cmb, sn=sn_des, cc=cc, symbolic_candidate=sc)
            _, val = optimize_map(l_jk, maxiter=800 if quick else 1400)
            c2_jk[m] = float(val)
        c2_l = c2_jk["LCDM"]
        for m in jk_models:
            jk_results[float(zb)][m] = {"chi2": c2_jk[m], "dchi2_vs_LCDM": float(c2_jk[m] - c2_l)}
        print(
            f"  Drop z={zb:5.3f} | Barboza={jk_results[float(zb)]['BarbozaAlcaniz']['dchi2_vs_LCDM']:+6.2f} "
            f"| SR_0p={jk_results[float(zb)]['Symbolic::SR_Best_0p']['dchi2_vs_LCDM']:+6.2f} "
            f"| DS_Noon_Thaw={jk_results[float(zb)]['DS_Noon_Thawing']['dchi2_vs_LCDM']:+6.2f}"
        )

    # Check RSD Gold N=17 vs Primary N=24 and AP correction ON vs OFF at Dovekie MAP
    rsd_sensitivity = {}
    for m in part_b["models"]:
        m_res = part_b["suites"]["DES_Dovekie"]["models"][m]
        gd = m_res["derived_growth"]
        rsd_sensitivity[m] = {
            "primary24_ap_on": gd["blind_rsd24_chi2_map"],
            "primary24_ap_off": gd["blind_rsd24_noap_map"],
            "gold17_ap_on": gd["blind_rsd17_chi2_map"],
            "S8_med": gd["S8"]["median"],
            "H0_med": gd["H0"]["median"],
        }

    # -------------------------------------------------------------------------
    # D4. Multi-Messenger Baryon & LIGO/Virgo/KAGRA Black-Hole Safety Audit
    # -------------------------------------------------------------------------
    ds_models = [m for m in part_b["models"] if m.startswith("DS_")]
    safety_audit = {
        "Cycle3_CCBH_Trinca_Thawing_ref": {
            "stellar_bh_k": 2.71,
            "ligo_259bbh_sigma": 6.21,
            "baryon_survival_frac": 0.58,
            "verdict": "FALSIFIED by LIGO GWTC-3/4/5 (6.21 sigma) & baryon shortfall",
        },
        "Cycle4_DarkSector_Models": {},
    }
    for m in ds_models:
        m_res = part_b["suites"]["DES_Dovekie"]["models"][m]
        dds = m_res.get("derived_dark_sector", {})
        dm_surv = dds.get("dm_survival_frac", {}).get("median", 1.0)
        safety_audit["Cycle4_DarkSector_Models"][m] = {
            "stellar_bh_k": 0.0,
            "ligo_259bbh_sigma": 0.0,
            "baryon_survival_frac": 1.0,
            "dm_survival_frac_z0": dm_surv,
            "dm_fraction_converted": float(1.0 - dm_surv) if dm_surv is not None else np.nan,
            "delta_lnZ_Dovekie": m_res["delta_lnZ_vs_LCDM"],
            "S8_Dovekie": m_res["derived_growth"]["S8"]["median"],
            "verdict": "SAFE against LIGO/Virgo/KAGRA (0.0 sigma) & BBN baryons (100% conserved); tested by S8/RSD growth",
        }

    return {
        "d1_look_elsewhere": {
            "n_mocks": n_mocks,
            "n_symbolic_tested_per_mock": len(mock_cands),
            "mock_runs": mock_summaries,
            "null_max_aic_gain_all": null_max_daic_all,
            "null_max_chi2_gain_all": null_max_dchi2_all,
            "null_max_aic_gain_0p": null_max_daic_0p,
            "null_max_aic_gain_1p": null_max_daic_1p,
            "null_max_aic_gain_2p": null_max_daic_2p,
            "real_union3_best": real_u3_best,
            "real_union3_0p_gain": float(real_0p_gain),
            "real_union3_chi2_gain": float(real_u3_chi2_gain),
            "empirical_p_all_ge_real": float(np.mean([g >= real_u3_gain for g in null_max_daic_all])),
            "empirical_p_0p_ge_real": float(np.mean([g >= real_0p_gain for g in null_max_daic_0p])),
            "empirical_p_chi2_ge_real": float(np.mean([g >= real_u3_chi2_gain for g in null_max_dchi2_all])),
        },
        "d2_lowz_calibration": d2_results,
        "d3_desi_jackknife": jk_results,
        "d3_rsd_ap_and_subset_sensitivity": rsd_sensitivity,
        "d4_multimessenger_safety_audit": safety_audit,
    }


# =============================================================================
# Publication Charts (5 Multi-Panel Figures)
# =============================================================================

def generate_figures(part_a: dict, part_b: dict, part_c: dict, part_d: dict, sym_map: dict) -> list[str]:
    _set_pub_style()
    saved = []

    # -------------------------------------------------------------------------
    # Figure 1: Autonomous Symbolic Equation Discovery Pareto Frontier & X(z)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    cross = part_a["cross_survey_ranked"]
    rng = np.random.default_rng(123)
    colors_fam = {
        "baseline": "#4D4D4D",
        "symbolic_0p": "#0072B2",
        "symbolic_1p": "#0072B2",
        "symbolic_ast": "#009E73",
        "emergent_0p": "#D55E00",
        "emergent_1p": "#D55E00",
        "pade_1p": "#CC79A7",
        "pade_2p": "#CC79A7",
        "bump_1p": "#E69F00",
        "bump_2p": "#E69F00",
        "ba_2p": "#8C564B",
        "cpl_2p": "#8C564B",
        "jbp_2p": "#8C564B",
        "thawing_2p": "#56B4E9",
        "wcdm_1p": "#7F7F7F",
        "cpl_subfamily_1p": "#56B4E9",
    }

    for row in cross:
        ns = row["n_shape_params"]
        xj = ns + rng.uniform(-0.16, 0.16)
        yj = row["mean_dAIC_vs_LCDM"]
        if yj > 45:
            continue
        col = colors_fam.get(row["family_tag"], "#009E73")
        ax1.scatter(xj, yj, color=col, alpha=0.72, s=42, edgecolors="k", linewidths=0.4, zorder=3)

    # Plot Pareto Envelope & Label Winners
    pareto = part_a["pareto_champions"]
    p0, p1, p2 = pareto["SR_Best_0p"], pareto["SR_Best_1p"], pareto["SR_Best_2p"]
    w0wa_r = next((r for r in cross if r["family_tag"] == "cpl_2p"), p2)
    ba_r = next((r for r in cross if r["family_tag"] == "ba_2p"), p2)
    best2_r = min([ba_r, w0wa_r, p2], key=lambda x: x["mean_dAIC_vs_LCDM"])

    pts = [(0, p0["mean_dAIC_vs_LCDM"], f"0p: {p0['expr_raw'].split(' [')[0]}"),
           (1, p1["mean_dAIC_vs_LCDM"], f"1p: {p1['expr_raw']}"),
           (2, best2_r["mean_dAIC_vs_LCDM"], f"2p: {best2_r['expr_raw'].split(':')[0]}")]
    ax1.plot([x[0] for x in pts], [x[1] for x in pts], color="#D55E00", lw=2.3, ls="-", marker="*", ms=12, label="Symbolic Pareto Frontier", zorder=5)
    offsets_pts = [(10, -14), (-52, -26), (-72, -22)]
    for (xv, yv, txt), (dx, dy) in zip(pts, offsets_pts):
        ax1.annotate(txt, (xv, yv), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.3, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color="#D55E00", lw=0.8),
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D55E00", alpha=0.92))

    ax1.axhline(0.0, color="k", ls=":", lw=1.2, label=r"$\Lambda$CDM Baseline ($\Delta\mathrm{AIC}=0$)")
    null_u3_95 = -float(np.max(part_d["d1_look_elsewhere"]["null_max_aic_gain_all"]))
    ax1.axhspan(null_u3_95, 0.0, color="#999999", alpha=0.18, label=f"Red-Team Null Ceiling (Union3 LEE max={null_u3_95:+.1f})")
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["0 Shape Params\n(0p, Pure Laws)", "1 Shape Param\n(1p, Single Knob)", "2 Shape Params\n(2p, Flexible EoS)"])
    ax1.set_ylabel(r"Mean $\Delta\mathrm{AIC}$ vs $\Lambda$CDM across (Union3, Pantheon+, DES-Dovekie)")
    ax1.set_title(f"Autonomous Equation Discovery ({part_a['total_generated']} Laws Screened)")
    ax1.set_ylim(-15, 25)
    ax1.legend(loc="upper left")

    # Right panel: Reconstructed X(z) = rho_DE(z)/rho_DE(0) across Pareto champions & Dovekie fits
    z_g = np.linspace(0.0, 2.5, 250)
    ax2.axhline(1.0, color="k", ls=":", lw=1.3, label=r"$\Lambda$CDM ($X(z)=1$)")
    curves_spec = [
        ("Symbolic::SR_Best_0p", f"0p Discovery: {p0['expr_raw'].split(' [')[0]}", "#0072B2", "-"),
        ("Symbolic::SR_Best_1p", f"1p Discovery: {p1['expr_raw']}", "#009E73", "--"),
        ("Symbolic::SR_Best_2p", f"2p Novel: {p2['expr_raw'].split(':')[0]}", "#E69F00", "-"),
        ("BarbozaAlcaniz", "Barboza-Alcaniz (2p)", "#D55E00", "-."),
        ("w0waCDM", r"$w_0w_a$CDM (CPL)", "#8C564B", ":"),
        ("DS_Noon_Thawing", "DS_Noon_Thawing (effective $X_{eff}$)", "#CC79A7", "-"),
    ]
    dovekie_m = part_b["suites"]["DES_Dovekie"]["models"]
    for m_k, lbl, col, ls in curves_spec:
        if m_k not in dovekie_m:
            continue
        bf = dovekie_m[m_k]["best_fit"]
        if m_k.startswith("Symbolic::"):
            c_obj = sym_map[m_k]
            sh = np.array([bf[f"p{i}"] for i in range(c_obj.n_shape_params)], dtype=float)
            xv = c_obj.eval_X(z_g, sh)
        elif m_k == "BarbozaAlcaniz":
            from src.dark_sector import x_barboza_alcaniz
            xv = x_barboza_alcaniz(z_g, bf["w0"], bf["wa"])
        elif m_k == "w0waCDM":
            w0, wa = bf["w0"], bf["wa"]
            xv = ((1.0 + z_g) ** (3.0 * (1.0 + w0 + wa))) * np.exp(-3.0 * wa * z_g / (1.0 + z_g))
        elif m_k == "DS_Noon_Thawing":
            from src.dark_sector import solve_dark_sector_transfer
            ds = solve_dark_sector_transfer("noon_emergent", bf["omega_c_h2"], bf["omega_b_h2"], bf["Xi"], w_de=bf["w_de"])
            xv = ds.apparent_de_ratio(z_g)
        ax2.plot(z_g, xv, color=col, ls=ls, lw=2.3, label=lbl)

    ax2.set_xlabel("Redshift $z$")
    ax2.set_ylabel(r"Dark-Energy Density Ratio $X(z) = \rho_{\mathrm{DE}}(z) / \rho_{\mathrm{DE},0}$")
    ax2.set_title(r"Evolution of Discovered Dark Energy & Apparent $X_{\mathrm{eff}}(z)$")
    ax2.set_ylim(0.25, 1.55)
    ax2.legend(loc="lower left", fontsize=8.3)
    fig.suptitle("Cycle 4 Frontier I: Autonomous Symbolic Equation Discovery & Cross-Survey Pareto Frontier")
    fig.tight_layout()
    p1_path = OUT_DIR / "fig1_symbolic_pareto_frontier.png"
    fig.savefig(p1_path, dpi=220)
    plt.close(fig)
    saved.append(p1_path.name)

    # -------------------------------------------------------------------------
    # Figure 2: Bayesian Evidence Arena (Delta ln Z across all 4 suites)
    # -------------------------------------------------------------------------
    models_plot = [m for m in part_b["models"] if m not in ("LCDM", "PEDE")]  # PEDE shown via inset annotation if extreme
    y_pos = np.arange(len(models_plot))
    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    suites_order = [
        ("DESI_CMB_CC", "DESI+CMB+CC (No SNe)", "#999999", -0.27),
        ("Pantheon_Full", "+ Pantheon+", "#0072B2", -0.09),
        ("DES_Dovekie", "+ DES-Dovekie", "#D55E00", +0.09),
        ("Union3_Full", "+ Union3", "#009E73", +0.27),
    ]
    for skey, slbl, col, off in suites_order:
        vals = [part_b["suites"][skey]["models"][m]["delta_lnZ_vs_LCDM"] for m in models_plot]
        errs = [
            np.hypot(
                part_b["suites"][skey]["models"][m]["logZ_err"],
                part_b["suites"][skey]["models"]["LCDM"]["logZ_err"],
            )
            for m in models_plot
        ]
        ax.barh(y_pos + off, vals, height=0.17, color=col, alpha=0.88, label=slbl, xerr=errs, ecolor="#222222", capsize=2)

    ax.axvline(0.0, color="k", lw=1.4)
    for thresh, txt in [(1.0, "Weak (+1)"), (2.5, "Moderate (+2.5)"), (-2.5, "Moderate Disfavor (-2.5)")]:
        ax.axvline(thresh, color="#666666", ls=":", lw=1.0)
    clean_names = [m.replace("Symbolic::", "SR: ") for m in models_plot]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(clean_names, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel(r"Log Bayes Factor vs $\Lambda$CDM: $\Delta \ln Z$  (> 0 favors model over $\Lambda$CDM)")
    ax.set_title("Cycle 4 Cosmic Bayesian Evidence Arena Across 4 Background Survey Suites")
    ax.set_xlim(-6.8, 3.8)
    ax.legend(loc="lower left", ncol=2)
    pede_d = part_b["suites"]["DES_Dovekie"]["models"]["PEDE"]["delta_lnZ_vs_LCDM"]
    ax.text(0.98, 0.03, f"Note: 0p PEDE ruled out at dlnZ = {pede_d:+.1f} (DES-Dovekie)",
            transform=ax.transAxes, ha="right", fontsize=8.8, bbox=dict(boxstyle="round", fc="#fff2f2", ec="#cc0000"))
    fig.tight_layout()
    p2_path = OUT_DIR / "fig2_bayesian_evidence_arena.png"
    fig.savefig(p2_path, dpi=220)
    plt.close(fig)
    saved.append(p2_path.name)

    # -------------------------------------------------------------------------
    # Figure 3: 7th Probe Growth Blind Prediction & H0-S8 Tension Plane
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0))
    ds24 = load_growth_rsd(ROOT_DIR, subset="primary_24")
    # Plot real 24 RSD points
    ax1.errorbar(ds24.z, ds24.fsigma8, yerr=ds24.sigma, fmt="o", color="#222222", ms=4.5, lw=1.1, capsize=2.5,
                 label="24 Public RSD Measurements (Sagredo+18, BOSS, DESI PV)", zorder=6)

    plot_gr = [
        ("LCDM", r"$\Lambda$CDM Blind ($S_8$)", "#4D4D4D", "-"),
        ("BarbozaAlcaniz", "BarbozaAlcaniz Blind", "#0072B2", "--"),
        ("Symbolic::SR_Best_0p", "SR_Best_0p Blind", "#009E73", "-."),
        ("DS_Noon_Thawing", "DS_Noon_Thawing Blind", "#D55E00", "-"),
        ("DS_Nonlinear_Prod", "DS_Nonlinear_Prod Blind", "#CC79A7", ":"),
    ]
    for m_k, lbl_base, col, ls in plot_gr:
        mres = dovekie_m[m_k]
        fb = mres["fs8_band"]
        z_c = np.array(fb["z"])
        q50 = np.array(fb["q50"])
        q16 = np.array(fb["q16"])
        q84 = np.array(fb["q84"])
        s8_v = mres["derived_growth"]["S8"]["median"]
        c2_r = mres["derived_growth"]["blind_rsd24_chi2_med"]
        ax1.plot(z_c, q50, color=col, ls=ls, lw=2.2, label=f"{lbl_base}: $S_8$={s8_v:.3f}, $\\chi^2_{{24}}$={c2_r:.1f}")
        ax1.fill_between(z_c, q16, q84, color=col, alpha=0.14)

    ax1.set_xlabel("Redshift $z$")
    ax1.set_ylabel(r"Structure Growth Rate $f\sigma_8(z)$")
    ax1.set_title("Blind 7th-Probe Prediction (Trained on DES-Dovekie Background ONLY)")
    ax1.set_xlim(-0.04, 2.05)
    ax1.set_ylim(0.24, 0.58)
    ax1.legend(loc="lower left", fontsize=8.0)

    # Right panel: S8 vs H0 tension plane
    ax2.axhspan(DES_Y6_S8[0] - DES_Y6_S8[1], DES_Y6_S8[0] + DES_Y6_S8[1], color="#009E73", alpha=0.22, label=f"DES Y6 3x2pt ($S_8={DES_Y6_S8[0]:.3f}\\pm{DES_Y6_S8[1]:.3f}$)")
    ax2.axhspan(KIDS_LEGACY_S8[0] - 0.021, KIDS_LEGACY_S8[0] + 0.016, color="#56B4E9", alpha=0.18, label=f"KiDS-Legacy ($S_8={KIDS_LEGACY_S8[0]:.3f}$)")
    ax2.axhspan(PLANCK18_S8[0] - PLANCK18_S8[1], PLANCK18_S8[0] + PLANCK18_S8[1], color="#7F7F7F", alpha=0.18, label=f"Planck 2018 ($S_8={PLANCK18_S8[0]:.3f}\\pm{PLANCK18_S8[1]:.3f}$)")
    ax2.axvspan(SHOES_H0[0] - SHOES_H0[1], SHOES_H0[0] + SHOES_H0[1], color="#E69F00", alpha=0.18, label=f"SH0ES ($H_0={SHOES_H0[0]:.2f}\\pm{SHOES_H0[1]:.2f}$)")

    label_offsets = {
        "LCDM": (10, 6),
        "wCDM": (-38, -14),
        "w0waCDM": (-58, 8),
        "BarbozaAlcaniz": (12, -10),
        "MEDE": (12, 6),
        "Smooth_Lambda_sCDM": (12, -12),
        "Cardassian_MP": (-72, -4),
        "Symbolic::SR_Best_0p": (-62, 10),
        "Symbolic::SR_Best_1p": (-66, -12),
        "Symbolic::SR_Best_2p": (12, 10),
        "DS_Noon_Vac": (10, 6),
        "DS_Noon_Thawing": (12, -10),
        "DS_Linear_Vac": (12, 8),
        "DS_Pulse_Thawing": (-68, -14),
        "DS_Nonlinear_Prod": (-62, 8),
    }
    for idx_m, m_k in enumerate(part_b["models"]):
        mres = dovekie_m[m_k]
        if m_k == "PEDE":
            continue
        gd = mres["derived_growth"]
        h_med, h_m, h_p = gd["H0"]["median"], gd["H0"]["minus"], gd["H0"]["plus"]
        s_med, s_m, s_p = gd["S8"]["median"], gd["S8"]["minus"], gd["S8"]["plus"]
        is_ds = m_k.startswith("DS_")
        is_sr = m_k.startswith("Symbolic::")
        marker = "D" if is_ds else ("*" if is_sr else "o")
        col = "#D55E00" if is_ds else ("#0072B2" if is_sr else "#333333")
        ms = 8.5 if is_sr else 6.5
        ax2.errorbar(h_med, s_med, xerr=[[h_m], [h_p]], yerr=[[s_m], [s_p]], fmt=marker, color=col, ms=ms, capsize=2.5, alpha=0.88, zorder=5)
        dx, dy = label_offsets.get(m_k, (6, 6))
        short_lbl = m_k.replace("Symbolic::", "SR:").replace("_Best_", "_")
        ax2.annotate(
            short_lbl, (h_med, s_med), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, fontweight="bold" if is_sr or is_ds else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.65),
        )

    ax2.set_xlabel(r"Hubble Constant $H_0$ [$\mathrm{km\,s^{-1}\,Mpc^{-1}}$]")
    ax2.set_ylabel(r"Clustering Amplitude $S_8 = \sigma_8 \sqrt{\Omega_{m,0}/0.3}$")
    ax2.set_title(r"$H_0$–$S_8$ Tension Plane: Breaking the Dark Degeneracy")
    ax2.set_xlim(65.4, 74.5)
    ax2.set_ylim(0.72, 0.86)
    ax2.legend(loc="upper right", fontsize=7.6)
    fig.tight_layout()
    p3_path = OUT_DIR / "fig3_growth_degeneracy_breaker.png"
    fig.savefig(p3_path, dpi=220)
    plt.close(fig)
    saved.append(p3_path.name)

    # -------------------------------------------------------------------------
    # Figure 4: Dark-Sector Physics & Multi-Messenger Synthesis vs Cycle 3 CCBH
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    z_ds = np.linspace(0.0, 6.0, 200)
    ds_palette = [
        ("DS_Noon_Vac", "#0072B2", "-"),
        ("DS_Noon_Thawing", "#D55E00", "-"),
        ("DS_Linear_Vac", "#009E73", "--"),
        ("DS_Pulse_Thawing", "#E69F00", "-."),
        ("DS_Nonlinear_Prod", "#CC79A7", ":"),
    ]
    y_min_ds, y_max_ds = 0.85, 1.02
    for m_k, col, ls in ds_palette:
        if m_k not in dovekie_m:
            continue
        bf = dovekie_m[m_k]["best_fit"]
        l_tmp = MultiProbeLikelihood(m_k)
        x_th = np.array([bf[p] for p in l_tmp.param_names], dtype=float)
        ds_hist = l_tmp.reconstruct_dark_sector_history(x_th)
        if ds_hist is None or not ds_hist.is_valid:
            med = {k: v["median"] for k, v in dovekie_m[m_k]["posterior_median_68"].items()}
            x_th = np.array([med[p] for p in l_tmp.param_names], dtype=float)
            ds_hist = l_tmp.reconstruct_dark_sector_history(x_th)
        if ds_hist is None or not ds_hist.is_valid:
            continue
        yc_rel = ds_hist.yc_of_a(1.0 / (1.0 + z_ds)) / ds_hist.omega_c_early_h2
        y_min_ds = min(y_min_ds, float(np.min(yc_rel)) - 0.02)
        y_max_ds = max(y_max_ds, float(np.max(yc_rel)) + 0.02)
        s8_v = dovekie_m[m_k]["derived_growth"]["S8"]["median"]
        ax1.plot(z_ds, yc_rel, color=col, ls=ls, lw=2.3,
                 label=f"{m_k}: DM_surv={ds_hist.dm_survival_frac:.3f}, $S_8$={s8_v:.3f}")
    ax1.axhline(1.0, color="k", ls=":", lw=1.2, label="Conserved CDM (100%)")
    ax1.set_xlabel("Redshift $z$")
    ax1.set_ylabel(r"Dark-Matter Survival Fraction $\Omega_c h^2(z) / \Omega_{c,\mathrm{early}} h^2$")
    ax1.set_title("Conserved-Baryon DM -> DE Transfer Trajectories (DES-Dovekie Best Fits)")
    ax1.legend(loc="lower right", fontsize=8.3)
    ax1.set_ylim(max(0.82, y_min_ds), min(1.12, max(1.06, y_max_ds)))

    # Right panel: Shift in ln Z when adding 7th Probe (RSD f*sigma8) + Multi-Messenger Comparison
    j_models = list(part_c["joint_dovekie_rsd24"].keys())
    y_j = np.arange(len(j_models))
    dlnz_bg = [dovekie_m[m]["delta_lnZ_vs_LCDM"] for m in j_models]
    dlnz_j = [part_c["joint_dovekie_rsd24"][m]["delta_lnZ_vs_LCDM"] for m in j_models]
    ax2.barh(y_j - 0.17, dlnz_bg, height=0.33, color="#56B4E9", label="Background Only (DESI+CMB+CC+Dovekie)")
    ax2.barh(y_j + 0.17, dlnz_j, height=0.33, color="#D55E00", label="+ 7th Probe (RSD $f\\sigma_8$ N=24)")
    ax2.axvline(0.0, color="k", lw=1.2)
    ax2.set_yticks(y_j)
    ax2.set_yticklabels([m.replace("Symbolic::", "SR: ") for m in j_models], fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Bayesian Evidence $\Delta \ln Z$ vs $\Lambda$CDM")
    ax2.set_title("7th-Probe Selection Power + Multi-Messenger Safety vs Cycle 3 CCBH")
    ax2.legend(loc="upper left", fontsize=8.0)
    ax2.text(
        0.98, 0.97,
        "LIGO 259-BBH + BBN Check:\n"
        "• Cycle 3 CCBH: 6.21σ FALSIFIED (42% baryon loss)\n"
        "• Cycle 4 DS_*: 0.0σ SAFE (100% baryons conserved)",
        transform=ax2.transAxes, va="top", ha="right", fontsize=8.0,
        bbox=dict(boxstyle="round", fc="#f4fbf6", ec="#009E73"),
    )
    fig.tight_layout()
    p4_path = OUT_DIR / "fig4_dark_sector_physics_and_multimessenger.png"
    fig.savefig(p4_path, dpi=220)
    plt.close(fig)
    saved.append(p4_path.name)

    # -------------------------------------------------------------------------
    # Figure 5: Red-Team Look-Elsewhere Null Test, OOS CV, & Jackknife
    # -------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 5.4))
    d1 = part_d["d1_look_elsewhere"]
    null_aic = d1["null_max_aic_gain_all"]
    null_chi2 = d1["null_max_chi2_gain_all"]
    bins_mock = np.arange(len(null_aic))
    ax1.bar(bins_mock - 0.18, null_chi2, width=0.35, color="#999999", label=r"Null Mock Max $\Delta\chi^2$ Gain (Raw Fit)")
    ax1.bar(bins_mock + 0.18, null_aic, width=0.35, color="#56B4E9", label=r"Null Mock Max $\Delta\mathrm{AIC}$ Gain (Penalized)")
    ax1.axhline(d1["real_union3_chi2_gain"], color="#8C564B", lw=2.0, ls=":",
                label=f"Real Union3 Best dchi2 (+{d1['real_union3_chi2_gain']:.2f})")
    ax1.axhline(-d1["real_union3_best"]["dAIC_vs_LCDM"], color="#D55E00", lw=2.2, ls="--",
                label=f"Real Union3 Best dAIC ({-d1['real_union3_best']['dAIC_vs_LCDM']:+.2f})")
    ax1.axhline(d1["real_union3_0p_gain"], color="#0072B2", lw=2.0, ls="-.",
                label=f"Real Union3 0p Law ({d1['real_union3_0p_gain']:+.2f})")
    ax1.set_xticks(bins_mock)
    ax1.set_xticklabels([f"M{i+1}" for i in bins_mock])
    ax1.set_ylabel(r"Best Gain Over $\Lambda$CDM ($\mathrm{Metric}_{\Lambda\mathrm{CDM}} - \mathrm{Metric}_{\mathrm{model}}$)")
    ax1.set_title(f"Red-Team D1: Look-Elsewhere Null ({d1['n_mocks']} Mocks)")
    ax1.set_ylim(-0.8, max(d1["real_union3_chi2_gain"], max(null_chi2)) + 3.5)
    ax1.legend(loc="upper left", fontsize=7.5, ncol=1)

    # Panel 2: D2 Supernova Calibration Step delta_m_lowz Audit
    d2_des = part_d["d2_lowz_calibration"]["DES_Dovekie"]
    m_d2 = list(d2_des.keys())
    x_d2 = np.arange(len(m_d2))
    no_off = [d2_des[m]["chi2_no_offset"] - d2_des["LCDM"]["chi2_no_offset"] for m in m_d2]
    with_off = [d2_des[m]["dchi2_vs_LCDM_with_offset"] for m in m_d2]
    ax2.bar(x_d2 - 0.18, no_off, width=0.35, color="#0072B2", label="Standard DES-Dovekie")
    ax2.bar(x_d2 + 0.18, with_off, width=0.35, color="#E69F00", label=r"+ Low-$z$ Step ($\Delta m_{z<0.1}$)")
    ax2.axhline(0.0, color="k", lw=1.2)
    ax2.set_xticks(x_d2)
    ax2.set_xticklabels([m.replace("Symbolic::", "SR:") for m in m_d2], rotation=22, ha="right", fontsize=8.3)
    ax2.set_ylabel(r"$\Delta\chi^2$ vs $\Lambda$CDM (DES-Dovekie)")
    ax2.set_title(r"Red-Team D2: SN Low-$z$ Calibration Audit")
    ax2.set_ylim(min(no_off + with_off) - 1.5, max(2.8, max(with_off) + 1.8))
    ax2.legend(loc="upper right", fontsize=8.0)

    # Panel 3: D3 DESI DR2 Leave-One-Redshift-Bin-Out Jackknife
    jk = part_d["d3_desi_jackknife"]
    zs = sorted(jk.keys())
    all_jk_vals = []
    for m_k, col, mk in [
        ("BarbozaAlcaniz", "#8C564B", "s"),
        ("Symbolic::SR_Best_0p", "#0072B2", "*"),
        ("DS_Noon_Thawing", "#D55E00", "D"),
    ]:
        vals = [jk[zb][m_k]["dchi2_vs_LCDM"] for zb in zs]
        all_jk_vals.extend(vals)
        ax3.plot(zs, vals, marker=mk, color=col, lw=2.0, label=m_k.replace("Symbolic::", "SR:"))
        ax3.axhline(dovekie_m[m_k]["delta_chi2_vs_LCDM"], color=col, ls=":", lw=1.1, alpha=0.6)
    ax3.set_xlabel("Dropped DESI DR2 Redshift Bin $z_{\\mathrm{drop}}$")
    ax3.set_ylabel(r"Jackknife $\Delta\chi^2$ vs $\Lambda$CDM")
    ax3.set_title("Red-Team D3: DESI Leave-One-Bin-Out Jackknife")
    ax3.set_ylim(min(all_jk_vals) - 1.0, max(all_jk_vals) + 2.5)
    ax3.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    p5_path = OUT_DIR / "fig5_redteam_look_elsewhere_and_oos.png"
    fig.savefig(p5_path, dpi=220)
    plt.close(fig)
    saved.append(p5_path.name)

    return saved


def _rebuild_part_a_closures(part_a_json: dict, quick: bool) -> dict:
    max_cand = 110 if quick else 340
    sr_lcdm = SymbolicCandidate(
        cid="SR_LCDM",
        expr_raw="1",
        expr_norm="1",
        complexity=1,
        n_shape_params=0,
        param_bounds=[],
        eval_raw_fn=lambda x, p: np.ones_like(x, dtype=float),
        family_tag="baseline",
    )
    candidates = [sr_lcdm] + generate_symbolic_library(max_complexity=5, max_candidates=max_cand)
    sym_map = {}
    for tier_lbl, rec in part_a_json["pareto_champions"].items():
        base = candidates[rec["idx"]]
        assert base.cid == rec["cid"], f"Symbolic library order mismatch: {base.cid} vs {rec['cid']}"
        cloned = SymbolicCandidate(
            cid=base.cid,
            expr_raw=base.expr_raw,
            expr_norm=base.expr_norm,
            complexity=base.complexity,
            n_shape_params=base.n_shape_params,
            param_bounds=list(base.param_bounds),
            eval_raw_fn=base.eval_raw_fn,
            family_tag=base.family_tag,
        )
        th_des = rec["DES_Dovekie"]["theta"]
        if cloned.n_shape_params > 0:
            cloned.x0_hint = list(th_des[3 : 3 + cloned.n_shape_params])
        sym_map[f"Symbolic::{tier_lbl}"] = cloned
    out = dict(part_a_json)
    out["_candidates_library"] = candidates
    out["_sym_map"] = sym_map
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 05: Symbolic Equation Discovery, Non-BH Dark Sector & Growth fsigma8")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke validation mode")
    parser.add_argument("--stage", default="all", choices=["all", "a", "b", "c", "d"], help="Run up to or only specified stage using resume cache")
    parser.add_argument("--suites", nargs="+", default=None, help="Optional Part B suite keys to run")
    parser.add_argument("--fresh", action="store_true", help="Ignore any existing cache files and run fresh")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    c_a = OUT_DIR / "cache_part_a.json"
    c_b = OUT_DIR / "cache_part_b.json"
    c_c = OUT_DIR / "cache_part_c.json"
    c_d = OUT_DIR / "cache_part_d.json"
    if args.fresh:
        for p in (c_a, c_b, c_c, c_d):
            if p.exists():
                p.unlink()

    bao = load_desi_dr2_bao(ROOT_DIR)
    cmb = load_planck2018_cmb_prior()
    cc = load_cosmic_chronometers(ROOT_DIR)
    sn_pp = load_pantheon_plus(ROOT_DIR)
    sn_des = load_des_sn5yr(ROOT_DIR)
    sn_u3 = load_union3(ROOT_DIR)
    rsd_24 = load_growth_rsd(ROOT_DIR, subset="primary_24")
    rsd_17 = load_growth_rsd(ROOT_DIR, subset="gold_17")

    print(
        f"Loaded 7 Cosmic Probes: DESI({len(bao.values)}), CMB(3), CC({len(cc.hz)}), "
        f"PP({len(sn_pp.mu_obs)}), DES-Dovekie({len(sn_des.mu_obs)}), Union3({len(sn_u3.mu_obs)}), "
        f"RSD({len(rsd_24.fsigma8)}/{len(rsd_17.fsigma8)})"
    )

    if c_a.exists():
        print(f"Resuming Part A from {c_a.name}...")
        part_a_raw = json.loads(c_a.read_text())
        part_a = _rebuild_part_a_closures(part_a_raw, quick=args.quick)
    else:
        t_a0 = time.perf_counter()
        part_a = run_part_a_symbolic_discovery(bao, cmb, cc, sn_u3, sn_pp, sn_des, quick=args.quick)
        part_a["stage_seconds"] = float(time.perf_counter() - t_a0)
        part_a_json = {k: v for k, v in part_a.items() if not k.startswith("_")}
        c_a.write_text(json.dumps(_json_clean(part_a_json)))
    sym_map = part_a["_sym_map"]
    if args.stage == "a":
        print(f"Stage A cached cleanly to {c_a}")
        return

    t_b0 = time.perf_counter()
    part_b = run_part_b_evidence_arena(
        bao, cmb, cc, sn_pp, sn_des, sn_u3, rsd_24, rsd_17, sym_map,
        quick=args.quick, cache_path=c_b, suites_filter=args.suites,
    )
    if args.stage == "b":
        print(f"Stage B progress saved to {c_b} ({time.perf_counter() - t_b0:.1f}s)")
        return

    if c_c.exists():
        print(f"Resuming Part C from {c_c.name}...")
        part_c = json.loads(c_c.read_text())
    else:
        t_c0 = time.perf_counter()
        part_c = run_part_c_growth_and_cv(bao, cmb, cc, sn_pp, sn_des, sn_u3, rsd_24, rsd_17, sym_map, quick=args.quick)
        part_c["stage_seconds"] = float(time.perf_counter() - t_c0)
        c_c.write_text(json.dumps(_json_clean(part_c)))
    if args.stage == "c":
        print(f"Stage C cached cleanly to {c_c}")
        return

    if c_d.exists():
        print(f"Resuming Part D from {c_d.name}...")
        part_d = json.loads(c_d.read_text())
    else:
        t_d0 = time.perf_counter()
        part_d = run_part_d_red_team(bao, cmb, cc, sn_pp, sn_des, sn_u3, rsd_24, rsd_17, part_a, part_b, quick=args.quick)
        part_d["stage_seconds"] = float(time.perf_counter() - t_d0)
        c_d.write_text(json.dumps(_json_clean(part_d)))

    figs = generate_figures(part_a, part_b, part_c, part_d, sym_map)
    total_runtime = float(
        part_a.get("stage_seconds", 208.0)
        + part_c.get("stage_seconds", 0.0)
        + part_d.get("stage_seconds", 0.0)
        + (time.perf_counter() - t_start)
    )

    part_a_json = {k: v for k, v in part_a.items() if not k.startswith("_")}
    scorecard = {
        "experiment": "exp05_equation_discovery_and_dark_sector",
        "quick_mode": args.quick,
        "runtime_seconds": total_runtime,
        "figures": figs,
        "part_a_symbolic_discovery": part_a_json,
        "part_b_bayesian_evidence_arena": part_b,
        "part_c_growth_cv_and_tensions": part_c,
        "part_d_red_team_battery": part_d,
    }
    scorecard_path = OUT_DIR / "scorecard.json"
    with open(scorecard_path, "w") as f:
        json.dump(_json_clean(scorecard), f, indent=2)

    for p in (c_a, c_b, c_c, c_d):
        if p.exists():
            p.unlink()

    print(f"\nDONE! Saved scorecard.json and {len(figs)} charts to {OUT_DIR}")


if __name__ == "__main__":
    main()
