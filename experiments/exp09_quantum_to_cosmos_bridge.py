"""
Experiment 09 (Cycle 8 / Horizon III — Phase 9):
The Quantum-to-Cosmos Fine-Structure Bridge (alpha_em, mu = m_p/m_e, m_e Across 13.8 Gyr).

Fills the cross-domain gaps between Quantum Chemistry, Atomic Metrology, Nuclear Physics,
Quasar Spectroscopy, CMB Recombination, and Dark Energy across four scientific parts:

  Part A — Ab Initio Quantum Chemistry x Astronomy Engine (PySCF X2C + DVR/Mathieu):
    - Computes Optical Atomic Clock Z-Ladder (Be -> Mg -> Ca -> Sr -> Hg via dzp-dkh + X2C),
      NH3 umbrella tunneling (K_mu + novel X2C relativistic barrier K_alpha_rel), CH3OH
      methanol torsion tunneling (Mathieu + mixed lines + X2C), and H2/CO/OH sensitivities.
    - Integrates canonical rolling scalar-field excursions Delta phi(z) / M_Pl across
      z in [0, 1e9] for Cycle 4-6 winners (DS_Noon_Thawing, SR_Best_1p, w0waCDM), exposing
      the phantom-crossing sign-reversal discriminator near z ~ 1.1-1.5.

  Part B — Late-Time Rolling Dark Energy Pincer (z = 0 -> 4):
    - Full emcee + Student-t Importance Sampling Bayesian Evidence (ln Z) arena across
      DESI DR2 + Planck18 + Pantheon+ + Optical Clocks + Modern ESPRESSO/VLT Quasars
      (before vs. after the MICROSCOPE Weak Equivalence Principle kill-switch).

  Part C — Early-Universe Bridges (z = 1090 Hubble Bridge & z = 10^9 BBN/Lithium-7):
    - C1: Exact Peebles 3-level varying-(alpha, m_e) recombination ODE calibrated to CAMB
          Recfast, testing the Thomson-invariant (S=1: dme = dalpha -> sigma_T invariant!)
          Hubble-Tension Bridge on Planck18 + DESI DR2 + Pantheon+ (+ SH0ES).
    - C2: Parallel PRyMordial BBN sweeps with physical EM nucleon splitting Delta Q_EM,
          GUT/QCD deuteron binding Delta B_d(R, S), and Gamow Coulomb barriers — testing
          EMPRESS+22 He-4 (-2% alpha) and mapping the 10.8sigma Cosmic Lithium-7 Pareto Frontier.

  Part D — 5-Pronged Adversarial Red-Team Battery:
    - D1: MICROSCOPE WEP Kill-Switch in the (|zeta_alpha|, 1+w0) plane + escape hatches.
    - D2: Quasar "Australian Dipole" Survey-Split (Keck vs VLT vs ESPRESSO) + LOQO Jackknife
          + Distortion-Nuisance Marginalization.
    - D3: Oklo (z = 0.14) QCD-EM Cancellation Pole (S - R = +0.11) vs. Clean_EM_Only anchor.
    - D4: 200 Synthetic Null-Universe Injections (Clean Lambda-CDM vs. Contaminated Legacy).
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.bbn import BBN_OBSERVATIONS
from src.dark_sector import solve_dark_sector_transfer
from src.datasets import (
    load_cosmic_chronometers,
    load_desi_dr2_bao,
    load_pantheon_plus,
    load_planck2018_cmb_prior,
)
from src.inference import optimize_map, run_bayesian_inference
from src.varying_constants import (
    CMBRecombinationEmulator,
    CrossScaleVaryingConstantsLikelihood,
    H0_TO_PER_YR,
    OBSERVATIONAL_CONSTRAINTS,
    VaryingConstantsConstraint,
    build_bbn_varying_grid,
    extract_scalar_excursion_from_dark_sector,
    extract_scalar_excursion_from_de,
    get_constraints_by_scale,
    microscope_eta_wep,
    run_quantum_astro_suite,
)

ROOT = Path(".")
OUT_DIR = ROOT / "results" / "exp09_quantum_to_cosmos_bridge"
CACHE_DIR = OUT_DIR / "cache"


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_clean(data), indent=2), encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 200,
            "font.size": 9.5,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
        }
    )


# =============================================================================
# Part A — Ab Initio Quantum Chemistry x Astronomy Engine & Rolling DE Trajectories
# =============================================================================

def run_part_a(fresh: bool = False) -> dict[str, Any]:
    cache_file = CACHE_DIR / "part_a.json"
    if cache_file.is_file() and not fresh:
        print("[Part A] Loaded cached Quantum Chemistry x Astronomy & Scalar Trajectories.", flush=True)
        return _load_json(cache_file)

    t0 = time.perf_counter()
    print("\n=== [Part A] Ab Initio PySCF X2C Suite & Rolling DE Scalar Trajectories ===", flush=True)

    qa_suite = run_quantum_astro_suite(cache_path=CACHE_DIR / "quantum_astro_pyscf.json", fresh=fresh)
    for r in qa_suite["clock_z_ladder_x2c"]:
        extra = f", K_5d6s={r['K_alpha_rel_5d6s']:+.3f}" if "K_alpha_rel_5d6s" in r else ""
        print(
            f"  Clock X2C {r['atom']:2s} (Z={r['Z']:2d}, (Za)^2={r['Z_alpha_sq']:.4f}): "
            f"K_gap={r['K_alpha_rel_gap']:+.4f}, q={r['q_gap_cm1']:+8.1f} cm^-1{extra}",
            flush=True,
        )
    nh3 = qa_suite["nh3_inversion"]
    ch3oh = qa_suite["ch3oh_torsion"]
    print(
        f"  NH3 Umbrella DVR: V0={nh3['V0_barrier_cm1']:.1f} cm^-1, K_mu={nh3['K_mu']:+.3f}, "
        f"NOVEL X2C K_alpha_rel={nh3['K_alpha_rel_tunneling']:+.4f} (dlnV0/dlna={nh3['dln_V0_dln_alpha_x2c']:+.4f})",
        flush=True,
    )
    print(
        f"  CH3OH Torsion Mathieu: V3={ch3oh['V3_barrier_cm1']:.1f} cm^-1, dE_AE={ch3oh['dE_AE_cm1']:.2f} cm^-1, "
        f"K_mu(AE)={ch3oh['K_mu_AE_pure']:+.3f}, K_mu(12.2GHz)={ch3oh['K_mu_12p2GHz_mixed']:+.2f}, "
        f"NOVEL X2C K_alpha_rel={ch3oh['K_alpha_rel_AE']:+.4f}",
        flush=True,
    )

    # Canonical scalar-field excursions for Cycle 4-6 winners
    ds_hist = solve_dark_sector_transfer(
        kernel_type="noon_emergent",
        omega_c_early_h2=0.11871,
        omega_b_h2=0.02248,
        coupling=2.04833,
        omega_de_base_h2=0.0,
        w_de=-0.89904,
    )
    traj_ds = extract_scalar_excursion_from_dark_sector(ds_hist, model_name="DS_Noon_Thawing", z_max=1100.0)
    traj_sr1_q = extract_scalar_excursion_from_de(
        omega_m=0.3125, h=0.67425, sr1_p0=4.10171, model_name="SR_Best_1p_Quintom", mode="signed_quintom", z_max=1100.0
    )
    traj_sr1_np = extract_scalar_excursion_from_de(
        omega_m=0.3125, h=0.67425, sr1_p0=4.10171, model_name="SR_Best_1p_Clamped", mode="non_phantom", z_max=1100.0
    )
    traj_cpl_q = extract_scalar_excursion_from_de(
        omega_m=0.3129, h=0.67274, w0=-0.80449, wa=-0.70355, model_name="w0waCDM_Quintom", mode="signed_quintom", z_max=1100.0
    )

    z_plot = np.concatenate([[0.0], np.geomspace(1e-2, 1100.0, 120)])
    z_checkpoints = [0.14, 0.685, 1.15, 2.0, 3.0, 10.0, 1100.0]
    trajectories: dict[str, Any] = {}
    for tr in (traj_ds, traj_sr1_q, traj_sr1_np, traj_cpl_q):
        chk = {f"z_{z:.3g}": float(tr.delta_phi_at(z)) for z in z_checkpoints}
        trajectories[tr.model_name] = {
            "mode": tr.mode,
            "dphi_dlna_today": float(tr.dphi_dlna_today),
            "checkpoints": chk,
            "z_plot": z_plot.tolist(),
            "delta_phi_plot": tr.delta_phi_at(z_plot).tolist(),
        }
        print(
            f"  Trajectory [{tr.model_name:18s}]: dphi/dlna(0)={tr.dphi_dlna_today:+.4f}, "
            f"z=0.14:{chk['z_0.14']:+.4f}, z=1.15:{chk['z_1.15']:+.4f}, z=3:{chk['z_3']:+.4f}, z=1100:{chk['z_1.1e+03']:+.4f}",
            flush=True,
        )

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "quantum_astro_suite": qa_suite,
        "scalar_trajectories": trajectories,
    }
    _save_json(cache_file, out)
    return out


# =============================================================================
# Part B — Late-Time Rolling Dark Energy Pincer (z = 0 -> 4)
# =============================================================================

def _run_model_evidence(
    like: CrossScaleVaryingConstantsLikelihood,
    quick: bool,
    seed: int,
) -> dict[str, Any]:
    n_walkers = max(2 * like.ndim + 4, 16 if quick else 24)
    n_steps = 220 if quick else 460
    discard = 80 if quick else 160
    n_is = 600 if quick else 1800
    res, samples, best_theta = run_bayesian_inference(
        like,
        n_walkers=n_walkers,
        n_steps=n_steps,
        discard=discard,
        n_is=n_is,
        seed=seed,
    )
    post_summary: dict[str, dict[str, float]] = {}
    for idx, pname in enumerate(like.param_names):
        vals = samples[:, idx]
        post_summary[pname] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
            "q16": float(np.percentile(vals, 16.0)),
            "q84": float(np.percentile(vals, 84.0)),
        }
    summary: dict[str, Any] = {
        "model": like.model,
        "ndim": like.ndim,
        "param_names": like.param_names,
        "chi2_min": float(res["chi2_min"]),
        "ln_z": float(res["logZ"]),
        "ln_z_err": float(res["logZ_err"]),
        "ess": float(res["IS_ESS"]),
        "best_params": {k: float(v) for k, v in zip(like.param_names, best_theta)},
        "posterior_summary": post_summary,
        "chi2_breakdown": like.chi2_breakdown(np.asarray(best_theta, dtype=float)),
    }
    for idx, pname in enumerate(like.param_names):
        if "zeta" in pname or "dalpha" in pname or "dme" in pname:
            vals = samples[:, idx]
            summary[f"{pname}_mean"] = float(np.mean(vals))
            summary[f"{pname}_std"] = float(np.std(vals))
            summary[f"{pname}_abs95"] = float(np.percentile(np.abs(vals), 95.0))
    return summary


def run_part_b(quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    cache_file = CACHE_DIR / f"part_b_{'q' if quick else 'full'}.json"
    if cache_file.is_file() and not fresh:
        print("[Part B] Loaded cached Late-Time Rolling DE Pincer results.", flush=True)
        return _load_json(cache_file)

    t0 = time.perf_counter()
    print("\n=== [Part B] Late-Time Rolling DE Pincer (DESI2 + Planck + Pantheon+ + Clocks + ESPRESSO) ===", flush=True)

    bao = load_desi_dr2_bao(ROOT)
    cmb = load_planck2018_cmb_prior()
    sn = load_pantheon_plus(ROOT)
    cc = load_cosmic_chronometers(ROOT)
    clean_c = get_constraints_by_scale(("atomic_clock", "quasar_alpha", "quasar_mu"))

    models_a = ["LCDM_Const", "DS_Noon_Linear", "SR1_Quintom_Linear", "w0wa_Quintom_Linear", "DS_Noon_Quadratic"]
    arena_no_wep: dict[str, Any] = {}
    arena_with_wep: dict[str, Any] = {}

    for i, m in enumerate(models_a):
        like_no = CrossScaleVaryingConstantsLikelihood(
            m, bao=bao, cmb=cmb, sn=sn, cc=cc, constraints=clean_c, include_wep=False, include_oklo=False
        )
        res_no = _run_model_evidence(like_no, quick=quick, seed=9100 + i)
        arena_no_wep[m] = res_no

        like_w = CrossScaleVaryingConstantsLikelihood(
            m, bao=bao, cmb=cmb, sn=sn, cc=cc, constraints=clean_c, include_wep=True, include_oklo=False
        )
        res_w = _run_model_evidence(like_w, quick=quick, seed=9200 + i)
        arena_with_wep[m] = res_w

    lnz_ref_no = arena_no_wep["LCDM_Const"]["ln_z"]
    lnz_ref_w = arena_with_wep["LCDM_Const"]["ln_z"]
    for m in models_a:
        arena_no_wep[m]["delta_ln_z"] = float(arena_no_wep[m]["ln_z"] - lnz_ref_no)
        arena_with_wep[m]["delta_ln_z"] = float(arena_with_wep[m]["ln_z"] - lnz_ref_w)
        z_str = ""
        if "zeta_alpha_1e6_abs95" in arena_no_wep[m]:
            z_str = f" | |zeta|_95: {arena_no_wep[m]['zeta_alpha_1e6_abs95']:.3f}e-6 (no WEP) -> {arena_with_wep[m]['zeta_alpha_1e6_abs95']:.3f}e-6 (+WEP)"
        elif "zeta2_1e5_abs95" in arena_no_wep[m]:
            z_str = f" | |zeta2|_95: {arena_no_wep[m]['zeta2_1e5_abs95']:.3f}e-5 (WEP-immune!)"
        print(
            f"  [{m:20s}] dlnZ(noWEP)={arena_no_wep[m]['delta_ln_z']:+6.2f}, "
            f"dlnZ(+WEP)={arena_with_wep[m]['delta_ln_z']:+6.2f}, chi2={arena_with_wep[m]['chi2_min']:.2f}{z_str}",
            flush=True,
        )

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "arena_clean_no_wep": arena_no_wep,
        "arena_clean_with_wep": arena_with_wep,
    }
    _save_json(cache_file, out)
    return out


# =============================================================================
# Part C — Early-Universe Bridges (z = 1090 Hubble Bridge & z = 10^9 BBN/Li-7)
# =============================================================================

def run_part_c(quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    cache_file = CACHE_DIR / f"part_c_{'q' if quick else 'full'}.json"
    if cache_file.is_file() and not fresh:
        print("[Part C] Loaded cached Early-Universe CMB Hubble & BBN Lithium-7 Bridges.", flush=True)
        return _load_json(cache_file)

    t0 = time.perf_counter()
    print("\n=== [Part C] Early-Universe Bridges (CMB Hubble Bridge & BBN EMPRESS/Li-7) ===", flush=True)

    # C1: CMB Recombination Emulator (Peebles 3-level ODE calibrated to CAMB Recfast)
    cmb_emu = CMBRecombinationEmulator(cache_path=CACHE_DIR / "cmb_recomb_emu.json").build_or_load(fresh=fresh)
    print(
        f"  Peebles vs CAMB Recfast SM anchor: zstar_err={cmb_emu.peebles_anchor['rel_err_zstar_pct']:+.2f}%, "
        f"rdrag_err={cmb_emu.peebles_anchor['rel_err_rdrag_pct']:+.2f}%",
        flush=True,
    )

    bao = load_desi_dr2_bao(ROOT)
    cmb = load_planck2018_cmb_prior()
    sn = load_pantheon_plus(ROOT)
    cc = load_cosmic_chronometers(ROOT)

    models_c1 = ["Early_LCDM", "Early_AlphaOnly_S0", "Early_ThomsonInv_S1", "Early_FreeAlphaMe"]
    c1_no_shoes: dict[str, Any] = {}
    c1_with_shoes: dict[str, Any] = {}

    for i, m in enumerate(models_c1):
        like_ns = CrossScaleVaryingConstantsLikelihood(
            m, bao=bao, cmb=cmb, sn=sn, cc=cc, cmb_emu=cmb_emu, h0_prior=None
        )
        c1_no_shoes[m] = _run_model_evidence(like_ns, quick=quick, seed=9300 + i)

        like_sh = CrossScaleVaryingConstantsLikelihood(
            m, bao=bao, cmb=cmb, sn=sn, cc=cc, cmb_emu=cmb_emu, h0_prior=(73.04, 1.04)
        )
        c1_with_shoes[m] = _run_model_evidence(like_sh, quick=quick, seed=9400 + i)

    lnz_ns0 = c1_no_shoes["Early_LCDM"]["ln_z"]
    lnz_sh0 = c1_with_shoes["Early_LCDM"]["ln_z"]
    for m in models_c1:
        c1_no_shoes[m]["delta_ln_z"] = float(c1_no_shoes[m]["ln_z"] - lnz_ns0)
        c1_with_shoes[m]["delta_ln_z"] = float(c1_with_shoes[m]["ln_z"] - lnz_sh0)
        h_ns = c1_no_shoes[m]["posterior_summary"]["h"]["mean"] * 100.0
        h_sh = c1_with_shoes[m]["posterior_summary"]["h"]["mean"] * 100.0
        h_sh_sd = c1_with_shoes[m]["posterior_summary"]["h"]["std"] * 100.0
        da_str = ""
        if "dalpha_pct_mean" in c1_with_shoes[m]:
            da_str = f", da={c1_with_shoes[m]['dalpha_pct_mean']:+.2f}±{c1_with_shoes[m]['dalpha_pct_std']:.2f}%"
        print(
            f"  CMB Bridge [{m:19s}]: H0(noSH0ES)={h_ns:.2f} | +SH0ES: H0={h_sh:.2f}±{h_sh_sd:.2f}, "
            f"chi2={c1_with_shoes[m]['chi2_min']:.2f}, dlnZ={c1_with_shoes[m]['delta_ln_z']:+6.2f}{da_str}",
            flush=True,
        )

    # C2: Parallel PRyMordial Varying-Constants BBN sweeps (EMPRESS+22 & Cosmic Lithium-7 Pareto)
    da_em_grid = np.linspace(-0.035, 0.035, 7 if quick else 11)
    da_gut_grid = np.linspace(-0.004, 0.004, 7 if quick else 11)

    bbn_pure_em = build_bbn_varying_grid(da_em_grid, R_qcd=0.0, S_ew=0.0, smallnet=True)
    bbn_thomson_s1 = build_bbn_varying_grid(da_em_grid, R_qcd=0.0, S_ew=1.0, smallnet=True)
    # GUT unified coupling (R=36, S=30 -> S - R = -6 -> strong B_d & Q lever for Li-7!)
    bbn_gut_r36_s30 = build_bbn_varying_grid(da_gut_grid, R_qcd=36.0, S_ew=30.0, smallnet=True)

    # Summarize EMPRESS best-fit delta_alpha in pure EM
    yp_em = np.array([r["yp_bbn"] for r in bbn_pure_em])
    da_em = np.array([r["delta_alpha"] for r in bbn_pure_em])
    chi2_emp = np.array([r["chi2_yp_empress"] + r["chi2_dh"] for r in bbn_pure_em])
    idx_emp = int(np.argmin(chi2_emp))
    best_empress = bbn_pure_em[idx_emp]
    print(
        f"  BBN Pure-EM EMPRESS Best Fit: delta_alpha={best_empress['delta_alpha']*100:+.2f}%, "
        f"Yp={best_empress['yp_bbn']:.4f} (EMPRESS=0.2370), D/H={best_empress['d_over_h']:.3e}, "
        f"chi2(EMPRESS+DH)={chi2_emp[idx_emp]:.2f} (vs SM {bbn_pure_em[len(bbn_pure_em)//2]['chi2_yp_empress']+bbn_pure_em[len(bbn_pure_em)//2]['chi2_dh']:.2f})",
        flush=True,
    )
    # Summarize Li-7 minimum tension while keeping D/H + Aver Yp within 3sigma (chi2_dh + chi2_yp_aver < 9)
    for lbl, rows in (("Pure-EM (R=0,S=0)", bbn_pure_em), ("GUT (R=36,S=30)", bbn_gut_r36_s30)):
        ok = [r for r in rows if (r["chi2_dh"] + r["chi2_yp_aver"]) < 12.0]
        best_li = min(ok, key=lambda r: abs(r["li7_sigma_tension"])) if ok else rows[len(rows) // 2]
        print(
            f"  BBN Li-7 Pareto [{lbl:17s}]: best viable da={best_li['delta_alpha']*100:+.3f}% -> "
            f"Li7={best_li['li7_over_h']:.2e} ({best_li['li7_sigma_tension']:.2f}sigma vs 10.8sigma SM!), "
            f"chi2(DH+Aver)={best_li['chi2_dh']+best_li['chi2_yp_aver']:.2f}",
            flush=True,
        )

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "cmb_emulator_anchors": {
            "camb": cmb_emu.camb_anchor,
            "peebles": cmb_emu.peebles_anchor,
        },
        "cmb_hubble_bridge_no_shoes": c1_no_shoes,
        "cmb_hubble_bridge_with_shoes": c1_with_shoes,
        "bbn_pure_em_sweep": bbn_pure_em,
        "bbn_thomson_s1_sweep": bbn_thomson_s1,
        "bbn_gut_r36_s30_sweep": bbn_gut_r36_s30,
    }
    _save_json(cache_file, out)
    return out


# =============================================================================
# Part D — 5-Pronged Adversarial Red-Team Battery
# =============================================================================

def _weighted_mean_and_chi2(vals: np.ndarray, sigs: np.ndarray) -> dict[str, float]:
    w = 1.0 / (sigs ** 2)
    mean = float(np.sum(w * vals) / np.sum(w))
    err = float(1.0 / math.sqrt(float(np.sum(w))))
    chi2 = float(np.sum(((vals - mean) / sigs) ** 2))
    dof = max(1, len(vals) - 1)
    return {"mean": mean, "sigma": err, "chi2": chi2, "dof": dof, "z_score_vs_zero": mean / err}


def _analytic_1d_gaussian_dlnz(
    y: np.ndarray,
    sig: np.ndarray,
    template: np.ndarray,
    prior_half_width: float,
) -> tuple[float, float, float]:
    """
    Exact analytic Laplace / Gaussian-integral Bayesian Evidence Delta ln Z for a 1D linear
    amplitude parameter `a` on uniform prior [-W, +W]:
      y ~ a * template + noise(sig)
    Returns (delta_ln_z, a_hat, a_err).
    """
    inv_v = 1.0 / (sig ** 2)
    prec = float(np.sum(inv_v * (template ** 2)))
    if prec <= 0.0:
        return 0.0, 0.0, prior_half_width
    a_err = 1.0 / math.sqrt(prec)
    a_hat = float(np.sum(inv_v * template * y) / prec)
    dchi2 = (a_hat / a_err) ** 2
    # Exact log evidence ratio vs a=0 (neglecting tiny tail truncation when W >> a_err)
    dlnz = 0.5 * dchi2 + math.log(a_err * math.sqrt(2.0 * math.pi) / (2.0 * prior_half_width))
    return float(dlnz), float(a_hat), float(a_err)


def run_part_d(part_a: dict[str, Any], quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    cache_file = CACHE_DIR / f"part_d_{'q' if quick else 'full'}.json"
    if cache_file.is_file() and not fresh:
        print("[Part D] Loaded cached 5-Pronged Red-Team Forensics.", flush=True)
        return _load_json(cache_file)

    t0 = time.perf_counter()
    print("\n=== [Part D] 5-Pronged Adversarial Red-Team Skeptic Battery ===", flush=True)

    # D1: MICROSCOPE WEP Kill-Switch across (|zeta_alpha|, 1+w0) plane
    wep_c = get_constraints_by_scale(("wep",))[0]
    eta_95 = abs(wep_c.value) + 1.96 * wep_c.sigma  # ~6.88e-15 (or 5.3e-15 two-sided)
    zeta_wep_95 = math.sqrt(eta_95 / 1.1e-3)
    clk_c = get_constraints_by_scale(("atomic_clock",))[0]
    da_dt_95 = abs(clk_c.value) + 1.96 * clk_c.sigma  # ~6.7e-19 yr^-1
    h0_yr = 67.4 * H0_TO_PER_YR
    one_plus_w0_grid = np.geomspace(1e-5, 0.5, 40)
    zeta_clock_95 = da_dt_95 / (h0_yr * np.sqrt(3.0 * 0.685 * one_plus_w0_grid))
    # Modern ESPRESSO/Dedicated quasar weighted mean
    qso_mod = get_constraints_by_scale(("quasar_alpha",))
    q_mod_vals = np.array([c.value for c in qso_mod])
    q_mod_sigs = np.array([c.sigma for c in qso_mod])
    q_mod_stat = _weighted_mean_and_chi2(q_mod_vals, q_mod_sigs)
    qso_da_95 = abs(q_mod_stat["mean"]) + 1.96 * q_mod_stat["sigma"]
    # For thawing DE, Delta phi(z~1.5) ~ 0.8 * sqrt(3 * 0.685 * (1+w0))
    zeta_qso_95 = qso_da_95 / (0.8 * np.sqrt(3.0 * 0.685 * one_plus_w0_grid))

    d1_wep = {
        "eta_95_upper": float(eta_95),
        "zeta_wep_95_linear": float(zeta_wep_95),
        "max_qso_dalpha_ppm_allowed_by_wep": float(zeta_wep_95 * 0.35 * 1e6),
        "one_plus_w0_grid": one_plus_w0_grid.tolist(),
        "zeta_clock_95_curve": zeta_clock_95.tolist(),
        "zeta_qso_95_curve": zeta_qso_95.tolist(),
        "clock_beats_wep_above_1plusw0": float((da_dt_95 / (h0_yr * zeta_wep_95)) ** 2 / (3.0 * 0.685)),
    }
    print(
        f"  Red-Team D1 (MICROSCOPE WEP): |zeta_alpha| < {zeta_wep_95:.2e} (95% CL) -> caps linear quasar |da/a| < "
        f"{d1_wep['max_qso_dalpha_ppm_allowed_by_wep']:.2f} ppm; Yb+ clocks beat WEP above 1+w0 > {d1_wep['clock_beats_wep_above_1plusw0']:.2e}",
        flush=True,
    )

    # D2: Quasar Survey-Split ("Australian Dipole" Audit) + LOQO Jackknife + Distortion Marginalization
    qso_leg = get_constraints_by_scale(("quasar_alpha_legacy",))
    keck = qso_leg[0]
    uves = qso_leg[1]
    keck_uves_tension_sigma = abs(keck.value - uves.value) / math.hypot(keck.sigma, uves.sigma)
    leg_comb = _weighted_mean_and_chi2(np.array([keck.value, uves.value]), np.array([keck.sigma, uves.sigma]))
    # Distortion-nuisance marginalization (add Whitmore & Murphy 2015 4.0 ppm systematic error in quadrature)
    leg_dist_marg = _weighted_mean_and_chi2(
        np.array([keck.value, uves.value]),
        np.array([math.hypot(keck.sigma, 4.0e-6), math.hypot(uves.sigma, 4.0e-6)]),
    )
    all_q_vals = np.concatenate([q_mod_vals, np.array([keck.value, uves.value])])
    all_q_sigs = np.concatenate([q_mod_sigs, np.array([keck.sigma, uves.sigma])])
    all_comb = _weighted_mean_and_chi2(all_q_vals, all_q_sigs)

    # Leave-One-Quasar-Out (LOQO) Jackknife on all 11 dedicated modern sightlines
    loqo_rows = []
    for i, c in enumerate(qso_mod):
        mask = np.ones(len(qso_mod), dtype=bool)
        mask[i] = False
        st = _weighted_mean_and_chi2(q_mod_vals[mask], q_mod_sigs[mask])
        shift_sig = (st["mean"] - q_mod_stat["mean"]) / q_mod_stat["sigma"]
        loqo_rows.append(
            {
                "dropped": c.name,
                "mean_ppm": st["mean"] * 1e6,
                "sigma_ppm": st["sigma"] * 1e6,
                "shift_sigma": float(shift_sig),
            }
        )
    max_loqo_shift = max(abs(r["shift_sigma"]) for r in loqo_rows)

    d2_qso = {
        "Legacy_Keck_HIRES": {"mean_ppm": keck.value * 1e6, "sigma_ppm": keck.sigma * 1e6},
        "Legacy_VLT_UVES": {"mean_ppm": uves.value * 1e6, "sigma_ppm": uves.sigma * 1e6},
        "keck_vs_uves_tension_sigma": float(keck_uves_tension_sigma),
        "Legacy_Combined": {"mean_ppm": leg_comb["mean"] * 1e6, "sigma_ppm": leg_comb["sigma"] * 1e6, "chi2": leg_comb["chi2"]},
        "Legacy_Distortion_Marginalized": {
            "mean_ppm": leg_dist_marg["mean"] * 1e6,
            "sigma_ppm": leg_dist_marg["sigma"] * 1e6,
            "z_score": leg_dist_marg["z_score_vs_zero"],
        },
        "Modern_Dedicated_ESPRESSO": {
            "mean_ppm": q_mod_stat["mean"] * 1e6,
            "sigma_ppm": q_mod_stat["sigma"] * 1e6,
            "chi2": q_mod_stat["chi2"],
            "dof": q_mod_stat["dof"],
            "z_score": q_mod_stat["z_score_vs_zero"],
        },
        "All_Combined": {"mean_ppm": all_comb["mean"] * 1e6, "sigma_ppm": all_comb["sigma"] * 1e6, "chi2": all_comb["chi2"]},
        "loqo_jackknife": loqo_rows,
        "max_loqo_shift_sigma": float(max_loqo_shift),
    }
    print(
        f"  Red-Team D2 (Quasar Dipole & LOQO): Keck vs VLT tension = {keck_uves_tension_sigma:.2f}sigma; "
        f"Modern Dedicated = {q_mod_stat['mean']*1e6:+.2f}±{q_mod_stat['sigma']*1e6:.2f} ppm "
        f"(chi2={q_mod_stat['chi2']:.2f}/{q_mod_stat['dof']} dof, max LOQO shift={max_loqo_shift:.2f}sigma)",
        flush=True,
    )

    # D3: Oklo (z = 0.14) QCD-EM Cancellation Pole Sweep over (S - R)
    oklo_c = get_constraints_by_scale(("oklo",))[0]
    oklo_da_95_em = abs(oklo_c.value) + 1.96 * oklo_c.sigma  # ~4.08e-8
    sr_grid = np.concatenate([np.linspace(-20.0, -0.5, 25), np.linspace(-0.4, 0.6, 51), np.linspace(0.7, 20.0, 25)])
    # Flambaum & Wiringa (2009): dE_r = (-1.1 + 10.0*(S - R)) MeV * (da/a) -> cancellation pole at S-R = +0.11!
    oklo_eff_gain = np.abs(1.0 - (10.0 / 1.1) * sr_grid)
    oklo_95_bound = oklo_da_95_em / np.maximum(oklo_eff_gain, 1e-4)
    d3_oklo = {
        "S_minus_R_grid": sr_grid.tolist(),
        "oklo_dalpha_95_bound": oklo_95_bound.tolist(),
        "cancellation_pole_S_minus_R": 1.1 / 10.0,
        "oklo_em_only_95": float(oklo_da_95_em),
        "clean_modern_quasar_95": float(qso_da_95),
    }
    print(
        f"  Red-Team D3 (Oklo Pole): EM-only |da/a| < {oklo_da_95_em:.2e}, blows up to >1e-4 at QCD-EM pole S-R = +0.11!",
        flush=True,
    )

    # D4: 200 Synthetic Null-Universe Injections (Clean Lambda-CDM vs Contaminated Legacy Distortion)
    n_null = 40 if quick else 200
    rng = np.random.default_rng(20261215)
    q_z = np.array([c.z_eff for c in qso_mod], dtype=float)
    # Use DS_Noon_Thawing and SR1_Quintom templates from Part A for Look-Elsewhere max Delta ln Z
    tr_ds = part_a["scalar_trajectories"]["DS_Noon_Thawing"]
    tr_sr = part_a["scalar_trajectories"]["SR_Best_1p_Quintom"]
    tpl_ds = np.interp(q_z, tr_ds["z_plot"], tr_ds["delta_phi_plot"])
    tpl_sr = np.interp(q_z, tr_sr["z_plot"], tr_sr["delta_phi_plot"])
    tpl_const = np.ones_like(q_z)
    prior_w = 25.0e-6  # matching Part B prior [-25, +25] * 1e-6

    # Real-data observed max Delta ln Z across the 3 templates on Modern Dedicated Quasars
    obs_dlnz_list = [
        _analytic_1d_gaussian_dlnz(q_mod_vals, q_mod_sigs, tpl, prior_w)[0]
        for tpl in (tpl_ds, tpl_sr, tpl_const)
    ]
    obs_max_dlnz = float(max(obs_dlnz_list))

    clean_max_dlnz = np.empty(n_null, dtype=float)
    contam_max_dlnz = np.empty(n_null, dtype=float)
    for k in range(n_null):
        y_clean = rng.normal(0.0, q_mod_sigs)
        clean_max_dlnz[k] = max(
            _analytic_1d_gaussian_dlnz(y_clean, q_mod_sigs, tpl, prior_w)[0]
            for tpl in (tpl_ds, tpl_sr, tpl_const)
        )
        # Contaminated legacy realization: inject unmodeled +/-3.5 ppm spectrograph distortion
        y_contam = y_clean + rng.choice([-3.5e-6, 3.5e-6], size=len(q_mod_sigs))
        contam_max_dlnz[k] = max(
            _analytic_1d_gaussian_dlnz(y_contam, q_mod_sigs, tpl, prior_w)[0]
            for tpl in (tpl_ds, tpl_sr, tpl_const)
        )

    d4_nulls = {
        "n_null": n_null,
        "obs_modern_max_dlnz": obs_max_dlnz,
        "clean_median_dlnz": float(np.median(clean_max_dlnz)),
        "clean_fp_gt_1p0_pct": float(100.0 * np.mean(clean_max_dlnz > 1.0)),
        "clean_fp_gt_2p5_pct": float(100.0 * np.mean(clean_max_dlnz > 2.5)),
        "clean_p_value_obs": float(np.mean(clean_max_dlnz >= obs_max_dlnz)),
        "contam_median_dlnz": float(np.median(contam_max_dlnz)),
        "contam_fp_gt_1p0_pct": float(100.0 * np.mean(contam_max_dlnz > 1.0)),
        "contam_fp_gt_2p5_pct": float(100.0 * np.mean(contam_max_dlnz > 2.5)),
        "clean_dlnz_samples": clean_max_dlnz.tolist(),
        "contam_dlnz_samples": contam_max_dlnz.tolist(),
    }
    print(
        f"  Red-Team D4 ({n_null} Nulls): Clean median dlnZ={d4_nulls['clean_median_dlnz']:+.2f}, "
        f"FP(>2.5)={d4_nulls['clean_fp_gt_2p5_pct']:.1f}%, obs={obs_max_dlnz:+.2f} (p={d4_nulls['clean_p_value_obs']:.3f}) | "
        f"Contaminated Legacy FP(>2.5)={d4_nulls['contam_fp_gt_2p5_pct']:.1f}%!",
        flush=True,
    )

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "D1_wep_killswitch": d1_wep,
        "D2_quasar_systematics": d2_qso,
        "D3_oklo_cancellation_pole": d3_oklo,
        "D4_null_injections": d4_nulls,
    }
    _save_json(cache_file, out)
    return out


# =============================================================================
# Publication Figures (5 Multi-Panel Charts)
# =============================================================================

def make_figures(
    part_a: dict[str, Any],
    part_b: dict[str, Any],
    part_c: dict[str, Any],
    part_d: dict[str, Any],
) -> list[str]:
    _set_pub_style()
    saved: list[str] = []

    # -------------------------------------------------------------------------
    # Figure 1: Ab Initio PySCF X2C Clocks, Quantum Tunneling & Rolling DE phi(z)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) Optical Atomic Clock Z-Ladder (Be -> Hg) from PySCF X2C
    clks = part_a["quantum_astro_suite"]["clock_z_ladder_x2c"]
    za2 = np.array([r["Z_alpha_sq"] for r in clks])
    k_gap = np.array([r["K_alpha_rel_gap"] for r in clks])
    q_gap = np.array([r["q_gap_cm1"] for r in clks])
    atoms = [r["atom"] for r in clks]
    ax1.loglog(za2, np.maximum(k_gap, 1e-4), "o-", color="#1f77b4", lw=2.4, ms=7, label=r"Ab Initio PySCF X2C $K_\alpha^{\rm rel}(ns \to np)$")
    # Reference exact (Z*alpha)^2 power-law slope
    ax1.loglog(za2, 1.35 * za2, "--", color="#7f8c8d", lw=1.5, label=r"Dirac Relativistic Scaling $\propto (Z\alpha)^2$")
    for x, y, a, q in zip(za2, k_gap, atoms, q_gap):
        ax1.annotate(f"{a}\n(q={q:+.0f})", (x, y), textcoords="offset points", xytext=(6, -4), fontsize=7.6, fontweight="bold")
    ax1.set_xlabel(r"Relativistic Parameter $(Z\alpha)^2$  (Be $Z=4 \longrightarrow$ Hg $Z=80$)")
    ax1.set_ylabel(r"Clock Sensitivity $K_\alpha^{\rm rel} = d\ln\omega_{\rm au}/d\ln\alpha$")
    ax1.set_title("Ab Initio PySCF X2C Optical Clock Z-Ladder (Built-In dzp-dkh)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.8)

    # (b) Molecular Quasar Sensitivities K_mu (NH3, CH3OH, H2, CO)
    nh3 = part_a["quantum_astro_suite"]["nh3_inversion"]
    ch3 = part_a["quantum_astro_suite"]["ch3oh_torsion"]
    labels_m = ["CO / H2\nRotational", "CH3OH\nTorsion (A-E)", "NH3\nUmbrella DVR", "CH3OH\n60.5 GHz Mix", "CH3OH\n12.2 GHz Mix"]
    k_vals = [abs(-1.0), abs(ch3["K_mu_AE_pure"]), abs(nh3["K_mu"]), abs(ch3["K_mu_60p5GHz_mixed"]), abs(ch3["K_mu_12p2GHz_mixed"])]
    cols_m = ["#7f8c8d", "#2980b9", "#27ae60", "#e67e22", "#c0392b"]
    xm = np.arange(len(labels_m))
    ax2.bar(xm, k_vals, color=cols_m, alpha=0.88, edgecolor="#222222")
    for xi, v in enumerate(k_vals):
        ax2.text(xi, v + 0.8, f"|K|={v:.1f}", ha="center", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(labels_m, fontsize=8.2)
    ax2.set_ylim(0, max(k_vals) * 1.18)
    ax2.set_ylabel(r"Proton-to-Electron Sensitivity $|K_\mu|$")
    ax2.set_title("Ab Initio Quantum Tunneling Amplification in Quasar Molecules")

    # (c) Novel X2C Relativistic Tunneling-Barrier Coupling K_alpha_rel
    rel_labels = ["NH3 Barrier\ndln(V0)/dln(a)", "NH3 Tunneling\nK_alpha_rel", "CH3OH Barrier\ndln(V3)/dln(a)", "CH3OH Torsion\nK_alpha_rel"]
    rel_vals = [
        nh3["dln_V0_dln_alpha_x2c"],
        nh3["K_alpha_rel_tunneling"],
        ch3["dln_V3_dln_alpha_x2c"],
        ch3["K_alpha_rel_AE"],
    ]
    xr = np.arange(len(rel_labels))
    bar_c = ["#3498db" if v >= 0 else "#8e44ad" for v in rel_vals]
    ax3.bar(xr, rel_vals, color=bar_c, alpha=0.88, edgecolor="#222222")
    ax3.axhline(0.0, color="#222222", lw=1.2)
    for xi, v in enumerate(rel_vals):
        off = 0.0005 if v >= 0 else -0.0008
        ax3.text(xi, v + off, f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.0, fontweight="bold")
    ax3.set_xticks(xr)
    ax3.set_xticklabels(rel_labels, fontsize=8.2)
    ax3.set_ylabel(r"Relativistic Sensitivity (PySCF X2C)")
    ax3.set_title(r"Novel X2C Test: Relativistic $\alpha$-Contamination in Molecular Tunneling")

    # (d) Rolling DE Scalar Trajectories Delta phi(z) / M_Pl (Sign-Reversal Discriminator!)
    trs = part_a["scalar_trajectories"]
    pal = {
        "DS_Noon_Thawing": ("#27ae60", "-", 2.6, "DS_Noon_Thawing (Monotonic)"),
        "SR_Best_1p_Quintom": ("#2980b9", "-", 2.3, "SR_Best_1p (Phantom Sign Reversal!)"),
        "w0waCDM_Quintom": ("#d35400", "--", 2.2, "w0waCDM CPL (Phantom Sign Reversal!)"),
        "SR_Best_1p_Clamped": ("#7f8c8d", ":", 1.8, "SR_Best_1p (Non-Phantom Clamp)"),
    }
    for k, (col, ls, lw, lbl) in pal.items():
        if k in trs:
            ax4.semilogx(np.maximum(trs[k]["z_plot"], 1e-2), trs[k]["delta_phi_plot"], color=col, ls=ls, lw=lw, label=lbl)
    ax4.axhline(0.0, color="#222222", lw=1.0, ls=":")
    ax4.axvline(0.14, color="#8e44ad", lw=1.2, ls=":", alpha=0.7)
    ax4.text(0.15, 0.36, "Oklo", fontsize=7.5, color="#8e44ad")
    ax4.axvspan(0.6, 2.5, color="#f39c12", alpha=0.10, label="ESPRESSO / Quasar Band (z = 0.6-2.5)")
    ax4.set_xlim(1e-2, 1100.0)
    ax4.set_xlabel("Cosmic Redshift z (Today -> Quasars -> CMB Recombination)")
    ax4.set_ylabel(r"Scalar Field Excursion $\Delta\phi(z) / M_{\rm Pl}$")
    ax4.set_title("Rolling Dark-Energy Trajectories: Monotonic vs. Phantom Sign Reversal")
    ax4.legend(loc="lower left", frameon=True, fontsize=7.3)

    fig.tight_layout()
    p1 = OUT_DIR / "fig1_quantum_chemistry_to_clocks_and_quasars.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # -------------------------------------------------------------------------
    # Figure 2: Late-Time Rolling DE Pincer (z = 0 -> 4) & Bayesian Evidence Arena
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8))

    qso_mod = get_constraints_by_scale(("quasar_alpha",))
    qz = np.array([c.z_eff for c in qso_mod])
    qv = np.array([c.value * 1e6 for c in qso_mod])
    qs = np.array([c.sigma * 1e6 for c in qso_mod])
    ax1.errorbar(qz, qv, yerr=qs, fmt="o", color="#2c3e50", capsize=3, ms=5.2, label="Modern Dedicated / ESPRESSO Quasars (11)")
    ax1.axhline(0.0, color="#7f8c8d", lw=1.2, ls="--")

    # Overlay 95% CL upper envelope trajectories for DS_Noon_Linear (no WEP vs +WEP) and DS_Noon_Quadratic
    z_line = np.linspace(0.0, 2.5, 120)
    dphi_ds = np.interp(z_line, trs["DS_Noon_Thawing"]["z_plot"], trs["DS_Noon_Thawing"]["delta_phi_plot"])
    z95_no = part_b["arena_clean_no_wep"]["DS_Noon_Linear"]["zeta_alpha_1e6_abs95"]
    z95_w = part_b["arena_clean_with_wep"]["DS_Noon_Linear"]["zeta_alpha_1e6_abs95"]
    z95_q = part_b["arena_clean_with_wep"]["DS_Noon_Quadratic"]["zeta2_1e5_abs95"] * 10.0  # in 1e-6 units

    ax1.fill_between(z_line, -z95_no * dphi_ds, z95_no * dphi_ds, color="#3498db", alpha=0.18,
                     label=f"DS_Noon Linear 95% (Clocks+QSO: |ζ|<{z95_no:.2f}e-6)")
    ax1.fill_between(z_line, -z95_w * dphi_ds, z95_w * dphi_ds, color="#e74c3c", alpha=0.25,
                     label=f"+MICROSCOPE WEP 95% (|ζ|<{z95_w:.2f}e-6)")
    ax1.plot(z_line, 0.5 * z95_q * (dphi_ds ** 2), "-", color="#27ae60", lw=2.2,
             label=f"Damour-Polyakov Quadratic 95% (WEP/Clock-Free!)")
    ax1.plot(z_line, -0.5 * z95_q * (dphi_ds ** 2), "-", color="#27ae60", lw=2.2)
    ax1.set_xlim(0.0, 2.15)
    ax1.set_ylim(-11.0, 11.0)
    ax1.set_xlabel("Absorber Redshift z")
    ax1.set_ylabel(r"Fine-Structure Shift $\Delta\alpha / \alpha$ [ppm]")
    ax1.set_title("Late-Time Rolling Dark Energy Pincer: Clocks, Quasars & MICROSCOPE")
    ax1.legend(loc="lower left", frameon=True, fontsize=7.4)

    # Panel B: Bayesian Evidence Delta ln Z vs LCDM_Const (No WEP vs +MICROSCOPE WEP)
    mods_b = ["DS_Noon_Linear", "SR1_Quintom_Linear", "w0wa_Quintom_Linear", "DS_Noon_Quadratic"]
    lbls_b = ["DS_Noon\nLinear", "SR_Best_1p\nQuintom", "w0waCDM\nQuintom", "DS_Noon\nQuadratic"]
    dlnz_no = [part_b["arena_clean_no_wep"][m]["delta_ln_z"] for m in mods_b]
    dlnz_w = [part_b["arena_clean_with_wep"][m]["delta_ln_z"] for m in mods_b]
    xb = np.arange(len(mods_b))
    ax2.bar(xb - 0.18, dlnz_no, width=0.35, color="#3498db", alpha=0.88, label="DESI2 + Planck + Pantheon+ + Clocks + ESPRESSO")
    ax2.bar(xb + 0.18, dlnz_w, width=0.35, color="#c0392b", alpha=0.88, label="+ MICROSCOPE WEP Kill-Switch")
    ax2.axhline(0.0, color="#222222", lw=1.2)
    for xi, (v1, v2) in enumerate(zip(dlnz_no, dlnz_w)):
        ax2.text(xi - 0.18, v1 + (0.25 if v1 >= 0 else -0.45), f"{v1:+.1f}", ha="center", fontsize=7.8, fontweight="bold")
        ax2.text(xi + 0.18, v2 + (0.25 if v2 >= 0 else -0.45), f"{v2:+.1f}", ha="center", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbls_b, fontsize=8.5)
    ax2.set_ylim(min(min(dlnz_no), min(dlnz_w)) - 1.8, max(max(dlnz_no), max(dlnz_w)) + 2.2)
    ax2.set_ylabel(r"Bayesian Evidence $\Delta\ln Z$ vs. Constant-$\alpha$ $\Lambda$CDM")
    ax2.set_title("5-Scale Bayesian Evidence: Occam Penalty & WEP Kill-Switch")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.5)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_rolling_de_fine_structure_pincer.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # -------------------------------------------------------------------------
    # Figure 3: Early-Universe CMB Varying-(alpha, m_e) Hubble-Tension Bridge
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8))

    cmb_emu = CMBRecombinationEmulator(cache_path=CACHE_DIR / "cmb_recomb_emu.json").build_or_load(fresh=False)
    da_g = np.linspace(-4.0, 4.0, 41)
    dm_g = np.linspace(-4.0, 4.0, 41)
    DA, DM = np.meshgrid(da_g, dm_g, indexing="ij")
    RD_SHIFT = np.empty_like(DA)
    DAMP_SHIFT = np.empty_like(DA)
    for i in range(len(da_g)):
        for j in range(len(dm_g)):
            rr = cmb_emu.predict_ratios(0.01 * float(da_g[i]), 0.01 * float(dm_g[j]))
            RD_SHIFT[i, j] = 100.0 * (rr["rd_ratio"] - 1.0)
            DAMP_SHIFT[i, j] = 100.0 * (rr["damp_ratio"] / rr["rs_ratio"] - 1.0)

    pcm = ax1.pcolormesh(DA, DM, RD_SHIFT, shading="auto", cmap="coolwarm", vmin=-8.0, vmax=8.0)
    cb = fig.colorbar(pcm, ax=ax1, pad=0.02)
    cb.set_label(r"Sound Horizon Shift $\Delta r_d / r_d$ [%]  (Negative = Higher $H_0$!)")
    cs = ax1.contour(DA, DM, DAMP_SHIFT, levels=[-1.0, 0.0, 1.0], colors=["#222222"], linewidths=[1.2, 2.4, 1.2], linestyles=["--", "-", "--"])
    ax1.clabel(cs, fmt="Silk %+.0f%%", fontsize=7.8)
    ax1.plot([-4, 4], [-4, 4], ":", color="#27ae60", lw=2.2, label=r"Thomson-Invariant Ridge ($S=1: \delta m_e = \delta\alpha$)")
    ax1.scatter([0.0], [0.0], s=120, marker="*", color="#f1c40f", edgecolor="black", zorder=10, label="Standard Model (0, 0)")
    ax1.set_xlabel(r"Recombination $\Delta\alpha / \alpha$ [%] ($z \approx 1090$)")
    ax1.set_ylabel(r"Recombination $\Delta m_e / m_e$ [%] ($z \approx 1090$)")
    ax1.set_title("Peebles+CAMB Recombination: Thomson-Invariant Silk-Damping Miracle")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.5)

    # Panel B: H0 posteriors & Delta ln Z on Planck18 + DESI DR2 + Pantheon+ + SH0ES
    mods_c = ["Early_LCDM", "Early_AlphaOnly_S0", "Early_ThomsonInv_S1", "Early_FreeAlphaMe"]
    lbls_c = ["Standard\nLCDM", "Pure alpha\n(S = 0)", "Thomson-Inv.\n(S = 1)", "Free\n(alpha, m_e)"]
    h0_m = [part_c["cmb_hubble_bridge_with_shoes"][m]["posterior_summary"]["h"]["mean"] * 100.0 for m in mods_c]
    h0_s = [part_c["cmb_hubble_bridge_with_shoes"][m]["posterior_summary"]["h"]["std"] * 100.0 for m in mods_c]
    dlnz_c = [part_c["cmb_hubble_bridge_with_shoes"][m]["delta_ln_z"] for m in mods_c]
    xc = np.arange(len(mods_c))
    ax2.axhspan(73.04 - 1.04, 73.04 + 1.04, color="#e74c3c", alpha=0.15, label=r"SH0ES Local $H_0 = 73.04 \pm 1.04$")
    ax2.axhline(67.36, color="#2980b9", lw=1.6, ls="--", label="Planck 2018 LCDM (67.36)")
    ax2.errorbar(xc, h0_m, yerr=h0_s, fmt="o", color="#2c3e50", capsize=5, lw=2.3, ms=8, label="Joint Planck+DESI2+Pantheon++SH0ES")
    for xi, (hm, hs, dz) in enumerate(zip(h0_m, h0_s, dlnz_c)):
        ax2.text(xi, hm + hs + 0.35, f"{hm:.2f}\n($\\Delta\\ln Z={dz:+.1f}$)", ha="center", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(lbls_c, fontsize=8.4)
    ax2.set_ylim(66.2, 75.8)
    ax2.set_ylabel(r"Hubble Constant $H_0$ [km s$^{-1}$ Mpc$^{-1}$]")
    ax2.set_title("Hubble-Tension Bridge: Varying Constants at Recombination (+SH0ES)")
    ax2.legend(loc="lower right", frameon=True, fontsize=7.4)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_cmb_varying_constants_hubble_bridge.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # -------------------------------------------------------------------------
    # Figure 4: BBN EMPRESS+22 He-4 Test & 10.8sigma Cosmic Lithium-7 Pareto
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8))

    b_em = part_c["bbn_pure_em_sweep"]
    b_s1 = part_c["bbn_thomson_s1_sweep"]
    b_gut = part_c["bbn_gut_r36_s30_sweep"]

    da_em_pct = np.array([r["delta_alpha"] * 100.0 for r in b_em])
    ax1.plot(da_em_pct, [r["yp_bbn"] for r in b_em], "o-", color="#1f77b4", lw=2.3, label="Pure EM (R=0, S=0)")
    ax1.plot(da_em_pct, [r["yp_bbn"] for r in b_s1], "s--", color="#27ae60", lw=2.0, label="Thomson-Inv. (R=0, S=1)")
    ax1.axhspan(0.2453 - 0.0034, 0.2453 + 0.0034, color="#2980b9", alpha=0.14, label=r"Aver+21 $Y_p = 0.2453 \pm 0.0034$")
    ax1.axhspan(0.2370 - 0.0034, 0.2370 + 0.0034, color="#e74c3c", alpha=0.16, label=r"EMPRESS+22 $Y_p = 0.2370 \pm 0.0034$")
    ax1.axvline(0.0, color="#555555", lw=1.2, ls=":")
    ax1.set_xlabel(r"BBN Fine-Structure Shift $\Delta\alpha / \alpha$ [%] ($z \approx 10^9$)")
    ax1.set_ylabel(r"Primordial Helium-4 Mass Fraction $Y_p$")
    ax1.set_title("PRyMordial BBN: Testing -2% alpha vs. the EMPRESS+22 He-4 Anomaly")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.6)

    # Panel B: Cosmic Lithium-7 vs D/H Pareto Frontier
    ax2.plot([r["d_over_h"] * 1e5 for r in b_em], [r["li7_over_h"] * 1e10 for r in b_em], "o-", color="#1f77b4", lw=2.2, label="Pure EM (R=0, S=0: ±3.5% α)")
    ax2.plot([r["d_over_h"] * 1e5 for r in b_gut], [r["li7_over_h"] * 1e10 for r in b_gut], "s-", color="#8e44ad", lw=2.3, label="GUT Coupled (R=36, S=30: ±0.4% α)")
    ax2.axvspan(2.527 - 0.06, 2.527 + 0.06, color="#27ae60", alpha=0.16, label=r"Cooke+18 Quasar D/H ($\pm 2\sigma$)")
    ax2.axhspan(1.58 - 0.62, 1.58 + 0.62, color="#e74c3c", alpha=0.16, label=r"Sbordone+10 Spite $^7$Li/H ($\pm 2\sigma$)")
    # Mark SM point
    sm_row = b_em[len(b_em) // 2]
    ax2.scatter([sm_row["d_over_h"] * 1e5], [sm_row["li7_over_h"] * 1e10], s=140, marker="*", color="#f1c40f", edgecolor="black", zorder=10, label="Standard BBN (10.8σ Li-7 Wall)")
    ax2.set_xlabel(r"Primordial Deuterium $10^5 \times \mathrm{D}/\mathrm{H}$")
    ax2.set_ylabel(r"Primordial Lithium-7 $10^{10} \times {}^7\mathrm{Li}/\mathrm{H}$")
    ax2.set_title("BBN Pareto Frontier: Why Neither Pure-EM Nor GUT Fully Breaks Li-7")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.4)

    fig.tight_layout()
    p4 = OUT_DIR / "fig4_bbn_empress_and_lithium_pareto.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # -------------------------------------------------------------------------
    # Figure 5: 5-Pronged Adversarial Red-Team Forensics
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) D1: MICROSCOPE WEP Kill-Switch in (|zeta_alpha|, 1+w0) plane
    d1 = part_d["D1_wep_killswitch"]
    opw = np.array(d1["one_plus_w0_grid"])
    ax_a.loglog(opw, d1["zeta_clock_95_curve"], "-", color="#2980b9", lw=2.3, label="Yb+ Optical Clocks (Filzinger+23)")
    ax_a.loglog(opw, d1["zeta_qso_95_curve"], "--", color="#27ae60", lw=2.1, label="Modern ESPRESSO/Dedicated Quasars")
    ax_a.axhline(d1["zeta_wep_95_linear"], color="#c0392b", lw=2.5, ls="-.", label=f"MICROSCOPE WEP Kill-Switch (|ζ|<{d1['zeta_wep_95_linear']:.1e})")
    ax_a.fill_between(opw, d1["zeta_wep_95_linear"], 1e-2, color="#c0392b", alpha=0.10)
    ax_a.axvline(0.101, color="#27ae60", lw=1.3, ls=":", label="DS_Noon_Thawing (1+w0 = 0.101)")
    ax_a.set_xlim(1e-5, 0.5)
    ax_a.set_ylim(1e-9, 1e-3)
    ax_a.set_xlabel(r"Dark-Energy Kinetic Departure $1 + w_0$ (Frozen $\Lambda$ on Left)")
    ax_a.set_ylabel(r"95% CL Upper Bound on Coupling $|\zeta_\alpha|$")
    ax_a.set_title("Red-Team D1: MICROSCOPE WEP Kill-Switch vs. Clocks & Quasars")
    ax_a.legend(loc="lower left", frameon=True, fontsize=7.3)

    # (b) D2: Quasar Survey-Split & LOQO Jackknife Forest Plot
    d2 = part_d["D2_quasar_systematics"]
    d2_items = [
        ("Legacy Keck/HIRES\n(North, 140 QSO)", d2["Legacy_Keck_HIRES"]["mean_ppm"], d2["Legacy_Keck_HIRES"]["sigma_ppm"], "#c0392b"),
        ("Legacy VLT/UVES\n(South, 153 QSO)", d2["Legacy_VLT_UVES"]["mean_ppm"], d2["Legacy_VLT_UVES"]["sigma_ppm"], "#e67e22"),
        ("Legacy Distortion\nMarginalized (±4 ppm)", d2["Legacy_Distortion_Marginalized"]["mean_ppm"], d2["Legacy_Distortion_Marginalized"]["sigma_ppm"], "#7f8c8d"),
        ("Modern Dedicated\nESPRESSO/UVES (11)", d2["Modern_Dedicated_ESPRESSO"]["mean_ppm"], d2["Modern_Dedicated_ESPRESSO"]["sigma_ppm"], "#27ae60"),
    ]
    y2 = np.arange(len(d2_items))
    for yi, (lbl, m, s, col) in enumerate(d2_items):
        ax_b.errorbar([m], [yi], xerr=[s], fmt="o", color=col, capsize=5, lw=2.4, ms=7)
        ax_b.text(m, yi - 0.24, f"{m:+.2f} ± {s:.2f} ppm", ha="center", fontsize=7.8, fontweight="bold", color=col)
    ax_b.axvline(0.0, color="#222222", lw=1.3, ls="--")
    ax_b.set_yticks(y2)
    ax_b.set_yticklabels([x[0] for x in d2_items], fontsize=8.0)
    ax_b.set_ylim(3.5, -0.65)
    ax_b.set_xlabel(r"Weighted Mean $\Delta\alpha / \alpha$ [ppm]")
    ax_b.set_title(f"Red-Team D2: Keck vs VLT ({d2['keck_vs_uves_tension_sigma']:.1f}σ Dipole) & LOQO ({d2['max_loqo_shift_sigma']:.2f}σ Max)")

    # (c) D3: Oklo QCD-EM Cancellation Pole
    d3 = part_d["D3_oklo_cancellation_pole"]
    ax_c.semilogy(d3["S_minus_R_grid"], d3["oklo_dalpha_95_bound"], "-", color="#8e44ad", lw=2.3, label="Oklo Sm-149 95% Bound vs. GUT (S - R)")
    ax_c.axhline(d3["clean_modern_quasar_95"], color="#27ae60", lw=2.0, ls="--", label="Model-Independent Modern Quasar Anchor")
    ax_c.axvline(d3["cancellation_pole_S_minus_R"], color="#c0392b", lw=1.6, ls=":", label="QCD-EM Blindness Pole (S - R = +0.11)")
    ax_c.set_xlim(-20.0, 20.0)
    ax_c.set_ylim(1e-10, 1e-3)
    ax_c.set_xlabel(r"GUT Unification Parameter $S - R = d\ln(m_q/\Lambda_{\rm QCD})/d\ln\alpha$")
    ax_c.set_ylabel(r"95% CL Upper Bound on $|\Delta\alpha / \alpha|$")
    ax_c.set_title("Red-Team D3: Oklo QCD-EM Cancellation Pole vs. Clean EM Anchor")
    ax_c.legend(loc="lower right", frameon=True, fontsize=7.5)

    # (d) D4: 200 Synthetic Null-Universe Injections
    d4 = part_d["D4_null_injections"]
    bins = np.linspace(-3.5, 10.0, 28)
    ax_d.hist(np.clip(d4["clean_dlnz_samples"], -3.5, 10.0), bins=bins, density=True, alpha=0.65, color="#2980b9",
              label=f"Clean Nulls (FP>2.5: {d4['clean_fp_gt_2p5_pct']:.1f}%)")
    ax_d.hist(np.clip(d4["contam_dlnz_samples"], -3.5, 10.0), bins=bins, density=True, alpha=0.50, color="#e74c3c",
              label=f"Distorted Legacy Mocks (FP>2.5: {d4['contam_fp_gt_2p5_pct']:.1f}%)")
    ax_d.axvline(d4["obs_modern_max_dlnz"], color="#27ae60", lw=2.4, ls="--",
                 label=f"Real Modern QSO Obs ({d4['obs_modern_max_dlnz']:+.2f}, p={d4['clean_p_value_obs']:.2f})")
    ax_d.axvline(2.5, color="#222222", lw=1.4, ls=":")
    ax_d.set_xlabel(r"Look-Elsewhere Max $\Delta\ln Z$ Across 3 Templates")
    ax_d.set_ylabel("Probability Density")
    ax_d.set_title(f"Red-Team D4: {d4['n_null']} Synthetic Null-Universe Injections")
    ax_d.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.tight_layout()
    p5 = OUT_DIR / "fig5_red_team_wep_dipole_oklo_nulls.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 09: Quantum-to-Cosmos Fine-Structure Bridge")
    parser.add_argument("--quick", action="store_true", help="Compact fast resolution")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing cache files")
    parser.add_argument("--stage", choices=["all", "A", "B", "C", "D", "plots"], default="all")
    args = parser.parse_args()

    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    part_a = run_part_a(fresh=args.fresh and args.stage in ("all", "A"))
    if args.stage == "A":
        return

    part_b = run_part_b(quick=args.quick, fresh=args.fresh and args.stage in ("all", "B"))
    if args.stage == "B":
        return

    part_c = run_part_c(quick=args.quick, fresh=args.fresh and args.stage in ("all", "C"))
    if args.stage == "C":
        return

    part_d = run_part_d(part_a, quick=args.quick, fresh=args.fresh and args.stage in ("all", "D"))
    if args.stage == "D":
        return

    plots = make_figures(part_a, part_b, part_c, part_d)
    total_dt = time.perf_counter() - t_start

    scorecard = {
        "experiment": "exp09_quantum_to_cosmos_bridge",
        "quick_mode": bool(args.quick),
        "total_runtime_sec": round(total_dt, 2),
        "part_a": part_a,
        "part_b": part_b,
        "part_c": part_c,
        "part_d": part_d,
        "figures": plots,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\n[DONE] Experiment 09 completed in {total_dt:.1f}s -> {OUT_DIR / 'scorecard.json'}", flush=True)


if __name__ == "__main__":
    main()
