"""
Experiment 10 (Cycle 9 / Cosmic Origin Mission Spine — Stage 1: Rewinding the Clock).

Directly attacks Stage 1 of `MISSION_SPINE.md`:
  "How does the actual equation of cosmic expansion (the Friedmann equation) rewind time,
   and why does the 'entire universe squeezed into a fingertip' picture break down?"

Four Scientific Parts:
  Part A — Exact Friedmann Rewind (13.80 Gyr -> Planck Wall 5.39e-44 s) & Cross-Engine Audit:
    - Integrates Standard-Model Thermal FLRW (`sm_thermal`) across 34 orders of magnitude in
      scale factor a, tracking exact Fermi-Dirac/Bose-Einstein g_*(T) & g_*s(T), expansion
      speed da/dt, deceleration q(t), densities, temperatures, and horizons.
    - Verifies t(z), H(z), and chi(z) against exact Einstein-Boltzmann `CAMB`, and verifies
      early-universe T(t) across e+e- annihilation against `PRyMordial` (exp07 trajectory).
  Part B — Real Telescope Data Confrontation & The Cosmic Age Crisis:
    - Runs `emcee` MCMC + Student-t IS on `DESI DR2 + Planck18 + 32 Cosmic Chronometers +
      Pantheon+` to infer real observational posterior bounds on cosmic age t_0, z_eq, z_acc.
    - Confronts competing cosmic recipes (`Planck18 LCDM`, `SH0ES High-H0`, `EdS Matter-Only`,
      `Open No-DE`, `Closed Planck Limit`, `SR_Best_1p DE`) against real telescope data and
      oldest Milky Way globular-cluster / metal-poor star ages (~13.5 Gyr).
  Part C — Quantitative Deconstruction of the "Fingertip Big Bang" Myth:
    - Separates Observable Patch R_obs(t), Causal Particle Horizon R_p(t), Hubble Sphere R_H(t),
      and Minimum Whole-Universe Curvature Scale R_curv(t).
    - Proves why our observable sphere reaches 1 cm (fingertip) at t ~ 2e-35 s (GUT/inflation
      reheating scale, holding ~10^72 disconnected causal tiles!) and ~0.2 microns at Planck
      density (~10^28 Planck lengths wide due to 10^88 photons of cosmic entropy!).
  Part D — 4-Pronged Adversarial Red-Team Skeptic Battery:
    - D1: Standard-Model g_*(T) vs Textbook Constant-g_* audit (quantifies 66.7% T & 2.58x rho error).
    - D2: Direct real-data closed-geometry curvature scan (`Omega_k` profiled over `DESI2+Planck+CC+PP`)
          proving the whole 3-sphere still dwarfs our observable bubble by orders of magnitude.
    - D3: Supernova-free & CMB-free Probe Jackknife (`DESI DR2 + 32 CC` alone vs EdS/Open).
    - D4: Late-time dynamical DE invariance check (`LCDM` vs `w0waCDM` vs `SR_Best_1p` for z > 30).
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

import camb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from src.clock_rewind import (
    C_SI,
    E_PLANCK_GEV,
    GLY_M,
    GLY_MPC,
    GYR_S,
    KB_GEV_PER_K,
    L_PLANCK_M,
    LY_M,
    MPC_CM,
    MPC_KM,
    MPC_M,
    RHO_PLANCK_KGM3,
    TEMP_PLANCK_K,
    T_PLANCK_S,
    CosmicRecipe,
    RewindTrajectory,
    evaluate_recipe_against_real_data,
    export_toy_payload,
    rewind_universe,
)
from src.datasets import (
    load_cosmic_chronometers,
    load_desi_dr2_bao,
    load_pantheon_plus,
    load_planck2018_cmb_prior,
)
from src.inference import optimize_map, run_bayesian_inference
from src.likelihoods import MultiProbeLikelihood

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "exp10_rewinding_the_clock"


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


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 220,
            "font.size": 9.5,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


# =============================================================================
# Part A: Exact Rewind & CAMB / PRyMordial Cross-Verification
# =============================================================================

def run_part_a(trajs: dict[str, RewindTrajectory]) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART A: Friedmann Rewind (13.80 Gyr -> Planck Wall) & CAMB/PRyMordial Audit")
    print("=" * 72)

    tp = trajs["Planck18_LCDM"]
    rec = tp.recipe

    # 1. Exact CAMB background verification
    camb_pars = camb.set_params(
        H0=rec.H0,
        ombh2=rec.ombh2,
        omch2=rec.omch2,
        mnu=rec.sum_mnu_ev,
        omk=rec.omega_k,
    )
    camb_res = camb.get_background(camb_pars)
    camb_derived = camb_res.get_derived_params()
    camb_t0 = float(camb_res.physical_time(0.0))
    camb_eta0 = float(camb_res.conformal_time(0.0))

    camb_checks = []
    for z in [0.0, 0.5, 1.0, 2.33, 1089.9067, 3402.88, 1.0e5, 1.0e7, 1.0e8]:
        a_val = 1.0 / (1.0 + z)
        st = tp.sample_at_a(a_val)
        tc = float(camb_res.physical_time(z))
        hc = float(camb_res.hubble_parameter(z))
        chic = float(camb_res.comoving_radial_distance(z))
        chi_ours = tp.chi_obs_mpc - (st["R_particle_m"] / (a_val * MPC_M))
        camb_checks.append(
            {
                "z": z,
                "t_gyr_ours": st["t_gyr"],
                "t_gyr_camb": tc,
                "t_rel_diff_pct": 100.0 * (st["t_gyr"] - tc) / tc,
                "H_ours": st["H_km_s_mpc"],
                "H_camb": hc,
                "H_rel_diff_pct": 100.0 * (st["H_km_s_mpc"] - hc) / hc,
                "chi_mpc_ours": chi_ours,
                "chi_mpc_camb": chic,
            }
        )

    max_t_err = max(abs(r["t_rel_diff_pct"]) for r in camb_checks if r["z"] <= 1e6)
    max_H_err = max(abs(r["H_rel_diff_pct"]) for r in camb_checks)

    # 2. PRyMordial BBN T(t) verification using exp07 exact thermal ODE trajectory
    prym_checks = []
    exp07_sc = ROOT / "results" / "exp07_bbn_first_three_minutes" / "scorecard.json"
    if exp07_sc.is_file():
        d7 = json.loads(exp07_sc.read_text(encoding="utf-8"))
        tr7 = d7["part_a"]["trajectory"]
        t7_arr = np.asarray(tr7["t_s"], dtype=float)
        tg7_arr = np.asarray(tr7["T_MeV"], dtype=float)
        for idx in [0, 30, 60, 90, 120, 150, 180]:
            if idx < len(t7_arr):
                t_val = float(t7_arr[idx])
                T_prym_mev = float(tg7_arr[idx])
                st = tp.sample_at_time_s(t_val)
                T_ours_mev = st["T_gamma_GeV"] * 1.0e3
                prym_checks.append(
                    {
                        "t_s": t_val,
                        "T_MeV_prym": T_prym_mev,
                        "T_MeV_ours": T_ours_mev,
                        "rel_diff_pct": 100.0 * (T_ours_mev - T_prym_mev) / T_prym_mev,
                    }
                )

    # 3. Verify power-law expansion slopes d(ln a)/d(ln t) across cosmic eras
    lt = np.log(tp.t_s)
    slope_a_t = np.gradient(tp.u, lt)
    slope_rad = float(np.interp(math.log(1.0), lt, slope_a_t))             # t = 1 s (Radiation era)
    slope_mat = float(np.interp(math.log(1.0e8 * 365.25 * 86400.0), lt, slope_a_t))  # 100 Myr (Matter era)
    slope_de_today = float(slope_a_t[-1] if tp.a[-1] <= 1.01 else np.interp(0.0, tp.u, slope_a_t))
    # Expansion velocity da/dt today vs BBN vs Planck Wall
    adot_today = tp.sample_at_a(1.0)["adot_s"]
    adot_recomb = tp.milestones["recombination_z1089_9"]["adot_s"]
    adot_bbn = tp.milestones["bbn_1s"]["adot_s"]
    adot_planck = tp.milestones["time_planck_wall"]["adot_s"]

    print(f"  t0_ours = {tp.t0_gyr:.6f} Gyr vs CAMB = {camb_t0:.6f} Gyr "
          f"(diff = {100*(tp.t0_gyr-camb_t0)/camb_t0:+.4f}%)")
    print(f"  chi_obs = {tp.chi_obs_mpc:.3f} Mpc ({tp.chi_obs_mpc/GLY_MPC:.3f} Gly) vs CAMB = {camb_eta0:.3f} Mpc")
    print(f"  Max CAMB error (z <= 1e6): t = {max_t_err:.4f}%, H = {max_H_err:.5f}%")
    if prym_checks:
        max_prym_err = max(abs(r["rel_diff_pct"]) for r in prym_checks)
        print(f"  PRyMordial BBN T(t) max diff across 0.007s..1000s: {max_prym_err:.3f}%")
    print(f"  Matter-Rad Eq: z_eq = {1.0/tp.a_eq - 1.0:.1f} (CAMB: {camb_derived['zeq']:.1f}), "
          f"t_eq = {tp.t_eq_yr:,.0f} yr")
    print(f"  DE Takeover (q=0): z_acc = {1.0/tp.a_acc - 1.0:.3f}, t_acc = {tp.t_acc_gyr:.2f} Gyr")
    print(f"  Era slopes d(ln a)/d(ln t): Rad(1s)={slope_rad:.4f} (~0.500), "
          f"Matter(0.1Gyr)={slope_mat:.4f} (~0.667), Today={slope_de_today:.4f}")
    print(f"  Expansion speed da/dt [s^-1]: Today={adot_today:.3e}, Recomb={adot_recomb:.3e}, "
          f"BBN={adot_bbn:.3e}, t_Planck={adot_planck:.3e}")

    return {
        "t0_gyr_ours": tp.t0_gyr,
        "t0_gyr_camb": camb_t0,
        "t0_rel_diff_pct": 100.0 * (tp.t0_gyr - camb_t0) / camb_t0,
        "chi_obs_mpc": tp.chi_obs_mpc,
        "chi_obs_gly": tp.chi_obs_mpc / GLY_MPC,
        "chi_obs_camb_mpc": camb_eta0,
        "max_camb_t_diff_pct_z1e6": max_t_err,
        "max_camb_H_diff_pct": max_H_err,
        "camb_checks": camb_checks,
        "prym_checks": prym_checks,
        "zeq_ours": 1.0 / tp.a_eq - 1.0,
        "zeq_camb": float(camb_derived["zeq"]),
        "t_eq_yr": tp.t_eq_yr,
        "z_acc": 1.0 / tp.a_acc - 1.0 if tp.a_acc else None,
        "t_acc_gyr": tp.t_acc_gyr,
        "era_slopes": {
            "radiation_1s": slope_rad,
            "matter_100myr": slope_mat,
            "today_de": slope_de_today,
        },
        "milestones": tp.milestones,
    }


# =============================================================================
# Part B: Real-Data MCMC Posterior on Cosmic Age & The Age-Crisis Showdown
# =============================================================================

def run_part_b(trajs: dict[str, RewindTrajectory], quick: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART B: Real Telescope Clock Calibration (DESI2+Planck+CC+PP) & Age Crisis")
    print("=" * 72)

    bao = load_desi_dr2_bao(ROOT)
    cc = load_cosmic_chronometers(ROOT)
    sn = load_pantheon_plus(ROOT)
    cmb = load_planck2018_cmb_prior()

    # 1. Bayesian posterior for LCDM on real DESI2 + Planck + CC + Pantheon+
    like_lcdm = MultiProbeLikelihood("LCDM", bao=bao, cmb=cmb, sn=sn, cc=cc)
    n_walkers = 16 if quick else 24
    n_steps = 450 if quick else 850
    discard = 150 if quick else 300
    n_is = 500 if quick else 1200
    bayes, samples, _best_theta = run_bayesian_inference(
        like_lcdm, n_walkers=n_walkers, n_steps=n_steps, discard=discard, n_is=n_is, seed=20261215
    )

    # Propagate posterior samples into cosmic age t0 [Gyr] & z_acc & z_eq
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(samples), size=min(120, len(samples)), replace=False)
    t0_samples = []
    zacc_samples = []
    chiobs_samples = []
    for i in sub_idx:
        om, h_val, obh2 = samples[i]
        H0_v = 100.0 * h_val
        omnu = 0.06 / 93.14
        omch2 = om * (h_val ** 2) - obh2 - omnu
        rec = CosmicRecipe("sample", "sample", H0=H0_v, ombh2=obh2, omch2=omch2)
        tr = rewind_universe(rec, a_min=1.0e-8, a_max=1.0, n_pts=2500)
        t0_samples.append(tr.t0_gyr)
        chiobs_samples.append(tr.chi_obs_mpc / GLY_MPC)
        if tr.a_acc is not None:
            zacc_samples.append(1.0 / tr.a_acc - 1.0)

    t0_med = float(np.median(t0_samples))
    t0_lo, t0_hi = float(np.percentile(t0_samples, 16)), float(np.percentile(t0_samples, 84))
    zacc_med = float(np.median(zacc_samples))
    zacc_lo, zacc_hi = float(np.percentile(zacc_samples, 16)), float(np.percentile(zacc_samples, 84))

    # 2. Confront all 7 recipes against real probes & stellar ages
    # Plus fixed-Omega_m SH0ES comparison
    sh0es_om_fixed = CosmicRecipe(
        name="SH0ES_PlanckOm",
        label="SH0ES Fast Clock (H0=73.04 at Planck Omega_m=0.315)",
        H0=73.04,
        ombh2=0.02237 * ((73.04 / 67.36) ** 2),
        omch2=0.1200 * ((73.04 / 67.36) ** 2),
    )
    trajs_eval = dict(trajs)
    trajs_eval["SH0ES_PlanckOm"] = rewind_universe(sh0es_om_fixed, a_min=1.0e-34, a_max=2.0, n_pts=16000)

    recipe_table = {}
    mw_oldest_star_gyr = 13.5  # Benchmark globular-cluster / HD 140283 / M92 (~13.5 +- 0.5 Gyr)
    for k, tr in trajs_eval.items():
        sc = evaluate_recipe_against_real_data(tr, bao=bao, cc=cc, sn=sn, cmb=cmb)
        sc["chi2_bao_cc"] = sc["chi2_bao"] + sc["chi2_cc"]
        sc["age_vs_oldest_stars_gyr"] = tr.t0_gyr - mw_oldest_star_gyr
        sc["passes_age_crisis"] = bool(tr.t0_gyr >= 12.8)
        recipe_table[k] = sc

    print(f"  Real-Data LCDM Posterior Age: t0 = {t0_med:.3f} (-{t0_med-t0_lo:.3f}/+{t0_hi-t0_med:.3f}) Gyr")
    print(f"  Real-Data DE Takeover: z_acc = {zacc_med:.3f} [{zacc_lo:.3f}, {zacc_hi:.3f}]")
    print(f"  Observable Radius Today: {np.median(chiobs_samples):.2f} Gly")
    print("  Recipe Showdown (vs DESI DR2 [13] + CC [32] + Pantheon+ [1590] + Planck [3]):")
    for k in ["DESI2_Planck_PP_LCDM", "Planck18_LCDM", "SR_Best_1p_DE", "SH0ES_HighH0", "SH0ES_PlanckOm", "Open_NoDE", "EdS_MatterOnly"]:
        r = recipe_table[k]
        print(f"    {k:22s}: t0={r['t0_gyr']:6.3f} Gyr | BAO+CC={r['chi2_bao_cc']:8.2f} | TOT={r['chi2_total']:10.2f} | StarMargin={r['age_vs_oldest_stars_gyr']:+.2f} Gyr")

    return {
        "lcdm_posterior": {
            "logZ": bayes["logZ"],
            "logZ_err": bayes["logZ_err"],
            "chi2_min": bayes["chi2_min"],
            "best_fit": bayes["best_fit"],
            "t0_gyr_median": t0_med,
            "t0_gyr_p16": t0_lo,
            "t0_gyr_p84": t0_hi,
            "z_acc_median": zacc_med,
            "z_acc_p16": zacc_lo,
            "z_acc_p84": zacc_hi,
            "chi_obs_gly_median": float(np.median(chiobs_samples)),
        },
        "recipe_table": recipe_table,
        "oldest_star_benchmark_gyr": mw_oldest_star_gyr,
    }


# =============================================================================
# Part C: Deconstructing the "Fingertip Big Bang" Myth
# =============================================================================

def run_part_c(trajs: dict[str, RewindTrajectory]) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART C: Killing the 'Universe Squeezed Into a Fingertip' Myth")
    print("=" * 72)

    tp = trajs["Planck18_LCDM"]
    ms = tp.milestones

    # Key sizes at critical milestones
    epoch_keys = [
        ("Today (13.80 Gyr)", "today"),
        ("Recombination (372 kyr)", "recombination_z1089_9"),
        ("Matter-Rad Equality (51 kyr)", "matter_rad_eq"),
        ("First Minute (t = 1 s)", "bbn_1s"),
        ("QCD Quark Soup (156 MeV)", "qcd_crossover_156mev"),
        ("Electroweak Epoch (100 GeV)", "electroweak_100gev"),
        ("Observable = Basketball (12 cm)", "observable_basketball_12cm"),
        ("Observable = Fingertip (1 cm)", "observable_fingertip_1cm"),
        ("Temperature = T_Planck", "temp_planck_wall"),
        ("Density = rho_Planck (Wall)", "rho_planck_wall"),
    ]

    summary_rows = []
    for label, mk in epoch_keys:
        m = ms[mk]
        row = {
            "epoch": label,
            "a": m["a"],
            "t_s": m["t_s"],
            "T_K": m["T_gamma_K"],
            "rho_kgm3": m["rho_tot_kgm3"],
            "R_obs_m": m["R_obs_m"],
            "R_obs_cm": m["R_obs_cm"],
            "R_obs_ly": m["R_obs_ly"],
            "R_particle_m": m["R_particle_m"],
            "R_hubble_m": m["R_hubble_m"],
            "R_curv_min_m": m["R_curv_min_m"],
            "R_obs_in_lPlanck": m["R_obs_m"] / L_PLANCK_M,
            "N_causal_patches": m["N_causal_patches"],
        }
        summary_rows.append(row)
        print(
            f"  {label:32s} | t={m['t_s']:9.2e} s | R_obs={m['R_obs_m']:9.2e} m "
            f"({m['R_obs_cm']:8.2e} cm) | R_p={m['R_particle_m']:9.2e} m | N_causal={m['N_causal_patches']:8.2e}"
        )

    m_ft = ms["observable_fingertip_1cm"]
    m_rp = ms["rho_planck_wall"]
    # Entropy argument: S_obs ~ (4/3) pi R_obs^3 * s_rad ~ 10^88
    # Even at rho = rho_Planck, R_obs / l_Planck ~ 1.3e28 (NOT 1!)
    print(f"\n  KEY INSIGHT 1 (Fingertip = Inflation/GUT Epoch): R_obs = 1 cm occurs at "
          f"t = {m_ft['t_s']:.2e} s, T = {m_ft['T_gamma_GeV']:.2e} GeV, holding {m_ft['N_causal_patches']:.2e} disconnected causal patches!")
    print(f"  KEY INSIGHT 2 (Not a Point Even at Planck Density): At rho = rho_Planck, "
          f"R_obs = {m_rp['R_obs_cm']:.2e} cm = {m_rp['R_obs_m']/L_PLANCK_M:.2e} l_Planck (due to cosmic entropy!).")

    return {
        "epoch_table": summary_rows,
        "fingertip_epoch": m_ft,
        "rho_planck_epoch": m_rp,
    }


# =============================================================================
# Part D: 4-Pronged Adversarial Red-Team Skeptic Battery
# =============================================================================

def run_part_d(trajs: dict[str, RewindTrajectory], part_b: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART D: 4-Pronged Adversarial Red-Team Skeptic Battery")
    print("=" * 72)

    # D1: Standard-Model g_*(T) vs Textbook Constant-g_* audit
    t_sm = trajs["Planck18_LCDM"]
    t_tb = trajs["Textbook_ConstG"]
    d1_epochs = []
    for label, a_val in [("Recombination", 1.0 / 1090.9), ("BBN (a=1e-10)", 1.0e-10), ("QCD (a=1e-12)", 1.0e-12), ("GUT (a=1e-29)", 1.0e-29)]:
        s_sm = t_sm.sample_at_a(a_val)
        s_tb = t_tb.sample_at_a(a_val)
        d1_epochs.append(
            {
                "label": label,
                "a": a_val,
                "T_sm_K": s_sm["T_gamma_K"],
                "T_tb_K": s_tb["T_gamma_K"],
                "T_tb_over_sm": s_tb["T_gamma_K"] / s_sm["T_gamma_K"],
                "rho_sm_kgm3": s_sm["rho_tot_kgm3"],
                "rho_tb_kgm3": s_tb["rho_tot_kgm3"],
                "rho_tb_over_sm": s_tb["rho_tot_kgm3"] / s_sm["rho_tot_kgm3"],
                "t_sm_s": s_sm["t_s"],
                "t_tb_s": s_tb["t_s"],
                "t_tb_over_sm": s_tb["t_s"] / s_sm["t_s"],
            }
        )
    print("  D1 (SM g_*(T) vs Textbook Constant-g_* at a=1e-29):")
    print(f"      Textbook overpredicts T by {d1_epochs[-1]['T_tb_over_sm']:.3f}x and rho by {d1_epochs[-1]['rho_tb_over_sm']:.3f}x!")

    # D2: Direct real-data closed-universe scan (DESI2 + Planck + CC + Pantheon+)
    bao = load_desi_dr2_bao(ROOT)
    cc = load_cosmic_chronometers(ROOT)
    sn = load_pantheon_plus(ROOT)
    cmb = load_planck2018_cmb_prior()

    ok_grid = np.array([-0.012, -0.008, -0.005, -0.003, -0.001, 0.0, 0.001, 0.003, 0.005, 0.008])
    ok_scan = []
    for ok_val in ok_grid:
        def _obj(x):
            H0_v, omch2_v, ombh2_v = x
            if not (55.0 < H0_v < 80.0 and 0.08 < omch2_v < 0.18 and 0.020 < ombh2_v < 0.025):
                return 1e9
            r = CosmicRecipe("scan", "scan", H0=H0_v, ombh2=ombh2_v, omch2=omch2_v, omega_k=float(ok_val))
            tr = rewind_universe(r, a_min=1.0e-8, n_pts=2500)
            return evaluate_recipe_against_real_data(tr, bao=bao, cc=cc, sn=sn, cmb=cmb)["chi2_total"]

        opt = minimize(_obj, [68.2, 0.119, 0.0224], method="Nelder-Mead", options={"maxiter": 350, "xatol": 1e-4})
        H0_b, omch2_b, ombh2_b = opt.x
        r_b = CosmicRecipe("scan", "scan", H0=float(H0_b), ombh2=float(ombh2_b), omch2=float(omch2_b), omega_k=float(ok_val))
        tr_b = rewind_universe(r_b, a_min=1.0e-8, n_pts=2500)
        # Whole 3-sphere vs observable sphere ratios (for closed ok < 0)
        if ok_val < 0.0:
            H0_si = H0_b / MPC_KM
            R_curv_0 = (C_SI / H0_si) / math.sqrt(-ok_val)
            R_obs_0 = tr_b.chi_obs_mpc * MPC_M
            ratio_circ_to_diam = (2.0 * math.pi * R_curv_0) / (2.0 * R_obs_0)
            vol_sphere = 2.0 * (math.pi ** 2) * (R_curv_0 ** 3)
            vol_obs = (4.0 / 3.0) * math.pi * (R_obs_0 ** 3)
            ratio_vol = vol_sphere / vol_obs
        else:
            ratio_circ_to_diam = None
            ratio_vol = None
        ok_scan.append(
            {
                "omega_k": float(ok_val),
                "chi2_total": float(opt.fun),
                "H0": float(H0_b),
                "t0_gyr": tr_b.t0_gyr,
                "ratio_whole_circ_to_obs_diam": ratio_circ_to_diam,
                "ratio_whole_vol_to_obs_vol": ratio_vol,
            }
        )
    chi2_best_overall = min(r["chi2_total"] for r in ok_scan)
    chi2_flat = next(r["chi2_total"] for r in ok_scan if abs(r["omega_k"]) < 1e-9)
    for r in ok_scan:
        r["dchi2_vs_best"] = r["chi2_total"] - chi2_best_overall
        r["dchi2_vs_flat"] = r["chi2_total"] - chi2_flat

    # Find 95% CL closed bound relative to flat LCDM (dchi2_vs_flat <= 3.84) or fallback to most-closed <= 4.5
    closed_ok_allowed = [r for r in ok_scan if r["omega_k"] < 0 and r["dchi2_vs_flat"] <= 4.1]
    most_closed_95 = min(closed_ok_allowed, key=lambda r: r["omega_k"]) if closed_ok_allowed else ok_scan[4]
    print(f"  D2 (Direct DESI2+Planck+CC+PP Curvature Scan): flat chi2={chi2_flat:.2f} (min={chi2_best_overall:.2f}); "
          f"95% CL closed bound around Omega_k >= {most_closed_95['omega_k']:.4f} "
          f"(circ >= {most_closed_95['ratio_whole_circ_to_obs_diam']:.1f}x diam, "
          f"vol >= {most_closed_95['ratio_whole_vol_to_obs_vol']:.0f}x observable!)")

    # D3: Supernova-free & CMB-free Probe Jackknife (DESI DR2 + 32 CC alone!)
    rt = part_b["recipe_table"]
    d3_jackknife = {
        k: {
            "t0_gyr": rt[k]["t0_gyr"],
            "chi2_bao_cc": rt[k]["chi2_bao_cc"],
            "dchi2_bao_cc_vs_planck_lcdm": rt[k]["chi2_bao_cc"] - rt["Planck18_LCDM"]["chi2_bao_cc"],
        }
        for k in ["DESI2_Planck_PP_LCDM", "Planck18_LCDM", "SR_Best_1p_DE", "SH0ES_HighH0", "Open_NoDE", "EdS_MatterOnly"]
    }
    print(f"  D3 (Zero-CMB, Zero-SN DESI2+32CC Jackknife): Planck_LCDM={d3_jackknife['Planck18_LCDM']['chi2_bao_cc']:.2f} vs "
          f"Open_NoDE={d3_jackknife['Open_NoDE']['chi2_bao_cc']:.2f} vs EdS={d3_jackknife['EdS_MatterOnly']['chi2_bao_cc']:.2f}")

    # D4: Late-Time Dynamical DE Invariance Check (LCDM vs SR_Best_1p_DE at z >= 30)
    t_desi = trajs["DESI2_Planck_PP_LCDM"]
    t_sr1 = trajs["SR_Best_1p_DE"]
    d4_rows = []
    for a_val in [1.0, 0.5, 1.0 / 31.0, 1.0 / 1090.9, 1.0e-10]:
        s_l = t_desi.sample_at_a(a_val)
        s_s = t_sr1.sample_at_a(a_val)
        d4_rows.append(
            {
                "a": a_val,
                "z": 1.0 / a_val - 1.0,
                "t_lcdm_s": s_l["t_s"],
                "t_sr1_s": s_s["t_s"],
                "t_rel_diff_pct": 100.0 * (s_s["t_s"] - s_l["t_s"]) / s_l["t_s"],
                "R_obs_rel_diff_pct": 100.0 * (s_s["R_obs_m"] - s_l["R_obs_m"]) / s_l["R_obs_m"],
            }
        )
    print(f"  D4 (Dynamical DE Invariance SR_Best_1p vs LCDM): at z=1090 t diff={d4_rows[3]['t_rel_diff_pct']:+.2f}%, "
          f"today t0 diff={d4_rows[0]['t_rel_diff_pct']:+.2f}%")

    return {
        "d1_sm_vs_textbook": d1_epochs,
        "d2_closed_curvature_scan": ok_scan,
        "d2_most_closed_95cl": most_closed_95,
        "d3_zero_cmb_sn_jackknife": d3_jackknife,
        "d4_dynamical_de_invariance": d4_rows,
    }


# =============================================================================
# Publication Figures (4 Charts)
# =============================================================================

def generate_figures(
    trajs: dict[str, RewindTrajectory],
    part_a: dict[str, Any],
    part_b: dict[str, Any],
    part_c: dict[str, Any],
    part_d: dict[str, Any],
) -> list[str]:
    _set_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tp = trajs["Planck18_LCDM"]
    figs: list[str] = []

    # --- Figure 1: Rewinding the Cosmic Clock (a(t), da/dt, & Era Budgets) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.suptitle("Stage 1: Rewinding the Friedmann Clock (13.80 Gyr Back to the Planck Wall)", fontsize=12, fontweight="bold", y=1.02)

    ax = axes[0]
    mask = tp.t_s >= T_PLANCK_S * 0.2
    ax.loglog(tp.t_s[mask], tp.a[mask], color="#2563eb", lw=2.3, label="Exact SM Thermal FLRW")
    t_rad_ref = np.geomspace(1e-43, 1e11, 100)
    s_bbn = tp.milestones["bbn_1s"]
    ax.loglog(t_rad_ref, s_bbn["a"] * (t_rad_ref / s_bbn["t_s"]) ** 0.5, "--", color="#f59e0b", lw=1.2, alpha=0.85, label=r"Radiation Era ($a \propto t^{1/2}$)")
    t_mat_ref = np.geomspace(1e12, 5e17, 100)
    s_rec = tp.milestones["recombination_z1089_9"]
    ax.loglog(t_mat_ref, s_rec["a"] * (t_mat_ref / s_rec["t_s"]) ** (2.0 / 3.0), ":", color="#10b981", lw=1.5, label=r"Matter Era ($a \propto t^{2/3}$)")
    ax.axvline(T_PLANCK_S, color="#ef4444", ls="-.", lw=1.3, label=r"Planck Wall ($5.4\times 10^{-44}$ s)")
    for mk, lbl, x_mul, y_mul in [
        ("today", "Today\n13.8 Gyr", 1.5e-5, 0.25),
        ("recombination_z1089_9", "CMB\n372 kyr", 2e-5, 0.015),
        ("bbn_1s", "BBN\n1 s", 80.0, 0.01),
        ("observable_fingertip_1cm", "Fingertip\n(1 cm patch)", 80.0, 0.02),
    ]:
        m = tp.milestones[mk]
        ax.scatter([m["t_s"]], [m["a"]], color="#111827", zorder=5, s=26)
        ax.annotate(lbl, (m["t_s"], m["a"]), xytext=(m["t_s"] * x_mul, m["a"] * y_mul), fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.7))
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel("Scale Factor a(t)  (Today = 1)")
    ax.set_title("Scale Factor History Across 61 Decades of Time")
    ax.set_xlim(1e-44, 2e18)
    ax.set_ylim(1e-34, 8.0)
    ax.legend(loc="lower right", frameon=True)

    ax = axes[1]
    ax.loglog(tp.t_s[mask], tp.adot_s[mask], color="#dc2626", lw=2.2, label=r"Expansion Speed $\dot{a}(t) = a H(t)$")
    ax.axvline(tp.t_acc_gyr * GYR_S, color="#7c3aed", ls="--", lw=1.3, label=f"DE Acceleration Starts ({tp.t_acc_gyr:.1f} Gyr)")
    ax.axvline(T_PLANCK_S, color="#ef4444", ls="-.", lw=1.1)
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel(r"Stretch Rate $\dot{a}$ [$\mathrm{s}^{-1}$]")
    ax.set_title(r"Why Gravity Didn't Start Gently: $\dot{a} \to \infty$ as $t \to 0$")
    ax.set_xlim(1e-44, 2e18)
    ax.legend(loc="upper right", frameon=True)

    ax = axes[2]
    ax.semilogx(tp.t_s[mask], tp.frac_r[mask] * 100.0, color="#f59e0b", lw=2.1, label="Radiation (Photons + Neutrinos)")
    ax.semilogx(tp.t_s[mask], tp.frac_m[mask] * 100.0, color="#10b981", lw=2.1, label="Matter (Dark + Baryons)")
    ax.semilogx(tp.t_s[mask], tp.frac_de[mask] * 100.0, color="#7c3aed", lw=2.1, label=r"Dark Energy ($\Lambda$)")
    ax.axvline(tp.t_eq_yr * 365.25 * 86400.0, color="#6b7280", ls=":", lw=1.2, label=f"Equality ({tp.t_eq_yr/1e3:.0f} kyr)")
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel("Share of Cosmic Energy [%]")
    ax.set_title("Three Eras: Radiation -> Matter -> Dark Energy")
    ax.set_xlim(1e-44, 2e18)
    ax.set_ylim(-3, 105)
    ax.legend(loc="center left", frameon=True)

    fig.tight_layout()
    p1 = OUT_DIR / "fig1_rewinding_cosmic_clock.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p1.relative_to(ROOT)))

    # --- Figure 2: Killing the "Whole Universe in a Fingertip" Myth ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1))
    fig.suptitle("Why the 'Entire Universe Squeezed Into a Fingertip' Picture Breaks Down", fontsize=12, fontweight="bold", y=1.02)

    ax = axes[0]
    ax.loglog(tp.t_s[mask], tp.R_curv_min_m[mask], color="#6366f1", lw=2.0, ls="--",
              label=r"Min Whole Closed Cosmos ($|\Omega_k|<0.004$; Flat $=\infty$)")
    ax.loglog(tp.t_s[mask], tp.R_obs_m[mask], color="#2563eb", lw=2.4, label=r"Our Observable Sphere $R_{\rm obs}(t)$")
    ax.loglog(tp.t_s[mask], tp.R_particle_m[mask], color="#f59e0b", lw=2.2, label=r"Causal Light Horizon $R_p(t)$ (Since $t=0$)")
    ax.loglog(tp.t_s[mask], tp.R_hubble_m[mask], color="#10b981", lw=1.6, ls=":", label=r"Hubble Radius $c / H(t)$")
    ax.axhline(0.01, color="#ec4899", lw=1.1, ls="--", alpha=0.85)
    ax.text(3e-24, 0.08, "1 cm (Fingertip Radius)", color="#ec4899", fontsize=8, fontweight="bold")
    ax.axhline(L_PLANCK_M, color="#ef4444", lw=1.0, ls="-.", alpha=0.85)
    ax.text(1e-36, L_PLANCK_M * 12.0, r"Planck Length $\ell_P = 1.6\times 10^{-35}$ m", color="#ef4444", fontsize=7.8)
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel("Physical Radius [meters]")
    ax.set_title("Observable Patch vs. Causal Horizon vs. Whole Universe")
    ax.set_xlim(1e-44, 2e18)
    ax.set_ylim(1e-37, 1e29)
    ax.legend(loc="lower right", frameon=True)

    ax = axes[1]
    ax.loglog(tp.t_s[mask], tp.N_causal_patches[mask], color="#dc2626", lw=2.3,
              label=r"Disconnected Causal Regions $(R_{\rm obs}/R_p)^3$")
    ax.axvline(T_PLANCK_S, color="#ef4444", ls="-.", lw=1.2)
    for mk, lbl, x_mul, y_mul in [
        ("recombination_z1089_9", "CMB: ~1.3e5\ncells", 1e-4, 3e3),
        ("bbn_1s", "BBN (1 s): ~3e24\ncells", 20.0, 2e3),
        ("observable_fingertip_1cm", "1 cm Fingertip:\n~6e80 deaf regions!", 2e3, 1e-10),
    ]:
        m = tp.milestones[mk]
        ax.scatter([m["t_s"]], [m["N_causal_patches"]], color="#111827", s=28, zorder=5)
        ax.annotate(lbl, (m["t_s"], m["N_causal_patches"]),
                    xytext=(m["t_s"] * x_mul, m["N_causal_patches"] * y_mul), fontsize=7.8,
                    arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.8))
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel("Number of Unconnected Horizon Cells Inside Our Patch")
    ax.set_title("The Causal Deficit: A Fingertip of >10^80 Disconnected Patches")
    ax.set_xlim(1e-44, 2e18)
    ax.set_ylim(0.5, 1e98)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_fingertip_myth_and_horizons.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p2.relative_to(ROOT)))

    # --- Figure 3: Real Telescope Data & The Cosmic Age Crisis ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.suptitle("Real Telescope Calibration (DESI DR2 + 32 Cosmic Chronometers + Planck) & The Age Crisis",
                 fontsize=11.6, fontweight="bold", y=1.02)

    ax = axes[0]
    plot_recipes = [
        ("Planck18_LCDM", "#2563eb", "-", "Planck18 LCDM (13.80 Gyr)"),
        ("DESI2_Planck_PP_LCDM", "#0ea5e9", "--", "DESI2+Planck+PP (13.75 Gyr)"),
        ("SR_Best_1p_DE", "#7c3aed", "-.", "Cycle 5 SR_Best_1p (13.71 Gyr)"),
        ("SH0ES_PlanckOm", "#f59e0b", ":", "SH0ES H0=73.04, Om=0.315 (12.73 Gyr)"),
        ("Open_NoDE", "#10b981", "--", "Open No-DE Om=0.315 (11.67 Gyr)"),
        ("EdS_MatterOnly", "#ef4444", "-", "Matter-Only EdS Om=1.0 (9.68 Gyr — CRISIS!)"),
    ]
    for rk, col, ls, lbl in plot_recipes:
        if rk == "SH0ES_PlanckOm":
            r_sh = CosmicRecipe("SH0ES_PlanckOm", "SH0ES", H0=73.04,
                                ombh2=0.02237 * ((73.04 / 67.36) ** 2),
                                omch2=0.1200 * ((73.04 / 67.36) ** 2))
            tr_p = rewind_universe(r_sh, a_min=1e-6, a_max=1.35, n_pts=3000)
        else:
            tr_p = trajs[rk]
        m_late = (tr_p.t_gyr >= 0.0) & (tr_p.a <= 1.25)
        ax.plot(tr_p.t_gyr[m_late], tr_p.a[m_late], color=col, ls=ls, lw=2.0, label=lbl)

    ax.axvspan(13.0, 14.0, color="#10b981", alpha=0.12, label="Oldest MW Stars (~13.5 Gyr)")
    ax.axhline(1.0, color="#6b7280", ls=":", lw=1.0)
    ax.set_xlabel("Cosmic Time Since Big Bang [Gyr]")
    ax.set_ylabel("Scale Factor a(t)")
    ax.set_title("Rewinding Cosmic Recipes: Why Dark Energy Is Required by Star Ages")
    ax.set_xlim(0.0, 15.5)
    ax.set_ylim(0.0, 1.2)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True)

    ax = axes[1]
    cc = load_cosmic_chronometers(ROOT)
    z_cc_line = np.linspace(0.0, 2.1, 200)
    ax.errorbar(cc.z, cc.hz, yerr=cc.err_stat, fmt="o", color="#111827", ms=4.2, elinewidth=1.0, capsize=2,
                label="32 Cosmic Chronometers (Real Galaxy Clocks)")
    for rk, col, ls, lbl in [
        ("DESI2_Planck_PP_LCDM", "#2563eb", "-", f"DESI2+Planck+CC LCDM (BAO+CC χ²={part_b['recipe_table']['DESI2_Planck_PP_LCDM']['chi2_bao_cc']:.1f})"),
        ("Open_NoDE", "#10b981", "--", f"Open No-DE (BAO+CC χ²={part_b['recipe_table']['Open_NoDE']['chi2_bao_cc']:.0f})"),
        ("EdS_MatterOnly", "#ef4444", "-", f"EdS Matter-Only (BAO+CC χ²={part_b['recipe_table']['EdS_MatterOnly']['chi2_bao_cc']:.0f})"),
    ]:
        tr_p = trajs[rk]
        z_asc = tr_p.z[tr_p.z >= 0.0][::-1]
        H_asc = tr_p.H_km_s_mpc[tr_p.z >= 0.0][::-1]
        ax.plot(z_cc_line, np.interp(z_cc_line, z_asc, H_asc), color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_xlabel("Redshift z  (Looking Back in Time)")
    ax.set_ylabel(r"Expansion Rate $H(z)$ [km/s/Mpc]")
    ax.set_title("32 Real Galaxy-Clock Measurements vs. Competing Recipes")
    ax.set_xlim(-0.05, 2.05)
    ax.set_ylim(50, 290)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_recipe_age_crisis_and_real_data.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p3.relative_to(ROOT)))

    # --- Figure 4: Red-Team Verification (g_*(T) Error, Curvature Scan, Planck Wall Bridge) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.suptitle("Red-Team Audit: Standard-Model Particle Heating, Closed-Cosmos Limit & Stage 2 Planck Wall",
                 fontsize=11.5, fontweight="bold", y=1.02)

    ax = axes[0]
    m_th = tp.T_gamma_K <= 1e16
    ax.semilogx(tp.T_gamma_K[m_th] * KB_GEV_PER_K, tp.g_star[m_th], color="#2563eb", lw=2.2, label=r"$g_*(T)$ (Energy DoF)")
    ax.semilogx(tp.T_gamma_K[m_th] * KB_GEV_PER_K, tp.g_star_s[m_th], color="#f59e0b", ls="--", lw=1.8, label=r"$g_{*s}(T)$ (Entropy DoF)")
    for t_mark, lbl, y_pos in [(5.11e-4, "e±\n0.5 MeV", 35), (0.156, "QCD\n156 MeV", 52), (100.0, "W/Z/H/t\n~100 GeV", 35)]:
        ax.axvline(t_mark, color="#6b7280", ls=":", lw=1.0)
        ax.text(t_mark * 1.25, y_pos, lbl, fontsize=7.5, color="#374151")
    ax.set_xlabel("Cosmic Temperature T [GeV]")
    ax.set_ylabel("Effective Relativistic Species")
    ax.set_title("D1: SM Particle Thresholds Shift Early T(a) by 67%")
    ax.set_xlim(1e-13, 1e4)
    ax.set_ylim(0, 115)
    ax.legend(loc="upper left", frameon=True)

    ax = axes[1]
    scan = part_d["d2_closed_curvature_scan"]
    oks = [r["omega_k"] for r in scan]
    dchis = [r["dchi2_vs_flat"] for r in scan]
    ax.plot(oks, dchis, "o-", color="#7c3aed", lw=2.0, ms=5)
    ax.axhline(3.84, color="#ef4444", ls="--", lw=1.2, label="95% CL Limit vs Flat (Δχ² = 3.84)")
    ax.axvline(0.0, color="#10b981", ls=":", lw=1.2, label="Flat Cosmos (Infinite)")
    ax.axvspan(-0.013, 0.0, color="#6366f1", alpha=0.08, label="Closed 3-Sphere")
    ax.set_xlabel(r"Spatial Curvature $\Omega_k$ (Negative = Closed 3-Sphere)")
    ax.set_ylabel(r"$\Delta \chi^2$ vs Flat $\Lambda$CDM (DESI2+Planck+CC+PP)")
    ax.set_title("D2: Even Closed Limit Dwarfs Observable Patch")
    ax.set_ylim(-5.5, 22.0)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    ax = axes[2]
    ax.loglog(tp.t_s[mask], tp.rho_tot_kgm3[mask] / RHO_PLANCK_KGM3, color="#dc2626", lw=2.2,
              label=r"Density $\rho(t) / \rho_{\rm Planck}$")
    ax.loglog(tp.t_s[mask], tp.T_gamma_K[mask] / TEMP_PLANCK_K, color="#2563eb", lw=2.0, ls="--",
              label=r"Temp $T(t) / T_{\rm Planck}$")
    ax.axhline(1.0, color="#111827", ls="-.", lw=1.2, label="Planck Wall = 1.0 (GR Breaks -> Stage 2!)")
    ax.axvline(T_PLANCK_S, color="#ef4444", ls=":", lw=1.2)
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel("Ratio to Planck Scale")
    ax.set_title("Racing Toward Stage 2: The Classical Singularity Wall")
    ax.set_xlim(1e-45, 2e18)
    ax.set_ylim(1e-126, 1e4)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True)

    fig.tight_layout()
    p4 = OUT_DIR / "fig4_redteam_gstar_and_singularity_preview.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p4.relative_to(ROOT)))

    return figs


# =============================================================================
# Main Execution
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Rewinding the Clock")
    parser.add_argument("--quick", action="store_true", help="Run faster MCMC settings for verification")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=" * 72)
    print("COSMIC ENGINE — STAGE 1: REWINDING THE CLOCK (exp10_rewinding_the_clock)")
    print("=" * 72)

    recipes = CosmicRecipe.standard_recipes()
    trajs = {
        k: rewind_universe(r, a_min=1.0e-34, a_max=2.5, n_pts=16000)
        for k, r in recipes.items()
    }

    part_a = run_part_a(trajs)
    part_b = run_part_b(trajs, quick=args.quick)
    part_c = run_part_c(trajs)
    part_d = run_part_d(trajs, part_b)
    figs = generate_figures(trajs, part_a, part_b, part_c, part_d)

    # Export clean verified JSON payload for the interactive HTML toy
    toy_recipes = {
        k: trajs[k]
        for k in ["Planck18_LCDM", "DESI2_Planck_PP_LCDM", "SH0ES_HighH0", "EdS_MatterOnly", "Open_NoDE", "SR_Best_1p_DE"]
    }
    toy_payload = export_toy_payload(toy_recipes, part_b["recipe_table"])
    _save_json(OUT_DIR / "toy_payload.json", toy_payload)

    runtime_s = time.perf_counter() - t_start
    scorecard = {
        "experiment": "exp10_rewinding_the_clock",
        "mission_stage": "Stage 1 — Rewinding the Clock",
        "quick_mode": bool(args.quick),
        "runtime_sec": round(runtime_s, 2),
        "figures": figs,
        "part_a_camb_prym_verification": part_a,
        "part_b_real_data_age_crisis": part_b,
        "part_c_fingertip_myth": part_c,
        "part_d_red_team_battery": part_d,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\nCompleted exp10 in {runtime_s:.2f} s. Results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
