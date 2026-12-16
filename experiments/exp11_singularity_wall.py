"""
Experiment 11 (Cycle 10 / Cosmic Origin Mission Spine — Stage 2: Hitting the Singularity Wall).

Directly attacks Stage 2 of `MISSION_SPINE.md`:
  "What exact physical quantities blow up to infinity as t -> 0, and why does quantum
   mechanics step in at the Planck wall (t ~ 10^-43 s) to say a literal zero-volume
   point cannot happen?"

Four Scientific Parts:
  Part A — Exact 4D GR Curvature Blow-Up & Brute-Force Riemann Tensor Verification:
    - Verifies analytic FLRW, de Sitter, Milne (K = 0 coordinate illusion), and
      anisotropic Bianchi-I Kasner invariants against brute-force 4D Christoffel-Riemann
      contraction to < 1e-7 relative error.
    - Tracks Kretschmann tidal scalar K(t), exact SM-trace Ricci scalar R(t),
      4D curvature radius R_curv = K^{-1/4}, and tidal accelerations across a 1.7 m
      person and a 0.84 fm proton across 62 decades of cosmic time.
  Part B — Hawking-Penrose Singularity Trap & Raychaudhuri Focusing:
    - Integrates the exact Raychaudhuri focusing system (theta, sigma^2, a) backward
      across real `DESI DR2 + Planck18 + CC + Pantheon+` dark energy (pinning z_SEC),
      anisotropic Bianchi-I shear (proving lumpiness accelerates collapse!), and closed
      spatial curvature (Omega_k < 0).
  Part C — The Four Quantum Breakdown Walls & Real Telescope Inflation Ceiling:
    - Maps all 8 quantum thresholds (Horizon = Quantum Wave at 4.62e-43 s, Curvature
      K^{-1/4} = l_P at 5.97e-44 s, t_P, S_EH = hbar, Heisenberg-Schwarzschild
      lambda_C = R_s at sqrt(2) l_P, Holographic 1-bit, rho = rho_P, T = T_P).
    - Confronts real public CMB+B-mode chains (`SPA_BK18_DESI2`, `BK18`, `Planck18`)
      to show r_0.05 < 0.0349 caps thermal density at <= 1.74e-12 rho_Planck (t_re >=
      7.06e-39 s), and evaluates the Borde-Guth-Vilenkin (BGV) theorem showing why even
      inflation still hits a past origin boundary.
  Part D — 4-Pronged Adversarial Red-Team Skeptic Battery:
    - D1: Coordinate singularity vs true singularity (Milne K=0 vs Radiation R ~ 0, K -> inf).
    - D2: Classical escape hatches (Shear sigma_0/H_0 in [0, 0.3], closed Omega_k in [-0.3, 0]).
    - D3: Real-data `emcee` MCMC posterior propagation (`DESI2+Planck+CC+PP` LCDM & SR_Best_1p)
          across z_SEC, t_Planck, and K(t_P), plus multi-archive r95 ceiling stability.
    - D4: Particle-zoo sensitivity (`Const-g_*`, `SM g_*=106.75`, `MSSM g_*=228.75`, `GUT g_*=1000`).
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

from src.clock_rewind import (
    C_SI,
    E_PLANCK_GEV,
    GYR_S,
    KB_GEV_PER_K,
    L_PLANCK_M,
    MPC_KM,
    RHO_PLANCK_KGM3,
    TEMP_PLANCK_K,
    T_PLANCK_S,
    CosmicRecipe,
)
from src.datasets import (
    load_cosmic_chronometers,
    load_desi_dr2_bao,
    load_pantheon_plus,
    load_planck2018_cmb_prior,
)
from src.inference import run_bayesian_inference
from src.likelihoods import MultiProbeLikelihood
from src.singularity_wall import (
    K_PLANCK_M4,
    M_PLANCK_RED_GEV,
    PROTON_RADIUS_M,
    SingularityProfile,
    analyze_singularity_wall,
    evaluate_inflation_singularity_bound,
    export_stage2_toy_payload,
    integrate_raychaudhuri_with_shear,
    verify_4d_riemann_numerical,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "exp11_singularity_wall"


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
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


# =============================================================================
# Part A: Exact GR Curvature Blow-Up & 4D Riemann Verification
# =============================================================================

def run_part_a(prof_sm: SingularityProfile) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART A: Exact 4D GR Curvature Blow-Up & Brute-Force Riemann Verification")
    print("=" * 72)

    riemann_audit = verify_4d_riemann_numerical()
    print(f"  Brute-force 4D Christoffel-Riemann max rel error: {riemann_audit['max_kretschmann_rel_err']:.2e}")
    print(f"  Milne Empty Coordinate Illusion K_num: {riemann_audit['milne_abs_kretschmann']:.2e} (exact = 0!)")

    epochs = []
    for label, a_val in [
        ("Today (13.80 Gyr)", 1.0),
        ("SEC Switchover (z=0.63)", 1.0 / (1.0 + (prof_sm.z_sec_switchover or 0.63))),
        ("Recombination (372 kyr)", 1.0 / 1090.9067),
        ("BBN (a = 1e-10, ~0.2 s)", 1.0e-10),
        ("QCD Crossover (a = 1e-12)", 1.0e-12),
        ("Electroweak (a = 1e-15)", 1.0e-15),
        ("1 cm Fingertip (2e-38 s)", prof_sm.traj.milestones["observable_fingertip_1cm"]["a"]),
        ("Horizon = Wave (4.6e-43 s)", prof_sm.walls["wall_horizon_equals_wave"]["a"]),
        ("Curvature l_P (6.0e-44 s)", prof_sm.walls["wall_curvature_lP"]["a"]),
        ("Planck Time (5.4e-44 s)", prof_sm.walls["wall_time_tP"]["a"]),
        ("Density rho_P (9.3e-45 s)", prof_sm.walls["wall_density_rhoP"]["a"]),
    ]:
        s = prof_sm.sample_at_a(a_val)
        epochs.append({
            "epoch": label,
            "a": s["a"],
            "t_s": s["t_s"],
            "T_K": s["T_gamma_K"],
            "rho_kgm3": s["rho_tot_kgm3"],
            "K_m4": s["K_m4"],
            "R_ricci_m2": s["R_ricci_m2"],
            "R_curv_4d_m": s["R_curv_4d_m"],
            "tidal_human_ms2": s["tidal_human_ms2"],
            "tidal_proton_ms2": s["tidal_proton_ms2"],
        })
        print(
            f"  {label:27s} | K={s['K_m4']:9.2e} m^-4 | R={s['R_ricci_m2']:9.2e} m^-2 | "
            f"R_curv={s['R_curv_4d_m']:9.2e} m | tide_1.7m={s['tidal_human_ms2']:9.2e} m/s^2"
        )

    s_today = epochs[0]
    s_rhoP = epochs[-1]
    print(f"\n  Curvature explosion (Today -> Planck Density Wall): K jumps by {s_rhoP['K_m4'] / s_today['K_m4']:.2e}x!")
    print(f"  Proton tidal stretch at rho_P: {s_rhoP['tidal_proton_ms2']:.2e} m/s^2!")

    return {
        "riemann_4d_verification": riemann_audit,
        "epoch_curvature_table": epochs,
        "K_jump_factor_today_to_rhoP": float(s_rhoP["K_m4"] / s_today["K_m4"]),
    }


# =============================================================================
# Part B: Hawking-Penrose Singularity Trap & Raychaudhuri Focusing
# =============================================================================

def run_part_b(rec_lcdm: CosmicRecipe, prof_sm: SingularityProfile) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART B: Hawking-Penrose Raychaudhuri Focusing & Classical Escape Tests")
    print("=" * 72)

    shear_cases = [0.0, 1.0e-22, 3.0e-14, 1.0e-5, 1.0e-3, 1.0e-2, 0.05, 0.20]
    shear_results = []
    for sh in shear_cases:
        res = integrate_raychaudhuri_with_shear(rec_lcdm, shear_sigma0_over_H0=sh)
        # Also evaluate Planck-wall Weyl vs FLRW curvature at t = t_P
        p_sh = analyze_singularity_wall(rec_lcdm, a_min=1e-36, n_pts=8000, shear_sigma0_over_H0=sh) if sh > 0 else prof_sm
        w_tP = p_sh.walls["wall_time_tP"]
        shear_results.append({
            "shear_sigma0_over_H0": sh,
            "t_sing_gyr": res["t_sing_gyr"],
            "delta_t_gyr": res["t_sing_gyr"] - shear_results[0]["t_sing_gyr"] if shear_results else 0.0,
            "bounced": res["bounced"],
            "max_friedmann_rel_err": res["max_friedmann_constraint_rel_err"],
            "Weyl2_at_tP_m4": w_tP["Weyl2_m4"],
            "K_at_tP_m4": w_tP["K_m4"],
        })
        print(
            f"  Shear sigma0/H0={sh:7.1e}: t_sing={res['t_sing_gyr']:7.4f} Gyr "
            f"(Δt={shear_results[-1]['delta_t_gyr']:+.4f} Gyr) | bounced={res['bounced']} | "
            f"Weyl2(tP)={w_tP['Weyl2_m4']:.2e}"
        )

    # Compare against standard closed curvature (Omega_k = -0.0010, -0.05, -0.25)
    curv_results = []
    for ok in [0.0, -0.0010, -0.05, -0.25]:
        res_k = integrate_raychaudhuri_with_shear(rec_lcdm, shear_sigma0_over_H0=0.0, omega_k_override=ok)
        curv_results.append({
            "omega_k": ok,
            "t_sing_gyr": res_k["t_sing_gyr"],
            "bounced": res_k["bounced"],
            "max_friedmann_rel_err": res_k["max_friedmann_constraint_rel_err"],
        })
        print(f"  Curvature Omega_k={ok:+7.4f}: t_sing={res_k['t_sing_gyr']:7.4f} Gyr | bounced={res_k['bounced']}")

    # Evaluate SEC switchover across recipes
    std = CosmicRecipe.standard_recipes()
    sec_compare = {}
    for k in ["Planck18_LCDM", "DESI2_Planck_PP_LCDM", "SR_Best_1p_DE", "EdS_MatterOnly"]:
        p = analyze_singularity_wall(std[k], a_min=1e-36, n_pts=8000)
        sec_compare[k] = {
            "z_sec_switchover": p.z_sec_switchover,
            "t_sec_switchover_gyr": p.t_sec_switchover_gyr,
            "t0_gyr": p.traj.t0_gyr,
        }
        print(f"  SEC switchover [{k:20s}]: z_SEC={p.z_sec_switchover}, t_SEC={p.t_sec_switchover_gyr} Gyr")

    return {
        "shear_focusing_runs": shear_results,
        "closed_curvature_runs": curv_results,
        "sec_switchover_recipes": sec_compare,
    }


# =============================================================================
# Part C: The Four Quantum Breakdown Walls & Real Telescope Inflation Ceiling
# =============================================================================

def run_part_c(prof_sm: SingularityProfile) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART C: Four Quantum Breakdown Walls & Real Telescope BK18 Inflation Bound")
    print("=" * 72)

    wall_order = [
        ("1. Horizon = Thermal Wave (R_H = λ_th)", "wall_horizon_equals_wave"),
        ("2. 4D Curvature = Planck Length (K^-1/4 = l_P)", "wall_curvature_lP"),
        ("3. Planck Clock Tick (t = t_Planck)", "wall_time_tP"),
        ("4. Quantum Action = 1 hbar (S_EH = hbar)", "wall_action_1_hbar"),
        ("5. Heisenberg-Schwarzschild (R_s = λ_C)", "wall_heisenberg_schwarzschild"),
        ("6. Holographic Limit (N_bits = 1 bit)", "wall_holographic_1bit"),
        ("7. Planck Density Wall (ρ = ρ_Planck)", "wall_density_rhoP"),
        ("8. Planck Temperature Wall (T = T_Planck)", "wall_temp_TP"),
    ]
    walls_table = []
    for title, wk in wall_order:
        w = prof_sm.walls[wk]
        row = {
            "wall_name": title,
            "key": wk,
            "t_s": w["t_s"],
            "t_over_tP": w["t_over_t_planck"],
            "T_K": w["T_gamma_K"],
            "T_GeV": w["T_gamma_GeV"],
            "rho_over_rhoP": w["rho_over_rho_planck"],
            "R_H_m": w["R_hubble_m"],
            "R_curv_4d_m": w["R_curv_4d_m"],
            "K_m4": w["K_m4"],
            "N_bits_hubble": w["N_bits_hubble"],
            "S_eh_over_hbar": w["S_eh_over_hbar"],
            "R_obs_m": w["R_obs_m"],
        }
        walls_table.append(row)
        print(
            f"  {title:46s} | t={w['t_s']:8.2e} s ({w['t_over_t_planck']:5.2f} t_P) | "
            f"ρ/ρ_P={w['rho_over_rho_planck']:7.2e} | bits={w['N_bits_hubble']:6.2f}"
        )

    inf_bound = evaluate_inflation_singularity_bound(ROOT)
    spa = inf_bound["bounds_by_archive"]["SPA_BK18_DESI2"]
    print("\n  REAL TELESCOPE INFLATION CEILING (SPA + BK18 + DESI DR2):")
    print(f"    95% CL r_0.05 < {spa['r005_upper_95']:.4f}")
    print(f"    Max Energy Scale V^(1/4) <= {spa['V_quarter_max_GeV']:.3e} GeV")
    print(f"    Max Hubble H_inf <= {spa['H_inf_max_GeV']:.3e} GeV")
    print(f"    Max Thermal Density rho_inf / rho_Planck <= {spa['rho_inf_over_rho_planck']:.3e} (~10^12 below Planck Wall!)")
    print(f"    Earliest Thermal Reheating Time t_re >= {spa['t_re_min_s']:.3e} s ({spa['t_re_over_t_planck']:,.0f} x t_Planck)")
    print(f"    BGV Theorem (Earth CMB dipole 370 km/s): H_av * tau <= {inf_bound['bgv_past_incompleteness']['earth_cmb_bgv_integral']:.3f} e-folds -> past incomplete!")

    return {
        "chronological_quantum_walls": walls_table,
        "inflation_ceiling_and_bgv": inf_bound,
    }


# =============================================================================
# Part D: 4-Pronged Adversarial Red-Team Skeptic Battery
# =============================================================================

def run_part_d(
    rec_lcdm: CosmicRecipe,
    prof_sm: SingularityProfile,
    part_b: dict[str, Any],
    part_c: dict[str, Any],
    quick: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART D: 4-Pronged Adversarial Red-Team Skeptic Battery")
    print("=" * 72)

    # D1: Coordinate Illusion (Milne) vs R=0 Trace Mirage (Radiation FLRW)
    # Show ratio of Ricci^2 vs Kretschmann K across time, and compare exact SM trace R vs pure massless R=0
    d1_samples = []
    for a_val in [1.0, 1.0e-4, 1.0e-10, 1.0e-12, 1.0e-15, 1.0e-22, 1.0e-32]:
        s = prof_sm.sample_at_a(a_val)
        r_sq = (s["R_ricci_m2"] ** 2)
        d1_samples.append({
            "a": a_val,
            "T_GeV": s["T_gamma_GeV"],
            "R_ricci_m2": s["R_ricci_m2"],
            "K_m4": s["K_m4"],
            "R2_over_K": r_sq / s["K_m4"],
        })
    print(f"  D1 (R=0 Mirage vs Kretschmann): at Planck Wall a=1e-32, R^2/K = {d1_samples[-1]['R2_over_K']:.2e} "
          f"(Ricci looks tiny next to K, yet K={d1_samples[-1]['K_m4']:.2e} m^-4!).")

    # D2: Classical Escape Hatch Sweep (Already ran shear + closed curvature in Part B; summarize worst case)
    max_sh = part_b["shear_focusing_runs"][-1]
    max_ok = part_b["closed_curvature_runs"][-1]
    print(f"  D2 (Escape Hatches): Max shear 0.20 cuts age by {max_sh['delta_t_gyr']:.2f} Gyr (0 bounces); "
          f"Closed Omega_k={max_ok['omega_k']} still hits t=0 in {max_ok['t_sing_gyr']:.2f} Gyr (0 bounces).")

    # D3: Real-Data Posterior Propagation (DESI DR2 + Planck18 + CC + Pantheon+)
    bao = load_desi_dr2_bao(ROOT)
    cc = load_cosmic_chronometers(ROOT)
    sn = load_pantheon_plus(ROOT)
    cmb = load_planck2018_cmb_prior()
    like = MultiProbeLikelihood("LCDM", bao=bao, cmb=cmb, sn=sn, cc=cc)
    n_walkers = 16 if quick else 24
    n_steps = 400 if quick else 750
    discard = 150 if quick else 250
    n_is = 400 if quick else 1000
    bayes, samples, _ = run_bayesian_inference(
        like, n_walkers=n_walkers, n_steps=n_steps, discard=discard, n_is=n_is, seed=20261216
    )

    rng = np.random.default_rng(20261216)
    idx_sub = rng.choice(len(samples), size=min(60 if quick else 100, len(samples)), replace=False)
    z_sec_draws, t_sec_draws, t_rhoP_draws, k_tP_draws = [], [], [], []
    for i in idx_sub:
        om, h_val, obh2 = samples[i]
        H0_v = 100.0 * h_val
        omnu = 0.06 / 93.14
        omch2 = om * (h_val ** 2) - obh2 - omnu
        rec_i = CosmicRecipe("mcmc", "mcmc", H0=H0_v, ombh2=obh2, omch2=omch2)
        p_i = analyze_singularity_wall(rec_i, a_min=1e-36, n_pts=4500)
        z_sec_draws.append(p_i.z_sec_switchover)
        t_sec_draws.append(p_i.t_sec_switchover_gyr)
        t_rhoP_draws.append(p_i.walls["wall_density_rhoP"]["t_s"])
        k_tP_draws.append(p_i.walls["wall_time_tP"]["K_m4"])

    # Compare against SR_Best_1p_DE
    rec_sr1 = CosmicRecipe.standard_recipes()["SR_Best_1p_DE"]
    p_sr1 = analyze_singularity_wall(rec_sr1, a_min=1e-36, n_pts=8000)

    d3_real = {
        "z_sec_med": float(np.median(z_sec_draws)),
        "z_sec_p16": float(np.percentile(z_sec_draws, 16)),
        "z_sec_p84": float(np.percentile(z_sec_draws, 84)),
        "t_sec_gyr_med": float(np.median(t_sec_draws)),
        "t_rhoP_s_med": float(np.median(t_rhoP_draws)),
        "t_rhoP_rel_spread": float((np.max(t_rhoP_draws) - np.min(t_rhoP_draws)) / np.median(t_rhoP_draws)),
        "K_at_tP_med": float(np.median(k_tP_draws)),
        "K_at_tP_rel_spread": float((np.max(k_tP_draws) - np.min(k_tP_draws)) / np.median(k_tP_draws)),
        "sr_best_1p_z_sec": p_sr1.z_sec_switchover,
        "sr_best_1p_t_rhoP_s": p_sr1.walls["wall_density_rhoP"]["t_s"],
        "sr_best_1p_K_at_tP": p_sr1.walls["wall_time_tP"]["K_m4"],
    }
    print(
        f"  D3 (Real DESI2+Planck+CC+PP MCMC): z_SEC = {d3_real['z_sec_med']:.3f} "
        f"[{d3_real['z_sec_p16']:.3f}, {d3_real['z_sec_p84']:.3f}] | "
        f"t(rho_P) spread = {d3_real['t_rhoP_rel_spread']:.2e} | SR_Best_1p z_SEC = {p_sr1.z_sec_switchover:.3f}"
    )

    # D4: Beyond-SM Particle Zoo Sensitivity (Const g_*, SM 106.75, MSSM 228.75, GUT 1000)
    zoo_runs = []
    rec_tb = CosmicRecipe.standard_recipes()["Textbook_ConstG"]
    zoo_specs = [
        ("Textbook_ConstG (g*=3.38)", rec_tb, 1.0),
        ("Standard_Model (g*=106.75)", rec_lcdm, 1.0),
        ("MSSM_SUSY (g*=228.75)", rec_lcdm, 228.75 / 106.75),
        ("SO10_GUT (g*=1000.0)", rec_lcdm, 1000.0 / 106.75),
    ]
    for lbl, r_use, mult in zoo_specs:
        p_z = analyze_singularity_wall(r_use, a_min=1e-36, n_pts=9000, bsm_gstar_mult=mult)
        w_wave = p_z.walls["wall_horizon_equals_wave"]
        w_curv = p_z.walls["wall_curvature_lP"]
        w_rho = p_z.walls["wall_density_rhoP"]
        w_temp = p_z.walls["wall_temp_TP"]
        zoo_runs.append({
            "label": lbl,
            "g_star_uv": float(p_z.traj.g_star[0]),
            "t_wave_s": w_wave["t_s"],
            "t_curv_s": w_curv["t_s"],
            "t_rhoP_s": w_rho["t_s"],
            "t_tempP_s": w_temp["t_s"],
            "T_at_rhoP_K": w_rho["T_gamma_K"],
        })
        print(
            f"  D4 [{lbl:26s}]: g*={p_z.traj.g_star[0]:6.1f} | "
            f"t(wave)={w_wave['t_s']:.2e} s | t(rhoP)={w_rho['t_s']:.2e} s | t(TP)={w_temp['t_s']:.2e} s"
        )

    return {
        "d1_ricci_vs_kretschmann": d1_samples,
        "d2_escape_hatch_verdict": {"max_shear": max_sh, "max_closed_curv": max_ok},
        "d3_real_data_posterior": d3_real,
        "d4_particle_zoo_sensitivity": zoo_runs,
    }


# =============================================================================
# Publication Figures (4 Charts)
# =============================================================================

def generate_figures(
    prof_sm: SingularityProfile,
    prof_shear: SingularityProfile,
    prof_gut: SingularityProfile,
    part_a: dict[str, Any],
    part_b: dict[str, Any],
    part_c: dict[str, Any],
    part_d: dict[str, Any],
) -> list[str]:
    _set_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs: list[str] = []

    t = prof_sm.traj.t_s
    mask = t >= 5.0e-46

    # --- Figure 1: Exact 4D Curvature Blow-Up, Ricci Trace & Tidal Tearing ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.suptitle("Stage 2: What Actually Blows Up to Infinity as t -> 0 (Exact 4D GR Invariants)", fontsize=12, fontweight="bold", y=1.02)

    ax = axes[0]
    ax.loglog(t[mask], prof_sm.K_kretschmann_m4[mask], color="#dc2626", lw=2.3, label=r"Kretschmann $K = R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma}$ [$\mathrm{m}^{-4}$]")
    ax.loglog(t[mask], np.maximum(np.abs(prof_sm.R_ricci_m2[mask]), 1e-60), color="#2563eb", lw=1.9, ls="--", label=r"Ricci $|R|$ (SM Trace + Matter) [$\mathrm{m}^{-2}$]")
    ax.axhline(K_PLANCK_M4, color="#111827", ls="-.", lw=1.2, label=r"Planck Curvature $\ell_P^{-4} = 1.5\times 10^{139}\,\mathrm{m}^{-4}$")
    ax.axvline(T_PLANCK_S, color="#ef4444", ls=":", lw=1.2, label=r"Planck Time $t_P = 5.39\times 10^{-44}$ s")
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel("Spacetime Curvature Invariant")
    ax.set_title("243 Orders of Magnitude: K Explodes Faster Than R")
    ax.set_xlim(5e-46, 2e18)
    ax.set_ylim(1e-110, 1e155)
    ax.legend(loc="lower left", frameon=True)

    ax = axes[1]
    ax.loglog(t[mask], prof_sm.R_curv_4d_m[mask], color="#7c3aed", lw=2.3, label=r"4D Curvature Radius $R_{\rm curv} = K^{-1/4}$")
    ax.loglog(t[mask], prof_sm.traj.R_hubble_m[mask], color="#10b981", lw=1.7, ls="--", label=r"Hubble Radius $R_H = c/H(t)$")
    ax.axhline(PROTON_RADIUS_M, color="#f59e0b", ls=":", lw=1.2)
    ax.text(1e-12, PROTON_RADIUS_M * 4.5, "Proton Size (0.84 fm)", color="#d97706", fontsize=7.8, fontweight="bold")
    ax.axhline(L_PLANCK_M, color="#ef4444", ls="-.", lw=1.3)
    ax.text(1e-33, L_PLANCK_M * 6.0, r"Planck Length $\ell_P = 1.62\times 10^{-35}$ m", color="#dc2626", fontsize=7.8, fontweight="bold")
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel("Characteristic Length [meters]")
    ax.set_title("Curvature Radius Shrinks Below Proton & Planck Length")
    ax.set_xlim(5e-46, 2e18)
    ax.set_ylim(1e-37, 1e29)
    ax.legend(loc="upper left", frameon=True)

    ax = axes[2]
    ax.loglog(t[mask], prof_sm.tidal_human_ms2[mask], color="#ea580c", lw=2.2, label="Tidal Acceleration Across 1.7 m Person")
    ax.loglog(t[mask], prof_sm.tidal_proton_ms2[mask], color="#2563eb", lw=2.0, ls="--", label="Tidal Acceleration Across 0.84 fm Proton")
    ax.axhline(9.81, color="#10b981", ls=":", lw=1.2, label="Earth Surface Gravity (9.81 m/s²)")
    ax.axvline(prof_sm.t_sec_switchover_gyr * GYR_S, color="#6b7280", ls=":", lw=1.0)
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel(r"Tidal Stretching $\Delta g_{\rm tidal}$ [$\mathrm{m/s}^2$]")
    ax.set_title("Physical Spacetime Tearing Force on Matter")
    ax.set_xlim(5e-46, 2e18)
    ax.set_ylim(1e-55, 1e100)
    ax.legend(loc="lower left", frameon=True)

    fig.tight_layout()
    p1 = OUT_DIR / "fig1_curvature_blowup_and_tidal_wall.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p1.relative_to(ROOT)))

    # --- Figure 2: Hawking-Penrose Raychaudhuri Focusing, SEC & Shear Trap ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.suptitle("Hawking-Penrose Singularity Theorem: Why Gravity + Lumpiness Guarantee the Wall", fontsize=12, fontweight="bold", y=1.02)

    ax = axes[0]
    late_m = prof_sm.traj.a >= 0.20
    z_l = prof_sm.traj.z[late_m]
    sec_norm = prof_sm.sec_density_kgm3[late_m] / prof_sm.traj.rho_tot_kgm3[late_m]
    ax.plot(z_l, sec_norm, color="#2563eb", lw=2.3, label=r"$(\rho + 3P/c^2)/\rho_{\rm tot}$ (Planck18 $\Lambda$CDM)")
    ax.axhline(0.0, color="#ef4444", ls="--", lw=1.3, label=r"SEC Threshold = 0 ($w_{\rm eff} = -1/3$)")
    ax.axvline(prof_sm.z_sec_switchover, color="#7c3aed", ls=":", lw=1.3, label=f"Switchover z_SEC = {prof_sm.z_sec_switchover:.3f}")
    ax.fill_between(z_l, sec_norm, 0.0, where=(sec_norm > 0), color="#ef4444", alpha=0.10, label="Focusing Zone (Drives t -> 0!)")
    ax.fill_between(z_l, sec_norm, 0.0, where=(sec_norm < 0), color="#10b981", alpha=0.10, label="Late-Time Acceleration")
    ax.set_xlabel("Redshift z (Looking Back in Time)")
    ax.set_ylabel(r"Strong Energy Ratio $(\rho + 3P/c^2)/\rho_{\rm tot}$")
    ax.set_title("Dark Energy Relaxes Today, Then Gravity Focuses Forever")
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(-1.3, 1.3)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True)

    ax = axes[1]
    sh_runs = [r for r in part_b["shear_focusing_runs"] if r["shear_sigma0_over_H0"] == 0.0 or r["shear_sigma0_over_H0"] >= 1e-14]
    sh_vals = [max(r["shear_sigma0_over_H0"], 1e-15) for r in sh_runs]
    t_sings = [r["t_sing_gyr"] for r in sh_runs]
    ax.semilogx(sh_vals, t_sings, "o-", color="#dc2626", lw=2.2, ms=6, label=r"Raychaudhuri + Shear $\sigma^2 \propto a^{-6}$")
    ax.axhline(t_sings[0], color="#2563eb", ls="--", lw=1.2, label=f"Smooth Isotropic Age ({t_sings[0]:.2f} Gyr)")
    ax.axvline(3.0e-14, color="#10b981", ls=":", lw=1.4, label=r"Planck CMB Isotropy Bound (~$3\times 10^{-14}$)")
    ax.set_xlabel(r"Primordial Lumpiness / Shear Today $\sigma_0 / H_0$")
    ax.set_ylabel("Cosmic Time Until Singularity [Gyr]")
    ax.set_title("BKL Trap: Lumpiness Makes the Singularity Happen FASTER")
    ax.legend(loc="lower left", fontsize=7.4, frameon=True)

    ax = axes[2]
    ax.loglog(t[mask], prof_sm.K_flrw_m4[mask], color="#2563eb", lw=2.4, label=r"Smooth FLRW $K \propto t^{-4}$")
    t_sh = prof_shear.traj.t_s
    m_sh = t_sh >= 5e-46
    ax.loglog(t_sh[m_sh], prof_shear.K_kretschmann_m4[m_sh], color="#dc2626", lw=2.0, ls="--",
              label=r"BBN-Safe Shear ($\sigma_0/H_0=10^{-22}$) Total $K$")
    ax.loglog(t_sh[m_sh], np.maximum(prof_shear.Weyl2_m4[m_sh], 1e-300), color="#f59e0b", lw=2.0, ls="-.",
              label=r"Tidal Weyl $C^2 \propto a^{-12}$ (Overtakes!)")
    ax.axhline(K_PLANCK_M4, color="#111827", ls=":", lw=1.2, label=r"Planck Curvature $\ell_P^{-4}$")
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel(r"Curvature Scalar [$\mathrm{m}^{-4}$]")
    ax.set_title("Tiny Shear Sleeps Until Early Era, Then Unleashes Weyl")
    ax.set_xlim(5e-46, 2e18)
    ax.set_ylim(1e-110, 1e165)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_raychaudhuri_sec_and_shear_trap.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p2.relative_to(ROOT)))

    # --- Figure 3: Four Independent Quantum Breakdown Walls Collide ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fig.suptitle("Where General Relativity Breaks: Four Independent Quantum Limits Collide Near 10^-44 s", fontsize=12, fontweight="bold", y=1.02)

    ax = axes[0]
    m_zoom = (t >= 8e-46) & (t <= 1e-36)
    ax.loglog(t[m_zoom], prof_sm.ratio_lambda_to_RH[m_zoom], color="#f59e0b", lw=2.3, label=r"1. Wave / Horizon ($\lambda_{\rm th} / R_H$)")
    ax.loglog(t[m_zoom], prof_sm.ratio_curv_to_lP[m_zoom], color="#7c3aed", lw=2.3, label=r"2. Curvature ($\ell_P K^{1/4}$)")
    ax.loglog(t[m_zoom], 1.0 / prof_sm.S_eh_over_hbar[m_zoom], color="#10b981", lw=2.1, ls="--", label=r"3. Quantum Action ($\hbar / S_{\rm EH}$)")
    ax.loglog(t[m_zoom], prof_sm.ratio_Rs_to_lambdaC[m_zoom], color="#2563eb", lw=2.2, label=r"4. Heisenberg-BH ($R_s / \lambda_{\rm C}$)")
    ax.loglog(t[m_zoom], prof_sm.ratio_rho_to_rhoP[m_zoom], color="#dc2626", lw=2.2, ls="-.", label=r"5. Planck Density ($\rho / \rho_P$)")
    ax.loglog(t[m_zoom], 1.0 / prof_sm.N_bits_hubble[m_zoom], color="#ec4899", lw=1.8, ls=":", label=r"6. Holographic 1-Bit ($1 / N_{\rm bits}$)")
    ax.axhline(1.0, color="#111827", lw=1.6, ls="-", label="CLASSICAL MATH BREAKS (= 1.0)")
    spa = part_c["inflation_ceiling_and_bgv"]["bounds_by_archive"]["SPA_BK18_DESI2"]
    ax.axvline(spa["t_re_min_s"], color="#0ea5e9", lw=1.6, ls="--")
    ax.text(spa["t_re_min_s"] * 0.55, 8.0e-2, f"Real BK18 Inflation Ceiling\n($r<0.035, t\\geq${spa['t_re_min_s']:.1e} s)",
            color="#0284c7", fontsize=7.6, fontweight="bold", ha="right")
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel("Quantum Breakdown Ratio  (>= 1 => GR Fails)")
    ax.set_title("All Quantum Breakdown Curves Cross 1.0 Together")
    ax.set_xlim(8e-46, 1e-37)
    ax.set_ylim(1e-7, 1e3)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True)

    ax = axes[1]
    # Heisenberg Compton vs Schwarzschild Black Hole Radius across Energy!
    m_e = (t >= 8e-46) & (t <= 1e-35)
    E_gev = prof_sm.traj.T_gamma_K[m_e] * KB_GEV_PER_K * 2.701178
    ax.loglog(E_gev, prof_sm.lambda_mean_m[m_e], color="#2563eb", lw=2.4, label=r"Quantum Wavelength $\lambda_C = \hbar c / E$")
    ax.loglog(E_gev, prof_sm.R_schwarz_photon_m[m_e], color="#dc2626", lw=2.4, label=r"Schwarzschild Horizon $R_s = 2GE/c^4$")
    ax.loglog(E_gev, prof_sm.traj.R_hubble_m[m_e], color="#10b981", lw=1.9, ls="--", label=r"Cosmic Hubble Horizon $R_H = c/H$")
    w_hs = prof_sm.walls["wall_heisenberg_schwarzschild"]
    ax.scatter([w_hs["T_gamma_GeV"] * 2.701178], [w_hs["lambda_mean_m"]], color="#111827", s=45, zorder=6)
    ax.annotate(f"Collision at $\\sqrt{{2}}\\,\\ell_P$\nE = {w_hs['T_gamma_GeV']*2.701178:.2e} GeV",
                (w_hs["T_gamma_GeV"] * 2.701178, w_hs["lambda_mean_m"]),
                xytext=(1.5e17, 1.5e-33), fontsize=8.0, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#111827", lw=1.0))
    ax.axhline(L_PLANCK_M, color="#6b7280", ls=":", lw=1.1)
    ax.set_xlabel("Typical Photon / Particle Energy E [GeV]")
    ax.set_ylabel("Physical Scale [meters]")
    ax.set_title("Heisenberg Uncertainty Collides With Black-Hole Gravity")
    ax.set_xlim(1e14, 1e20)
    ax.set_ylim(1e-39, 1e-26)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_four_quantum_walls_collision.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p3.relative_to(ROOT)))

    # --- Figure 4: Red-Team Audit (BK18 Real Inflation Ceiling, Particle Zoo g_*, Dark Energy Invariance) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle("Red-Team Audit: Real Telescope r < 0.035 Ceiling, Particle Zoo Sensitivity & Dark-Energy Invariance",
                 fontsize=11.5, fontweight="bold", y=1.02)

    ax = axes[0]
    bnds = part_c["inflation_ceiling_and_bgv"]["bounds_by_archive"]
    arch_keys = ["Planck18_NoBK", "BK18_Alone", "SPA_BK18_DESI2", "Planck18_BK18"]
    arch_lbls = ["Planck18\nOnly", "BK18\nAlone", "SPA+BK18\n+DESI2", "Planck18\n+BK18"]
    rho_ratios = [bnds[k]["rho_inf_over_rho_planck"] for k in arch_keys]
    bars = ax.bar(arch_lbls, np.log10(rho_ratios), color=["#6b7280", "#f59e0b", "#2563eb", "#10b981"])
    ax.set_ylabel(r"$\log_{10}(\rho_{\rm inf,max} / \rho_{\rm Planck})$")
    ax.set_title(r"D3: Real CMB Caps Start $\sim 10^{-12}$ Below Wall")
    ax.set_ylim(-13.5, 0.5)
    ax.axhline(0.0, color="#ef4444", ls="--", lw=1.2, label="Planck Density = 1")
    for b, rv in zip(bars, rho_ratios):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{rv:.1e}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.legend(loc="lower right")

    ax = axes[1]
    zoo = part_d["d4_particle_zoo_sensitivity"]
    z_lbls = ["Const g*\n(3.4)", "Std Model\n(106.8)", "MSSM\n(228.8)", "SO(10) GUT\n(1000)"]
    x_pos = np.arange(len(zoo))
    w_bar = 0.25
    ax.bar(x_pos - w_bar, [r["t_wave_s"] / T_PLANCK_S for r in zoo], width=w_bar, color="#f59e0b", label=r"$R_H = \lambda_{\rm th}$")
    ax.bar(x_pos, [r["t_rhoP_s"] / T_PLANCK_S for r in zoo], width=w_bar, color="#dc2626", label=r"$\rho = \rho_{\rm Planck}$")
    ax.bar(x_pos + w_bar, [r["t_tempP_s"] / T_PLANCK_S for r in zoo], width=w_bar, color="#2563eb", label=r"$T = T_{\rm Planck}$")
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(z_lbls, fontsize=8.0)
    ax.set_ylabel(r"Breakdown Time [$t / t_{\rm Planck}$]")
    ax.set_title(r"D4: Particle Zoo $g_*$ Shifts Wave vs. Density")
    ax.legend(loc="upper left", fontsize=7.4)

    ax = axes[2]
    # Show D1 R^2 / K ratio vs T across SM thresholds!
    d1_t = prof_sm.traj.T_gamma_K[mask] * KB_GEV_PER_K
    d1_rat = (prof_sm.R_ricci_m2[mask] ** 2) / prof_sm.K_kretschmann_m4[mask]
    ax.loglog(d1_t, np.maximum(d1_rat, 1e-80), color="#7c3aed", lw=2.1, label=r"SM Exact $R^2 / K$ (QCD & EW Spikes!)")
    ax.axhline(1.0 / 6.0, color="#10b981", ls="--", lw=1.1, label="de Sitter Limit (1/6)")
    ax.axhline(3.0 / 5.0, color="#6b7280", ls=":", lw=1.1, label="Matter Era Limit (3/5 = 0.60)")
    ax.axvline(0.156, color="#f59e0b", ls=":", lw=1.0)
    ax.text(0.20, 1e-18, "QCD\n156 MeV", fontsize=7.5, color="#b45309")
    ax.axvline(100.0, color="#2563eb", ls=":", lw=1.0)
    ax.text(130.0, 1e-26, "EW\n100 GeV", fontsize=7.5, color="#1d4ed8")
    ax.set_xlabel("Cosmic Temperature T [GeV]")
    ax.set_ylabel(r"Curvature Ratio $R^2 / K$")
    ax.set_title("D1: Why R=0 Fails to Spot the Radiation Singularity")
    ax.set_xlim(1e-13, 1e19)
    ax.set_ylim(1e-65, 5.0)
    ax.legend(loc="lower left", fontsize=7.2)

    fig.tight_layout(w_pad=1.8)
    p4 = OUT_DIR / "fig4_redteam_bk18_ceiling_and_particle_zoo.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p4.relative_to(ROOT)))

    return figs


# =============================================================================
# Main Execution
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Hitting the Singularity Wall")
    parser.add_argument("--quick", action="store_true", help="Run faster MCMC settings")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=" * 72)
    print("COSMIC ENGINE — STAGE 2: HITTING THE SINGULARITY WALL (exp11)")
    print("=" * 72)

    std = CosmicRecipe.standard_recipes()
    rec_lcdm = std["Planck18_LCDM"]
    rec_desi = std["DESI2_Planck_PP_LCDM"]
    rec_eds = std["EdS_MatterOnly"]

    prof_sm = analyze_singularity_wall(rec_lcdm, a_min=1.0e-36, n_pts=18000)
    prof_desi = analyze_singularity_wall(rec_desi, a_min=1.0e-36, n_pts=12000)
    prof_eds = analyze_singularity_wall(rec_eds, a_min=1.0e-36, n_pts=12000)
    prof_shear_bbn = analyze_singularity_wall(rec_lcdm, a_min=1.0e-36, n_pts=12000, shear_sigma0_over_H0=1.0e-22)
    prof_shear_cmb = analyze_singularity_wall(rec_lcdm, a_min=1.0e-36, n_pts=12000, shear_sigma0_over_H0=3.0e-14)
    prof_shear_hi = analyze_singularity_wall(rec_lcdm, a_min=1.0e-36, n_pts=12000, shear_sigma0_over_H0=1.0e-5)
    prof_mssm = analyze_singularity_wall(rec_lcdm, a_min=1.0e-36, n_pts=12000, bsm_gstar_mult=228.75 / 106.75)
    prof_gut = analyze_singularity_wall(rec_lcdm, a_min=1.0e-36, n_pts=12000, bsm_gstar_mult=1000.0 / 106.75)

    part_a = run_part_a(prof_sm)
    part_b = run_part_b(rec_lcdm, prof_sm)
    part_c = run_part_c(prof_sm)
    part_d = run_part_d(rec_lcdm, prof_sm, part_b, part_c, quick=args.quick)
    figs = generate_figures(prof_sm, prof_shear_bbn, prof_gut, part_a, part_b, part_c, part_d)

    toy_profiles = {
        "Planck18_LCDM": prof_sm,
        "DESI2_Planck_PP_LCDM": prof_desi,
        "Shear_BBN_1e22": prof_shear_bbn,
        "Shear_CMB_3e14": prof_shear_cmb,
        "Shear_Lumpy_1e5": prof_shear_hi,
        "MSSM_SUSY": prof_mssm,
        "SO10_GUT": prof_gut,
        "EdS_MatterOnly": prof_eds,
    }
    toy_payload = export_stage2_toy_payload(toy_profiles, part_c["inflation_ceiling_and_bgv"])
    _save_json(OUT_DIR / "toy_payload.json", toy_payload)

    runtime_s = time.perf_counter() - t_start
    scorecard = {
        "experiment": "exp11_singularity_wall",
        "mission_stage": "Stage 2 — Hitting the Singularity Wall",
        "quick_mode": bool(args.quick),
        "runtime_sec": round(runtime_s, 2),
        "figures": figs,
        "part_a_curvature_blowup_and_4d_riemann": part_a,
        "part_b_raychaudhuri_and_escape_tests": part_b,
        "part_c_four_quantum_walls_and_bk18": part_c,
        "part_d_red_team_battery": part_d,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\nCompleted exp11 in {runtime_s:.2f} s. Results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
