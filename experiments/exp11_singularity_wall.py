"""
Experiment 11 (Cycle 10 / Cosmic Origin Mission Spine — Stage 2: Hitting the Singularity Wall).

Directly attacks Stage 2 of `MISSION_SPINE.md`:
  "What exact physical quantities blow up to infinity as t -> 0, and why does quantum
   mechanics step in at the Planck wall (t ~ 10^-43 s) to say a literal zero-volume
   point cannot happen?"

Four Scientific Parts:
  Part A — Exact Spacetime Curvature Blow-Up, SymPy Proof & Raychaudhuri Theorem:
    - Independently derives Christoffel, Riemann, Ricci, and Kretschmann invariants from
      the curved FLRW metric via `sympy` (confirming exact symbolic zero residuals).
    - Tracks Kretschmann scalar K(t), Ricci trace R(t) (exposing why pure radiation nearly
      cancels R except for SM mass-threshold trace-anomaly bumps!), Weyl C^2 = 0, and
      Raychaudhuri focusing (proving Hawking's 1967 Singularity Theorem under SEC >= 0).
    - Computes the Physical Tidal Shredding Ladder (Earth, Spacecraft, Atom, Proton,
      Planck Cell) contrasted against Thermal Meltdown transitions.
  Part B — The Three Quantum Mechanics Walls & Real Telescope Inflation Shield:
    - Pins down all 9 physical breakdown thresholds from Dvali N-Species (6.17e-43 s)
      and Kretschmann Planck Wall (5.97e-44 s) to Heisenberg-Horizon Collision
      (lambda_C(M_H) = R_H at 3.81e-44 s, 9.06 bits), Photon Black-Hole collapse,
      Holographic 1-Bit limit (1.27e-44 s), Planck density, and Planck temperature.
    - Translates real public `BK18 + Planck18 + ACT DR6 + SPT-3G + DESI DR2` B-mode limits
      (`data/inflation/`) into an exact observational Inflation Shield ceiling, proving
      pure hot radiation hits an observational wall 20+ orders of magnitude in curvature
      before reaching the Planck Wall!
  Part C — Dialing hbar -> 0 & Stage 3-5 Escape Previews:
    - Sweeps Planck's constant hbar/hbar_0 across [0, 10^4] to show how turning quantum
      mechanics off restores the GR singularity, while hbar > 0 erects the Planck Wall.
    - Computes exact Stage 4 LQC Bounce (`rho_c = 0.41 rho_P`, finite `K_max = 566 K_P`)
      and Stage 3/5 Smooth de Sitter Inflation Cap trajectories.
  Part D — 4-Pronged Adversarial Red-Team Skeptic Battery:
    - D1: Coordinate Mirage Audit (cosmic t vs conformal eta vs e-folds N = ln a) proving
          t = 0 is a genuine coordinate-invariant curvature singularity (unlike r = r_s).
    - D2: Classical Curvature Bounce & Dynamical DE Escape Test (proves 95% CL closed
          curvature Omega_k = -0.0010 falls 63.3 orders of magnitude short of a bounce,
          and late DE shifts Planck Wall timing by < 0.01%).
    - D3: Real-Data MCMC (`DESI2 + Planck + CC + Pantheon+`) + `BK18` Chain Propagation
          quantifying exact observational error bars on Wall scales & Inflation Shield.
    - D4: Quantum-Gravity Cutoff Sensitivity (String scale, Dvali 107-species, LQC, and
          constant-g_* vs SM g_*(T) thermal shift at the wall).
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
    GLY_M,
    GLY_MPC,
    GYR_S,
    KB_GEV_PER_K,
    L_PLANCK_M,
    MPC_KM,
    RHO_PLANCK_KGM3,
    TEMP_PLANCK_K,
    T_PLANCK_S,
    CosmicRecipe,
    rewind_universe,
)
from src.datasets import (
    load_cosmic_chronometers,
    load_desi_dr2_bao,
    load_pantheon_plus,
    load_planck2018_cmb_prior,
)
from src.inference import run_bayesian_inference
from src.inflation_arena import InflationArchive
from src.likelihoods import MultiProbeLikelihood
from src.singularity_wall import (
    A_ACC_PLANCK_MS2,
    H_PLANCK_S,
    K_PLANCK_M4,
    R_PLANCK_M2,
    SingularityWallProfile,
    compute_real_inflation_shield,
    compute_singularity_escape_previews,
    compute_singularity_wall_profile,
    export_stage2_toy_payload,
    verify_flrw_curvature_identities_sympy,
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
            "font.size": 9.3,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


# =============================================================================
# Part A: Exact Spacetime Curvature Blow-Up, SymPy Audit & Raychaudhuri Theorem
# =============================================================================

def run_part_a(profiles: dict[str, SingularityWallProfile]) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART A: Curvature Invariants, SymPy Tensor Proof & Raychaudhuri Focusing")
    print("=" * 72)

    sym_audit = verify_flrw_curvature_identities_sympy()
    print(f"  SymPy curved-FLRW tensor proof: all_exact_zero = {sym_audit['all_exact_zero']}")

    pp = profiles["Planck18_LCDM"]
    tr = pp.traj

    # Numerical finite-difference verification of K(t) directly from a(t) derivatives
    a_s = tr.a
    t_s = tr.t_s
    adot_num = np.gradient(a_s, t_s)
    addot_num = np.gradient(adot_num, t_s)
    H_num = adot_num / a_s
    q_num = -(addot_num * a_s) / (adot_num ** 2)
    K_fd = 12.0 * ((H_num / C_SI) ** 4) * ((q_num ** 2) + 1.0)
    # Check across calm interior (avoid grid boundary endpoints)
    mid = (tr.t_s > 1e-46) & (tr.t_s < 1e17)
    rel_K_err = np.abs(pp.K_m4[mid] - K_fd[mid]) / pp.K_m4[mid]
    med_K_fd_pct = float(100.0 * np.median(rel_K_err))

    # Raychaudhuri Theorem check across key epochs: remaining time t vs upper bound 1/H(t)
    ray_checks = []
    for lbl, t_target in [
        ("Dark Energy Takeover (z=0.62)", float(tr.t_acc_gyr * GYR_S)),
        ("Recombination (z=1090)", float(tr.milestones["recombination_z1089_9"]["t_s"])),
        ("Matter-Rad Eq (51 kyr)", float(tr.milestones["matter_rad_eq"]["t_s"])),
        ("BBN (1.0 s)", 1.0),
        ("QCD Transition (156 MeV)", float(tr.milestones["qcd_crossover_156mev"]["t_s"])),
        ("Electroweak (100 GeV)", float(tr.milestones["electroweak_100gev"]["t_s"])),
        ("Kretschmann Wall (1.1 tP)", float(pp.walls["kretschmann_planck_wall"]["t_s"])),
    ]:
        st = pp.sample_at_time_s(t_target)
        ray_checks.append(
            {
                "epoch": lbl,
                "t_actual_s": st["t_s"],
                "raychaudhuri_max_s": st["raychaudhuri_max_rem_s"],
                "ratio_actual_to_max": st["t_s"] / st["raychaudhuri_max_rem_s"],
                "sec_ratio_1_plus_3w": st["sec_ratio"],
                "K_m4": st["K_m4"],
                "K_over_KP": st["K_over_K_planck"],
                "R_ricci_m2": st["R_ricci_m2"],
                "tidal_grad_s2": st["tidal_grad_s2"],
            }
        )

    # Check Ricci trace surprise: R/(K^0.5) drops near 0 in radiation except SM mass bumps
    ricci_over_sqrtK = np.abs(pp.R_ricci_m2) / np.sqrt(np.maximum(pp.K_m4, 1e-300))
    m_rad = (tr.t_s > 1e-12) & (tr.t_s < 1e4)
    min_trace_rad = float(np.min(ricci_over_sqrtK[m_rad]))
    # Trace bump peaks at QCD (~156 MeV) and e+- (~0.5 MeV)
    m_qcd = (tr.T_gamma_K * KB_GEV_PER_K > 0.04) & (tr.T_gamma_K * KB_GEV_PER_K < 0.8)
    m_epm = (tr.T_gamma_K * KB_GEV_PER_K > 1e-4) & (tr.T_gamma_K * KB_GEV_PER_K < 2e-3)
    qcd_bump = float(np.max(ricci_over_sqrtK[m_qcd]))
    epm_bump = float(np.max(ricci_over_sqrtK[m_epm]))

    # Today vs Planck Wall contrast ratios
    st_today = pp.sample_at_time_s(tr.t0_gyr * GYR_S)
    st_wall = pp.walls["kretschmann_planck_wall"]

    print(f"  Finite-diff K(t) median diff vs exact formula: {med_K_fd_pct:.4f}%")
    print(f"  Today K = {st_today['K_m4']:.3e} m^-4 ({st_today['K_over_K_planck']:.2e} K_P)")
    print(f"  Wall  K = {st_wall['K_m4']:.3e} m^-4 ({st_wall['K_over_K_planck']:.3f} K_P) at t = {st_wall['t_s']:.3e} s")
    print(f"  Ricci trace |R|/sqrt(K) in pure rad: min={min_trace_rad:.4f} (cancels!), "
          f"e+- bump={epm_bump:.3f}, QCD bump={qcd_bump:.3f}")
    print("  Tidal Shredding Ladder vs Thermal Melt:")
    for r in pp.tidal_ladder:
        print(f"    {r['object']:34s} | tidal rip t = {r['t_tidal_rip_s']:.2e} s | T = {r['T_at_rip_K']:.2e} K")

    return {
        "sympy_tensor_audit": sym_audit,
        "finite_diff_K_median_err_pct": med_K_fd_pct,
        "today_state": st_today,
        "ricci_trace_cancellation": {
            "min_absR_over_sqrtK_rad": min_trace_rad,
            "epm_annihilation_bump": epm_bump,
            "qcd_crossover_bump": qcd_bump,
        },
        "raychaudhuri_checks": ray_checks,
        "tidal_ladder": pp.tidal_ladder,
        "thermal_melt_ladder": pp.thermal_melt_ladder,
    }


# =============================================================================
# Part B: Quantum Mechanics Breakdown Walls & Real Telescope Inflation Shield
# =============================================================================

def run_part_b(profiles: dict[str, SingularityWallProfile]) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART B: Three Quantum Walls & Real Telescope Inflation Shield (data/inflation)")
    print("=" * 72)

    pp = profiles["Planck18_LCDM"]
    shield = compute_real_inflation_shield(ROOT, pp, A_s=2.10e-9)

    print("  Quantum-Gravity Wall Sequence (Planck18_LCDM):")
    wall_order = [
        ("Dvali 107-Species Curvature Wall", "dvali_species_curvature_wall"),
        ("Dvali 107-Species Temp Wall", "dvali_species_temp_wall"),
        ("Kretschmann Curvature (r_curv = l_P)", "kretschmann_planck_wall"),
        ("Heisenberg-Horizon Clash (lam_C = R_H)", "heisenberg_horizon_clash"),
        ("Hubble Rate Wall (H = 1/t_P)", "hubble_planck_wall"),
        ("Single-Photon Black Hole Collapse", "photon_black_hole_wall"),
        ("Holographic 1-Bit Ceiling (N_bits = 1)", "holographic_1bit_wall"),
        ("Planck Density Wall (rho = rho_P)", "rho_planck_wall"),
        ("Planck Temperature Wall (T = T_P)", "temp_planck_wall"),
    ]
    wall_rows = []
    for title, wk in wall_order:
        w = pp.walls[wk]
        wall_rows.append(
            {
                "wall_name": title,
                "key": wk,
                "t_s": w["t_s"],
                "t_over_t_planck": w["t_over_t_planck"],
                "T_GeV": w["T_gamma_GeV"],
                "rho_over_rho_planck": w["rho_over_rho_planck_eff"],
                "K_over_K_planck": w["K_over_K_planck"],
                "R_obs_m": w["R_obs_m"],
                "horizon_bits": w["horizon_bits"],
                "foam_dg_over_g": w["foam_dg_over_g"],
            }
        )
        print(
            f"    {title:39s} | t={w['t_s']:9.3e} s ({w['t_over_t_planck']:6.3f} t_P) "
            f"| T={w['T_gamma_GeV']:9.3e} GeV | K/KP={w['K_over_K_planck']:9.3e} | bits={w['horizon_bits']:7.2f}"
        )

    print("\n  Real Telescope Inflation Shield (BK18 + Planck18 + ACT + SPT-3G + DESI DR2):")
    for k, v in shield["observational_limits_95cl"].items():
        print(
            f"    {k:18s}: r95={v['r_005']:.4f} -> H_max={v['H_inf_gev']:.3e} GeV, "
            f"V1/4={v['V_quarter_gev']:.3e} GeV, K/KP={v['K_over_K_planck']:.2e}, "
            f"t_shield={v['t_rad_shield_s']:.3e} s ({v['t_shield_over_t_planck']:.2e} t_P)"
        )

    spa = shield["observational_limits_95cl"]["SPA_BK18_DESI2"]
    gap_H = 1.0 / spa["H_over_H_planck"]
    gap_K = 1.0 / spa["K_over_K_planck"]
    gap_t = spa["t_shield_over_t_planck"]
    print(f"\n  INSIGHT: Real CMB+B-mode data block pure radiation {gap_t:,.0f}x earlier in time "
          f"({gap_H:,.0f}x lower H, {gap_K:.2e}x lower curvature K) than the Planck Wall!")

    return {
        "wall_sequence": wall_rows,
        "inflation_shield": shield,
        "shield_vs_planck_gap": {
            "dataset": "SPA_BK18_DESI2",
            "t_shield_over_t_planck": gap_t,
            "H_planck_over_H_inf_max": gap_H,
            "K_planck_over_K_inf_max": gap_K,
        },
    }


# =============================================================================
# Part C: Dialing hbar -> 0 (Quantum Rescue) & Stage 3-5 Singularity Escapes
# =============================================================================

def run_part_c(profiles: dict[str, SingularityWallProfile], part_b: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART C: Dialing hbar -> 0 (Quantum Rescue) & Stage 3-5 Escape Previews")
    print("=" * 72)

    tp = profiles["Planck18_LCDM"].traj
    hbar_grid = [0.0, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0, 1.0e2, 1.0e4]
    hbar_sweep = []
    for hb_s in hbar_grid:
        if hb_s == 0.0:
            hbar_sweep.append(
                {
                    "hbar_scale": 0.0,
                    "l_planck_eff_m": 0.0,
                    "t_planck_eff_s": 0.0,
                    "t_heisenberg_s": 0.0,
                    "t_kretschmann_s": 0.0,
                    "K_at_wall_m4": float("inf"),
                    "rho_at_wall_kgm3": float("inf"),
                    "note": "Pure Classical GR (hbar=0): NO quantum barrier; K, rho -> infinity at t=0!",
                }
            )
            print("    hbar/hbar0 = 0.0e+00 (Classical GR) : Wall vanishes -> K, rho -> INFINITY at t = 0!")
            continue

        pr = compute_singularity_wall_profile(tp, hbar_scale=hb_s)
        wh = pr.walls["heisenberg_horizon_clash"]
        wk = pr.walls["kretschmann_planck_wall"]
        hbar_sweep.append(
            {
                "hbar_scale": hb_s,
                "l_planck_eff_m": pr.l_planck_eff_m,
                "t_planck_eff_s": pr.t_planck_eff_s,
                "t_heisenberg_s": wh["t_s"],
                "t_kretschmann_s": wk["t_s"],
                "K_at_wall_m4": wk["K_m4"],
                "rho_at_wall_kgm3": wk["rho_tot_kgm3"],
                "T_at_wall_GeV": wk["T_gamma_GeV"],
                "note": f"Quantum wall rescues spacetime at t = {wh['t_s']:.2e} s",
            }
        )
        print(
            f"    hbar/hbar0 = {hb_s:8.1e} : l_P = {pr.l_planck_eff_m:.2e} m | "
            f"t_Heis = {wh['t_s']:.2e} s | K_wall = {wk['K_m4']:.2e} m^-4"
        )

    H_cap = part_b["inflation_shield"]["observational_limits_95cl"]["SPA_BK18_DESI2"]["H_inf_s"]
    esc = compute_singularity_escape_previews(profiles["Planck18_LCDM"], H_inf_cap_s=H_cap)
    print(
        f"\n  Escape Previews: Stage 4 LQC Bounce peaks at rho_c = 0.41 rho_P, "
        f"K_max = {esc['lqc_radiation_bounce']['K_max_over_K_planck']:.1f} K_P (FINITE!), "
        f"Stage 3/5 Inflation Cap = {esc['inflation_de_sitter_cap']['K_cap_over_K_planck']:.2e} K_P."
    )

    return {
        "hbar_sweep": hbar_sweep,
        "escape_previews": esc,
    }


# =============================================================================
# Part D: 4-Pronged Adversarial Red-Team Skeptic Battery
# =============================================================================

def run_part_d(
    profiles: dict[str, SingularityWallProfile],
    part_b: dict[str, Any],
    quick: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART D: 4-Pronged Adversarial Red-Team Skeptic Audit")
    print("=" * 72)

    pp = profiles["Planck18_LCDM"]
    tp = pp.traj

    # D1: Coordinate Mirage Check (Cosmic t vs Conformal eta vs e-Folds N = ln a)
    # Shows N -> -infinity stretches the map, yet proper geodesic time t(a->0) converges to
    # a finite 13.797 Gyr AND coordinate-invariant K(N) = 12 (H(N)/c)^4 (q^2 + 1) -> infinity!
    d1_rows = []
    for a_val in [1.0, 1e-3, 1e-10, 1e-20, 1e-31, 3.945e-32, 1e-33]:
        st = pp.sample_at_time_s(tp.sample_at_a(a_val)["t_s"])
        d1_rows.append(
            {
                "a": st["a"],
                "N_efolds_ln_a": math.log(st["a"]),
                "proper_time_elapsed_from_start_s": st["t_s"],
                "proper_time_backward_from_today_gyr": tp.t0_gyr - st["t_gyr"],
                "conformal_eta_mpc": st["R_particle_m"] / (st["a"] * MPC_KM * 1000.0),
                "K_invariant_m4": st["K_m4"],
                "K_over_K_planck": st["K_over_K_planck"],
            }
        )
    print("  D1 (Coordinate Mirage Check): N = ln(a) -> -inf does NOT cure the singularity:")
    print(f"      At a = 1e-33 (N = -75.99): proper clock back from today = {d1_rows[-1]['proper_time_backward_from_today_gyr']:.6f} Gyr (FINITE!), K = {d1_rows[-1]['K_over_K_planck']:.2e} K_P!")

    # D2: Classical Curvature Bounce & Dark-Energy Escape Check across all recipes + 95% CL Closed
    r_closed95 = CosmicRecipe(
        name="Closed_95CL",
        label="Most Closed Cosmos Allowed at 95% CL (Omega_k = -0.0010)",
        H0=68.319,
        ombh2=0.02252,
        omch2=0.1195,
        sum_mnu_ev=0.06,
        omega_k=-0.0010,
    )
    tr_c95 = rewind_universe(r_closed95, a_min=1.0e-34, a_max=1.2, n_pts=16000)
    pr_c95 = compute_singularity_wall_profile(tr_c95)

    d2_recipes = {}
    for rk in ["Planck18_LCDM", "DESI2_Planck_PP_LCDM", "SR_Best_1p_DE", "SH0ES_HighH0", "EdS_MatterOnly", "Open_NoDE"]:
        pr = profiles[rk]
        wk = pr.walls["kretschmann_planck_wall"]
        wh = pr.walls["heisenberg_horizon_clash"]
        d2_recipes[rk] = {
            "t0_gyr": pr.traj.t0_gyr,
            "t_K_wall_s": wk["t_s"],
            "t_Heis_wall_s": wh["t_s"],
            "R_obs_at_K_wall_m": wk["R_obs_m"],
            "rel_diff_tK_vs_Planck18_pct": 100.0 * (wk["t_s"] - pp.walls["kretschmann_planck_wall"]["t_s"]) / pp.walls["kretschmann_planck_wall"]["t_s"],
        }
    wk_c95 = pr_c95.walls["kretschmann_planck_wall"]
    d2_recipes["Closed_95CL"] = {
        "t0_gyr": tr_c95.t0_gyr,
        "t_K_wall_s": wk_c95["t_s"],
        "t_Heis_wall_s": pr_c95.walls["heisenberg_horizon_clash"]["t_s"],
        "R_obs_at_K_wall_m": wk_c95["R_obs_m"],
        "rel_diff_tK_vs_Planck18_pct": 100.0 * (wk_c95["t_s"] - pp.walls["kretschmann_planck_wall"]["t_s"]) / pp.walls["kretschmann_planck_wall"]["t_s"],
    }
    esc_c95 = compute_singularity_escape_previews(pr_c95)
    print(
        f"  D2 (Curvature & DE Escape Check): Closed 95% CL (Omega_k=-0.001) curv/rad ratio at wall = "
        f"{esc_c95['classical_curvature_bounce_nogo']['curv_over_radiation_at_wall']:.2e} "
        f"(shortfall = {esc_c95['classical_curvature_bounce_nogo']['shortfall_orders_of_magnitude']:.1f} orders of magnitude!); "
        f"SR_Best_1p shifts t_K by {d2_recipes['SR_Best_1p_DE']['rel_diff_tK_vs_Planck18_pct']:+.4f}%."
    )

    # D3: Real-Data MCMC Posterior Propagation (`DESI DR2 + Planck18 + CC + Pantheon+` + `SPA_BK18_DESI2`)
    bao = load_desi_dr2_bao(ROOT)
    cc = load_cosmic_chronometers(ROOT)
    sn = load_pantheon_plus(ROOT)
    cmb = load_planck2018_cmb_prior()
    like_lcdm = MultiProbeLikelihood("LCDM", bao=bao, cmb=cmb, sn=sn, cc=cc)
    n_walkers = 14 if quick else 22
    n_steps = 360 if quick else 650
    discard = 120 if quick else 220
    n_is = 400 if quick else 900
    bayes, samples, _ = run_bayesian_inference(
        like_lcdm, n_walkers=n_walkers, n_steps=n_steps, discard=discard, n_is=n_is, seed=20261216
    )

    rng = np.random.default_rng(20261216)
    idx_sub = rng.choice(len(samples), size=min(60 if quick else 100, len(samples)), replace=False)
    t_K_arr, R_obs_K_arr, t_Heis_arr, N_bits_1cm_arr = [], [], [], []
    for i in idx_sub:
        om, h_v, obh2 = samples[i]
        H0_v = 100.0 * h_v
        omch2_v = om * (h_v ** 2) - obh2 - 0.06 / 93.14
        rec_s = CosmicRecipe("mcmc_s", "mcmc_s", H0=H0_v, ombh2=obh2, omch2=omch2_v)
        tr_s = rewind_universe(rec_s, a_min=1.0e-34, a_max=1.0, n_pts=4500)
        pr_s = compute_singularity_wall_profile(tr_s)
        wk_s = pr_s.walls["kretschmann_planck_wall"]
        wh_s = pr_s.walls["heisenberg_horizon_clash"]
        t_K_arr.append(wk_s["t_s"])
        R_obs_K_arr.append(wk_s["R_obs_m"])
        t_Heis_arr.append(wh_s["t_s"])
        N_bits_1cm_arr.append(tr_s.milestones["observable_fingertip_1cm"]["N_causal_patches"])

    # Also propagate real SPA_BK18_DESI2 r distribution (from 2D grid marginalized over n_s)
    arch = InflationArchive(ROOT)
    logL_spa = np.asarray(arch.npz["logL_SPA_BK18_DESI2"], dtype=float)
    r_grid = arch.r_grid
    # Marginalize over n_s via logsumexp -> P(r)
    m_finite = np.isfinite(logL_spa)
    maxL = np.max(logL_spa[m_finite])
    like_2d = np.where(m_finite, np.exp(logL_spa - maxL), 0.0)
    post_r = np.trapezoid(like_2d, arch.ns_grid_r, axis=0)
    post_r /= np.trapezoid(post_r, r_grid)
    cdf_r = np.concatenate([[0.0], np.cumsum(0.5 * (post_r[:-1] + post_r[1:]) * np.diff(r_grid))])
    cdf_r /= cdf_r[-1]
    r_draws = np.interp(rng.uniform(0.0, 1.0, size=1000), cdf_r, r_grid)
    H_inf_draws_gev = math.pi * 2.43536e18 * np.sqrt(0.5 * 2.10e-9 * np.maximum(r_draws, 1e-6))
    t_shield_draws_s = 0.5 / (H_inf_draws_gev * 1.519267e24)

    d3_post = {
        "logZ": bayes["logZ"],
        "logZ_err": bayes["logZ_err"],
        "t_K_planck_s": {"median": float(np.median(t_K_arr)), "p16": float(np.percentile(t_K_arr, 16)), "p84": float(np.percentile(t_K_arr, 84))},
        "t_heisenberg_s": {"median": float(np.median(t_Heis_arr)), "p16": float(np.percentile(t_Heis_arr, 16)), "p84": float(np.percentile(t_Heis_arr, 84))},
        "R_obs_at_K_wall_um": {
            "median": float(np.median(R_obs_K_arr) * 1e6),
            "p16": float(np.percentile(R_obs_K_arr, 16) * 1e6),
            "p84": float(np.percentile(R_obs_K_arr, 84) * 1e6),
        },
        "spa_bk18_desi2_H_inf_gev": {
            "p16": float(np.percentile(H_inf_draws_gev, 16)),
            "median": float(np.median(H_inf_draws_gev)),
            "p84": float(np.percentile(H_inf_draws_gev, 84)),
            "p95": float(np.percentile(H_inf_draws_gev, 95)),
        },
        "spa_bk18_desi2_t_shield_s": {
            "p05_earliest": float(np.percentile(t_shield_draws_s, 5)),
            "median": float(np.median(t_shield_draws_s)),
            "p84": float(np.percentile(t_shield_draws_s, 84)),
        },
    }
    print(
        f"  D3 (MCMC Posterior): t_K = {d3_post['t_K_planck_s']['median']:.4e} s, "
        f"R_obs(K_wall) = {d3_post['R_obs_at_K_wall_um']['median']:.3f} [{d3_post['R_obs_at_K_wall_um']['p16']:.3f}, {d3_post['R_obs_at_K_wall_um']['p84']:.3f}] um; "
        f"SPA+BK18+DESI2 95% H_inf <= {d3_post['spa_bk18_desi2_H_inf_gev']['p95']:.2e} GeV"
    )

    # D4: Quantum-Gravity Scale & Constant-g_* Systematic Sensitivity
    pr_cg = profiles["Textbook_ConstG"]
    d4_cutoffs = [
        {"cutoff": "Planck Curvature (1.0 M_P)", "t_s": pp.walls["kretschmann_planck_wall"]["t_s"], "T_GeV": pp.walls["kretschmann_planck_wall"]["T_gamma_GeV"], "bits": pp.walls["kretschmann_planck_wall"]["horizon_bits"]},
        {"cutoff": "Heisenberg Horizon Clash (R_H=sqrt(2)*l_P)", "t_s": pp.walls["heisenberg_horizon_clash"]["t_s"], "T_GeV": pp.walls["heisenberg_horizon_clash"]["T_gamma_GeV"], "bits": pp.walls["heisenberg_horizon_clash"]["horizon_bits"]},
        {"cutoff": "Dvali 107-Species (M_P / sqrt(106.75))", "t_s": pp.walls["dvali_species_curvature_wall"]["t_s"], "T_GeV": pp.walls["dvali_species_curvature_wall"]["T_gamma_GeV"], "bits": pp.walls["dvali_species_curvature_wall"]["horizon_bits"]},
        {"cutoff": "Textbook Constant-g_* (rho = rho_P)", "t_s": pr_cg.walls["rho_planck_wall"]["t_s"], "T_GeV": pr_cg.walls["rho_planck_wall"]["T_gamma_GeV"], "bits": pr_cg.walls["rho_planck_wall"]["horizon_bits"]},
        {"cutoff": "Real BK18+SPA+DESI2 Inflation Shield (95% CL)", "t_s": part_b["inflation_shield"]["observational_limits_95cl"]["SPA_BK18_DESI2"]["t_rad_shield_s"], "T_GeV": part_b["inflation_shield"]["observational_limits_95cl"]["SPA_BK18_DESI2"]["T_reheat_max_gev"], "bits": float(math.pi * ((C_SI / part_b["inflation_shield"]["observational_limits_95cl"]["SPA_BK18_DESI2"]["H_inf_s"]) / L_PLANCK_M) ** 2 / math.log(2.0))},
    ]
    print("  D4 (QG Cutoff & g_* Sensitivity):")
    for row in d4_cutoffs:
        print(f"    {row['cutoff']:47s} | t={row['t_s']:.3e} s | T={row['T_GeV']:.2e} GeV | bits={row['bits']:.2e}")

    return {
        "d1_coordinate_invariance": d1_rows,
        "d2_curvature_bounce_nogo": esc_c95["classical_curvature_bounce_nogo"],
        "d2_recipe_wall_comparison": d2_recipes,
        "d3_mcmc_posterior_walls": d3_post,
        "d4_cutoff_and_gstar_sensitivity": d4_cutoffs,
    }


# =============================================================================
# Publication Figures (4 Charts)
# =============================================================================

def generate_figures(
    profiles: dict[str, SingularityWallProfile],
    part_a: dict[str, Any],
    part_b: dict[str, Any],
    part_c: dict[str, Any],
    part_d: dict[str, Any],
) -> list[str]:
    _set_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pp = profiles["Planck18_LCDM"]
    tr = pp.traj
    figs: list[str] = []

    mask = (tr.t_s >= 1e-46) & (tr.t_s <= tr.t0_gyr * GYR_S * 1.02)

    # --- Figure 1: Curvature Blow-Up, Ricci Trace Surprise & Raychaudhuri Focusing ---
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
    fig.suptitle(
        "Stage 2 — Hitting the Singularity Wall: Spacetime Curvature Blow-Up & Hawking's Focusing Theorem",
        fontsize=11.8, fontweight="bold", y=1.02,
    )

    ax = axes[0]
    ax.loglog(tr.t_s[mask], pp.K_m4[mask] / K_PLANCK_M4, color="#dc2626", lw=2.4, label=r"Kretschmann $K / K_{\rm P}$ ($\propto t^{-4}$)")
    ax.loglog(tr.t_s[mask], tr.rho_tot_kgm3[mask] / RHO_PLANCK_KGM3, color="#f59e0b", lw=2.0, ls="--", label=r"Density $\rho / \rho_{\rm P}$ ($\propto t^{-2}$)")
    ax.loglog(tr.t_s[mask], np.maximum(np.abs(pp.R_ricci_m2[mask]), 1e-200) / R_PLANCK_M2, color="#2563eb", lw=1.8, alpha=0.9, label=r"$|R_{\rm Ricci}| / R_{\rm P}$ (Trace bumps!)")
    ax.loglog(tr.t_s[mask], tr.T_gamma_K[mask] / TEMP_PLANCK_K, color="#10b981", lw=1.8, ls=":", label=r"Temp $T / T_{\rm P}$")
    ax.axhline(1.0, color="#111827", ls="-.", lw=1.2, label="Planck Wall (= 1.0)")
    ax.axvline(T_PLANCK_S, color="#ef4444", ls=":", lw=1.1)
    ax.annotate("QCD & e±\nmass bumps", xy=(1.7e-5, 1e-77), xytext=(1e-18, 1e-48),
                fontsize=7.6, color="#2563eb", arrowprops=dict(arrowstyle="->", color="#2563eb", lw=0.8))
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel("Ratio to Planck Scale")
    ax.set_title("Four Quantities Racing to Infinity (Trace vs. Tidal K)")
    ax.set_xlim(1e-46, 2e18)
    ax.set_ylim(1e-130, 1e12)
    ax.legend(loc="lower left", frameon=True, fontsize=7.2)

    ax = axes[1]
    ax.semilogx(tr.t_s[mask], pp.sec_ratio[mask], color="#7c3aed", lw=2.3, label=r"Gravity Focusing $(1 + 3w_{\rm eff})$")
    ax.axhline(0.0, color="#111827", ls="-", lw=1.0)
    ax.fill_between(tr.t_s[mask], 0.0, pp.sec_ratio[mask], where=(pp.sec_ratio[mask] > 0), color="#ef4444", alpha=0.14, label="SEC > 0 (Focusing -> Singularity)")
    ax.fill_between(tr.t_s[mask], pp.sec_ratio[mask], 0.0, where=(pp.sec_ratio[mask] < 0), color="#10b981", alpha=0.22, label="SEC < 0 (Dark Energy Repulsion Today)")
    ax.axvline(tr.t_acc_gyr * GYR_S, color="#10b981", ls="--", lw=1.2)
    ax.text(1e12, -0.78, "Only last ~6 Gyr\nviolates SEC!", fontsize=7.6, color="#059669", fontweight="bold")
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel(r"Strong Energy Term $(\rho c^2 + 3P)/\rho c^2$")
    ax.set_title("Raychaudhuri Focusing: Why Hawking Proved t = 0 Is Unavoidable")
    ax.set_xlim(1e-46, 2e18)
    ax.set_ylim(-1.1, 2.3)
    ax.legend(loc="center left", frameon=True, fontsize=7.2)

    ax = axes[2]
    t_lad = [r["t_tidal_rip_s"] for r in pp.tidal_ladder]
    y_pos = np.arange(len(pp.tidal_ladder))
    short_names = ["Earth\n(Roche)", "Human /\nSpacecraft", "Hydrogen\nAtom", "Proton\n(QCD)", "Spacetime\nPlanck Cell"]
    colors_lad = ["#0ea5e9", "#2563eb", "#f59e0b", "#ea580c", "#dc2626"]
    ax.hlines(y_pos, 1e-47, t_lad, color=colors_lad, lw=5.5, alpha=0.82)
    ax.scatter(t_lad, y_pos, color=colors_lad, s=55, zorder=5)
    for yp, tl in zip(y_pos, t_lad):
        ax.text(tl * 5.0, yp, f"t = {tl:.1e} s", va="center", fontsize=7.5, fontfamily="monospace")
    for ml in pp.thermal_melt_ladder:
        ax.axvline(ml["t_melt_s"], color="#6b7280", ls=":", lw=0.95, alpha=0.75)
    ax.text(3.0e-5, 2.7, "Quark Soup (156 MeV)", fontsize=6.9, color="#4b5563", rotation=90, va="center")
    ax.text(2.5e13, 2.7, "Atoms Melt (3000 K)", fontsize=6.9, color="#4b5563", rotation=90, va="center")
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(1e-47, 1e19)
    ax.set_xlabel("Cosmic Time t [seconds] (Left = Earlier / Stronger Tide)")
    ax.set_title("Tidal Shredding Ladder vs. Thermal Meltdown")

    fig.tight_layout()
    p1 = OUT_DIR / "fig1_curvature_blowup_and_trace_surprise.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p1.relative_to(ROOT)))

    # --- Figure 2: Heisenberg-Horizon Collision, Holographic 1-Bit & hbar Dial ---
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
    fig.suptitle(
        "Why Quantum Mechanics Forbids a Zero-Volume Point: Heisenberg Collision, 1-Bit Horizon & Dialing hbar",
        fontsize=11.5, fontweight="bold", y=1.02,
    )

    m_zoom = (tr.t_s >= 5e-46) & (tr.t_s <= 1e-39)
    ax = axes[0]
    ax.loglog(tr.t_s[m_zoom], tr.R_hubble_m[m_zoom] / L_PLANCK_M, color="#2563eb", lw=2.4, label=r"Gravity Horizon $R_H = c/H$")
    ax.loglog(tr.t_s[m_zoom], pp.lambda_compton_H_m[m_zoom] / L_PLANCK_M, color="#ec4899", lw=2.4, label=r"Quantum Fuzzy Size $\lambda_C(M_H)$")
    ax.loglog(tr.t_s[m_zoom], pp.r_curv_m[m_zoom] / L_PLANCK_M, color="#10b981", lw=1.8, ls="--", label=r"Curvature Radius $K^{-1/4}$")
    ax.loglog(tr.t_s[m_zoom], pp.l_species_m[m_zoom] / L_PLANCK_M, color="#f59e0b", lw=1.7, ls=":", label=r"Dvali Species $\sqrt{g_*}\,\ell_{\rm P}$")
    wh = pp.walls["heisenberg_horizon_clash"]
    ax.scatter([wh["t_s"]], [wh["R_hubble_m"] / L_PLANCK_M], color="#111827", s=55, zorder=6)
    ax.annotate(f"Heisenberg Clash!\nt = {wh['t_s']:.2e} s\nR_H = sqrt(2) l_P",
                xy=(wh["t_s"], wh["R_hubble_m"] / L_PLANCK_M),
                xytext=(wh["t_s"] * 2.8, 0.12),
                fontsize=7.6, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#111827", lw=0.9))
    ax.axvspan(5e-46, wh["t_s"], color="#ef4444", alpha=0.11, label="Forbidden Classical Zone")
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel(r"Physical Length / $\ell_{\rm P}$")
    ax.set_title(r"Horizon Shrinks While Quantum Wavelength Grows ($\lambda_C = R_H$)")
    ax.set_xlim(5e-46, 1e-39)
    ax.set_ylim(1e-4, 1e5)
    ax.legend(loc="lower right", frameon=True, fontsize=7.0)

    ax = axes[1]
    ax.loglog(tr.t_s[mask], pp.horizon_bits[mask], color="#7c3aed", lw=2.3, label=r"Holographic Horizon Bits $N_{\rm bits}$")
    ax.axhline(1.0, color="#dc2626", ls="-.", lw=1.2, label="1 Bit Information Floor")
    ax2 = ax.twinx()
    ax2.loglog(tr.t_s[mask], pp.foam_dg_over_g[mask], color="#f59e0b", lw=1.9, ls="--", label=r"Metric Foam $\delta g / g = \ell_{\rm P}/R_H$")
    ax2.set_ylabel(r"Quantum Spacetime Foam $\delta g / g$", color="#d97706")
    ax2.set_ylim(1e-62, 1e3)
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel("Bekenstein-Hawking Bits Inside Horizon")
    ax.set_title("Holographic Information Crash: 10^122 Bits -> 1 Bit")
    ax.set_xlim(1e-46, 2e18)
    ax.set_ylim(1e-4, 1e126)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center left", frameon=True, fontsize=7.0)

    ax = axes[2]
    hs = [r["hbar_scale"] for r in part_c["hbar_sweep"] if r["hbar_scale"] > 0]
    ts_h = [r["t_heisenberg_s"] for r in part_c["hbar_sweep"] if r["hbar_scale"] > 0]
    ax.loglog(hs, ts_h, "o-", color="#2563eb", lw=2.2, ms=6, label=r"Heisenberg Wall $t_{\rm Heis} \propto \sqrt{\hbar}$")
    ax.scatter([1.0], [wh["t_s"]], color="#dc2626", s=85, zorder=6, label=r"Our Universe ($\hbar = \hbar_0$)")
    ax.annotate(r"$\hbar \to 0$ (No QM):" + "\nWall drops to t = 0\n(Classical GR Crash!)",
                xy=(hs[0], ts_h[0]), xytext=(1e-6, 1e-44),
                fontsize=7.6, color="#ef4444", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.0))
    ax.set_xlabel(r"Quantum Fuzziness Scale $\hbar / \hbar_{\rm real}$")
    ax.set_ylabel("Wall Time Where Math Breaks [s]")
    ax.set_title(r"Turning Down $\hbar$ Erases the Quantum Wall")
    ax.legend(loc="lower right", frameon=True, fontsize=7.3)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_heisenberg_horizon_and_holography.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p2.relative_to(ROOT)))

    # --- Figure 3: Real Telescope Inflation Shield & Stage 3-5 Escapes ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1))
    fig.suptitle(
        "Real CMB + B-Mode Telescope Limits (BK18 + Planck + ACT + SPT + DESI) & Singularity Escapes",
        fontsize=11.8, fontweight="bold", y=1.02,
    )

    ax = axes[0]
    m_early = (tr.t_s >= 1e-45) & (tr.t_s <= 1e-34)
    ax.loglog(tr.t_s[m_early], pp.K_m4[m_early] / K_PLANCK_M4, color="#111827", lw=2.5, label=r"Classical GR Radiation Rewind ($K \propto t^{-4}$)")
    spa = part_b["inflation_shield"]["observational_limits_95cl"]["SPA_BK18_DESI2"]
    staro = part_b["inflation_shield"]["model_benchmarks"]["Starobinsky_R2 (Cycle 5 Benchmark)"]
    sym0 = part_b["inflation_shield"]["model_benchmarks"]["SYM0_Arctan2 (Cycle 5 Best 0p)"]
    ax.axhline(1.0, color="#dc2626", ls="-.", lw=1.4, label=r"Planck Curvature Wall ($K = K_{\rm P}$)")
    ax.axhline(spa["K_over_K_planck"], color="#7c3aed", ls="--", lw=1.8,
               label=f"SPA+BK18+DESI2 95% Limit (r < {spa['r_005']:.3f})")
    ax.axhline(sym0["K_over_K_planck"], color="#2563eb", ls=":", lw=1.6, label="Cycle 5 SYM0_Arctan2 (r = 0.0116)")
    ax.axhline(staro["K_over_K_planck"], color="#10b981", ls=":", lw=1.6, label=r"Starobinsky $R^2$ (r = 0.0036)")
    ax.axhspan(spa["K_over_K_planck"], 1e8, color="#7c3aed", alpha=0.10, label="Excluded by Real B-Modes (If Pure Rad!)")
    ax.scatter([spa["t_rad_shield_s"]], [spa["K_over_K_planck"]], color="#7c3aed", s=60, zorder=6)
    ax.annotate("20+ Decades Curvature Gap!\nRadiation MUST give way\nto Stage 3-5 Pre-Bang Physics",
                xy=(spa["t_rad_shield_s"], spa["K_over_K_planck"]),
                xytext=(4e-45, 1e-13),
                fontsize=7.8, fontweight="bold", color="#5b21b6",
                arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0))
    ax.set_xlabel("Cosmic Time t [seconds]")
    ax.set_ylabel(r"Kretschmann Curvature $K / K_{\rm P}$")
    ax.set_title("Observational Inflation Shield Blocks the Planck Crash")
    ax.set_xlim(1e-45, 1e-34)
    ax.set_ylim(1e-28, 1e6)
    ax.legend(loc="lower left", frameon=True, fontsize=7.0)

    ax = axes[1]
    lqc = part_c["escape_previews"]["lqc_radiation_bounce"]
    t_lqc = np.asarray(lqc["t_s"]) / T_PLANCK_S
    rho_lqc = np.asarray(lqc["rho_over_rho_planck"])
    t_pos = np.geomspace(0.08, 15.0, 200)
    rho_class = [pp.sample_at_time_s(tp_v * T_PLANCK_S)["rho_over_rho_planck_eff"] for tp_v in t_pos]
    ax.plot(t_pos, rho_class, color="#dc2626", lw=2.3, ls="--", label="Classical GR (Blows up -> Inf at t = 0)")
    ax.plot(t_lqc, rho_lqc, color="#2563eb", lw=2.5, label=r"Stage 4 Teaser: LQC Quantum Bounce ($\rho_{\max} = 0.41\,\rho_{\rm P}$)")
    ax.axhline(spa["rho_over_rho_planck"], color="#7c3aed", ls=":", lw=1.5, label=r"Stage 3/5 Inflation Plateau ($\sim 10^{-11}\,\rho_{\rm P}$)")
    ax.axvline(0.0, color="#111827", ls="-", lw=0.9, alpha=0.5)
    ax.set_xlabel(r"Cosmic Time Around Bounce  $t / t_{\rm P}$  (Left = Pre-Bang Collapse)")
    ax.set_ylabel(r"Energy Density $\rho / \rho_{\rm P}$")
    ax.set_title("Preview of Stages 3-5: Three Ways Out of the Wall")
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(0.0, 1.35)
    ax.legend(loc="upper left", frameon=True, fontsize=7.3)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_real_data_inflation_shield_and_escapes.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p3.relative_to(ROOT)))

    # --- Figure 4: 4-Pronged Adversarial Red-Team Singularity Audit ---
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))
    fig.suptitle(
        "Stage 2 Red-Team Skeptic Battery: Coordinate Mirage, Curvature Bounce No-Go, Real-Data Posterior & QG Cutoffs",
        fontsize=11.6, fontweight="bold", y=1.01,
    )

    # D1: Coordinate invariance (e-folds N vs K/KP & remaining proper time)
    ax = axes[0, 0]
    d1 = part_d["d1_coordinate_invariance"]
    Ns = [r["N_efolds_ln_a"] for r in d1]
    Ks = [r["K_over_K_planck"] for r in d1]
    ax.semilogy(Ns, Ks, "o-", color="#dc2626", lw=2.2, ms=6, label=r"Invariant $K(N) / K_{\rm P}$")
    ax.axhline(1.0, color="#111827", ls="-.", lw=1.1, label="Planck Wall = 1.0")
    ax.invert_xaxis()
    ax.set_xlabel(r"e-Fold Coordinate $N = \ln(a)$  (Stretches $t=0 \to -\infty$)")
    ax.set_ylabel(r"Coordinate-Invariant Kretschmann $K / K_{\rm P}$")
    ax.set_title("D1: Not a Coordinate Mirage — K Still Explodes Even as N -> -inf")
    ax.text(-28, 1e-45, "Proper clock back from today\nconverges to 13.797 Gyr\n(geodesically incomplete!)",
            fontsize=7.6, bbox=dict(boxstyle="round,pad=0.35", facecolor="#f9fafb", edgecolor="#d1d5db"))
    ax.legend(loc="lower left", frameon=True)

    # D2: Classical Curvature Bounce No-Go (Radiation vs Curvature across a)
    ax = axes[0, 1]
    a_d2 = tr.a[tr.a >= 1e-32]
    rad_d2 = np.interp(a_d2, tr.a, tr.frac_r * tr.H_s ** 2)
    curv_95 = 0.0010 * ((68.319 / MPC_KM) ** 2) / (a_d2 ** 2)
    ax.loglog(a_d2, rad_d2, color="#f59e0b", lw=2.3, label=r"Radiation Gravity $H^2_{\rm rad}$ ($\propto a^{-4}$)")
    ax.loglog(a_d2, curv_95, color="#6366f1", lw=2.2, ls="--", label=r"95% CL Max Closed Curvature $|\Omega_k|H_0^2/a^2$ ($0.0010$)")
    ax.annotate("63.3 orders of magnitude\ntoo weak to bounce!",
                xy=(1e-31, 1e54), xytext=(1e-25, 1e20),
                fontsize=7.8, fontweight="bold", color="#4338ca",
                arrowprops=dict(arrowstyle="<->", color="#4338ca", lw=1.0))
    ax.set_xlabel("Scale Factor a(t)  (Left = Earlier)")
    ax.set_ylabel(r"Friedmann Term Contribution [$\mathrm{s}^{-2}$]")
    ax.set_title("D2: Real DESI2+Planck Curvature Bound Kills Classical Bounce")
    ax.legend(loc="lower left", frameon=True, fontsize=7.3)

    # D3: Real-Data Posterior on Wall & Shield Scales (bar/errorbar across recipes)
    ax = axes[1, 0]
    d2r = part_d["d2_recipe_wall_comparison"]
    rec_keys = ["Planck18_LCDM", "DESI2_Planck_PP_LCDM", "SR_Best_1p_DE", "SH0ES_HighH0", "Closed_95CL", "EdS_MatterOnly"]
    rec_lbls = ["Planck18", "DESI2+PP", "SR_Best_1p", "SH0ES", "Closed 95%", "EdS (NoDE)"]
    R_ums = [d2r[k]["R_obs_at_K_wall_m"] * 1e6 for k in rec_keys]
    post_r = part_d["d3_mcmc_posterior_walls"]["R_obs_at_K_wall_um"]
    ax.bar(rec_lbls, R_ums, color=["#2563eb", "#0ea5e9", "#7c3aed", "#f59e0b", "#6366f1", "#ef4444"], alpha=0.85)
    ax.axhspan(post_r["p16"], post_r["p84"], color="#0ea5e9", alpha=0.22, label=f"MCMC 68% Band: {post_r['median']:.2f} um")
    ax.set_ylabel(r"Observable Radius at Planck Wall $R_{\rm obs}$ [$\mu$m]")
    ax.set_title("D3: Real-Data Wall Size Invariance Across Recipes & MCMC")
    ax.set_ylim(0, 21.5)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.legend(loc="upper right", frameon=True)

    # D4: QG Cutoff Ladder Sensitivity
    ax = axes[1, 1]
    d4 = part_d["d4_cutoff_and_gstar_sensitivity"]
    lbl4 = ["Planck K\n(1.0 M_P)", "Heisenberg\nClash", "Dvali 107-\nSpecies", "Const-g*\n(Naive)", "Real BK18\nShield"]
    t4 = [r["t_s"] for r in d4]
    y4 = np.arange(len(d4))
    cols4 = ["#dc2626", "#ec4899", "#f59e0b", "#6b7280", "#7c3aed"]
    ax.hlines(y4, 1e-45, t4, color=cols4, lw=6.0, alpha=0.85)
    ax.scatter(t4, y4, color=cols4, s=60, zorder=5)
    for yv, tv, r in zip(y4, t4, d4):
        ax.text(tv * 2.5, yv, f"t={tv:.2e} s ({r['T_GeV']:.1e} GeV)", va="center", fontsize=7.2, fontfamily="monospace")
    ax.set_xscale("log")
    ax.set_yticks(y4)
    ax.set_yticklabels(lbl4, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(1e-45, 5e-32)
    ax.set_xlabel("Breakdown Time t [seconds]")
    ax.set_title("D4: When Does Math Break? (QG Cutoffs vs. Telescope Shield)")

    fig.tight_layout()
    p4 = OUT_DIR / "fig4_redteam_singularity_audit.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p4.relative_to(ROOT)))

    return figs


# =============================================================================
# Main Execution
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Hitting the Singularity Wall")
    parser.add_argument("--quick", action="store_true", help="Run faster MCMC settings for verification")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=" * 72)
    print("COSMIC ENGINE — STAGE 2: HITTING THE SINGULARITY WALL (exp11)")
    print("=" * 72)

    recipes = CosmicRecipe.standard_recipes()
    trajs = {
        k: rewind_universe(r, a_min=1.0e-34, a_max=1.5, n_pts=16000)
        for k, r in recipes.items()
    }
    profiles = {k: compute_singularity_wall_profile(tr) for k, tr in trajs.items()}

    part_a = run_part_a(profiles)
    part_b = run_part_b(profiles)
    part_c = run_part_c(profiles, part_b)
    part_d = run_part_d(profiles, part_b, quick=args.quick)
    figs = generate_figures(profiles, part_a, part_b, part_c, part_d)

    toy_profiles = {
        k: profiles[k]
        for k in ["Planck18_LCDM", "DESI2_Planck_PP_LCDM", "SR_Best_1p_DE", "EdS_MatterOnly"]
    }
    toy_payload = export_stage2_toy_payload(
        toy_profiles,
        part_b["inflation_shield"],
        part_c["escape_previews"],
    )
    _save_json(OUT_DIR / "toy_payload.json", toy_payload)

    runtime_s = time.perf_counter() - t0
    scorecard = {
        "experiment": "exp11_singularity_wall",
        "mission_stage": "Stage 2 — Hitting the Singularity Wall",
        "quick_mode": bool(args.quick),
        "runtime_sec": round(runtime_s, 2),
        "figures": figs,
        "part_a_curvature_and_raychaudhuri": part_a,
        "part_b_quantum_walls_and_inflation_shield": part_b,
        "part_c_hbar_sweep_and_escape_previews": part_c,
        "part_d_red_team_battery": part_d,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\nCompleted exp11 in {runtime_s:.2f} s. Results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
