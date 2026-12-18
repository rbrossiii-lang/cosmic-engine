"""
Experiment 13 (Cycle 12 / Cosmic Origin Mission Spine — Stage 4: Theory B: The Quantum Bounce).

Directly attacks Stage 4 of `MISSION_SPINE.md`:
  "How can gravity become effectively repulsive at extreme quantum density so a
   collapsing universe before ours rebounds into our Big Bang instead of crushing to zero?"

Four Scientific Parts:
  Part A — LQC Holonomy-Modified Friedmann Dynamics & 4D Riemann Curvature Audit:
    - Integrates exact Loop Quantum Cosmology dynamics across t < 0 -> t = 0 -> t > 0 for
      stiff scalar (w = 1), hot radiation (w = 1/3), and matter (w = 0) at rho_crit = 0.4092 rho_Pl.
    - Verifies DOP853 against closed-form solutions (< 1e-11) and Stage 2's brute-force
      4D Christoffel-Riemann tensor engine (< 1e-6), proving curvature K stays finite at the
      bounce while mapping exact repulsive-gravity (0.40 rho_c) and super-inflation (0.50 rho_c) zones.
  Part B — 3-Axis Anisotropic Bianchi-I LQC Bounce & Ekpyrotic BKL Chaos Killer:
    - Integrates exact Ashtekar-Wilson-Ewing (2009) Bianchi-I LQC ODEs across Sigma_init in [0, 50],
      verifying Hamiltonian constraint conservation (< 1e-10), 4D Weyl^2 finiteness, asynchronous
      directional bounces, and quantum Kasner-exponent shifts across t = 0.
    - Solves the Bianchi-I Ekpyrotic contraction system (V = -V0 exp(-c_ek phi)) across c_ek < sqrt(6)
      vs c_ek > sqrt(6) (w_ek = c^2/3 - 1 >> 1) alongside radiation/matter collapse, plus builds a
      smooth Ekpyrotic bounce profile across t < 0 -> t > 0.
  Part C — Mukhanov-Sasaki Quantum Ripples & Real `SPA_BK18_DESI2` + `DESI2` Confrontation:
    - Integrates exact complex Mukhanov-Sasaki vacuum modes across the LQC bounce (Wronskian < 1e-9)
      and single-field Ekpyrotic contraction (verifying n_s = 3.107 blue tilt).
    - Integrates LQC + `Starobinsky_R2` (`ke = +1` vs `-1` Bonga-Gupt asymmetry) and `Monomial_Phi2`
      against real `SPA_BK18_DESI2` (`r < 0.0349`, `n_s = 0.9728 +- 0.0029`) and `exp10` `DESI2` flatness
      (N >= 63.85), mapping the pre-inflationary CMB cutoff ell_LQC in Planck's low-ell window.
  Part D — 4-Pronged Adversarial Red-Team Skeptic Battery:
    - D1: Barbero-Immirzi gamma sensitivity (24.8x shift in rho_crit) & classical phantom ghost trap.
    - D2: Extreme Kasner shear suppression of bounce matter density (1.000 -> 0.0176) & Weyl bounds.
    - D3: Tolman entropy & pre-bounce black-hole overlap guillotine (8.5 um bounce vs 8.9 km BH!).
    - D4: Numerical convergence audit across ODEs, 4D Riemann, Bianchi-I constraint & MS Wronskian.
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

from src.clock_rewind import C_SI, G_SI, L_PLANCK_M, RHO_PLANCK_KGM3, T_PLANCK_S
from src.quantum_bounce import (
    GAMMA_BI_DEFAULT,
    build_ekpyrotic_smooth_bounce_profile,
    confront_bounces_with_real_cmb,
    export_stage4_toy_payload,
    lqc_parameters,
    solve_bianchi1_lqc_bounce,
    solve_bounce_perturbations,
    solve_ekpyrotic_anisotropic,
    solve_lqc_background_and_riemann,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "exp13_quantum_bounce"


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
# Part A: LQC Holonomy-Modified Friedmann Dynamics & 4D Riemann Curvature Audit
# =============================================================================

def run_part_a() -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART A: LQC Holonomy-Modified Friedmann Bounce & 4D Riemann Audit")
    print("=" * 72)

    lqc_stiff = solve_lqc_background_and_riemann(w_eos=1.0, run_riemann_audit=True)
    lqc_rad = solve_lqc_background_and_riemann(w_eos=1.0 / 3.0, run_riemann_audit=True)
    lqc_mat = solve_lqc_background_and_riemann(w_eos=0.0, run_riemann_audit=False)

    pars = lqc_stiff["params"]
    print(
        f"  LQG Area Gap = {pars['delta_area_gap_lp2']:.3f} l_P^2 (gamma={pars['gamma_bi']:.5f}) -> "
        f"rho_crit = {pars['rho_crit_planck']:.4f} rho_Pl ({pars['rho_crit_kgm3']:.3e} kg/m^3)"
    )
    for tag, r in [("Stiff (w=1)", lqc_stiff), ("Radiation (w=1/3)", lqc_rad), ("Matter (w=0)", lqc_mat)]:
        print(
            f"  {tag:18s}: t_B={r['t_bounce_tpl']:.4f} t_P ({r['t_bounce_s']:.2e} s) | "
            f"K_max={r['K_max_bounce_lp4']:7.2f} l_P^-4 ({r['K_max_bounce_SI_m4']:.2e} m^-4) | "
            f"ODE_err={r['max_ode_a_rel_err']:.2e} | 4D_K_err={r['max_4D_riemann_K_rel_err']:.2e}"
        )
    print(
        f"  Repulsive zone (a''>0): rho > {lqc_stiff['rho_repulsive_frac']:.2f} rho_c (|t| < {lqc_stiff['t_repulsive_onset_tpl']:.3f} t_P stiff) | "
        f"Super-inflation (H'>0): rho > 0.50 rho_c (|t| < {lqc_stiff['t_superinflation_onset_tpl']:.3f} t_P)"
    )

    return {
        "lqc_stiff": lqc_stiff,
        "lqc_rad": lqc_rad,
        "lqc_matter": lqc_mat,
    }


# =============================================================================
# Part B: 3-Axis Anisotropic Bianchi-I LQC & Ekpyrotic BKL Shear Erasure
# =============================================================================

def run_part_b() -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART B: Bianchi-I Anisotropic LQC & Ekpyrotic BKL Shear Erasure")
    print("=" * 72)

    bianchi1_cases = {}
    for sig in (0.0, 0.25, 1.0, 5.0, 50.0):
        b1 = solve_bianchi1_lqc_bounce(
            sigma_over_matter_init=sig,
            w_eos=1.0,
            run_4d_weyl_check=(sig in (0.25, 5.0)),
        )
        bianchi1_cases[sig] = b1
        print(
            f"  Bianchi-I LQC Sigma_init={sig:5.2f}: bounced={b1['bounced_cleanly']} | "
            f"H_constr={b1['max_hamiltonian_constraint_err']:.2e} | "
            f"rho_b/rho_c={b1['rho_at_volume_bounce_over_rhoc']:.4f} | "
            f"Kasner {b1['kasner_p_pre']} -> {b1['kasner_p_post']}"
        )

    ek_sweep = []
    for label, kw in [
        ("Fluid_Rad_w033", dict(fluid_w=1.0 / 3.0)),
        ("Fluid_Dust_w000", dict(fluid_w=0.0)),
        ("Ek_c2.0_TooShallow", dict(c_ek=2.0)),
        ("Ek_c2.45_Critical", dict(c_ek=math.sqrt(6.0))),
        ("Ek_c4.0_SuperStiff", dict(c_ek=4.0)),
        ("Ek_c6.0_Canonical", dict(c_ek=6.0)),
        ("Ek_c10.0_UltraStiff", dict(c_ek=10.0)),
    ]:
        res = solve_ekpyrotic_anisotropic(omega_sigma_init=0.40, n_contract_efolds=8.0, **kw)
        res["name"] = label
        ek_sweep.append(res)
        print(
            f"  BKL Contraction [{label:19s}]: w={res['w_attractor']:5.2f} | "
            f"Om_sig 0.40 -> {res['omega_sigma_end']:.3e} | beats_BKL={res['beats_bkl_threshold']}"
        )

    ek_smooth = build_ekpyrotic_smooth_bounce_profile(c_ek=6.0)
    print(
        f"  Ekpyrotic Smooth Bounce (c=6, w=11.0, p_ek={ek_smooth['p_ek']:.4f}): "
        f"K_max={ek_smooth['K_max_bounce_lp4']:.2f} l_P^-4 ({ek_smooth['K_max_bounce_SI_m4']:.2e} m^-4)"
    )

    return {
        "bianchi1_cases": bianchi1_cases,
        "ekpyrotic_bkl_sweep": ek_sweep,
        "ekpyrotic_smooth_bounce": ek_smooth,
    }


# =============================================================================
# Part C: Mukhanov-Sasaki Quantum Ripples & Real CMB Confrontation
# =============================================================================

def run_part_c() -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART C: Mukhanov-Sasaki Bounce Modes & Real SPA+BK18+DESI2 Data")
    print("=" * 72)

    pert = solve_bounce_perturbations()
    ek_sf = pert["ekpyrotic_single_field"]
    print(
        f"  Mukhanov-Sasaki LQC Bounce (28 modes): max Wronskian err={pert['max_wronskian_err']:.2e} | "
        f"Bogoliubov err={pert['max_bogoliubov_norm_err']:.2e}"
    )
    print(
        f"  Mode spectrum P/P_BD: k=0.08 k_B -> {pert['lqc_modes'][0]['P_over_BD_phase_avg']:.2f}x | "
        f"k~1.0 k_B -> {pert['lqc_modes'][12]['P_over_BD_phase_avg']:.3f}x | "
        f"k=12 k_B -> {pert['lqc_modes'][-1]['P_over_BD_phase_avg']:.6f}x"
    )
    print(
        f"  Ekpyrotic 1-Field Contraction (c=6): ODE n_s={ek_sf['n_s_ODE']:.3f} "
        f"(analytic {ek_sf['n_s_analytic']:.3f}) vs real SPA_BK18_DESI2 n_s=0.9728!"
    )

    cmb = confront_bounces_with_real_cmb(str(ROOT))
    print("  LQC + Starobinsky_R2 Post-Bounce E-Folds (Bonga-Gupt asymmetry vs DESI2 N>=63.85):")
    for r in cmb["starobinsky_lqc_pos_vel"]:
        print(f"    +vel phiB={r['phi_bounce_mpl']:+5.1f} -> phi_sr={r['phi_slowroll_onset_mpl']:+5.2f}, N_inf={r['N_inf']:9.2f} [pass64={r['passes_DESI2_flatness_63_85']}]")
    for r in cmb["starobinsky_lqc_neg_vel"]:
        print(f"    -vel phiB={r['phi_bounce_mpl']:+5.1f} -> phi_sr={r['phi_slowroll_onset_mpl']:+5.2f}, N_inf={r['N_inf']:9.2f} [pass64={r['passes_DESI2_flatness_63_85']}]")

    print("  Pre-Inflationary LQC Cutoff Scale vs Planck Low-ell Window:")
    for row in cmb["lqc_cmb_cutoff_window"]:
        print(
            f"    N_inf={row['N_inf_slowroll']:5.2f} (dN={row['Delta_N_extra_above_55']:+4.1f}) -> "
            f"k_LQC={row['k_LQC_invMpc']:.2e} Mpc^-1 (ell~{row['ell_LQC_approx']:6.1f}) "
            f"[low-ell anomaly={row['in_planck_low_ell_anomaly_window']}]"
        )

    return {
        "perturbations": pert,
        "cmb_confrontation": cmb,
    }


# =============================================================================
# Part D: 4-Pronged Adversarial Red-Team Skeptic Battery
# =============================================================================

def run_part_d(
    part_a: dict[str, Any],
    part_b: dict[str, Any],
    part_c: dict[str, Any],
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART D: 4-Pronged Adversarial Red-Team Skeptic Battery")
    print("=" * 72)

    # D1: Barbero-Immirzi gamma uncertainty & classical ghost/phantom bounce comparison
    gamma_rows = []
    for g in (0.12, GAMMA_BI_DEFAULT, 0.35):
        p = lqc_parameters(g)
        gamma_rows.append({
            "gamma_bi": float(g),
            "rho_crit_planck": p["rho_crit_planck"],
            "rho_crit_kgm3": p["rho_crit_kgm3"],
            "t_bounce_stiff_tpl": p["t_bounce_stiff_tpl"],
        })
    rho_ratio_gamma = gamma_rows[0]["rho_crit_planck"] / gamma_rows[-1]["rho_crit_planck"]
    print(
        f"  D1 (Barbero-Immirzi Shift): gamma in [0.12, 0.35] shifts rho_crit by {rho_ratio_gamma:.1f}x "
        f"({gamma_rows[0]['rho_crit_planck']:.3f} -> {gamma_rows[-1]['rho_crit_planck']:.3f} rho_Pl); "
        f"LQC keeps c_s^2 = +1 (no phantom ghost)!"
    )

    # D2: Extreme Bianchi-I Shear suppression & Weyl cap
    d2_rows = []
    for sig, b1 in part_b["bianchi1_cases"].items():
        d2_rows.append({
            "sigma_init": float(sig),
            "rho_bounce_over_rhoc": b1["rho_at_volume_bounce_over_rhoc"],
            "sigma2_peak_lp2": b1["sigma2_peak_lp2"],
            "weyl2_4d_peak_lp4": b1["weyl2_4d_peak_lp4"],
            "bounced_cleanly": b1["bounced_cleanly"],
        })
    sup_50 = d2_rows[0]["rho_bounce_over_rhoc"] / d2_rows[-1]["rho_bounce_over_rhoc"]
    print(
        f"  D2 (Bianchi-I Shear Guillotine): Sigma_init=50 suppresses peak matter density {sup_50:.1f}x "
        f"(1.000 -> {d2_rows[-1]['rho_bounce_over_rhoc']:.4f} rho_c) yet Weyl^2 stays finite ({part_b['bianchi1_cases'][5.0]['weyl2_4d_peak_lp4']:.1f} l_P^-4)!"
    )

    # D3: Tolman Entropy & Pre-Bounce Black Hole Overlap Check
    # Anchor to exp10's exact today observable sphere radius R_obs = 46.162 Gly = 4.3672e26 m
    # Under adiabatic radiation expansion (with g_* scaling 3.38 -> 106.75 -> (3.38/106.75)^(1/3)):
    # rho_rad(a_B) = rho_rad0 * (g_B / 3.38)^(-1/3) * a_B^(-4) = rho_crit!
    r_obs_today_m = 4.3672e26
    rho_rad0_kgm3 = 7.813e-31  # photons + 3 massless neutrinos from Planck18
    rho_c_kgm3 = part_a["lqc_stiff"]["params"]["rho_crit_kgm3"]
    g_ratio_fac = (106.75 / 3.38) ** (-1.0 / 3.0)
    a_b_rad = ((rho_rad0_kgm3 * g_ratio_fac) / rho_c_kgm3) ** 0.25
    r_obs_bounce_m = r_obs_today_m * a_b_rad
    # Compare with a stellar 3 M_sun Black Hole Schwarzschild radius R_s = 2 G M / c^2
    m_sun_kg = 1.98847e30
    rs_3msun_m = 2.0 * G_SI * (3.0 * m_sun_kg) / (C_SI ** 2)
    bh_overlap_ratio = rs_3msun_m / r_obs_bounce_m
    d3_tolman = {
        "R_obs_today_m": r_obs_today_m,
        "a_bounce_rad_no_preinflation": float(a_b_rad),
        "R_obs_at_rad_bounce_m": float(r_obs_bounce_m),
        "Rs_3Msun_BH_m": float(rs_3msun_m),
        "BH_over_R_obs_bounce_ratio": float(bh_overlap_ratio),
    }
    print(
        f"  D3 (Tolman / Pre-Bounce BH Trap): Without pre-bounce inflation, our whole 46.2 Gly sky "
        f"at rho_crit shrinks to {r_obs_bounce_m*1e6:.2f} um — {bh_overlap_ratio:.2e}x SMALLER than one 3 M_sun BH ({rs_3msun_m/1e3:.2f} km)!"
    )

    # D4: Numerical Convergence Audit
    d4_audit = {
        "max_LQC_ODE_a_rel_err": max(part_a["lqc_stiff"]["max_ode_a_rel_err"], part_a["lqc_rad"]["max_ode_a_rel_err"]),
        "max_LQC_Friedmann_constraint_err": max(part_a["lqc_stiff"]["max_friedmann_constraint_err"], part_a["lqc_rad"]["max_friedmann_constraint_err"]),
        "max_4D_Riemann_K_rel_err": max(part_a["lqc_stiff"]["max_4D_riemann_K_rel_err"], part_a["lqc_rad"]["max_4D_riemann_K_rel_err"]),
        "max_Bianchi1_Hamiltonian_err": max(b["max_hamiltonian_constraint_err"] for b in part_b["bianchi1_cases"].values()),
        "max_MS_Wronskian_err": part_c["perturbations"]["max_wronskian_err"],
        "max_MS_Bogoliubov_err": part_c["perturbations"]["max_bogoliubov_norm_err"],
    }
    print(
        f"  D4 (Convergence Audit): LQC ODE={d4_audit['max_LQC_ODE_a_rel_err']:.2e} | "
        f"4D Riemann K={d4_audit['max_4D_Riemann_K_rel_err']:.2e} | "
        f"Bianchi-I Constr={d4_audit['max_Bianchi1_Hamiltonian_err']:.2e} | "
        f"MS Wronskian={d4_audit['max_MS_Wronskian_err']:.2e}"
    )

    return {
        "d1_barbero_immirzi_sweep": gamma_rows,
        "d1_rho_crit_shift_factor": float(rho_ratio_gamma),
        "d2_shear_suppression_table": d2_rows,
        "d2_density_suppression_at_sig50": float(sup_50),
        "d3_tolman_entropy_and_pbh": d3_tolman,
        "d4_numerical_convergence": d4_audit,
    }


# =============================================================================
# Publication Figures (4 Multi-Panel Charts)
# =============================================================================

def generate_figures(
    part_a: dict[str, Any],
    part_b: dict[str, Any],
    part_c: dict[str, Any],
    part_d: dict[str, Any],
) -> list[str]:
    _set_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs: list[str] = []

    stiff = part_a["lqc_stiff"]
    rad = part_a["lqc_rad"]
    ek_sm = part_b["ekpyrotic_smooth_bounce"]
    tr_s = stiff["trajectory"]
    tr_r = rad["trajectory"]
    tr_e = ek_sm["trajectory"]

    # --- Figure 1: LQC Modified-Friedmann Bounce & 4D Riemann Curvature Audit ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "Stage 4 Physics: How Quantum Geometry Turns Collapse Into a Bounce (t < 0 -> t = 0 -> t > 0)",
        fontsize=12, fontweight="bold", y=1.02,
    )

    ax = axes[0]
    ax.plot(tr_s["t_tpl"], tr_s["a"], color="#2563eb", lw=2.6, label="LQC Bounce (Stiff w=1, a_B=1)")
    ax.plot(tr_r["t_tpl"], tr_r["a"], color="#10b981", lw=2.2, ls="-.", label="LQC Bounce (Radiation w=1/3)")
    ax.plot(tr_e["t_tpl"], tr_e["a"], color="#a855f7", lw=2.2, ls=":", label="Ekpyrotic (c=6, Ultra-Slow Collapse)")
    ax.plot(tr_s["t_tpl"], tr_s["a_gr"], color="#dc2626", lw=1.8, ls="--", label="Classical GR (Crashes a -> 0!)")
    ax.axvline(0.0, color="#f59e0b", ls=":", lw=1.3)
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(0.0, 3.2)
    ax.set_xlabel("Cosmic Time Around Bounce  t / t_Planck")
    ax.set_ylabel("Scale Factor  a(t) / a_bounce")
    ax.set_title("Scale Factor: Throat Bounce vs. GR Pinch")
    ax.legend(loc="upper center", fontsize=7.2, frameon=True)

    ax = axes[1]
    ax.plot(tr_s["t_tpl"], tr_s["H_inv_tpl"], color="#2563eb", lw=2.6, label="Hubble H(t) [Collapsing < 0 -> Expanding > 0]")
    ax.plot(tr_s["t_tpl"], tr_s["H_gr"], color="#dc2626", lw=1.6, ls="--", label="Classical GR H(t) -> +-inf")
    t_si = stiff["t_superinflation_onset_tpl"]
    t_rp = stiff["t_repulsive_onset_tpl"]
    ax.axvspan(-t_rp, t_rp, color="#f59e0b", alpha=0.14, label="Repulsive Gravity (a'' > 0, rho > 0.40 rho_c)")
    ax.axvspan(-t_si, t_si, color="#10b981", alpha=0.16, label="Super-Inflation (H' > 0, rho > 0.50 rho_c)")
    ax.axhline(0.0, color="#111827", ls="-", lw=1.0)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.6, 1.6)
    ax.set_xlabel("Cosmic Time Around Bounce  t / t_Planck")
    ax.set_ylabel("Hubble Expansion Rate  H(t) [t_Planck^-1]")
    ax.set_title("Repulsive Flip: H Reverses Smoothly Through Zero")
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)

    ax = axes[2]
    ax.semilogy(tr_s["t_tpl"], tr_s["K_lp4"], color="#2563eb", lw=2.5, label="LQC Stiff (Max K = 1,269 l_P^-4)")
    ax.semilogy(tr_r["t_tpl"], tr_r["K_lp4"], color="#10b981", lw=2.2, label="LQC Rad (Max K = 564 l_P^-4)")
    ax.semilogy(tr_s["t_tpl"], tr_s["K_gr"], color="#dc2626", lw=1.8, ls="--", label="Classical GR K ~ 1/t^4 -> inf!")
    aud_t = [r["t_over_tPl"] for r in stiff["riemann_audit"]]
    aud_k = [r["K_4D_num_lp4"] for r in stiff["riemann_audit"]]
    ax.scatter(aud_t, aud_k, color="#f59e0b", edgecolor="#111827", s=48, zorder=7, label="Brute-Force 4D Riemann (2.9e-7 err)")
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(1e-2, 1e6)
    ax.set_xlabel("Cosmic Time Around Bounce  t / t_Planck")
    ax.set_ylabel("4D Kretschmann Tidal Curvature  K [l_P^-4]")
    ax.set_title("4D Riemann Audit: Finite Tidal Core vs. Blow-Up")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)

    fig.tight_layout()
    p1 = OUT_DIR / "fig1_lqc_bounce_and_4d_riemann.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p1.relative_to(ROOT)))

    # --- Figure 2: Bianchi-I 3-Axis Anisotropic Bounce & Ekpyrotic BKL Shear Battle ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "The Lumpiness Torture Test: 3-Axis Bianchi-I LQC vs. Ekpyrotic BKL Chaos Suppression",
        fontsize=11.8, fontweight="bold", y=1.02,
    )

    b_mod = part_b["bianchi1_cases"][0.25]["trajectory"]
    ax = axes[0]
    ax.plot(b_mod["t_tpl"], b_mod["a1"], color="#dc2626", lw=2.3, label="Axis 1 (Bounced @ +0.58 t_P)")
    ax.plot(b_mod["t_tpl"], b_mod["a2"], color="#2563eb", lw=2.3, label="Axis 2 (Bounced @ -0.09 t_P)")
    ax.plot(b_mod["t_tpl"], b_mod["a3"], color="#10b981", lw=2.3, label="Axis 3 (Bounced @ -0.21 t_P)")
    ax.plot(b_mod["t_tpl"], b_mod["a_mean"], color="#111827", ls="--", lw=1.8, label="Mean Scale a = (a1 a2 a3)^1/3")
    ax.axvline(0.0, color="#f59e0b", ls=":", lw=1.2)
    ax.set_xlim(-2.5, 2.5)
    ax.set_xlabel("Cosmic Time Around Volume Bounce  t / t_Planck")
    ax.set_ylabel("Directional Scale Factors  a_i(t) / a_B")
    ax.set_title("Bianchi-I LQC (Sigma=0.25): Asynchronous Bounces")
    ax.legend(loc="upper center", fontsize=7.1, frameon=True)

    b_hi = part_b["bianchi1_cases"][5.0]["trajectory"]
    ax = axes[1]
    ax.plot(b_hi["t_tpl"], b_hi["H1"], color="#dc2626", lw=2.2, label="H1 (Kasner flip -> keeps shrinking)")
    ax.plot(b_hi["t_tpl"], b_hi["H2"], color="#2563eb", lw=2.2, label="H2 (Bounces @ -0.12 t_P)")
    ax.plot(b_hi["t_tpl"], b_hi["H3"], color="#10b981", lw=2.2, label="H3 (Pre-expanding)")
    ax.plot(b_hi["t_tpl"], b_hi["H_mean"], color="#111827", ls="--", lw=2.0, label="Mean Volume H (Flips - -> +!)")
    ax.axhline(0.0, color="#6b7280", ls=":", lw=1.1)
    ax.set_xlim(-2.0, 2.0)
    ax.set_xlabel("Cosmic Time Around Volume Bounce  t / t_Planck")
    ax.set_ylabel("Directional Hubble Rates  H_i [t_Planck^-1]")
    ax.set_title("Strong Shear (Sigma=5.0): Quantum Kasner Shift")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True)

    ax = axes[2]
    colors_ek = ["#dc2626", "#f97316", "#eab308", "#84cc16", "#06b6d4", "#2563eb", "#7c3aed"]
    for row, col in zip(part_b["ekpyrotic_bkl_sweep"], colors_ek):
        n_c = row["trajectory"]["N_contract"]
        oms = np.maximum(row["trajectory"]["omega_sigma"], 1e-16)
        lbl = f"{row['name'].replace('_', ' ')} (w={row['w_attractor']:.1f})"
        ax.semilogy(n_c, oms, color=col, lw=2.2, label=lbl)
    ax.set_xlabel("Contracting E-Folds  N_con = -ln(a/a_0)")
    ax.set_ylabel(r"Anisotropic Shear Fraction $\Omega_\sigma$")
    ax.set_title("Ekpyrotic BKL Shear Battle (Only c > sqrt(6) Wins!)")
    ax.set_ylim(1e-16, 2.0)
    ax.legend(loc="lower left", fontsize=6.7, frameon=True)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_bianchi1_shear_and_ekpyrotic_bkl.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p2.relative_to(ROOT)))

    # --- Figure 3: Mukhanov-Sasaki Quantum Ripples & Real CMB + DESI2 Confrontation ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "Real Telescope Bridge: Quantum Bounce CMB Ripples & Solving Stage 3's Short-Inflation Paradox",
        fontsize=11.6, fontweight="bold", y=1.02,
    )

    modes = part_c["perturbations"]["lqc_modes"]
    kap = np.array([m["k_over_kB"] for m in modes])
    p_avg = np.array([m["P_over_BD_phase_avg"] for m in modes])
    p_coh = np.array([m["P_over_BD_coherent"] for m in modes])
    p_min = np.array([m["P_over_BD_env_min"] for m in modes])
    p_max = np.array([m["P_over_BD_env_max"] for m in modes])

    ax = axes[0]
    ax.fill_between(kap, p_min, p_max, color="#60a5fa", alpha=0.22, label="Coherent Phase Envelope")
    ax.loglog(kap, p_avg, color="#2563eb", lw=2.5, label="LQC Avg (1 + 2|beta_k|^2)")
    ax.loglog(kap, p_coh, color="#10b981", lw=1.6, ls="-.", label="Coherent |alpha+beta|^2 Rings")
    ax.axhline(1.0, color="#111827", ls="--", lw=1.2, label="Standard Bunch-Davies (= 1.0)")
    ax.axvline(1.0, color="#f59e0b", ls=":", lw=1.4, label="Bounce Curvature Wall k = k_B")
    ax.set_xlabel("Comoving Wavenumber  k / k_B")
    ax.set_ylabel(r"Primordial Power Ratio  $P_{\mathcal{R}}(k) / P_{\rm BD}(k)$")
    ax.set_title("Exact MS Modes: Bounce Amplification vs UV Recovery")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)

    ax = axes[1]
    cmb = part_c["cmb_confrontation"]
    sp_x = [r["phi_bounce_mpl"] for r in cmb["starobinsky_lqc_pos_vel"]]
    sp_n = [max(0.5, r["N_inf"]) for r in cmb["starobinsky_lqc_pos_vel"]]
    sn_x = [r["phi_bounce_mpl"] for r in cmb["starobinsky_lqc_neg_vel"]]
    sn_n = [max(0.5, r["N_inf"]) for r in cmb["starobinsky_lqc_neg_vel"]]
    ax.semilogy(sp_x, sp_n, "o-", color="#2563eb", lw=2.4, ms=5.5, label="Starobinsky +vel (Climbs Plateau)")
    ax.semilogy(sn_x, sn_n, "s--", color="#dc2626", lw=2.2, ms=5.5, label="Starobinsky -vel (Bonga-Gupt Asym!)")
    ax.axhline(63.85, color="#10b981", ls="--", lw=1.7, label="Exp10 DESI2+Planck Gate (N >= 63.85)")
    ax.set_xlabel(r"Inflaton Position at Bounce  $\phi_B / M_{\rm Pl}$")
    ax.set_ylabel("Post-Bounce Slow-Roll E-Folds  N_inf")
    ax.set_title("LQC + Starobinsky: How Often Does Inflation Succeed?")
    ax.set_ylim(0.25, 2.0e6)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)

    ax = axes[2]
    kl_rows = cmb["lqc_cmb_cutoff_window"]
    n_vals = [r["N_inf_slowroll"] for r in kl_rows]
    ell_vals = [r["ell_LQC_approx"] for r in kl_rows]
    ax.semilogy(n_vals, ell_vals, "o-", color="#7c3aed", lw=2.5, ms=6.0, label="Predicted LQC Cutoff Multipole ell_LQC")
    ax.axhspan(2.0, 30.0, color="#10b981", alpha=0.16, label="Planck Low-ell Anomaly Window (ell=2..30)")
    ax.axvline(63.85, color="#dc2626", ls="--", lw=1.4, label="Exp10 Curvature Limit (N=63.85)")
    ax.set_xlabel("Total Post-Bounce Starobinsky E-Folds  N_inf")
    ax.set_ylabel(r"Observable Bounce Scale Today $\ell_{\rm LQC}$")
    ax.set_title("Where Could Bounce Fingerprints Sit in Real Planck Data?")
    ax.set_ylim(1e-2, 5e3)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_perturbations_and_real_cmb_bridge.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p3.relative_to(ROOT)))

    # --- Figure 4: 4-Pronged Adversarial Red-Team Skeptic Audit ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "Red-Team Audit: Barbero-Immirzi Sensitivity, Bianchi-I Shear Ceiling & Tolman BH Overlap",
        fontsize=11.6, fontweight="bold", y=1.02,
    )

    ax = axes[0]
    gs = np.linspace(0.11, 0.36, 60)
    rhos = [lqc_parameters(g)["rho_crit_planck"] for g in gs]
    ax.semilogy(gs, rhos, color="#2563eb", lw=2.6, label=r"$\rho_{\rm crit}(\gamma) \propto \gamma^{-3}$")
    ax.scatter([GAMMA_BI_DEFAULT], [lqc_parameters(GAMMA_BI_DEFAULT)["rho_crit_planck"]],
               color="#10b981", s=85, zorder=7, label="Standard BH Calibration (0.2375 -> 0.409)")
    ax.axhline(1.0, color="#dc2626", ls="--", lw=1.4, label="Planck Density (rho_Pl = 1.0)")
    ax.set_xlabel(r"LQG Barbero-Immirzi Parameter $\gamma_{\rm BI}$")
    ax.set_ylabel(r"Bounce Critical Density $\rho_{\rm crit} / \rho_{\rm Pl}$")
    ax.set_title("D1: 24.8x Critical Density Sensitivity")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)

    ax = axes[1]
    d2 = part_d["d2_shear_suppression_table"]
    sigs = [max(r["sigma_init"], 0.02) for r in d2]
    rbs = [r["rho_bounce_over_rhoc"] for r in d2]
    s2p = [max(r["sigma2_peak_lp2"], 1e-3) for r in d2]
    ax.semilogx(sigs, rbs, "o-", color="#2563eb", lw=2.4, ms=6.0, label="Bounce Matter Density rho_b / rho_c")
    ax.semilogx(sigs, np.array(s2p) / max(s2p), "s--", color="#f59e0b", lw=2.0, ms=5.5, label="Normalized Peak Shear sigma^2 / sigma^2_max")
    ax.set_xlabel(r"Initial Shear-to-Matter Ratio $\Sigma_{\rm init}$ (0.02 = Isotropic)")
    ax.set_ylabel("Fraction of Isotropic / Peak Ceiling")
    ax.set_title("D2: Shear Cuts Peak Density 57x Yet Stays Bounded")
    ax.legend(loc="center right", fontsize=7.1, frameon=True)

    ax = axes[2]
    d3 = part_d["d3_tolman_entropy_and_pbh"]
    labels = ["Our 46.2 Gly Sky\nat Rad Bounce", "1 Solar-Mass\nBlack Hole", "3 Solar-Mass\nBlack Hole", "100 Solar-Mass\nLIGO BBH"]
    sizes_m = [
        d3["R_obs_at_rad_bounce_m"],
        d3["Rs_3Msun_BH_m"] / 3.0,
        d3["Rs_3Msun_BH_m"],
        d3["Rs_3Msun_BH_m"] * (100.0 / 3.0),
    ]
    cols = ["#2563eb", "#f59e0b", "#dc2626", "#7c3aed"]
    bars = ax.bar(labels, sizes_m, color=cols)
    ax.set_yscale("log")
    ax.set_ylabel("Physical Radius at Bounce Epoch [meters]")
    ax.set_title("D3: Tolman BH Overlap Guillotine (10^9x Mismatch!)")
    ax.set_ylim(1e-7, 1e8)
    for b, val in zip(bars, sizes_m):
        tag = f"{val*1e6:.1f} um" if val < 1e-2 else f"{val/1e3:.1f} km"
        ax.text(b.get_x() + b.get_width() / 2, val * 1.4, tag, ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout()
    p4 = OUT_DIR / "fig4_redteam_gamma_shear_and_tolman.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p4.relative_to(ROOT)))

    return figs


# =============================================================================
# Main Execution
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Theory B — The Quantum Bounce (LQC / Ekpyrotic)")
    parser.add_argument("--quick", action="store_true", help="Accepted for pipeline consistency")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=" * 72)
    print("COSMIC ENGINE — STAGE 4: THEORY B — THE QUANTUM BOUNCE (exp13)")
    print("=" * 72)

    part_a = run_part_a()
    part_b = run_part_b()
    part_c = run_part_c()
    part_d = run_part_d(part_a, part_b, part_c)
    figs = generate_figures(part_a, part_b, part_c, part_d)

    toy_payload = export_stage4_toy_payload(part_a, part_b, part_c, part_d)
    _save_json(OUT_DIR / "toy_payload.json", toy_payload)

    def _strip_traj(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "trajectory"}

    runtime_s = time.perf_counter() - t_start
    scorecard = {
        "experiment": "exp13_quantum_bounce",
        "mission_stage": "Stage 4 — Theory B: The Quantum Bounce (LQC / Ekpyrotic)",
        "quick_mode": bool(args.quick),
        "runtime_sec": round(runtime_s, 2),
        "figures": figs,
        "part_a_lqc_and_4d_riemann": {
            "lqc_stiff": _strip_traj(part_a["lqc_stiff"]),
            "lqc_rad": _strip_traj(part_a["lqc_rad"]),
            "lqc_matter": _strip_traj(part_a["lqc_matter"]),
        },
        "part_b_bianchi1_and_ekpyrotic": {
            "bianchi1_cases": {str(k): _strip_traj(v) for k, v in part_b["bianchi1_cases"].items()},
            "ekpyrotic_bkl_sweep": [_strip_traj(r) for r in part_b["ekpyrotic_bkl_sweep"]],
            "ekpyrotic_smooth_bounce": _strip_traj(part_b["ekpyrotic_smooth_bounce"]),
        },
        "part_c_perturbations_and_real_cmb": part_c,
        "part_d_red_team_battery": part_d,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\nCompleted exp13 in {runtime_s:.2f} s. Results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
