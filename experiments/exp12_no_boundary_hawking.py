"""
Experiment 12 (Cycle 11 / Cosmic Origin Mission Spine — Stage 3: Theory A: Hawking's "No-Boundary").

Directly attacks Stage 3 of `MISSION_SPINE.md`:
  "How does time mathematically rotate into a spatial dimension near the start
   (imaginary/Euclidean time), turning the beginning into a smooth 'South Pole'
   with no edge and no 'before'?"

Four Scientific Parts:
  Part A — Euclidean S^4 Cap vs. Sharp Singular Cone & 4D Riemannian Curvature Audit:
    - Verifies 4D Euclidean Christoffel-Riemann tensors (g_00 = +1) near tau -> 0 and
      across the Euclidean-to-Lorentzian equator seam to < 1e-6 relative error.
    - Proves Hawking's smooth cap caps tidal curvature at K = 24 H^4 (reducing Stage 2's
      Planck wall by > 10^25x at BK18!), whereas ANY conical pinch c != 1 blows up as tau^-4.
  Part B — Complex-Time Instanton Shooting & Exact Wheeler-DeWitt Quantum Tunneling:
    - Integrates complex-contour Hartle-Hawking instantons for 6 real inflationary potentials
      (Starobinsky_R2, SYM0_Arctan2, PolyAlphaAttractor_k2, AlphaAttractor_T, Hilltop_Quartic,
      Monomial_Phi2), verifying complex Friedmann constraints (< 1e-9) and emergent
      classicality (Im(a), Im(phi) -> 0).
    - Integrates the exact 1D Wheeler-DeWitt ODE across the quantum barrier for both
      Hartle-Hawking (Psi(0)=1, Psi'(0)=0) and Vilenkin Tunneling (outgoing wave).
  Part C — Real Telescope Confrontation (SPA_BK18_DESI2, DESI DR2, Planck18, Pantheon+, CAMB):
    - Scores 9 potentials against real `SPA_BK18_DESI2`, `Planck18_BK18`, and `ACT_DR6_BK18`,
      contrasting Hawking's low-r plateau preference against Vilenkin's high-r failure on m^2 phi^2.
    - Runs `emcee` MCMC + IS Bayes factor (`LCDM_OmegaK` vs `LCDM_Flat`) on `DESI DR2 + Planck18
      + 32 CC + Pantheon+` and translates the closed curvature bound into minimum e-folds +
      exact `CAMB` closed-S^4 low-ell CMB C_l^TT spectra.
  Part D — 4-Pronged Adversarial Red-Team Skeptic Battery:
    - D1: Feldbrugge-Lehners-Turok (2017) Picard-Lefschetz saddles & l=2..12 runaway perturbation
          instability vs. Hartle-Hawking Bunch-Davies damping & DDHHJ (2018) Neumann rescue.
    - D2: Empty-Universe / Boltzmann Catastrophe (Lambda_today |S_E| ~ 3.3e122 vs Inflation
          ~ 10^12) and the `2 / A_s ~ 9.5e8 >> 3` Volume-Weighting defeat.
    - D3: Closed-Universe Curvature Tension (`P(Omega_k <= 0)` in DESI2+Planck+CC+PP & CAMB ISW).
    - D4: Conical Pinch Singularity & "Euclidean Before" Analytic-Continuation Audit.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.no_boundary import (
    analyze_picard_lefschetz_and_perturbations,
    build_holomorphic_potentials,
    compute_cone_vs_cap_geometry,
    evaluate_hh_vs_real_data,
    export_stage3_toy_payload,
    solve_complex_hh_instanton,
    solve_wheeler_dewitt_ode,
    verify_4d_euclidean_riemann,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "exp12_no_boundary_hawking"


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
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


# =============================================================================
# Part A: 4D Euclidean Riemann Verification & Cone-vs-Cap Geometry
# =============================================================================

def run_part_a(geom: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART A: 4D Euclidean Riemann Audit & Cone vs. South Pole Cap")
    print("=" * 72)
    riem = verify_4d_euclidean_riemann()
    print(f"  4D Euclidean Christoffel-Riemann max rel err: {riem['max_kretschmann_rel_err']:.2e}")
    print(f"  Euclidean S^4 -> Lorentzian dS_4 equator seam jump: {riem['equator_seam_K_jump_rel']:.2e}")
    for c in riem["checks"]:
        print(f"    {c['name']:32s} | K_num={c['K_num']:10.3e} | K_exact={c['K_analytic']:10.3e} | err={c['K_rel_err']:.2e}")

    print(f"\n  Hawking Cap at Real BK18 Ceiling (H_inf = {geom['H_inf_GeV']:.3e} GeV):")
    print(f"    South Pole Cap Radius R_cap = {geom['R_cap_m']:.3e} m ({geom['R_cap_in_lPlanck']:.1f} x l_Planck)")
    print(f"    Constant Cap Curvature K_cap = {geom['K_cap_m4']:.3e} m^-4 "
          f"({geom['K_reduction_vs_Stage2_wall']:.2e}x CALMER than Stage 2 Planck Wall!)")
    print(f"    Tidal pull on 1.7m human at South Pole = {geom['tide_human_cap_ms2']:.2e} m/s^2 "
          f"(vs Stage 2 Planck Wall 4.90e87 m/s^2)")

    return {
        "riemann_4d_euclidean_audit": riem,
        "geometry_summary": {
            "H_inf_GeV": geom["H_inf_GeV"],
            "R_cap_m": geom["R_cap_m"],
            "R_cap_in_lPlanck": geom["R_cap_in_lPlanck"],
            "t_cap_s": geom["t_cap_s"],
            "K_cap_m4": geom["K_cap_m4"],
            "K_cap_over_K_planck": geom["K_cap_over_K_planck"],
            "K_reduction_vs_Stage2_wall": geom["K_reduction_vs_Stage2_wall"],
            "tide_human_cap_ms2": geom["tide_human_cap_ms2"],
            "tide_proton_cap_ms2": geom["tide_proton_cap_ms2"],
        },
    }


# =============================================================================
# Part B: Complex-Time Instantons & Exact Wheeler-DeWitt ODE
# =============================================================================

def run_part_b() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("\n" + "=" * 72)
    print("PART B: Complex-Time Instantons & Wheeler-DeWitt Quantum Tunneling")
    print("=" * 72)

    pots = build_holomorphic_potentials()
    inst_keys = [
        "Starobinsky_R2",
        "SYM0_Arctan2",
        "PolyAlphaAttractor_k2",
        "AlphaAttractor_T",
        "Hilltop_Quartic",
        "Monomial_Phi2",
    ]
    instantons: dict[str, Any] = {}
    inst_table = []
    for k in inst_keys:
        ins = solve_complex_hh_instanton(pots[k], t_lor_h=3.4, n_samples=160)
        instantons[k] = ins
        inst_table.append({k2: v2 for k2, v2 in ins.items() if k2 != "trajectory"})
        print(
            f"  Instanton [{k:21s}]: conv={ins['converged']} | tau_turn*H={ins['tau_turn_H']:.5f} | "
            f"theta_phi={ins['theta_phi_rad']:+.5f} | Im(a,phi)=({ins['final_imag_a']:.1e},{ins['final_imag_phi']:.1e}) | "
            f"max_constr={max(ins['max_euc_constraint_err'], ins['max_lor_constraint_err']):.1e} | "
            f"S_E/S_dS={ins['S_E_hemi_ratio_to_dS']:.4f} | N_tot={ins['N_efolds_total']:.1f}"
        )

    wdw = solve_wheeler_dewitt_ode(barrier_B=24.0, x_max=2.6)
    print(
        f"\n  Exact 1D WDW ODE (B = {wdw['barrier_B']:.1f}, |S_E_hemi| = {wdw['S_E_hemi_abs']:.1f}):\n"
        f"    HH/Vilenkin Classical Ratio (normalized at a=0): {wdw['ratio_hh_over_vil_classical']:.3e} "
        f"vs WKB exp(2|S_E|) = {wdw['wkb_ratio_exp_2SE']:.3e} (log rel err = {wdw['log_ratio_rel_err']:.3f})\n"
        f"    Quantum Probability Current (Wronskian) conservation error = {wdw['vilenkin_flux_conservation_err']:.2e}"
    )

    part_b = {
        "complex_instantons": inst_table,
        "wheeler_dewitt_summary": {
            k: v for k, v in wdw.items()
            if k not in ("x_grid", "U_wdw_scaled", "hh_psi_real_norm0", "hh_psi_norm_peak", "vil_psi_abs_norm0", "vil_psi_real_norm_cl")
        },
    }
    return part_b, instantons, wdw


# =============================================================================
# Part C: Confronting Real Telescope Data
# =============================================================================

def run_part_c(quick: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n" + "=" * 72)
    print("PART C: Real Telescope Confrontation (SPA+BK18+DESI2, Curvature & CAMB)")
    print("=" * 72)
    rd = evaluate_hh_vs_real_data(ROOT, quick=quick)

    print("  1. Inflation Measure vs SPA_BK18_DESI2 & Planck18_BK18 (at N_* = 55):")
    for m in rd["inflation_models"]:
        status = "FITS 95%" if m["passes_SPA_95"] else "REJECTED"
        print(
            f"    {m['name']:21s} | ns={m['n_s']:.4f} r={m['r_005']:.5f} | "
            f"dchi2_SPA={m['dchi2_SPA_BK18_DESI2']:6.2f} [{status:8s}] | "
            f"|S_E|={m['abs_S_E_S4']:.3e} | R_cap={m['R_cap_over_lP']:.1e} l_P"
        )

    cm = rd["curvature_mcmc"]
    print("\n  2. Closed S^4 Curvature vs DESI DR2 + Planck18 + 32 CC + Pantheon+:")
    print(f"    Flat vs Curved consistency check: |dchi2(omk=0)| = {cm['flat_consistency_dchi2']:.2e}")
    print(f"    Flat LCDM:   ln Z = {cm['flat_logZ']:.3f} +/- {cm['flat_logZ_err']:.3f} | chi2 = {cm['flat_chi2_min']:.2f}")
    print(f"    Curved LCDM: ln Z = {cm['omk_logZ']:.3f} +/- {cm['omk_logZ_err']:.3f} | chi2 = {cm['omk_chi2_min']:.2f} "
          f"(dlnZ = {cm['delta_lnZ_omk_vs_flat']:+.3f})")
    print(f"    MCMC Omega_k = {cm['omega_k_median']:+.5f} (95% CI: [{cm['omega_k_95_interval'][0]:+.5f}, {cm['omega_k_95_interval'][1]:+.5f}])")
    print(f"    Posterior probability of CLOSED universe (Omega_k <= 0): P = {100.0 * cm['prob_closed_omega_k_le_0']:.2f}%")
    print(f"    Profile 95% closed bound vs flat: Omega_k >= {cm['omega_k_95_closed_bound_vs_flat']:+.5f} "
          f"-> Requires >= {cm['min_extra_efolds_beyond_Nstar']:.2f} extra e-folds (N_tot >= {cm['min_total_efolds_N55']:.2f})!")

    print("\n  3. Exact CAMB Closed-S^4 Low-ell CMB D_l^TT:")
    for k, sp in rd["camb_low_ell_closed"].items():
        print(f"    {k:18s} (omk={sp['omk']:+.5f}): D2={sp['D2']:.2f}, D3={sp['D3']:.2f}, D30={sp['D30']:.2f} muK^2")

    part_c = {
        "inflation_arena": rd["inflation_models"],
        "curvature_mcmc": cm,
        "camb_low_ell_summary": {
            k: {"omk": v["omk"], "D2": v["D2"], "D3": v["D3"], "D30": v["D30"]}
            for k, v in rd["camb_low_ell_closed"].items()
        },
    }
    return part_c, rd


# =============================================================================
# Part D: 4-Pronged Adversarial Red-Team Skeptic Battery
# =============================================================================

def run_part_d(
    geom: dict[str, Any],
    rd: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n" + "=" * 72)
    print("PART D: 4-Pronged Adversarial Red-Team Skeptic Battery")
    print("=" * 72)

    # D1: FLT (2017) Lorentzian Picard-Lefschetz vs HH Smoothness & DDHHJ (2018) Neumann Rescue
    flt = analyze_picard_lefschetz_and_perturbations(q1=10.0, ell_list=[2, 3, 5, 8, 12])
    print(f"  D1 (FLT 2017 Perturbation Stability ODE vs Exact Formula): max rel err = {flt['max_perturbation_ode_rel_err']:.2e}")
    for row in flt["perturbation_modes"]:
        print(f"    ell={row['ell']:2d}: HH Re(iS2)={row['HH_Re_iS2']:+8.3f} (Damped BD!) | "
              f"FLT Re(iS2)={row['FLT_Re_iS2']:+8.3f} (RUNAWAY!)")
    for sk, sv in flt["saddles"].items():
        print(f"    Saddle {sk:24s}: Dirichlet Re(iS)={sv['Re_iSL_scaled']:+.1f} | "
              f"DDHHJ Neumann saddle={sv['Neumann_is_saddle']} (|grad|={sv['Neumann_grad_norm']:.2e})")

    # D2: Empty-Universe Boltzmann Catastrophe & Volume-Weighting `2 / A_s ~ 10^9` Defeat
    vs_star = rd["volume_weighting_scans"]["Starobinsky_R2"]
    idx55 = int(np.argmin(np.abs(np.array(vs_star["N_grid"]) - 55.0)))
    grad_55 = vs_star["d_absSE_dN"][idx55]
    q_jump_55 = vs_star["quantum_over_classical_step"][idx55]
    se_lam = rd["lambda_today_empty_abs_S_E"]
    se_star55 = vs_star["abs_S_E"][idx55]
    print(f"\n  D2 (Empty-Universe & Volume-Weighting Audit):")
    print(f"    Empty Lambda_today |S_E| = {se_lam:.3e} vs Starobinsky(N=55) |S_E| = {se_star55:.3e} "
          f"(Ratio = {se_lam / se_star55:.2e}x exponent advantage to empty cosmos!)")
    print(f"    Volume Weighting at N=55 (CMB A_s = 2.1e-9): |d|S_E|/dN| = {abs(grad_55):.3e} per e-fold vs Volume +3.0 "
          f"-> Action wins by {abs(grad_55) / 3.0:.2e}:1 (H/2pi over roll = {q_jump_55:.2e})")

    # D3: Closed Curvature & Minimum E-folds Summary
    cm = rd["curvature_mcmc"]
    print(f"\n  D3 (Closed-S^4 Curvature Tension): Only {100.0 * cm['prob_closed_omega_k_le_0']:.2f}% of DESI2+Planck+CC+PP MCMC "
          f"lies at Omega_k <= 0; closed 95% edge {cm['omega_k_95_closed_bound_vs_flat']:+.5f} forbids 'barely enough' N < {cm['min_total_efolds_N55']:.2f}.")

    # D4: Conical Pinch Singularity Trap
    pinch_vals = []
    for pk, pv in geom["pinch_curves"].items():
        # Evaluate at small theta ~ 0.01 (index 1 or 2)
        k_near_pole = pv["K_over_Kcap"][2]
        pinch_vals.append({"pinch": pk, "c": pv["c"], "K_over_Kcap_near_pole": k_near_pole})
    print(f"\n  D4 (Conical Pinch Trap near tau -> 0): c=1.00 gives K/K_cap = {pinch_vals[0]['K_over_Kcap_near_pole']:.3f}; "
          f"even tiny 1% pinch c=0.99 spikes K/K_cap -> {pinch_vals[1]['K_over_Kcap_near_pole']:.2e}!")

    part_d = {
        "d1_flt_vs_hh_and_neumann": {
            "q1": flt["q1"],
            "max_perturbation_ode_rel_err": flt["max_perturbation_ode_rel_err"],
            "saddles": flt["saddles"],
            "perturbation_modes": flt["perturbation_modes"],
        },
        "d2_empty_universe_and_volume_gradient": {
            "lambda_today_abs_S_E": se_lam,
            "starobinsky_N55_abs_S_E": se_star55,
            "starobinsky_N55_d_absSE_dN": grad_55,
            "volume_weighting_rate": 3.0,
            "action_to_volume_ratio_N55": abs(grad_55) / 3.0,
            "quantum_over_classical_step_N55": q_jump_55,
            "volume_scans": rd["volume_weighting_scans"],
        },
        "d3_closed_curvature_tension": {
            "prob_closed_omega_k_le_0": cm["prob_closed_omega_k_le_0"],
            "omega_k_median": cm["omega_k_median"],
            "omega_k_95_closed_bound_vs_flat": cm["omega_k_95_closed_bound_vs_flat"],
            "min_total_efolds_N55": cm["min_total_efolds_N55"],
        },
        "d4_conical_pinch_check": pinch_vals,
    }
    return part_d, flt


# =============================================================================
# Publication Figures (4 Charts)
# =============================================================================

def generate_figures(
    geom: dict[str, Any],
    part_a: dict[str, Any],
    instantons: dict[str, Any],
    wdw: dict[str, Any],
    rd: dict[str, Any],
    flt: dict[str, Any],
) -> list[str]:
    _set_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs: list[str] = []

    # --- Figure 1: Sharp Cone vs Smooth Hawking South Pole Cap & 4D Curvature ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle("Stage 3 (Theory A): Hawking's Smooth Euclidean South Pole vs. Sharp Singular Cone", fontsize=12, fontweight="bold", y=1.02)

    s_g = np.array(geom["s_grid"])
    is_e = np.array(geom["is_euclidean"])
    a_cap = np.array(geom["a_cap_over_Rcap"])
    a_cone = np.array(geom["a_cone_over_Rcap"])

    ax = axes[0]
    # Draw symmetric 2D trumpet cross-section (+a and -a) comparing Hawking Cap vs Classical Cone!
    ax.plot(s_g[is_e], a_cap[is_e], color="#0ea5e9", lw=2.6, label=r"Euclidean $S^4$ Cap ($t=-i\tau$, Smooth Pole)")
    ax.plot(s_g[is_e], -a_cap[is_e], color="#0ea5e9", lw=2.6)
    ax.fill_between(s_g[is_e], -a_cap[is_e], a_cap[is_e], color="#0ea5e9", alpha=0.14)
    ax.plot(s_g[~is_e], a_cap[~is_e], color="#f59e0b", lw=2.6, label=r"Lorentzian Inflation Trumpet ($a = R\cosh(t/R)$)")
    ax.plot(s_g[~is_e], -a_cap[~is_e], color="#f59e0b", lw=2.6)
    ax.fill_between(s_g[~is_e], -a_cap[~is_e], a_cap[~is_e], color="#f59e0b", alpha=0.12)
    ax.plot(s_g, a_cone, color="#ef4444", lw=1.9, ls="--", label=r"Classical Big Bang Cone ($a \propto t^{1/2}$, Tip $K\to\infty$)")
    ax.plot(s_g, -a_cone, color="#ef4444", lw=1.9, ls="--")
    ax.axvline(0.0, color="#111827", ls=":", lw=1.3)
    ax.text(0.06, 2.3, "Equator Seam\n($K = 24H^4$ smooth!)", fontsize=7.6, fontweight="bold")
    ax.scatter([-0.5 * math.pi], [0.0], color="#0284c7", s=45, zorder=5)
    ax.annotate("South Pole\n(No Edge!)", (-0.5 * math.pi, 0.0), xytext=(-1.45, -1.7),
                fontsize=7.8, fontweight="bold", color="#0284c7", arrowprops=dict(arrowstyle="->", color="#0284c7"))
    ax.set_xlabel(r"Dimensionless Contour Coordinate ($\tau/R - \pi/2 \to t/R$)")
    ax.set_ylabel(r"Universe Scale Radius $\pm a / R_{\rm cap}$")
    ax.set_title("Geometry: Rounded South Pole Replaces Sharp Tip")
    ax.set_ylim(-6.5, 6.5)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True)

    ax = axes[1]
    k_cone = np.array(geom["K_cone_over_Kcap"])
    ax.semilogy(s_g, k_cone, color="#ef4444", lw=2.2, ls="--", label="Classical Radiation Cone ($K \\propto t^{-4}$)")
    colors_p = {"c_1.00": ("#0ea5e9", "Hawking Exact Cap (c = 1.00): K = const!"),
                "c_0.99": ("#8b5cf6", "1% Conical Pinch (c = 0.99): Blows Up!"),
                "c_0.80": ("#ea580c", "20% Conical Pinch (c = 0.80)")}
    for pk, (col, lbl) in colors_p.items():
        pv = geom["pinch_curves"][pk]
        ax.semilogy(s_g, pv["K_over_Kcap"], color=col, lw=2.3 if pk == "c_1.00" else 1.8, label=lbl)
    ax.axvline(0.0, color="#111827", ls=":", lw=1.1)
    ax.set_xlabel(r"Contour Coordinate ($\tau/R - \pi/2 \to t/R$)")
    ax.set_ylabel(r"Normalized 4D Kretschmann $K / K_{\rm cap}$")
    ax.set_title("Why Exact Smoothness (a'(0) = 1) Is Mandatory")
    ax.set_ylim(0.2, 1e12)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)

    ax = axes[2]
    # Compare Kretschmann curvature at Stage 2 Planck Wall vs Hawking BK18 & Starobinsky & Today
    labels_k = ["Stage 2\nPlanck Wall\n(rho=rho_P)", "Hawking Cap\nBK18 Ceiling\n(r<0.035)", "Hawking Cap\nStarobinsky R²\n(r=0.0035)", "Today\nCosmic Epoch\n(13.8 Gyr)"]
    k_star = (24.0 * ((rd["inflation_models"][0]["R_cap_m"]) ** -4))
    vals_k = [2.468e142, geom["K_cap_m4"], k_star, 4.311e-104]
    bars = ax.bar(labels_k, np.log10(vals_k), color=["#dc2626", "#0ea5e9", "#10b981", "#6b7280"])
    ax.axhline(math.log10(2.468e142), color="#dc2626", ls=":", lw=1.0)
    ax.set_ylabel(r"$\log_{10}(K \, [\mathrm{m}^{-4}])$")
    ax.set_title("Taming the Singularity: 26 Orders Below Planck K")
    ax.set_ylim(-120, 165)
    for b, vk in zip(bars, vals_k):
        y_txt = b.get_height() + 4 if b.get_height() >= 0 else b.get_height() - 14
        ax.text(b.get_x() + b.get_width() / 2, y_txt, f"{vk:.1e}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.tight_layout()
    p1 = OUT_DIR / "fig1_cone_vs_south_pole_and_4d_curvature.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p1.relative_to(ROOT)))

    # --- Figure 2: Complex Instantons & Exact Wheeler-DeWitt ODE ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle("Quantum Creation Mechanics: Complex-Time Instantons & The Wheeler–DeWitt Barrier", fontsize=12, fontweight="bold", y=1.02)

    ax = axes[0]
    for mk, col in [("Starobinsky_R2", "#10b981"), ("SYM0_Arctan2", "#2563eb"), ("Monomial_Phi2", "#ef4444")]:
        tr = instantons[mk]["trajectory"]
        sc = np.array(tr["s_coord"])
        a_im = np.array(tr["a_imag"])
        ph_im = np.array(tr["phi_imag"])
        ax.plot(sc, ph_im, color=col, lw=2.1, label=f"{mk}: Im(φ) (max {np.max(np.abs(ph_im)):.3f})")
        ax.plot(sc, a_im, color=col, lw=1.4, ls="--", alpha=0.75)
    ax.axvline(0.0, color="#111827", ls=":", lw=1.2, label="Contour Turn (Euc -> Lor)")
    ax.axhline(0.0, color="#6b7280", lw=0.9)
    ax.set_xlabel(r"Complex Contour Parameter ($s < 0$ Euclidean, $s > 0$ Real Clock $t$)")
    ax.set_ylabel(r"Quantum Imaginary Parts $\mathrm{Im}(\phi)$ [solid], $\mathrm{Im}(a)$ [dashed]")
    ax.set_title("Emergent Classicality: Quantum Fuzziness Rings to 0")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True)

    ax = axes[1]
    tr_st = instantons["Starobinsky_R2"]["trajectory"]
    sc_st = np.array(tr_st["s_coord"])
    se_re = np.array(tr_st["se_real"]) / (-4.0 * math.pi * math.pi)
    se_im = np.array(tr_st["se_imag"]) / (4.0 * math.pi * math.pi)
    ax.plot(sc_st, se_re, color="#0ea5e9", lw=2.4, label=r"$\mathrm{Re}(S_E) / S_{\rm dS}$ (Freezes at $1.000$!)")
    ax.plot(sc_st, se_im, color="#f59e0b", lw=2.2, ls="--", label=r"Classical Phase $\mathrm{Im}(S_E) / |S_{\rm dS}|$ (WKB $\propto e^{3Ht}$)")
    ax.axvline(0.0, color="#111827", ls=":", lw=1.2)
    ax.set_xlabel("Complex Contour Parameter s")
    ax.set_ylabel("Normalized Complex Action")
    ax.set_title("Action Freezes Weight While Classical Phase Grows")
    ax.set_ylim(-1.2, 6.0)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True)

    ax = axes[2]
    xw = np.array(wdw["x_grid"])
    uw = np.array(wdw["U_wdw_scaled"])
    ax.plot(xw, uw, color="#111827", lw=2.0, ls=":", label=r"WDW Potential $x^2(1-x^2)$")
    ax.axvspan(0.0, 1.0, color="#0ea5e9", alpha=0.10, label=r"Forbidden Euclidean Zone ($a < 1/H$)")
    ax.plot(xw, np.array(wdw["hh_psi_norm_peak"]) * 0.22 + 0.05, color="#10b981", lw=2.1,
            label=r"Hartle–Hawking $\Psi_{\rm HH}$ (Grows $\to$ Standing Wave)")
    ax.plot(xw, np.array(wdw["vil_psi_real_norm_cl"]) * 0.14 - 0.15, color="#ef4444", lw=1.8, ls="--",
            label=r"Vilenkin $\Psi_{\rm T}$ (Decays $e^{-|S_E|}$ $\to$ Outgoing)")
    ax.axvline(1.0, color="#6b7280", ls="--", lw=1.1)
    ax.set_xlabel(r"Dimensionless Universe Size $x = H \, a$")
    ax.set_ylabel(r"Barrier Potential & Wavefunction $\Psi(x)$")
    ax.set_title("Exact 1D Wheeler–DeWitt Quantum Tunneling")
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(-0.36, 0.36)
    ax.legend(loc="upper right", fontsize=6.9, frameon=True)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_complex_instanton_and_wheeler_dewitt.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p2.relative_to(ROOT)))

    # --- Figure 3: Real Telescope Confrontation (SPA+BK18+DESI2, Curvature & CAMB) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle("Stage 3 Reality Check: Real SPA+BK18+DESI2, Closed-Curvature Bound & CAMB Low-ℓ", fontsize=12, fontweight="bold", y=1.02)

    ax = axes[0]
    sc_c = rd["spa_contour_68_95"]
    ax.plot(sc_c["ns_68"], sc_c["r_68"], color="#2563eb", lw=2.0, label="Real SPA+BK18+DESI2 (68% CL)")
    ax.plot(sc_c["ns_95"], sc_c["r_95"], color="#2563eb", lw=1.5, ls="--", label="Real SPA+BK18+DESI2 (95% CL)")
    ax.fill(sc_c["ns_95"], sc_c["r_95"], color="#2563eb", alpha=0.08)

    markers = {
        "Starobinsky_R2": ("*", "#10b981", 110, "Starobinsky R²"),
        "SYM0_Arctan2": ("D", "#0284c7", 60, "SYM0 atan(φ)²"),
        "PolyAlphaAttractor_k2": ("s", "#7c3aed", 60, "Poly-α (k=2)"),
        "Hilltop_Quartic": ("^", "#f59e0b", 65, "Hilltop (μ=15)"),
        "Hilltop_SmallField": ("v", "#ec4899", 65, "Hilltop (μ=3)"),
        "Natural_Axion": ("P", "#ea580c", 65, "Natural Axion"),
        "Monomial_Phi2": ("X", "#dc2626", 80, "Chaotic m²φ² (>10σ OUT)"),
    }
    for m in rd["inflation_models"]:
        if m["name"] not in markers:
            continue
        mk_sym, mk_col, mk_sz, mk_lbl = markers[m["name"]]
        ax.scatter([m["n_s"]], [max(m["r_005"], 1e-4)], marker=mk_sym, color=mk_col, s=mk_sz, zorder=6,
                   label=f"{mk_lbl} (|S_E|={m['abs_S_E_S4']:.1e})")
    ax.set_xlabel(r"Scalar Spectral Tilt $n_s$")
    ax.set_ylabel(r"Tensor-to-Scalar Ratio $r_{0.05}$")
    ax.set_title("Hawking Prefers Low-r Plateaus; BK18 Kills High-r")
    ax.set_xlim(0.942, 0.985)
    ax.set_ylim(-0.005, 0.16)
    ax.legend(loc="upper left", fontsize=6.6, frameon=True)

    ax = axes[1]
    prof = rd["curvature_mcmc"]["omega_k_profile_scan"]
    ok_x = np.array([r["omega_k"] for r in prof])
    dc_y = np.array([r["dchi2_vs_flat"] for r in prof])
    ax.plot(ok_x, dc_y, "o-", color="#2563eb", lw=2.2, ms=5.5, label=r"$\Delta\chi^2$ vs Flat (DESI2+Planck+CC+PP)")
    ax.axhline(3.841, color="#dc2626", ls="--", lw=1.4, label="95% CL Closed Limit (Δχ² = 3.84)")
    ax.axvline(0.0, color="#6b7280", ls=":", lw=1.2)
    ok95 = rd["curvature_mcmc"]["omega_k_95_closed_bound_vs_flat"]
    ax.axvline(ok95, color="#dc2626", ls=":", lw=1.3)
    ax.axvspan(-0.011, 0.0, color="#0ea5e9", alpha=0.08, label="Closed S^4 Region (Omega_k < 0)")
    ax.text(ok95 - 0.0003, 9.0, f"95% Closed Edge\n{ok95:+.5f}\n(N_tot >= {rd['curvature_mcmc']['min_total_efolds_N55']:.1f})",
            color="#dc2626", fontsize=7.3, fontweight="bold", ha="right")
    ax.set_xlabel(r"Spatial Curvature Today $\Omega_{k,0}$ (< 0 Closed, > 0 Open)")
    ax.set_ylabel(r"$\Delta\chi^2$ Relative to Flat $\Lambda$CDM")
    ax.set_title("Real Data Squeeze Closed S^4 Below |Omega_k| < 0.001")
    ax.set_xlim(-0.0105, 0.0065)
    ax.set_ylim(-6.5, 22.0)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)

    ax = axes[2]
    cam = rd["camb_low_ell_closed"]
    ells = np.array(cam["Flat_LCDM"]["ell"])
    d_flat = np.array(cam["Flat_LCDM"]["Dl_TT"])
    cv_err = d_flat * np.sqrt(2.0 / (2.0 * ells + 1.0))
    ax.fill_between(ells, d_flat - cv_err, d_flat + cv_err, color="#6b7280", alpha=0.16, label="Cosmic Variance ±1σ Band")
    for k_c, col, ls in [("Flat_LCDM", "#111827", "-"), ("Closed_95CL_Edge", "#0ea5e9", "--"),
                         ("Closed_0p01", "#f59e0b", "-."), ("Closed_0p04", "#dc2626", ":")]:
        sp = cam[k_c]
        ax.plot(sp["ell"], sp["Dl_TT"], color=col, ls=ls, lw=2.1, label=f"{k_c} (Ω_k={sp['omk']:+.4f})")
    ax.set_xlabel(r"CMB Angular Multipole $\ell$ (Largest Sky Scales)")
    ax.set_ylabel(r"$D_\ell^{TT} = \ell(\ell+1) C_\ell / 2\pi$ [$\mu\mathrm{K}^2$]")
    ax.set_title("Exact CAMB Closed-S^4 Imprint on Low-ℓ CMB")
    ax.set_xlim(2, 35)
    ax.legend(loc="lower right", fontsize=7.1, frameon=True)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_real_data_bk18_curvature_and_camb.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p3.relative_to(ROOT)))

    # --- Figure 4: Red-Team (FLT Picard-Lefschetz, Perturbation Instability & Volume Paradox) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle("Red-Team Verdict: FLT Picard–Lefschetz Instability, Neumann Rescue & Volume Paradox", fontsize=12, fontweight="bold", y=1.02)

    ax = axes[0]
    gr = flt["grid"]
    RE = np.array(gr["re_grid"])
    IM = np.array(gr["im_grid"])
    H_m = np.array(gr["Re_iSL_grid"])
    cf = ax.contourf(RE, IM, H_m, levels=24, cmap="RdBu_r", alpha=0.82)
    fig.colorbar(cf, ax=ax, shrink=0.86, label=r"Morse Height $\mathrm{Re}(i S_L)$")
    ax.axhline(0.0, color="#111827", lw=1.4, ls="--", label="Real Lorentzian Axis (N > 0)")
    for thk, col in [("FLT_descent_A", "#dc2626"), ("FLT_descent_B", "#dc2626"),
                     ("HH_descent_A", "#059669"), ("HH_descent_B", "#059669")]:
        th = flt["thimbles"][thk]
        ax.plot(th["re"], th["im"], color=col, lw=2.0)
    sad = flt["saddles"]
    ax.scatter([sad["FLT_Vilenkin_expanding"]["N_real"]], [sad["FLT_Vilenkin_expanding"]["N_imag"]],
               color="#dc2626", s=70, edgecolor="white", zorder=6, label="FLT Saddle (Im N > 0, Unstable)")
    ax.scatter([sad["HH_expanding"]["N_real"]], [sad["HH_expanding"]["N_imag"]],
               color="#059669", s=70, edgecolor="white", zorder=6, label="HH Saddle (Im N < 0, DDHHJ Rescued!)")
    ax.set_xlabel(r"Complex Lapse $\mathrm{Re}(N)$")
    ax.set_ylabel(r"Complex Lapse $\mathrm{Im}(N)$")
    ax.set_title("D1: Picard–Lefschetz Thimbles in Complex N-Plane")
    ax.set_xlim(RE[0], RE[-1])
    ax.set_ylim(IM[0], IM[-1])
    ax.legend(loc="lower left", fontsize=6.8, frameon=True)

    ax = axes[1]
    pm = flt["perturbation_modes"]
    ells_p = np.array([r["ell"] for r in pm])
    hh_re = np.array([r["HH_Re_iS2"] for r in pm])
    flt_re = np.array([r["FLT_Re_iS2"] for r in pm])
    ex_hh = np.array([r["HH_exact_Re_iS2"] for r in pm])
    ax.plot(ells_p, hh_re, "o", color="#059669", ms=7, label="HH ODE (Damped Bunch-Davies!)")
    ax.plot(ells_p, ex_hh, "-", color="#059669", lw=1.6, alpha=0.7, label="Exact Analytic Formula (2.5e-13 err)")
    ax.plot(ells_p, flt_re, "s-", color="#dc2626", ms=6.5, lw=2.0, label="FLT Saddle ODE (Runaway Instability!)")
    ax.axhline(0.0, color="#111827", lw=1.1, ls=":")
    ax.set_xlabel(r"Perturbation Multipole $\ell$ on $S^3$")
    ax.set_ylabel(r"Gaussian Exponent $\mathrm{Re}(i S^{(2)}_\ell)$")
    ax.set_title("D1: Why FLT Blows Up Wrinkles While HH Smooths Them")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True)

    ax = axes[2]
    for mk, col in [("Starobinsky_R2", "#10b981"), ("Hilltop_Quartic", "#f59e0b"), ("Monomial_Phi2", "#ef4444")]:
        vs = rd["volume_weighting_scans"][mk]
        ng = np.array(vs["N_grid"])
        dg = np.abs(np.array(vs["d_absSE_dN"]))
        ax.semilogy(ng, dg, lw=2.2, color=col, label=f"{mk} |d|S_E|/dN|")
    ax.axhline(3.0, color="#2563eb", lw=2.2, ls="--", label="Volume Weighting Bonus (+3 / e-fold)")
    ax.axhline(2.0 / 2.1e-9, color="#111827", lw=1.3, ls=":", label=r"CMB Limit $2 / A_s = 9.5\times 10^8$")
    ax.set_xlabel(r"Inflationary E-Folds $N_*$")
    ax.set_ylabel(r"Log-Probability Slope per E-Fold")
    ax.set_title("D2: CMB Amplitude Forces Action Slope ~10^9 >> 3")
    ax.set_ylim(0.5, 5e11)
    ax.legend(loc="lower left", fontsize=7.1, frameon=True)

    fig.tight_layout()
    p4 = OUT_DIR / "fig4_redteam_flt_thimbles_and_empty_paradox.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p4.relative_to(ROOT)))

    return figs


# =============================================================================
# Main Execution
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Hawking's No-Boundary Proposal")
    parser.add_argument("--quick", action="store_true", help="Run faster MCMC settings")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=" * 72)
    print("COSMIC ENGINE — STAGE 3: THEORY A — HAWKING'S 'NO-BOUNDARY' (exp12)")
    print("=" * 72)

    # Real SPA+BK18+DESI2 ceiling H_inf = 4.664e13 GeV from Stage 2
    geom = compute_cone_vs_cap_geometry(h_inf_gev=4.664e13)
    part_a = run_part_a(geom)
    part_b, instantons, wdw = run_part_b()
    part_c, rd = run_part_c(quick=args.quick)
    part_d, flt = run_part_d(geom, rd)

    figs = generate_figures(geom, part_a, instantons, wdw, rd, flt)

    toy_payload = export_stage3_toy_payload(geom, instantons, wdw, flt, rd)
    _save_json(OUT_DIR / "toy_payload.json", toy_payload)

    runtime_s = time.perf_counter() - t_start
    scorecard = {
        "experiment": "exp12_no_boundary_hawking",
        "mission_stage": "Stage 3 — Theory A: Hawking's No-Boundary",
        "quick_mode": bool(args.quick),
        "runtime_sec": round(runtime_s, 2),
        "figures": figs,
        "part_a_geometry_and_4d_euclidean": part_a,
        "part_b_complex_instantons_and_wdw": part_b,
        "part_c_real_telescope_confrontation": part_c,
        "part_d_red_team_battery": part_d,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\nCompleted exp12 in {runtime_s:.2f} s. Results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
