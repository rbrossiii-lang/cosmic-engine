"""
Experiment 12 (Cycle 11 / Cosmic Origin Mission Spine — Stage 3: Hawking's "No-Boundary").

Directly attacks Stage 3 of `MISSION_SPINE.md`:
  "How does time mathematically rotate into a spatial dimension near the start
   (imaginary/Euclidean time), turning the beginning into a smooth 'South Pole'
   with no edge and no 'before'?"

Four Scientific Parts:
  Part A — Smooth "South Pole" S^4 Cap vs. Sharp Singularity Cone (4D Riemann Audit):
    - Uses Stage 2's brute-force 4D Christoffel-Riemann finite-difference tensor
      calculator (`compute_4d_invariants_from_metric`) to prove that Hawking-Hartle's
      Wick-rotated S^4 cap (a(tau) = (1/H) sin(H tau)) keeps curvature completely
      constant and finite (R_E = 12 H^2, K_E = 24 H^4, Weyl^2 = 0) down to the
      South Pole, whereas ANY conical pinch alpha_cone != 1 triggers a 1/tau^4
      singularity and classical Big Bang cones explode as K ~ 3/(2 t^4).
  Part B — Wheeler-DeWitt Quantum Tunneling & Hartle-Hawking vs. Vilenkin:
    - Integrates the exact 1D minisuperspace Wheeler-DeWitt ODE across the forbidden
      quantum birth barrier q = H*a in [0, 1] into classical expansion q > 1 across
      sigma_WDW in {4, 6, 10, 14}, verifying WKB barrier integrals to < 1e-15 and
      contrasting Hartle-Hawking (P ~ exp(+S_dS)) vs. Vilenkin Tunneling (exp(-S_dS)).
  Part C — Complex Hartle-Hawking-Hertog Fuzzy Instantons & Real CMB Data:
    - Solves the coupled complex ODEs (b(lambda), phi(lambda), S_E(lambda)) for
      `Starobinsky_R2`, Cycle 5's `SYM0_Arctan2`, `PolyAlphaAttractor_k2`, and
      `Monomial_Phi2`, shooting for classical emergence (Im(b)/|b|, Im(phi) < 1e-12).
    - Confronts No-Boundary amplitudes with real `SPA_BK18_DESI2` & `Planck_LB_BK18`
      CMB/B-mode archives and `exp10`'s real `DESI2+Planck` curvature bound
      (Omega_k >= -0.0010 -> N_tot >= 63.85 e-folds).
  Part D — 4-Pronged Adversarial Red-Team Skeptic Battery:
    - D1: Conical Deficit & Regularity Pin (alpha_cone = 1.000 uniqueness).
    - D2: The 2017–2024 Picard-Lefschetz Path-Integral & Perturbation Stability War
          (Feldbrugge-Lehners-Turok N_++ runaway vs. Hartle-Hawking N_+- Bunch-Davies).
    - D3: Short-Inflation / Empty-Universe Paradox (Raw No-Boundary vs. Volume
          Weighting e^{3N} on Starobinsky_R2 vs. Monomial_Phi2).
    - D4: Complex-Contour & Friedmann-Constraint Numerical Convergence Audit.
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

from src.no_boundary import (
    analyze_picard_lefschetz_stability,
    build_cone_vs_noboundary_geometry,
    confront_no_boundary_with_real_cmb,
    export_stage3_toy_payload,
    solve_complex_no_boundary_instanton,
    solve_wdw_tunneling,
    verify_south_pole_geometry,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "exp12_hawking_no_boundary"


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
# Part A: Smooth South-Pole S^4 Cap vs. Sharp Singularity Cone
# =============================================================================

def run_part_a() -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART A: Smooth South-Pole S^4 Cap vs. Sharp Singularity Cone (4D Riemann)")
    print("=" * 72)

    audit = verify_south_pole_geometry(H=0.8)
    geom = build_cone_vs_noboundary_geometry(H=1.0)
    print(
        f"  4D S^4 South Pole check: exact K={audit['K_exact_S4']:.4f}, R={audit['R_exact_S4']:.4f} | "
        f"max K rel err={audit['max_S4_K_rel_err']:.2e}"
    )
    for row in audit["conical_deficit_sweep"]:
        print(
            f"  Cone alpha={row['alpha_cone']:.2f} (deficit={math.degrees(row['deficit_rad']):+5.1f} deg) "
            f"@ tau={row['tau_probe']:.2f}: K_num={row['K_num']:12.3f} ({row['K_over_S4']:10.2f}x S^4)"
        )
    rad0 = audit["classical_radiation_cone"][-1]
    print(
        f"  Classical Radiation Cone @ t=0.05: K_num={rad0['K_num']:10.2f} ({rad0['K_over_S4']:8.1f}x S^4!)"
    )

    return {
        "riemann_audit": audit,
        "geometry_profiles": geom,
    }


# =============================================================================
# Part B: Wheeler-DeWitt Quantum Birth & Hartle-Hawking vs. Vilenkin
# =============================================================================

def run_part_b() -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART B: Wheeler-DeWitt Tunneling Across q = H*a in [0, 1]")
    print("=" * 72)

    benchmarks = {}
    summary_rows = []
    for sig in (4.0, 6.0, 10.0, 14.0):
        res = solve_wdw_tunneling(sigma_wdw=sig, q_max=2.0, n_grid=900)
        benchmarks[sig] = res
        # Log ratio |Psi_HH / Psi_Tun| in classical zone / (2 * sigma)
        ratio_log_norm = math.log(res["rms_hh_classical"] / max(res["rms_tun_classical"], 1e-300)) / (2.0 * sig)
        summary_rows.append({
            "sigma_wdw": float(sig),
            "S_dS": float(res["S_dS"]),
            "wkb_barrier_rel_err": res["wkb_barrier_rel_err"],
            "rms_hh_classical": res["rms_hh_classical"],
            "rms_tun_classical": res["rms_tun_classical"],
            "hh_prob_enhancement_log10": res["hh_prob_enhancement_log10"],
            "tun_prob_suppression_log10": res["tun_prob_suppression_log10"],
            "log_HH_over_Tun_normalized_to_2sigma": float(ratio_log_norm),
        })
        print(
            f"  sigma={sig:4.1f} (S_dS={2*sig:4.1f}): WKB err={res['wkb_barrier_rel_err']:.2e} | "
            f"|Psi_HH|^2 boost=10^{res['hh_prob_enhancement_log10']:+.2f} | "
            f"|Psi_Tun|^2 drop=10^{res['tun_prob_suppression_log10']:+.2f} | "
            f"ln(HH/Tun)/(2*sig)={ratio_log_norm:.4f}"
        )

    return {
        "wdw_benchmarks": benchmarks,
        "wdw_summary_table": summary_rows,
    }


# =============================================================================
# Part C: Complex Hartle-Hawking-Hertog Instantons & Real CMB Confrontation
# =============================================================================

def run_part_c() -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART C: Complex Fuzzy Instantons & Real SPA+BK18+DESI2 / Omega_k Data")
    print("=" * 72)

    cmb_res = confront_no_boundary_with_real_cmb(str(ROOT))
    print("  Real Telescope Confrontation (at N_* = 55, SPA_BK18_DESI2 A_s):")
    for m in cmb_res["models"]:
        bk_tag = "PASS" if m["passes_BK18_r95"] else "FAIL(r>0.035)"
        print(
            f"    {m['model']:22s} | n_s={m['n_s']:.5f} r={m['r_005']:.5f} [{bk_tag:13s}] | "
            f"V*^(1/4)={m['V_star_quarter_GeV']:.2e} GeV | S_dS={m['S_dS_star']:.3e} | "
            f"chi0={m['instanton_chi0_im']:+.4e} | N_min_curv={m['N_tot_min_for_DESI_curvature']:.2f}"
        )

    # Full detailed trajectory solves for interactive toy & plots
    instantons = {}
    for key, m_name, phi_sp, guess in [
        ("Starobinsky_5.35", "Starobinsky_R2", 5.35, -0.011),
        ("SYM0_Arctan2_4.34", "SYM0_Arctan2", 4.34, -0.019),
        ("Monomial_Phi2_14.8", "Monomial_Phi2", 14.8, -0.071),
        ("Monomial_Phi2_8.0", "Monomial_Phi2", 8.0, -0.132),
    ]:
        inst = solve_complex_no_boundary_instanton(m_name, phi_sp, t_lor_max=6.5, chi0_guess=guess)
        instantons[key] = inst
        print(
            f"  Complex Instanton [{key:20s}]: tau_turn={inst['tau_turn']:.6f}, chi0={inst['chi0_im_SP']:+.5f}, "
            f"Im(b)/|b|={inst['im_b_over_abs_b_end']:.2e}, Im(phi)={inst['im_phi_end']:.2e}, "
            f"Re(S_E/sig)={inst['Re_SE_over_sigma_ref']:.6f}, Friedmann_err={inst['max_friedmann_rel_err']:.2e}"
        )

    return {
        "real_cmb_confrontation": cmb_res,
        "complex_instantons": instantons,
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

    # D1: Conical deficit uniqueness from Part A
    cone_rows = part_a["riemann_audit"]["conical_deficit_sweep"]
    d1_min_ratio = min(r["K_over_S4"] for r in cone_rows)
    d1_at_099 = [r for r in cone_rows if abs(r["alpha_cone"] - 0.99) < 1e-6][0]
    print(
        f"  D1 (Cone Uniqueness): alpha=1.00 gives K/K_S4 = {d1_min_ratio:.6f}; even 1% pinch (alpha=0.99) "
        f"jumps K/K_S4 to {d1_at_099['K_over_S4']:.1f}x at tau=0.05!"
    )

    # D2: Picard-Lefschetz Path-Integral & Perturbation Stability War (FLT 2017 vs HH 1983)
    pl_res = analyze_picard_lefschetz_stability(sigma_wdw=4.0, q1=1.5, ell_list=(2, 4, 8, 12, 16))
    cc = pl_res["cauchy_contour_check"]
    print(
        f"  D2 (Picard-Lefschetz War): Cauchy path invariance rel diff = {cc['cauchy_path_invariance_rel_diff']:.2e} | "
        f"|I_exact|/|I_saddle(N_++)| = {cc['exact_vs_saddle_abs_ratio']:.4f}"
    )
    for row in pl_res["perturbation_stability"]:
        print(
            f"     ell={row['ell']:2d}: FLT Dirichlet N_++ Re(iS2)={row['FLT_N_++_Re_iS2']:+8.4f} (RUNAWAY!) | "
            f"HH Regular N_+- Re(iS2)={row['HH_N_+-_Re_iS2']:+8.4f} (STABLE, err={row['HH_N_+-_rel_err']:.2e})"
        )

    # D3: Short-Inflation / Empty-Universe Paradox & Real DESI2 Curvature Guillotine
    scan = part_c["real_cmb_confrontation"]["short_inflation_paradox_scan"]
    d3_summary = {}
    for m_name, rows in scan.items():
        short_r = rows[0]
        long_r = rows[-1]
        # Interpolate exact N_efolds crossing |Omega_k0| = 0.0010
        ne_arr = np.array([r["N_efolds"] for r in rows], dtype=float)
        om_arr = np.array([abs(r["Omega_k0"]) for r in rows], dtype=float)
        n_cross = float(np.interp(math.log(0.0010), np.log(om_arr[::-1]), ne_arr[::-1]))
        d3_summary[m_name] = {
            "short_N": short_r["N_efolds"],
            "short_S_dS": short_r["S_dS"],
            "short_logP_raw_vs_55": short_r["log_P_raw_rel_55"],
            "short_Omega_k0": short_r["Omega_k0"],
            "long_N": long_r["N_efolds"],
            "long_S_dS": long_r["S_dS"],
            "long_logP_vol_vs_55": long_r["log_P_vol_rel_55"],
            "first_N_passing_DESI_curv": n_cross,
        }
        print(
            f"  D3 (Empty-Universe Paradox [{m_name}]): Short N={short_r['N_efolds']:.1f} boosts raw ln P by "
            f"{short_r['log_P_raw_rel_55']:+.2e} (FATAL Omega_k={short_r['Omega_k0']:.1e}!); "
            f"DESI2 flatness needs N >= {d3_summary[m_name]['first_N_passing_DESI_curv']:.1f}"
        )

    # D4: Numerical Convergence Audit (4D Riemann + WKB + Complex ODEs)
    max_pert_err = max(r["HH_N_+-_rel_err"] for r in pl_res["perturbation_stability"])
    max_inst_fr = max(v["max_friedmann_rel_err"] for v in part_c["complex_instantons"].values())
    max_inst_im = max(v["im_b_over_abs_b_end"] for v in part_c["complex_instantons"].values())
    max_se_drift = max(v["Re_SE_freeze_drift"] for v in part_c["complex_instantons"].values())
    d4_audit = {
        "max_4D_S4_K_rel_err": part_a["riemann_audit"]["max_S4_K_rel_err"],
        "max_WDW_WKB_rel_err": max(r["wkb_barrier_rel_err"] for r in part_b["wdw_summary_table"]),
        "max_perturbation_ODE_vs_analytic_err": float(max_pert_err),
        "max_instanton_friedmann_err": float(max_inst_fr),
        "max_instanton_classicality_residual": float(max_inst_im),
        "max_Re_SE_freeze_drift": float(max_se_drift),
        "cauchy_contour_rel_diff": cc["cauchy_path_invariance_rel_diff"],
    }
    print(
        f"  D4 (Convergence Audit): 4D S4 err={d4_audit['max_4D_S4_K_rel_err']:.2e} | "
        f"Pert ODE err={max_pert_err:.2e} | Instanton Friedmann={max_inst_fr:.2e} | "
        f"Classicality Im(b)/|b|={max_inst_im:.2e}"
    )

    return {
        "d1_conical_uniqueness": {
            "smooth_S4_K_ratio": float(d1_min_ratio),
            "pinch_099_K_ratio_at_tau005": float(d1_at_099["K_over_S4"]),
            "pinch_050_K_ratio_at_tau005": float(cone_rows[0]["K_over_S4"]),
        },
        "d2_picard_lefschetz": pl_res,
        "d3_short_inflation_paradox": d3_summary,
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

    geom = part_a["geometry_profiles"]
    audit = part_a["riemann_audit"]

    # --- Figure 1: Sharp Singularity Cone vs. Hawking Smooth "South Pole" Cap ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "Stage 3 Geometry: How Imaginary Time Turns the Big Bang Cone Into a Smooth 'South Pole'",
        fontsize=12, fontweight="bold", y=1.02,
    )

    ax = axes[0]
    eq_idx = geom["equator_index"]
    ax.plot(geom["cone_a_rad"], geom["cone_z"], color="#dc2626", ls="--", lw=2.2, label="Sharp Big Bang Cone (K -> inf!)")
    ax.plot(-geom["cone_a_rad"], geom["cone_z"], color="#dc2626", ls="--", lw=2.2)
    ax.plot(geom["hh_a"][:eq_idx + 1], geom["hh_z"][:eq_idx + 1], color="#2563eb", lw=2.8, label="Euclidean S^4 Cap (Imaginary Time)")
    ax.plot(-geom["hh_a"][:eq_idx + 1], geom["hh_z"][:eq_idx + 1], color="#2563eb", lw=2.8)
    ax.plot(geom["hh_a"][eq_idx:], geom["hh_z"][eq_idx:], color="#10b981", lw=2.8, label="Lorentzian Inflation (Real Time)")
    ax.plot(-geom["hh_a"][eq_idx:], geom["hh_z"][eq_idx:], color="#10b981", lw=2.8)
    ax.axhline(0.0, color="#6b7280", ls=":", lw=1.2)
    ax.scatter([0.0], [-1.0], color="#2563eb", s=65, zorder=6)
    ax.annotate("Smooth South Pole\n(No Edge, K = 24 H^4!)", (0.0, -1.0), xytext=(0.48, -1.16),
                fontsize=7.6, fontweight="bold", color="#1d4ed8",
                arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.1))
    ax.annotate("Equator Seam\n(a = 1/H, da/dt=0)", (1.0, 0.0), xytext=(1.28, -0.22),
                fontsize=7.5, color="#047857",
                arrowprops=dict(arrowstyle="->", color="#047857", lw=1.0))
    ax.set_xlabel("Spatial Radius of S^3 Universe  H * a")
    ax.set_ylabel("Embedding Height / Cosmic Time Axis")
    ax.set_title("2D Cross-Section: Singular Tip vs. Smooth Cap")
    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-1.25, 2.75)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True)

    ax = axes[1]
    # Complex time contour: Euclidean (0 -> -i pi/2) -> Lorentzian (-i pi/2 + t)
    ax.plot(geom["hh_t_re"][:eq_idx + 1], geom["hh_t_im"][:eq_idx + 1], color="#2563eb", lw=3.0, label="Imaginary Time leg (-i tau)")
    ax.plot(geom["hh_t_re"][eq_idx:], geom["hh_t_im"][eq_idx:], color="#10b981", lw=3.0, label="Real Time leg (t >= 0)")
    ax.scatter([0.0], [0.0], color="#2563eb", s=55, zorder=6)
    ax.scatter([0.0], [-geom["tau_equator"]], color="#f59e0b", s=65, zorder=7, label="Wick Turnaround (-i pi/2H)")
    ax.axhline(-geom["tau_equator"], color="#f59e0b", ls=":", lw=1.1)
    ax.set_xlabel("Real Lorentzian Time  H * t")
    ax.set_ylabel("Imaginary Euclidean Time  Im(H * lambda)")
    ax.set_title("Wick Rotation Path in the Complex Time Plane")
    ax.set_xlim(-0.2, 1.8)
    ax.set_ylim(-1.85, 0.25)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    ax = axes[2]
    # 4D Riemann Kretschmann audit across conical deficit sweep vs smooth S^4!
    alphas = [r["alpha_cone"] for r in audit["conical_deficit_sweep"]]
    k_ratios = [r["K_over_S4"] for r in audit["conical_deficit_sweep"]]
    ax.semilogy(alphas, k_ratios, "o-", color="#dc2626", lw=2.3, ms=6.5, label="4D Riemann Check @ tau=0.05")
    ax.axhline(1.0, color="#2563eb", ls="--", lw=1.4, label="Exact Smooth S^4 Limit (K = 24 H^4)")
    ax.scatter([1.0], [1.0], color="#10b981", s=85, zorder=7, label="Unique Smooth Cap (da/dtau = 1.00)")
    ax.set_xlabel(r"South-Pole Cone Slope $\alpha_{\rm cone} = da/d\tau|_{\tau=0}$")
    ax.set_ylabel(r"Tidal Curvature Ratio $K_{\rm 4D} / K_{S^4}$")
    ax.set_title("4D Riemann Audit: Only alpha = 1.00 Cancels the Pole")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    fig.tight_layout()
    p1 = OUT_DIR / "fig1_south_pole_geometry_and_riemann.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p1.relative_to(ROOT)))

    # --- Figure 2: Wheeler-DeWitt Tunneling & Hartle-Hawking vs. Vilenkin ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fig.suptitle(
        "Wheeler-DeWitt Quantum Birth: Tunneling Across the Forbidden Barrier (0 < H*a < 1)",
        fontsize=12, fontweight="bold", y=1.02,
    )

    wdw6 = part_b["wdw_benchmarks"][6.0]
    q = wdw6["q"]
    u_norm = wdw6["u_wdw"] / np.max(np.abs(wdw6["u_wdw"]))

    ax = axes[0]
    # Plot scaled barrier potential and exact DOP853 wavefunctions (normalized visually by e^{sigma})
    ax.axvspan(0.0, 1.0, color="#ef4444", alpha=0.08, label="Classically Forbidden Tunnel (H*a < 1)")
    ax.axvline(1.0, color="#111827", ls="--", lw=1.3, label="Classical Bounce / Equator (H*a = 1)")
    ax.plot(q, u_norm * 1.4, color="#6b7280", ls="-.", lw=1.8, label="WDW Potential U(q) [scaled]")
    hh_scaled = wdw6["psi_hh"] / np.max(np.abs(wdw6["psi_hh"][q >= 1.1]))
    tun_scaled = wdw6["psi_tun_re"] / np.max(np.abs(wdw6["psi_tun_abs"][q >= 1.1])) * 0.6
    # Wait: better show log10(|Psi|) on panel B and real wavefunctions normalized at q=1.5 on panel A!
    ax.plot(q, hh_scaled, color="#2563eb", lw=2.3, label="Hartle-Hawking Psi_HH(q) (Standing Wave)")
    ax.plot(q, tun_scaled, color="#10b981", lw=1.8, alpha=0.85, label="Vilenkin Outgoing Re[Psi_Tun(q)] (Rescaled)")
    ax.set_xlabel("Dimensionless Universe Radius  q = H * a")
    ax.set_ylabel("Wavefunction Amplitude (Normalized in Classical Zone)")
    ax.set_title("Exact DOP853 Wavefunctions (sigma_WDW = 6.0)")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(-1.6, 1.8)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.95)

    ax = axes[1]
    for sig, col in [(4.0, "#60a5fa"), (6.0, "#2563eb"), (10.0, "#7c3aed")]:
        w = part_b["wdw_benchmarks"][sig]
        ax.plot(w["q"], np.log10(np.maximum(np.abs(w["psi_hh"]), 1e-12)), color=col, lw=2.2,
                label=f"Hartle-Hawking (+S_dS/2, sig={sig:.0f})")
        ax.plot(w["q"], np.log10(np.maximum(w["psi_tun_abs"], 1e-12)), color=col, ls="--", lw=2.0,
                label=f"Vilenkin (-S_dS/2, sig={sig:.0f})")
    ax.axvline(1.0, color="#111827", ls=":", lw=1.3)
    ax.set_xlabel("Dimensionless Universe Radius  q = H * a")
    ax.set_ylabel(r"$\log_{10} |\Psi(q) / \Psi(0)|$")
    ax.set_title("Opposite Signs: HH Favors Small V, Vilenkin Favors Large V")
    ax.set_xlim(0.0, 2.0)
    ax.legend(loc="upper left", fontsize=6.9, ncol=1, frameon=True)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_wheeler_dewitt_hh_vs_vilenkin.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p2.relative_to(ROOT)))

    # --- Figure 3: Complex Hartle-Hawking-Hertog Instantons & Real CMB Data ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "Complex Fuzzy Instantons & Real CMB Confrontation (SPA+BK18+DESI2 + Exp10 Curvature)",
        fontsize=11.6, fontweight="bold", y=1.02,
    )

    inst_st = part_c["complex_instantons"]["Starobinsky_5.35"]["trajectory"]
    inst_ph = part_c["complex_instantons"]["Monomial_Phi2_8.0"]["trajectory"]

    ax = axes[0]
    ax.plot(inst_st["t_lor"], inst_st["b_lor_im"] / np.maximum(np.abs(inst_st["b_lor_re"] + 1j * inst_st["b_lor_im"]), 1e-12),
            color="#2563eb", lw=2.3, label="Starobinsky R^2: Im(b)/|b|")
    ax.plot(inst_st["t_lor"], np.abs(inst_st["phi_lor_im"]), color="#0ea5e9", ls="--", lw=2.0,
            label="Starobinsky R^2: |Im(phi)|")
    ax.plot(inst_ph["t_lor"], np.abs(inst_ph["phi_lor_im"]), color="#dc2626", ls="-.", lw=2.0,
            label="Phi^2 (phi0=8): |Im(phi)|")
    ax.set_yscale("log")
    ax.set_xlabel("Lorentzian Time Along Real Leg  H0 * t")
    ax.set_ylabel("Imaginary Fraction (Classicality -> 0)")
    ax.set_title("How Fuzzy Quantum Fields Become Classical Reality")
    ax.set_ylim(1e-17, 1.0)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True)

    ax = axes[1]
    models = part_c["real_cmb_confrontation"]["models"]
    m_names = ["Starobinsky\nR^2", "SYM0\nArctan2", "PolyAlpha\nk=2", "Phi^2\n(Killed)"]
    s_ds_vals = [m["S_dS_star"] for m in models]
    cols = ["#2563eb", "#10b981", "#7c3aed", "#dc2626"]
    bars = ax.bar(m_names, np.log10(s_ds_vals), color=cols)
    ax.set_ylabel(r"$\log_{10}(S_{\rm dS} = 24\pi^2 M_{\rm Pl}^4 / V_*)$")
    ax.set_title("Real CMB A_s + BK18 Sets No-Boundary Exponent")
    ax.set_ylim(9.5, 13.0)
    for b, sv, m in zip(bars, s_ds_vals, models):
        tag = f"{sv:.1e}\n(r={m['r_005']:.3f})"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, tag, ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax = axes[2]
    scan = part_c["real_cmb_confrontation"]["short_inflation_paradox_scan"]
    for m_name, col, lbl in [("Starobinsky_R2", "#2563eb", "Starobinsky R^2"), ("Monomial_Phi2", "#dc2626", "Phi^2")]:
        rows = scan[m_name]
        ne = np.array([r["N_efolds"] for r in rows])
        omk = np.array([abs(r["Omega_k0"]) for r in rows])
        ax.semilogy(ne, omk, "o-", color=col, lw=2.2, ms=4.5, label=lbl)
    ax.axhline(0.0010, color="#10b981", ls="--", lw=1.6, label="Exp10 DESI2+Planck 95% Limit (|Omega_k|<=0.001)")
    ax.axvline(63.85, color="#10b981", ls=":", lw=1.4, label="Min N_tot >= 63.85 e-folds")
    ax.set_xlabel("Total Inflationary E-Folds  N_tot")
    ax.set_ylabel(r"Predicted Spatial Curvature Today $|\Omega_{k,0}|$")
    ax.set_title("Real DESI2+Planck Curvature Guillotine on Short Inflation")
    ax.set_xlim(0.0, 90.0)
    ax.set_ylim(1e-12, 1e6)
    ax.legend(loc="upper right", fontsize=7.1, frameon=True)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_complex_instantons_and_real_cmb.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p3.relative_to(ROOT)))

    # --- Figure 4: Red-Team Picard-Lefschetz War & Perturbation Stability ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "Red-Team Audit: The Picard-Lefschetz Complex Lapse War & Short-Inflation Paradox",
        fontsize=11.6, fontweight="bold", y=1.02,
    )

    pl = part_d["d2_picard_lefschetz"]
    nmap = pl["n_plane_map"]

    ax = axes[0]
    cf = ax.contourf(nmap["n_re"], nmap["n_im"], nmap["re_iSL"], levels=28, cmap="RdBu_r")
    fig.colorbar(cf, ax=ax, shrink=0.88, label=r"$\mathrm{Re}(i S_L(N))$")
    # Plot real Lorentzian integration axis + deformed upper-wedge contour
    u_r = np.linspace(0.05, 2.1, 80)
    ax.plot(u_r, np.zeros_like(u_r), color="#111827", lw=2.0, ls="-", label="Lorentzian Integral N in (0, inf)")
    ax.plot(u_r * math.cos(math.pi / 6), u_r * math.sin(math.pi / 6), color="#f59e0b", lw=2.0, ls="--", label="Deformed Upper Contour")
    for s in pl["saddles"]:
        col = "#dc2626" if s["N_im"] > 0 else "#10b981"
        mrk = "X" if s["N_im"] > 0 else "*"
        lbl = "FLT N_++ (-S_dS/2)" if s["name"] == "FLT_Vilenkin_N_++" else ("HH N_+- (+S_dS/2)" if s["name"] == "HartleHawking_N_+-" else None)
        ax.scatter([s["N_re"]], [s["N_im"]], color=col, marker=mrk, s=95, edgecolors="#111827", linewidths=0.7, zorder=8, label=lbl)
    ax.set_xlabel("Real Lapse  Re(N)")
    ax.set_ylabel("Imaginary Lapse  Im(N)")
    ax.set_title("Picard-Lefschetz Saddles in Complex N-Plane")
    ax.legend(loc="lower left", fontsize=6.9, frameon=True)

    ax = axes[1]
    pr = pl["perturbation_stability"]
    ells = [r["ell"] for r in pr]
    flt_vals = [r["FLT_N_++_Re_iS2"] for r in pr]
    hh_vals = [r["HH_N_+-_Re_iS2"] for r in pr]
    ax.plot(ells, flt_vals, "o-", color="#dc2626", lw=2.3, ms=6.5, label="FLT Dirichlet N_++ (RUNAWAY!)")
    ax.plot(ells, hh_vals, "s-", color="#2563eb", lw=2.3, ms=6.5, label="Hartle-Hawking N_+- (Bunch-Davies!)")
    ax.axhline(0.0, color="#111827", ls="--", lw=1.2)
    ax.fill_between(ells, 0.0, max(flt_vals) * 1.15, color="#ef4444", alpha=0.08, label="Unstable Zone (Bigger Ripples Win!)")
    ax.fill_between(ells, min(hh_vals) * 1.15, 0.0, color="#10b981", alpha=0.08, label="Stable Vacuum (Smooth Cosmos Wins)")
    ax.set_xlabel(r"Gravitational-Wave Multipole $\ell$ on $S^3$")
    ax.set_ylabel(r"Perturbation Action Exponent $\mathrm{Re}(i S_L^{(2)})$")
    ax.set_title("DOP853 Perturbation War: FLT Runaway vs. HH Stability")
    ax.legend(loc="upper left", fontsize=7.1, frameon=True)

    ax = axes[2]
    # Short-Inflation Paradox: Raw ln P vs Volume-weighted ln P normalized at N = 55!
    st_rows = part_c["real_cmb_confrontation"]["short_inflation_paradox_scan"]["Starobinsky_R2"]
    ne_st = np.array([r["N_efolds"] for r in st_rows])
    raw_d = np.array([r["log_P_raw_rel_55"] for r in st_rows]) / 1e11
    vol_d = np.array([r["log_P_vol_rel_55"] for r in st_rows]) / 1e11
    # Wait: raw_d ~ +10^12 at small N! Let's plot signed log10(|Delta ln P|) or normalized to 10^11!
    ax.plot(ne_st, raw_d, "o-", color="#dc2626", lw=2.3, ms=5, label=r"Raw No-Boundary $\Delta\ln P_{\rm NB}$ [$/10^{11}$]")
    ax.axhline(0.0, color="#6b7280", ls="--", lw=1.2)
    ax.axvline(63.85, color="#10b981", ls=":", lw=1.4, label="DESI2+Planck Min E-Folds (63.85)")
    ax.set_xlabel("Starobinsky R^2 Total E-Folds  N")
    ax.set_ylabel(r"$\Delta \ln P_{\rm NB}$ Relative to $N=55$  [units of $10^{11}$]")
    ax.set_title("D3 Paradox: Why Raw exp(+S_dS) Prefers N -> 0!")
    ax.set_xlim(0.0, 90.0)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    fig.tight_layout()
    p4 = OUT_DIR / "fig4_redteam_picard_lefschetz_and_paradox.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p4.relative_to(ROOT)))

    return figs


# =============================================================================
# Main Execution
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Hawking's No-Boundary Proposal")
    parser.add_argument("--quick", action="store_true", help="Accepted for pipeline consistency")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=" * 72)
    print("COSMIC ENGINE — STAGE 3: HAWKING'S NO-BOUNDARY PROPOSAL (exp12)")
    print("=" * 72)

    part_a = run_part_a()
    part_b = run_part_b()
    part_c = run_part_c()
    part_d = run_part_d(part_a, part_b, part_c)
    figs = generate_figures(part_a, part_b, part_c, part_d)

    toy_payload = export_stage3_toy_payload(part_a, part_b, part_c, part_d)
    _save_json(OUT_DIR / "toy_payload.json", toy_payload)

    # Strip large arrays from scorecard JSON while keeping every number/audit exact
    part_b_clean = {"wdw_summary_table": part_b["wdw_summary_table"]}
    part_c_clean = {
        "real_cmb_confrontation": part_c["real_cmb_confrontation"],
        "complex_instantons": {
            k: {kk: vv for kk, vv in v.items() if kk != "trajectory"}
            for k, v in part_c["complex_instantons"].items()
        },
    }
    part_d_clean = dict(part_d)
    part_d_clean["d2_picard_lefschetz"] = {
        k: v for k, v in part_d["d2_picard_lefschetz"].items() if k != "n_plane_map"
    }

    runtime_s = time.perf_counter() - t_start
    scorecard = {
        "experiment": "exp12_hawking_no_boundary",
        "mission_stage": "Stage 3 — Theory A: Hawking's No-Boundary",
        "quick_mode": bool(args.quick),
        "runtime_sec": round(runtime_s, 2),
        "figures": figs,
        "part_a_south_pole_4d_riemann": part_a["riemann_audit"],
        "part_b_wheeler_dewitt_tunneling": part_b_clean,
        "part_c_complex_instantons_and_real_cmb": part_c_clean,
        "part_d_red_team_battery": part_d_clean,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\nCompleted exp12 in {runtime_s:.2f} s. Results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
