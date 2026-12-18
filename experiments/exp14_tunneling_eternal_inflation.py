"""
Experiment 14 (Cycle 13 / Cosmic Origin Mission Spine — Stage 5: Theory C: Quantum Tunneling & Eternal Inflation).

Directly attacks Stage 5 of `MISSION_SPINE.md`:
  "How can a universe emerge from a quantum vacuum state ('nothing' that isn't classical nothing)
   and inflate into a macroscopic cosmos with near-zero net energy?"

Four Scientific Parts:
  Part A — Zero-Net-Energy Ledger & Vilenkin Outgoing-Wave WDW Tunneling:
    - Verifies closed S^3 (k=+1) Hamiltonian constraint E_mat + E_grav = 0 across 60 e-folds of
      de Sitter inflation (volume grows >10^78) AND dynamic Starobinsky R^2 slow-roll + reheating.
    - Solves the exact DOP853 Wheeler-DeWitt outgoing-wave ODE (Vilenkin tunneling) vs. standing-wave
      Hartle-Hawking boundary condition, auditing probability current J_q and WKB slope (-2 vs +2).
  Part B — Coleman-De Luccia (CDL) False-Vacuum Decay & Hawking-Moss Crossover:
    - Solves coupled O(4) Euclidean Einstein-scalar bounce ODEs via bisection shooting across
      flat-space Coleman, thin-wall gravitational CDL suppression, thick-wall bubbles, and the
      Jensen-Steinhardt crossover (beta_JS = |V''_top| / H_top^2 = 4).
  Part C — Stochastic Eternal Inflation & Real `SPA+BK18+DESI2` Confrontation:
    - Maps R(phi) = sqrt(P_zeta(phi)) and eternal-inflation onset phi_et across Starobinsky_R2,
      SYM0_Arctan2, PolyAlphaAttractor_k2, and Monomial_Phi2 normalized to real public CMB/BAO data.
    - Solves exact 1D Fokker-Planck tridiagonal eigenvalues (volume-eternal transition R_crit = 1/sqrt(6))
      and validates against 12,000-walker vectorized Langevin Monte Carlo + 28x28 pocket-universe map.
  Part D — 4-Pronged Adversarial Red-Team Skeptic Battery:
    - D1: Measure Problem & Youngness Paradox (proper-time vs scale-factor cutoff).
    - D2: Real `exp10` DESI2+Planck+CC+PP open-bubble curvature (Omega_k), Vilenkin Planck-wall overshoot & TCC.
    - D3: Energy-ledger honesty (closed GR vs Newtonian -0.30) & BGV past-incompleteness (<= 7.39 e-folds).
    - D4: Complete numerical convergence audit.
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

from src.tunneling_eternal import (
    RHO_PLANCK_IN_MPL4,
    analyze_eternal_thresholds_real_cmb,
    export_stage5_toy_payload,
    run_cdl_and_hm_suite,
    run_stage5_red_team,
    solve_fokker_planck_and_langevin,
    solve_vilenkin_vs_hh_wdw,
    verify_zero_energy_ledger,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "exp14_tunneling_eternal_inflation"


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


def _style_mpl() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f9fafb",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "legend.fontsize": 8.0,
        "legend.framealpha": 0.92,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "font.family": "DejaVu Sans",
    })


def make_fig1(energy: dict[str, Any], wdw: dict[str, Any], out_path: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=170)
    fig.suptitle(
        "Stage 5A: Zero-Net-Energy Universe & Vilenkin Outgoing-Wave Quantum Tunneling",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    # (A) Zero-net-energy ledger
    ax = axs[0, 0]
    dp = energy["deSitter_plot"]
    th = np.array(dp["t_H"])
    em = np.array(dp["E_mat"]) / dp["E_mat"][0]
    eg = np.array(dp["E_grav"]) / dp["E_mat"][0]
    en = np.array(dp["E_net"]) / dp["E_mat"][0]
    ax.plot(th, em, color="#2563eb", lw=2.3, label=r"$+E_{\rm vac}$ (Matter/Vacuum Energy $\propto a^3$)")
    ax.plot(th, eg, color="#dc2626", lw=2.3, label=r"$-E_{\rm grav}$ (Gravity + Curvature)")
    ax.plot(th, en, color="#059669", lw=2.0, ls="--", label=r"$E_{\rm net}=E_{\rm vac}+E_{\rm grav}=0$")
    ax.set_title(f"(A) Closed $S^3$ Energy Ledger (60 e-folds err $\\leq {energy['max_rel_energy_residual_deSitter']:.1e}$)")
    ax.set_xlabel(r"Cosmic Time After Tunneling Exit ($H t$)")
    ax.set_ylabel(r"Energy / $E_{\rm vac}(t=0)$")
    ax.set_yscale("symlog", linthresh=5.0)
    ax.legend(loc="upper left")

    # (B) Dynamic Starobinsky slow-roll + reheating fractions
    ax = axs[0, 1]
    dyn = energy["dynamic_starobinsky_reheating"]
    nn = np.array(dyn["N_efolds"])
    ax.stackplot(
        nn,
        np.array(dyn["frac_vac"]),
        np.array(dyn["frac_kin"]),
        np.array(dyn["frac_rad"]),
        labels=["Vacuum $V(\\phi)$", "Kinetic $\\frac{1}{2}\\dot{\\phi}^2$", "Hot Radiation $\\rho_r$"],
        colors=["#7c3aed", "#f59e0b", "#ef4444"],
        alpha=0.82,
    )
    ax.set_title(f"(B) Inflation $\\to$ Reheating ($E_{{\\rm tot}}=0$, err $\\leq {energy['max_rel_energy_residual_dynamic']:.1e}$)")
    ax.set_xlabel("Post-Tunneling e-folds $N$")
    ax.set_ylabel("Fraction of Positive Energy Budget")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center left")

    # (C) Wheeler-DeWitt barrier wavefunctions
    ax = axs[1, 0]
    pr = wdw["profiles"]
    q = np.array(pr["q"])
    ax.axvspan(0.0, 1.0, color="#fde68a", alpha=0.35, label="Forbidden Quantum Barrier ($Ha < 1$)")
    ax.plot(q, pr["log10_psi_V_sq"], color="#2563eb", lw=2.2, label=r"Vilenkin $|\Psi_V|^2$ (Outgoing $J_q>0$)")
    ax.plot(q, pr["log10_psi_HH_sq"], color="#d97706", lw=2.2, ls="--", label=r"Hartle-Hawking $|\Psi_{\rm HH}|^2$ ($J_q=0$)")
    ax.axvline(1.0, color="#334155", ls=":", lw=1.2)
    ax.set_title(f"(C) Exact DOP853 Wheeler-DeWitt ($\\sigma={wdw['sigma_wdw']:.0f}$, $J$ err={wdw['J_vilenkin_rel_err']:.1e})")
    ax.set_xlabel(r"Dimensionless Universe Size $q = H a$")
    ax.set_ylabel(r"$\log_{10}|\Psi(q)|^2$ (Normalized at $q=0$)")
    ax.set_ylim(-14, 14)
    ax.legend(loc="lower right")

    # (D) WKB scaling sign flip across sigma
    ax = axs[1, 1]
    sc = wdw["sigma_scan"]
    sig = np.array(sc["sigma"])
    ax.plot(sig, sc["log10_P_V_num"], "o", color="#2563eb", ms=6, label=f"Vilenkin ODE (slope {wdw['asymptotic_slope_dlnP_dsigma_Vilenkin']:.2f})")
    ax.plot(sig, sc["log10_P_V_wkb"], "-", color="#2563eb", alpha=0.65, lw=1.6, label=r"WKB $\exp(-S_{\rm dS})$ (exact $-2.00$)")
    ax.plot(sig, sc["log10_P_HH_num"], "s", color="#d97706", ms=6, label=f"Hawking ODE (slope {wdw['asymptotic_slope_dlnP_dsigma_HH']:+.2f})")
    ax.plot(sig, sc["log10_P_HH_wkb"], "--", color="#d97706", alpha=0.65, lw=1.6, label=r"WKB $\exp(+S_{\rm dS})$ (exact $+2.00$)")
    ax.set_title(r"(D) Opposite Birth Odds: High-$V$ (Vilenkin) vs Calm-$V$ (Hawking)")
    ax.set_xlabel(r"Barrier Action $\sigma = S_{\rm dS}/2 = 12\pi^2 M_{\rm Pl}^4 / V$")
    ax.set_ylabel(r"$\log_{10} P_{\rm birth}$")
    ax.legend(loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_fig2(cdl: dict[str, Any], out_path: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=170)
    fig.suptitle(
        "Stage 5B: Coleman-De Luccia False-Vacuum Decay & Hawking-Moss Crossover",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    # (A) Asymmetric Double-Well potential (thick_wall_visual)
    ax = axs[0, 0]
    vis = cdl["thick_wall_visual"]
    pi = vis["potential_info"]
    lam, v, eps = pi["lam"], pi["v"], pi["eps"]
    p_grid = np.linspace(-1.45 * v, 1.45 * v, 300)
    v_shift = - (lam * (pi["phi_T"] ** 2 - v * v) ** 2 + (eps / (2.0 * v)) * (pi["phi_T"] - v))
    v_vals = lam * (p_grid ** 2 - v * v) ** 2 + (eps / (2.0 * v)) * (p_grid - v) + v_shift
    ax.plot(p_grid, v_vals, color="#0f172a", lw=2.3)
    ax.scatter([pi["phi_F"], pi["phi_top"], pi["phi_T"]], [pi["V_F"], pi["V_top"], pi["V_T"]],
               color=["#dc2626", "#f59e0b", "#059669"], s=65, zorder=5)
    ax.annotate("False Vacuum\n(Parent dS)", (pi["phi_F"], pi["V_F"]), xytext=(6, 26),
                textcoords="offset points", ha="left", fontsize=7.8, color="#dc2626", fontweight="bold")
    ax.annotate("Barrier Top\n(Hawking-Moss)", (pi["phi_top"], pi["V_top"]), xytext=(0, 11),
                textcoords="offset points", ha="center", fontsize=8, color="#b45309", fontweight="bold")
    ax.annotate("True Vacuum\n(Open Bubble!)", (pi["phi_T"], pi["V_T"]), xytext=(-14, 24),
                textcoords="offset points", ha="right", fontsize=7.8, color="#059669", fontweight="bold")
    ax.annotate("", xy=(0.82 * pi["phi_T"], pi["V_F"]), xytext=(0.82 * pi["phi_F"], pi["V_F"]),
                arrowprops=dict(arrowstyle="->", color="#2563eb", lw=2.0, ls="--"))
    ax.text(0.02, pi["V_F"] * 1.07, "CDL Quantum Tunneling", ha="center", fontsize=7.8, color="#2563eb", fontweight="bold")
    ax.set_title("(A) False-Vacuum Landscape Potential")
    ax.set_xlabel(r"Scalar Field $\phi\ [M_{\rm Pl}]$")
    ax.set_ylabel(r"$V(\phi)\ [M_{\rm Pl}^4]$")

    # (B) Exact O(4) CDL bounce profile (thin-wall + thick-wall)
    ax = axs[0, 1]
    tw = cdl["thin_wall_grav"]
    if tw["cdl_exists"]:
        pr_tw = tw["profile"]
        ax.plot(pr_tw["xi"], pr_tw["phi"], color="#2563eb", lw=2.3, label=f"Thin-wall CDL ($B={tw['B_CDL']:.0f}$, err={tw['shoot_residual']:.1e})")
    pr_v = vis["profile"]
    ax.plot(pr_v["xi"], pr_v["phi"], color="#7c3aed", lw=2.1, ls="--", label=f"Thick-wall CDL ($B={vis['B_CDL']:.0f}$)")
    ax.set_title("(B) Exact DOP853 $O(4)$ Bubble Wall Profiles $\\phi(\\xi)$")
    ax.set_xlabel(r"Euclidean Radial Distance $\xi\ [M_{\rm Pl}^{-1}]$")
    ax.set_ylabel(r"Field Value $\phi(\xi)\ [M_{\rm Pl}]$")
    ax.legend(loc="upper right")

    # (C) Gravitational suppression of CDL action vs analytic formula
    ax = axs[1, 0]
    gs = cdl["grav_suppression_sweep"]
    gv = [r["g_grav"] for r in gs]
    b_num = [r["B_CDL"] for r in gs]
    b_tw = [r["B_CDL_thinwall"] for r in gs]
    ax.plot(gv, b_num, "o-", color="#2563eb", lw=2.0, ms=6.5, label="Exact Numerical CDL ($B_{\\rm CDL}$)")
    ax.plot(gv, b_tw, "--", color="#f59e0b", lw=2.0, label=r"Thin-Wall Analytic $B_0/(1+(R_0 H_F/2)^2)^2$")
    ax.set_title("(C) Gravity Helps False-Vacuum Bubbles Tunnel Faster!")
    ax.set_xlabel(r"Gravitational Coupling $g = 1/M_{\rm Pl}^2$ (0 = Flat Coleman)")
    ax.set_ylabel("Euclidean Tunneling Action $B$ (Lower = Faster)")
    ax.legend(loc="upper right")

    # (D) Jensen-Steinhardt crossover beta_JS = 4
    ax = axs[1, 1]
    js = cdl["jensen_steinhardt_sweep"]
    betas = np.array([r["beta_JS"] for r in js])
    b_hm = np.array([r["B_HM"] for r in js])
    b_cdl_js = np.array([r["B_CDL"] if r["B_CDL"] is not None else np.nan for r in js])
    ax.plot(betas, b_hm, "s--", color="#dc2626", lw=2.0, ms=6, label="Hawking-Moss Thermal Hop ($B_{\\rm HM}$)")
    ax.plot(betas, b_cdl_js, "o-", color="#2563eb", lw=2.2, ms=6.5, label="CDL Quantum Bounce ($B_{\\rm CDL}$)")
    ax.axvline(4.0, color="#0f172a", ls=":", lw=1.6, label=r"Jensen-Steinhardt Cutoff $\beta_{\rm JS}=4$")
    ax.axvspan(0.8, 4.0, color="#fecaca", alpha=0.28, label="No CDL Solution (HM Only!)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.2, 85.0)
    ax.set_title(r"(D) CDL $\to$ Hawking-Moss Crossover ($\beta_{\rm JS}=|V''_{\rm top}|/H_{\rm top}^2$)")
    ax.set_xlabel(r"Barrier Sharpness $\beta_{\rm JS}$")
    ax.set_ylabel("Bounce Action $B$")
    ax.legend(loc="lower right", fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_fig3(ecmb: dict[str, Any], fp: dict[str, Any], out_path: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=170)
    fig.suptitle(
        "Stage 5C: Stochastic Eternal Inflation, Real SPA+BK18+DESI2 & Fractal Pockets",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    colors = {
        "Starobinsky_R2": "#2563eb",
        "SYM0_Arctan2": "#059669",
        "PolyAlphaAttractor_k2": "#7c3aed",
        "Monomial_Phi2": "#dc2626",
    }

    # (A) Quantum kick vs classical roll ratio R(phi)
    ax = axs[0, 0]
    for m in ecmb["models"]:
        name = m["model"]
        cv = ecmb["drift_curves"][name]
        ax.plot(cv["phi"], cv["R_q_over_cl"], color=colors[name], lw=2.1,
                label=f"{name} ($\\phi_{{\\rm et}}={m['phi_et_mpl']:.1f}$)")
        ax.scatter([cv["phi_star"]], [m["R_at_cmb_pivot"]], color=colors[name], s=42, zorder=5, edgecolors="k")
    ax.axhline(1.0, color="#0f172a", ls="--", lw=1.3, label=r"$R=1$ (Quantum = Classical)")
    ax.axhline(1.0 / math.sqrt(6.0), color="#d97706", ls=":", lw=1.5, label=r"$R=0.408$ (Volume Eternal Onset)")
    ax.axhline(math.sqrt(ecmb["real_data_anchors"]["SPA_BK18_DESI2_A_s"]), color="#64748b", ls="-.", lw=1.0,
               label=r"Real CMB Pivot ($R=\sqrt{A_s}=4.6\times 10^{-5}$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 20)
    ax.set_title(r"(A) Quantum Jump / Classical Roll $R(\phi)=\sqrt{P_\zeta(\phi)}$")
    ax.set_xlabel(r"Inflaton Field $\phi\ [M_{\rm Pl}]$")
    ax.set_ylabel(r"$R = (H/2\pi) / |\Delta\phi_{\rm cl}|$")
    ax.legend(loc="lower right", fontsize=7.0)

    # (B) Real BK18 r vs V_et / rho_Planck
    ax = axs[0, 1]
    label_offsets = {
        "Starobinsky_R2": (0, -18),
        "PolyAlphaAttractor_k2": (0, 13),
        "SYM0_Arctan2": (8, 8),
        "Monomial_Phi2": (-10, 12),
    }
    label_align = {
        "Starobinsky_R2": "center",
        "PolyAlphaAttractor_k2": "center",
        "SYM0_Arctan2": "left",
        "Monomial_Phi2": "center",
    }
    for m in ecmb["models"]:
        name = m["model"]
        ax.scatter([m["r_005"]], [m["V_et_over_rho_Planck"]], color=colors[name], s=110, edgecolors="k", zorder=5)
        ax.annotate(name.replace("_", " "), (m["r_005"], m["V_et_over_rho_Planck"]),
                    xytext=label_offsets[name], textcoords="offset points",
                    ha=label_align[name], fontsize=7.8, fontweight="bold", color=colors[name])
    r95 = ecmb["real_data_anchors"]["SPA_BK18_DESI2_r95"]
    ax.axvline(r95, color="#dc2626", ls="--", lw=1.6, label=f"BK18 95% Limit ($r<{r95:.4f}$)")
    ax.axvspan(r95, 0.3, color="#fecaca", alpha=0.25, label="Ruled Out by Real BICEP/Keck")
    ax.axhline(0.05, color="#334155", ls=":", lw=1.4, label=r"Planck Wall Danger ($0.05\,\rho_{\rm Pl}$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.5e-3, 0.28)
    ax.set_ylim(1e-14, 1.0)
    ax.set_title(r"(B) Sub-Planckian Eternal Inflation vs Real BK18 Gate")
    ax.set_xlabel(r"Tensor-to-Scalar Ratio $r_{0.05}$")
    ax.set_ylabel(r"Energy Density at Eternal Onset $V_{\rm et} / \rho_{\rm Pl}$")
    ax.legend(loc="lower right", fontsize=7.5)

    # (C) Volume-weighted eternal phase transition (Langevin 12k vs FP)
    ax = axs[1, 0]
    reg_cols = {"Classical (R=0.32)": "#64748b", "Critical (R=0.45)": "#d97706", "Eternal (R=1.00)": "#7c3aed"}
    for label, rec in fp["langevin_ensembles"].items():
        tn = np.array(rec["t_N"])
        sf = np.array(rec["surv_frac"])
        lv = np.array(rec["log10_vol"])
        m_alive = sf > 0.0
        ax.plot(tn[m_alive], lv[m_alive], color=reg_cols[label], lw=2.3,
                label=f"{label}: $3-\\lambda_0={rec['vol_growth_rate_fp']:+.2f}$")
        slope_fp = rec["vol_growth_rate_fp"] / math.log(10.0)
        ref = lv[20] + slope_fp * (tn - tn[20])
        ax.plot(tn[20:], ref[20:], ls="--", color=reg_cols[label], alpha=0.6, lw=1.3)
    ax.set_ylim(-6, 38)
    ax.set_title(f"(C) Volume-Weighted Explosion (12k Walkers vs FP, diff={fp['mc_vs_fp_rel_diff_R1']*100:.1f}%)")
    ax.set_xlabel("Inflating e-folds $N$")
    ax.set_ylabel(r"$\log_{10}(\mathrm{Total\ Inflating\ Volume} / V_0)$")
    ax.legend(loc="upper left", fontsize=7.8)

    # (D) 28x28 stochastic fractal pocket-universe map
    ax = axs[1, 1]
    pm = fp["pocket_map_28x28"]
    alive = np.array(pm["alive"])
    age = np.array(pm["pocket_age"], dtype=float)
    img = np.where(alive == 1, 25.0, age)
    im = ax.imshow(img, cmap="magma", vmin=1, vmax=25, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Pocket Birth e-fold (25 = Still Inflating!)")
    ax.set_title(f"(D) 28×28 Pocket-Universe Map ({pm['inflating_pct']:.1f}% Still Inflating)")
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_fig4(rt: dict[str, Any], out_path: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=170)
    fig.suptitle(
        "Stage 5D: Adversarial Red-Team Skeptic Verdict (Measure, Open Bubble, Vilenkin & BGV)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    # (A) D1: Measure Problem (Proper-time Youngness Paradox vs Scale-Factor)
    ax = axs[0, 0]
    d1 = rt["d1_measure_problem"]
    ax.plot(d1["t_cuts"], d1["log10_ratio_proper"], color="#dc2626", lw=2.4,
            label=r"Proper-Time Cutoff ($t$): Youngness Blow-Up!")
    ax.plot(d1["t_cuts"], d1["log10_ratio_scalefactor"], color="#059669", lw=2.4, ls="--",
            label=r"Scale-Factor Cutoff ($N$): Finite Ratio")
    ax.set_title(f"(A) D1 Measure Trap ($H_A/H_B={d1['H_A_over_H_B']:.2f}$ $\\to 10^{{{d1['log10_ratio_proper_t40_pure']:.1f}}}\\times$ Swing!)")
    ax.set_xlabel(r"Time Cutoff Parameter ($H_B t$ or $N$)")
    ax.set_ylabel(r"$\log_{10}(N_{\rm Vacuum\ A} / N_{\rm Vacuum\ B})$")
    ax.legend(loc="upper left")

    # (B) D2: Real exp10 DESI2+Planck+CC+PP open-bubble curvature check
    ax = axs[0, 1]
    d2 = rt["d2_real_data_open_bubble_and_tcc"]
    exp10_path = ROOT / "results" / "exp10_rewinding_the_clock" / "scorecard.json"
    with exp10_path.open() as f:
        s10_scan = json.load(f)["part_d_red_team_battery"]["d2_closed_curvature_scan"]
    oks = [r["omega_k"] for r in s10_scan]
    dchis = [r["dchi2_vs_flat"] for r in s10_scan]
    ax.plot(oks, dchis, "o-", color="#2563eb", lw=2.2, ms=6, label="Real DESI2+Planck+CC+PP (exp10)")
    ax.axvspan(0.0, 0.009, color="#bbf7d0", alpha=0.3, label="Open CDL Bubble Side ($\\Omega_k > 0$)")
    ax.axhline(0.0, color="#64748b", ls=":", lw=1.0)
    ax.axhline(4.0, color="#dc2626", ls="--", lw=1.2, label="95% CL Threshold ($\\Delta\\chi^2 = 4$)")
    ax.scatter([d2["exp10_best_Omega_k"]], [d2["exp10_dchi2_best_vs_flat"]], color="#059669", s=95, zorder=5,
               label=f"Best $\\Omega_k={d2['exp10_best_Omega_k']:+.4f}$ ($\\Delta\\chi^2={d2['exp10_dchi2_best_vs_flat']:.2f}$)")
    ax.set_xlim(-0.006, 0.0085)
    ax.set_ylim(-6, 42)
    ax.set_title(f"(B) D2 CDL Open Bubble Needs $N_{{\\rm in}}\\geq {d2['cdl_open_bubble_N_in_min_95']:.2f}$ e-folds")
    ax.set_xlabel(r"Spatial Curvature $\Omega_{k,0}$ (Positive = Open Bubble)")
    ax.set_ylabel(r"$\Delta\chi^2$ vs. Flat $\Lambda$CDM")
    ax.legend(loc="upper right", fontsize=7.3)

    # (C) D2b: Vilenkin Planck-wall overshoot & TCC tension
    ax = axs[1, 0]
    labels = ["Starobinsky\n$R^2$", "SYM0\nArctan$^2$", "$\\Phi^2$\n(Killed BK18)", "Planck Wall\n($\\rho_{\\rm Pl}$)"]
    s_vals = [2.115e12, 6.998e11, 5.205e10, d2["vilenkin_S_dS_at_Planck"]]
    bar_cols = ["#2563eb", "#059669", "#dc2626", "#7c3aed"]
    ax.bar(labels, s_vals, color=bar_cols, alpha=0.85, edgecolor="#0f172a")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 1e14)
    ax.set_title(r"(C) D2b Vilenkin Overshoot ($S_{\rm dS}$: Lower = Favored by $e^{-S_{\rm dS}}$!)")
    ax.set_ylabel(r"de Sitter Entropy $S_{\rm dS} = 24\pi^2 M_{\rm Pl}^4 / V$")
    for i, sv in enumerate(s_vals):
        ax.text(i, sv * 1.45, f"{sv:.2e}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # (D) D3: Energy Ledger Honesty & BGV Past Boundary
    ax = axs[1, 1]
    d3 = rt["d3_energy_honesty_and_bgv"]
    items = ["Closed $S^3$ GR\n$E_{\\rm net}/E_{\\rm mat}$", "Newtonian Sphere\n$U/Mc^2$ Heuristic", "Earth BGV Bound\n(Max Past e-folds)"]
    vals = [abs(d3["closed_S3_Hamiltonian_constraint"]), abs(d3["newtonian_sphere_binding_ratio"]), d3["bgv_max_past_efolds_earth"]]
    cols = ["#059669", "#d97706", "#dc2626"]
    bars = ax.barh(items, vals, color=cols, alpha=0.85, edgecolor="#0f172a")
    ax.set_xlim(0, 11.4)
    for bar, txt in zip(bars, ["0.000 (Exact Constraint)", "-0.300 (Factor != -1!)", f"{d3['bgv_max_past_efolds_earth']:.3f} e-folds (Finite Past!)"]):
        ax.text(bar.get_width() + 0.18, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=7.8, fontweight="bold")
    ax.set_title("(D) D3 Free-Lunch Check & BGV Past-Incompleteness")
    ax.set_xlabel("Magnitude (dimensionless ratio or e-folds)")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    _style_mpl()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    n_walkers = 4000 if args.quick else 12000
    n_steps = 400 if args.quick else 600
    nx_fp = 120 if args.quick else 180

    print("[Stage 5] Part A — Zero-Net-Energy Ledger & Vilenkin Outgoing-Wave WDW...")
    energy_res = verify_zero_energy_ledger(h_val=0.10, n_efolds_ds=60.0)
    wdw_res = solve_vilenkin_vs_hh_wdw(sigma_wdw=10.0, q_max=2.2, n_grid=900)
    print(f"  deSitter err={energy_res['max_rel_energy_residual_deSitter']:.2e}, "
          f"dyn err={energy_res['max_rel_energy_residual_dynamic']:.2e}, "
          f"J_err={wdw_res['J_vilenkin_rel_err']:.2e}, "
          f"slopes=(V:{wdw_res['asymptotic_slope_dlnP_dsigma_Vilenkin']:.3f}, HH:{wdw_res['asymptotic_slope_dlnP_dsigma_HH']:+.3f})")

    print("[Stage 5] Part B — Coleman-De Luccia & Hawking-Moss Crossover...")
    cdl_suite = run_cdl_and_hm_suite()
    tw_g = cdl_suite["thin_wall_grav"]
    print(f"  thin_wall_grav: exists={tw_g['cdl_exists']}, B_CDL={tw_g.get('B_CDL')}, "
          f"B_tw={tw_g.get('B_CDL_thinwall')}, shoot_res={tw_g.get('shoot_residual')}")

    print("[Stage 5] Part C — Stochastic Eternal Inflation & Real SPA+BK18+DESI2...")
    eternal_cmb = analyze_eternal_thresholds_real_cmb(str(ROOT))
    staro_m = next(m for m in eternal_cmb["models"] if m["model"] == "Starobinsky_R2")
    fp_mc_res = solve_fokker_planck_and_langevin(
        model_name="Starobinsky_R2",
        scale_v=staro_m["scale_v_mpl4"],
        n_walkers=n_walkers,
        n_steps=n_steps,
        dN=0.05,
        nx_fp=nx_fp,
        seed=42,
    )
    print(f"  FP grid err={fp_mc_res['fp_grid_refinement_err_120_vs_240']:.2e}, "
          f"MC vs FP diff={fp_mc_res['mc_vs_fp_rel_diff_R1']:.3f}")

    print("[Stage 5] Part D — 4-Pronged Adversarial Red-Team Battery...")
    red_team = run_stage5_red_team(eternal_cmb, wdw_res, cdl_suite, fp_mc_res, energy_res, str(ROOT))

    print("[Stage 5] Generating publication figures & exporting toy payload...")
    fig_names = [
        "fig1_zero_energy_and_vilenkin_wdw.png",
        "fig2_coleman_de_luccia_and_hawking_moss.png",
        "fig3_eternal_inflation_and_real_cmb.png",
        "fig4_redteam_measure_openbubble_and_bgv.png",
    ]
    make_fig1(energy_res, wdw_res, OUT_DIR / fig_names[0])
    make_fig2(cdl_suite, OUT_DIR / fig_names[1])
    make_fig3(eternal_cmb, fp_mc_res, OUT_DIR / fig_names[2])
    make_fig4(red_team, OUT_DIR / fig_names[3])

    export_stage5_toy_payload(
        energy_res, wdw_res, cdl_suite, eternal_cmb, fp_mc_res, red_team,
        OUT_DIR / "toy_payload.json",
    )

    elapsed = time.time() - t0
    scorecard = {
        "experiment": "exp14_tunneling_eternal_inflation",
        "mission_stage": "Stage 5 — Theory C: Quantum Tunneling & Eternal Inflation",
        "quick_mode": bool(args.quick),
        "runtime_sec": float(elapsed),
        "figures": fig_names,
        "part_a_zero_energy_and_vilenkin_wdw": {
            "energy_ledger": energy_res,
            "wdw_tunneling": wdw_res,
        },
        "part_b_cdl_and_hawking_moss": cdl_suite,
        "part_c_eternal_inflation_and_real_cmb": {
            "real_cmb_thresholds": eternal_cmb,
            "fokker_planck_and_langevin": fp_mc_res,
        },
        "part_d_red_team_battery": red_team,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"[Stage 5] COMPLETE in {elapsed:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
