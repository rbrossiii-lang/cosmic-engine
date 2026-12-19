#!/usr/bin/env python3
"""
Cosmic Origin Mission Spine — Stage 6: The Reality Check (exp15)
Unified Side-by-Side Comparison Arena: Theories A vs. B vs. C Against Real Telescope Data.

Outputs in `results/exp15_stage6_reality_check/`:
  - scorecard.json
  - toy_payload.json
  - fig1_planck_tt_and_bk18_bb.png
  - fig2_unified_bayesian_scoreboard.png
  - fig3_future_telescopes_and_fnl.png
  - fig4_redteam_cv_nulls_and_de_rescue.png
  - reality_check_toy.html (copied to docs/toys/stage6_reality_check.html)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.origin_showdown import (
    export_stage6_toy_payload,
    load_real_observatory_data,
    run_part_a_camb_full_sky,
    run_part_b_bayesian_showdown,
    run_part_c_future_forecasts,
    run_part_d_red_team,
)

OUT_DIR = ROOT / "results" / "exp15_stage6_reality_check"
TOY_DST = ROOT / "docs" / "toys" / "stage6_reality_check.html"

# Clean scientific dark/light-readable publication palette
C_A1 = "#60a5fa"   # Theory A HH Starobinsky (blue)
C_A2 = "#3b82f6"   # Theory A HH SYM0 (deep blue)
C_B1 = "#f59e0b"   # Theory B LQC (amber)
C_B2 = "#f97316"   # Theory B/C IR cutoff (orange)
C_E2 = "#a78bfa"   # Theory B 2F Ekpyrotic (violet)
C_C1 = "#34d399"   # Theory C CDL Open R2 (emerald)
C_C2 = "#10b981"   # Theory C CDL Open SYM0 (deep emerald)
C_BAD = "#ef4444"  # Falsified control (red)
C_BASE = "#374151"


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_fig1(data: dict, part_a: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Stage 6 — Exact CAMB Boltzmann Spectra vs. Real Planck 2018 R3 & BICEP/Keck BK18",
        fontsize=14, fontweight="bold", y=0.985,
    )

    low = data["planck_lowl_tt"]
    sp = part_a["spectra"]

    # Panel 1: Low-ell TT (l=2..35)
    ax = axes[0, 0]
    _style_ax(ax)
    ax.errorbar(
        low["ell"], low["Dl"], yerr=[low["err_m"], low["err_p"]],
        fmt="o", color="#111827", markersize=3.8, elinewidth=0.9, capsize=1.8, alpha=0.88,
        label="Planck 2018 R3 Full-Sky TT", zorder=5,
    )
    ell_l = np.array(sp["Planck18_Baseline"]["ell_low"])
    m = ell_l <= 36
    ax.plot(ell_l[m], np.array(sp["A1_HH_Starobinsky"]["TT_low"])[m], color=C_A1, lw=2.0, label="A: Hawking HH (R², Ωₖ=-0.001)")
    ax.plot(ell_l[m], np.array(sp["B1_LQC_BD_PhaseAvg"]["TT_low"])[m], color=C_B1, lw=2.1, ls="-", label="B: LQC Stage 4 BD Phase-Avg (k=5.4e-4)")
    ax.plot(ell_l[m], np.array(sp["B1_LQC_BD_Coherent"]["TT_low"])[m], color="#d97706", lw=1.4, ls=":", alpha=0.9, label="B: LQC Stage 4 BD Coherent")
    ax.plot(ell_l[m], np.array(sp["B2_IR_Cutoff_Test"]["TT_low"])[m], color=C_BAD, lw=2.0, ls="--", label="IR Cutoff Template (k=2.7e-4)")
    ax.plot(ell_l[m], np.array(sp["C1_CDL_Open_Staro"]["TT_low"])[m], color=C_C1, lw=1.8, ls="-.", label="C: CDL Open (R², Ωₖ=+0.003)")
    ax.axvspan(20, 25, color="#9ca3af", alpha=0.14, label="ℓ=20–25 dip (0.76×)")
    ax.set_xlim(1.5, 36.5)
    ax.set_ylim(0, 3200)
    ax.set_xlabel("Multipole ℓ  (larger angle ←  → smaller angle)")
    ax.set_ylabel(r"$D_\ell^{TT}\;[\mu\mathrm{K}^2]$")
    ax.set_title("A. Low-ℓ Planck TT: Deficit vs. LQC Bounce Excess", fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right", frameon=True, framealpha=0.92)

    # Panel 2: Full Planck Binned TT (l=2..2400)
    ax = axes[0, 1]
    _style_ax(ax)
    bt = data["planck_tt_binned"]
    ax.errorbar(bt["ell"], bt["Dl"], yerr=bt["sigma"], fmt="o", color="#111827", ms=2.8, elinewidth=0.7, alpha=0.82, label="Planck 2018 Binned TT (83 bins)", zorder=4)
    eh = np.array(sp["A1_HH_Starobinsky"]["ell_hi"])
    ax.plot(eh, sp["A1_HH_Starobinsky"]["TT_hi"], color=C_A1, lw=2.0, label="A: HH R² (med rel err 0.13%)")
    ax.plot(eh, sp["C2_CDL_Open_SYM0"]["TT_hi"], color=C_C2, lw=1.6, ls="--", label="C: CDL Open arctan²")
    ax.plot(eh, sp["B4_Ekpyrotic_2Field"]["TT_hi"], color=C_E2, lw=1.4, ls=":", label="B: 2-Field Ekpyrotic")
    ek1_tt = np.array(sp["B3_Ekpyrotic_1Field"]["TT_hi"])
    ek1_m = (eh <= 1000) & (ek1_tt > 1)
    ax.plot(eh[ek1_m], np.clip(ek1_tt[ek1_m], 0, 7500), color=C_BAD, lw=1.8, ls="-.", label="B Control: 1F Ekpyrotic (nₛ=3.11, clips!)")
    ax.set_xscale("log")
    ax.set_xlim(25, 2550)
    ax.set_ylim(-100, 7600)
    ax.set_xlabel("Multipole ℓ (log scale)")
    ax.set_ylabel(r"$D_\ell^{TT}\;[\mu\mathrm{K}^2]$")
    ax.set_title("B. Acoustic Peaks: CAMB Baseline vs. Falsified 1F Ekpyrotic", fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, framealpha=0.92)

    # Panel 3: BK18 B-modes
    ax = axes[1, 0]
    _style_ax(ax)
    bk_l = np.array(part_a["bk18_reference_ell"])
    b95 = np.array(part_a["bk18_B95_Dl"])
    b95s = np.array(part_a["bk18_B95_sig"])
    b150 = np.array(part_a["bk18_150_Dl"])
    b150s = np.array(part_a["bk18_150_sig"])
    ax.errorbar(bk_l - 3.0, b95, yerr=b95s, fmt="s", color="#111827", ms=4.2, capsize=2, label="BK18 B95×B95 (incl. lensing)")
    ax.errorbar(bk_l + 3.0, b150, yerr=b150s, fmt="^", color="#4b5563", ms=4.2, capsize=2, alpha=0.8, label="BK18 150×150 (w/ dust)")
    eh_b = np.array(sp["A1_HH_Starobinsky"]["ell_hi"])
    mb = (eh_b >= 15) & (eh_b <= 360)
    ax.plot(eh_b[mb], np.array(sp["B4_Ekpyrotic_2Field"]["BB_hi"])[mb], color=C_E2, lw=1.8, ls=":", label="Lensing BB only / 2F Ekpyrotic (r≈0)")
    ax.plot(eh_b[mb], np.array(sp["A1_HH_Starobinsky"]["BB_hi"])[mb], color=C_A1, lw=2.0, label="A/C: Starobinsky R² (r=0.0036)")
    ax.plot(eh_b[mb], np.array(sp["A2_HH_SYM0_Arctan2"]["BB_hi"])[mb], color=C_C2, lw=2.0, ls="--", label="A/C: SYM0 arctan² (r=0.0107)")
    ax.plot(eh_b[mb], np.array(sp["Control_Chaotic_Phi2"]["BB_hi"])[mb], color=C_BAD, lw=2.0, ls="-.", label="Control: Chaotic Φ² (r=0.144, KILLED)")
    ax.set_yscale("log")
    ax.set_xlim(18, 350)
    ax.set_ylim(2e-4, 0.25)
    ax.set_xlabel("Multipole ℓ")
    ax.set_ylabel(r"$D_\ell^{BB}\;[\mu\mathrm{K}^2]$")
    ax.set_title("C. Primordial Gravitational Waves vs. Real BK18 Bandpowers", fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper left", frameon=True, framealpha=0.92)

    # Panel 4: Low-ell Wishart dlnL scan over k_B / k_cut
    ax = axes[1, 1]
    _style_ax(ax)
    ks = part_a["lowl_k_scan"]
    kk = np.array(ks["k_mpc_inv"]) * 1e4
    ax.axhline(0.0, color="#6b7280", lw=1.0, ls="--", label="Flat ΛCDM baseline (Δln L = 0)")
    ax.plot(kk, ks["lqc_phase_avg_dlnL"], "o-", color=C_B1, lw=2.0, ms=4, label="Stage 4 LQC BD Phase-Avg (excess!)")
    ax.plot(kk, ks["lqc_coherent_dlnL"], "s-", color="#d97706", lw=1.6, ms=3.5, alpha=0.9, label="Stage 4 LQC BD Coherent (oscillating)")
    ax.plot(kk, ks["ir_cutoff_dlnL"], "^-", color=C_C2, lw=2.0, ms=4, label="IR Suppression 1−exp(−(k/k_c)²)")
    ax.annotate(
        f"Best IR cut: {ks['best_cutoff_dlnL']:+.2f}\n(k_c={ks['best_cutoff_k']*1e4:.2f}×10⁻⁴)",
        xy=(ks["best_cutoff_k"] * 1e4, ks["best_cutoff_dlnL"]),
        xytext=(2.2, -32),
        arrowprops=dict(arrowstyle="->", color=C_C2, lw=1.2),
        fontsize=7.3, fontweight="bold", color="#065f46",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Bounce / Cutoff Scale $k_B$ or $k_c$  [$10^{-4}\;\mathrm{Mpc}^{-1}$]")
    ax.set_ylabel(r"Low-ℓ Planck TT $\Delta\ln L$ vs. Baseline")
    ax.set_title("D. Honest Low-ℓ Scale Scan: Excess vs. Deficit", fontweight="bold")
    ax.legend(fontsize=7.4, loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig2(part_b: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=150, gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Stage 6 — Grand Unified Bayesian Evidence Showdown (Δln Z Relative to Theory A · Hawking HH R²)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )

    # Filter out astronomically dead controls (< -20) for readable scale, annotate them below
    sb = part_b["scoreboard"]
    viable = [r for r in sb if r["d_lnZ_total_SPA_DESI2"] > -20.0]
    dead = [r for r in sb if r["d_lnZ_total_SPA_DESI2"] <= -20.0]

    ax = axes[0]
    _style_ax(ax)
    y = np.arange(len(viable))[::-1]
    labels = [r["label"].replace("Theory ", "") for r in viable]
    d_cmb = np.array([r["d_lnZ_archives"]["SPA_BK18_DESI2"] for r in viable])
    d_omk = np.array([r["d_lnZ_omk"] for r in viable])
    d_fnl = np.array([r["d_lnZ_fnl"] for r in viable])
    d_low = np.array([r["d_lnZ_lowl"] for r in viable])
    tot = np.array([r["d_lnZ_total_SPA_DESI2"] for r in viable])

    h = 0.20
    ax.barh(y + 1.5 * h, d_cmb, height=h, color=C_A1, label="SPA+BK18+DESI2 (nₛ, r)")
    ax.barh(y + 0.5 * h, d_omk, height=h, color=C_C2, label="exp10 Curvature Ωₖ")
    ax.barh(y - 0.5 * h, d_fnl, height=h, color=C_E2, label="Planck IX f_NL^local")
    ax.barh(y - 1.5 * h, d_low, height=h, color=C_B1, label="Low-ℓ Planck TT (ℓ=2–29)")
    ax.scatter(tot, y, color="#111827", s=48, zorder=6, marker="D", label="Total Δln Z")
    for yi, tv in zip(y, tot):
        ax.text(tv + (0.14 if tv >= 0 else -0.14), yi, f"{tv:+.2f}", va="center", ha="left" if tv >= 0 else "right", fontsize=7.6, fontweight="bold", color="#111827")
    ax.axvline(0.0, color="#111827", lw=1.0, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_xlabel("Δln Z relative to A1 · Hawking HH Starobinsky R²  (higher = better fit)")
    ax.set_title("A. Component-by-Component Observable Evidence", fontweight="bold")
    ax.set_xlim(-6.2, 6.2)
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, framealpha=0.92)
    if dead:
        dead_txt = "Falsified Controls (off-scale): " + " | ".join(
            f"{d['id'].split('_',1)[1]} ({d['d_lnZ_total_SPA_DESI2']:.0f})" for d in dead
        )
        ax.text(0.0, -0.12, dead_txt, transform=ax.transAxes, fontsize=7.2, color=C_BAD, fontweight="bold")

    # Panel B: Archive Sensitivity Heatmap (pure CMB vs DESI2!)
    ax = axes[1]
    ar_keys = part_b["archives_evaluated"]
    ar_short = ["Planck18\n+BK18", "ACT DR6\n+BK18", "P-ACT-LB\n+BK18", "SPA\n+BK18", "SPA+BK18\n+DESI2", "P-ACT-LB\n(αₛ nrun)"]
    mat = np.zeros((len(viable), len(ar_keys) + 1))
    for i, r in enumerate(viable):
        for j, ak in enumerate(ar_keys):
            mat[i, j] = r["d_lnZ_archives"][ak]
        mat[i, -1] = r["d_lnZ_nrun"]
    im = ax.imshow(mat, cmap="RdBu", vmin=-3.5, vmax=3.5, aspect="auto")
    ax.set_xticks(np.arange(len(ar_short)))
    ax.set_xticklabels(ar_short, fontsize=7.6)
    ax.set_yticks(np.arange(len(viable)))
    ax.set_yticklabels([r["id"].replace("_Starobinsky_R2", "_R²").replace("_Starobinsky", "_R²").replace("_Arctan2", "") for r in viable], fontsize=7.6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            col = "#ffffff" if abs(val) > 1.8 else "#111827"
            ax.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=7.0, color=col, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.84)
    cbar.set_label("Δln Z vs. A1_HH_Starobinsky_R2")
    ax.set_title("B. Archive Dichotomy: Pure CMB vs. DESI2 BAO", fontweight="bold")

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig3(data: dict, part_c: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.4), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Stage 6 — Breaking the Tie: Simons Observatory, LiteBIRD, f_NL & the Cosmic Variance Wall",
        fontsize=13.5, fontweight="bold", y=0.985,
    )

    # Panel A: r likelihood comparison today vs future
    ax = axes[0, 0]
    _style_ax(ax)
    r_grid = np.linspace(0.0, 0.04, 400)
    bk_r = data["bk18_r_1d"]["r"]
    bk_L = np.exp(data["bk18_r_1d"]["logL"])
    ax.plot(bk_r, bk_L, color="#111827", lw=2.0, label="Real BK18 (today, σ_r ≈ 0.009)")
    ax.plot(r_grid, np.exp(-0.5 * ((r_grid - 0.00355) / 0.003) ** 2), color=C_A1, lw=2.0, ls="--", label="SO forecast if R² (r=0.0036, σ=0.003)")
    ax.plot(r_grid, np.exp(-0.5 * ((r_grid - 0.00355) / 0.001) ** 2), color=C_C2, lw=2.2, label="LiteBIRD if R² (σ=0.001 → 3.6σ!)")
    ax.plot(r_grid, np.exp(-0.5 * ((r_grid - 0.01073) / 0.001) ** 2), color=C_B1, lw=2.0, ls="-.", label="LiteBIRD if SYM0 (r=0.0107 → 10.7σ!)")
    ax.axvline(0.0, color=C_E2, lw=2.0, ls=":", label="2F Ekpyrotic (r ≈ 0)")
    ax.set_xlim(0.0, 0.040)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Tensor-to-Scalar Ratio r₀.₀₅")
    ax.set_ylabel("Normalized Likelihood L(r) / L_max")
    ax.set_title("A. How Next-Gen B-Mode Telescopes Split A/C vs. B", fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Non-Gaussianity f_NL^local
    ax = axes[0, 1]
    _style_ax(ax)
    fnl = data["planck_lowl_tt"]  # unused
    mu_l = part_c["experiments"]["BK18_Now"]["sigma_fnl_local"]
    fg = np.linspace(-30, 30, 400)
    ax.axvspan(-0.9 - 5.1, -0.9 + 5.1, color="#111827", alpha=0.14, label="Planck 2018 IX 1σ (−0.9 ± 5.1)")
    ax.axvspan(-0.9 - 10.2, -0.9 + 10.2, color="#111827", alpha=0.07, label="Planck 2018 IX 2σ")
    ax.axvline(0.015, color=C_A1, lw=2.4, label="Single-Field Inflation / A & C (+0.015)")
    ax.axvspan(-8, 8, color=C_E2, alpha=0.18, ymin=0.15, ymax=0.45, label="2F Ekpyrotic Smooth Turn (±8)")
    ax.axvspan(-30, 30, color=C_BAD, alpha=0.10, ymin=0.55, ymax=0.80, label="2F Ekpyrotic Classic (±50, clips!)")
    ax.plot(fg, np.exp(-0.5 * ((fg - (-0.9)) / 5.1) ** 2), color="#111827", lw=2.0)
    ax.plot(fg, np.exp(-0.5 * ((fg - 0.0) / 1.0) ** 2), color=C_C2, lw=1.8, ls="--", label="Future SPHEREx/LSS (σ ≈ 1.0)")
    ax.set_xlim(-28, 28)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel(r"Local Non-Gaussianity $f_{\mathrm{NL}}^{\mathrm{local}}$")
    ax.set_ylabel("Likelihood / Model Band")
    ax.set_title("B. Planck 2018 IX f_NL^local vs. Ekpyrotic & Inflation", fontweight="bold")
    ax.legend(fontsize=7.1, loc="upper left", frameon=True, framealpha=0.92)

    # Panel C: MC discovery probability heatmap
    ax = axes[1, 0]
    mc = part_c["mc_forecasts"]
    exps = ["BK18_Now", "Simons_Obs", "LiteBIRD", "LiteBIRD_LSS"]
    exp_lbl = ["BK18\n(Now)", "Simons\nObs.", "LiteBIRD", "LiteBIRD\n+LSS"]
    rows_lbl = [
        "R²: P(r ≥ 3σ)",
        "R²: P(r ≥ 5σ)",
        "SYM0: P(r ≥ 3σ)",
        "SYM0: P(r ≥ 5σ)",
        "Ekpyrotic(0): excl R² 2σ",
        "Ekpyrotic(6): f_NL ≥ 3σ",
    ]
    mat = np.array([
        [mc["True_Starobinsky_R2"]["telescopes"][e]["p_detect_r_3sig"] for e in exps],
        [mc["True_Starobinsky_R2"]["telescopes"][e]["p_detect_r_5sig"] for e in exps],
        [mc["True_SYM0_Arctan2"]["telescopes"][e]["p_detect_r_3sig"] for e in exps],
        [mc["True_SYM0_Arctan2"]["telescopes"][e]["p_detect_r_5sig"] for e in exps],
        [mc["True_Ekpyrotic_2F_0"]["telescopes"][e]["p_exclude_Staro_2sig"] for e in exps],
        [mc["True_Ekpyrotic_2F_6"]["telescopes"][e]["p_detect_fnl_3sig"] for e in exps],
    ]) * 100.0
    im = ax.imshow(mat, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(exp_lbl)))
    ax.set_xticklabels(exp_lbl, fontsize=8.3)
    ax.set_yticks(np.arange(len(rows_lbl)))
    ax.set_yticklabels(rows_lbl, fontsize=8.0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#fff" if v > 60 else "#111827")
    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Detection / Exclusion Probability (%)")
    ax.set_title("C. 2,500-Trial Monte Carlo Verdict Odds", fontweight="bold")

    # Panel D: Cosmic Variance wall on low-ell TT
    ax = axes[1, 1]
    _style_ax(ax)
    cv = part_c["cosmic_variance_limit"]
    el = np.array(cv["ell"])
    frac = np.array(cv["frac_sigma_fullsky"]) * 100.0
    ax.fill_between(el, 0, frac, color=C_B1, alpha=0.22)
    ax.plot(el, frac, "o-", color=C_B1, lw=2.2, ms=4.2, label=r"Unbeatable Cosmic Variance $\sqrt{2/(2\ell+1)}$")
    ax.axhline(20.0, color="#6b7280", ls="--", lw=1.0, label="20% single-mode error")
    ax.text(
        0.96, 0.85,
        f"Max SNR for 30% low-ℓ drop (T only):\n{cv['max_snr_30pct_deficit_lowl_T_only']:.2f}σ\n(80% quadrupole drop: {cv['max_snr_80pct_quadrupole_drop']:.2f}σ)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffbeb", edgecolor=C_B1),
    )
    ax.set_xlabel("Multipole ℓ")
    ax.set_ylabel("Irreducible 1σ Uncertainty (% of C_ℓ)")
    ax.set_title("D. Why Low-ℓ Temperature Alone Cannot Settle the Origin", fontweight="bold")
    ax.legend(fontsize=7.6, loc="center right", frameon=True, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig4(data: dict, part_b: dict, part_d: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.4), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Stage 6 — Adversarial Red-Team Battery: Cosmic-Variance Nulls, Ωₖ, Late-DE Rescue & Traps",
        fontsize=13.5, fontweight="bold", y=0.985,
    )

    # Panel A: 2,000 pure-LCDM low-l LEE null test
    ax = axes[0, 0]
    _style_ax(ax)
    d1 = part_d["d1_lowl_cosmic_variance_null"]
    pcts = np.linspace(0, 100, len(d1["null_max_dlnL_samples"]))
    ax.plot(d1["null_max_dlnL_samples"], pcts, color=C_A1, lw=2.4, label="CDF of max Δln L (2,000 pure-ΛCDM nulls)")
    ax.axvline(d1["obs_best_ir_cutoff_dlnL"], color=C_BAD, lw=2.2, ls="--",
               label=f"Real Planck Best IR Cutoff: {d1['obs_best_ir_cutoff_dlnL']:+.2f} (p={d1['p_LEE_ir_cutoff_ge_obs']:.3f})")
    ax.axvline(d1["null_max_dlnL_95"], color="#6b7280", lw=1.4, ls=":",
               label=f"95% Null Threshold: {d1['null_max_dlnL_95']:+.2f}")
    ax.set_xlabel("Best Scanned Low-ℓ IR-Cutoff Δln L")
    ax.set_ylabel("Cumulative % of Pure-ΛCDM Null Skies")
    ax.set_title("A. Red-Team D1: Low-ℓ Look-Elsewhere Null Check", fontweight="bold")
    ax.legend(fontsize=7.4, loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: Real exp10 Omega_k curve
    ax = axes[0, 1]
    _style_ax(ax)
    ok = data["exp10_omega_k"]
    x_ok = ok["omega_k"]
    y_ok = ok["dchi2_vs_flat"]
    ax.axvspan(x_ok[0], 0.0, color=C_A1, alpha=0.10, label="Theory A: Closed (Ωₖ < 0)")
    ax.axvspan(0.0, x_ok[-1], color=C_C2, alpha=0.10, label="Theory C: Open CDL Bubble (Ωₖ > 0)")
    ax.axvline(0.0, color=C_E2, lw=1.8, ls=":", label="Theory B: Flat (Ωₖ = 0)")
    ax.plot(x_ok, y_ok, "o-", color="#111827", lw=2.2, ms=5)
    ax.axhline(0.0, color="#6b7280", lw=0.9, ls="--")
    ax.annotate(
        f"Best: Ωₖ={ok['best_omk']:+.3f}\n(Δχ²={ok['min_dchi2_vs_flat']:+.2f})",
        xy=(ok["best_omk"], ok["min_dchi2_vs_flat"]),
        xytext=(0.0025, 42),
        arrowprops=dict(arrowstyle="->", color=C_C2, lw=1.3),
        fontsize=8.0, fontweight="bold", color="#065f46",
    )
    ax.set_ylim(-10, 155)
    ax.set_xlabel(r"Spatial Curvature $\Omega_k$  (real exp10 DESI2+Planck+CC+PP)")
    ax.set_ylabel(r"$\Delta\chi^2$ vs. Flat Universe")
    ax.set_title("B. Real Curvature Scan Favors Mildly Open CDL Bubble", fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right", frameon=True, framealpha=0.92)

    # Panel C: Cross-Horizon Late-DE Rescue (exp06)
    ax = axes[1, 0]
    _style_ax(ax)
    ch = part_b["cross_horizon_de_rescue"]
    m_keys = [k for k in ["LCDM", "w0waCDM", "DS_Noon_Thawing", "SR_Best_1p"] if k in ch]
    ym = np.arange(len(m_keys))
    means = [ch[k]["n_s_mean"] for k in m_keys]
    stds = [ch[k]["n_s_std"] for k in m_keys]
    lbls = [f"{k}\n(ΔlnZ={ch[k]['d_logZ_vs_LCDM']:+.2f})" for k in m_keys]
    ax.errorbar(means, ym, xerr=stds, fmt="o", color="#111827", ms=7, elinewidth=2.2, capsize=5, label="Posterior nₛ (mean ± 1σ)")
    ax.axvline(0.964885, color=C_A1, lw=2.2, ls="--", label="Starobinsky R² (nₛ = 0.9649)")
    ax.axvline(0.97249, color=C_C2, lw=2.2, ls="-.", label="SYM0 arctan² (nₛ = 0.9725)")
    ax.set_yticks(ym)
    ax.set_yticklabels(lbls, fontsize=8.0)
    ax.set_xlim(0.960, 0.978)
    ax.set_xlabel("Primordial Spectral Tilt nₛ  (SPA+BK18+DESI2+Dovekie+CC+RSD)")
    ax.set_title("C. Red-Team D2: Evolving Dark Energy Rescues Starobinsky R²", fontweight="bold")
    ax.legend(fontsize=7.2, loc="lower left", frameon=True, framealpha=0.92)

    # Panel D: Pre-Bounce Fragility & Unproven Assumptions Table
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("D. Red-Team D3: Pre-Bounce Fragility & Escape-Hatch Audit", fontweight="bold", pad=10)
    import textwrap
    rows_txt = []
    for item in part_d["d3_prebounce_fragility_audit"]:
        short_t = item["theory"].split(":")[1].strip().split("(")[0].strip()
        risk_w = textwrap.fill(item["quantified_risk"], width=30)
        stat_w = textwrap.fill(item["status"], width=18)
        rows_txt.append([short_t, risk_w, stat_w])
    tbl = ax.table(
        cellText=rows_txt,
        colLabels=["Origin Theory", "Quantified Trap / Assumption", "Verdict"],
        loc="center",
        cellLoc="left",
        colWidths=[0.26, 0.45, 0.29],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    tbl.scale(1.0, 2.75)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1f2937")
            cell.set_text_props(color="#ffffff", fontweight="bold")
        else:
            cell.set_facecolor("#f9fafb" if r % 2 == 1 else "#f3f4f6")
            if c == 2:
                cell.set_text_props(fontweight="bold", color="#065f46" if "VIABLE" in cell.get_text().get_text() else C_BAD)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_stage6_html(payload: dict, out_path: Path) -> None:
    """Build self-contained, zero-dependency Stage 6 Reality Check HTML Simulator."""
    payload_json = json.dumps(payload, separators=(",", ":"))
    html = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Stage 6 Simulator — The Reality Check (Theories A vs. B vs. C)</title>
  <style>
    :root {
      --background: #0e1116; --card: #161b22; --foreground: #eef1f4;
      --muted-foreground: #9aa4b2; --border: rgba(255,255,255,0.12);
      --primary: #d99b38; --primary-foreground: #0e1116;
      --secondary: #222a35; --secondary-foreground: #eef1f4;
      --chart-1: #60a5fa; --chart-2: #f59e0b; --chart-3: #34d399; --chart-4: #a78bfa;
      --warning: #f59e0b; --error: #ef4444; --success: #10b981;
    }
    [data-theme='light'] {
      --background: #f6f4ef; --card: #ffffff; --foreground: #181a1f;
      --muted-foreground: #535b66; --border: rgba(20,24,31,0.14);
      --primary: #b07219; --primary-foreground: #ffffff;
      --secondary: #e7e2d8; --secondary-foreground: #181a1f;
      --chart-1: #2563eb; --chart-2: #d97706; --chart-3: #059669; --chart-4: #7c3aed;
      --warning: #d97706; --error: #dc2626; --success: #059669;
    }
    *, *::before, *::after { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: var(--background); color: var(--foreground); padding: 16px; line-height: 1.5; -webkit-font-smoothing: antialiased; }
    .container { max-width: 74rem; margin: 0 auto; }
    .nav-bar-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; font-size: 0.82rem; }
    .nav-link { color: var(--primary); text-decoration: none; font-weight: 600; }
    .btn { background: var(--secondary); color: var(--secondary-foreground); border: 1px solid var(--border); border-radius: 8px; padding: 7px 13px; font-size: 0.8rem; font-weight: 600; cursor: pointer; }
    .btn:hover { border-color: var(--primary); }
    .btn-primary { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }
    .header { border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 14px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
    .eyebrow { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--primary); font-weight: 700; }
    h1 { margin: 4px 0 6px; font-size: 1.45rem; }
    h2 { margin: 0 0 8px; font-size: 1.05rem; }
    h3 { margin: 0 0 6px; font-size: 0.9rem; color: var(--primary); }
    .muted { color: var(--muted-foreground); font-size: 0.83rem; margin: 0; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .tab-btn { background: var(--card); color: var(--muted-foreground); border: 1px solid var(--border); border-radius: 9px; padding: 8px 14px; font-size: 0.82rem; font-weight: 600; cursor: pointer; }
    .tab-btn.active { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .grid-2 { display: grid; grid-template-columns: 1fr; gap: 14px; }
    @media (min-width: 900px) { .grid-2 { grid-template-columns: 1.15fr 0.85fr; } .grid-2-eq { grid-template-columns: 1fr 1fr; } }
    .grid-2-eq { display: grid; grid-template-columns: 1fr; gap: 14px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; }
    @media (min-width: 680px) { .kpi-grid-4 { grid-template-columns: repeat(4, 1fr); } }
    .kpi { background: var(--background); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; }
    .kpi-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted-foreground); }
    .kpi-val { font-size: 1.02rem; font-weight: 700; margin-top: 2px; }
    .slider-row { display: flex; flex-direction: column; gap: 4px; margin: 10px 0; }
    .slider-head { display: flex; justify-content: space-between; font-size: 0.8rem; }
    input[type='range'] { width: 100%; accent-color: var(--primary); cursor: pointer; }
    select { background: var(--background); color: var(--foreground); border: 1px solid var(--border); border-radius: 7px; padding: 6px 10px; font-size: 0.82rem; }
    canvas { width: 100%; height: auto; border-radius: 8px; background: var(--background); border: 1px solid var(--border); display: block; }
    .callout { background: var(--background); border-left: 3px solid var(--primary); padding: 10px 12px; border-radius: 0 8px 8px 0; font-size: 0.82rem; margin-top: 10px; }
    .callout-ok { border-left-color: var(--success); }
    .callout-bad { border-left-color: var(--error); }
    .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; }
    .badge-ok { background: rgba(16,185,129,0.18); color: var(--success); }
    .badge-bad { background: rgba(239,68,68,0.18); color: var(--error); }
    .badge-warn { background: rgba(245,158,11,0.18); color: var(--warning); }
    .flex-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .chip-toggle { display: inline-flex; align-items: center; gap: 6px; background: var(--background); border: 1px solid var(--border); border-radius: 999px; padding: 5px 11px; font-size: 0.78rem; cursor: pointer; user-select: none; }
    .chip-toggle input { accent-color: var(--primary); margin: 0; }
    table { width: 100%; border-collapse: collapse; font-size: 0.79rem; }
    th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted-foreground); }
    .table-wrap { overflow-x: auto; }
    .bar-track { height: 12px; background: var(--background); border: 1px solid var(--border); border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 999px; transition: width 0.15s ease; }
  </style>
</head>
<body>
  <div class="container">
    <div class="nav-bar-top">
      <a class="nav-link" href="../index.html">&larr; Back to Cosmic Origins App</a>
      <button type="button" id="btnTheme" class="btn">Switch Light / Dark</button>
    </div>

    <header class="header">
      <div>
        <div class="eyebrow">Cosmic Origin Mission Spine &middot; Stage 6 Grand Finale</div>
        <h1>The Reality Check: Theories A vs. B vs. C</h1>
        <p class="muted">Confront Hawking's No-Boundary (Stage 3), LQC / Ekpyrotic Quantum Bounces (Stage 4), and Quantum Tunneling / Eternal Inflation (Stage 5) directly against real Planck 2018 R3 satellite data, BICEP/Keck BK18 B-modes, ACT/SPT-3G/DESI DR2, exp10 curvature, and Planck IX non-Gaussianity.</p>
      </div>
      <div class="flex-row">
        <span class="badge badge-ok mono">Exact CAMB 2.0.5</span>
        <span class="badge badge-warn mono" id="topWinnerBadge">Leader: loading...</span>
      </div>
    </header>

    <div class="tabs" role="tablist">
      <button class="tab-btn active" data-tab="tab1">1. Live CMB &amp; B-Mode Lab</button>
      <button class="tab-btn" data-tab="tab2">2. Interactive Evidence Arena</button>
      <button class="tab-btn" data-tab="tab3">3. Future Telescope Machine</button>
      <button class="tab-btn" data-tab="tab4">4. Red-Team Verdict &amp; Traps</button>
    </div>

    <!-- TAB 1: LIVE CMB & B-MODE LAB -->
    <section id="tab1" class="tab-panel active">
      <div class="card">
        <div class="flex-row" style="justify-content:space-between;">
          <div class="flex-row">
            <label for="skyModelSel" class="muted"><strong>Overlay Origin Theory:</strong></label>
            <select id="skyModelSel">
              <option value="A1_HH_Starobinsky">Theory A · Hawking HH + Starobinsky R² (r=0.0036)</option>
              <option value="A2_HH_SYM0_Arctan2">Theory A · Hawking HH + SYM0 arctan² (r=0.0107)</option>
              <option value="B1_LQC_BD_PhaseAvg">Theory B · LQC Bounce Stage 4 BD Phase-Avg (IR Excess!)</option>
              <option value="B1_LQC_BD_Coherent">Theory B · LQC Bounce Stage 4 BD Coherent (Oscillating)</option>
              <option value="B2_IR_Cutoff_Test">Theory B/C · IR-Suppressed Cutoff Template</option>
              <option value="B4_Ekpyrotic_2Field">Theory B · 2-Field Entropic Ekpyrotic (r≈0)</option>
              <option value="B3_Ekpyrotic_1Field">Theory B Control · 1-Field Ekpyrotic (n_s=3.11 DEAD)</option>
              <option value="C1_CDL_Open_Staro">Theory C · Vilenkin CDL Open (Ω_k=+0.003, R²)</option>
              <option value="C2_CDL_Open_SYM0">Theory C · Vilenkin CDL Open (Ω_k=+0.003, arctan²)</option>
              <option value="Control_Chaotic_Phi2">Control · Chaotic Φ² (r=0.144 KILLED)</option>
              <option value="A4_FLT_Runaway">Control · FLT Dirichlet N++ Runaway (EXPLODES!)</option>
            </select>
          </div>
          <span class="badge mono" id="skyBadge">—</span>
        </div>
        <div class="kpi-grid kpi-grid-4">
          <div class="kpi"><div class="kpi-label">Spectral Tilt n_s</div><div class="kpi-val mono" id="kpiNs">—</div></div>
          <div class="kpi"><div class="kpi-label">Tensor Ratio r</div><div class="kpi-val mono" id="kpiR">—</div></div>
          <div class="kpi"><div class="kpi-label">Low-ℓ Planck Δln Z</div><div class="kpi-val mono" id="kpiLowl">—</div></div>
          <div class="kpi"><div class="kpi-label">BK18 logL(r)</div><div class="kpi-val mono" id="kpiBk">—</div></div>
        </div>
      </div>

      <div class="grid-2-eq">
        <div class="card">
          <h2>Low-ℓ Planck 2018 TT Sky (ℓ = 2–36)</h2>
          <p class="muted" style="margin-bottom:8px;">Real satellite data with asymmetric cosmic-variance error bars. Notice the quadrupole (ℓ=2) is only <strong>0.22×</strong> standard ΛCDM, and ℓ=20–25 dips to <strong>0.76×</strong> — fighting LQC's BD bounce excess!</p>
          <canvas id="canvasLowTT" width="600" height="330"></canvas>
          <div class="callout" id="skyExplain"></div>
        </div>
        <div class="card">
          <h2>BICEP/Keck BK18 B-Modes (Grav. Waves)</h2>
          <p class="muted" style="margin-bottom:8px;">Log-scale comparison against real BK18 95 &amp; 150 GHz bandpowers. Use the slider below to dial your own <strong>r</strong> and watch the primordial bump grow above lensing!</p>
          <canvas id="canvasBB" width="600" height="330"></canvas>
          <div class="slider-row">
            <div class="slider-head">
              <span><strong>Custom Gravity-Wave Slider (r₀.₀₅):</strong></span>
              <span class="mono" id="rSliderVal">0.0036</span>
            </div>
            <input type="range" id="rSlider" min="0" max="0.16" step="0.0005" value="0.0036" />
          </div>
          <p class="muted mono" id="rCustomVerdict"></p>
        </div>
      </div>
    </section>

    <!-- TAB 2: INTERACTIVE EVIDENCE ARENA -->
    <section id="tab2" class="tab-panel">
      <div class="card">
        <h2>Toggle Real Telescope Datasets &amp; Watch the Winner Flip!</h2>
        <p class="muted" style="margin-bottom:10px;">Every score below is an exact Gauss-Legendre Bayesian Evidence integral (Δln Z relative to <strong>Theory A · Hawking HH Starobinsky R²</strong>). Toggle DESI DR2 or exp10 curvature on/off to see how our lab's real discoveries reshuffle the ranking!</p>
        <div class="flex-row" style="margin-bottom:10px;">
          <label for="archiveSel" class="muted"><strong>CMB / BAO Archive:</strong></label>
          <select id="archiveSel">
            <option value="SPA_BK18_DESI2">SPA + BK18 + DESI DR2 (Full Modern)</option>
            <option value="SPA_BK18">SPA + BK18 (Pure CMB — no DESI2!)</option>
            <option value="P_ACT_LB_BK18">Planck + ACT DR6 + Lensing + DESI2</option>
            <option value="ACT_DR6_BK18">ACT DR6 + BK18</option>
            <option value="Planck18_BK18_r002_conv">Planck 2018 + BK18 (Classic)</option>
          </select>
          <label class="chip-toggle"><input type="checkbox" id="chkOmk" checked /> exp10 Curvature Ωₖ</label>
          <label class="chip-toggle"><input type="checkbox" id="chkFnl" checked /> Planck IX f_NL</label>
          <label class="chip-toggle"><input type="checkbox" id="chkLowl" checked /> Low-ℓ Planck TT</label>
          <label class="chip-toggle"><input type="checkbox" id="chkDead" /> Show Falsified Controls</label>
        </div>
        <div class="callout callout-ok" id="arenaVerdict"></div>
      </div>

      <div class="card table-wrap">
        <table id="arenaTable">
          <thead>
            <tr>
              <th>#</th><th>Origin Theory</th><th>Geometry</th><th>Archive Δln Z</th><th>Ωₖ Δln Z</th><th>f_NL Δln Z</th><th>Low-ℓ Δln Z</th><th>Total Δln Z</th><th>Relative Odds</th>
            </tr>
          </thead>
          <tbody id="arenaTbody"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 3: FUTURE TELESCOPE MACHINE -->
    <section id="tab3" class="tab-panel">
      <div class="card">
        <div class="grid-2">
          <div>
            <h2>Roll a Simulated Future Universe (2021 → 2035)</h2>
            <p class="muted" style="margin-bottom:10px;">Pick a hidden "true" cosmos and watch how Simons Observatory (σ_r = 0.003), LiteBIRD (σ_r = 0.001), and SPHEREx/LSS (σ_fNL = 1.0) resolve the tie between Theories A, B, and C!</p>
            <div class="flex-row" style="margin-bottom:8px;">
              <select id="trueWorldSel">
                <option value="True_Starobinsky_R2">Secret Truth: Starobinsky R² (A/C · r=0.00355, f_NL=+0.015)</option>
                <option value="True_SYM0_Arctan2">Secret Truth: SYM0 arctan² (A/C · r=0.01073, f_NL=+0.011)</option>
                <option value="True_Ekpyrotic_2F_0">Secret Truth: 2F Ekpyrotic Smooth (B · r=0, f_NL=0)</option>
                <option value="True_Ekpyrotic_2F_6">Secret Truth: 2F Ekpyrotic Bending (B · r=0, f_NL=6)</option>
              </select>
              <button class="btn btn-primary" id="btnRollSim">🎲 Roll New Sky</button>
            </div>
            <div class="slider-row">
              <div class="slider-head">
                <span><strong>Observatory Era:</strong></span>
                <span class="mono" id="eraLabel">LiteBIRD Satellite (σ_r = 0.001)</span>
              </div>
              <input type="range" id="eraSlider" min="0" max="3" step="1" value="2" />
            </div>
            <canvas id="canvasFuture" width="620" height="310"></canvas>
          </div>
          <div>
            <h3>Monte Carlo Odds (2,500 Skies per Truth)</h3>
            <div class="kpi-grid">
              <div class="kpi"><div class="kpi-label">P(Detect r ≥ 3σ)</div><div class="kpi-val mono" id="mcP3">—</div></div>
              <div class="kpi"><div class="kpi-label">P(Detect r ≥ 5σ)</div><div class="kpi-val mono" id="mcP5">—</div></div>
              <div class="kpi"><div class="kpi-label">P(Exclude SYM0 2σ)</div><div class="kpi-val mono" id="mcExS">—</div></div>
              <div class="kpi"><div class="kpi-label">P(f_NL ≥ 3σ)</div><div class="kpi-val mono" id="mcFnl">—</div></div>
            </div>
            <div class="callout" id="simDrawReadout" style="margin-top:12px;"></div>
            <div class="callout callout-bad" style="margin-top:10px;">
              <strong>Unbeatable Cosmic Variance Wall:</strong> Even with zero instrument noise, the whole sky only has <code>2ℓ + 1</code> large-angle patterns. A 30% temperature drop across ℓ=2–29 tops out at <span class="mono" id="cvMaxSnr">—</span> — which is why <strong>B-modes (r)</strong> and <strong>galaxy f_NL</strong> decide this contest!
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 4: RED-TEAM VERDICT & TRAPS -->
    <section id="tab4" class="tab-panel">
      <div class="grid-2-eq">
        <div class="card">
          <h2>Red-Team D1: 2,000-Sky Low-ℓ Look-Elsewhere Test</h2>
          <p class="muted" style="margin-bottom:8px;">Could Planck's weird low-ℓ dip just be cosmic luck? Compare real Planck's best IR-cutoff gain against 2,000 pure random ΛCDM skies!</p>
          <canvas id="canvasNull" width="580" height="290"></canvas>
          <div class="callout" id="nullVerdict"></div>
        </div>
        <div class="card">
          <h2>Red-Team D2: Real exp10 Spatial Curvature (Ωₖ)</h2>
          <p class="muted" style="margin-bottom:8px;">Closed (Theory A) vs. Flat (Theory B) vs. Open CDL Bubble (Theory C) measured directly on real DESI DR2 + Planck + CC + Pantheon+!</p>
          <canvas id="canvasOmk" width="580" height="290"></canvas>
          <div class="callout callout-ok" id="omkVerdict"></div>
        </div>
      </div>

      <div class="card">
        <h2>Red-Team D3: Late-DE Rescue &amp; Pre-Bounce Fragility Audit</h2>
        <div class="callout" id="deRescueBox" style="margin-bottom:12px;"></div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>Origin Theory</th><th>Biggest Verified Strength</th><th>Untested Assumption / Fatal Trap</th><th>Quantified Risk</th><th>Status</th></tr>
            </thead>
            <tbody id="fragilityTbody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;
    const root = document.documentElement;
    document.getElementById('btnTheme').onclick = () => {
      root.setAttribute('data-theme', root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
      renderAll();
    };
    function pal() {
      const dark = root.getAttribute('data-theme') !== 'light';
      return {
        fg: dark ? '#eef1f4' : '#181a1f',
        muted: dark ? '#9aa4b2' : '#535b66',
        grid: dark ? 'rgba(255,255,255,0.10)' : 'rgba(0,0,0,0.10)',
        c1: dark ? '#60a5fa' : '#2563eb',
        c2: dark ? '#f59e0b' : '#d97706',
        c3: dark ? '#34d399' : '#059669',
        c4: dark ? '#a78bfa' : '#7c3aed',
        bad: dark ? '#ef4444' : '#dc2626',
        bg: dark ? '#0e1116' : '#f6f4ef'
      };
    }

    document.querySelectorAll('.tab-btn').forEach(btn => {
      btn.onclick = () => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById(btn.dataset.tab).classList.add('active');
        renderAll();
      };
    });

    // Top badge
    const top1 = PAYLOAD.scoreboard_b[0];
    document.getElementById('topWinnerBadge').textContent = `Obs Leader: ${top1.id.replace('_Arctan2','').replace('_Starobinsky','_R²')} (${top1.d_lnZ_total_SPA_DESI2 >= 0 ? '+' : ''}${top1.d_lnZ_total_SPA_DESI2.toFixed(2)} lnZ)`;

    // Gaussian RNG (Box-Muller)
    function randn() { let u=0,v=0; while(!u) u=Math.random(); while(!v) v=Math.random(); return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v); }

    // --- TAB 1 ---
    const skyModelSel = document.getElementById('skyModelSel');
    const rSlider = document.getElementById('rSlider');

    function interpBkLogL(r) {
      const rg = PAYLOAD.bk18.r_grid, lg = PAYLOAD.bk18.logL;
      if (r <= rg[0]) return lg[0];
      if (r >= rg[rg.length - 1]) return lg[lg.length - 1] - 0.5 * Math.pow((r - rg[rg.length - 1]) / 0.009, 2);
      for (let i = 0; i < rg.length - 1; i++) {
        if (r >= rg[i] && r <= rg[i+1]) {
          const t = (r - rg[i]) / (rg[i+1] - rg[i]);
          return lg[i] + t * (lg[i+1] - lg[i]);
        }
      }
      return -100;
    }

    function drawLowTT() {
      const c = document.getElementById('canvasLowTT'), ctx = c.getContext('2d'), p = pal();
      const W = c.width, H = c.height, padL=48, padR=14, padT=18, padB=32;
      ctx.clearRect(0, 0, W, H);
      const low = PAYLOAD.planck_lowl;
      const xOf = l => padL + ((l - 1.5) / 35.5) * (W - padL - padR);
      const yOf = d => padT + ((3200 - Math.min(d, 3200)) / 3200) * (H - padT - padB);

      // Dip band
      ctx.fillStyle = p.grid;
      ctx.fillRect(xOf(20), padT, xOf(25) - xOf(20), H - padT - padB);
      // Grid
      ctx.strokeStyle = p.grid; ctx.lineWidth = 1;
      for (let yv=0; yv<=3000; yv+=750) {
        ctx.beginPath(); ctx.moveTo(padL, yOf(yv)); ctx.lineTo(W-padR, yOf(yv)); ctx.stroke();
        ctx.fillStyle = p.muted; ctx.font = '11px sans-serif'; ctx.textAlign='right';
        ctx.fillText(yv, padL-6, yOf(yv)+4);
      }
      for (let lv=5; lv<=35; lv+=5) {
        ctx.fillStyle = p.muted; ctx.textAlign='center';
        ctx.fillText(lv, xOf(lv), H-10);
      }
      ctx.fillStyle = p.muted; ctx.textAlign='center'; ctx.fillText('Multipole ℓ (20–25 dip shaded)', (padL+W-padR)/2, H-0);

      // Baseline LCDM
      const base = PAYLOAD.spectra.Planck18_Baseline;
      ctx.strokeStyle = p.muted; ctx.setLineDash([4,4]); ctx.lineWidth = 1.5; ctx.beginPath();
      base.ell_low.forEach((l,i) => { if (l>36) return; i===0 ? ctx.moveTo(xOf(l), yOf(base.TT_low[i])) : ctx.lineTo(xOf(l), yOf(base.TT_low[i])); });
      ctx.stroke(); ctx.setLineDash([]);

      // Selected model
      const key = skyModelSel.value;
      const sp = PAYLOAD.spectra[key];
      const mColor = key.startsWith('A4') || key.includes('1Field') || key.includes('Phi2') ? p.bad : (key.startsWith('B1') || key.startsWith('B2') ? p.c2 : (key.startsWith('C') ? p.c3 : p.c1));
      ctx.strokeStyle = mColor; ctx.lineWidth = 2.6; ctx.beginPath();
      sp.ell_low.forEach((l,i) => { if (l>36) return; const val = Math.min(sp.TT_low[i], 3200); i===0 ? ctx.moveTo(xOf(l), yOf(val)) : ctx.lineTo(xOf(l), yOf(val)); });
      ctx.stroke();

      // Planck data points
      low.ell.forEach((l,i) => {
        const x = xOf(l), y = yOf(low.Dl[i]), ym = yOf(Math.max(0, low.Dl[i]-low.err_m[i])), yp = yOf(low.Dl[i]+low.err_p[i]);
        ctx.strokeStyle = p.fg; ctx.lineWidth = 1.1;
        ctx.beginPath(); ctx.moveTo(x, ym); ctx.lineTo(x, yp); ctx.stroke();
        ctx.fillStyle = p.fg; ctx.beginPath(); ctx.arc(x, y, 2.8, 0, Math.PI*2); ctx.fill();
      });

      // Update KPIs & explain
      const row = PAYLOAD.model_table_a.find(r => r.model === key);
      document.getElementById('kpiNs').textContent = row.ns.toFixed(4);
      document.getElementById('kpiR').textContent = row.r < 1e-4 ? row.r.toExponential(1) : row.r.toFixed(4);
      document.getElementById('kpiLowl').textContent = (key === 'A4_FLT_Runaway') ? '−∞ (blown up)' : `${row.d_lnZ_lowl_vs_base >= 0 ? '+' : ''}${row.d_lnZ_lowl_vs_base.toFixed(2)}`;
      document.getElementById('kpiBk').textContent = row.BK18_logL_r <= -400 ? 'KILLED' : row.BK18_logL_r.toFixed(2);
      const b = document.getElementById('skyBadge');
      if (row.BK18_logL_r < -10 || row.ns > 1.5) { b.className = 'badge badge-bad mono'; b.textContent = 'FALSIFIED'; }
      else if (row.d_lnZ_lowl_vs_base < -1.0) { b.className = 'badge badge-warn mono'; b.textContent = 'TENSION (low-ℓ)'; }
      else { b.className = 'badge badge-ok mono'; b.textContent = 'VIABLE'; }
      const expl = {
        'B1_LQC_BD_PhaseAvg': '<strong>Honest LQC Catch:</strong> Stage 4\'s pre-bounce Bunch–Davies modes amplify low-k ripples up to <strong>10×</strong> — pushing ℓ=2–10 <em>UP</em> into Planck\'s observed low-ℓ <em>deficit</em>! A suppression/Weyl vacuum is needed instead.',
        'B1_LQC_BD_Coherent': '<strong>Destructive Interference:</strong> Coherent LQC bounce modes swing wildly between <strong>0.05×</strong> dips and <strong>19×</strong> spikes. Only fine-tuned phases hit Planck\'s ℓ=20–25 dip.',
        'B2_IR_Cutoff_Test': '<strong>Why IR Cutoffs Help Low-ℓ:</strong> Suppressing <code>P(k)</code> below <code>k ≈ 2.7×10⁻⁴ Mpc⁻¹</code> pulls ℓ=2 down closer to Planck\'s 226 μK² — but check Tab 4 to see if random cosmic luck can fake it!',
        'B3_Ekpyrotic_1Field': '<strong>Catastrophic Blue Tilt:</strong> Single-field Ekpyrotic predicts <code>n_s = 3.11</code> — exploding completely off the top of Planck\'s sky!',
        'A4_FLT_Runaway': '<strong>Picard–Lefschetz Kill:</strong> Unstable FLT Dirichlet N++ contour sends gravitational waves soaring exponentially — violating both Planck TT and BK18!',
      };
      document.getElementById('skyExplain').innerHTML = expl[key] || `<strong>${row.label}:</strong> Predicted quadrupole <code>D₂ = ${row.TT_ell2.toFixed(0)} μK²</code> (real Planck: 226 μK²), <code>D₈₀(BB) = ${row.BB_ell80.toExponential(2)} μK²</code>.`;
    }

    function drawBB() {
      const c = document.getElementById('canvasBB'), ctx = c.getContext('2d'), p = pal();
      const W = c.width, H = c.height, padL=52, padR=14, padT=18, padB=32;
      ctx.clearRect(0, 0, W, H);
      const xOf = l => padL + ((l - 15) / 340) * (W - padL - padR);
      const lyMin = -3.8, lyMax = -0.5;
      const yOf = d => padT + ((lyMax - Math.max(lyMin, Math.min(lyMax, Math.log10(Math.max(d, 1e-4))))) / (lyMax - lyMin)) * (H - padT - padB);

      ctx.strokeStyle = p.grid; ctx.lineWidth = 1;
      [-3.5,-3,-2.5,-2,-1.5,-1,-0.5].forEach(lv => {
        ctx.beginPath(); ctx.moveTo(padL, yOf(Math.pow(10, lv))); ctx.lineTo(W-padR, yOf(Math.pow(10, lv))); ctx.stroke();
        ctx.fillStyle = p.muted; ctx.font='10px sans-serif'; ctx.textAlign='right';
        ctx.fillText(Math.pow(10, lv).toExponential(0), padL-5, yOf(Math.pow(10, lv))+3);
      });
      [50,100,150,200,250,300].forEach(l => {
        ctx.fillStyle = p.muted; ctx.textAlign='center'; ctx.fillText(l, xOf(l), H-10);
      });

      // Exact lensing BB (from 2F Ekpyrotic r~0) and unit r=0.144 tensor template
      const eh = PAYLOAD.spectra.B4_Ekpyrotic_2Field.ell_hi;
      const lensBB = PAYLOAD.spectra.B4_Ekpyrotic_2Field.BB_hi;
      const phi2BB = PAYLOAD.spectra.Control_Chaotic_Phi2.BB_hi;
      const rUser = parseFloat(rSlider.value);
      document.getElementById('rSliderVal').textContent = rUser.toFixed(4);
      const llUser = interpBkLogL(rUser);
      document.getElementById('rCustomVerdict').textContent = `BK18 logL(r=${rUser.toFixed(4)}) = ${llUser.toFixed(2)}  ${rUser > 0.035 ? '❌ Excluded (>95% CL)' : '✅ Allowed by BK18'}`;

      // Lensing only
      ctx.strokeStyle = p.c4; ctx.setLineDash([3,3]); ctx.lineWidth = 1.6; ctx.beginPath();
      let started = false;
      eh.forEach((l,i) => { if (l<20||l>350) return; !started ? (ctx.moveTo(xOf(l), yOf(lensBB[i])), started=true) : ctx.lineTo(xOf(l), yOf(lensBB[i])); });
      ctx.stroke(); ctx.setLineDash([]);

      // User custom r curve
      ctx.strokeStyle = rUser > 0.035 ? p.bad : p.c3; ctx.lineWidth = 2.6; ctx.beginPath(); started=false;
      eh.forEach((l,i) => {
        if (l<20||l>350) return;
        const tensUnit = Math.max(0, phi2BB[i] - lensBB[i]) / 0.14405;
        const dTot = lensBB[i] + rUser * tensUnit;
        !started ? (ctx.moveTo(xOf(l), yOf(dTot)), started=true) : ctx.lineTo(xOf(l), yOf(dTot));
      });
      ctx.stroke();

      // BK18 points
      PAYLOAD.bk18.ell.forEach((l,i) => {
        const yv = Math.max(2e-4, PAYLOAD.bk18.B95_Dl[i]);
        const ym = Math.max(1.8e-4, PAYLOAD.bk18.B95_Dl[i] - PAYLOAD.bk18.B95_sig[i]);
        const yp = Math.max(2e-4, PAYLOAD.bk18.B95_Dl[i] + PAYLOAD.bk18.B95_sig[i]);
        ctx.strokeStyle = p.fg; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(xOf(l), yOf(ym)); ctx.lineTo(xOf(l), yOf(yp)); ctx.stroke();
        ctx.fillStyle = p.fg; ctx.fillRect(xOf(l)-2.5, yOf(yv)-2.5, 5, 5);
      });
    }
    skyModelSel.onchange = () => {
      const row = PAYLOAD.model_table_a.find(r => r.model === skyModelSel.value);
      rSlider.value = Math.min(0.16, row.r);
      drawLowTT(); drawBB();
    };
    rSlider.oninput = drawBB;

    // --- TAB 2: INTERACTIVE EVIDENCE ARENA ---
    function renderArena() {
      const ak = document.getElementById('archiveSel').value;
      const useOmk = document.getElementById('chkOmk').checked;
      const useFnl = document.getElementById('chkFnl').checked;
      const useLowl = document.getElementById('chkLowl').checked;
      const showDead = document.getElementById('chkDead').checked;
      const rows = PAYLOAD.scoreboard_b
        .filter(r => showDead || r.family !== 'Falsified Control')
        .map(r => {
          const da = r.d_lnZ_archives[ak];
          const do_ = useOmk ? r.d_lnZ_omk : 0;
          const df = useFnl ? r.d_lnZ_fnl : 0;
          const dl = useLowl ? r.d_lnZ_lowl : 0;
          return { ...r, da, do_, df, dl, tot: da + do_ + df + dl };
        })
        .sort((a,b) => b.tot - a.tot);

      const tb = document.getElementById('arenaTbody'); tb.innerHTML = '';
      rows.forEach((r, idx) => {
        const odds = r.tot < -20 ? '≪ 10⁻⁸:1' : `${Math.exp(Math.max(-20, Math.min(20, r.tot))).toFixed(2)}×`;
        const tr = document.createElement('tr');
        const col = r.tot > 1.0 ? 'badge-ok' : (r.tot < -1.5 ? 'badge-bad' : 'badge-warn');
        tr.innerHTML = `<td class="mono">${idx+1}</td><td><strong>${r.label}</strong><div class="muted" style="font-size:0.72rem">${r.caveats}</div></td><td class="mono">${r.geometry}</td><td class="mono">${r.da>=0?'+':''}${r.da.toFixed(2)}</td><td class="mono">${r.do_>=0?'+':''}${r.do_.toFixed(2)}</td><td class="mono">${r.df>=0?'+':''}${r.df.toFixed(2)}</td><td class="mono">${r.dl<-100?'−∞':(r.dl>=0?'+':'')+r.dl.toFixed(2)}</td><td><span class="badge ${col} mono">${r.tot<-100?'−∞':(r.tot>=0?'+':'')+r.tot.toFixed(2)}</span></td><td class="mono">${odds}</td>`;
        tb.appendChild(tr);
      });
      const w = rows[0];
      document.getElementById('arenaVerdict').innerHTML = `<strong>Active Winner: ${w.label}</strong> (${w.tot>=0?'+':''}${w.tot.toFixed(2)} ln Z vs. Theory A · HH R²). Notice: switch from <em>SPA+BK18+DESI2</em> to <em>SPA+BK18 (Pure CMB)</em> and uncheck <em>Ωₖ</em> — Starobinsky R² immediately climbs back into a statistical dead heat!`;
    }
    ['archiveSel','chkOmk','chkFnl','chkLowl','chkDead'].forEach(id => document.getElementById(id).onchange = renderArena);

    // --- TAB 3: FUTURE TELESCOPE SIMULATOR ---
    const ERA_KEYS = ['BK18_Now', 'Simons_Obs', 'LiteBIRD', 'LiteBIRD_LSS'];
    let lastDraw = { zR: 0.4, zF: -0.3 };
    function drawFuture() {
      const wKey = document.getElementById('trueWorldSel').value;
      const eIdx = parseInt(document.getElementById('eraSlider').value, 10);
      const eKey = ERA_KEYS[eIdx];
      const world = PAYLOAD.future_forecasts.mc_forecasts[wKey];
      const tInfo = world.telescopes[eKey];
      document.getElementById('eraLabel').textContent = `${tInfo.label} (σ_r=${tInfo.sigma_r}, σ_fNL=${tInfo.sigma_fnl_local})`;
      document.getElementById('mcP3').textContent = `${(tInfo.p_detect_r_3sig*100).toFixed(0)}%`;
      document.getElementById('mcP5').textContent = `${(tInfo.p_detect_r_5sig*100).toFixed(0)}%`;
      document.getElementById('mcExS').textContent = `${(tInfo.p_exclude_SYM0_2sig*100).toFixed(0)}%`;
      document.getElementById('mcFnl').textContent = `${(tInfo.p_detect_fnl_3sig*100).toFixed(0)}%`;
      document.getElementById('cvMaxSnr').textContent = `${PAYLOAD.future_forecasts.cosmic_variance_limit.max_snr_30pct_deficit_lowl_T_only.toFixed(2)}σ`;

      const rObs = Math.max(-0.005, world.r_true + lastDraw.zR * tInfo.sigma_r);
      const fObs = world.fnl_true + lastDraw.zF * tInfo.sigma_fnl_local;
      const snrR = rObs / tInfo.sigma_r;
      document.getElementById('simDrawReadout').innerHTML = `<strong>Simulated Sky Draw:</strong> Measured <span class="mono">r̂ = ${rObs.toFixed(4)} ± ${tInfo.sigma_r}</span> (${snrR.toFixed(1)}σ from r=0) and <span class="mono">f̂_NL = ${fObs.toFixed(1)} ± ${tInfo.sigma_fnl_local}</span>.`;

      const c = document.getElementById('canvasFuture'), ctx = c.getContext('2d'), p = pal();
      const W = c.width, H = c.height, padL=40, padR=14, padT=20, padB=32;
      ctx.clearRect(0, 0, W, H);
      const rMin = -0.005, rMax = 0.028;
      const xOf = r => padL + ((r - rMin) / (rMax - rMin)) * (W - padL - padR);
      const yOf = v => padT + (1 - v) * (H - padT - padB);
      ctx.strokeStyle = p.grid; ctx.lineWidth=1;
      [0,0.005,0.01,0.015,0.02,0.025].forEach(rv => {
        ctx.beginPath(); ctx.moveTo(xOf(rv), padT); ctx.lineTo(xOf(rv), H-padB); ctx.stroke();
        ctx.fillStyle=p.muted; ctx.font='10px sans-serif'; ctx.textAlign='center'; ctx.fillText(rv.toFixed(3), xOf(rv), H-10);
      });
      // Model vertical markers
      [[0, p.c4, '2F Ekp'], [0.00355, p.c1, 'R²'], [0.01073, p.c2, 'SYM0']].forEach(([rv, col, nm]) => {
        ctx.strokeStyle = col; ctx.setLineDash([4,3]); ctx.lineWidth=1.8;
        ctx.beginPath(); ctx.moveTo(xOf(rv), padT); ctx.lineTo(xOf(rv), H-padB); ctx.stroke();
        ctx.fillStyle = col; ctx.font='bold 10px sans-serif'; ctx.textAlign='center'; ctx.fillText(nm, xOf(rv), padT-5);
      });
      ctx.setLineDash([]);
      // Observed Gaussian curve
      ctx.strokeStyle = p.c3; ctx.fillStyle = 'rgba(52,211,153,0.18)'; ctx.lineWidth=2.6;
      ctx.beginPath(); ctx.moveTo(xOf(rMin), yOf(0));
      for (let i=0; i<=160; i++) {
        const rv = rMin + (i/160)*(rMax-rMin);
        const lv = Math.exp(-0.5 * Math.pow((rv - rObs)/tInfo.sigma_r, 2));
        ctx.lineTo(xOf(rv), yOf(lv));
      }
      ctx.lineTo(xOf(rMax), yOf(0)); ctx.closePath(); ctx.fill(); ctx.stroke();
    }
    document.getElementById('trueWorldSel').onchange = drawFuture;
    document.getElementById('eraSlider').oninput = drawFuture;
    document.getElementById('btnRollSim').onclick = () => { lastDraw = { zR: randn(), zF: randn() }; drawFuture(); };

    // --- TAB 4: RED-TEAM ---
    function drawRedTeam() {
      const p = pal();
      // Null CDF
      const c1 = document.getElementById('canvasNull'), ctx1 = c1.getContext('2d');
      const W=c1.width, H=c1.height, padL=44, padR=14, padT=18, padB=30;
      ctx1.clearRect(0,0,W,H);
      const d1 = PAYLOAD.red_team.d1_lowl_null;
      const samps = d1.null_max_dlnL_samples, xMax = Math.max(samps[samps.length-1], d1.obs_best_ir_cutoff_dlnL + 0.5);
      const xOf = v => padL + (v / xMax) * (W - padL - padR);
      const yOf = pct => padT + ((100 - pct) / 100) * (H - padT - padB);
      ctx1.strokeStyle = p.grid;
      [0,25,50,75,100].forEach(pv => { ctx1.beginPath(); ctx1.moveTo(padL, yOf(pv)); ctx1.lineTo(W-padR, yOf(pv)); ctx1.stroke(); ctx1.fillStyle=p.muted; ctx1.font='10px sans-serif'; ctx1.textAlign='right'; ctx1.fillText(pv+'%', padL-6, yOf(pv)+3); });
      ctx1.strokeStyle = p.c1; ctx1.lineWidth=2.5; ctx1.beginPath();
      samps.forEach((v,i) => { const pct = (i/(samps.length-1))*100; i===0 ? ctx1.moveTo(xOf(v), yOf(pct)) : ctx1.lineTo(xOf(v), yOf(pct)); });
      ctx1.stroke();
      ctx1.strokeStyle = p.bad; ctx1.setLineDash([4,3]); ctx1.lineWidth=2.2;
      ctx1.beginPath(); ctx1.moveTo(xOf(d1.obs_best_ir_cutoff_dlnL), padT); ctx1.lineTo(xOf(d1.obs_best_ir_cutoff_dlnL), H-padB); ctx1.stroke(); ctx1.setLineDash([]);
      ctx1.fillStyle = p.muted; ctx1.textAlign='center'; ctx1.fillText('Best Scanned Low-ℓ Cutoff Δln L', (padL+W-padR)/2, H-6);
      document.getElementById('nullVerdict').innerHTML = `<strong>Quadrupole p = ${(d1.p_quad_le_obs*100).toFixed(1)}%</strong> · <strong>ℓ=20–25 dip p = ${(d1.p_dip_20_25_le_obs*100).toFixed(1)}%</strong> · After Look-Elsewhere scanning, <strong>${(d1.p_LEE_ir_cutoff_ge_obs*100).toFixed(1)}%</strong> of pure random ΛCDM skies beat Planck's best IR-cutoff gain (<code>+${d1.obs_best_ir_cutoff_dlnL.toFixed(2)}</code> vs. 95% null <code>+${d1.null_max_dlnL_95.toFixed(2)}</code>)!`;

      // exp10 Omega_k
      const c2 = document.getElementById('canvasOmk'), ctx2 = c2.getContext('2d');
      ctx2.clearRect(0,0,W,H);
      const ok = PAYLOAD.exp10_omk, xs = ok.omega_k, ys = ok.dchi2_vs_flat;
      const xO = v => padL + ((v - xs[0]) / (xs[xs.length-1] - xs[0])) * (W - padL - padR);
      const yO = v => padT + ((150 - Math.min(150, v)) / 160) * (H - padT - padB);
      ctx2.fillStyle = 'rgba(96,165,250,0.10)'; ctx2.fillRect(xO(xs[0]), padT, xO(0)-xO(xs[0]), H-padT-padB);
      ctx2.fillStyle = 'rgba(52,211,153,0.10)'; ctx2.fillRect(xO(0), padT, xO(xs[xs.length-1])-xO(0), H-padT-padB);
      ctx2.strokeStyle = p.c3; ctx2.lineWidth=2.5; ctx2.beginPath();
      xs.forEach((v,i) => i===0 ? ctx2.moveTo(xO(v), yO(ys[i])) : ctx2.lineTo(xO(v), yO(ys[i])));
      ctx2.stroke();
      ctx2.strokeStyle = p.c4; ctx2.setLineDash([4,3]); ctx2.beginPath(); ctx2.moveTo(xO(0), padT); ctx2.lineTo(xO(0), H-padB); ctx2.stroke(); ctx2.setLineDash([]);
      ctx2.fillStyle = p.muted; ctx2.font='10px sans-serif'; ctx2.textAlign='center';
      ctx2.fillText('← Closed (Theory A)     Ω_k = 0 (B)     Open CDL (Theory C) →', (padL+W-padR)/2, H-6);
      document.getElementById('omkVerdict').innerHTML = `<strong>Real exp10 Curvature Pull:</strong> Mildly open <code>Ω_k = +0.003</code> beats flat by <code>Δχ² = −4.13</code> — naturally favoring a Stage 5 CDL open bubble interior (requiring <code>N_in ≥ 63.04</code> e-folds)!`;

      // Cross-horizon DE rescue
      const de = PAYLOAD.cross_horizon_de_rescue;
      if (de.LCDM && de.SR_Best_1p) {
        document.getElementById('deRescueBox').innerHTML = `<strong>Cross-Horizon Late-DE Rescue (exp06):</strong> Under rigid ΛCDM, <code>SPA+BK18+DESI2+Dovekie+CC+RSD</code> pulls <code>n_s = ${de.LCDM.n_s_mean.toFixed(4)} ± ${de.LCDM.n_s_std.toFixed(4)}</code> (${de.LCDM.starobinsky_tension_sigma.toFixed(2)}σ away from Starobinsky R²). Replacing Λ with Cycle 4's <strong>SR_Best_1p</strong> wins <strong>Δln Z = +${de.SR_Best_1p.d_logZ_vs_LCDM.toFixed(2)}</strong> AND pulls <code>n_s = ${de.SR_Best_1p.n_s_mean.toFixed(4)}</code> — healing R² back down to <strong>${de.SR_Best_1p.starobinsky_tension_sigma.toFixed(2)}σ</strong>!`;
      }

      // Fragility table
      const ft = document.getElementById('fragilityTbody'); ft.innerHTML = '';
      PAYLOAD.red_team.d3_fragility.forEach(item => {
        const cls = item.status.includes('VIABLE') ? 'badge-ok' : 'badge-bad';
        const tr = document.createElement('tr');
        tr.innerHTML = `<td><strong>${item.theory}</strong></td><td>${item.key_strength}</td><td>${item.fatal_or_open_trap}</td><td class="mono" style="font-size:0.74rem">${item.quantified_risk}</td><td><span class="badge ${cls}">${item.status}</span></td>`;
        ft.appendChild(tr);
      });
    }

    function renderAll() { drawLowTT(); drawBB(); renderArena(); drawFuture(); drawRedTeam(); }
    renderAll();
  </script>
</body>
</html>
"""
    out_path.write_text(html.replace("__PAYLOAD_JSON__", payload_json), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TOY_DST.parent.mkdir(parents=True, exist_ok=True)

    print("[Stage 6] Loading real public observatory archives (Planck 2018 R3, BK18, SPA/ACT/DESI2, exp10, exp12–14)...")
    data = load_real_observatory_data(ROOT)

    print("[Stage 6 · Part A] Running exact CAMB 2.0.5 spectra (TT/TE/EE/BB) for Theories A, B, C & controls...")
    part_a = run_part_a_camb_full_sky(data)
    aud = part_a["camb_vs_planck_audit"]
    print(f"  CAMB vs Planck18 R3 TT (l=2..2000): median={aud['median_rel_diff_TT_2_2000']*100:.3f}%, max={aud['max_rel_diff_TT_2_2000']*100:.3f}%, f_sky_eff={aud['fsky_eff_lowl_calibrated']:.3f}")

    print("[Stage 6 · Part B] Running unified multi-archive Bayesian Evidence (ln Z) showdown...")
    part_b = run_part_b_bayesian_showdown(ROOT, data, part_a)
    print("  Top 5 (SPA+BK18+DESI2 + Ω_k + f_NL + Low-ℓ):")
    for r in part_b["scoreboard"][:5]:
        print(f"    {r['id']:<28s} dlnZ={r['d_lnZ_total_SPA_DESI2']:+7.3f} (PureCMB={r['d_lnZ_total_PureCMB']:+6.3f}, omk={r['d_lnZ_omk']:+5.2f}, fnl={r['d_lnZ_fnl']:+5.2f}, lowl={r['d_lnZ_lowl']:+5.2f})")

    print("[Stage 6 · Part C] Running 2,500-trial MC forecasts (BK18 -> Simons Obs -> LiteBIRD + LSS)...")
    part_c = run_part_c_future_forecasts(data)
    print(f"  Cosmic-variance max SNR (30% low-ℓ T-only drop): {part_c['cosmic_variance_limit']['max_snr_30pct_deficit_lowl_T_only']:.2f} sigma")

    print("[Stage 6 · Part D] Running 4-pronged Adversarial Red-Team Skeptic battery (2,000 pure-ΛCDM nulls)...")
    part_d = run_part_d_red_team(data, part_a, part_b)
    d1 = part_d["d1_lowl_cosmic_variance_null"]
    print(f"  D1 Nulls: quad p={d1['p_quad_le_obs']:.3f}, dip(20-25) p={d1['p_dip_20_25_le_obs']:.3f}, best_cut dlnL={d1['obs_best_ir_cutoff_dlnL']:+.3f} (LEE p={d1['p_LEE_ir_cutoff_ge_obs']:.3f})")

    print("[Stage 6] Generating 4 publication figures...")
    fig1 = OUT_DIR / "fig1_planck_tt_and_bk18_bb.png"
    fig2 = OUT_DIR / "fig2_unified_bayesian_scoreboard.png"
    fig3 = OUT_DIR / "fig3_future_telescopes_and_fnl.png"
    fig4 = OUT_DIR / "fig4_redteam_cv_nulls_and_de_rescue.png"
    plot_fig1(data, part_a, fig1)
    plot_fig2(part_b, fig2)
    plot_fig3(data, part_c, fig3)
    plot_fig4(data, part_b, part_d, fig4)

    print("[Stage 6] Exporting lean toy payload & building self-contained HTML simulator...")
    payload = export_stage6_toy_payload(data, part_a, part_b, part_c, part_d)
    (OUT_DIR / "toy_payload.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    toy_out = OUT_DIR / "reality_check_toy.html"
    build_stage6_html(payload, toy_out)
    shutil.copy2(toy_out, TOY_DST)

    elapsed = time.perf_counter() - t0
    scorecard = {
        "experiment": "exp15_stage6_reality_check",
        "mission_stage": "Stage 6 — The Reality Check (Theories A vs. B vs. C)",
        "runtime_sec": round(elapsed, 2),
        "figures": [fig1.name, fig2.name, fig3.name, fig4.name],
        "html_simulator": str(TOY_DST.relative_to(ROOT)),
        "part_a_camb_full_sky": {k: v for k, v in part_a.items() if k != "spectra"},
        "part_b_bayesian_showdown": part_b,
        "part_c_future_forecasts": part_c,
        "part_d_red_team_battery": part_d,
    }
    (OUT_DIR / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print(f"[Stage 6] DONE in {elapsed:.1f}s -> {OUT_DIR} & {TOY_DST}")


if __name__ == "__main__":
    main()
