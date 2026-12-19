"""
Experiment 15 (Cycle 14 / Cosmic Origin Mission Spine — Stage 6 FINALE: The Reality Check).

Unified side-by-side showdown confronting ALL THREE pre-Big-Bang paradigms simultaneously
against every real public telescope archive in this repository:
  - Theory A (Stage 3): Hawking–Hartle "No-Boundary" (smooth S^4 South Pole, closed Omega_k <= 0)
  - Theory B (Stage 4): The Quantum Bounce (LQC discrete-area bounce + 1- & 2-field Ekpyrotic)
  - Theory C (Stage 5): Quantum Tunneling & Eternal Inflation (Vilenkin + CDL open bubble Omega_k > 0)

Outputs (`results/exp15_stage6_reality_check/`):
  - scorecard.json
  - toy_payload.json
  - fig1_unified_ns_r_and_bayes_matrix.png
  - fig2_camb_sky_fingerprints_and_bk18.png
  - fig3_multisurvey_curvature_and_origin_priors.png
  - fig4_redteam_future_telescopes_de_and_cv.png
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

from src.origin_arena import (
    build_data_vs_origin_prior_matrix,
    export_stage6_toy_payload,
    run_camb_sky_fingerprints,
    run_multisurvey_curvature_test,
    run_stage6_red_team,
    run_unified_cmb_evidence_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "exp15_stage6_reality_check"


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
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_clean(data), indent=2), encoding="utf-8")


def _style_mpl() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "legend.fontsize": 7.8,
        "legend.framealpha": 0.92,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "font.family": "DejaVu Sans",
    })


FAM_COLORS = {"A": "#2563eb", "B": "#d97706", "C": "#059669"}
FAM_MARKERS = {"A": "o", "B": "s", "C": "^"}


def make_fig1(cmb_matrix: dict[str, Any], out_path: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=170)
    fig.suptitle(
        "Stage 6A: Unified Pre-Big-Bang Showdown — Theories A vs. B vs. C Against Real CMB/B-Mode/BAO Data",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )

    # (A) (n_s, r) Real Contours + Candidates
    ax = axs[0, 0]
    contour_specs = [
        ("Planck18_BK18_r002_conv", "#94a3b8", "Planck18+BK18", "--"),
        ("SPA_BK18", "#0ea5e9", "SPA+BK18 (CMB-only)", "-."),
        ("SPA_BK18_DESI2", "#1e293b", "SPA+BK18+DESI2", "-"),
    ]
    for key, col, lbl, ls in contour_specs:
        ct = cmb_matrix["contours_for_toy"][key]
        ns_g = np.array(ct["ns_grid"])
        r_g = np.array(ct["r_grid"])
        dchi = np.array(ct["dchi2"]).T
        ax.contour(ns_g, r_g, dchi, levels=[2.30, 6.18], colors=[col], linestyles=[ls, ":"], linewidths=[1.7, 1.1])
        ax.plot([], [], color=col, ls=ls, lw=1.7, label=f"{lbl} (68%/95%)")

    shown = set()
    for c in cmb_matrix["candidates"]:
        if c["id"] in ("A5_FLT_Runaway_Npp", "B3_Ekpyrotic_1Field"):
            continue
        r_plot = min(c["r_55"], 0.155)
        fam = c["family"]
        lbl = f"Theory {fam}" if fam not in shown else None
        shown.add(fam)
        ax.scatter(
            c["n_s_55"],
            r_plot,
            s=72,
            color=FAM_COLORS[fam],
            marker=FAM_MARKERS[fam],
            edgecolor="white",
            linewidth=0.9,
            zorder=5,
            label=lbl,
        )
        # Concise offset annotation for key archetypes
        short_map = {
            "A1_HH_Starobinsky_R2": "R² (A1/B1/C1)",
            "A2_HH_SYM0_Arctan2": "atan(φ)² (A2/C2)",
            "A4_HH_Monomial_Phi2": "φ² (KILLED)",
            "B4_Ekpyrotic_2Field_Classic": "Ekp-2F (r~0)",
        }
        if c["id"] in short_map:
            if c["id"] == "A4_HH_Monomial_Phi2":
                dx, dy, ha = 0.0012, -0.004, "left"
            elif c["id"] == "A1_HH_Starobinsky_R2":
                dx, dy, ha = -0.0010, 0.008, "right"
            elif c["id"] == "A2_HH_SYM0_Arctan2":
                dx, dy, ha = 0.0008, 0.007, "left"
            else:  # Ekp-2F
                dx, dy, ha = -0.0002, 0.008, "center"
            ax.annotate(short_map[c["id"]], (c["n_s_55"], r_plot), xytext=(c["n_s_55"] + dx, r_plot + dy),
                        ha=ha, fontsize=7.2, fontweight="bold", color="#0f172a")

    ax.axhline(cmb_matrix["spa_r95_upper"], color="#dc2626", ls=":", lw=1.3, label=f"95% r limit ({cmb_matrix['spa_r95_upper']:.3f})")
    ax.set_title("(A) Real (n_s, r) Plane: Only Low-r Plateaus & 2-Field Ekp. Survive")
    ax.set_xlabel("Scalar Spectral Tilt $n_s$")
    ax.set_ylabel("Tensor-to-Scalar Ratio $r_{0.05}$")
    ax.set_xlim(0.953, 0.985)
    ax.set_ylim(-0.004, 0.165)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=6.9)

    # (B) Exact Bayesian Evidence ln Z vs Starobinsky R² on SPA+BK18+DESI2 vs Planck18+BK18
    ax = axs[0, 1]
    keep = [c for c in cmb_matrix["candidates"] if c["id"] not in ("A5_FLT_Runaway_Npp", "B3_Ekpyrotic_1Field", "A4_HH_Monomial_Phi2", "B2_LQC_Monomial_Phi2", "C4_Vilenkin_Phi2_HighV")]
    y = np.arange(len(keep))
    d_spa = [c["dlnZ_vs_R2"]["SPA_BK18_DESI2"] for c in keep]
    d_pk = [c["dlnZ_vs_R2"]["Planck18_BK18_r002_conv"] for c in keep]
    ax.barh(y + 0.18, d_spa, height=0.35, color="#0f172a", alpha=0.88, label="SPA+BK18+DESI2 (rigid ΛCDM)")
    ax.barh(y - 0.18, d_pk, height=0.35, color="#38bdf8", alpha=0.85, label="Planck18+BK18 (CMB-only)")
    ax.axvline(0.0, color="#64748b", lw=1.1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([c["label"].replace(" (AI Law)", "") for c in keep], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_title("(B) Bayesian Evidence $\\Delta\\ln Z$ vs. Starobinsky $R^2$ (Survivors)")
    ax.set_xlabel("$\\Delta\\ln Z$ relative to $R^2$ (positive = beats $R^2$)")
    ax.legend(loc="lower right", fontsize=7.4)

    # (C) Exact 1D BK18 r-likelihood curve with theory pins
    ax = axs[1, 0]
    bk = cmb_matrix["bk18_1d_curve"]
    ax.plot(bk["r"], np.exp(np.array(bk["logL"])), color="#1e293b", lw=2.3, label="Real BICEP/Keck BK18 $L(r)/L_{\\max}$")
    ax.fill_between(bk["r"], 0, np.exp(np.array(bk["logL"])), color="#38bdf8", alpha=0.18)
    for r_pin, lbl, col in [
        (0.0000, "2-Field Ekp. (B4/B5)", "#d97706"),
        (0.00355, "R² (A1/B1/C1)", "#2563eb"),
        (0.01073, "atan(φ)² (A2/C2)", "#059669"),
    ]:
        ax.axvline(r_pin, color=col, lw=1.9, ls="--", label=f"{lbl}: r={r_pin:.4f}")
    ax.set_title("(C) Real Foreground-Marginalized BICEP/Keck BK18 Likelihood")
    ax.set_xlabel("Primordial Gravitational-Wave Ratio $r_{0.05}$")
    ax.set_ylabel("Normalized Likelihood $L(r)/L_{\\max}$")
    ax.set_xlim(-0.002, 0.080)
    ax.text(0.044, 0.52, "Chaotic $\\phi^2$\n($r=0.144$)\noff chart →\nEXCLUDED", fontsize=8.0, color="#dc2626", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#fca5a5"))
    ax.legend(loc="upper right", fontsize=7.4)

    # (D) Primordial Non-Gaussianity f_NL^local vs Planck 2018 IX
    ax = axs[1, 1]
    fnl_mu, fnl_sd = cmb_matrix["planck18_fnl_benchmark"]["f_nl_local"]
    fx = np.linspace(-25, 42, 400)
    fy = np.exp(-0.5 * ((fx - fnl_mu) / fnl_sd) ** 2)
    ax.plot(fx, fy, color="#0f172a", lw=2.3, label=f"Planck 2018 IX: {fnl_mu:+.1f} ± {fnl_sd:.1f}")
    ax.fill_between(fx, 0, fy, where=np.abs(fx - fnl_mu) <= 2 * fnl_sd, color="#10b981", alpha=0.16, label="95% CL band")
    ax.axvline(0.014, color="#2563eb", lw=2.2, ls="-", label="HH / Vilenkin / LQC (+0.014)")
    ax.axvline(5.0, color="#d97706", lw=2.2, ls="--", label="New Kinetic Ekp. (+5.0)")
    ax.axvline(30.0, color="#dc2626", lw=2.2, ls="-.", label="Classic 2-Field Ekp. (+30, ~6σ!)")
    ax.set_title("(D) Planck 2018 IX Non-Gaussianity ($f_{\\rm NL}^{\\rm local}$): Classic Ekp. Crushed")
    ax.set_xlabel("Primordial Local Bispectrum Amplitude $f_{\\rm NL}^{\\rm local}$")
    ax.set_ylabel("Normalized Likelihood")
    ax.set_xlim(-22, 40)
    ax.set_ylim(0, 1.32)
    ax.legend(loc="upper right", ncol=1, fontsize=6.9)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path)
    plt.close(fig)


def make_fig2(camb_pack: dict[str, Any], out_path: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=170)
    fig.suptitle(
        "Stage 6B: Exact CAMB 2.0.5 Full-Sky Fingerprints & Real BICEP/Keck BK18 Bandpowers",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )

    sp = camb_pack["spectra_sample"]
    ell = np.array(sp["ell"])
    r2 = np.array(sp["R2_TT"])
    cv = np.array(sp["cv_1sigma_frac"])

    # (A) Full TT D_ell spectrum with cosmic variance envelope
    ax = axs[0, 0]
    ax.fill_between(ell, r2 * (1 - cv), r2 * (1 + cv), color="#94a3b8", alpha=0.30, label="Cosmic Variance ±1σ (Full Sky)")
    ax.plot(ell, r2, color="#0f172a", lw=2.0, label="Starobinsky $R^2$ (A1 / B1 asymp. / C1)")
    ax.plot(ell, sp["LQC_avg_54e4_TT"], color="#d97706", lw=1.9, ls="--", label="LQC Bounce ($k_B=5.4\\times10^{-4}$ Mpc$^{-1}$, avg)")
    ax.plot(ell, sp["Open_CDL_TT"], color="#059669", lw=1.5, ls=":", label="CDL Open Bubble ($\\Omega_k=+0.003$)")
    ax.set_title("(A) Exact CAMB $D_\\ell^{TT}$ Across Entire Sky ($\\ell = 2 \\to 1500$)")
    ax.set_xlabel("Angular Multipole $\\ell$ (large sky ← → small patches)")
    ax.set_ylabel("$D_\\ell^{TT} = \\ell(\\ell+1)C_\\ell^{TT}/(2\\pi)$ [$\\mu K^2$]")
    ax.set_xscale("log")
    ax.set_xlim(2, 1500)
    ax.legend(loc="upper left", fontsize=7.2)

    # (B) Low-ell ratio vs Cosmic Variance (LQC MS bounce vs Open CDL vs Closed S3)
    ax = axs[0, 1]
    m = ell <= 45
    ax.fill_between(ell[m], 1 - cv[m], 1 + cv[m], color="#94a3b8", alpha=0.30, label="Cosmic Variance ±1σ")
    ax.plot(ell[m], np.array(sp["LQC_avg_54e4_TT"])[m] / r2[m], color="#d97706", lw=2.2, label="LQC Phase-Avg ($N_{\\rm inf}\\approx69$)")
    ax.plot(ell[m], np.array(sp["LQC_coh_54e4_TT"])[m] / r2[m], color="#ea580c", lw=1.3, alpha=0.75, ls="--", label="LQC Coherent Ripples")
    ax.plot(ell[m], np.array(sp["Open_CDL_TT"])[m] / r2[m], color="#059669", lw=1.8, ls="-.", label="Open CDL ($\\Omega_k=+0.003$)")
    ax.plot(ell[m], np.array(sp["Closed_S3_TT"])[m] / r2[m], color="#2563eb", lw=1.8, ls=":", label="Closed $S^3$ ($\\Omega_k=-0.001$)")
    ax.axhline(1.0, color="#334155", lw=1.0)
    ax.set_title("(B) Low-$\\ell$ Ratio vs. $R^2$: Stage 4 Exact MS Bounce Inside CAMB")
    ax.set_xlabel("Angular Multipole $\\ell$")
    ax.set_ylabel("$C_\\ell^{\\rm model} / C_\\ell^{R^2}$")
    ax.set_xlim(2, 45)
    ax.set_ylim(0.2, 2.8)
    ax.legend(loc="upper right", fontsize=7.1)

    # (C) Real BK18 BB bandpowers vs CAMB lensed + primordial tensor BB
    ax = axs[1, 0]
    bb = camb_pack["bb_spectra"]
    eb = np.array(bb["ell"])
    bk = camb_pack["bk18_bandpowers"]
    ax.errorbar(bk["ell"], bk["B95_val"], yerr=bk["B95_err"], fmt="o", ms=5, color="#0f172a", capsize=3,
                label="Real BK18 B95×B95 (incl. dust/sync)")
    ax.errorbar(bk["ell"], bk["BK150_val"], yerr=bk["BK150_err"], fmt="s", ms=4.5, color="#64748b", capsize=3, alpha=0.7,
                label="Real BK18 BK150×BK150 (incl. dust)")
    ax.plot(eb, bb["Phi2_total_BB"], color="#dc2626", lw=2.0, ls="-.", label="CAMB $\\phi^2$ ($r=0.144$, KILLED)")
    ax.plot(eb, bb["SYM0_total_BB"], color="#059669", lw=2.0, ls="--", label="CAMB atan($\\phi$)$^2$ ($r=0.0107$)")
    ax.plot(eb, bb["R2_total_BB"], color="#2563eb", lw=2.0, label="CAMB $R^2$ ($r=0.0036$)")
    ax.plot(eb, bb["lensed_scalar_BB"], color="#94a3b8", lw=1.4, ls=":", label="Lensed-scalar floor ($r=0$)")
    ax.set_yscale("log")
    ax.set_title("(C) Real BICEP/Keck BK18 $B$-Mode Bandpowers vs. CAMB")
    ax.set_xlabel("Angular Multipole $\\ell$")
    ax.set_ylabel("$D_\\ell^{BB}$ [$\\mu K^2$]")
    ax.set_xlim(10, 350)
    ax.set_ylim(2e-5, 0.12)
    ax.legend(loc="lower right", fontsize=6.9)

    # (D) Catastrophic Fail Showcase: FLT N_++ Tensor Runaway vs Bunch-Davies N_+-
    ax = axs[1, 1]
    flt = camb_pack["flt_npp_runaway"]
    fl_ell = np.array(flt["ell"])
    fl_re = np.array(flt["Re_iS2"])
    ax.plot(fl_ell, np.exp(2.0 * fl_re), color="#dc2626", lw=2.4, marker="o", label="FLT $N_{++}$ Contour (Runaway $e^{+2\\mathrm{Re}(iS_2)}$)")
    ax.plot(fl_ell, np.exp(-2.0 * fl_re), color="#2563eb", lw=2.4, marker="s", label="HH $N_{+-}$ Contour (Stable Bunch–Davies)")
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    ax.set_yscale("log")
    ax.set_title("(D) Why Theory A Needs Hawking's Contour ($N_{+-}$ vs. FLT $N_{++}$)")
    ax.set_xlabel("Tensor Multipole $\\ell$")
    ax.set_ylabel("Relative Primordial Tensor Power Factor")
    ax.set_ylim(1e-11, 1e12)
    ax.legend(loc="center left", fontsize=7.5)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path)
    plt.close(fig)


def make_fig3(curv_test: dict[str, Any], dvp: dict[str, Any], camb_pack: dict[str, Any], out_path: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=170)
    fig.suptitle(
        "Stage 6C: Live Multi-Survey Curvature Test (Closed A vs. Flat B vs. Open C) & Origin-Prior Paradoxes",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )

    # (A) Live multi-survey Delta chi^2(Omega_k) across 4 real datasets
    ax = axs[0, 0]
    styles = [
        ("NoSN_DESI2_Planck_CC", "#64748b", "--", "No SNe (DESI2+Planck+CC)"),
        ("PantheonPlus", "#2563eb", "-", "+ Pantheon+ (1,590 SNe)"),
        ("DES_Dovekie", "#059669", "-.", "+ DES-Dovekie (1,820 SNe)"),
        ("Union3", "#d97706", ":", "+ Union3 (22 nodes)"),
    ]
    ax.axvspan(-0.0125, 0.0, color="#dbeafe", alpha=0.35, label="Closed (Theory A: $\\Omega_k<0$)")
    ax.axvspan(0.0, 0.0125, color="#d1fae5", alpha=0.35, label="Open CDL Bubble (Theory C: $\\Omega_k>0$)")
    for sname, col, ls, lbl in styles:
        s = curv_test["suites"][sname]
        oks = [r["omega_k"] for r in s["profile"]]
        dc2 = [r["dchi2_vs_flat"] for r in s["profile"]]
        ax.plot(oks, dc2, color=col, ls=ls, lw=2.1, marker="o", ms=3.5, label=f"{lbl} ({s['omega_k_mean']:+.4f}±{s['omega_k_std']:.4f})")
    ax.axvline(0.0, color="#0f172a", lw=1.2)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.axhline(4.0, color="#dc2626", lw=0.9, ls=":")
    ax.set_title("(A) Live Real-Data Curvature Profile $\\Delta\\chi^2(\\Omega_k)$ vs. Flat")
    ax.set_xlabel("Spatial Curvature $\\Omega_k$ (note Planck $A_L$ caveat in D4!)")
    ax.set_ylabel("$\\Delta\\chi^2 = \\chi^2(\\Omega_k) - \\chi^2(\\mathrm{Flat})$")
    ax.set_xlim(-0.0085, 0.0085)
    ax.set_ylim(-6.5, 42.0)
    ax.legend(loc="upper center", fontsize=6.8)

    # (B) Open vs Closed truncated Bayes factor across all 4 suites
    ax = axs[0, 1]
    snames = list(curv_test["suites"].keys())
    labels = ["No SNe\n(DESI2+CMB+CC)", "Pantheon+", "DES-Dovekie", "Union3"]
    lnz_oc = [curv_test["suites"][k]["lnZ_open_vs_closed"] for k in snames]
    p_open = [100.0 * curv_test["suites"][k]["P_open_given_curved"] for k in snames]
    x = np.arange(len(snames))
    bars = ax.bar(x, lnz_oc, color="#059669", alpha=0.85, edgecolor="#064e3b")
    for b, po in zip(bars, p_open):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{po:.1f}%\nopen", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axhline(0.0, color="#0f172a", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_title("(B) Open CDL Bubble (C) vs. Closed $S^3$ (A) Bayes Factor")
    ax.set_ylabel("$\\Delta\\ln Z$ (Open $\\Omega_k>0$ minus Closed $\\Omega_k<0$)")
    ax.set_ylim(min(0, min(lnz_oc)) - 0.5, max(lnz_oc) + 1.0)

    # (C) LQC bounce detectability SNR_CV vs N_inf
    ax = axs[1, 0]
    sw = camb_pack["lqc_kB_sweep"]
    n_inf = [r["N_inf_approx"] for r in sw]
    snr = [r["snr_CV_low_ell"] for r in sw]
    ells = [r["ell_LQC_approx"] for r in sw]
    ax.plot(n_inf, snr, color="#d97706", lw=2.5, marker="s", ms=6, label="Full-Sky Cosmic-Variance SNR ($\\ell=2..30$)")
    for ni, sn_v, el in zip(n_inf, snr, ells):
        ax.annotate(f"$\\ell_B\\approx{el:.0f}$", (ni, sn_v), xytext=(ni + 0.06, sn_v + 0.35), fontsize=7.5, color="#78350f")
    ax.axhline(2.0, color="#64748b", ls="--", lw=1.1, label="2σ hint")
    ax.axhline(3.0, color="#dc2626", ls=":", lw=1.2, label="3σ evidence")
    ax.set_title("(C) LQC Low-$\\ell$ Visibility Window (Erased Beyond $N_{\\rm inf}\\gtrsim 71$)")
    ax.set_xlabel("Approximate Inflation e-Folds After Bounce $N_{\\rm inf}$")
    ax.set_ylabel("Ideal Full-Sky Cosmic-Variance SNR")
    ax.legend(loc="upper right", fontsize=7.4)

    # (D) Visual Summary Matrix (Data vs Origin-Prior Traps)
    ax = axs[1, 1]
    ax.axis("off")
    ax.set_title("(D) The Grand Scorecard: Pure Data vs. Origin-Theory Traps", pad=8)
    cols = ["Gate / Criterion", "A: No-Boundary", "B: Bounce (LQC)", "C: Tunnel/Eternal"]
    rows = [
        ["Real CMB+BK18 Data", "PASS (R² / atan²)", "PASS (LQC+R²)", "PASS (R² / atan²)"],
        ["Non-Gauss. (Planck)", "PASS (+0.014)", "PASS (LQC) / ~5 Ekp", "PASS (+0.014)"],
        ["Ω_k (DESI2+CMB+SN)", "Mild tension (<0)", "Exact Flat (0)", "Mildly Favored (>0)"],
        ["Cures Singularity?", "YES (smooth S⁴)", "YES (0.41 ρ_Pl)", "Partial (BGV!)"],
        ["Cures BKL Shear?", "Needs α=1.000", "YES (50× / 10⁻¹⁰⁰)", "CDL O(4) bubble"],
        ["Past-Eternal / BGV?", "No 'before' cap", "YES (t<0 real!)", "NO (≤7.39 e-folds)"],
        ["Main Theoretical Trap", "N→0 paradox\n(needs vol weight)", "BH overlap 1.1e9×\nγ_BI shifts 25×", "Measure 10¹³×\nPlanck bias"],
    ]
    tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.3)
    tbl.scale(1.0, 1.52)
    for j in range(4):
        tbl[(0, j)].set_facecolor("#0f172a")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    for i in range(1, len(rows) + 1):
        tbl[(i, 0)].set_facecolor("#f1f5f9")
        tbl[(i, 0)].set_text_props(fontweight="bold")
        for j in range(1, 4):
            val = rows[i - 1][j]
            if "PASS" in val or "YES" in val:
                tbl[(i, j)].set_facecolor("#ecfdf5")
            elif "NO " in val or "tension" in val or "paradox" in val or "overlap" in val or "Measure" in val:
                tbl[(i, j)].set_facecolor("#fef2f2")
            else:
                tbl[(i, j)].set_facecolor("#fffbeb")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path)
    plt.close(fig)


def make_fig4(red_team: dict[str, Any], out_path: Path) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=170)
    fig.suptitle(
        "Stage 6D: Red-Team Battery — Next-Gen Telescopes (2026→2035), DE Rescue & Cosmic-Variance Wall",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )

    # (A) Future observatory separation power if Nature = Starobinsky R^2
    ax = axs[0, 0]
    obs_list = red_team["d1_observatory_decision_matrix"]
    years = [o["observatory"]["label"].replace(" (~", "\n(~").replace(" (", "\n(") for o in obs_list]
    x = np.arange(len(years))
    for mid, lbl, col, ls in [
        ("SYM0_Open", "atan(φ)² Open (C2)", "#059669", "-"),
        ("SYM0_Flat", "atan(φ)² Flat/Closed (A2)", "#0284c7", "--"),
        ("New_Ekp", "New Ekpyrotic (B5: r=0, fNL=5)", "#d97706", "-."),
        ("Classic_Ekp", "Classic Ekpyrotic (B4: fNL=30)", "#dc2626", ":"),
    ]:
        sigs = [next(r["sigma_total"] for r in o["scenarios"]["True_R2"] if r["id"] == mid) for o in obs_list]
        ax.plot(x, sigs, color=col, ls=ls, lw=2.3, marker="o", ms=5.5, label=lbl)
    ax.axhline(3.0, color="#64748b", ls=":", lw=1.1, label="3σ Evidence")
    ax.axhline(5.0, color="#dc2626", ls="--", lw=1.2, label="5σ Discovery / Kill")
    ax.set_xticks(x)
    ax.set_xticklabels(years, fontsize=7.0)
    ax.set_title("(A) If Nature Chose $R^2$: Who Gets Killed by 2035?")
    ax.set_ylabel("Total Rejection Significance ($\\sigma$)")
    ax.set_ylim(0, 14.0)
    ax.legend(loc="upper left", fontsize=6.9)

    # (B) Dynamic Dark-Energy Rescue (Cycle 5 SR_Best_1p vs LCDM)
    ax = axs[0, 1]
    dr = red_team["d2_dynamic_de_rescue"]
    s_lbls = [d["suite"].replace("SPA_BK18+", "SPA+").replace("PACT_BK18+", "PACT+").replace("+CC+RSD", "") for d in dr]
    y = np.arange(len(s_lbls))
    ax.errorbar([d["ns_LCDM"] for d in dr], y + 0.16, xerr=[d["ns_LCDM_err"] for d in dr], fmt="o", color="#dc2626",
                capsize=3.5, lw=1.8, label="Rigid ΛCDM (pulls $n_s$ high!)")
    ax.errorbar([d["ns_SR1"] for d in dr], y - 0.16, xerr=[d["ns_SR1_err"] for d in dr], fmt="s", color="#2563eb",
                capsize=3.5, lw=1.8, label="Dynamic DE SR_Best_1p (rescues $R^2$!)")
    ax.axvline(0.96489, color="#2563eb", ls="--", lw=1.6, label="Starobinsky $R^2$ ($N_*=55$)")
    ax.axvline(0.97413, color="#059669", ls=":", lw=1.6, label="SYM0 atan($\\phi$)$^2$ ($N_*=55$)")
    ax.set_yticks(y)
    ax.set_yticklabels(s_lbls, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_title("(B) Red-Team D2: Does Evolving Dark Energy Erase atan($\\phi$)$^2$'s Lead?")
    ax.set_xlabel("Inferred Scalar Spectral Tilt $n_s$")
    ax.set_xlim(0.961, 0.979)
    ax.legend(loc="lower right", fontsize=6.9)

    # (C) 2,000-Sky Cosmic Variance Null Monte Carlo for LQC
    ax = axs[1, 0]
    cv = red_team["d3_cosmic_variance_mc"]
    h_null = np.array(cv["hist_null_sample"])
    h_inj = np.array(cv["hist_inj_sample"])
    bins = np.linspace(-15, 25, 36)
    ax.hist(h_null, bins=bins, density=True, color="#64748b", alpha=0.55, edgecolor="white",
            label=f"Null $R^2$ Skies (FP≥4: {100*cv['null_FP_gt_4']:.1f}%, FP≥9: {100*cv['null_FP_gt_9']:.1f}%)")
    ax.hist(h_inj, bins=bins, density=True, color="#d97706", alpha=0.55, edgecolor="white",
            label=f"True LQC Skies (Pow≥4: {100*cv['injected_LQC_power_gt_4']:.1f}%, ≥9: {100*cv['injected_LQC_power_gt_9']:.1f}%)")
    ax.axvline(4.0, color="#0f172a", ls="--", lw=1.2, label="$\\Delta\\chi^2=4$ (2σ)")
    ax.axvline(9.0, color="#dc2626", ls=":", lw=1.2, label="$\\Delta\\chi^2=9$ (3σ)")
    ax.set_title(f"(C) Red-Team D3: {cv['n_skies']:,}-Sky Cosmic-Variance Wall (LQC $k_B=5.4\\times10^{{-4}}$)")
    ax.set_xlabel("Exact Wishart $\\Delta\\chi^2 = 2(\\ln L_{\\rm LQC} - \\ln L_{R^2})$ ($\\ell=2..30$)")
    ax.set_ylabel("Probability Density")
    ax.legend(loc="upper right", fontsize=6.9)

    # (D) Cross-stage numerical audit chart
    ax = axs[1, 1]
    aud = red_team["d4_numerical_audit"]
    metrics = [
        ("Stg3 S⁴ 4D K err", aud["stage3_S4_max_K_err"]),
        ("Stg3 Cauchy diff", aud["stage3_cauchy_diff"]),
        ("Stg4 LQC 4D K err", aud["stage4_lqc_K_err"]),
        ("Stg4 MS Wronskian", aud["stage4_ms_wronskian_err"]),
        ("Stg5 dS E_net err", aud["stage5_dS_energy_err"]),
        ("Stg5 FP grid err", aud["stage5_FP_grid_err"]),
    ]
    lbls = [m[0] for m in metrics]
    vals = [-math.log10(max(m[1], 1e-18)) for m in metrics]
    y2 = np.arange(len(lbls))
    bars = ax.barh(y2, vals, color="#0284c7", alpha=0.88, edgecolor="#0c4a6e")
    for b, m in zip(bars, metrics):
        ax.text(b.get_width() + 0.2, b.get_y() + b.get_height() / 2, f"{m[1]:.1e}", va="center", fontsize=7.6, fontweight="bold")
    ax.set_yticks(y2)
    ax.set_yticklabels(lbls, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_title("(D) Red-Team D4: Exact Solver Precision Across Stages 3–6")
    ax.set_xlabel("Digits of Verified Numerical Precision ($-\\log_{10}(\\mathrm{rel\\ err})$)")
    ax.set_xlim(0, 17.5)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast smoke test with lower lmax & fewer CV skies")
    args = ap.parse_args()

    _style_mpl()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[Stage 6] Part A: Unified 14-Candidate Bayesian Evidence Matrix across 9 real CMB/BK18/BAO archives...")
    cmb_matrix = run_unified_cmb_evidence_matrix(ROOT, n_gl_nstar=8 if args.quick else 12)

    print("[Stage 6] Part B: Exact CAMB 2.0.5 full-sky spectra (scalars + tensors + LQC MS + curved Omega_k)...")
    camb_pack = run_camb_sky_fingerprints(ROOT, lmax=800 if args.quick else 1500)

    print("[Stage 6] Part C: Live Multi-Survey Real Spatial Curvature Test (Closed A vs Flat B vs Open C)...")
    ok_grid = (
        np.array([-0.008, -0.003, 0.0, 0.003, 0.008])
        if args.quick
        else np.array([-0.012, -0.008, -0.005, -0.003, -0.001, 0.0, 0.001, 0.002, 0.003, 0.005, 0.008, 0.012])
    )
    curv_test = run_multisurvey_curvature_test(ROOT, ok_grid=ok_grid)
    data_vs_prior = build_data_vs_origin_prior_matrix(cmb_matrix, curv_test, ROOT)

    print("[Stage 6] Part D: 4-Pronged Red-Team Battery (2026->2035 Forecasts, DE Rescue, 2,000 CV Skies, Audit)...")
    red_team = run_stage6_red_team(camb_pack, ROOT, n_cv_skies=400 if args.quick else 2000)

    fig_paths = {
        "fig1": OUT_DIR / "fig1_unified_ns_r_and_bayes_matrix.png",
        "fig2": OUT_DIR / "fig2_camb_sky_fingerprints_and_bk18.png",
        "fig3": OUT_DIR / "fig3_multisurvey_curvature_and_origin_priors.png",
        "fig4": OUT_DIR / "fig4_redteam_future_telescopes_de_and_cv.png",
    }
    make_fig1(cmb_matrix, fig_paths["fig1"])
    make_fig2(camb_pack, fig_paths["fig2"])
    make_fig3(curv_test, data_vs_prior, camb_pack, fig_paths["fig3"])
    make_fig4(red_team, fig_paths["fig4"])

    elapsed = time.time() - t0
    scorecard = {
        "experiment": "exp15_stage6_reality_check",
        "mission_stage": "Stage 6 — The Reality Check (Theories A vs. B vs. C)",
        "quick_mode": bool(args.quick),
        "runtime_sec": round(elapsed, 2),
        "figures": [p.name for p in fig_paths.values()],
        "part_a_unified_cmb_evidence": cmb_matrix,
        "part_b_camb_sky_fingerprints": camb_pack,
        "part_c_multisurvey_curvature_and_priors": {
            "curvature_test": curv_test,
            "data_vs_origin_priors": data_vs_prior,
        },
        "part_d_red_team_battery": red_team,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)

    toy_payload = export_stage6_toy_payload(cmb_matrix, camb_pack, curv_test, data_vs_prior, red_team)
    _save_json(OUT_DIR / "toy_payload.json", toy_payload)

    print(f"\n=== STAGE 6 REALITY CHECK COMPLETE in {elapsed:.1f}s ===")
    print("Top SPA+BK18+DESI2 Δln Z vs R²:")
    ranked = sorted(cmb_matrix["candidates"], key=lambda r: r["dlnZ_vs_R2"]["SPA_BK18_DESI2"], reverse=True)
    for r in ranked[:9]:
        print(f"  {r['id']:<30} n_s={r['n_s_55']:.5f} r={r['r_55']:.5f} fNL={r['fnl_local_pred']:+5.2f} "
              f"dlnZ(SPA+D2)={r['dlnZ_vs_R2']['SPA_BK18_DESI2']:+6.2f} "
              f"dlnZ(P18+BK)={r['dlnZ_vs_R2']['Planck18_BK18_r002_conv']:+6.2f} "
              f"[{r['status_by_archive']['SPA_BK18_DESI2']}]")
    print("\nMulti-Survey Spatial Curvature (Closed A < 0 vs Open C > 0):")
    for sname, s in curv_test["suites"].items():
        print(f"  {sname:<22} ok={s['omega_k_mean']:+.5f}±{s['omega_k_std']:.5f} "
              f"dchi2_vs_flat={s['dchi2_best_vs_flat']:+6.2f} "
              f"lnZ(Open/Closed)={s['lnZ_open_vs_closed']:+5.2f} ({100*s['P_open_given_curved']:.1f}% open)")
    print("\nLQC Bounce Visibility Inside Exact CAMB:")
    for row in camb_pack["lqc_kB_sweep"]:
        print(f"  kB={row['k_B_invMpc']:.2e} ell~{row['ell_LQC_approx']:5.1f} N_inf~{row['N_inf_approx']:4.1f} "
              f"TT2_ratio={row['TT_ell2_ratio']:.3f} SNR_CV={row['snr_CV_low_ell']:.2f}")
    cv = red_team["d3_cosmic_variance_mc"]
    print(f"\nCosmic Variance Wall ({cv['n_skies']} skies): Null FP(>=4)={100*cv['null_FP_gt_4']:.1f}%, "
          f"FP(>=9)={100*cv['null_FP_gt_9']:.1f}% | Inj LQC Pow(>=4)={100*cv['injected_LQC_power_gt_4']:.1f}%, "
          f"Pow(>=9)={100*cv['injected_LQC_power_gt_9']:.1f}%")


if __name__ == "__main__":
    main()
