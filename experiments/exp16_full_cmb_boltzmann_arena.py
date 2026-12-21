#!/usr/bin/env python3
"""
Experiment 16 (Phase 10 / Cycle 15): Full-Sky Exact CAMB Boltzmann Arena!

Upgrades Cosmic Engine from 3-number compressed Planck priors (R, l_A, omega_b h^2)
to the full 2,508-multipole sky using exact CAMB 2.0.5 radiative transfer:
  - Planck 2018 plik_lite_v22 high-l (TT+TE+EE, 613 bins, exact 613x613 cov)
  - Planck 2018 low-l log-normal TT (2 bins) + offset log-normal EE (3 bins)
  - Planck PR4 (NPIPE) CMB Lensing C_l^{phi phi} (9 bins, linear CMB corr)
  - Planck PR4 (NPIPE) ISW-Lensing cross-correlation C_l^{T phi} (l = 2..99)
  - DESI DR2 BAO (13 pts) + Pantheon+/DES-Dovekie/Union3 SNe + 32 CC + 24 RSD

Produces:
  - results/exp16_full_cmb_boltzmann_arena/scorecard.json
  - results/exp16_full_cmb_boltzmann_arena/fig1_fullsky_tt_te_ee_and_lensing.png
  - results/exp16_full_cmb_boltzmann_arena/fig2_bayesian_evidence_and_compressed_shift.png
  - results/exp16_full_cmb_boltzmann_arena/fig3_three_anomalies_AL_mnu_isw_S8.png
  - results/exp16_full_cmb_boltzmann_arena/fig4_redteam_splits_jackknife_and_cs2.png
  - results/exp16_full_cmb_boltzmann_arena/toy_payload.json (for phase10_full_sky_cmb.html)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Prevent OpenMP oversubscription inside CAMB subprocesses
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.full_cmb import (
    FullSkyJointLikelihood,
    PlanckPlikLite2018,
    evaluate_camb_model,
    get_model_spec,
    load_full_sky_bundle,
    run_full_cmb_inference,
)
from src.datasets import load_desi_dr2_bao, load_cosmic_chronometers, load_des_sn5yr, load_pantheon_plus, load_union3, load_planck2018_cmb_prior
from src.likelihoods import MultiProbeLikelihood
from src.inference import optimize_map

OUT_DIR = ROOT_DIR / "results" / "exp16_full_cmb_boltzmann_arena"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _strip_spectra(res: dict[str, Any]) -> dict[str, Any]:
    """Return JSON-serializable copy without giant spectral arrays."""
    return {k: v for k, v in res.items() if k != "map_spectra"}


def _save_json(path: Path, obj: Any) -> None:
    def _default(x):
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        return str(x)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)


def _extract_binned_dl(plik: PlanckPlikLite2018) -> dict[str, np.ndarray]:
    """Convert plik_lite binned C_l data vector to D_l = l(l+1)C_l/(2pi) for plotting."""
    b = plik.bval_all
    fac = b * (b + 1.0) / (2.0 * np.pi)
    dl = plik.X_data_all * fac
    sig = plik.X_sig_all * fac
    n_tt, n_te = plik.nbintt, plik.nbinte
    return {
        "l_tt": b[:n_tt],
        "dl_tt": dl[:n_tt],
        "sig_tt": sig[:n_tt],
        "l_te": b[n_tt : n_tt + n_te],
        "dl_te": dl[n_tt : n_tt + n_te],
        "sig_te": sig[n_tt : n_tt + n_te],
        "l_ee": b[n_tt + n_te :],
        "dl_ee": dl[n_tt + n_te :],
        "sig_ee": sig[n_tt + n_te :],
    }


def _load_exp05_compressed_refs() -> dict[str, dict[str, float]]:
    """Load Cycle 4 compressed-prior dlnZ benchmarks vs LCDM on DES_Dovekie."""
    p = ROOT_DIR / "results" / "exp05_equation_discovery_and_dark_sector" / "scorecard.json"
    if not p.exists():
        return {}
    d = json.load(open(p, encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    suites = d.get("part_b_bayesian_evidence_arena", {}).get("suites", {})
    for sname in ("DESI_CMB_CC", "Pantheon_Full", "DES_Dovekie", "Union3_Full"):
        rows = suites.get(sname, {})
        if isinstance(rows, dict):
            # Handle list-based or dict-based scorecard layout
            out[sname] = {}
            for m, r in rows.items():
                if isinstance(r, dict) and "dlnZ_vs_LCDM" in r:
                    out[sname][m] = float(r["dlnZ_vs_LCDM"])
    # Fallback explicit verified LAB_LOG Cycle 4 numbers if nested differently
    if not out.get("DES_Dovekie"):
        out = {
            "DESI_CMB_CC": {"LCDM": 0.0, "w0waCDM": 0.162, "SR_Best_0p": 0.0, "SR_Best_1p": 0.0, "DS_Noon_Thawing": 0.335},
            "Pantheon_Full": {"LCDM": 0.0, "wCDM": -2.10, "w0waCDM": -1.374, "SR_Best_0p": 0.130, "SR_Best_1p": -0.568, "DS_Noon_Thawing": 1.518},
            "DES_Dovekie": {"LCDM": 0.0, "wCDM": -2.35, "w0waCDM": 0.307, "SR_Best_0p": 1.278, "SR_Best_1p": 0.502, "DS_Noon_Thawing": 2.225},
            "Union3_Full": {"LCDM": 0.0, "wCDM": -2.20, "w0waCDM": 2.215, "SR_Best_0p": 1.655, "SR_Best_1p": 1.949, "DS_Noon_Thawing": 2.588},
        }
    return out


def _compute_mnu_upper_limit_from_profile(
    like: FullSkyJointLikelihood,
    map_res: dict[str, Any],
    base_theta: np.ndarray,
    n_grid: int = 9,
) -> dict[str, Any]:
    """Compute exact 1D profile-likelihood curve in sum_m_nu [eV] for cross-check with IS."""
    idx_m = like.param_names.index("mnu")
    mnu_grid = np.array([0.001, 0.02, 0.04, 0.059, 0.08, 0.10, 0.14, 0.18, 0.24])[:n_grid]
    # Approximate conditional optimal shift of other params using Gaussian covariance
    cov = np.array(map_res["cov_theta"], dtype=float)
    var_m = max(cov[idx_m, idx_m], 1e-8)
    slope = cov[:, idx_m] / var_m
    slope[idx_m] = 1.0
    c_list = []
    for mv in mnu_grid:
        th = base_theta + slope * (mv - base_theta[idx_m])
        th[idx_m] = mv
        th = np.clip(th, like._lo + 1e-5 * (like._hi - like._lo), like._hi - 1e-5 * (like._hi - like._lo))
        r = like.evaluate(th, compute_ds_coupled=False, include_diagnostics=False)
        c_list.append(float(r["chi2"]) if r["ok"] else 1e9)
    chi2_arr = np.array(c_list)
    dchi2 = chi2_arr - np.min(chi2_arr)
    w = np.exp(-0.5 * dchi2)
    cdf = np.cumsum(0.5 * (w[:-1] + w[1:]) * np.diff(mnu_grid))
    cdf = np.concatenate([[0.0], cdf])
    if cdf[-1] > 0:
        cdf /= cdf[-1]
    u95 = float(np.interp(0.95, cdf, mnu_grid))
    u68 = float(np.interp(0.6827, cdf, mnu_grid))
    p_gt_no = float(1.0 - np.interp(0.059, mnu_grid, cdf))
    p_gt_io = float(1.0 - np.interp(0.100, mnu_grid, cdf))
    return {
        "mnu_grid": mnu_grid.tolist(),
        "chi2_profile": chi2_arr.tolist(),
        "dchi2_profile": dchi2.tolist(),
        "mnu_68_upper_ev": u68,
        "mnu_95_upper_ev": u95,
        "p_above_no_0059": p_gt_no,
        "p_above_io_0100": p_gt_io,
    }


def _make_figures(
    bundle,
    part_b: dict[str, Any],
    part_b_cross: dict[str, Any],
    part_c_al: dict[str, Any],
    part_c_mnu: dict[str, Any],
    part_c_rsd: dict[str, Any],
    part_d: dict[str, Any],
    compressed_refs: dict[str, dict[str, float]],
) -> list[str]:
    plt.rcParams.update({
        "figure.facecolor": "#0b1020",
        "axes.facecolor": "#121931",
        "axes.edgecolor": "#39486b",
        "axes.labelcolor": "#e6edf7",
        "text.color": "#e6edf7",
        "xtick.color": "#b8c7df",
        "ytick.color": "#b8c7df",
        "grid.color": "#243050",
        "grid.alpha": 0.6,
        "legend.facecolor": "#10172b",
        "legend.edgecolor": "#314166",
        "font.size": 9.5,
    })

    colors = {
        "LCDM": "#64b5f6",
        "wCDM": "#90a4ae",
        "w0waCDM": "#ffb74d",
        "SR_Best_0p": "#4dd0e1",
        "SR_Best_1p": "#ff6e7f",
        "DS_Noon_Thawing": "#81c784",
        "LCDM_AL": "#ce93d8",
    }
    saved = []

    bd = _extract_binned_dl(bundle.plik)
    r3_tt = np.loadtxt(ROOT_DIR / "data" / "planck_r3" / "COM_PowerSpect_CMB-TT-full_R3.01.txt")
    low_m = r3_tt[:, 0] <= 29
    ells = np.arange(2509)

    # ------------------------------------------------------------------
    # FIG 1: Full-Sky TT / TE / EE, A_L Residuals & PR4 Lensing C_l^pp
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)
    fig.suptitle(
        "Phase 10 · Full-Sky Exact CAMB Boltzmann Fit to Real Planck 2018 (TT+TE+EE) & PR4 Lensing",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    # Panel A: TT
    ax = axes[0, 0]
    ax.errorbar(r3_tt[low_m, 0], r3_tt[low_m, 1], yerr=[r3_tt[low_m, 2], r3_tt[low_m, 3]],
                fmt="o", ms=2.6, lw=0.7, color="#d0dcf0", alpha=0.55, label="Planck R3 low-ℓ TT")
    ax.errorbar(bd["l_tt"], bd["dl_tt"], yerr=bd["sig_tt"], fmt="o", ms=2.3, lw=0.6,
                color="#ffffff", alpha=0.75, label="Planck 2018 plik_lite TT (215 bins)")
    for m in ("LCDM", "w0waCDM", "SR_Best_1p", "DS_Noon_Thawing"):
        sp = part_b[m]["map_spectra"]
        ax.plot(ells[2:], sp["Dl_tt"][2:], color=colors[m], lw=1.6, alpha=0.92,
                label=f"{m} (χ²={part_b[m]['chi2_parts']['plik_lite']:.1f})")
    ax.set_xscale("log")
    ax.set_xlim(2, 2500)
    ax.set_ylim(-200, 6500)
    ax.set_xlabel("Multipole ℓ (angular scale: left = huge sky, right = tiny spots)")
    ax.set_ylabel(r"$D_\ell^{TT}$  [$\mu\mathrm{K}^2$]")
    ax.set_title("A. Full-Sky Temperature Acoustic Peaks (TT)", fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(True, which="both", alpha=0.35)

    # Panel B: TE + EE
    ax = axes[0, 1]
    ax.errorbar(bd["l_te"], bd["dl_te"], yerr=bd["sig_te"], fmt=".", ms=3.0, lw=0.6,
                color="#ffd180", alpha=0.75, label="plik_lite TE (199 bins)")
    ax.errorbar(bd["l_ee"], bd["dl_ee"], yerr=bd["sig_ee"], fmt=".", ms=3.0, lw=0.6,
                color="#80deea", alpha=0.75, label="plik_lite EE (199 bins)")
    ax.plot(ells[30:], part_b["LCDM"]["map_spectra"]["Dl_te"][30:], color="#ffab40", lw=1.4, label="CAMB LCDM TE")
    ax.plot(ells[30:], part_b["LCDM"]["map_spectra"]["Dl_ee"][30:], color="#26c6da", lw=1.4, label="CAMB LCDM EE")
    ax.plot(ells[30:], part_b["SR_Best_1p"]["map_spectra"]["Dl_te"][30:], color="#ff6e7f", lw=1.0, ls="--", alpha=0.85, label="SR_Best_1p TE")
    ax.axhline(0, color="#556", lw=0.7)
    ax.set_xlim(30, 1996)
    ax.set_ylim(-170, 165)
    ax.set_xlabel("Multipole ℓ")
    ax.set_ylabel(r"$D_\ell^{TE},\; D_\ell^{EE}$  [$\mu\mathrm{K}^2$]")
    ax.set_title("B. Polarization Spectra (TE Cross & EE Auto)", fontweight="bold")
    ax.legend(fontsize=7.8, ncol=2, loc="lower right")
    ax.grid(True, alpha=0.35)

    # Panel C: High-l TT Peak-Smoothing Residuals (A_L anomaly!)
    ax = axes[1, 0]
    ref_lcdm_tt = part_b["LCDM"]["map_spectra"]["Dl_tt"]
    ref_bin = bundle.plik.W_tt @ (ref_lcdm_tt / np.where(ells >= 2, ells * (ells + 1) / (2 * np.pi), 1.0))
    fac_tt = bd["l_tt"] * (bd["l_tt"] + 1.0) / (2.0 * np.pi)
    res_data = bd["dl_tt"] - ref_bin * fac_tt
    m_hi = (bd["l_tt"] >= 550) & (bd["l_tt"] <= 2000)
    # Rebin slightly for crisp visual clarity on A_L ringing
    edges = np.arange(550, 2001, 50)
    lx, rx, sx = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mm = (bd["l_tt"] >= lo) & (bd["l_tt"] < hi)
        if np.any(mm):
            w = 1.0 / (bd["sig_tt"][mm] ** 2)
            lx.append(np.sum(w * bd["l_tt"][mm]) / np.sum(w))
            rx.append(np.sum(w * res_data[mm]) / np.sum(w))
            sx.append(1.0 / np.sqrt(np.sum(w)))
    ax.axhline(0.0, color="#64b5f6", lw=1.1, ls=":", label="LCDM baseline (A_L = 1.00)")
    ax.errorbar(lx, rx, yerr=sx, fmt="o", ms=4.2, lw=1.1, color="#ffffff", alpha=0.9, label="Planck plik_lite (50-ℓ binned)")
    for m, lbl_extra in [("LCDM_AL", f" (A_L={part_c_al['LCDM_AL_nolens']['map_AL']:.2f})"), ("SR_Best_1p", ""), ("w0waCDM", "")]:
        sp = part_c_al["LCDM_AL_nolens"]["map_spectra"] if m == "LCDM_AL" else part_b[m]["map_spectra"]
        diff_m = sp["Dl_tt"][550:2001] - ref_lcdm_tt[550:2001]
        ax.plot(ells[550:2001], diff_m, color=colors[m], lw=1.7, label=m + lbl_extra)
    ax.set_xlim(550, 2000)
    ax.set_ylim(-45, 45)
    ax.set_xlabel("Multipole ℓ (damping tail & acoustic peaks)")
    ax.set_ylabel(r"$\Delta D_\ell^{TT}$ vs. LCDM  [$\mu\mathrm{K}^2$]")
    ax.set_title("C. High-ℓ Peak-Smoothing Residual (Where the A_L Anomaly Lives)", fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(True, alpha=0.35)

    # Panel D: Planck PR4 (NPIPE) Lensing C_L^{phi phi}
    ax = axes[1, 1]
    pr4 = bundle.pr4_lens
    ax.errorbar(pr4.L_av, pr4.data_pp * 1e7, yerr=pr4.err_pp * 1e7, fmt="s", ms=5.5, lw=1.3,
                color="#ffffff", label="Planck PR4 NPIPE Lensing (9 bins, S/N=42)")
    L_g = np.arange(8, 460)
    for m in ("LCDM", "w0waCDM", "SR_Best_1p", "DS_Noon_Thawing"):
        sp = part_b[m]["map_spectra"]
        ax.plot(L_g, sp["Dl_pp"][L_g] * 1e7, color=colors[m], lw=1.7,
                label=f"{m} (A_L^pp={part_b[m]['map_derived']['A_lens_pr4']:.3f})")
    # Also plot massive-neutrino suppression example (0.24 eV)
    if "mnu_demo_dlpp" in part_c_mnu:
        ax.plot(L_g, np.array(part_c_mnu["mnu_demo_dlpp"])[L_g] * 1e7, color="#ef5350", lw=1.6, ls="--",
                label="LCDM + Σm_ν = 0.24 eV (crushed!)")
    ax.set_xlim(5, 430)
    ax.set_ylim(0, 1.75)
    ax.set_xlabel("Lensing Multipole L")
    ax.set_ylabel(r"$10^7 \times [L(L+1)]^2 C_L^{\phi\phi} / (2\pi)$")
    ax.set_title("D. Planck PR4 Gravitational Lensing Potential Spectrum", fontweight="bold")
    ax.legend(fontsize=7.7, loc="upper right")
    ax.grid(True, alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    f1 = OUT_DIR / "fig1_fullsky_tt_te_ee_and_lensing.png"
    fig.savefig(f1, dpi=150)
    plt.close(fig)
    saved.append(f1.name)

    # ------------------------------------------------------------------
    # FIG 2: Bayesian Evidence Arena & Compressed-Prior vs Full-Sky Shift
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=150)
    fig.suptitle(
        "Full-Sky Exact CAMB Bayesian Evidence vs. Cycle 4 Compressed 3-Number Planck Prior",
        fontsize=13, fontweight="bold", y=0.98,
    )
    order = ["LCDM", "SR_Best_0p", "SR_Best_1p", "DS_Noon_Thawing", "w0waCDM", "wCDM"]
    lnz_ref = part_b["LCDM"]["lnZ_is"]
    y = np.arange(len(order))

    ax = axes[0]
    full_dlnz = [part_b[m]["lnZ_is"] - lnz_ref for m in order]
    full_err = [part_b[m]["lnZ_is_err"] for m in order]
    comp_dlnz = [compressed_refs.get("DES_Dovekie", {}).get(m, 0.0) for m in order]
    ax.barh(y - 0.17, comp_dlnz, height=0.32, color="#78909c", alpha=0.75, label="Cycle 4: 3-Num Compressed Prior")
    ax.barh(y + 0.17, full_dlnz, height=0.32, xerr=full_err, color=[colors[m] for m in order],
            error_kw=dict(ecolor="#fff", lw=1.0, capsize=2), label="Phase 10: Exact CAMB Full-Sky (IS)")
    ax.axvline(0.0, color="#fff", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontweight="bold")
    ax.set_xlabel(r"$\Delta \ln Z$ vs. $\Lambda\mathrm{CDM}$  (> 0 favors model)")
    ax.set_title("A. DESI DR2 + CC + DES-Dovekie + CMB", fontweight="bold")
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(True, axis="x", alpha=0.35)

    # Panel B: Per-probe Delta chi2 tug-of-war vs LCDM
    ax = axes[1]
    probes = ["plik_lite", "low_tt", "low_ee", "pr4_lensing", "desi_dr2", "cosmic_chronometers", "DES_Dovekie"]
    probe_labels = ["High-ℓ CMB", "Low-ℓ TT", "Low-ℓ EE", "PR4 Lens", "DESI DR2", "32 CC", "Dovekie SN"]
    m_show = ["SR_Best_0p", "SR_Best_1p", "DS_Noon_Thawing", "w0waCDM"]
    lcdm_p = part_b["LCDM"]["chi2_parts"]
    x_p = np.arange(len(probes))
    width = 0.19
    for idx, m in enumerate(m_show):
        dvals = [part_b[m]["chi2_parts"].get(pk, 0.0) - lcdm_p.get(pk, 0.0) for pk in probes]
        ax.bar(x_p + (idx - 1.5) * width, dvals, width=width, color=colors[m], label=m)
    ax.axhline(0.0, color="#fff", lw=0.8)
    ax.set_xticks(x_p)
    ax.set_xticklabels(probe_labels, rotation=28, ha="right", fontsize=8.3)
    ax.set_ylabel(r"$\Delta \chi^2$ vs. LCDM  (negative = better fit)")
    ax.set_title("B. Exact Probe-by-Probe Tug-of-War", fontweight="bold")
    ax.legend(fontsize=7.6, loc="best")
    ax.grid(True, axis="y", alpha=0.35)

    # Panel C: Cross-survey Delta chi2 & Delta lnZ_Laplace
    ax = axes[2]
    sn_suites = ["No_SN", "PantheonPlus", "DES_Dovekie", "Union3"]
    xs = np.arange(len(sn_suites))
    wm = 0.23
    for idx, m in enumerate(["SR_Best_1p", "DS_Noon_Thawing", "w0waCDM"]):
        vals = []
        for s in sn_suites:
            if s == "DES_Dovekie":
                vals.append(part_b[m]["lnZ_laplace"] - part_b["LCDM"]["lnZ_laplace"])
            else:
                vals.append(part_b_cross[s][m]["lnZ_laplace"] - part_b_cross[s]["LCDM"]["lnZ_laplace"])
        ax.bar(xs + (idx - 1.0) * wm, vals, width=wm, color=colors[m], label=m)
    ax.axhline(0.0, color="#fff", lw=0.8, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels(["No SN", "Pantheon+", "DES-Dovekie", "Union3"], fontsize=8.8)
    ax.set_ylabel(r"$\Delta \ln Z_{\rm Laplace}$ vs. LCDM")
    ax.set_title("C. Cross-Survey Consistency (Full-Sky CAMB)", fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(True, axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    f2 = OUT_DIR / "fig2_bayesian_evidence_and_compressed_shift.png"
    fig.savefig(f2, dpi=150)
    plt.close(fig)
    saved.append(f2.name)

    # ------------------------------------------------------------------
    # FIG 3: Three Cosmic Anomalies (A_L, sum_m_nu, ISW, & S8-H0)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=150)
    fig.suptitle(
        "Three Cosmic Anomalies Under Exact Full-Sky CAMB + PR4 Lensing + DESI DR2",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    # Panel A: A_L posteriors / intervals
    ax = axes[0, 0]
    al_keys = [
        ("LCDM (CMB no-lens)", "LCDM_AL_nolens", "#ce93d8"),
        ("LCDM (+PR4+DESI+DES)", "LCDM_AL", "#64b5f6"),
        ("SR_Best_0p (+all)", "SR_Best_0p_AL", "#4dd0e1"),
        ("SR_Best_1p (+all)", "SR_Best_1p_AL", "#ff6e7f"),
        ("DS_Noon_Thawing (+all)", "DS_Noon_Thawing_AL", "#81c784"),
        ("w0waCDM (+all)", "w0waCDM_AL", "#ffb74d"),
    ]
    yy = np.arange(len(al_keys))
    for i, (lbl, k, col) in enumerate(al_keys):
        row = part_c_al[k]
        mu, sd = row["map_AL"], row["std_AL"]
        ax.errorbar(mu, i, xerr=sd, fmt="o", ms=7, lw=2.2, color=col, capsize=4)
        ax.text(mu + sd + 0.012, i, f"{mu:.3f} ± {sd:.3f} ({(mu-1)/sd:+.2f}σ)", va="center", fontsize=8.0)
    ax.axvline(1.0, color="#fff", ls="--", lw=1.1, label="GR prediction: A_L = 1.00")
    ax.set_yticks(yy)
    ax.set_yticklabels([x[0] for x in al_keys], fontsize=8.6)
    ax.set_xlim(0.88, 1.50)
    ax.set_ylim(-0.6, len(al_keys) - 0.15)
    ax.set_xlabel("Phenomenological Lensing Peak-Smoothing A_L")
    ax.set_title("A. Does Evolving Dark Energy Cure the A_L Anomaly?", fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)
    ax.grid(True, axis="x", alpha=0.35)

    # Panel B: Neutrino mass profiles
    ax = axes[0, 1]
    for m in ("LCDM_mnu", "SR_Best_1p_mnu", "DS_Noon_Thawing_mnu", "w0waCDM_mnu"):
        if m in part_c_mnu["models"]:
            pr = part_c_mnu["models"][m]["profile"]
            base_m = m.replace("_mnu", "")
            u95 = part_c_mnu["models"][m].get("mnu_95_upper_is", pr["mnu_95_upper_ev"])
            ax.plot(pr["mnu_grid"], np.exp(-0.5 * np.array(pr["dchi2_profile"])),
                    color=colors.get(base_m, "#fff"), lw=2.0, marker="o", ms=3.5,
                    label=f"{base_m} (95% < {u95:.3f} eV)")
    ax.axvline(0.059, color="#ffab40", ls="--", lw=1.3, label="Normal Ordering floor (0.059 eV)")
    ax.axvline(0.100, color="#ef5350", ls=":", lw=1.3, label="Inverted Ordering floor (0.100 eV)")
    ax.set_xlim(0.0, 0.25)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel(r"Total Neutrino Mass  $\Sigma m_\nu$  [eV]")
    ax.set_ylabel(r"Relative Profile Likelihood  $\exp(-\Delta\chi^2/2)$")
    ax.set_title("B. Neutrino Mass Squeeze vs. Oscillation Floors", fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(True, alpha=0.35)

    # Panel C: Planck PR4 ISW-Lensing C_l^{T phi}
    ax = axes[1, 0]
    isw = bundle.pr4_isw
    isw_err = np.sqrt(np.diag(isw.cov_pt))
    ax.errorbar(isw.ell_pt_eff, isw.meas_pt, yerr=isw_err, fmt="o", ms=5.5, lw=1.2,
                color="#fff", label="Planck PR4 ISW-Lensing data (A_ISW~1.04±0.25)")
    ax.axhline(0.0, color="#ef5350", ls=":", lw=1.0, label="Zero ISW (no Dark Energy)")
    ax.axhline(1.0, color="#90a4ae", ls="--", lw=0.9, label="FFP10 LCDM baseline = 1.00")
    for m in ("LCDM", "w0waCDM", "SR_Best_1p", "DS_Noon_Thawing"):
        sp = part_b[m]["map_spectra"]
        _, r_pt = isw.predict_ratios(sp["Dl_tt"], sp["Dl_pt"])
        ax.plot(isw.ell_pt_eff, r_pt, color=colors[m], lw=1.7, alpha=0.9,
                label=f"{m} (χ²_mTT={part_b[m]['isw_chi2_mtt_diag']:.2f})")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 2.5)
    ax.set_xlabel("Effective Multipole ℓ")
    ax.set_ylabel(r"$C_\ell^{T\phi}$ / FFP10 $\Lambda$CDM")
    ax.set_title("C. Direct Dark-Energy Late-ISW Signature (PR4 T×φ)", fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    ax.grid(True, alpha=0.35)

    # Panel D: S8 vs H0 Tension Map
    ax = axes[1, 1]
    ax.axvspan(73.04 - 1.04, 73.04 + 1.04, color="#ef5350", alpha=0.14, label="SH0ES H₀ = 73.04±1.04")
    ax.axhspan(0.776 - 0.017, 0.776 + 0.017, color="#81c784", alpha=0.12, label="DES Y3 Weak Lensing S₈ = 0.776±0.017")
    ax.axhspan(0.825 - 0.014, 0.825 + 0.014, color="#4fc3f7", alpha=0.11, label="APS 2025 CMB Lensing S₈_CMBL ≈ 0.825±0.014")
    for m in ("LCDM", "wCDM", "w0waCDM", "SR_Best_0p", "SR_Best_1p", "DS_Noon_Thawing"):
        post = part_b[m]["posterior"]
        ax.errorbar(post["H0"]["mean"], post["S8"]["mean"],
                    xerr=post["H0"]["std"], yerr=post["S8"]["std"],
                    fmt="o", ms=7.2, lw=1.6, color=colors[m], label=m)
    # Mark exact 2-fluid coupled S8 for DS_Noon_Thawing!
    ds_h0 = part_b["DS_Noon_Thawing"]["map_derived"]["H0"]
    ds_s8c = part_b["DS_Noon_Thawing"]["map_derived"]["S8_coupled"]
    ax.scatter([ds_h0], [ds_s8c], marker="*", s=160, color="#c8e6c9", edgecolor="#2e7d32", zorder=10,
               label=f"DS_Noon 2-fluid S₈={ds_s8c:.3f} (vs PPF {part_b['DS_Noon_Thawing']['map_derived']['S8']:.3f})")
    ax.set_xlim(65.8, 74.8)
    ax.set_ylim(0.74, 0.86)
    ax.set_xlabel(r"$H_0$  [km/s/Mpc]")
    ax.set_ylabel(r"$S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$")
    ax.set_title("D. Dual Cosmic Tensions: H₀ & S₈ (Full-Sky CAMB)", fontweight="bold")
    ax.legend(fontsize=7.2, loc="lower right", ncol=1)
    ax.grid(True, alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    f3 = OUT_DIR / "fig3_three_anomalies_AL_mnu_isw_S8.png"
    fig.savefig(f3, dpi=150)
    plt.close(fig)
    saved.append(f3.name)

    # ------------------------------------------------------------------
    # FIG 4: 5-Pronged Adversarial Red-Team Skeptic Battery
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=150)
    fig.suptitle(
        "Adversarial Red-Team Battery: Internal Splits, ℓ-Band Jackknifes, c_s² & High-Acc Audit",
        fontsize=13.2, fontweight="bold", y=0.98,
    )

    # Panel A: Internal Planck splits (TT vs TE vs EE vs TEEE vs TTTEEE)
    ax = axes[0, 0]
    splits = list(part_d["internal_splits"].keys())
    xs = np.arange(len(splits))
    al_vals = [part_d["internal_splits"][s]["LCDM_AL"]["map_AL"] for s in splits]
    al_errs = [part_d["internal_splits"][s]["LCDM_AL"]["std_AL"] for s in splits]
    ax.errorbar(xs, al_vals, yerr=al_errs, fmt="o", ms=7.5, lw=2.0, color="#ce93d8", capsize=4, label="A_L (LCDM_AL)")
    ax.axhline(1.0, color="#fff", ls="--", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(splits, fontweight="bold")
    ax.set_ylabel("Fitted Lensing Smoothing A_L")
    ax.set_title("A. Planck Internal Consistency (TT vs. TE vs. EE)", fontweight="bold")
    ax.grid(True, alpha=0.35)
    # Add SR_Best_1p dchi2 on twin axis
    ax2 = ax.twinx()
    sr_dc = [part_d["internal_splits"][s]["SR_Best_1p"]["chi2_min"] - part_d["internal_splits"][s]["LCDM"]["chi2_min"] for s in splits]
    ax2.bar(xs + 0.22, sr_dc, width=0.22, color="#ff6e7f", alpha=0.45, label="Δχ²(SR1 - LCDM)")
    ax2.axhline(0.0, color="#ff6e7f", ls=":", lw=0.8)
    ax2.set_ylabel("Δχ² (SR_Best_1p - LCDM)", color="#ff6e7f")
    ax2.tick_params(axis="y", colors="#ff6e7f")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="lower left")

    # Panel B: Multipole-band jackknife
    ax = axes[0, 1]
    jks = list(part_d["ell_jackknife"].keys())
    xj = np.arange(len(jks))
    al_j = [part_d["ell_jackknife"][k]["LCDM_AL"]["map_AL"] for k in jks]
    ae_j = [part_d["ell_jackknife"][k]["LCDM_AL"]["std_AL"] for k in jks]
    ax.errorbar(xj, al_j, yerr=ae_j, fmt="s", ms=6.8, lw=1.8, color="#4dd0e1", capsize=4, label="A_L in LCDM_AL")
    ax.axhline(1.0, color="#fff", ls="--", lw=1.0)
    ax.set_xticks(xj)
    ax.set_xticklabels(jks, rotation=18, ha="right", fontsize=8.4)
    ax.set_ylabel("Fitted A_L")
    ax.set_title("B. Multipole-Band Jackknife (Which ℓ Drives A_L?)", fontweight="bold")
    ax.legend(fontsize=8.0, loc="best")
    ax.grid(True, alpha=0.35)

    # Panel C: Sound speed c_s^2 perturbation audit (apples-to-apples DarkEnergyFluid w=-0.85)
    ax = axes[1, 0]
    cs_rows = [r for r in part_d["cs2_audit"] if r.get("mode") == "Fluid_w-0.85"] or part_d["cs2_audit"]
    cs_labels = [f"c_s²={r['cs2']:.0e}" for r in cs_rows]
    xc = np.arange(len(cs_rows))
    ax.bar(xc - 0.18, [r["chi2"] - cs_rows[0]["chi2"] for r in cs_rows], width=0.34, color="#ffb74d", label="Δχ²_plik vs c_s²=1.0")
    ax.bar(xc + 0.18, [r["D2_TT"] - cs_rows[0]["D2_TT"] for r in cs_rows], width=0.34, color="#64b5f6", label="ΔD₂^TT [μK²]")
    ax.axhline(0.0, color="#fff", lw=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(cs_labels)
    ax.set_ylabel("Shift Relative to Canonical c_s² = 1")
    ax.set_title("C. DE Sound-Speed Sensitivity (Fluid w=-0.85; PPF locks c_s²=1)", fontweight="bold")
    ax.legend(fontsize=8.0)
    ax.grid(True, axis="y", alpha=0.35)

    # Panel D: Laplace vs Exact Student-t IS ln Z Convergence + High-Acc Audit
    ax = axes[1, 1]
    mods = ["LCDM", "wCDM", "w0waCDM", "SR_Best_0p", "SR_Best_1p", "DS_Noon_Thawing"]
    lap_d = [part_b[m]["lnZ_laplace"] - part_b["LCDM"]["lnZ_laplace"] for m in mods]
    is_d = [part_b[m]["lnZ_is"] - part_b["LCDM"]["lnZ_is"] for m in mods]
    is_e = [part_b[m]["lnZ_is_err"] for m in mods]
    ax.errorbar(lap_d, is_d, yerr=is_e, fmt="o", ms=7.5, lw=1.6, color="#81c784", capsize=3)
    for m, xd, yd in zip(mods, lap_d, is_d):
        ax.annotate(m, (xd, yd), xytext=(4, 4), textcoords="offset points", fontsize=7.6)
    mn_v = min(min(lap_d), min(is_d)) - 0.5
    mx_v = max(max(lap_d), max(is_d)) + 0.5
    ax.plot([mn_v, mx_v], [mn_v, mx_v], ls="--", color="#fff", lw=0.9, label="Exact 1:1 agreement")
    ha = part_d["high_acc_check"]
    ax.text(
        0.04, 0.94,
        f"High-Acc CAMB (l=3000, lp=3):\n"
        f"  LCDM Δχ² = {ha['LCDM_dchi2']:+.3f}\n"
        f"  SR1  Δχ² = {ha['SR1_dchi2']:+.3f}\n"
        f"  max ΔD_TT = {ha['LCDM_max_dtt']:.2f} μK²",
        transform=ax.transAxes, va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0b1020", edgecolor="#39486b"),
    )
    ax.set_xlabel(r"Laplace $\Delta \ln Z$")
    ax.set_ylabel(r"Exact CAMB Student-$t$ IS $\Delta \ln Z$")
    ax.set_title("D. Inference & Boltzmann Convergence Audit", fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(True, alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    f4 = OUT_DIR / "fig4_redteam_splits_jackknife_and_cs2.png"
    fig.savefig(f4, dpi=150)
    plt.close(fig)
    saved.append(f4.name)

    return saved


def _build_toy_payload(bundle, part_b: dict[str, Any], part_c_al: dict[str, Any], part_c_mnu: dict[str, Any]) -> dict[str, Any]:
    """Export compact real Planck data + exact CAMB response derivatives for interactive HTML toy."""
    bd = _extract_binned_dl(bundle.plik)
    # Downsample ell grid to ~160 smart points (dense at low-l and peaks) for crisp fast browser drawing
    ell_toy = np.unique(np.concatenate([
        np.arange(2, 30, 1),
        np.arange(30, 100, 5),
        np.arange(100, 2501, 20),
    ])).astype(int)

    # Compute exact CAMB linear response templates around LCDM MAP for live slider physics!
    th_base = np.array(part_b["LCDM"]["theta_map"], dtype=float)
    r0 = evaluate_camb_model("LCDM", th_base)
    r_al = evaluate_camb_model("LCDM_AL", np.append(th_base, 1.20))
    r_mnu = evaluate_camb_model("LCDM_mnu", np.append(th_base, 0.25))
    th_h = th_base.copy(); th_h[2] += 3.0
    r_h0 = evaluate_camb_model("LCDM", th_h)

    def _pack_spec(r):
        return {
            "tt": np.round(r["Dl_tt"][ell_toy], 2).tolist(),
            "te": np.round(r["Dl_te"][ell_toy], 2).tolist(),
            "ee": np.round(r["Dl_ee"][ell_toy], 2).tolist(),
            "pp": np.round((r["Dl_pp"][np.clip(ell_toy, 0, 2500)]) * 1e7, 4).tolist(),
        }

    # Subsample binned plik data cleanly for readable plot + exact chi2 proxy
    r3_tt = np.loadtxt(ROOT_DIR / "data" / "planck_r3" / "COM_PowerSpect_CMB-TT-full_R3.01.txt")
    low_m = r3_tt[:, 0] <= 29
    return {
        "ell": ell_toy.tolist(),
        "data": {
            "low_tt": {
                "l": r3_tt[low_m, 0].astype(int).tolist(),
                "d": np.round(r3_tt[low_m, 1], 1).tolist(),
                "em": np.round(r3_tt[low_m, 2], 1).tolist(),
                "ep": np.round(r3_tt[low_m, 3], 1).tolist(),
            },
            "tt": {
                "l": np.round(bd["l_tt"], 1).tolist(),
                "d": np.round(bd["dl_tt"], 1).tolist(),
                "s": np.round(bd["sig_tt"], 1).tolist(),
            },
            "te": {
                "l": np.round(bd["l_te"], 1).tolist(),
                "d": np.round(bd["dl_te"], 1).tolist(),
                "s": np.round(bd["sig_te"], 1).tolist(),
            },
            "ee": {
                "l": np.round(bd["l_ee"], 1).tolist(),
                "d": np.round(bd["dl_ee"], 1).tolist(),
                "s": np.round(bd["sig_ee"], 1).tolist(),
            },
            "pp": {
                "l": np.round(bundle.pr4_lens.L_av, 1).tolist(),
                "d": np.round(bundle.pr4_lens.data_pp * 1e7, 4).tolist(),
                "s": np.round(bundle.pr4_lens.err_pp * 1e7, 4).tolist(),
            },
        },
        "models": {
            m: {
                "chi2_total": round(float(part_b[m]["chi2_min"]), 2),
                "chi2_plik": round(float(part_b[m]["chi2_parts"]["plik_lite"]), 2),
                "chi2_pp": round(float(part_b[m]["chi2_parts"]["pr4_lensing"]), 2),
                "chi2_desi": round(float(part_b[m]["chi2_parts"]["desi_dr2"]), 2),
                "chi2_sn": round(float(part_b[m]["chi2_parts"]["DES_Dovekie"]), 2),
                "dlnZ": round(float(part_b[m]["lnZ_is"] - part_b["LCDM"]["lnZ_is"]), 3),
                "H0": round(float(part_b[m]["map_derived"]["H0"]), 2),
                "S8": round(float(part_b[m]["map_derived"]["S8"]), 4),
                "S8c": round(float(part_b[m]["map_derived"]["S8_coupled"]), 4),
                "D2": round(float(part_b[m]["map_derived"]["D2_TT"]), 1),
                "A_lens": round(float(part_b[m]["map_derived"]["A_lens_pr4"]), 3),
                "A_isw": round(float(part_b[m]["map_derived"]["A_isw_pr4"]), 3),
                "spec": _pack_spec(part_b[m]["map_spectra"]),
            }
            for m in ("LCDM", "wCDM", "w0waCDM", "SR_Best_0p", "SR_Best_1p", "DS_Noon_Thawing")
        },
        "base_lcdm_params": {k: round(float(v), 5) for k, v in zip(get_model_spec("LCDM")["names"], th_base)},
        "derivatives": {
            "dAL_020": _pack_spec({k: r_al[k] - r0[k] for k in ("Dl_tt", "Dl_te", "Dl_ee", "Dl_pp")}),
            "dMnu_019": _pack_spec({k: r_mnu[k] - r0[k] for k in ("Dl_tt", "Dl_te", "Dl_ee", "Dl_pp")}),
            "dH0_3": _pack_spec({k: r_h0[k] - r0[k] for k in ("Dl_tt", "Dl_te", "Dl_ee", "Dl_pp")}),
        },
        "anomalies": {
            "AL_nolens": [round(part_c_al["LCDM_AL_nolens"]["map_AL"], 3), round(part_c_al["LCDM_AL_nolens"]["std_AL"], 3)],
            "AL_full": [round(part_c_al["LCDM_AL"]["map_AL"], 3), round(part_c_al["LCDM_AL"]["std_AL"], 3)],
            "mnu95_lcdm": round(float(part_c_mnu["models"]["LCDM_mnu"].get("mnu_95_upper_is", part_c_mnu["models"]["LCDM_mnu"]["profile"]["mnu_95_upper_ev"])), 3),
            "mnu95_sr1": round(float(part_c_mnu["models"]["SR_Best_1p_mnu"].get("mnu_95_upper_is", part_c_mnu["models"]["SR_Best_1p_mnu"]["profile"]["mnu_95_upper_ev"])), 3),
            "mnu95_w0wa": round(float(part_c_mnu["models"]["w0waCDM_mnu"].get("mnu_95_upper_is", part_c_mnu["models"]["w0waCDM_mnu"]["profile"]["mnu_95_upper_ev"])), 3),
        },
    }


CACHE_DIR = OUT_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _load_json_if(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.load(open(path, encoding="utf-8"))
    return {}


def _save_spectra_npz(key: str, sp: dict[str, np.ndarray]) -> None:
    np.savez_compressed(CACHE_DIR / f"{key}.npz", **{k: np.asarray(v, dtype=float) for k, v in sp.items()})


def _load_spectra_npz(key: str) -> dict[str, np.ndarray] | None:
    p = CACHE_DIR / f"{key}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast smoke test")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-is-main", type=int, default=48)
    ap.add_argument("--n-is-mnu", type=int, default=48)
    ap.add_argument("--gn-iters", type=int, default=3)
    ap.add_argument(
        "--stage",
        default="all",
        choices=["all", "part_b", "part_b2", "part_c1", "part_c2", "part_d", "finalize"],
    )
    args = ap.parse_args()

    t_start = time.time()
    n_is_main = 28 if args.quick else args.n_is_main
    n_is_mnu = 28 if args.quick else args.n_is_mnu
    gn_iters = 2 if args.quick else args.gn_iters
    stage = args.stage
    print(f"=== EXP 16 (Phase 10) [stage={stage}]: workers={args.workers}, n_is={n_is_main}/{n_is_mnu}, gn={gn_iters} ===", flush=True)

    bundle = load_full_sky_bundle(ROOT_DIR)
    compressed_refs = _load_exp05_compressed_refs()
    core_models = ["LCDM", "wCDM", "w0waCDM", "SR_Best_0p", "SR_Best_1p", "DS_Noon_Thawing"]

    # PART A: Exact Likelihood Calibration & PPF Verification
    ref_ttteee = PlanckPlikLite2018(ROOT_DIR, spectra="TTTEEE").verify_reference()
    ref_tt = PlanckPlikLite2018(ROOT_DIR, spectra="TT").verify_reference()
    a_ffp, ae_ffp = bundle.pr4_lens.fit_amplitude(
        bundle.pr4_lens.fid_pp, bundle.pr4_lens.fid_tt, bundle.pr4_lens.fid_ee, bundle.pr4_lens.fid_te
    )
    ai_ffp, aie_ffp = bundle.pr4_isw.fit_a_isw(bundle.pr4_lens.fid_tt, bundle.pr4_lens.fid_pt)
    part_a = {
        "plik_lite_TTTEEE_ref": ref_ttteee,
        "plik_lite_TT_ref": ref_tt,
        "pr4_lensing_ffp10": {"A_lens": a_ffp, "A_err": ae_ffp, "chi2": bundle.pr4_lens.chi2(
            bundle.pr4_lens.fid_pp, bundle.pr4_lens.fid_tt, bundle.pr4_lens.fid_ee, bundle.pr4_lens.fid_te)},
        "pr4_isw_ffp10": {"A_isw": ai_ffp, "A_err": aie_ffp, "chi2_mtt": bundle.pr4_isw.chi2_mtt(
            bundle.pr4_lens.fid_tt, bundle.pr4_lens.fid_pt)},
    }
    print(f"  [Part A] plik_lite TTTEEE diff={ref_ttteee['diff']:.2e}, TT diff={ref_tt['diff']:.2e}, PR4 A={a_ffp:.4f}±{ae_ffp:.4f}, ISW={ai_ffp:.4f}±{aie_ffp:.4f}", flush=True)

    # Load existing checkpoints
    part_b: dict[str, Any] = _load_json_if(OUT_DIR / "checkpoint_part_b.json")
    part_b_cross: dict[str, Any] = _load_json_if(OUT_DIR / "checkpoint_part_b_cross.json")
    part_c_al: dict[str, Any] = _load_json_if(OUT_DIR / "checkpoint_part_c_al.json")
    part_c_mnu: dict[str, Any] = _load_json_if(OUT_DIR / "checkpoint_part_c_mnu.json")
    part_c_rsd: dict[str, Any] = _load_json_if(OUT_DIR / "checkpoint_part_c_rsd.json")
    part_d: dict[str, Any] = _load_json_if(OUT_DIR / "checkpoint_part_d.json")

    # ------------------------------------------------------------------
    # PART B: Primary 6-Model Full-Sky Exact CAMB Bayesian Arena
    # ------------------------------------------------------------------
    if stage in ("all", "part_b"):
        print("\n--- PART B: Primary 6-Model Arena ---", flush=True)
        for i, m in enumerate(core_models):
            if m in part_b:
                print(f"  [{m}] Loaded from checkpoint (chi2={part_b[m]['chi2_min']:.2f}, lnZ_IS={part_b[m]['lnZ_is']:.2f})", flush=True)
                continue
            like = FullSkyJointLikelihood(m, bundle, sn_name="DES_Dovekie", use_rsd=False)
            res = run_full_cmb_inference(
                like, n_workers=args.workers, max_gn_iters=gn_iters, n_is=n_is_main,
                seed=20261220 + i, do_is=True, verbose=True,
            )
            _save_spectra_npz(f"part_b_{m}", res["map_spectra"])
            part_b[m] = _strip_spectra(res)
            _save_json(OUT_DIR / "checkpoint_part_b.json", part_b)

    # ------------------------------------------------------------------
    # PART B2: Cross-Survey Consistency (No SN, Pantheon+, Union3)
    # ------------------------------------------------------------------
    if stage in ("all", "part_b2"):
        print("\n--- PART B2: Cross-Survey Consistency ---", flush=True)
        for sname, sarg in [("No_SN", None), ("PantheonPlus", "PantheonPlus"), ("Union3", "Union3")]:
            part_b_cross.setdefault(sname, {})
            for m in ("LCDM", "w0waCDM", "SR_Best_1p", "DS_Noon_Thawing"):
                if m in part_b_cross[sname]:
                    print(f"  [{sname:12s} | {m:16s}] Loaded from checkpoint", flush=True)
                    continue
                like = FullSkyJointLikelihood(m, bundle, sn_name=sarg, use_rsd=False)
                x0_w = np.array(part_b[m]["theta_map"], dtype=float)
                res = run_full_cmb_inference(
                    like, n_workers=args.workers, max_gn_iters=1,
                    n_is=0, x0_override=x0_w, do_is=False, verbose=False,
                )
                part_b_cross[sname][m] = _strip_spectra(res)
                print(
                    f"  [{sname:12s} | {m:16s}] chi2={res['chi2_min']:.2f} "
                    f"dLap={res['lnZ_laplace'] - part_b_cross[sname]['LCDM']['lnZ_laplace']:+.3f} "
                    f"H0={res['map_derived']['H0']:.2f} S8={res['map_derived']['S8']:.4f}",
                    flush=True,
                )
                _save_json(OUT_DIR / "checkpoint_part_b_cross.json", part_b_cross)

    # ------------------------------------------------------------------
    # PART C1: A_L Lensing-Smoothing Anomaly
    # ------------------------------------------------------------------
    if stage in ("all", "part_c1"):
        print("\n--- PART C1: A_L Lensing-Smoothing Anomaly ---", flush=True)
        al_specs = [
            ("LCDM_AL_nolens", "LCDM_AL", dict(use_pr4_lensing=False, use_desi=False, use_cc=False, sn_name=None)),
            ("LCDM_AL", "LCDM_AL", dict(sn_name="DES_Dovekie")),
            ("SR_Best_0p_AL", "SR_Best_0p_AL", dict(sn_name="DES_Dovekie")),
            ("SR_Best_1p_AL", "SR_Best_1p_AL", dict(sn_name="DES_Dovekie")),
            ("DS_Noon_Thawing_AL", "DS_Noon_Thawing_AL", dict(sn_name="DES_Dovekie")),
            ("w0waCDM_AL", "w0waCDM_AL", dict(sn_name="DES_Dovekie")),
        ]
        for key, mname, kw in al_specs:
            if key in part_c_al:
                print(f"  [{key:20s}] Loaded from checkpoint", flush=True)
                continue
            base = mname.replace("_AL", "")
            x0_w = np.append(np.array(part_b[base]["theta_map"], dtype=float), 1.07 if kw.get("sn_name") else 1.15)
            like = FullSkyJointLikelihood(mname, bundle, **kw)
            res = run_full_cmb_inference(
                like, n_workers=args.workers, max_gn_iters=2 if (key == "LCDM_AL_nolens" and not args.quick) else 1,
                n_is=0, x0_override=x0_w, do_is=False, verbose=False,
            )
            idx_al = like.param_names.index("A_L")
            res["map_AL"] = float(res["theta_map"][idx_al])
            res["std_AL"] = float(res["std_laplace"][idx_al])
            res["dchi2_vs_AL1"] = float(
                res["chi2_min"] - (part_b[base]["chi2_min"] if key != "LCDM_AL_nolens" else res["chi2_min"])
            )
            _save_spectra_npz(f"al_{key}", res["map_spectra"])
            part_c_al[key] = _strip_spectra(res)
            print(
                f"  [{key:20s}] A_L={res['map_AL']:.3f} ± {res['std_AL']:.3f} "
                f"({(res['map_AL']-1.0)/res['std_AL']:+.2f}σ) chi2={res['chi2_min']:.2f}",
                flush=True,
            )
            _save_json(OUT_DIR / "checkpoint_part_c_al.json", part_c_al)

    # ------------------------------------------------------------------
    # PART C2: Neutrino Mass Squeeze & C3: RSD + ISW
    # ------------------------------------------------------------------
    if stage in ("all", "part_c2"):
        print("\n--- PART C2: Neutrino Mass Squeeze (sum_m_nu vs 0.059 eV NO Floor) ---", flush=True)
        part_c_mnu.setdefault("models", {})
        if "mnu_demo_dlpp" not in part_c_mnu:
            th_demo = np.append(np.array(part_b["LCDM"]["theta_map"], dtype=float), 0.24)
            demo_out = evaluate_camb_model("LCDM_mnu", th_demo)
            if demo_out is not None:
                part_c_mnu["mnu_demo_dlpp"] = demo_out["Dl_pp"].tolist()

        for idx, m in enumerate(["LCDM_mnu", "SR_Best_1p_mnu", "DS_Noon_Thawing_mnu", "w0waCDM_mnu"]):
            if m in part_c_mnu["models"]:
                print(f"  [{m:20s}] Loaded from checkpoint", flush=True)
                continue
            base = m.replace("_mnu", "")
            x0_w = np.append(np.array(part_b[base]["theta_map"], dtype=float), 0.04 if base == "LCDM" else 0.09)
            like = FullSkyJointLikelihood(m, bundle, sn_name="DES_Dovekie", use_rsd=False)
            res = run_full_cmb_inference(
                like, n_workers=args.workers, max_gn_iters=2 if not args.quick else 1,
                n_is=n_is_mnu, seed=20261290 + idx, x0_override=x0_w, do_is=True, verbose=True,
            )
            prof = _compute_mnu_upper_limit_from_profile(like, res, np.array(res["theta_map"], dtype=float), n_grid=7)
            mnu_post = res["posterior"]["mnu"]
            row = _strip_spectra(res)
            row["profile"] = prof
            row["mnu_95_upper_is"] = float(mnu_post["q95"])
            row["mnu_median_is"] = float(mnu_post["q50"])
            part_c_mnu["models"][m] = row
            print(
                f"  [{m:20s}] IS median={mnu_post['q50']:.3f} eV, 95%<{mnu_post['q95']:.3f} eV "
                f"| Profile 95%<{prof['mnu_95_upper_ev']:.3f} eV (P>NO={prof['p_above_no_0059']:.2%})",
                flush=True,
            )
            _save_json(OUT_DIR / "checkpoint_part_c_mnu.json", part_c_mnu)

        print("\n--- PART C3: 24-Point RSD f*sigma8 & ISW-Lensing Evaluation at MAP ---", flush=True)
        for m in core_models:
            like_rsd = FullSkyJointLikelihood(m, bundle, sn_name="DES_Dovekie", use_rsd=True, use_pr4_isw=True)
            ev = like_rsd.evaluate(np.array(part_b[m]["theta_map"], dtype=float), compute_ds_coupled=True, include_diagnostics=True)
            part_c_rsd[m] = {
                "chi2_rsd_24": float(ev["parts"]["rsd_24"]),
                "chi2_isw_mtt": float(ev["parts"]["pr4_isw"]),
                "A_isw_pr4": float(ev["A_isw_pr4"]),
                "A_isw_err": float(ev["A_isw_pr4_err"]),
                "S8_ppf": float(ev["S8"]),
                "S8_coupled": float(ev["S8_coupled"]),
                "S8_cmbl": float(ev["S8_cmbl"]),
                "chi2_total_all8": float(ev["chi2"]),
            }
            print(
                f"  [{m:16s}] RSD_24={ev['parts']['rsd_24']:.2f} ISW_mTT={ev['parts']['pr4_isw']:.2f} "
                f"(A_ISW={ev['A_isw_pr4']:.3f}) S8_ppf={ev['S8']:.4f} S8_coupled={ev['S8_coupled']:.4f}",
                flush=True,
            )
        _save_json(OUT_DIR / "checkpoint_part_c_rsd.json", part_c_rsd)

    # ------------------------------------------------------------------
    # PART D: 5-Pronged Adversarial Red-Team Skeptic Battery
    # ------------------------------------------------------------------
    if stage in ("all", "part_d"):
        print("\n--- PART D: 5-Pronged Adversarial Red-Team Battery ---", flush=True)
        part_d.setdefault("internal_splits", {})
        part_d.setdefault("ell_jackknife", {})
        part_d.setdefault("cs2_audit", [])
        part_d.setdefault("high_acc_check", {})

        for sp_name in ("TT", "TE", "EE", "TEEE", "TTTEEE"):
            if sp_name in part_d["internal_splits"] and len(part_d["internal_splits"][sp_name]) == 3:
                print(f"  [Split {sp_name:6s}] Loaded from checkpoint", flush=True)
                continue
            plik_s = PlanckPlikLite2018(ROOT_DIR, spectra=sp_name)
            part_d["internal_splits"][sp_name] = {}
            for m in ("LCDM", "LCDM_AL", "SR_Best_1p"):
                x0_w = (
                    np.append(np.array(part_b["LCDM"]["theta_map"], dtype=float), 1.08)
                    if m == "LCDM_AL"
                    else np.array(part_b[m]["theta_map"], dtype=float)
                )
                like_s = FullSkyJointLikelihood(
                    m, bundle, plik_override=plik_s,
                    use_low_tt=(sp_name in ("TT", "TTTEEE")),
                    use_low_ee=True,
                    use_pr4_lensing=False,
                    use_desi=True,
                    use_cc=True,
                    sn_name="DES_Dovekie",
                )
                r = run_full_cmb_inference(
                    like_s, n_workers=args.workers, max_gn_iters=1,
                    n_is=0, x0_override=x0_w, do_is=False, verbose=False,
                )
                d_row = {"chi2_min": r["chi2_min"], "H0": r["map_derived"]["H0"], "S8": r["map_derived"]["S8"]}
                if m == "LCDM_AL":
                    i_al = like_s.param_names.index("A_L")
                    d_row["map_AL"] = float(r["theta_map"][i_al])
                    d_row["std_AL"] = float(r["std_laplace"][i_al])
                part_d["internal_splits"][sp_name][m] = d_row
            al_s = part_d["internal_splits"][sp_name]["LCDM_AL"]
            dc_sr = part_d["internal_splits"][sp_name]["SR_Best_1p"]["chi2_min"] - part_d["internal_splits"][sp_name]["LCDM"]["chi2_min"]
            print(f"  [Split {sp_name:6s}] A_L={al_s['map_AL']:.3f}±{al_s['std_AL']:.3f}  Δχ²(SR1-LCDM)={dc_sr:+.2f}", flush=True)
            _save_json(OUT_DIR / "checkpoint_part_d.json", part_d)

        jk_configs = [
            ("Full", dict(lmin_cut=None, lmax_cut=None, use_low_tt=True, use_pr4_lensing=True)),
            ("No_LowTT", dict(lmin_cut=None, lmax_cut=None, use_low_tt=False, use_pr4_lensing=True)),
            ("l>=800", dict(lmin_cut=800, lmax_cut=None, use_low_tt=False, use_pr4_lensing=False)),
            ("l<=1000", dict(lmin_cut=None, lmax_cut=1000, use_low_tt=True, use_pr4_lensing=False)),
            ("l<=1500", dict(lmin_cut=None, lmax_cut=1500, use_low_tt=True, use_pr4_lensing=False)),
        ]
        for jk_name, cfg in jk_configs:
            if jk_name in part_d["ell_jackknife"]:
                print(f"  [JK {jk_name:9s}] Loaded from checkpoint", flush=True)
                continue
            plik_j = PlanckPlikLite2018(ROOT_DIR, spectra="TTTEEE", lmin_cut=cfg["lmin_cut"], lmax_cut=cfg["lmax_cut"])
            like_j = FullSkyJointLikelihood(
                "LCDM_AL", bundle, plik_override=plik_j,
                use_low_tt=cfg["use_low_tt"], use_low_ee=True,
                use_pr4_lensing=cfg["use_pr4_lensing"], use_desi=True, use_cc=True, sn_name="DES_Dovekie",
            )
            x0_w = np.append(np.array(part_b["LCDM"]["theta_map"], dtype=float), 1.07)
            r = run_full_cmb_inference(
                like_j, n_workers=args.workers, max_gn_iters=1,
                n_is=0, x0_override=x0_w, do_is=False, verbose=False,
            )
            i_al = like_j.param_names.index("A_L")
            part_d["ell_jackknife"][jk_name] = {
                "LCDM_AL": {
                    "chi2_min": r["chi2_min"],
                    "map_AL": float(r["theta_map"][i_al]),
                    "std_AL": float(r["std_laplace"][i_al]),
                }
            }
            print(f"  [JK {jk_name:9s}] A_L={r['theta_map'][i_al]:.3f}±{r['std_laplace'][i_al]:.3f}", flush=True)
            _save_json(OUT_DIR / "checkpoint_part_d.json", part_d)

        if not part_d["cs2_audit"]:
            # DarkEnergyPPF enforces c_s^2 = 1 across phantom crossings; quantify c_s^2 sensitivity
            # with CAMB DarkEnergyFluid at w0 = -0.85 (matching SR_Best_1p's z=0 equation of state)
            import camb
            from camb.dark_energy import DarkEnergyFluid

            th_s1 = np.array(part_b["SR_Best_1p"]["theta_map"], dtype=float)
            lk_s1 = FullSkyJointLikelihood("SR_Best_1p", bundle, sn_name="DES_Dovekie", cs2_de=1.0)
            ec_ppf = lk_s1.evaluate(th_s1, include_diagnostics=True)
            part_d["cs2_audit"].append({
                "cs2": 1.0,
                "mode": "SR1_PPF",
                "chi2": float(ec_ppf["chi2"]),
                "D2_TT": float(ec_ppf["D2_TT"]),
                "isw_mtt": float(ec_ppf["isw_chi2_mtt_diag"]),
                "A_isw": float(ec_ppf["A_isw_pr4"]),
                "S8": float(ec_ppf["S8"]),
            })
            print(f"  [SR1 PPF c_s²=1e+00] chi2={ec_ppf['chi2']:.3f} D2={ec_ppf['D2_TT']:.2f} A_isw={ec_ppf['A_isw_pr4']:.3f}", flush=True)
            for cs2 in (1.0, 1e-2, 1e-4):
                p_f = camb.set_params(
                    H0=float(th_s1[2]), ombh2=float(th_s1[0]), omch2=float(th_s1[1]),
                    mnu=0.06, tau=float(th_s1[5]), As=1e-10 * float(np.exp(th_s1[3])),
                    ns=float(th_s1[4]), lmax=2550, lens_potential_accuracy=1, WantTransfer=True,
                )
                p_f.DoLensing = True
                def_fl = DarkEnergyFluid()
                def_fl.set_params(w=-0.85, wa=0.0, cs2=cs2)
                p_f.DarkEnergy = def_fl
                rf = camb.get_results(p_f)
                cmbf = rf.get_cmb_power_spectra(p_f, CMB_unit="muK")["total"][:2509]
                lpf = rf.get_lens_potential_cls(lmax=2500, CMB_unit="muK")
                c_isw_f = float(bundle.pr4_isw.chi2_mtt(cmbf[:, 0], lpf[:, 1]))
                a_isw_f, _ = bundle.pr4_isw.fit_a_isw(cmbf[:, 0], lpf[:, 1])
                c_plik_f = float(bundle.plik.chi2(cmbf[:, 0], cmbf[:, 3], cmbf[:, 1], ellmin=0))
                s8_f = float(rf.get_sigma8_0() * np.sqrt(((th_s1[0] + th_s1[1] + 0.06 / 93.14) / ((th_s1[2] / 100.0) ** 2)) / 0.3))
                part_d["cs2_audit"].append({
                    "cs2": cs2,
                    "mode": "Fluid_w-0.85",
                    "chi2": float(c_plik_f),
                    "D2_TT": float(cmbf[2, 0]),
                    "isw_mtt": c_isw_f,
                    "A_isw": float(a_isw_f),
                    "S8": s8_f,
                })
                print(f"  [Fluid w=-0.85 c_s²={cs2:.0e}] plik={c_plik_f:.3f} D2={cmbf[2,0]:.2f} A_isw={a_isw_f:.3f} S8={s8_f:.4f}", flush=True)

        if not part_d["high_acc_check"]:
            lk_l_std = FullSkyJointLikelihood("LCDM", bundle, sn_name="DES_Dovekie")
            lk_l_hi = FullSkyJointLikelihood("LCDM", bundle, sn_name="DES_Dovekie", high_accuracy=True)
            th_l = np.array(part_b["LCDM"]["theta_map"], dtype=float)
            el_s = lk_l_std.evaluate(th_l, include_diagnostics=True)
            el_h = lk_l_hi.evaluate(th_l, include_diagnostics=True)
            lk_s_hi = FullSkyJointLikelihood("SR_Best_1p", bundle, sn_name="DES_Dovekie", high_accuracy=True)
            th_s = np.array(part_b["SR_Best_1p"]["theta_map"], dtype=float)
            es_h = lk_s_hi.evaluate(th_s, include_diagnostics=True)
            part_d["high_acc_check"] = {
                "LCDM_std_chi2": float(el_s["chi2"]),
                "LCDM_hi_chi2": float(el_h["chi2"]),
                "LCDM_dchi2": float(el_h["chi2"] - el_s["chi2"]),
                "LCDM_max_dtt": float(np.max(np.abs(el_h["Dl_tt"][2:] - el_s["Dl_tt"][2:]))),
                "LCDM_dsig8": float(el_h["sigma8"] - el_s["sigma8"]),
                "SR1_std_chi2": float(part_b["SR_Best_1p"]["chi2_min"]),
                "SR1_hi_chi2": float(es_h["chi2"]),
                "SR1_dchi2": float(es_h["chi2"] - part_b["SR_Best_1p"]["chi2_min"]),
            }
            print(
                f"  [High-Acc CAMB] LCDM Δχ²={el_h['chi2']-el_s['chi2']:+.3f} (max ΔD_TT={part_d['high_acc_check']['LCDM_max_dtt']:.2f} μK²), "
                f"SR1 Δχ²={es_h['chi2']-part_b['SR_Best_1p']['chi2_min']:+.3f}",
                flush=True,
            )
        _save_json(OUT_DIR / "checkpoint_part_d.json", part_d)

    # ------------------------------------------------------------------
    # FINALIZE: Rehydrate cached spectra, generate figures, scorecard & toy
    # ------------------------------------------------------------------
    if stage in ("all", "finalize"):
        print("\n--- FINALIZE: Rehydrating Spectra, Figures, Scorecard & Toy Payload ---", flush=True)
        for m in core_models:
            sp = _load_spectra_npz(f"part_b_{m}")
            if sp is None:
                ev = evaluate_camb_model(m, np.array(part_b[m]["theta_map"], dtype=float))
                sp = {k: ev[k] for k in ("Dl_tt", "Dl_te", "Dl_ee", "Dl_pp", "Dl_pt")}
                _save_spectra_npz(f"part_b_{m}", sp)
            part_b[m]["map_spectra"] = sp

        for key in list(part_c_al.keys()):
            sp = _load_spectra_npz(f"al_{key}")
            if sp is None:
                base_m = "LCDM_AL" if key.startswith("LCDM_AL") else key
                ev = evaluate_camb_model(base_m, np.array(part_c_al[key]["theta_map"], dtype=float))
                sp = {k: ev[k] for k in ("Dl_tt", "Dl_te", "Dl_ee", "Dl_pp", "Dl_pt")}
                _save_spectra_npz(f"al_{key}", sp)
            part_c_al[key]["map_spectra"] = sp

        figs = _make_figures(bundle, part_b, part_b_cross, part_c_al, part_c_mnu, part_c_rsd, part_d, compressed_refs)
        toy_payload = _build_toy_payload(bundle, part_b, part_c_al, part_c_mnu)
        _save_json(OUT_DIR / "toy_payload.json", toy_payload)

        lnz_ref = part_b["LCDM"]["lnZ_is"]
        lap_ref = part_b["LCDM"]["lnZ_laplace"]
        summary_table = {
            m: {
                "chi2_min": part_b[m]["chi2_min"],
                "dchi2_vs_LCDM": part_b[m]["chi2_min"] - part_b["LCDM"]["chi2_min"],
                "dlnZ_is_vs_LCDM": part_b[m]["lnZ_is"] - lnz_ref,
                "lnZ_is_err": part_b[m]["lnZ_is_err"],
                "dlnZ_laplace_vs_LCDM": part_b[m]["lnZ_laplace"] - lap_ref,
                "ess": part_b[m]["ess"],
                "compressed_dlnZ_DES_Dovekie": compressed_refs.get("DES_Dovekie", {}).get(m, None),
                "chi2_parts": part_b[m]["chi2_parts"],
                "isw_chi2_mtt_diag": part_b[m]["isw_chi2_mtt_diag"],
                "map_derived": part_b[m]["map_derived"],
                "posterior": part_b[m]["posterior"],
                "theta_map": part_b[m]["theta_map"],
                "param_names": part_b[m]["param_names"],
            }
            for m in core_models
        }
        scorecard = {
            "experiment": "exp16_full_cmb_boltzmann_arena",
            "phase": "Phase 10 / Cycle 15",
            "quick_mode": bool(args.quick),
            "runtime_seconds": round(time.time() - t_start, 2),
            "figures": figs,
            "part_a_calibration": part_a,
            "part_b_summary": summary_table,
            "part_b_cross_survey": part_b_cross,
            "part_c_AL_anomaly": {k: _strip_spectra(v) for k, v in part_c_al.items()},
            "part_c_neutrino_mass": part_c_mnu,
            "part_c_rsd_and_isw": part_c_rsd,
            "part_d_red_team": part_d,
        }
        _save_json(OUT_DIR / "scorecard.json", scorecard)
        print(f"\n=== EXP 16 FINALIZED in {scorecard['runtime_seconds']:.1f}s! Figures: {figs} ===", flush=True)
    else:
        print(f"\n=== EXP 16 stage={stage} COMPLETE in {time.time() - t_start:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
