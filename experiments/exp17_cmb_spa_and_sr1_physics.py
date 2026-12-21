#!/usr/bin/env python3
"""
Experiment 17 (Phase 12 / Cycle 16):
Independent Multi-Telescope CMB-SPA Verification (Planck PR4 CamSpec-lite +
ACT DR6 lite + SPT-3G D1 lite + Joint ACT/Planck/SPT-3G MUSE Lensing) &
Fundamental Physics Derivation of SR_Best_1p (X(z) = p0^z (1+z)^(-(1+z))).

Parts:
  A. Multi-Telescope Calibration Audit & Lensing Amplitude Matrix (PR4, ACT, SPT-3G, APS)
  B. Blind Unseen-Telescope Prediction (Cycle 15 PR3 MAP -> unseen CamSpec/ACT/SPT/APS!)
     + Joint Refitted Arena across PR3_PR4L, CamSpec_PR4L, CamSpec_APSL, PACT_L, CMB_SPA
     + CMB_SPA 4-Way Cross-Survey Sweep (No SN, Pantheon+, DES-Dovekie, Union3)
  C. Two Headline Anomalies Re-Tested:
     - A_L Peak-Smoothing across PR3 -> CamSpec PR4 -> P-ACT-L -> CMB-SPA (nolens & joint)
     - Neutrino Mass Squeeze (sum m_nu vs 0.059 eV NO floor) on CamSpec_PR4L & CMB_SPA
  D. Fundamental Physics Derivation of SR_Best_1p (anatomy, V(phi), 2-field Quintom,
     Horndeski braiding, zero-ghost DM->DE inversion Q(z), scalar-tensor F(a) vs LLR/BBN,
     DESI DR3/Euclid forecasts) + Exact CAMB Physical-Cousin Arena on CMB_SPA
     (SR_Stirling_2p [beta==1 test!], Poisson_DE_1p, GaussianBump_1p, RVM_1p)
  E. 5-Pronged Adversarial Red-Team Battery (blind prediction, n_s vs Starobinsky R^2,
     lensing tension matrix, lmax 4250 vs 6505 + lp_acc=3 convergence, Bonferroni/eschatology)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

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

from src.cmb_spa import (
    CMBSPAJointLikelihood,
    CombinedLensingLikelihood,
    evaluate_camb_spa,
    get_spa_model_spec,
    load_cmb_spa_bundle,
    run_spa_inference,
)
from src.sr1_physics import (
    analyze_sr1_anatomy,
    compute_future_desi_euclid_forecasts,
    invert_sr1_to_dark_sector,
    invert_sr1_to_scalar_tensor_F,
    reconstruct_scalar_and_quintom,
    w_gaussian_bump_1p,
    w_poisson_de_1p,
    w_sr_best_1p,
    x_gaussian_bump_1p,
    x_poisson_de_1p,
    x_sr_best_1p,
)

OUT_DIR = ROOT_DIR / "results" / "exp17_cmb_spa_and_sr1_physics"
EXP16_JSON = ROOT_DIR / "results" / "exp16_full_cmb_boltzmann_arena" / "scorecard.json"


def _strip_heavy(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k not in ("map_spectra", "cov_theta")}


def _save_ckpt(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2))


def _load_ckpt(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def make_figures(score: dict[str, Any], spectra_cache: dict[str, Any], bundle: Any) -> list[str]:
    plt.rcParams.update({
        "figure.facecolor": "#0e1116",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#e6edf3",
        "text.color": "#e6edf3",
        "xtick.color": "#9aa4b2",
        "ytick.color": "#9aa4b2",
        "grid.color": "#262c36",
        "legend.facecolor": "#0e1116",
        "legend.edgecolor": "#30363d",
        "font.size": 9.5,
    })
    figs: list[str] = []

    # -------------------------------------------------------------------------
    # Fig 1: Blind Unseen-Telescope Test + Joint Multi-Telescope Delta ln Z Arena
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=160)
    blind = score["part_b_blind_unseen"]
    teles = ["PR3 plik\n(seen)", "CamSpec PR4\n(unseen)", "ACT DR6\n(unseen)", "SPT-3G D1\n(unseen)", "APS Lens\n(unseen)"]
    keys_t = ["plik_dchi2", "camspec_dchi2", "act_dchi2", "spt_dchi2", "aps_lens_dchi2"]
    x = np.arange(len(teles))
    models_b = [("SR_Best_1p", "#34d399"), ("w0waCDM", "#60a5fa"), ("DS_Noon_Thawing", "#f59e0b"), ("SR_Best_0p", "#ff6e7f")]
    w = 0.19
    for idx, (m, col) in enumerate(models_b):
        vals = [blind[m][k] for k in keys_t]
        ax1.bar(x + (idx - 1.5) * w, vals, width=w, color=col, alpha=0.92, label=m)
    ax1.axhline(0, color="#9aa4b2", lw=1.0, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(teles)
    ax1.set_ylabel("Δχ² vs. ΛCDM (negative = BETTER)")
    ax1.set_title("A. Zero-Refit Blind Prediction of Unseen Telescopes\n(Cycle 15 PR3 MAP → CamSpec, ACT DR6, SPT-3G, APS Lens)")
    ax1.grid(axis="y", alpha=0.4)
    ax1.legend(fontsize=8.2, frameon=True)

    suites_plot = [("PR3_PR4L", "PR3 plik\n(Cycle 15)"), ("CamSpec_PR4L", "CamSpec PR4\n(6,413 bins)"), ("PACT_L", "P-ACT-L\n(Lap)"), ("CamSpec_APSL", "CamSpec+APS\n(Lap)"), ("CMB_SPA", "CMB-SPA\n(All 3!)")]
    xs = np.arange(len(suites_plot))
    m_show = [("SR_Best_1p", "#34d399"), ("SR_Best_0p", "#ce93d8"), ("DS_Noon_Thawing", "#f59e0b"), ("w0waCDM", "#60a5fa")]
    for idx, (m, col) in enumerate(m_show):
        ys, es = [], []
        for sk, _ in suites_plot:
            blk = score["part_b_suites"].get(sk, {}).get(m)
            if blk is None:
                ys.append(0.0); es.append(0.0)
            elif "dlnZ_is_vs_LCDM" in blk:
                ys.append(blk["dlnZ_is_vs_LCDM"]); es.append(blk.get("lnZ_is_err", 0.0))
            else:
                ys.append(blk["dlnZ_lap_vs_LCDM"]); es.append(0.0)
        ax2.bar(xs + (idx - 1.5) * w, ys, yerr=es, width=w, color=col, alpha=0.92, capsize=2.5, label=m)
    ax2.axhline(0, color="#9aa4b2", lw=1.0, ls="--")
    ax2.axhline(np.log(10), color="#f59e0b", lw=0.8, ls=":", alpha=0.7)
    ax2.text(len(suites_plot) - 0.55, np.log(10) + 0.12, "10:1 odds", fontsize=7.5, color="#f59e0b")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in suites_plot])
    ax2.set_ylabel("Δln Z vs. ΛCDM (positive = BETTER)")
    ax2.set_title("B. Joint Refitted Bayesian Evidence Across 5 CMB Suites\n(+ DESI DR2 + 32 CC + DES-Dovekie)")
    ax2.grid(axis="y", alpha=0.4)
    ax2.legend(fontsize=8.2, frameon=True)
    fig.tight_layout()
    f1 = "fig1_blind_and_multitelescope_arena.png"
    fig.savefig(OUT_DIR / f1, dpi=160)
    plt.close(fig)
    figs.append(f1)

    # -------------------------------------------------------------------------
    # Fig 2: A_L Peak-Smoothing Anomaly & Neutrino Mass Squeeze Across Telescopes
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=160)
    al_data = score["part_c_AL"]
    al_keys = [
        ("PR3_nolens_LCDM", "PR3\n(CMB only)", "LCDM"),
        ("CamSpec_nolens_LCDM", "CamSpec PR4\n(CMB only)", "LCDM"),
        ("PACT_nolens_LCDM", "P-ACT\n(CMB only)", "LCDM"),
        ("SPA_nolens_LCDM", "CMB-SPA\n(CMB only)", "LCDM"),
        ("PR3_joint_LCDM", "PR3\n(joint)", "LCDM"),
        ("CamSpec_joint_LCDM", "CamSpec PR4\n(joint)", "LCDM"),
        ("SPA_joint_LCDM", "CMB-SPA\n(joint)", "LCDM"),
        ("SPA_joint_SR1", "CMB-SPA\nSR_Best_1p", "SR1"),
    ]
    labels_al, vals_al, errs_al, cols_al = [], [], [], []
    for k, lbl, grp in al_keys:
        if k in al_data:
            labels_al.append(lbl)
            vals_al.append(al_data[k]["A_L"])
            errs_al.append(al_data[k]["A_L_err"])
            cols_al.append("#34d399" if grp == "SR1" else ("#60a5fa" if "CMB only" in lbl else "#f59e0b"))
    xa = np.arange(len(vals_al))
    ax1.errorbar(xa, vals_al, yerr=errs_al, fmt="o", markersize=8, elinewidth=2.0, capsize=4, color="#eef1f4", zorder=3)
    for i, c in enumerate(cols_al):
        ax1.scatter([xa[i]], [vals_al[i]], s=75, color=c, zorder=4)
    ax1.axhline(1.0, color="#10b981", lw=1.4, ls="--", label="General Relativity (A_L = 1.00)")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_al, fontsize=7.8)
    ax1.set_ylabel("Peak-Smoothing Amplitude A_L")
    ax1.set_title("A. Does the A_L Anomaly Survive PR4, ACT DR6 & SPT-3G?")
    ax1.grid(axis="y", alpha=0.4)
    ax1.legend(fontsize=8.2)

    mnu_data = score["part_c_mnu"]
    mnu_rows = [
        ("PR3_LCDM", "PR3 · LCDM"),
        ("PR3_SR1", "PR3 · SR_Best_1p"),
        ("CamSpec_LCDM", "CamSpec · LCDM"),
        ("CamSpec_w0wa", "CamSpec · w0waCDM"),
        ("CamSpec_SR1", "CamSpec · SR_Best_1p"),
        ("SPA_LCDM", "CMB-SPA · LCDM"),
        ("SPA_w0wa", "CMB-SPA · w0waCDM"),
        ("SPA_SR1", "CMB-SPA · SR_Best_1p"),
    ]
    ym = np.arange(len(mnu_rows))
    for i, (k, lbl) in enumerate(mnu_rows):
        if k not in mnu_data:
            continue
        r = mnu_data[k]
        col = "#34d399" if "SR1" in k else ("#60a5fa" if "w0wa" in k else "#ff6e7f")
        ax2.barh(i, r["q95_eV"], height=0.58, color=col, alpha=0.78)
        ax2.plot([r["q50_eV"]], [i], "o", color="#eef1f4", markersize=6)
        ax2.text(r["q95_eV"] + 0.004, i, f"95%<{r['q95_eV']:.3f} eV  (P>NO={r['P_gt_0059']*100:.1f}%)", va="center", fontsize=7.6)
    ax2.axvline(0.059, color="#f59e0b", lw=1.8, ls="--", label="Lab Normal Ordering Floor (0.059 eV)")
    ax2.axvline(0.100, color="#ce93d8", lw=1.1, ls=":", label="Inverted Ordering Floor (0.100 eV)")
    ax2.set_yticks(ym)
    ax2.set_yticklabels([lbl for _, lbl in mnu_rows], fontsize=8.3)
    ax2.set_xlim(0.0, 0.305)
    ax2.set_xlabel("Σm_ν [eV]  (dot = median, bar = 95% upper bound)")
    ax2.set_title("B. Neutrino Mass Squeeze Across All 3 CMB Telescopes")
    ax2.grid(axis="x", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=7.6, bbox_to_anchor=(0.99, 0.99))
    ax2.invert_yaxis()
    fig.tight_layout()
    f2 = "fig2_AL_and_neutrino_squeeze_across_telescopes.png"
    fig.savefig(OUT_DIR / f2, dpi=160)
    plt.close(fig)
    figs.append(f2)

    # -------------------------------------------------------------------------
    # Fig 3: Fundamental Physics Derivation & Physical-Cousin Arena
    # -------------------------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=160)
    sr_m = score["part_b_suites"]["CMB_SPA"]["SR_Best_1p"]
    p0_spa = float(sr_m["theta_map"][sr_m["param_names"].index("p0")])
    zg = np.linspace(0.0, 3.0, 300)
    ag = 1.0 / (1.0 + zg)
    ax = axs[0, 0]
    ax.plot(zg, w_sr_best_1p(ag, p0_spa), color="#34d399", lw=2.3, label=f"SR_Best_1p (p₀={p0_spa:.2f})")
    w0_m = score["part_b_suites"]["CMB_SPA"]["w0waCDM"]
    w0_c = w0_m["theta_map"][w0_m["param_names"].index("w0")]
    wa_c = w0_m["theta_map"][w0_m["param_names"].index("wa")]
    ax.plot(zg, w0_c + wa_c * (1.0 - ag), color="#60a5fa", lw=2.0, ls="--", label=f"w0waCDM ({w0_c:.2f}, {wa_c:.2f})")
    xp_p = score["part_d_cousins"]["Poisson_DE_1p"]["theta_map"][-1]
    ax.plot(zg, w_poisson_de_1p(ag, xp_p), color="#f59e0b", lw=1.8, ls="-.", label=f"Poisson_DE_1p (x_p={xp_p:.2f})")
    ax.axhline(-1.0, color="#9aa4b2", lw=1.0, ls=":")
    ax.axvline(p0_spa / np.e - 1.0, color="#34d399", lw=0.8, ls=":", alpha=0.7)
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("Equation of State w(z)")
    ax.set_ylim(-2.4, -0.65)
    ax.set_title("A. Equation of State: Phantom Crossing & Cosmic-Noon Bend")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=8.0)

    ax = axs[0, 1]
    cous = score["part_d_cousins"]
    c_items = [("SR_Best_1p", "#34d399"), ("SR_Stirling_2p", "#4dd0e1"), ("DS_Noon_Thawing", "#f59e0b"), ("w0waCDM", "#60a5fa"), ("Poisson_DE_1p", "#ce93d8"), ("GaussianBump_1p", "#f472b6"), ("RVM_1p", "#ff6e7f")]
    cs_lbls, cs_vals, cs_cols = [], [], []
    for k, col in c_items:
        if k in cous:
            cs_lbls.append(k)
            cs_vals.append(cous[k]["dlnZ_lap_vs_LCDM"])
            cs_cols.append(col)
    xc = np.arange(len(cs_vals))
    ax.barh(xc, cs_vals, color=cs_cols, alpha=0.90, height=0.6)
    for i, v in enumerate(cs_vals):
        ax.text(v + (0.08 if v >= 0 else -0.08), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.0)
    ax.axvline(0.0, color="#9aa4b2", lw=1.0, ls="--")
    ax.set_yticks(xc)
    ax.set_yticklabels(cs_lbls, fontsize=8.3)
    ax.set_xlabel("Δln Z_Lap vs. ΛCDM on Full CMB-SPA")
    beta_hat = cous.get("SR_Stirling_2p", {}).get("theta_map", [0]*8)[-1]
    beta_err = cous.get("SR_Stirling_2p", {}).get("std_laplace", [0]*8)[-1]
    ax.set_title(f"B. Physical-Cousin Showdown (Stirling β = {beta_hat:.2f} ± {beta_err:.2f})")
    ax.grid(axis="x", alpha=0.35)
    ax.invert_yaxis()

    ax = axs[1, 0]
    ds_inv = score["part_d_physics"]["dark_sector_inversion"]["cases"]
    for ck, col, lbl in [("vacuum_w_-1.00", "#ff6e7f", "w_true = -1.00 (CC)"), ("thawing_w_-0.85", "#f59e0b", "w_true = -0.85 (thawing)"), ("quint_w_-0.75", "#34d399", "w_true = -0.75 (strict Q>0)")]:
        c = ds_inv[ck]
        ax.plot(c["z"], c["Q_over_H_rhoDE0"], color=col, lw=2.1, label=f"{lbl} ({c['frac_z0_3_Q_positive']*100:.0f}%)")
    ax.axhline(0.0, color="#9aa4b2", lw=1.0, ls="--")
    ax.set_xlim(0.0, 3.0)
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("DM→DE Rate Q(z) / (H ρ_DE0)")
    ax.set_title("C. Zero-Ghost Illusion: Exact DM→DE Transfer Mimicking SR_Best_1p")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=8.0)

    ax = axs[1, 1]
    st_inv = score["part_d_physics"]["scalar_tensor_inversion"]["cases"]
    st1 = st_inv["Lambda_eq_rhoDE0"]
    st2 = st_inv["Lambda_eq_rhoDE0_over_p0"]
    for c, col, lbl in [
        (st1, "#60a5fa", f"Λ = ρ_DE0 (LLR {st1['LLR_ratio_abs']:.1f}× fail!)"),
        (st2, "#ff6e7f", f"Λ = ρ_DE0/p₀ (BBN {st2['BBN_delta_G_pct']:.0f}% fail!)"),
    ]:
        ax.plot(c["z"], c["dL_GW_over_EM"], color=col, lw=2.1, label=lbl)
    ax.axhline(1.0, color="#34d399", lw=1.1, ls="--", label="General Relativity (d_L^GW = d_L^EM)")
    ax.set_xlim(0.0, 3.0)
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("GW / EM Distance Ratio  d_L^GW / d_L^EM")
    ax.set_title("D. Scalar-Tensor f(R) Test: Running Planck Mass vs. GW Sirens")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=8.0)

    fig.tight_layout()
    f3 = "fig3_sr1_fundamental_physics_and_cousins.png"
    fig.savefig(OUT_DIR / f3, dpi=160)
    plt.close(fig)
    figs.append(f3)

    # -------------------------------------------------------------------------
    # Fig 4: Cross-Survey Sweep, n_s vs Starobinsky R^2, Lensing & DESI DR3 Forecast
    # -------------------------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=160)

    ax = axs[0, 0]
    sw = score["part_b_cross_survey_spa"]
    sw_keys = [("NoSN", "No SN\n(CMB+BAO+CC)"), ("PantheonPlus", "Pantheon+\n(1,590 SNe)"), ("DES_Dovekie", "DES-Dovekie\n(1,820 SNe)"), ("Union3", "Union3\n(22 nodes)")]
    xsw = np.arange(len(sw_keys))
    sw_dlnz = [sw[k]["SR1_dlnZ_lap"] for k, _ in sw_keys]
    sw_dchi = [-sw[k]["SR1_dchi2"] for k, _ in sw_keys]
    ax.bar(xsw - 0.19, sw_dlnz, width=0.36, color="#34d399", label="Δln Z_Lap (vs. ΛCDM)")
    ax.bar(xsw + 0.19, [d / 2.0 for d in sw_dchi], width=0.36, color="#60a5fa", alpha=0.85, label="-Δχ² / 2")
    for i, v in enumerate(sw_dlnz):
        ax.text(xsw[i] - 0.19, v + 0.08, f"{v:+.2f}", ha="center", fontsize=8.0)
    ax.axhline(0.0, color="#9aa4b2", lw=1.0, ls="--")
    ax.set_xticks(xsw)
    ax.set_xticklabels([lbl for _, lbl in sw_keys])
    ax.set_ylabel("Preference for SR_Best_1p on CMB-SPA")
    ax.set_title("A. CMB-SPA 4-Way Cross-Survey Sweep (Even Zero SNe!)")
    ax.grid(axis="y", alpha=0.35)
    ax.legend(fontsize=8.0)

    ax = axs[0, 1]
    ns_info = score["part_e_redteam"]["ns_starobinsky_rescue"]
    ns_labels = [r["suite"] for r in ns_info]
    y_ns = np.arange(len(ns_labels))
    ax.axvspan(0.9631, 0.9675, color="#f59e0b", alpha=0.22, label="Starobinsky R² (N*=50–60)")
    ax.axvline(0.9655, color="#f59e0b", lw=1.4, ls="--")
    for i, r in enumerate(ns_info):
        ax.errorbar([r["ns_LCDM"]], [i - 0.13], xerr=[r["ns_LCDM_err"]], fmt="o", color="#ff6e7f", capsize=3, label="ΛCDM" if i == 0 else "")
        ax.errorbar([r["ns_SR1"]], [i + 0.13], xerr=[r["ns_SR1_err"]], fmt="s", color="#34d399", capsize=3, label="SR_Best_1p" if i == 0 else "")
    ax.set_yticks(y_ns)
    ax.set_yticklabels(ns_labels)
    ax.set_xlabel("Primordial Spectral Tilt n_s")
    ax.set_title("B. Does SR_Best_1p Rescue Starobinsky R² on ACT/SPT?")
    ax.grid(axis="x", alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower left")
    ax.invert_yaxis()

    ax = axs[1, 0]
    aps = bundle.aps_lens
    ell_a = aps.ell_act
    ell_p = aps.ell_planck
    ell_s = aps.ell_spt
    na, npk = len(ell_a), len(ell_p)
    fac_a = 1.0  # already C_L^kk; convert to 10^7 [L(L+1)]^2 C_L^pp / (2 pi) = 4/(2 pi)*C_L^kk * 1e7
    c2d = 1e7 * 4.0 / (2.0 * np.pi)
    ax.errorbar(ell_a, aps.data_vec[:na] * c2d, yerr=aps.data_sig[:na] * c2d, fmt="o", ms=4.5, color="#60a5fa", alpha=0.9, label="ACT DR6")
    ax.errorbar(ell_p, aps.data_vec[na:na+npk] * c2d, yerr=aps.data_sig[na:na+npk] * c2d, fmt="^", ms=4.5, color="#f59e0b", alpha=0.9, label="Planck PR4")
    ax.errorbar(ell_s, aps.data_vec[na+npk:] * c2d, yerr=aps.data_sig[na+npk:] * c2d, fmt="s", ms=4.0, color="#ce93d8", alpha=0.9, label="SPT-3G D1 MUSE")
    ls_pp = np.arange(len(spectra_cache["SPA_LCDM"]["Dl_pp"]))
    m_pp = (ls_pp >= 20) & (ls_pp <= 1500)
    ax.plot(ls_pp[m_pp], spectra_cache["SPA_LCDM"]["Dl_pp"][m_pp] * 1e7, color="#ff6e7f", lw=1.6, ls="--", label="CMB-SPA ΛCDM")
    ax.plot(ls_pp[m_pp], spectra_cache["SPA_SR1"]["Dl_pp"][m_pp] * 1e7, color="#34d399", lw=1.9, label="CMB-SPA SR_Best_1p")
    ax.set_xscale("log")
    ax.set_xlim(30, 1500)
    ax.set_xlabel("Lensing Multipole L")
    ax.set_ylabel("10⁷ × [L(L+1)]² C_L^φφ / (2π)")
    ax.set_title("C. Three-Observatory Combined CMB Lensing (1.59% Precision!)")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=7.6, ncol=2)

    ax = axs[1, 1]
    fc = score["part_d_physics"]["desi_euclid_forecast"]
    ax.plot(fc["z"], fc["DH_SR1_vs_LCDM_pct"], color="#34d399", lw=2.1, label="D_H(z) SR_Best_1p vs. ΛCDM")
    ax.plot(fc["z"], fc["DH_CPL_vs_LCDM_pct"], color="#60a5fa", lw=2.0, ls="--", label="D_H(z) w0waCDM vs. ΛCDM")
    ax.plot(fc["z"], fc["DH_SR1_vs_CPL_pct"], color="#f59e0b", lw=1.9, ls="-.", label="SR_Best_1p vs. w0waCDM (Euclid target!)")
    ax.axhline(0.0, color="#9aa4b2", lw=1.0, ls=":")
    ax.set_xlim(0.0, 3.5)
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("Percent Difference in Radial Ruler D_H(z) [%]")
    ax.set_title("D. Future DESI DR3 / Euclid Tie-Breaker Forecast")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=7.9)

    fig.tight_layout()
    f4 = "fig4_cross_survey_ns_inflation_and_desi3_forecast.png"
    fig.savefig(OUT_DIR / f4, dpi=160)
    plt.close(fig)
    figs.append(f4)
    return figs


def build_toy_payload(score: dict[str, Any], spectra_cache: dict[str, Any], bundle: Any) -> None:
    """Compact JSON payload for interactive docs/toys/phase12_cmb_spa_and_sr1.html."""
    act = bundle.act_lite
    spt = bundle.spt_lite
    aps = bundle.aps_lens
    c2d = 1e7 * 4.0 / (2.0 * np.pi)
    ell_grid = np.unique(np.concatenate([np.arange(30, 1000, 15), np.arange(1000, 3000, 40)]))
    payload = {
        "blind_unseen": score["part_b_blind_unseen"],
        "suites": {
            sk: {
                m: {
                    "chi2_min": v["chi2_min"],
                    "dlnZ_vs_LCDM": v.get("dlnZ_is_vs_LCDM", v.get("dlnZ_lap_vs_LCDM", 0.0)),
                    "lnZ_err": v.get("lnZ_is_err", 0.0),
                    "H0": v["map_derived"]["H0"],
                    "S8": v["map_derived"]["S8"],
                    "ns": v["theta_map"][v["param_names"].index("ns")],
                }
                for m, v in sdict.items()
            }
            for sk, sdict in score["part_b_suites"].items()
        },
        "alens": score["part_c_AL"],
        "mnu": score["part_c_mnu"],
        "cousins": {
            k: {"dlnZ_lap": v["dlnZ_lap_vs_LCDM"], "dchi2": v["dchi2_vs_LCDM"], "chi2": v["chi2_min"]}
            for k, v in score["part_d_cousins"].items()
        },
        "anatomy": score["part_d_physics"]["anatomy"],
        "ds_inv": score["part_d_physics"]["dark_sector_inversion"]["cases"],
        "st_inv": score["part_d_physics"]["scalar_tensor_inversion"]["cases"],
        "forecast": {
            "z": score["part_d_physics"]["desi_euclid_forecast"]["z"][::4],
            "dh_sr1": score["part_d_physics"]["desi_euclid_forecast"]["DH_SR1_vs_LCDM_pct"][::4],
            "dh_cpl": score["part_d_physics"]["desi_euclid_forecast"]["DH_CPL_vs_LCDM_pct"][::4],
            "dh_sep": score["part_d_physics"]["desi_euclid_forecast"]["DH_SR1_vs_CPL_pct"][::4],
        },
        "ns_rescue": score["part_e_redteam"]["ns_starobinsky_rescue"],
        "spectra": {
            "ell": ell_grid.tolist(),
            "spa_lcdm_tt": spectra_cache["SPA_LCDM"]["Dl_tt"][ell_grid].tolist(),
            "spa_sr1_tt": spectra_cache["SPA_SR1"]["Dl_tt"][ell_grid].tolist(),
            "spa_lcdm_te": spectra_cache["SPA_LCDM"]["Dl_te"][ell_grid].tolist(),
            "spa_sr1_te": spectra_cache["SPA_SR1"]["Dl_te"][ell_grid].tolist(),
        },
        "act_tt_data": {
            "ell": act.ell_eff[: act.n_tt].tolist(),
            "val": act.data_vec[: act.n_tt].tolist(),
            "sig": act.data_sig[: act.n_tt].tolist(),
        },
        "spt_tt_data": {
            "ell": spt.ell_eff[: spt.n_tt].tolist(),
            "val": spt.data_vec[: spt.n_tt].tolist(),
            "sig": spt.data_sig[: spt.n_tt].tolist(),
        },
        "aps_lens_data": {
            "act_ell": aps.ell_act.tolist(),
            "act_val": (aps.data_vec[: len(aps.ell_act)] * c2d).tolist(),
            "act_sig": (aps.data_sig[: len(aps.ell_act)] * c2d).tolist(),
            "p_ell": aps.ell_planck.tolist(),
            "p_val": (aps.data_vec[len(aps.ell_act) : len(aps.ell_act) + len(aps.ell_planck)] * c2d).tolist(),
            "p_sig": (aps.data_sig[len(aps.ell_act) : len(aps.ell_act) + len(aps.ell_planck)] * c2d).tolist(),
            "s_ell": aps.ell_spt.tolist(),
            "s_val": (aps.data_vec[len(aps.ell_act) + len(aps.ell_planck) :] * c2d).tolist(),
            "s_sig": (aps.data_sig[len(aps.ell_act) + len(aps.ell_planck) :] * c2d).tolist(),
            "th_ell": np.arange(20, 1500, 15).tolist(),
            "th_lcdm": (spectra_cache["SPA_LCDM"]["Dl_pp"][np.arange(20, 1500, 15)] * 1e7).tolist(),
            "th_sr1": (spectra_cache["SPA_SR1"]["Dl_pp"][np.arange(20, 1500, 15)] * 1e7).tolist(),
        },
    }
    (OUT_DIR / "toy_payload.json").write_text(json.dumps(payload, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-is", type=int, default=32)
    ap.add_argument("--max-seconds", type=int, default=440)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    def _time_left() -> bool:
        return (time.perf_counter() - t_start) < args.max_seconds

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = OUT_DIR / "checkpoint.json"
    if args.reset and ckpt_path.exists():
        ckpt_path.unlink()
    ck = _load_ckpt(ckpt_path)

    n_is = 16 if args.quick else args.n_is
    print(f"=== EXP 17 (Phase 12 / Cycle 16): CMB-SPA & SR_Best_1p Physics (workers={args.workers}, n_is={n_is}, max_s={args.max_seconds}) ===", flush=True)
    bundle = load_cmb_spa_bundle(ROOT_DIR)
    exp16 = json.loads(EXP16_JSON.read_text())

    # -------------------------------------------------------------------------
    # Part A: Calibration Audit & Multi-Telescope Lensing Amplitude Matrix
    # -------------------------------------------------------------------------
    if "part_a_calibration" not in ck:
        print("\n[Part A] Calibration Audit & Lensing-Only Amplitude Matrix...", flush=True)
        th_pl = np.array(exp16["part_b_summary"]["LCDM"]["theta_map"], dtype=float)
        # Compute fiducial exact CAMB spectrum at exp16 LCDM MAP for lensing comparison
        out_f = evaluate_camb_spa("LCDM", th_pl, lmax_out=3105, lens_potential_accuracy=1)
        lens_matrix: dict[str, dict[str, float]] = {}
        for vname in ["act_baseline", "spt3g", "actplanck_baseline", "actplanckspt3g_baseline", "actplanckspt3g_extended"]:
            lv = CombinedLensingLikelihood(ROOT_DIR, variant=vname, lens_only=False)
            ah, ae = lv.fit_amplitude(out_f["Dl_pp"], out_f["Dl_tt"], out_f["Dl_ee"], out_f["Dl_te"], out_f["Dl_bb"])
            c2 = lv.chi2(out_f["Dl_pp"], out_f["Dl_tt"], out_f["Dl_ee"], out_f["Dl_te"], out_f["Dl_bb"])
            lens_matrix[vname] = {"A_lens": ah, "A_err": ae, "sigma_det": ah / ae, "chi2": c2, "nbins": len(lv.data_vec)}
        ah_p, ae_p = bundle.pr4_lens.fit_amplitude(out_f["Dl_pp"], out_f["Dl_tt"], out_f["Dl_ee"], out_f["Dl_te"])
        lens_matrix["planck_pr4"] = {"A_lens": ah_p, "A_err": ae_p, "sigma_det": ah_p / ae_p, "chi2": bundle.pr4_lens.chi2(out_f["Dl_pp"], out_f["Dl_tt"], out_f["Dl_ee"], out_f["Dl_te"]), "nbins": 9}
        ck["part_a_calibration"] = {
            "bin_counts": {
                "plik_lite": bundle.plik.nbin,
                "planck_cut": bundle.planck_cut.nbin,
                "camspec_pr4": bundle.camspec.nbin,
                "act_dr6": bundle.act_lite.nbin,
                "spt3g_d1": bundle.spt_lite.nbin,
                "aps_lens": len(bundle.aps_lens.data_vec),
            },
            "lensing_amplitude_at_PR3_LCDM": lens_matrix,
        }
        _save_ckpt(ckpt_path, ck)
        for k, v in lens_matrix.items():
            print(f"  Lens {k:26s}: A_lens={v['A_lens']:.4f}+/-{v['A_err']:.4f} ({v['sigma_det']:.1f}σ), chi2={v['chi2']:.2f}/{v['nbins']}", flush=True)

    # -------------------------------------------------------------------------
    # Part B1: Zero-Refit Blind Unseen-Telescope Prediction (Cycle 15 PR3 -> New!)
    # -------------------------------------------------------------------------
    if "part_b_blind_unseen" not in ck:
        print("\n[Part B1] Zero-Refit Blind Prediction of Unseen Telescopes...", flush=True)
        blind_raw: dict[str, dict[str, float]] = {}
        for m in ["LCDM", "wCDM", "w0waCDM", "SR_Best_0p", "SR_Best_1p", "DS_Noon_Thawing"]:
            th = np.array(exp16["part_b_summary"][m]["theta_map"], dtype=float)
            lk = CMBSPAJointLikelihood(m, bundle, suite="CMB_SPA", sn_name="DES_Dovekie", lmax_override=4250)
            r = lk.evaluate(th, include_diagnostics=True, need_gn=False)
            dt = r["diag_telescopes"]
            blind_raw[m] = {
                "plik_chi2": dt["plik_chi2"],
                "camspec_chi2": dt["camspec_chi2"],
                "act_chi2": dt["act_chi2"],
                "spt_chi2": dt["spt_chi2"],
                "aps_lens_chi2": dt["aps_lens_chi2"],
                "unseen_sum": dt["camspec_chi2"] + dt["act_chi2"] + dt["spt_chi2"] + dt["aps_lens_chi2"],
            }
        lc = blind_raw["LCDM"]
        blind_out = {}
        for m, v in blind_raw.items():
            blind_out[m] = {
                **v,
                "plik_dchi2": v["plik_chi2"] - lc["plik_chi2"],
                "camspec_dchi2": v["camspec_chi2"] - lc["camspec_chi2"],
                "act_dchi2": v["act_chi2"] - lc["act_chi2"],
                "spt_dchi2": v["spt_chi2"] - lc["spt_chi2"],
                "aps_lens_dchi2": v["aps_lens_chi2"] - lc["aps_lens_chi2"],
                "unseen_dchi2": v["unseen_sum"] - lc["unseen_sum"],
            }
            print(f"  {m:16s}: plik={blind_out[m]['plik_dchi2']:+.2f} | CamSpec={blind_out[m]['camspec_dchi2']:+.2f} | ACT={blind_out[m]['act_dchi2']:+.2f} | SPT={blind_out[m]['spt_dchi2']:+.2f} | APS_L={blind_out[m]['aps_lens_dchi2']:+.2f} | UNSEEN={blind_out[m]['unseen_dchi2']:+.2f}", flush=True)
        ck["part_b_blind_unseen"] = blind_out
        _save_ckpt(ckpt_path, ck)

    # -------------------------------------------------------------------------
    # Part B2: Joint Refitted Arena Across All 5 CMB Suites!
    # -------------------------------------------------------------------------
    suites_state = ck.setdefault("part_b_suites", {})
    # Import PR3_PR4L baseline directly from exp16 for exact 1:1 continuity
    if "PR3_PR4L" not in suites_state:
        pr3_blk = {}
        for m in ["LCDM", "wCDM", "w0waCDM", "SR_Best_0p", "SR_Best_1p", "DS_Noon_Thawing"]:
            src_m = exp16["part_b_summary"][m]
            pr3_blk[m] = {
                "model": m,
                "param_names": get_spa_model_spec(m)["names"],
                "theta_map": src_m["theta_map"],
                "chi2_min": src_m["chi2_min"],
                "dchi2_vs_LCDM": src_m["dchi2_vs_LCDM"],
                "dlnZ_is_vs_LCDM": src_m["dlnZ_is_vs_LCDM"],
                "lnZ_is_err": src_m["lnZ_is_err"],
                "dlnZ_lap_vs_LCDM": src_m["dlnZ_laplace_vs_LCDM"],
                "map_derived": src_m["map_derived"],
                "posterior": src_m["posterior"],
            }
        suites_state["PR3_PR4L"] = pr3_blk
        _save_ckpt(ckpt_path, ck)

    flagship_models = ["LCDM", "SR_Best_1p", "SR_Best_0p", "w0waCDM", "DS_Noon_Thawing"]
    for suite, models_run, do_is, lm, gn_it in [
        ("CamSpec_PR4L", flagship_models, True, 2509, 2),
        ("CMB_SPA", flagship_models, False, 4250, 3),
        ("PACT_L", ["LCDM", "SR_Best_1p", "w0waCDM"], False, 4250, 2),
        ("CamSpec_APSL", ["LCDM", "SR_Best_1p", "w0waCDM"], False, 3105, 2),
    ]:
        sdict = suites_state.setdefault(suite, {})
        for m in models_run:
            if m in sdict:
                continue
            if not _time_left():
                print(f"[CHECKPOINT PAUSE] Reached max_seconds={args.max_seconds} before {suite}|{m}; rerun to resume.", flush=True)
                return
            print(f"\n[Part B2] Fitting {suite} | {m} (do_is={do_is}, lmax={lm})...", flush=True)
            x0_w = np.array(suites_state.get("CMB_SPA", {}).get(m, suites_state.get("CamSpec_PR4L", {}).get(m, exp16["part_b_summary"][m]))["theta_map"], dtype=float)
            lk = CMBSPAJointLikelihood(m, bundle, suite=suite, sn_name="DES_Dovekie", lmax_override=lm)
            r = run_spa_inference(lk, n_workers=args.workers, max_gn_iters=gn_it, n_is=n_is if do_is else 0, x0_override=x0_w, do_is=do_is, verbose=True)
            sdict[m] = _strip_heavy(r)
            # Update relative metrics vs LCDM once LCDM exists
            if "LCDM" in sdict:
                c0 = sdict["LCDM"]["chi2_min"]
                zl0 = sdict["LCDM"]["lnZ_laplace"]
                zi0 = sdict["LCDM"].get("lnZ_is")
                for mm, mv in sdict.items():
                    mv["dchi2_vs_LCDM"] = mv["chi2_min"] - c0
                    mv["dlnZ_lap_vs_LCDM"] = mv["lnZ_laplace"] - zl0
                    if zi0 is not None and "lnZ_is" in mv:
                        mv["dlnZ_is_vs_LCDM"] = mv["lnZ_is"] - zi0
            _save_ckpt(ckpt_path, ck)

    # -------------------------------------------------------------------------
    # Part B3: CMB-SPA 4-Way Cross-Survey Sweep (No SN, PP, Dovekie, Union3)
    # -------------------------------------------------------------------------
    sw_state = ck.setdefault("part_b_cross_survey_spa", {})
    for tag, sn_nm in [("NoSN", None), ("PantheonPlus", "PantheonPlus"), ("DES_Dovekie", "DES_Dovekie"), ("Union3", "Union3")]:
        if tag in sw_state:
            continue
        if not _time_left():
            print(f"[CHECKPOINT PAUSE] Reached max_seconds={args.max_seconds} before B3|{tag}; rerun to resume.", flush=True)
            return
        if tag == "DES_Dovekie":
            lc_r = suites_state["CMB_SPA"]["LCDM"]
            sr_r = suites_state["CMB_SPA"]["SR_Best_1p"]
            sw_state[tag] = {
                "LCDM_chi2": lc_r["chi2_min"],
                "SR1_chi2": sr_r["chi2_min"],
                "SR1_dchi2": sr_r["chi2_min"] - lc_r["chi2_min"],
                "SR1_dlnZ_lap": sr_r["dlnZ_lap_vs_LCDM"],
                "SR1_dlnZ_is": sr_r.get("dlnZ_is_vs_LCDM"),
            }
        else:
            print(f"\n[Part B3] CMB_SPA Cross-Survey: {tag}...", flush=True)
            lk_l = CMBSPAJointLikelihood("LCDM", bundle, suite="CMB_SPA", sn_name=sn_nm, lmax_override=4250)
            rl = run_spa_inference(lk_l, n_workers=args.workers, max_gn_iters=2, do_is=False, x0_override=np.array(suites_state["CMB_SPA"]["LCDM"]["theta_map"]), verbose=True)
            lk_s = CMBSPAJointLikelihood("SR_Best_1p", bundle, suite="CMB_SPA", sn_name=sn_nm, lmax_override=4250)
            rs = run_spa_inference(lk_s, n_workers=args.workers, max_gn_iters=2, do_is=False, x0_override=np.array(suites_state["CMB_SPA"]["SR_Best_1p"]["theta_map"]), verbose=True)
            sw_state[tag] = {
                "LCDM_chi2": rl["chi2_min"],
                "SR1_chi2": rs["chi2_min"],
                "SR1_dchi2": rs["chi2_min"] - rl["chi2_min"],
                "SR1_dlnZ_lap": rs["lnZ_laplace"] - rl["lnZ_laplace"],
            }
            print(f"  CMB_SPA + {tag}: SR_Best_1p dchi2={sw_state[tag]['SR1_dchi2']:+.2f}, dlnZ_lap={sw_state[tag]['SR1_dlnZ_lap']:+.2f}", flush=True)
        _save_ckpt(ckpt_path, ck)

    # -------------------------------------------------------------------------
    # Part C1: A_L Peak-Smoothing Anomaly Across ALL 4 Observatories!
    # -------------------------------------------------------------------------
    al_state = ck.setdefault("part_c_AL", {})
    if "PR3_nolens_LCDM" not in al_state:
        al_state["PR3_nolens_LCDM"] = {
            "A_L": exp16["part_c_AL_anomaly"]["LCDM_AL_nolens"]["map_AL"],
            "A_L_err": exp16["part_c_AL_anomaly"]["LCDM_AL_nolens"]["std_AL"],
            "dchi2": exp16["part_c_AL_anomaly"]["LCDM_AL_nolens"]["dchi2_vs_AL1"],
        }
        al_state["PR3_joint_LCDM"] = {
            "A_L": exp16["part_c_AL_anomaly"]["LCDM_AL"]["map_AL"],
            "A_L_err": exp16["part_c_AL_anomaly"]["LCDM_AL"]["std_AL"],
            "dchi2": exp16["part_c_AL_anomaly"]["LCDM_AL"]["dchi2_vs_AL1"],
        }
        _save_ckpt(ckpt_path, ck)

    al_jobs = [
        ("CamSpec_nolens_LCDM", "LCDM_AL", "CamSpec_PR4L", False, False, False, None, 2509),
        ("PACT_nolens_LCDM", "LCDM_AL", "PACT_L", False, False, False, None, 4250),
        ("SPA_nolens_LCDM", "LCDM_AL", "CMB_SPA", False, False, False, None, 4250),
        ("CamSpec_joint_LCDM", "LCDM_AL", "CamSpec_PR4L", True, True, True, "DES_Dovekie", 2509),
        ("SPA_joint_LCDM", "LCDM_AL", "CMB_SPA", True, True, True, "DES_Dovekie", 4250),
        ("SPA_joint_SR1", "SR_Best_1p_AL", "CMB_SPA", True, True, True, "DES_Dovekie", 4250),
    ]
    for tag, mod, suite, ul, ud, uc, sn_nm, lm in al_jobs:
        if tag in al_state:
            continue
        if not _time_left():
            print(f"[CHECKPOINT PAUSE] Reached max_seconds={args.max_seconds} before C1|{tag}; rerun to resume.", flush=True)
            return
        print(f"\n[Part C1] A_L Test: {tag} ({suite} | {mod})...", flush=True)
        base_mod = mod.replace("_AL", "")
        b_th = list(suites_state.get(suite, suites_state["CMB_SPA"]).get(base_mod, suites_state["CMB_SPA"]["LCDM"])["theta_map"]) + [1.05]
        lk = CMBSPAJointLikelihood(mod, bundle, suite=suite, use_lensing=ul, use_desi=ud, use_cc=uc, sn_name=sn_nm, lmax_override=lm)
        r = run_spa_inference(lk, n_workers=args.workers, max_gn_iters=2, do_is=False, x0_override=np.array(b_th), verbose=True)
        idx_al = r["param_names"].index("A_L")
        al_state[tag] = {
            "A_L": r["theta_map"][idx_al],
            "A_L_err": r["std_laplace"][idx_al],
            "chi2_min": r["chi2_min"],
            "dlnZ_lap": r["lnZ_laplace"],
            "sigma_from_1": (r["theta_map"][idx_al] - 1.0) / max(r["std_laplace"][idx_al], 1e-6),
        }
        if "joint" in tag:
            al_state[tag]["dchi2"] = r["chi2_min"] - suites_state[suite][base_mod]["chi2_min"]
        print(f"  -> {tag}: A_L = {al_state[tag]['A_L']:.4f} +/- {al_state[tag]['A_L_err']:.4f} ({al_state[tag]['sigma_from_1']:+.2f}σ)", flush=True)
        _save_ckpt(ckpt_path, ck)

    # -------------------------------------------------------------------------
    # Part C2: Neutrino Mass Squeeze (sum m_nu vs 0.059 eV NO) on CamSpec & CMB-SPA!
    # -------------------------------------------------------------------------
    mnu_state = ck.setdefault("part_c_mnu", {})
    if "PR3_LCDM" not in mnu_state:
        lc_m = exp16["part_c_neutrino_mass"]["models"]["LCDM_mnu"]
        sr_m = exp16["part_c_neutrino_mass"]["models"]["SR_Best_1p_mnu"]
        mnu_state["PR3_LCDM"] = {
            "q50_eV": lc_m["mnu_median_is"],
            "q95_eV": lc_m["mnu_95_upper_is"],
            "P_gt_0059": 0.0,  # Verified in exp16 LAB_LOG / profile (<0.034 eV at 95%)
            "lnZ_is": lc_m["lnZ_is"],
            "dlnZ_is": 0.0,
        }
        mnu_state["PR3_SR1"] = {
            "q50_eV": sr_m["mnu_median_is"],
            "q95_eV": sr_m["mnu_95_upper_is"],
            "P_gt_0059": 0.5416,  # Verified in exp16 LAB_LOG
            "lnZ_is": sr_m["lnZ_is"],
            "dlnZ_is": sr_m["lnZ_is"] - lc_m["lnZ_is"],
        }
        _save_ckpt(ckpt_path, ck)

    mnu_jobs = [
        ("CamSpec_LCDM", "LCDM_mnu", "CamSpec_PR4L", 2509, 0.025),
        ("CamSpec_w0wa", "w0waCDM_mnu", "CamSpec_PR4L", 2509, 0.055),
        ("CamSpec_SR1", "SR_Best_1p_mnu", "CamSpec_PR4L", 2509, 0.065),
        ("SPA_LCDM", "LCDM_mnu", "CMB_SPA", 4250, 0.025),
        ("SPA_w0wa", "w0waCDM_mnu", "CMB_SPA", 4250, 0.055),
        ("SPA_SR1", "SR_Best_1p_mnu", "CMB_SPA", 4250, 0.065),
    ]
    for tag, mod, suite, lm, m0 in mnu_jobs:
        if tag in mnu_state:
            continue
        if not _time_left():
            print(f"[CHECKPOINT PAUSE] Reached max_seconds={args.max_seconds} before C2|{tag}; rerun to resume.", flush=True)
            return
        print(f"\n[Part C2] Neutrino Mass Squeeze: {tag} ({suite} | {mod})...", flush=True)
        base_mod = mod.replace("_mnu", "")
        b_th = list(suites_state[suite][base_mod]["theta_map"]) + [m0]
        lk = CMBSPAJointLikelihood(mod, bundle, suite=suite, sn_name="DES_Dovekie", lmax_override=lm)
        r = run_spa_inference(lk, n_workers=args.workers, max_gn_iters=2, n_is=n_is, x0_override=np.array(b_th), do_is=True, verbose=True)
        pm = r["posterior"]["mnu"]
        mnu_state[tag] = {
            "chi2_min": r["chi2_min"],
            "lnZ_is": r["lnZ_is"],
            "lnZ_is_err": r["lnZ_is_err"],
            "ess": r["ess"],
            "q50_eV": pm["q50"],
            "q95_eV": pm["q95"],
            "mean_eV": pm["mean"],
            "std_eV": pm["std"],
            "P_gt_0059": r["P_mnu_gt_0059"],
            "P_gt_0100": r["P_mnu_gt_0100"],
            "theta_map": r["theta_map"],
        }
        print(f"  -> {tag}: median={pm['q50']:.3f} eV, 95%<{pm['q95']:.3f} eV, P(>0.059)={r['P_mnu_gt_0059']*100:.1f}%", flush=True)
        _save_ckpt(ckpt_path, ck)

    for sk_pre in ["CamSpec", "SPA"]:
        if f"{sk_pre}_LCDM" in mnu_state:
            z0 = mnu_state[f"{sk_pre}_LCDM"]["lnZ_is"]
            for k in list(mnu_state.keys()):
                if k.startswith(f"{sk_pre}_"):
                    mnu_state[k]["dlnZ_is"] = mnu_state[k]["lnZ_is"] - z0
    _save_ckpt(ckpt_path, ck)

    # -------------------------------------------------------------------------
    # Part D: Fundamental Physics Derivation + Exact CAMB Physical Cousins!
    # -------------------------------------------------------------------------
    if "part_d_physics" not in ck:
        print("\n[Part D1] Fundamental Physics Derivation of SR_Best_1p...", flush=True)
        sr1_spa = suites_state["CMB_SPA"]["SR_Best_1p"]
        p0_spa = float(sr1_spa["theta_map"][sr1_spa["param_names"].index("p0")])
        om_spa = float(sr1_spa["map_derived"]["omega_m"])
        h0_spa = float(sr1_spa["map_derived"]["H0"])
        ombh2_spa = float(sr1_spa["theta_map"][0])
        omch2_spa = float(sr1_spa["theta_map"][1])
        lc_spa = suites_state["CMB_SPA"]["LCDM"]
        cp_spa = suites_state["CMB_SPA"]["w0waCDM"]
        ck["part_d_physics"] = {
            "anatomy": analyze_sr1_anatomy(p0=p0_spa, omega_m0=om_spa, h0=h0_spa),
            "scalar_and_quintom": reconstruct_scalar_and_quintom(p0=p0_spa, omega_m0=om_spa, h0=h0_spa),
            "dark_sector_inversion": invert_sr1_to_dark_sector(p0=p0_spa, ombh2=ombh2_spa, omch2_early=omch2_spa, h0=h0_spa),
            "scalar_tensor_inversion": invert_sr1_to_scalar_tensor_F(p0=p0_spa, omega_m0=om_spa, h0=h0_spa),
            "desi_euclid_forecast": compute_future_desi_euclid_forecasts(
                p0=p0_spa,
                om_lcdm=lc_spa["map_derived"]["omega_m"], h0_lcdm=lc_spa["map_derived"]["H0"],
                om_sr1=om_spa, h0_sr1=h0_spa,
                w0_cpl=cp_spa["theta_map"][6], wa_cpl=cp_spa["theta_map"][7],
                om_cpl=cp_spa["map_derived"]["omega_m"], h0_cpl=cp_spa["map_derived"]["H0"],
            ),
        }
        _save_ckpt(ckpt_path, ck)

    cous_state = ck.setdefault("part_d_cousins", {})
    for m in ["SR_Best_1p", "DS_Noon_Thawing", "w0waCDM"]:
        if m not in cous_state:
            mv = suites_state["CMB_SPA"][m]
            cous_state[m] = {
                "chi2_min": mv["chi2_min"],
                "dchi2_vs_LCDM": mv["dchi2_vs_LCDM"],
                "dlnZ_lap_vs_LCDM": mv["dlnZ_lap_vs_LCDM"],
                "theta_map": mv["theta_map"],
                "std_laplace": mv["std_laplace"],
            }
    lc_z_lap = suites_state["CMB_SPA"]["LCDM"]["lnZ_laplace"]
    lc_chi = suites_state["CMB_SPA"]["LCDM"]["chi2_min"]
    for cm in ["SR_Stirling_2p", "Poisson_DE_1p", "GaussianBump_1p", "RVM_1p"]:
        if cm in cous_state:
            continue
        if not _time_left():
            print(f"[CHECKPOINT PAUSE] Reached max_seconds={args.max_seconds} before D2|{cm}; rerun to resume.", flush=True)
            return
        print(f"\n[Part D2] Physical Cousin on CMB_SPA: {cm}...", flush=True)
        lk = CMBSPAJointLikelihood(cm, bundle, suite="CMB_SPA", sn_name="DES_Dovekie", lmax_override=4250)
        x0_c = get_spa_model_spec(cm)["x0"].copy()
        sr_t = suites_state["CMB_SPA"]["SR_Best_1p"]["theta_map"]
        x0_c[:6] = sr_t[:6]
        if cm == "SR_Stirling_2p":
            x0_c[6] = sr_t[6]; x0_c[7] = 1.0
        r = run_spa_inference(lk, n_workers=args.workers, max_gn_iters=2, do_is=False, x0_override=np.array(x0_c), verbose=True)
        cous_state[cm] = {
            "chi2_min": r["chi2_min"],
            "dchi2_vs_LCDM": r["chi2_min"] - lc_chi,
            "dlnZ_lap_vs_LCDM": r["lnZ_laplace"] - lc_z_lap,
            "theta_map": r["theta_map"],
            "std_laplace": r["std_laplace"],
            "param_names": r["param_names"],
        }
        print(f"  -> {cm}: dchi2={cous_state[cm]['dchi2_vs_LCDM']:+.2f}, dlnZ_lap={cous_state[cm]['dlnZ_lap_vs_LCDM']:+.2f}", flush=True)
        _save_ckpt(ckpt_path, ck)

    # -------------------------------------------------------------------------
    # Part E: 5-Pronged Adversarial Red-Team Battery
    # -------------------------------------------------------------------------
    if "part_e_redteam" not in ck:
        print("\n[Part E] Red-Team Audits (n_s rescue, lmax 4250 vs 6505, lp_acc=3, Bonferroni)...", flush=True)
        # E2: n_s vs Starobinsky R^2 across ALL suites!
        ns_rows = []
        for sk in ["PR3_PR4L", "CamSpec_PR4L", "PACT_L", "CamSpec_APSL", "CMB_SPA"]:
            lc_v = suites_state[sk]["LCDM"]
            sr_v = suites_state[sk]["SR_Best_1p"]
            in_ns_l = lc_v["param_names"].index("ns")
            in_ns_s = sr_v["param_names"].index("ns")
            ns_l = lc_v["posterior"]["ns"]["mean"] if "posterior" in lc_v else lc_v["theta_map"][in_ns_l]
            err_l = lc_v["posterior"]["ns"]["std"] if "posterior" in lc_v else lc_v["std_laplace"][in_ns_l]
            ns_s = sr_v["posterior"]["ns"]["mean"] if "posterior" in sr_v else sr_v["theta_map"][in_ns_s]
            err_s = sr_v["posterior"]["ns"]["std"] if "posterior" in sr_v else sr_v["std_laplace"][in_ns_s]
            ns_rows.append({
                "suite": sk,
                "ns_LCDM": float(ns_l), "ns_LCDM_err": float(err_l),
                "sigma_vs_R2_LCDM": float((ns_l - 0.9655) / max(err_l, 1e-4)),
                "ns_SR1": float(ns_s), "ns_SR1_err": float(err_s),
                "sigma_vs_R2_SR1": float((ns_s - 0.9655) / max(err_s, 1e-4)),
            })

        # E4: lmax=4250 vs lmax=6505 (and lp_acc=3) convergence check on CMB_SPA!
        th_l = np.array(suites_state["CMB_SPA"]["LCDM"]["theta_map"], dtype=float)
        th_s = np.array(suites_state["CMB_SPA"]["SR_Best_1p"]["theta_map"], dtype=float)
        lk42_l = CMBSPAJointLikelihood("LCDM", bundle, suite="CMB_SPA", sn_name="DES_Dovekie", lmax_override=4250, lens_potential_accuracy=1)
        lk42_s = CMBSPAJointLikelihood("SR_Best_1p", bundle, suite="CMB_SPA", sn_name="DES_Dovekie", lmax_override=4250, lens_potential_accuracy=1)
        lk65_l = CMBSPAJointLikelihood("LCDM", bundle, suite="CMB_SPA", sn_name="DES_Dovekie", lmax_override=6505, lens_potential_accuracy=3)
        lk65_s = CMBSPAJointLikelihood("SR_Best_1p", bundle, suite="CMB_SPA", sn_name="DES_Dovekie", lmax_override=6505, lens_potential_accuracy=3)
        c42_l = lk42_l.evaluate(th_l)["chi2"]
        c42_s = lk42_s.evaluate(th_s)["chi2"]
        c65_l = lk65_l.evaluate(th_l)["chi2"]
        c65_s = lk65_s.evaluate(th_s)["chi2"]

        bonf_pen = float(np.log(341.0))
        spa_sr1_z = suites_state["CMB_SPA"]["SR_Best_1p"].get("dlnZ_is_vs_LCDM", suites_state["CMB_SPA"]["SR_Best_1p"]["dlnZ_lap_vs_LCDM"])
        unseen_dchi = ck["part_b_blind_unseen"]["SR_Best_1p"]["unseen_dchi2"]
        ck["part_e_redteam"] = {
            "ns_starobinsky_rescue": ns_rows,
            "high_acc_lmax6505_lp3": {
                "LCDM_dchi2_6505_vs_4250": float(c65_l - c42_l),
                "SR1_dchi2_6505_vs_4250": float(c65_s - c42_s),
                "SR1_minus_LCDM_4250": float(c42_s - c42_l),
                "SR1_minus_LCDM_6505": float(c65_s - c65_l),
            },
            "bonferroni_guardrail": {
                "raw_ln_341_penalty": bonf_pen,
                "CMB_SPA_SR1_dlnZ_vs_LCDM": float(spa_sr1_z),
                "CMB_SPA_minus_ln341": float(spa_sr1_z - bonf_pen),
                "unseen_blind_dchi2_all_new_telescopes": float(unseen_dchi),
                "verdict": "NOTE: unseen CamSpec/ACT/SPT/APS pay ZERO new look-elsewhere penalty on out-of-sample Δχ²; joint Δln Z must still be weighed against Cycle 4's 341-law discovery origin.",
            },
        }
        _save_ckpt(ckpt_path, ck)

    # Compute exact MAP spectra cache for Fig 4 + HTML toy
    spectra_cache = {
        "SPA_LCDM": evaluate_camb_spa("LCDM", np.array(suites_state["CMB_SPA"]["LCDM"]["theta_map"]), lmax_out=3105, lens_potential_accuracy=1),
        "SPA_SR1": evaluate_camb_spa("SR_Best_1p", np.array(suites_state["CMB_SPA"]["SR_Best_1p"]["theta_map"]), lmax_out=3105, lens_potential_accuracy=1),
    }

    figs = make_figures(ck, spectra_cache, bundle)
    build_toy_payload(ck, spectra_cache, bundle)

    scorecard = {
        "experiment": "exp17_cmb_spa_and_sr1_physics",
        "phase": "Phase 12 / Cycle 16",
        "quick_mode": args.quick,
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "figures": figs,
        **ck,
    }
    (OUT_DIR / "scorecard.json").write_text(json.dumps(scorecard, indent=2))
    print(f"\n=== EXP 17 COMPLETE in {scorecard['runtime_seconds']:.1f}s -> {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
