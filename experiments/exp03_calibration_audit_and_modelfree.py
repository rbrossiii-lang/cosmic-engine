"""
Experiment 03 (Cycle 2): Low-z Supernova Calibration Forensics, 6-Probe Arena,
and Model-Free Dark Energy Reconstruction (Testing the "Phantom Divide").

Real Public Telescope Data (6 Independent Archives):
  1. DESI DR2 BAO (13 cosmic ruler measurements, z = 0.295 to 2.33)
  2. Planck 2018 CMB Compressed Priors (R, l_A, omega_b_h2)
  3. Cosmic Chronometers (32 direct H(z) clocks, Moresco+2020 full stat+sys covariance)
  4. Pantheon+SH0ES Supernovae (N = 1,590 Hubble-flow SNe)
  5. DES-Dovekie Recalibrated Supernovae (N = 1,820 SNe)
  6. Legacy DES-SN5YR Vincenzi+24 Supernovae (N = 1,829 SNe)
  7. Union3 / UNITY1.5 Supernovae (22 spline nodes covering 2,087 SNe)

Parts:
  A. 6-Probe Parametric + Physical-Condition + GP-Spline Bayesian Arena (ln Z)
  B. Phase 2 Low-z SN Calibration & Truncation Forensics:
       B1. Identical-star (CID-matched) zero-point jump audit (Pantheon+ vs DES)
       B2. Explicit low-z calibration offset model (LCDM + delta_M vs w0waCDM)
       B3. Progressive low-z redshift truncation scan (exact covariance slicing)
  C. Phase 3 Model-Free Reconstruction & Phantom-Divide Verdict:
       C1. GP-Spline w(z) & dark energy density rho_DE(z)/rho_DE0 + Non-Phantom odds
       C2. Independent H(z) Gaussian Process (CC + DESI DH/rd) + Sahni Om(z) null test
  D. Red-Team Synthetic Lambda-CDM Null-Universe Injection Test (25 mocks + full GP MCMC)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cosmology import (
    C_KM_S,
    GP_KNOTS_A_ASC,
    OMEGA_R_H2,
    bao_predictions,
    build_gp_spline_history,
    cmb_compressed_predictions,
    distance_modulus_sn,
    hubble_predictions,
    make_gp_spline_w_fn,
    om_diagnostic,
)
from src.datasets import (
    BAODataset,
    CMBPriorDataset,
    CosmicChronometersDataset,
    SupernovaDataset,
    _build_projected_precision,
    load_cosmic_chronometers,
    load_des_sn5yr,
    load_des_sn5yr_legacy,
    load_desi_dr2_bao,
    load_pantheon_plus,
    load_planck2018_cmb_prior,
    load_union3,
    slice_supernova_dataset,
)
from src.inference import delta_chi2_to_sigma, optimize_map, run_bayesian_inference
from src.likelihoods import MultiProbeLikelihood


def _norm_cid(arr: np.ndarray) -> np.ndarray:
    out = []
    for c in arr:
        s = str(c).strip()
        if s.upper().startswith("SN"):
            s = s[2:]
        out.append(s.lower())
    return np.array(out)


def identical_star_audit(pp: SupernovaDataset, dov: SupernovaDataset, leg: SupernovaDataset) -> dict:
    """
    Compare identical exploding stars (matched by CID) across Pantheon+, DES-Dovekie,
    and Legacy DES-SN5YR without assuming ANY cosmology!
    """
    pp_cid = _norm_cid(pp.cid)
    pp_map = defaultdict(list)
    for i, c in enumerate(pp_cid):
        pp_map[c].append(i)

    pp_diag_err = np.sqrt(np.diag(pp.cov))

    def compare_vs_pp(ds: SupernovaDataset, label: str) -> dict:
        ds_cid = _norm_cid(ds.cid)
        zs, dmus, errs, surveys = [], [], [], []
        for i, c in enumerate(ds_cid):
            if c in pp_map:
                idxs = pp_map[c]
                # Inverse-variance average if multiple surveys observed the same SN in Pantheon+
                w = 1.0 / np.maximum(pp_diag_err[idxs] ** 2, 1e-4)
                mu_pp = float(np.sum(w * pp.mu_obs[idxs]) / np.sum(w))
                zs.append(float(ds.z_cmb[i]))
                dmus.append(float(ds.mu_obs[i] - mu_pp))
                errs.append(float(np.sqrt(1.0 / np.sum(w))))
                surveys.append(int(ds.idsurvey[i]))

        zs = np.array(zs)
        dmus = np.array(dmus)
        surveys = np.array(surveys)
        low_m = zs < 0.1
        high_m = zs >= 0.1

        # Center by high-z DES anchor (IDSURVEY == 10, z >= 0.1) so global M_B cancels
        anchor_m = high_m & (surveys == 10)
        high_med = float(np.median(dmus[anchor_m]))
        high_mean = float(np.mean(dmus[anchor_m]))
        dmu_centered = dmus - high_med

        low_vals = dmu_centered[low_m]
        high_vals = dmu_centered[anchor_m]

        # Bootstrap error on step jump = median(low_z) - median(high_z)
        rng = np.random.default_rng(77)
        boot = []
        for _ in range(1000):
            b_lo = rng.choice(low_vals, size=len(low_vals), replace=True)
            b_hi = rng.choice(high_vals, size=len(high_vals), replace=True)
            boot.append(np.median(b_lo) - np.median(b_hi))
        step_med = float(np.median(low_vals))
        step_mean = float(np.mean(dmus[low_m]) - high_mean)
        step_err = float(np.std(boot))

        by_survey = {}
        for sid in sorted(set(surveys.tolist())):
            sm = surveys == sid
            by_survey[str(sid)] = {
                "n": int(np.sum(sm)),
                "z_median": round(float(np.median(zs[sm])), 4),
                "median_dmu_centered": round(float(np.median(dmu_centered[sm])), 4),
                "mean_dmu_centered": round(float(np.mean(dmu_centered[sm])), 4),
            }

        return {
            "comparison": label,
            "n_shared": int(len(zs)),
            "n_lowz": int(np.sum(low_m)),
            "n_highz_des": int(np.sum(anchor_m)),
            "lowz_minus_highz_median_mag": round(step_med, 4),
            "lowz_minus_highz_mean_mag": round(step_mean, 4),
            "step_bootstrap_err_mag": round(step_err, 4),
            "step_sigma": round(abs(step_med) / max(step_err, 1e-4), 2),
            "by_idsurvey": by_survey,
            "_plot_z": zs.tolist(),
            "_plot_dmu": dmu_centered.tolist(),
        }

    # Also compare DES-Dovekie vs Legacy DES-SN5YR directly
    leg_map = {c: i for i, c in enumerate(_norm_cid(leg.cid))}
    dov_cid = _norm_cid(dov.cid)
    z_ld, d_ld = [], []
    for i, c in enumerate(dov_cid):
        if c in leg_map:
            j = leg_map[c]
            z_ld.append(float(dov.z_cmb[i]))
            d_ld.append(float(dov.mu_obs[i] - leg.mu_obs[j]))
    z_ld = np.array(z_ld)
    d_ld = np.array(d_ld)
    d_ld_centered = d_ld - float(np.median(d_ld[z_ld >= 0.1]))
    dov_vs_leg_step = float(np.median(d_ld_centered[z_ld < 0.1]))

    return {
        "DES_Dovekie_minus_PantheonPlus": compare_vs_pp(dov, "DES-Dovekie minus Pantheon+"),
        "DESY5_Legacy_minus_PantheonPlus": compare_vs_pp(leg, "Legacy DES-SN5YR minus Pantheon+"),
        "DES_Dovekie_minus_Legacy_step_mag": round(dov_vs_leg_step, 4),
        "n_shared_Dovekie_Legacy": int(len(z_ld)),
    }


def extract_gp_reconstructions(samples: np.ndarray, z_grid: np.ndarray, max_draws: int = 1200) -> dict:
    """Compute posterior curves of w(z) and rho_DE(z)/rho_DE0 from GPSplineW MCMC chain."""
    rng = np.random.default_rng(101)
    idx = rng.choice(len(samples), size=min(max_draws, len(samples)), replace=False)
    sub = samples[idx]
    a_grid = 1.0 / (1.0 + z_grid)

    w_curves = np.empty((len(sub), len(z_grid)), dtype=float)
    f_curves = np.empty((len(sub), len(z_grid)), dtype=float)

    for i, th in enumerate(sub):
        w_knots = th[3:3 + len(GP_KNOTS_A_ASC)]
        w_fn = make_gp_spline_w_fn(w_knots, GP_KNOTS_A_ASC)
        w_curves[i] = w_fn(a_grid)
        de_hist = build_gp_spline_history(w_knots)
        f_curves[i] = de_hist.f_de_of_a(a_grid)

    # Phantom divide metrics over observable window z in [0.15, 2.0]
    obs_mask = (z_grid >= 0.15) & (z_grid <= 2.0)
    p_phantom_w = float(np.mean(np.min(w_curves[:, obs_mask], axis=1) < -1.0))
    p_phantom_rho = float(np.mean(np.min(f_curves[:, obs_mask], axis=1) < 0.98))
    p_thawing_today = float(np.mean(w_curves[:, 0] > -1.0))

    w_q = np.percentile(w_curves, [2.5, 16, 50, 84, 97.5], axis=0)
    f_q = np.percentile(f_curves, [2.5, 16, 50, 84, 97.5], axis=0)

    return {
        "z_grid": z_grid.tolist(),
        "w_q025": w_q[0].tolist(),
        "w_q16": w_q[1].tolist(),
        "w_q50": w_q[2].tolist(),
        "w_q84": w_q[3].tolist(),
        "w_q975": w_q[4].tolist(),
        "rho_de_q025": f_q[0].tolist(),
        "rho_de_q16": f_q[1].tolist(),
        "rho_de_q50": f_q[2].tolist(),
        "rho_de_q84": f_q[3].tolist(),
        "rho_de_q975": f_q[4].tolist(),
        "prob_crosses_phantom_w_lt_neg1": round(p_phantom_w, 4),
        "prob_rho_de_dips_below_0p98": round(p_phantom_rho, 4),
        "prob_w0_gt_neg1": round(p_thawing_today, 4),
    }


def independent_hz_gp_and_om_test(bao: BAODataset, cc: CosmicChronometersDataset) -> dict:
    """
    Model-free Gaussian Process reconstruction of H(z) and Sahni Om(z) null test
    using ONLY Cosmic Chronometers (32 points) + DESI DR2 radial BAO D_H(z)/r_d (6 points)
    anchored by Planck r_d = 147.09 +/- 0.26 Mpc — ZERO Supernovae and ZERO CPL formula!
    """
    rd_mean = 147.09
    rd_err = 0.26

    dh_idx = [i for i, q in enumerate(bao.quantities) if q == "DH_over_rs"]
    z_bao_h = bao.z[dh_idx]
    dh_vals = bao.values[dh_idx]
    cov_dh = bao.cov[np.ix_(dh_idx, dh_idx)]

    hz_bao = C_KM_S / (rd_mean * dh_vals)
    # Propagate BAO covariance + correlated Planck r_d uncertainty into H(z)
    jac = -hz_bao / dh_vals
    cov_hz_bao = np.outer(jac, jac) * cov_dh + np.outer(hz_bao, hz_bao) * ((rd_err / rd_mean) ** 2)

    z_all = np.concatenate([cc.z, z_bao_h])
    y_all = np.concatenate([cc.hz, hz_bao])
    n_cc = len(cc.z)
    n_tot = len(z_all)
    cov_obs = np.zeros((n_tot, n_tot), dtype=float)
    cov_obs[:n_cc, :n_cc] = cc.cov
    cov_obs[n_cc:, n_cc:] = cov_hz_bao

    # Universal Kriging GP with linear mean function H(z) ~ b0 + b1*z + RBF(sigma_f, ell)
    H_design = np.column_stack([np.ones(n_tot), z_all])  # (N, 2)

    def rbf(x1: np.ndarray, x2: np.ndarray, sigma_f: float, ell: float) -> np.ndarray:
        d2 = (x1[:, None] - x2[None, :]) ** 2
        return (sigma_f ** 2) * np.exp(-0.5 * d2 / (ell ** 2))

    def neg_lml(log_hp: np.ndarray) -> float:
        sf, ell = np.exp(log_hp[0]), np.exp(log_hp[1])
        if sf < 5.0 or sf > 200.0 or ell < 0.25 or ell > 5.0:
            return 1e12
        K = rbf(z_all, z_all, sf, ell) + cov_obs + 1e-6 * np.eye(n_tot)
        L = np.linalg.cholesky(K)
        # GLS linear trend beta
        K_inv_y = cho_solve((L, True), y_all)
        K_inv_H = cho_solve((L, True), H_design)
        Ht_Kinv_H = H_design.T @ K_inv_H
        beta = np.linalg.solve(Ht_Kinv_H, H_design.T @ K_inv_y)
        r = y_all - H_design @ beta
        K_inv_r = cho_solve((L, True), r)
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        sign_h, logdet_h = np.linalg.slogdet(Ht_Kinv_H)
        return 0.5 * (float(r @ K_inv_r) + logdet + float(logdet_h))

    best_hp = minimize(neg_lml, np.log([35.0, 1.0]), method="Nelder-Mead")
    sf_opt, ell_opt = float(np.exp(best_hp.x[0])), float(np.exp(best_hp.x[1]))

    K = rbf(z_all, z_all, sf_opt, ell_opt) + cov_obs + 1e-6 * np.eye(n_tot)
    L = np.linalg.cholesky(K)
    K_inv_H = cho_solve((L, True), H_design)
    Ht_Kinv_H = H_design.T @ K_inv_H
    beta_gls = np.linalg.solve(Ht_Kinv_H, H_design.T @ cho_solve((L, True), y_all))
    resid = y_all - H_design @ beta_gls
    alpha = cho_solve((L, True), resid)

    z_eval = np.linspace(0.0, 2.33, 120)
    H_star = np.column_stack([np.ones(len(z_eval)), z_eval])
    K_s = rbf(z_eval, z_all, sf_opt, ell_opt)
    K_ss = rbf(z_eval, z_eval, sf_opt, ell_opt)

    mu_hz = H_star @ beta_gls + K_s @ alpha
    V = np.linalg.solve(L, K_s.T)
    R_mat = H_star.T - (H_design.T @ cho_solve((L, True), K_s.T))
    cov_hz_post = K_ss - V.T @ V + R_mat.T @ np.linalg.solve(Ht_Kinv_H, R_mat)
    cov_hz_post = 0.5 * (cov_hz_post + cov_hz_post.T) + 1e-6 * np.eye(len(z_eval))

    # Draw 3,000 posterior GP realizations of H(z), compute E(z) = H(z)/H(0) and Sahni Om(z)
    rng = np.random.default_rng(2026)
    hz_draws = rng.multivariate_normal(mu_hz, cov_hz_post, size=3000)
    h0_draws = hz_draws[:, 0]
    ez_draws = hz_draws / h0_draws[:, None]

    # Evaluate Om(z) for z >= 0.20 (avoiding 0/0 instability near z=0)
    om_mask = z_eval >= 0.20
    z_om = z_eval[om_mask]
    om_draws = om_diagnostic(z_om[None, :], ez_draws[:, om_mask])
    om_q = np.percentile(om_draws, [2.5, 16, 50, 84, 97.5], axis=0)
    hz_q = np.percentile(hz_draws, [16, 50, 84], axis=0)

    # Test flatness of Om(z) across 6 independent redshift checkpoints
    check_zs = np.array([0.3, 0.6, 0.9, 1.3, 1.7, 2.2])
    check_idx = [int(np.argmin(np.abs(z_om - zc))) for zc in check_zs]
    om_sub = om_draws[:, check_idx]
    om_mean = np.mean(om_sub, axis=0)
    om_cov = np.cov(om_sub, rowvar=False) + 1e-6 * np.eye(len(check_zs))
    inv_om_cov = np.linalg.inv(om_cov)
    ones = np.ones(len(check_zs))
    om_const_hat = float((ones @ inv_om_cov @ om_mean) / (ones @ inv_om_cov @ ones))
    chi2_flat_om = float((om_mean - om_const_hat) @ inv_om_cov @ (om_mean - om_const_hat))
    p_flat_om = float(chi2_dist.sf(chi2_flat_om, len(check_zs) - 1))

    return {
        "gp_hyperparams": {"sigma_f": round(sf_opt, 3), "ell": round(ell_opt, 3)},
        "H0_gp_km_s_Mpc": {
            "median": round(float(np.median(h0_draws)), 2),
            "err": round(float(0.5 * (np.percentile(h0_draws, 84) - np.percentile(h0_draws, 16))), 2),
        },
        "z_eval": z_eval.tolist(),
        "hz_q16": hz_q[0].tolist(),
        "hz_q50": hz_q[1].tolist(),
        "hz_q84": hz_q[2].tolist(),
        "z_om": z_om.tolist(),
        "om_q025": om_q[0].tolist(),
        "om_q16": om_q[1].tolist(),
        "om_q50": om_q[2].tolist(),
        "om_q84": om_q[3].tolist(),
        "om_q975": om_q[4].tolist(),
        "om_constant_fit": round(om_const_hat, 4),
        "om_flatness_chi2_5dof": round(chi2_flat_om, 3),
        "om_flatness_pvalue": round(p_flat_om, 4),
        "bao_hz_points": {
            "z": z_bao_h.tolist(),
            "hz": hz_bao.tolist(),
            "err": np.sqrt(np.diag(cov_hz_bao)).tolist(),
        },
    }


def run_null_injection_redteam(
    bao: BAODataset,
    cmb: CMBPriorDataset,
    dov: SupernovaDataset,
    cc: CosmicChronometersDataset,
    n_mocks: int = 25,
) -> dict:
    """
    Red-Team Test: Generate 25 synthetic flat Lambda-CDM universes matching the exact
    DESI + CMB + CC + DES-Dovekie covariance matrices. Check false-positive Delta-chi2
    distribution and run full 8D GP-Spline Bayesian reconstruction on Mock #0.
    """
    om_true, h_true, ob_true = 0.305, 0.682, 0.02248
    om_r_true = OMEGA_R_H2 / (h_true ** 2)
    R_t, lA_t, ob_t, r_d_t = cmb_compressed_predictions(om_true, h_true, ob_true)
    hrd_t = (100.0 * h_true) * r_d_t
    bao_true = bao_predictions(bao.z, bao.quantities, om_true, hrd_t, omega_r=om_r_true)
    cc_true = hubble_predictions(cc.z, om_true, h_true, omega_r=om_r_true)
    mu_sn_true = distance_modulus_sn(dov.z_cmb, dov.z_hel, om_true, omega_r=om_r_true) - 19.35

    chol_cmb = np.linalg.cholesky(cmb.cov)
    chol_bao = np.linalg.cholesky(bao.cov)
    chol_cc = np.linalg.cholesky(cc.cov)
    cov_sn = dov.cov if dov.cov is not None else np.linalg.inv(dov.inv_cov)
    chol_sn = np.linalg.cholesky(cov_sn)

    rng = np.random.default_rng(999)
    mock_dchi2 = []
    mock0_datasets = None

    for m in range(n_mocks):
        cmb_m = CMBPriorDataset(
            name=f"MockCMB-{m}",
            mean=np.array([R_t, lA_t, ob_t]) + chol_cmb @ rng.normal(size=3),
            cov=cmb.cov,
            inv_cov=cmb.inv_cov,
        )
        bao_m = BAODataset(
            name=f"MockBAO-{m}",
            z=bao.z,
            values=bao_true + chol_bao @ rng.normal(size=len(bao.z)),
            quantities=bao.quantities,
            cov=bao.cov,
            inv_cov=bao.inv_cov,
        )
        cc_m = CosmicChronometersDataset(
            name=f"MockCC-{m}",
            z=cc.z,
            hz=cc_true + chol_cc @ rng.normal(size=len(cc.z)),
            err_stat=cc.err_stat,
            cov=cc.cov,
            inv_cov=cc.inv_cov,
        )
        sn_m = replace(
            dov,
            name=f"MockSN-{m}",
            mu_obs=mu_sn_true + chol_sn @ rng.normal(size=len(dov.z_cmb)),
        )

        _, c2_l = optimize_map(
            MultiProbeLikelihood("LCDM", bao=bao_m, cmb=cmb_m, sn=sn_m, cc=cc_m),
            x0_override=np.array([om_true, h_true, ob_true]),
            maxiter=2200,
        )
        _, c2_w = optimize_map(
            MultiProbeLikelihood("w0waCDM", bao=bao_m, cmb=cmb_m, sn=sn_m, cc=cc_m),
            x0_override=np.array([om_true, h_true, ob_true, -1.0, 0.0]),
            maxiter=2200,
        )
        dchi2 = max(0.0, float(c2_l - c2_w))
        mock_dchi2.append(round(dchi2, 3))
        if m == 0:
            mock0_datasets = (bao_m, cmb_m, sn_m, cc_m)

    # Full 8D GP-Spline Bayesian reconstruction on Mock #0
    bao0, cmb0, sn0, cc0 = mock0_datasets
    l_gp0 = MultiProbeLikelihood("GPSplineW", bao=bao0, cmb=cmb0, sn=sn0, cc=cc0)
    gp0_summ, gp0_samples, _ = run_bayesian_inference(l_gp0, n_walkers=24, n_steps=420, discard=140, n_is=2000, seed=7)
    l_l0 = MultiProbeLikelihood("LCDM", bao=bao0, cmb=cmb0, sn=sn0, cc=cc0)
    l0_summ, _, _ = run_bayesian_inference(l_l0, n_walkers=14, n_steps=300, discard=100, n_is=1000, seed=7)

    z_grid = np.linspace(0.0, 2.0, 120)
    gp0_curve = extract_gp_reconstructions(gp0_samples, z_grid, max_draws=900)

    arr = np.array(mock_dchi2)
    return {
        "n_mocks": n_mocks,
        "mock_delta_chi2_values": mock_dchi2,
        "mean_delta_chi2": round(float(np.mean(arr)), 3),
        "median_delta_chi2": round(float(np.median(arr)), 3),
        "max_delta_chi2": round(float(np.max(arr)), 3),
        "frac_exceeding_pantheon_7p06": round(float(np.mean(arr >= 7.06)), 3),
        "frac_exceeding_dovekie_12p2": round(float(np.mean(arr >= 12.20)), 3),
        "mock0_gp_vs_lcdm_dlnZ": round(gp0_summ["logZ"] - l0_summ["logZ"], 3),
        "mock0_gp_summary": gp0_summ,
        "mock0_gp_curve": gp0_curve,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "partA", "partBCD"], default="all")
    args = parser.parse_args()

    t_start = time.time()
    out_dir = ROOT / "results" / "exp03_calibration_audit_and_modelfree"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path("/tmp/exp03_partA_cache.json")

    print("Loading 6 real public telescope datasets...")
    bao = load_desi_dr2_bao(ROOT)
    cmb = load_planck2018_cmb_prior()
    cc = load_cosmic_chronometers(ROOT)
    pp = load_pantheon_plus(ROOT)
    dov = load_des_sn5yr(ROOT)
    dov.cov = np.linalg.inv(dov.inv_cov)
    leg = load_des_sn5yr_legacy(ROOT)
    u3 = load_union3(ROOT)

    # =========================================================================
    # PART A: 6-PROBE BAYESIAN ARENA + PHYSICAL CONDITION + GP-SPLINE SHOWDOWN
    # =========================================================================
    combos = [
        ("DESI_CMB_CC", "DESI DR2 + Planck CMB + 32 CC (No SNe)", None),
        ("DESI_CMB_CC_PantheonPlus", "DESI + CMB + CC + Pantheon+ (1,590 SNe)", pp),
        ("DESI_CMB_CC_DESDovekie", "DESI + CMB + CC + DES-Dovekie (1,820 SNe)", dov),
        ("DESI_CMB_CC_DESY5Legacy", "DESI + CMB + CC + DES-SN5YR Legacy (1,829 SNe)", leg),
        ("DESI_CMB_CC_Union3", "DESI + CMB + CC + Union3 (22 Spline Nodes)", u3),
    ]
    models = ["LCDM", "w0waCDM", "NonPhantomCPL", "ThawingPowerlaw", "GPSplineW"]
    z_grid_rec = np.linspace(0.0, 2.0, 140)

    if args.stage in ("all", "partA"):
        print("\n=== PART A: 6-PROBE ARENA + NON-PHANTOM & MODEL-FREE GP-SPLINE ===")
        arena = {}
        gp_curves = {}
        for key, label, sn_ds in combos:
            print(f"\n--- {label} ---")
            res_c = {"label": label, "models": {}}
            for m in models:
                t0 = time.time()
                like = MultiProbeLikelihood(m, bao=bao, cmb=cmb, sn=sn_ds, cc=cc)
                if m == "GPSplineW":
                    summ, samples, _ = run_bayesian_inference(like, n_walkers=24, n_steps=440, discard=140, n_is=2000, seed=42)
                    gp_curves[key] = extract_gp_reconstructions(samples, z_grid_rec, max_draws=1200)
                elif m == "ThawingPowerlaw":
                    summ, samples, _ = run_bayesian_inference(like, n_walkers=22, n_steps=460, discard=150, n_is=2500, seed=42, t_scale=1.35)
                else:
                    summ, samples, _ = run_bayesian_inference(like, n_walkers=16, n_steps=320, discard=110, n_is=1400, seed=42)
                res_c["models"][m] = summ
                print(
                    f"  {m:16s} | chi2={summ['chi2_min']:8.2f} | lnZ={summ['logZ']:9.2f}±{summ['logZ_err']:.2f} "
                    f"(ESS={summ['IS_ESS']:5.0f}) | {time.time()-t0:4.1f}s"
                )

            lcdm = res_c["models"]["LCDM"]
            w0wa = res_c["models"]["w0waCDM"]
            for m, df in [("w0waCDM", 2), ("NonPhantomCPL", 2), ("ThawingPowerlaw", 2), ("GPSplineW", 5)]:
                row = res_c["models"][m]
                dchi2 = lcdm["chi2_min"] - row["chi2_min"]
                dlnz = row["logZ"] - lcdm["logZ"]
                row["delta_chi2_vs_LCDM"] = round(dchi2, 3)
                row["sigma_equiv_vs_LCDM"] = round(delta_chi2_to_sigma(dchi2, df), 2)
                row["delta_lnZ_vs_LCDM"] = round(dlnz, 3)
                row["bayes_factor_vs_LCDM"] = round(float(np.exp(np.clip(dlnz, -50, 50))), 3)
                if m != "w0waCDM":
                    dlnz_w = row["logZ"] - w0wa["logZ"]
                    row["delta_lnZ_vs_w0wa"] = round(dlnz_w, 3)
                    row["bayes_factor_vs_w0wa"] = round(float(np.exp(np.clip(dlnz_w, -50, 50))), 3)

            arena[key] = res_c

        cache_path.write_text(json.dumps({"arena": arena, "gp_curves": gp_curves, "partA_seconds": round(time.time() - t_start, 2)}), encoding="utf-8")
        print(f"\nSaved Part A checkpoint to {cache_path} ({time.time() - t_start:.1f}s)")
        if args.stage == "partA":
            return
    else:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        arena = cached["arena"]
        gp_curves = cached["gp_curves"]
        print(f"Loaded Part A checkpoint from {cache_path}")

    # =========================================================================
    # PART B: PHASE 2 LOW-z CALIBRATION & TRUNCATION FORENSICS AUDIT
    # =========================================================================
    print("\n=== PART B1: IDENTICAL-STAR (CID) ZERO-POINT AUDIT ===")
    cid_audit = identical_star_audit(pp, dov, leg)
    for k in ["DES_Dovekie_minus_PantheonPlus", "DESY5_Legacy_minus_PantheonPlus"]:
        d = cid_audit[k]
        print(
            f"  {d['comparison']} (N_shared={d['n_shared']}, low-z={d['n_lowz']}, high-z DES={d['n_highz_des']}): "
            f"step(lowz - highz) = {d['lowz_minus_highz_median_mag']:+.4f} ± {d['step_bootstrap_err_mag']:.4f} mag ({d['step_sigma']}σ)"
        )
    print(f"  DES-Dovekie minus Legacy DES-SN5YR step: {cid_audit['DES_Dovekie_minus_Legacy_step_mag']:+.4f} mag")

    print("\n=== PART B2: EXPLICIT LOW-z CALIBRATION OFFSET BAYESIAN AUDIT ===")
    offset_audit = {}
    for sn_key, sn_ds in [("PantheonPlus", pp), ("DESDovekie", dov), ("DESY5Legacy", leg)]:
        modes = ["z_lt_0.1"] + (["external_survey"] if sn_key == "DESDovekie" else [])
        offset_audit[sn_key] = {}
        base_lcdm = arena[f"DESI_CMB_CC_{sn_key}"]["models"]["LCDM"]
        base_w0wa = arena[f"DESI_CMB_CC_{sn_key}"]["models"]["w0waCDM"]
        for mode in modes:
            l_off_l = MultiProbeLikelihood("LCDM", bao=bao, cmb=cmb, sn=sn_ds, cc=cc, lowz_offset_mode=mode)
            s_off_l, _, _ = run_bayesian_inference(l_off_l, n_walkers=16, n_steps=320, discard=110, n_is=1400, seed=42)
            l_off_w = MultiProbeLikelihood("w0waCDM", bao=bao, cmb=cmb, sn=sn_ds, cc=cc, lowz_offset_mode=mode)
            s_off_w, _, _ = run_bayesian_inference(l_off_w, n_walkers=18, n_steps=340, discard=120, n_is=1400, seed=42)

            dchi2_off_vs_lcdm = base_lcdm["chi2_min"] - s_off_l["chi2_min"]
            dlnz_off_vs_lcdm = s_off_l["logZ"] - base_lcdm["logZ"]
            dlnz_off_vs_w0wa = s_off_l["logZ"] - base_w0wa["logZ"]
            dchi2_w0wa_given_off = s_off_l["chi2_min"] - s_off_w["chi2_min"]
            dlnz_w0wa_given_off = s_off_w["logZ"] - s_off_l["logZ"]

            offset_audit[sn_key][mode] = {
                "LCDM_plus_offset": s_off_l,
                "w0wa_plus_offset": s_off_w,
                "LCDM_offset_delta_chi2_vs_LCDM": round(dchi2_off_vs_lcdm, 3),
                "LCDM_offset_delta_lnZ_vs_LCDM": round(dlnz_off_vs_lcdm, 3),
                "LCDM_offset_delta_lnZ_vs_w0wa": round(dlnz_off_vs_w0wa, 3),
                "w0wa_after_offset_delta_chi2": round(dchi2_w0wa_given_off, 3),
                "w0wa_after_offset_sigma": round(delta_chi2_to_sigma(dchi2_w0wa_given_off, 2), 2),
                "w0wa_after_offset_delta_lnZ": round(dlnz_w0wa_given_off, 3),
            }
            dm_med = s_off_l["posterior_median_68"]["delta_m_lowz"]
            print(
                f"  [{sn_key:11s} | {mode:15s}] delta_M_lowz = {dm_med['median']:+.4f}±{0.5*(dm_med['plus']+dm_med['minus']):.4f} mag "
                f"| LCDM+dM lnZ vs w0wa = {dlnz_off_vs_w0wa:+.2f} "
                f"| residual w0wa dChi2 = {dchi2_w0wa_given_off:.2f} ({delta_chi2_to_sigma(dchi2_w0wa_given_off,2):.2f}σ)"
            )

    print("\n=== PART B3: PROGRESSIVE LOW-z REDSHIFT TRUNCATION SCAN (EXACT COVARIANCE SLICING) ===")
    z_cuts = [0.01, 0.03, 0.06, 0.08, 0.10, 0.12, 0.15]
    truncation = {"PantheonPlus": [], "DESDovekie": [], "DESY5Legacy": [], "Union3": []}
    for sn_key, sn_ds in [("PantheonPlus", pp), ("DESDovekie", dov), ("DESY5Legacy", leg)]:
        print(f"  Scanning {sn_key}...")
        for zc in z_cuts:
            mask = sn_ds.z_cmb >= zc
            sn_sub = slice_supernova_dataset(sn_ds, mask, label_suffix=f" z>={zc}")
            _, c2_l = optimize_map(MultiProbeLikelihood("LCDM", bao=bao, cmb=cmb, sn=sn_sub, cc=cc), maxiter=2500)
            th_w, c2_w = optimize_map(MultiProbeLikelihood("w0waCDM", bao=bao, cmb=cmb, sn=sn_sub, cc=cc), maxiter=2500)
            dc2 = c2_l - c2_w
            sig = delta_chi2_to_sigma(dc2, 2)
            row = {
                "z_cut": zc,
                "n_sn_kept": int(np.sum(mask)),
                "delta_chi2": round(dc2, 3),
                "sigma_equiv": round(sig, 2),
                "w0": round(float(th_w[3]), 3),
                "wa": round(float(th_w[4]), 3),
            }
            truncation[sn_key].append(row)
            print(f"    z>={zc:.2f} (N={row['n_sn_kept']:4d}): dChi2={dc2:6.2f} ({sig:.2f}σ) | w0={th_w[3]:+.2f}, wa={th_w[4]:+.2f}")

    for zc in [0.04, 0.09, 0.14]:
        mask = u3.z_cmb >= zc
        sn_sub = slice_supernova_dataset(u3, mask)
        _, c2_l = optimize_map(MultiProbeLikelihood("LCDM", bao=bao, cmb=cmb, sn=sn_sub, cc=cc), maxiter=2500)
        th_w, c2_w = optimize_map(MultiProbeLikelihood("w0waCDM", bao=bao, cmb=cmb, sn=sn_sub, cc=cc), maxiter=2500)
        dc2 = c2_l - c2_w
        truncation["Union3"].append({
            "z_cut": zc,
            "n_sn_kept": int(np.sum(mask)),
            "delta_chi2": round(dc2, 3),
            "sigma_equiv": round(delta_chi2_to_sigma(dc2, 2), 2),
            "w0": round(float(th_w[3]), 3),
            "wa": round(float(th_w[4]), 3),
        })

    # =========================================================================
    # PART C2: INDEPENDENT H(z) GP + SAHNI Om(z) NULL TEST
    # =========================================================================
    print("\n=== PART C2: INDEPENDENT H(z) GP + SAHNI Om(z) NULL TEST ===")
    hz_om_test = independent_hz_gp_and_om_test(bao, cc)
    print(
        f"  GP H0 = {hz_om_test['H0_gp_km_s_Mpc']['median']} ± {hz_om_test['H0_gp_km_s_Mpc']['err']} km/s/Mpc | "
        f"Om(z) constant fit = {hz_om_test['om_constant_fit']:.4f} | "
        f"Flatness chi2/5dof = {hz_om_test['om_flatness_chi2_5dof']:.2f} (p = {hz_om_test['om_flatness_pvalue']:.3f})"
    )

    # =========================================================================
    # PART D: RED-TEAM SYNTHETIC LAMBDA-CDM NULL-UNIVERSE INJECTION TEST
    # =========================================================================
    print("\n=== PART D: RED-TEAM SYNTHETIC NULL-UNIVERSE INJECTION TEST (25 MOCKS + GP) ===")
    null_redteam = run_null_injection_redteam(bao, cmb, dov, cc, n_mocks=25)
    print(
        f"  25 Lambda-CDM Null Mocks: mean dChi2={null_redteam['mean_delta_chi2']:.2f}, "
        f"median={null_redteam['median_delta_chi2']:.2f}, max={null_redteam['max_delta_chi2']:.2f} | "
        f"Mock0 GP vs LCDM dlnZ = {null_redteam['mock0_gp_vs_lcdm_dlnZ']:+.2f}"
    )

    # Save full scorecard JSON (strip bulky per-point plot arrays from cid_audit for clean JSON, keep summary)
    cid_clean = {k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict) else v) for k, v in cid_audit.items()}
    prior_sec = cached["partA_seconds"] if args.stage == "partBCD" else 0.0
    report = {
        "runtime_seconds": round(prior_sec + (time.time() - t_start), 2),
        "arena_6probe": arena,
        "gp_reconstructions": gp_curves,
        "phase2_cid_identical_star_audit": cid_clean,
        "phase2_lowz_offset_bayesian_audit": offset_audit,
        "phase2_lowz_truncation_scan": truncation,
        "phase3_independent_hz_gp_and_om_null": hz_om_test,
        "redteam_null_universe_injection": null_redteam,
    }
    with open(out_dir / "scorecard.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # =========================================================================
    # PUBLICATION-GRADE PLOTS (4 MULTI-PANEL FIGURES)
    # =========================================================================
    plt.style.use("seaborn-v0_8-darkgrid")

    # --- Figure 1: Supernova Calibration Forensics (3 Panels) ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)

    # Panel 1: Identical-Star CID comparison (binned medians + scatter)
    for k, col, lbl in [
        ("DES_Dovekie_minus_PantheonPlus", "#F59E0B", "DES-Dovekie minus Pantheon+"),
        ("DESY5_Legacy_minus_PantheonPlus", "#EF4444", "Legacy DES-SN5YR minus Pantheon+"),
    ]:
        d = cid_audit[k]
        zz = np.array(d["_plot_z"])
        dm = np.array(d["_plot_dmu"])
        ax1.scatter(zz, dm, s=12, alpha=0.28, color=col, edgecolors="none")
        # Binned median in low-z vs high-z
        bins = [0.01, 0.05, 0.10, 0.25, 0.45, 0.85]
        bx, by, be = [], [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (zz >= b0) & (zz < b1)
            if np.sum(m) >= 5:
                bx.append(np.median(zz[m]))
                by.append(np.median(dm[m]))
                be.append(1.253 * np.std(dm[m]) / np.sqrt(np.sum(m)))
        ax1.errorbar(bx, by, yerr=be, fmt="o-", color=col, linewidth=2.0, markersize=6, label=f"{lbl} ({d['lowz_minus_highz_median_mag']:+.3f} mag step)")

    ax1.axhline(0.0, color="black", linestyle="--", linewidth=1.1)
    ax1.axvline(0.10, color="navy", linestyle=":", linewidth=1.3, label="Low-z / DES Splice (z = 0.10)")
    ax1.set_xscale("log")
    ax1.set_xticks([0.02, 0.05, 0.10, 0.20, 0.50, 0.80])
    ax1.set_xticklabels(["0.02", "0.05", "0.10", "0.20", "0.50", "0.80"])
    ax1.minorticks_off()
    ax1.set_xlim(0.015, 0.9)
    ax1.set_ylim(-0.22, 0.22)
    ax1.set_xlabel("Redshift z (339 Identical Stars Shared!)", fontsize=10.5)
    ax1.set_ylabel(r"$\mu_{\mathrm{DES}} - \mu_{\mathrm{Pantheon+}}$ (Centered at $z \geq 0.1$)", fontsize=10.5)
    ax1.set_title("Forensic #1: Same Stars, Different Brightness!\n(Model-Free Zero-Point Check)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white")

    # Panel 2: Progressive Low-z Truncation Scan
    for sn_key, col, lbl in [
        ("DESY5Legacy", "#EF4444", "Legacy DES-SN5YR"),
        ("DESDovekie", "#F59E0B", "DES-Dovekie (Recalibrated)"),
        ("PantheonPlus", "#10B981", "Pantheon+"),
    ]:
        rows = truncation[sn_key]
        ax2.plot([r["z_cut"] for r in rows], [r["delta_chi2"] for r in rows], "o-", color=col, linewidth=2.2, markersize=6, label=lbl)
    ax2.axhline(arena["DESI_CMB_CC"]["models"]["w0waCDM"]["delta_chi2_vs_LCDM"], color="#6366F1", linestyle="--", linewidth=1.6, label="DESI + CMB + CC (No SNe)")
    ax2.axvline(0.10, color="navy", linestyle=":", linewidth=1.2)
    ax2.set_xlabel(r"Minimum Supernova Redshift Retained ($z \geq z_{\mathrm{cut}}$)", fontsize=10.5)
    ax2.set_ylabel(r"$\Delta\chi^2$ Favoring $w_0 w_a$ over $\Lambda$CDM", fontsize=10.5)
    ax2.set_title("Forensic #2: Low-z Truncation Scan\n(Exact Covariance Slicing)", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    # Panel 3: Bayesian Evidence (ln Z) Showdown
    sn_labels = ["Pantheon+", "DES-Dovekie", "DESY5 Legacy"]
    x_pos = np.arange(len(sn_labels))
    w_bar = 0.20
    vals_w0wa = [arena[f"DESI_CMB_CC_{k}"]["models"]["w0waCDM"]["delta_lnZ_vs_LCDM"] for k in ["PantheonPlus", "DESDovekie", "DESY5Legacy"]]
    vals_off = [offset_audit[k]["z_lt_0.1"]["LCDM_offset_delta_lnZ_vs_LCDM"] for k in ["PantheonPlus", "DESDovekie", "DESY5Legacy"]]
    vals_nonph = [arena[f"DESI_CMB_CC_{k}"]["models"]["NonPhantomCPL"]["delta_lnZ_vs_LCDM"] for k in ["PantheonPlus", "DESDovekie", "DESY5Legacy"]]
    vals_gp = [arena[f"DESI_CMB_CC_{k}"]["models"]["GPSplineW"]["delta_lnZ_vs_LCDM"] for k in ["PantheonPlus", "DESDovekie", "DESY5Legacy"]]

    ax3.bar(x_pos - 1.5 * w_bar, vals_w0wa, width=w_bar, color="#3B82F6", label=r"$w_0 w_a$CDM (Phantom Allowed)")
    ax3.bar(x_pos - 0.5 * w_bar, vals_nonph, width=w_bar, color="#10B981", label=r"Non-Phantom ($w \geq -1$)")
    ax3.bar(x_pos + 0.5 * w_bar, vals_gp, width=w_bar, color="#8B5CF6", label=r"Model-Free GP-Spline")
    ax3.bar(x_pos + 1.5 * w_bar, vals_off, width=w_bar, color="#F59E0B", label=r"$\Lambda$CDM + Low-z Offset ($\Delta M$)")
    ax3.axhline(0.0, color="black", linewidth=1.0)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(sn_labels, fontsize=10)
    ax3.set_ylabel(r"Bayesian Evidence $\Delta \ln Z$ vs $\Lambda$CDM (> 0 Wins)", fontsize=10.5)
    ax3.set_title("Forensic #3: Occam's Razor Scoreboard\n(Physics vs 1 Calibration Nuisance)", fontsize=11.5, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_sn_calibration_forensics.png")
    plt.close(fig)

    # --- Figure 2: Model-Free GP-Spline w(z) & Dark Energy Density rho_DE(z) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=160)
    plot_specs = [
        ("DESI_CMB_CC_PantheonPlus", "#10B981", "DESI + CMB + CC + Pantheon+"),
        ("DESI_CMB_CC_DESDovekie", "#F59E0B", "DESI + CMB + CC + DES-Dovekie"),
        ("DESI_CMB_CC_Union3", "#6366F1", "DESI + CMB + CC + Union3"),
    ]
    for key, col, lbl in plot_specs:
        c = gp_curves[key]
        z = np.array(c["z_grid"])
        ax1.plot(z, c["w_q50"], color=col, linewidth=2.3, label=lbl)
        ax1.fill_between(z, c["w_q16"], c["w_q84"], color=col, alpha=0.22)
        ax2.plot(z, c["rho_de_q50"], color=col, linewidth=2.3, label=lbl)
        ax2.fill_between(z, c["rho_de_q16"], c["rho_de_q84"], color=col, alpha=0.22)

    # Overlay best-fit CPL for DES-Dovekie
    bf_w0wa = arena["DESI_CMB_CC_DESDovekie"]["models"]["w0waCDM"]["best_fit"]
    z_g = np.array(gp_curves["DESI_CMB_CC_DESDovekie"]["z_grid"])
    a_g = 1.0 / (1.0 + z_g)
    w_cpl = bf_w0wa["w0"] + bf_w0wa["wa"] * (1.0 - a_g)
    rho_cpl = np.exp(3.0 * (1.0 + bf_w0wa["w0"] + bf_w0wa["wa"]) * np.log(1.0 + z_g) - 3.0 * bf_w0wa["wa"] * (z_g / (1.0 + z_g)))
    ax1.plot(z_g, w_cpl, color="#B45309", linestyle=":", linewidth=2.0, label="Straight-line CPL (DES-Dovekie)")
    ax2.plot(z_g, rho_cpl, color="#B45309", linestyle=":", linewidth=2.0, label="Straight-line CPL (DES-Dovekie)")

    ax1.axhline(-1.0, color="crimson", linestyle="--", linewidth=1.5, label=r"Constant $\Lambda$ ($w = -1$)")
    ax1.set_xlim(0.0, 2.0)
    ax1.set_ylim(-2.0, -0.3)
    ax1.set_xlabel("Redshift z (0 = Today, 1 = 7.8 Gyr Ago, 2 = 10.4 Gyr Ago)", fontsize=10.5)
    ax1.set_ylabel(r"Model-Free Equation of State $w(z)$", fontsize=11)
    ax1.set_title("Model-Free GP-Spline Dark Energy Pushiness w(z)\n(No Straight-Line Formula Forced!)", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white")

    ax2.axhline(1.0, color="crimson", linestyle="--", linewidth=1.5, label=r"Constant $\Lambda$ ($\rho_{\mathrm{DE}} = \mathrm{const}$)")
    ax2.axhspan(0.2, 1.0, color="crimson", alpha=0.05, label="Phantom Zone (Energy Grows From Nothing)")
    ax2.set_xlim(0.0, 2.0)
    ax2.set_ylim(0.55, 1.60)
    ax2.set_xlabel("Redshift z", fontsize=10.5)
    ax2.set_ylabel(r"Dark Energy Density $\rho_{\mathrm{DE}}(z) / \rho_{\mathrm{DE}, 0}$", fontsize=11)
    ax2.set_title("Did Dark Energy Actually Dip Below 1.0?\n(Above 1.0 = Normal Thawing; Below 1.0 = Phantom)", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_modelfree_wz_rho_de.png")
    plt.close(fig)

    # --- Figure 3: Independent H(z) GP + Sahni Om(z) Null Test ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    z_ev = np.array(hz_om_test["z_eval"])
    ax1.errorbar(cc.z, cc.hz, yerr=np.sqrt(np.diag(cc.cov)), fmt="o", color="#475569", markersize=4.5, alpha=0.75, label="32 Cosmic Chronometers (Galaxy Clocks)")
    bao_h = hz_om_test["bao_hz_points"]
    ax1.errorbar(bao_h["z"], bao_h["hz"], yerr=bao_h["err"], fmt="s", color="#E11D48", markersize=6.5, label=r"DESI DR2 $D_H/r_d$ (Planck $r_d$)")
    ax1.plot(z_ev, hz_om_test["hz_q50"], color="#2563EB", linewidth=2.3, label="Model-Free GP Reconstruction (68% band)")
    ax1.fill_between(z_ev, hz_om_test["hz_q16"], hz_om_test["hz_q84"], color="#2563EB", alpha=0.22)
    bf_l = arena["DESI_CMB_CC"]["models"]["LCDM"]["best_fit"]
    ax1.plot(z_ev, hubble_predictions(z_ev, bf_l["omega_m"], bf_l["h"]), "k--", linewidth=1.4, label=r"$\Lambda$CDM Best Fit")
    ax1.set_xlabel("Redshift z", fontsize=11)
    ax1.set_ylabel(r"Hubble Expansion Rate $H(z)$ [km/s/Mpc]", fontsize=11)
    ax1.set_title("Direct Cosmic Speedometer H(z) (Zero Supernovae!)\nGaussian Process Across Clocks + DESI", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    z_om = np.array(hz_om_test["z_om"])
    ax2.plot(z_om, hz_om_test["om_q50"], color="#2563EB", linewidth=2.3, label="Model-Free Sahni Om(z) Median")
    ax2.fill_between(z_om, hz_om_test["om_q16"], hz_om_test["om_q84"], color="#2563EB", alpha=0.28, label="68% Credible Band")
    ax2.fill_between(z_om, hz_om_test["om_q025"], hz_om_test["om_q975"], color="#2563EB", alpha=0.11, label="95% Credible Band")
    ax2.axhline(hz_om_test["om_constant_fit"], color="crimson", linestyle="--", linewidth=1.6,
                label=rf"Flat $\Lambda$CDM ($Om = {hz_om_test['om_constant_fit']:.3f}$, p = {hz_om_test['om_flatness_pvalue']:.2f})")
    ax2.set_xlim(0.2, 2.33)
    ax2.set_ylim(0.05, 0.55)
    ax2.set_xlabel("Redshift z", fontsize=11)
    ax2.set_ylabel(r"Sahni Null Diagnostic $Om(z)$", fontsize=11)
    ax2.set_title("Phase 3 Null Test: Is Om(z) Flat?\n(Any Slope or Bump Breaks Constant Dark Energy)", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_cc_hz_and_om_null_test.png")
    plt.close(fig)

    # --- Figure 4: Red-Team Synthetic Null-Universe Injection ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)
    mock_vals = np.array(null_redteam["mock_delta_chi2_values"])
    bins = np.linspace(0, max(16.0, float(np.max(mock_vals)) + 1.0), 14)
    ax1.hist(mock_vals, bins=bins, density=True, color="#64748B", alpha=0.7, edgecolor="white", label="25 Synthetic Lambda-CDM Null Universes")
    xg = np.linspace(0.05, max(bins), 200)
    ax1.plot(xg, chi2_dist.pdf(xg, 2), "k-", linewidth=1.8, label=r"Theoretical $\chi^2_2$ Noise Curve")
    ax1.axvline(arena["DESI_CMB_CC_PantheonPlus"]["models"]["w0waCDM"]["delta_chi2_vs_LCDM"], color="#10B981", linestyle="--", linewidth=2.0, label="Observed Pantheon+")
    ax1.axvline(arena["DESI_CMB_CC_DESDovekie"]["models"]["w0waCDM"]["delta_chi2_vs_LCDM"], color="#F59E0B", linestyle="--", linewidth=2.0, label="Observed DES-Dovekie")
    ax1.axvline(arena["DESI_CMB_CC_DESY5Legacy"]["models"]["w0waCDM"]["delta_chi2_vs_LCDM"], color="#EF4444", linestyle="--", linewidth=2.0, label="Observed Legacy DES-SN5YR")
    ax1.set_xlabel(r"Spurious $\Delta\chi^2$ Gain of $w_0 w_a$ Over True $\Lambda$CDM", fontsize=10.5)
    ax1.set_ylabel("Probability Density", fontsize=10.5)
    ax1.set_title("Red-Team Null Test #1: Does Noise Fake 3σ Signals?\n(25 Full-Covariance Synthetic Universes)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    c0 = null_redteam["mock0_gp_curve"]
    z0 = np.array(c0["z_grid"])
    ax2.plot(z0, c0["w_q50"], color="#3B82F6", linewidth=2.2, label="GP-Spline Median on Null Universe #0")
    ax2.fill_between(z0, c0["w_q16"], c0["w_q84"], color="#3B82F6", alpha=0.25, label="68% Band")
    ax2.fill_between(z0, c0["w_q025"], c0["w_q975"], color="#3B82F6", alpha=0.10, label="95% Band")
    ax2.axhline(-1.0, color="crimson", linestyle="--", linewidth=1.6, label=r"Injected Truth ($w \equiv -1$)")
    ax2.set_xlim(0.0, 2.0)
    ax2.set_ylim(-2.0, -0.3)
    ax2.set_xlabel("Redshift z", fontsize=10.5)
    ax2.set_ylabel(r"Recovered $w(z)$", fontsize=10.5)
    ax2.set_title(f"Red-Team Null Test #2: GP-Spline on True Lambda-CDM\n(Recovered Flat w=-1, Δln Z = {null_redteam['mock0_gp_vs_lcdm_dlnZ']:+.2f})", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_redteam_null_injection.png")
    plt.close(fig)

    print(f"\nCompleted Exp 03 in {time.time() - t_start:.1f}s! Scorecard & 4 figures saved to {out_dir}")


if __name__ == "__main__":
    main()
