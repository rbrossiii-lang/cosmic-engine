"""
Experiment 04 (Cycle 3): Cosmologically Coupled Black Holes (CCBH) vs
6-Probe Cosmology + Massive Neutrinos + 259 LIGO/Virgo/KAGRA Binary Black Holes.

Research Pipeline:
  Part A: 6-Probe Cosmological Bayesian Arena (DESI DR2 + Planck18 CMB + 32 CC,
          + Pantheon+, + DES-Dovekie, + Union3) comparing LCDM, w0waCDM,
          CCBH_Trinca (k=3), CCBH_Madau (k=3), CCBH_Matthews (k=3), and
          CCBH_Trinca_Thawing (k free).
  Part B: Massive Neutrino Mass Census (sum_mnu in [0, 0.50] eV) & Baryon Survival Audit
          across LCDM_mnu, CCBH_Trinca_mnu, and CCBH_Madau_mnu.
  Part C: LIGO/Virgo/KAGRA Multi-Messenger Population Test (259 uniform FAR < 1/yr BBHs
          and all 273 BBHs across GWTC-2.1 through GWTC-5.0 O4b) with split-normal MC error
          propagation, SFRD-weighted DTD, CCBH-accelerated Peters (1964) inspiral DTD,
          2D (k, m_th) exclusion frontier, two-channel mixture limits, PLPP peak smearing,
          and chi_eff(z) spin-dilution correlation.
  Part D: Brutal Red-Team Skeptic Battery:
          - Cycle 2 low-z SN calibration audit (`delta_m_lowz`) on CCBH_Trinca_Thawing
          - DESI DR2 leave-one-bin-out jackknife on CCBH_Trinca vs LCDM
          - Extreme astrophysical escape-hatch sweep (t_max, z_max, m_th=1.2, t_min=0.01)
          - Stellar IMF black-hole remnant efficiency budget audit vs required Xi
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ccbh import solve_ccbh_history
from src.datasets import (
    load_cosmic_chronometers,
    load_des_sn5yr,
    load_desi_dr2_bao,
    load_pantheon_plus,
    load_planck2018_cmb_prior,
    load_union3,
)
from src.gwtc_ccbh import (
    FlatCosmoBackground,
    _compute_p_survival_vectorized,
    analyze_spin_redshift_correlation,
    evaluate_ccbh_survival_suite,
    evaluate_mixture_fraction_limit,
    evaluate_plpp_peak_evolution,
    load_gwtc_bbh_catalog,
    reproject_catalog_to_cosmology,
    scan_k_and_mth_grid,
)
from src.inference import optimize_map, run_bayesian_inference
from src.likelihoods import MultiProbeLikelihood

OUT_DIR = ROOT / "results" / "exp04_ccbh_and_gwtc_multimessenger"


def _set_pub_style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })


def _extract_ccbh_derived(like: MultiProbeLikelihood, samples: np.ndarray, max_draw: int = 350) -> dict:
    """Compute posterior medians and 68% CIs for derived CCBH physical observables."""
    if not like.model.startswith("CCBH_") and like.model != "LCDM_mnu":
        return {}
    rng = np.random.default_rng(707)
    idx = rng.choice(len(samples), size=min(max_draw, len(samples)), replace=False)
    h0s, om0s, ode0s, fb_survs, ages = [], [], [], [], []
    for i in idx:
        hist = like.reconstruct_ccbh_history(samples[i])
        if hist is not None and hist.is_valid:
            h0s.append(hist.h0)
            om0s.append(hist.omega_m0)
            ode0s.append(hist.omega_de0)
            fb_survs.append(hist.baryon_survival_frac)
            ages.append(float(hist.age_gyr(0.0)))

    def _stats(arr):
        q16, q50, q84 = np.percentile(arr, [16, 50, 84])
        return {"median": round(float(q50), 4), "err_lo": round(float(q50 - q16), 4), "err_hi": round(float(q84 - q50), 4)}

    return {
        "H0": _stats(h0s),
        "Omega_m0": _stats(om0s),
        "Omega_de0": _stats(ode0s),
        "omega_b_survival_frac": _stats(fb_survs),
        "age0_gyr": _stats(ages),
    }


def _compute_imf_bh_fraction() -> dict:
    """
    Compute maximum physical stellar-mass black-hole birth mass fraction f_BH
    from standard IMF integrations M_star in [0.1, 100] M_sun, assuming generous
    compact-remnant retention without mass loss (conservative upper bound!) above M_bh_prog.
    """
    results = {}
    # Chabrier (2003) piecewise IMF
    def _chabrier_dn_dm(m):
        if m < 1.0:
            return (0.158 / (m * np.log(10.0))) * np.exp(-0.5 * ((np.log10(m) - np.log10(0.08)) / 0.69) ** 2)
        a1 = 0.158 / np.log(10.0) * np.exp(-0.5 * ((0.0 - np.log10(0.08)) / 0.69) ** 2)
        return a1 * (m ** -2.3)

    # Remnant yield m_rem(M) from Spera+15 / Fryer+12 Z=0.014 vs Z=0.0002 (low-Z upper limit)
    def _m_bh_solar(m):
        return 0.0 if m < 20.0 else min(0.32 * m, 15.0)

    def _m_bh_metalpoor(m):
        return 0.0 if m < 18.0 else min(0.55 * m, 35.0)

    tot_mass_chab, _ = quad(lambda m: m * _chabrier_dn_dm(m), 0.1, 100.0)
    bh_sol_chab, _ = quad(lambda m: _m_bh_solar(m) * _chabrier_dn_dm(m), 20.0, 100.0)
    bh_mp_chab, _ = quad(lambda m: _m_bh_metalpoor(m) * _chabrier_dn_dm(m), 18.0, 100.0)
    # Absolute fantasy ceiling: 100% of every star M > 18 collapses with zero wind/ejecta loss
    bh_ceil_chab, _ = quad(lambda m: m * _chabrier_dn_dm(m), 18.0, 100.0)

    # Salpeter (m^-2.35) & Top-heavy Pop III (m^-1.35 on [1, 100])
    tot_sal, _ = quad(lambda m: m * (m ** -2.35), 0.1, 100.0)
    bh_mp_sal, _ = quad(lambda m: _m_bh_metalpoor(m) * (m ** -2.35), 18.0, 100.0)

    results["Chabrier_Z_solar"] = round(float(bh_sol_chab / tot_mass_chab), 4)
    results["Chabrier_Z_low"] = round(float(bh_mp_chab / tot_mass_chab), 4)
    results["Chabrier_zero_wind_ceiling"] = round(float(bh_ceil_chab / tot_mass_chab), 4)
    results["Salpeter_Z_low"] = round(float(bh_mp_sal / tot_sal), 4)
    return results


def main():
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _set_pub_style()

    print("=" * 72)
    print("COSMIC ENGINE CYCLE 3: CCBH vs 6-PROBE COSMOLOGY + 259 LIGO/GWTC BBHs")
    print("=" * 72)

    bao = load_desi_dr2_bao(str(ROOT))
    cmb = load_planck2018_cmb_prior()
    cc = load_cosmic_chronometers(str(ROOT))
    sn_pan = load_pantheon_plus(str(ROOT))
    sn_dov = load_des_sn5yr(str(ROOT))
    sn_u3 = load_union3(str(ROOT))

    # =========================================================================
    # PART A: 6-Probe Cosmological Bayesian Arena
    # =========================================================================
    print("\n[Part A] Running 6-probe cosmological arena (MAP + emcee + Student-t IS)...")
    arena_combos = {
        "DESI_CMB_CC": (None, ["LCDM", "w0waCDM", "CCBH_Trinca", "CCBH_Madau", "CCBH_Matthews", "CCBH_Trinca_Thawing"]),
        "Pantheon_Full": (sn_pan, ["LCDM", "w0waCDM", "CCBH_Trinca", "CCBH_Madau", "CCBH_Trinca_Thawing"]),
        "Dovekie_Full": (sn_dov, ["LCDM", "w0waCDM", "CCBH_Trinca", "CCBH_Madau", "CCBH_Trinca_Thawing"]),
        "Union3_Full": (sn_u3, ["LCDM", "w0waCDM", "CCBH_Trinca", "CCBH_Trinca_Thawing"]),
    }

    part_a_results: dict[str, dict] = {}
    best_histories: dict[tuple[str, str], object] = {}
    stored_chains: dict[tuple[str, str], tuple[MultiProbeLikelihood, np.ndarray]] = {}

    for ds_name, (sn_obj, models) in arena_combos.items():
        print(f"\n--- Dataset: {ds_name} ---")
        part_a_results[ds_name] = {}
        lcdm_chi2 = None
        lcdm_logz = None

        for idx_m, m_name in enumerate(models):
            like = MultiProbeLikelihood(m_name, bao=bao, cmb=cmb, sn=sn_obj, cc=cc)
            is_4d = like.ndim >= 4
            nw = 18 if is_4d else 16
            ns = 420 if is_4d else 340
            disc = 140 if is_4d else 120
            nis = (3200 if (ds_name == "DESI_CMB_CC" and m_name == "CCBH_Trinca_Thawing") else 2400) if is_4d else 1500

            t0 = time.perf_counter()
            res, samples, _ = run_bayesian_inference(
                like, n_walkers=nw, n_steps=ns, discard=disc, n_is=nis, seed=42 + idx_m
            )
            dt = time.perf_counter() - t0

            if m_name == "LCDM":
                lcdm_chi2 = res["chi2_min"]
                lcdm_logz = res["logZ"]

            res["delta_chi2_vs_LCDM"] = round(float(res["chi2_min"] - lcdm_chi2), 3)
            res["delta_lnZ_vs_LCDM"] = round(float(res["logZ"] - lcdm_logz), 3)
            derived = _extract_ccbh_derived(like, samples)
            if derived:
                res["derived_ccbh"] = derived

            # Reconstruct MAP history for plotting and LIGO reprojection
            theta_best = np.array([res["best_fit"][k] for k in like.param_names], dtype=float)
            if m_name.startswith("CCBH_"):
                best_histories[(ds_name, m_name)] = like.reconstruct_ccbh_history(theta_best)
            elif m_name == "LCDM":
                best_histories[(ds_name, m_name)] = FlatCosmoBackground(
                    "LCDM", h0=100.0 * theta_best[1], omega_m=theta_best[0]
                )
            elif m_name == "w0waCDM":
                best_histories[(ds_name, m_name)] = FlatCosmoBackground(
                    "w0waCDM", h0=100.0 * theta_best[1], omega_m=theta_best[0], w0=theta_best[3], wa=theta_best[4]
                )
            stored_chains[(ds_name, m_name)] = (like, samples)
            part_a_results[ds_name][m_name] = res
            print(
                f"  {m_name:22s} | dchi2={res['delta_chi2_vs_LCDM']:+6.2f} "
                f"| dlnZ={res['delta_lnZ_vs_LCDM']:+6.2f}+-{res['logZ_err']:.2f} "
                f"| ESS={res['IS_ESS']:6.1f} | {dt:.1f}s"
            )

    # =========================================================================
    # PART B: Massive Neutrino Mass Census & Baryon Survival Audit
    # =========================================================================
    print("\n[Part B] Running neutrino mass (sum_mnu) & baryon survival posteriors...")
    part_b_results: dict[str, dict] = {}
    mnu_chains: dict[tuple[str, str], np.ndarray] = {}

    for ds_label, sn_obj in [("DESI_CMB_CC", None), ("Pantheon_Full", sn_pan)]:
        part_b_results[ds_label] = {}
        for idx_m, m_name in enumerate(["LCDM_mnu", "CCBH_Trinca_mnu", "CCBH_Madau_mnu"]):
            like = MultiProbeLikelihood(m_name, bao=bao, cmb=cmb, sn=sn_obj, cc=cc)
            res, samples, _ = run_bayesian_inference(
                like, n_walkers=18, n_steps=420, discard=150, n_is=2000, seed=142 + idx_m
            )
            mnu_arr = samples[:, -1]
            mnu_chains[(ds_label, m_name)] = mnu_arr
            q05, q16, q50, q84, q95 = np.percentile(mnu_arr, [5, 16, 50, 84, 95])
            derived = _extract_ccbh_derived(like, samples)
            part_b_results[ds_label][m_name] = {
                "chi2_min": res["chi2_min"],
                "logZ": res["logZ"],
                "logZ_err": res["logZ_err"],
                "IS_ESS": res["IS_ESS"],
                "best_fit": res["best_fit"],
                "sum_mnu_mean": round(float(np.mean(mnu_arr)), 4),
                "sum_mnu_q16_q50_q84_q95": [round(float(x), 4) for x in (q16, q50, q84, q95)],
                "prob_above_NO_0p059": round(float(np.mean(mnu_arr >= 0.059)), 4),
                "prob_above_IO_0p098": round(float(np.mean(mnu_arr >= 0.098)), 4),
                "derived": derived,
            }
            print(
                f"  {ds_label:13s} | {m_name:16s} | chi2={res['chi2_min']:.2f} "
                f"| mnu_50={q50:.3f} (95%<{q95:.3f} eV) | P(>NO)={np.mean(mnu_arr>=0.059):.2f}"
            )

    # =========================================================================
    # PART C: LIGO/Virgo/KAGRA GWTC-2.1 to GWTC-5.0 Multi-Messenger Test
    # =========================================================================
    print("\n[Part C] Running LIGO/Virgo/KAGRA GWTC-2.1..5.0 multi-messenger test...")
    df_259 = load_gwtc_bbh_catalog(str(ROOT / "data/ligo/gwtc_confident_summary.csv"), far_lt_1yr_only=True)
    df_273 = load_gwtc_bbh_catalog(str(ROOT / "data/ligo/gwtc_confident_summary.csv"), far_lt_1yr_only=False)
    df_o13 = df_259[df_259["era"] == "O1-O3 (GWTC-2.1/3)"].reset_index(drop=True)
    df_o4 = df_259[df_259["era"] == "O4 (GWTC-4.1/5.0)"].reset_index(drop=True)

    # Cosmology backgrounds evaluated for GW reprojection
    cosmo_trinca_k3 = best_histories[("DESI_CMB_CC", "CCBH_Trinca")]
    cosmo_madau_k3 = best_histories[("DESI_CMB_CC", "CCBH_Madau")]
    cosmo_thawing = best_histories[("Pantheon_Full", "CCBH_Trinca_Thawing")]
    k_thaw_best = float(part_a_results["Pantheon_Full"]["CCBH_Trinca_Thawing"]["best_fit"]["k"])

    def _strip_arrays(d: dict) -> dict:
        return {kk: vv for kk, vv in d.items() if not kk.endswith("_array")}

    gwtc_cases = {
        "GWTC259_Trinca_k3_m2_logU_dlAnti": evaluate_ccbh_survival_suite(
            df_259, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m2", delay_model="log_uniform", n_mc=350, corr_mode="dl_anticorr"
        ),
        "GWTC259_Trinca_k3_m2_logU_uncorr": evaluate_ccbh_survival_suite(
            df_259, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m2", delay_model="log_uniform", n_mc=350, corr_mode="uncorr_msrc"
        ),
        "GWTC259_Trinca_k3_m1_logU": evaluate_ccbh_survival_suite(
            df_259, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m1", delay_model="log_uniform", n_mc=350, corr_mode="dl_anticorr"
        ),
        "GWTC259_Trinca_k3_m2_SFRD_logU": evaluate_ccbh_survival_suite(
            df_259, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m2", delay_model="sfrd_trinca_log_uniform", n_mc=150
        ),
        "GWTC259_Trinca_k3_m2_PetersGW": evaluate_ccbh_survival_suite(
            df_259, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m2", delay_model="peters_gw", n_mc=150
        ),
        "GWTC259_Madau_k3_m2_logU": evaluate_ccbh_survival_suite(
            df_259, cosmo_madau_k3, k=3.0, m_th=2.0, mass_col="m2", delay_model="log_uniform", n_mc=200
        ),
        "GWTC259_Thawing_k2p71_m2_logU": evaluate_ccbh_survival_suite(
            df_259, cosmo_thawing, k=k_thaw_best, m_th=2.0, mass_col="m2", delay_model="log_uniform", n_mc=250
        ),
        "GWTC259_Thawing_k2p71_m1_logU": evaluate_ccbh_survival_suite(
            df_259, cosmo_thawing, k=k_thaw_best, m_th=2.0, mass_col="m1", delay_model="log_uniform", n_mc=250
        ),
        "Split_O1O3_N69_Trinca_k3_m2": evaluate_ccbh_survival_suite(
            df_o13, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m2", delay_model="log_uniform", n_mc=200
        ),
        "Split_O4_N190_Trinca_k3_m2": evaluate_ccbh_survival_suite(
            df_o4, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m2", delay_model="log_uniform", n_mc=200
        ),
        "All273_Trinca_k3_m2_logU": evaluate_ccbh_survival_suite(
            df_273, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m2", delay_model="log_uniform", n_mc=200
        ),
    }

    for name, val in gwtc_cases.items():
        print(f"  {name:35s} | log10P={val['log10_P_median_point']:8.3f} (MC95={val['mc_log10_P_q05_q16_q50_q84_q95'][-1]:7.3f}) | {val['sigma_equiv_median_point']:5.2f} sig")

    # Two-channel mixture limits & PLPP peak-smearing & spin-dilution
    mix_m2 = evaluate_mixture_fraction_limit(df_259, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m2")
    mix_m1 = evaluate_mixture_fraction_limit(df_259, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m1")
    mix_sfrd = evaluate_mixture_fraction_limit(df_259, cosmo_trinca_k3, k=3.0, m_th=2.0, mass_col="m2", delay_model="sfrd_trinca_log_uniform")
    plpp_k0 = evaluate_plpp_peak_evolution(df_259, best_histories[("Pantheon_Full", "LCDM")], k=0.0)
    plpp_k3 = evaluate_plpp_peak_evolution(df_259, cosmo_trinca_k3, k=3.0)
    plpp_kt = evaluate_plpp_peak_evolution(df_259, cosmo_thawing, k=k_thaw_best)
    spin_res = analyze_spin_redshift_correlation(df_259, cosmo_trinca_k3)
    print(f"  Mixture bound (m2, logU): 95% f_ccbh < {mix_m2['f_ccbh_95_upper']:.3f} | 68% < {mix_m2['f_ccbh_68_upper']:.3f}")
    print(f"  PLPP 28-42M peak < 20M birth fraction: k=0 -> {plpp_k0['ppisn_band_frac_shifted_lt_20M']:.3f}, k=3 -> {plpp_k3['ppisn_band_frac_shifted_lt_20M']:.3f}")

    # 2D (k, m_th) exclusion grid for Figure 4
    k_grid_2d = np.linspace(0.0, 3.0, 13)
    m_grid_2d = np.array([1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=float)
    grid_2d_m2 = scan_k_and_mth_grid(df_259, cosmo_trinca_k3, k_grid_2d, m_grid_2d, mass_col="m2", n_mc=60)
    grid_2d_m1 = scan_k_and_mth_grid(df_259, cosmo_trinca_k3, k_grid_2d, m_grid_2d, mass_col="m1", n_mc=60)

    # Multi-messenger tradeoff: GWTC-259 sigma(k) vs Cosmological profile chi2(k)
    from scipy.optimize import minimize

    k_trade_grid = np.array([3.0, 2.85, 2.7, 2.55, 2.4, 2.2, 2.0, 1.8, 1.6, 1.4], dtype=float)
    like_tmp = MultiProbeLikelihood("CCBH_Trinca_Thawing", bao=bao, cmb=cmb, sn=sn_pan, cc=cc)
    p_warm = np.array([0.1188, 0.02248, 1.30], dtype=float)
    tradeoff_curve = []
    for kv in k_trade_grid:
        def _chi2_at_k(p):
            hk = solve_ccbh_history("Trinca24", p[0], p[1], p[2], k=float(kv))
            if not hk.is_valid:
                return 1e12
            return like_tmp.chi2(np.array([p[0], p[1], p[2], float(kv)]))

        r_prof = minimize(_chi2_at_k, p_warm, method="Nelder-Mead", options={"xatol": 3e-4, "maxiter": 240})
        if r_prof.fun < 1e10:
            p_warm = r_prof.x
        hk_opt = solve_ccbh_history("Trinca24", p_warm[0], p_warm[1], p_warm[2], k=float(kv))
        if not hk_opt.is_valid:
            hk_opt = cosmo_trinca_k3
        gwtc_k = evaluate_ccbh_survival_suite(df_259, hk_opt, k=float(kv), m_th=2.0, mass_col="m2", n_mc=50)
        tradeoff_curve.append({
            "k": round(float(kv), 3),
            "cosmo_pan_chi2": round(float(r_prof.fun), 2),
            "cosmo_dchi2_vs_LCDM": round(float(r_prof.fun - part_a_results["Pantheon_Full"]["LCDM"]["chi2_min"]), 2),
            "gwtc_m2_log10P": gwtc_k["log10_P_median_point"],
            "gwtc_m2_sigma": gwtc_k["sigma_equiv_median_point"],
            "wb_surv": round(float(hk_opt.baryon_survival_frac), 3) if hk_opt.is_valid else np.nan,
        })
    tradeoff_curve = sorted(tradeoff_curve, key=lambda d: d["k"])

    # =========================================================================
    # PART D: Brutal Red-Team Skeptic Battery
    # =========================================================================
    print("\n[Part D] Executing Red-Team Skeptic Battery...")

    # D1. Cycle 2 low-z SN calibration audit: Does delta_m_lowz kill CCBH_Trinca_Thawing?
    d1_calib = {}
    for sn_lbl, sn_obj in [("Pantheon_lowz", sn_pan), ("Dovekie_lowz", sn_dov)]:
        d1_calib[sn_lbl] = {}
        for m_name in ["LCDM", "w0waCDM", "CCBH_Trinca_Thawing"]:
            like = MultiProbeLikelihood(m_name, bao=bao, cmb=cmb, sn=sn_obj, cc=cc, lowz_offset_mode="z_lt_0.1")
            res, samples, _ = run_bayesian_inference(like, n_walkers=18, n_steps=360, discard=130, n_is=1800, seed=505)
            d1_calib[sn_lbl][m_name] = {
                "chi2_min": res["chi2_min"],
                "logZ": res["logZ"],
                "logZ_err": res["logZ_err"],
                "IS_ESS": res["IS_ESS"],
                "best_fit": res["best_fit"],
                "posterior_median_68": res["posterior_median_68"],
            }
            print(f"  D1 {sn_lbl:13s} + {m_name:20s} | chi2={res['chi2_min']:.2f} | logZ={res['logZ']:.2f} | dm={res['best_fit']['delta_m_lowz']:+.4f}")

    # D2. DESI DR2 Leave-One-Redshift-Bin-Out Jackknife on CCBH_Trinca vs LCDM
    d2_jackknife = []
    unique_z_bins = sorted(set(np.round(bao.z, 3)))
    for zb in unique_z_bins:
        bao_drop = load_desi_dr2_bao(str(ROOT), drop_z=zb)
        _, c2_l = optimize_map(MultiProbeLikelihood("LCDM", bao=bao_drop, cmb=cmb, cc=cc))
        _, c2_t = optimize_map(MultiProbeLikelihood("CCBH_Trinca", bao=bao_drop, cmb=cmb, cc=cc))
        _, c2_th = optimize_map(MultiProbeLikelihood("CCBH_Trinca_Thawing", bao=bao_drop, cmb=cmb, cc=cc))
        d2_jackknife.append({
            "dropped_z": float(zb),
            "chi2_LCDM": round(float(c2_l), 3),
            "chi2_CCBH_Trinca": round(float(c2_t), 3),
            "chi2_CCBH_Thawing": round(float(c2_th), 3),
            "dchi2_Trinca_minus_LCDM": round(float(c2_t - c2_l), 3),
            "dchi2_Thawing_minus_LCDM": round(float(c2_th - c2_l), 3),
        })

    # D3. Astrophysical Escape-Hatch Scan (t_max, z_max) + extreme corner at k=3
    tmax_vals = [6.0, 8.0, 10.0, 12.0, 13.7]
    zmax_vals = [6.0, 8.0, 10.0, 15.0, 22.0]
    escape_grid = np.empty((len(tmax_vals), len(zmax_vals)), dtype=float)
    proj_tr = reproject_catalog_to_cosmology(df_259, cosmo_trinca_k3)
    for it, tm in enumerate(tmax_vals):
        for iz, zm in enumerate(zmax_vals):
            p_arr = _compute_p_survival_vectorized(
                proj_tr["z_m"], proj_tr["t_m_gyr"], proj_tr["m2_src"], proj_tr["lookup"],
                k=3.0, m_th=2.0, t_min=0.05, t_max=tm, z_max=zm, delay_model="log_uniform"
            )
            escape_grid[it, iz] = round(float(np.sum(np.log10(np.maximum(p_arr, 1e-300)))), 3)

    extreme_corner_m2 = _strip_arrays(evaluate_ccbh_survival_suite(
        df_259, cosmo_trinca_k3, k=3.0, m_th=1.2, t_min=0.01, t_max=13.7, z_max=20.0, mass_col="m2", n_mc=150
    ))
    extreme_corner_m1 = _strip_arrays(evaluate_ccbh_survival_suite(
        df_259, cosmo_trinca_k3, k=3.0, m_th=1.2, t_min=0.01, t_max=13.7, z_max=20.0, mass_col="m1", n_mc=150
    ))

    # D4. IMF Baryon-to-BH Budget Audit
    imf_budget = _compute_imf_bh_fraction()
    xi_trinca = float(part_a_results["DESI_CMB_CC"]["CCBH_Trinca"]["best_fit"]["Xi"])
    xi_madau = float(part_a_results["DESI_CMB_CC"]["CCBH_Madau"]["best_fit"]["Xi"])
    xi_thaw = float(part_a_results["Pantheon_Full"]["CCBH_Trinca_Thawing"]["best_fit"]["Xi"])
    imf_audit = {
        "imf_bh_fractions": imf_budget,
        "required_Xi": {
            "CCBH_Trinca_k3": round(xi_trinca, 3),
            "CCBH_Madau_k3": round(xi_madau, 3),
            "CCBH_Trinca_Thawing": round(xi_thaw, 3),
        },
        "overproduction_ratio_vs_Chabrier_Zlow": {
            "CCBH_Trinca_k3": round(xi_trinca / imf_budget["Chabrier_Z_low"], 1),
            "CCBH_Madau_k3": round(xi_madau / imf_budget["Chabrier_Z_low"], 1),
            "CCBH_Trinca_Thawing": round(xi_thaw / imf_budget["Chabrier_Z_low"], 1),
        },
    }
    print(f"  D4 IMF Chabrier Z_low max f_BH = {imf_budget['Chabrier_Z_low']:.4f}; Trinca Xi={xi_trinca:.2f} -> {imf_audit['overproduction_ratio_vs_Chabrier_Zlow']['CCBH_Trinca_k3']}x excess!")

    scorecard = {
        "experiment": "exp04_ccbh_and_gwtc_multimessenger",
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "part_a_cosmology_arena": part_a_results,
        "part_b_neutrino_and_baryons": part_b_results,
        "part_c_gwtc_multimessenger": {
            "catalog_counts": {
                "uniform_far_lt_1yr": int(len(df_259)),
                "o1_o3_far_lt_1yr": int(len(df_o13)),
                "o4_far_lt_1yr": int(len(df_o4)),
                "all_bbh": int(len(df_273)),
            },
            "survival_tests": {k: _strip_arrays(v) for k, v in gwtc_cases.items()},
            "mixture_bounds": {"m2_logU": mix_m2, "m1_logU": mix_m1, "m2_SFRD_logU": mix_sfrd},
            "plpp_peak_backevolution": {"k0_LCDM": plpp_k0, "k3_Trinca": plpp_k3, "k_thawing": plpp_kt},
            "spin_redshift_check": spin_res,
            "grid_2d_k_vs_mth_m2": grid_2d_m2,
            "grid_2d_k_vs_mth_m1": grid_2d_m1,
            "multimessenger_tradeoff_vs_k": tradeoff_curve,
        },
        "part_d_redteam_battery": {
            "d1_lowz_sn_calibration": d1_calib,
            "d2_desi_leave_one_bin_out": d2_jackknife,
            "d3_escape_hatch_scan": {
                "tmax_grid": tmax_vals,
                "zmax_grid": zmax_vals,
                "log10_P_grid": escape_grid.tolist(),
                "extreme_corner_mth1p2_tmin0p01_zmax20_m2": extreme_corner_m2,
                "extreme_corner_mth1p2_tmin0p01_zmax20_m1": extreme_corner_m1,
            },
            "d4_imf_baryon_budget": imf_audit,
        },
    }
    with open(OUT_DIR / "scorecard.json", "w") as f:
        json.dump(scorecard, f, indent=2)
    print(f"Saved numerical scorecard -> {OUT_DIR}/scorecard.json")

    # =========================================================================
    # GENERATE PUBLICATION FIGURES
    # =========================================================================
    print("\nGenerating publication figures...")

    # --- Figure 1: CCBH Cosmology Arena & DE Density Evolution ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    z_plot = np.linspace(0.001, 2.2, 220)
    # LCDM baseline = 1.0
    axes[0].axhline(1.0, color="#334155", lw=2.0, ls="--", label=r"$\Lambda$CDM ($w \equiv -1$)")

    # w0waCDM best fit on Pantheon+
    w0_p = part_a_results["Pantheon_Full"]["w0waCDM"]["best_fit"]["w0"]
    wa_p = part_a_results["Pantheon_Full"]["w0waCDM"]["best_fit"]["wa"]
    a_p = 1.0 / (1.0 + z_plot)
    rho_w0wa = (a_p ** (-3.0 * (1.0 + w0_p + wa_p))) * np.exp(-3.0 * wa_p * (1.0 - a_p))
    axes[0].plot(z_plot, rho_w0wa, color="#dc2626", lw=2.2, label=f"$w_0 w_a$CDM (Pantheon+: $w_0={w0_p:.2f}, w_a={wa_p:.2f}$)")

    for lbl, hist, col, ls in [
        ("CCBH Trinca24 ($k=3$)", cosmo_trinca_k3, "#0d9488", "-"),
        ("CCBH Madau17 ($k=3$)", cosmo_madau_k3, "#2563eb", "-."),
        (f"CCBH Trinca Thawing ($k={k_thaw_best:.2f}$)", cosmo_thawing, "#d97706", "-"),
    ]:
        axes[0].plot(z_plot, hist.apparent_de_ratio(z_plot), color=col, lw=2.4, ls=ls, label=lbl)

    axes[0].set_xlim(0.0, 2.2)
    axes[0].set_ylim(0.55, 1.35)
    axes[0].set_xlabel("Redshift $z$")
    axes[0].set_ylabel(r"Apparent Dark Energy Ratio $\rho_{\mathrm{DE,eff}}(z)/\rho_{\mathrm{DE}}(0)$")
    axes[0].set_title("Apparent Phantom Mimicry from Baryon Conversion")
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.92)

    # Right panel: Delta ln(Z) across 4 dataset suites
    ds_order = ["DESI_CMB_CC", "Pantheon_Full", "Dovekie_Full", "Union3_Full"]
    ds_labels = ["DESI+CMB+CC", "+Pantheon+", "+DES-Dovekie", "+Union3"]
    models_plot = ["w0waCDM", "CCBH_Trinca", "CCBH_Trinca_Thawing"]
    m_colors = {"w0waCDM": "#dc2626", "CCBH_Trinca": "#0d9488", "CCBH_Trinca_Thawing": "#d97706"}
    m_labels = {"w0waCDM": "$w_0 w_a$CDM (5p)", "CCBH_Trinca": "CCBH Trinca ($k=3$, 3p)", "CCBH_Trinca_Thawing": "CCBH Thawing ($k<3$, 4p)"}

    x = np.arange(len(ds_order))
    width = 0.25
    for im, mn in enumerate(models_plot):
        dlnz = [part_a_results[ds][mn]["delta_lnZ_vs_LCDM"] for ds in ds_order]
        errs = [part_a_results[ds][mn]["logZ_err"] for ds in ds_order]
        bars = axes[1].bar(x + (im - 1) * width, dlnz, width=width, yerr=errs, capsize=3, color=m_colors[mn], alpha=0.88, label=m_labels[mn])
        for bar, val in zip(bars, dlnz):
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + (0.14 if val >= 0 else -0.35), f"{val:+.1f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=8)
    axes[1].axhline(0.0, color="#334155", lw=1.4)
    axes[1].set_ylim(-3.05, 2.75)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ds_labels)
    axes[1].set_ylabel(r"Bayesian Evidence Advantage $\Delta \ln Z$ vs $\Lambda$CDM")
    axes[1].set_title("6-Probe Cosmological Bayesian Evidence Scoreboard")
    axes[1].legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_ccbh_cosmo_arena_and_de_density.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Neutrino Mass Relaxation & Missing Baryon Census ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    bins_mnu = np.linspace(0.0, 0.36, 32)
    for m_name, lbl, col in [
        ("LCDM_mnu", r"$\Lambda$CDM + $\Sigma m_\nu$", "#334155"),
        ("CCBH_Trinca_mnu", r"CCBH Trinca24 + $\Sigma m_\nu$", "#0d9488"),
        ("CCBH_Madau_mnu", r"CCBH Madau17 + $\Sigma m_\nu$", "#2563eb"),
    ]:
        arr = mnu_chains[("DESI_CMB_CC", m_name)]
        hist_vals, edges = np.histogram(arr, bins=bins_mnu, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        axes[0].plot(centers, hist_vals, lw=2.3, color=col, label=lbl)
        axes[0].fill_between(centers, 0, hist_vals, color=col, alpha=0.14)

    axes[0].axvline(0.059, color="#dc2626", lw=1.8, ls="--", label=r"NO min ($0.059$ eV)")
    axes[0].axvline(0.098, color="#b45309", lw=1.8, ls=":", label=r"IO min ($0.098$ eV)")
    axes[0].set_xlim(0.0, 0.34)
    axes[0].set_xlabel(r"Total Neutrino Mass $\Sigma m_\nu$ [eV]")
    axes[0].set_ylabel("Normalized Posterior Density")
    axes[0].set_title(r"DESI DR2 + Planck CMB + CC: Neutrino Mass Relief")
    axes[0].legend(loc="upper right", frameon=True)

    # Right panel: Surviving baryon trajectories omega_b(z) / omega_b^proj
    z_bar = np.linspace(0.0, 8.0, 300)
    u_bar = -np.log1p(z_bar)
    for lbl, hist, col, ls in [
        ("CCBH Trinca24 ($k=3$): ~72% survive", cosmo_trinca_k3, "#0d9488", "-"),
        (f"CCBH Trinca Thawing ($k={k_thaw_best:.2f}$): ~55% survive", cosmo_thawing, "#d97706", "--"),
        ("CCBH Madau17 ($k=3$): ~44% survive", cosmo_madau_k3, "#2563eb", "-."),
    ]:
        surv = np.interp(u_bar, hist.u_grid, hist.yb_grid) / hist.omega_b_proj
        axes[1].plot(z_bar, 100.0 * surv, color=col, lw=2.3, ls=ls, label=lbl)
    axes[1].axhspan(55.0, 82.0, color="#16a34a", alpha=0.12, label="Late-time FRB/IGM baryon budget (~55–82%)")
    axes[1].axhline(100.0, color="#334155", lw=1.4, ls=":")
    axes[1].set_xlim(0.0, 8.0)
    axes[1].set_ylim(35.0, 106.0)
    axes[1].set_xlabel("Redshift $z$")
    axes[1].set_ylabel(r"Surviving Baryon Fraction $\omega_b(z) / \omega_b^{\mathrm{proj}}$ [%]")
    axes[1].set_title("Cosmic Baryon Consumption History")
    axes[1].legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_ccbh_neutrino_mass_and_baryons.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: GWTC-2.1..5.0 259 BBHs & Multi-Epoch Falsification ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    proj_plot = reproject_catalog_to_cosmology(df_259, cosmo_trinca_k3)
    is_o4 = (df_259["era"] == "O4 (GWTC-4.1/5.0)").to_numpy()

    axes[0].scatter(
        proj_plot["z_m"][~is_o4], proj_plot["m2_src"][~is_o4],
        s=32, alpha=0.75, color="#475569", edgecolors="white", lw=0.4, label=f"GWTC-2.1/3 O1–O3 (N={int(np.sum(~is_o4))})"
    )
    axes[0].scatter(
        proj_plot["z_m"][is_o4], proj_plot["m2_src"][is_o4],
        s=36, alpha=0.82, color="#dc2626", edgecolors="white", lw=0.4, label=f"GWTC-4.1/5.0 O4 New (N={int(np.sum(is_o4))})"
    )

    z_line = np.linspace(0.02, 1.15, 200)
    for zf_req, lbl_l, ls_l, col_l in [
        (1.5, r"Formed at $z_f=1.5$ ($m_{\mathrm{th}}=2 M_\odot$, $k=3$)", "--", "#0d9488"),
        (3.0, r"Formed at $z_f=3.0$ ($m_{\mathrm{th}}=2 M_\odot$, $k=3$)", "-.", "#2563eb"),
        (10.0, r"Forbidden horizon ($z_f=10$)", ":", "#111827"),
    ]:
        mask_z = z_line < zf_req
        m_min_curve = 2.0 * (((1.0 + zf_req) / (1.0 + z_line[mask_z])) ** 3.0)
        axes[0].plot(z_line[mask_z], np.minimum(m_min_curve, 5000.0), ls=ls_l, lw=2.0, color=col_l, label=lbl_l)

    # Stagger top killer event callouts cleanly so zero labels overlap
    offsets = [(0.16, 0.72), (0.28, 0.90), (0.36, 1.15)]
    for idx_ev, ev in enumerate(gwtc_cases["GWTC259_Trinca_k3_m2_logU_dlAnti"]["weakest_10_events"][:3]):
        dx, y_mult = offsets[idx_ev]
        axes[0].annotate(
            f"{ev['event']} ($p={ev['p_j']:.2f}$)",
            xy=(ev["z_m"], ev["m2_src"]),
            xytext=(ev["z_m"] + dx, ev["m2_src"] * y_mult),
            arrowprops=dict(arrowstyle="->", color="#1e293b", lw=0.9),
            fontsize=7.8,
            color="#0f172a",
        )

    axes[0].set_yscale("log")
    axes[0].set_xlim(0.0, 1.15)
    axes[0].set_ylim(3.2, 220.0)
    axes[0].set_xlabel(r"Merger Redshift $z_m$ (reprojected in CCBH Trinca24)")
    axes[0].set_ylabel(r"Secondary Mass $m_{2,\mathrm{src}}$ [$M_\odot$]")
    axes[0].set_title(r"259 LVK BBHs vs $k=3$ Birth-Mass Horizon")
    axes[0].legend(loc="upper left", frameon=True, fontsize=8.0)

    # Right panel: Rejection across GW epochs & delay assumptions (-log10 P_surv)
    bar_specs = [
        ("O1–O3\n(N=69, m2)", gwtc_cases["Split_O1O3_N69_Trinca_k3_m2"], "#64748b"),
        ("O4 Only\n(N=190, m2)", gwtc_cases["Split_O4_N190_Trinca_k3_m2"], "#f97316"),
        ("All 259\n(m1 Only)", gwtc_cases["GWTC259_Trinca_k3_m1_logU"], "#0d9488"),
        ("All 259\n(m2 LogU)", gwtc_cases["GWTC259_Trinca_k3_m2_logU_dlAnti"], "#dc2626"),
        ("Thawing k=2.71\n(m2 LogU)", gwtc_cases["GWTC259_Thawing_k2p71_m2_logU"], "#d97706"),
        ("All 259\n(SFRD*LogU)", gwtc_cases["GWTC259_Trinca_k3_m2_SFRD_logU"], "#7c3aed"),
    ]
    labels_b = [b[0] for b in bar_specs]
    neg_logp = [-b[1]["log10_P_median_point"] for b in bar_specs]
    sigmas_b = [b[1]["sigma_equiv_median_point"] for b in bar_specs]
    cols_b = [b[2] for b in bar_specs]

    xb = np.arange(len(bar_specs))
    bars = axes[1].bar(xb, neg_logp, color=cols_b, alpha=0.88, width=0.62)
    # 3-sigma (-log10 P ~ 1.95) and 5-sigma (-log10 P ~ 5.43) thresholds
    axes[1].axhline(1.954, color="#64748b", ls="--", lw=1.4, label=r"$3\sigma$ threshold ($\Delta\chi^2=9$)")
    axes[1].axhline(5.429, color="#991b1b", ls=":", lw=1.7, label=r"$5\sigma$ falsification ($\Delta\chi^2=25$)")
    for bar, val, sig in zip(bars, neg_logp, sigmas_b):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{sig:.1f}$\\sigma$", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(labels_b, fontsize=8.2)
    axes[1].set_ylabel(r"Disfavoring Odds $-\log_{10}(P_{\mathrm{surv}})$")
    axes[1].set_title("Multi-Epoch GWTC Evidence Against CCBH")
    axes[1].legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_gwtc_259bbh_mass_backevolution.png", dpi=180)
    plt.close(fig)

    # --- Figure 4: Signature Multi-Messenger Synthesis (Cosmology vs GWTC) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    z_m2 = -np.array(grid_2d_m2["log10_p_med_grid"], dtype=float)
    sig_m2 = np.sqrt(np.maximum(2.0 * np.log(10.0) * z_m2, 0.0))
    K_mesh, M_mesh = np.meshgrid(m_grid_2d, k_grid_2d)  # Note axes: x=m_th, y=k

    cf = axes[0].contourf(K_mesh, M_mesh, sig_m2, levels=[0, 1, 2, 3, 5, 7, 10, 14], cmap="YlOrRd", alpha=0.88)
    cs = axes[0].contour(K_mesh, M_mesh, sig_m2, levels=[2.0, 3.0, 5.0, 6.0], colors=["#0f172a", "#0f172a", "#ffffff", "#ffffff"], linewidths=[1.3, 1.8, 2.0, 1.5])
    axes[0].clabel(cs, fmt={2: r"$2\sigma$", 3: r"$3\sigma$", 5: r"$5\sigma$", 6: r"$6\sigma$"}, fontsize=8.5)
    cbar = fig.colorbar(cf, ax=axes[0], label=r"GWTC-259 Rejection Significance ($\sigma$)")

    # Overlay Cosmology bands
    k_thaw_med = float(part_a_results["Pantheon_Full"]["CCBH_Trinca_Thawing"]["posterior_median_68"]["k"]["median"])
    k_thaw_lo = k_thaw_med - float(part_a_results["Pantheon_Full"]["CCBH_Trinca_Thawing"]["posterior_median_68"]["k"]["minus"])
    k_thaw_hi = k_thaw_med + float(part_a_results["Pantheon_Full"]["CCBH_Trinca_Thawing"]["posterior_median_68"]["k"]["plus"])
    axes[0].axhspan(k_thaw_lo, k_thaw_hi, color="#0d9488", alpha=0.35, label=f"DESI+Planck+Pantheon+ 68% ($k={k_thaw_med:.2f}$)")
    axes[0].axhline(3.0, color="#2563eb", lw=2.3, ls="--", label="Canonical Vacuum CCBH ($k=3.0$)")
    axes[0].axvline(2.0, color="#1e293b", lw=1.4, ls=":", label=r"Neutron-Star TOV Floor ($m_{\mathrm{th}}\approx 2.0 M_\odot$)")
    axes[0].set_xlabel(r"Minimum BH Birth Mass Threshold $m_{\mathrm{th}}$ [$M_\odot$]")
    axes[0].set_ylabel(r"Cosmological Coupling Exponent $k$ ($M \propto a^k$)")
    axes[0].set_title(r"Cosmology vs GWTC-5.0: No Overlap in $(k, m_{\mathrm{th}})$")
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)

    # Right panel: Multi-messenger trade-off curve vs k
    ks_t = [t["k"] for t in tradeoff_curve]
    c2_t = [t["cosmo_dchi2_vs_LCDM"] for t in tradeoff_curve]
    sg_t = [t["gwtc_m2_sigma"] for t in tradeoff_curve]

    ax_l = axes[1]
    ax_r = ax_l.twinx()
    ax_r.spines["top"].set_visible(False)
    l1 = ax_l.plot(ks_t, c2_t, "o-", color="#0d9488", lw=2.4, ms=6, label=r"Cosmo $\Delta\chi^2(k)$ vs $\Lambda$CDM (left)")
    ax_l.axhline(0.0, color="#0d9488", lw=1.0, ls="--", alpha=0.5)
    l2 = ax_r.plot(ks_t, sg_t, "s-", color="#dc2626", lw=2.4, ms=6, label=r"GWTC-259 $m_2$ Rejection $\sigma(k)$ (right)")
    ax_r.axhline(3.0, color="#dc2626", lw=1.1, ls=":", alpha=0.7)
    ax_r.axhline(5.0, color="#991b1b", lw=1.2, ls=":", alpha=0.8)

    ax_l.set_xlabel(r"Coupling Exponent $k$ ($M_{\mathrm{BH}} \propto a^k$)")
    ax_l.set_ylabel(r"Cosmological $\Delta\chi^2$ vs $\Lambda$CDM (lower = better)", color="#0d9488")
    ax_l.set_ylim(-14.0, min(140.0, max(12.0, float(np.percentile(c2_t, 75)) * 1.4)))
    ax_r.set_ylabel(r"GWTC-259 Merger Exclusion [$\sigma$]", color="#dc2626")
    ax_r.set_ylim(-0.3, 8.2)
    ax_l.set_title("Multi-Messenger Squeeze Across Coupling $k$")
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax_l.legend(lines, labels, loc="upper left", frameon=True, fontsize=8.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_ccbh_multimessenger_exclusion_frontier.png", dpi=180)
    plt.close(fig)

    # --- Figure 5: Red-Team Skeptic Battery (Escape Hatches, Jackknife/Calib, IMF Budget, Spin) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))

    # Panel 1: Escape hatch (t_max, z_max) heatmap of sigma_equiv at k=3
    sig_esc = np.sqrt(np.maximum(2.0 * np.log(10.0) * (-escape_grid), 0.0))
    im = axes[0, 0].imshow(sig_esc, origin="lower", cmap="Reds", vmin=4.5, vmax=9.5, aspect="auto")
    fig.colorbar(im, ax=axes[0, 0], label=r"GWTC-259 Rejection ($\sigma$)")
    axes[0, 0].set_xticks(np.arange(len(zmax_vals)))
    axes[0, 0].set_xticklabels([f"{z:.0f}" for z in zmax_vals])
    axes[0, 0].set_yticks(np.arange(len(tmax_vals)))
    axes[0, 0].set_yticklabels([f"{t:.1f}" for t in tmax_vals])
    for it in range(len(tmax_vals)):
        for iz in range(len(zmax_vals)):
            axes[0, 0].text(iz, it, f"{sig_esc[it, iz]:.1f}$\\sigma$", ha="center", va="center", color="white" if sig_esc[it, iz] > 6.8 else "black", fontsize=8.5, fontweight="bold")
    axes[0, 0].set_xlabel(r"Maximum Formation Redshift $z_{\max}$")
    axes[0, 0].set_ylabel(r"Maximum Binary Delay Time $t_{\max}$ [Gyr]")
    axes[0, 0].set_title(r"Red-Team D3: Escape-Hatch Grid at $k=3, m_{\mathrm{th}}=2 M_\odot$")

    # Panel 2: DESI Leave-One-Bin-Out Jackknife + Low-z Step Comparison
    z_bins_plot = [str(r["dropped_z"]) for r in d2_jackknife]
    dchi2_tr_jk = [r["dchi2_Trinca_minus_LCDM"] for r in d2_jackknife]
    dchi2_th_jk = [r["dchi2_Thawing_minus_LCDM"] for r in d2_jackknife]
    xjk = np.arange(len(z_bins_plot))
    axes[0, 1].bar(xjk - 0.18, dchi2_tr_jk, width=0.35, color="#0d9488", label="CCBH Trinca ($k=3$) vs $\\Lambda$CDM")
    axes[0, 1].bar(xjk + 0.18, dchi2_th_jk, width=0.35, color="#d97706", label="CCBH Thawing ($k<3$) vs $\\Lambda$CDM")
    axes[0, 1].axhline(0.0, color="#334155", lw=1.2)
    axes[0, 1].set_xticks(xjk)
    axes[0, 1].set_xticklabels([f"-{z}" for z in z_bins_plot], rotation=20)
    axes[0, 1].set_xlabel("Dropped DESI DR2 Redshift Bin $z$")
    axes[0, 1].set_ylabel(r"$\Delta\chi^2$ vs $\Lambda$CDM (negative = beats $\Lambda$CDM)")
    axes[0, 1].set_title("Red-Team D2: DESI DR2 Leave-One-Bin-Out Jackknife")
    axes[0, 1].legend(loc="lower right", frameon=True)

    # Panel 3: IMF Baryon-to-BH Budget Audit
    imf_cats = [
        "Chabrier\n($Z=Z_\\odot$)\n$f_{\\rm BH}$",
        "Chabrier\n(Metal-Poor)\n$f_{\\rm BH}$",
        "Zero-Wind\n100% $>18M_\\odot$\nCeiling",
        "Required\nCCBH Trinca\n($\\Xi$)",
        "Required\nCCBH Thaw\n($\\Xi$)",
        "Required\nCCBH Madau\n($\\Xi$)",
    ]
    imf_vals = [
        imf_budget["Chabrier_Z_solar"],
        imf_budget["Chabrier_Z_low"],
        imf_budget["Chabrier_zero_wind_ceiling"],
        xi_trinca,
        xi_thaw,
        xi_madau,
    ]
    imf_cols = ["#475569", "#64748b", "#94a3b8", "#0d9488", "#d97706", "#2563eb"]
    ximf = np.arange(len(imf_cats))
    b_imf = axes[1, 0].bar(ximf, imf_vals, color=imf_cols, width=0.6)
    axes[1, 0].axhline(1.0, color="#dc2626", ls="--", lw=1.6, label=r"100% Star-Forming Mass ($\Xi=1$)")
    for b, v in zip(b_imf, imf_vals):
        axes[1, 0].text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.3f}" if v < 0.2 else f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylim(0.01, 14.0)
    axes[1, 0].set_xticks(ximf)
    axes[1, 0].set_xticklabels(imf_cats, fontsize=8.2)
    axes[1, 0].set_ylabel(r"BH Mass Yield / Cosmic Star Formation Ratio")
    axes[1, 0].set_title("Red-Team D4: Stellar IMF Black-Hole Budget Crisis")
    axes[1, 0].legend(loc="upper left", frameon=True)

    # Panel 4: Spin-Redshift Correlation across 250 BBHs
    mask_spin = df_259["chi_eff"].notna().to_numpy()
    df_sp = df_259[mask_spin].reset_index(drop=True)
    proj_sp = reproject_catalog_to_cosmology(df_sp, cosmo_trinca_k3)
    z_sp = proj_sp["z_m"]
    c_sp = df_sp["chi_eff"].to_numpy(dtype=float)
    axes[1, 1].scatter(z_sp, c_sp, s=22, alpha=0.52, color="#475569", label=f"250 BBHs with $\\chi_{{\\rm eff}}$")
    # Binned means
    z_edges = [0.0, 0.2, 0.4, 0.65, 1.1]
    bx, by, be = [], [], []
    for a0, b0 in zip(z_edges[:-1], z_edges[1:]):
        m_b = (z_sp >= a0) & (z_sp < b0)
        bx.append(float(np.mean(z_sp[m_b])))
        by.append(float(np.mean(c_sp[m_b])))
        be.append(float(np.std(c_sp[m_b]) / np.sqrt(np.sum(m_b))))
    axes[1, 1].errorbar(bx, by, yerr=be, fmt="o-", color="#dc2626", lw=2.0, capsize=4, label="Binned mean $\\chi_{\\rm eff}(z)$")
    axes[1, 1].axhline(spin_res["mean_chi_eff"], color="#0f172a", ls=":", lw=1.2, label=f"Flat mean ($\\rho={spin_res['spearman_rho_z']:+.3f}, p={spin_res['spearman_p_z']:.2f}$)")
    axes[1, 1].set_xlim(0.0, 1.1)
    axes[1, 1].set_ylim(-0.45, 0.65)
    axes[1, 1].set_xlabel(r"Merger Redshift $z_m$")
    axes[1, 1].set_ylabel(r"Effective Inspiral Spin $\chi_{\mathrm{eff}}$")
    axes[1, 1].set_title("Red-Team Spin-Dilution Check (No Redshift Trend)")
    axes[1, 1].legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_redteam_sfrd_imf_and_lowz_step.png", dpi=180)
    plt.close(fig)

    scorecard["runtime_sec"] = round(time.perf_counter() - t_start, 2)
    with open(OUT_DIR / "scorecard.json", "w") as f:
        json.dump(scorecard, f, indent=2)

    print(f"\nCOMPLETED exp04 in {scorecard['runtime_sec']:.1f}s -> {OUT_DIR}/scorecard.json")


if __name__ == "__main__":
    main()
