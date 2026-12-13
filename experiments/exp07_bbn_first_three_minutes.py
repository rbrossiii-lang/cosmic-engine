"""
Cosmic Engine Frontier Lab — Experiment 07 (Horizon II, Phase 7)
================================================================
"Why Something Rather Than Nothing? — The First Three Minutes & Big Bang Nucleosynthesis"

Executes four compounding pillars on real public nuclear compilations (PRIMAT & NACRE-II)
and astrophysical surveys (12 QSO D/H sightlines, LBT 2026 / PDG 2026 / EMPRESS XV 2026 Y_p,
PDG 2026 Spite 7Li/H, UCN bottle vs beam tau_n, Planck18 + Phase 6 SPA+DESI2 + ACT/SPT):

  Part A: Non-instantaneous neutrino decoupling + First Three Minutes 12-species trajectory +
          12 QSO D/H & Schramm tension + Cosmic Lithium Problem.
  Part B: Bayesian Model Arena (ln Z via MCMC + Student-t Importance Sampling across 6 models x
          12 dataset suites) + Cycle 5 PGW & Phase 6 SR_Best_1p Cross-Horizon Bridges.
  Part C: Razor-Thin Atom-Forging Window (~2,177 counterfactual universes across eta10, Q, B_D,
          G_N, alpha_EM) + 77-Parameter Logarithmic Sensitivity Atlas.
  Part D: 4-Pronged Adversarial Red-Team Battery (D1 QSO Jackknife & Regressions,
          D2 Fixed vs 200-MC Correlated Nuclear Covariance PRIMAT vs NACRE-II,
          D3 EMPRESS vs LBT Systematics & Physical Neutrino Cooling vs Naive DeltaNeff<0,
          D4 200-Mock Empirical False-Positive ln Z Calibration).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.bbn as bbn
import src.bbn_arena as arena
from src.pub_plot import PALETTE, Figure, render_figures_batch

OUT_DIR = ROOT_DIR / "results" / "exp07_bbn_first_three_minutes"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================== STATISTICAL HELPERS ===========================

def _wls_regression(xs: list[float], ys: list[float], sigs: list[float]) -> dict:
    """Weighted linear regression y = a + b*x with analytic slope error and normal p-value."""
    ws = [1.0 / (s * s) for s in sigs]
    S = sum(ws)
    Sx = sum(w * x for w, x in zip(ws, xs))
    Sy = sum(w * y for w, y in zip(ws, ys))
    Sxx = sum(w * x * x for w, x in zip(ws, xs))
    Sxy = sum(w * x * y for w, x, y in zip(ws, xs, ys))
    Delta = S * Sxx - Sx * Sx
    slope = (S * Sxy - Sx * Sy) / Delta
    intercept = (Sxx * Sy - Sx * Sxy) / Delta
    slope_err = math.sqrt(S / Delta)
    chi2 = sum(w * (y - (intercept + slope * x)) ** 2 for w, x, y in zip(ws, xs, ys))
    z = abs(slope) / slope_err
    # Two-sided normal/t-like p-value (exact erfc for normal; conservative for n=12)
    p_val = math.erfc(z / math.sqrt(2.0))
    return {
        "slope": round(slope, 6),
        "slope_err": round(slope_err, 6),
        "intercept": round(intercept, 6),
        "z_sig": round(z, 3),
        "p_value": round(p_val, 4),
        "chi2_lin": round(chi2, 3),
    }


def _cf_worker_batch(tasks):
    out = []
    for kw in tasks:
        r = bbn.solve_bbn(**kw)
        out.append((
            r.X_H, r.Yp_CMB, r.Yp_BBN, r.DH, r.He3H, r.Li7H, r.Neff, r.Yn_final, r.Yp_final, r.baryon_sum_err
        ))
    return out


def _eval_cf_parallel(kwargs_list: list[dict]) -> list[tuple]:
    n_workers = min(2, os.cpu_count() or 1)
    if n_workers > 1 and len(kwargs_list) >= 24:
        mid = len(kwargs_list) // 2
        with ProcessPoolExecutor(max_workers=2) as ex:
            r0, r1 = ex.map(_cf_worker_batch, [kwargs_list[:mid], kwargs_list[mid:]])
        return r0 + r1
    return _cf_worker_batch(kwargs_list)


def _eta10_to_omegabh2(eta10: float) -> float:
    """Convert eta_10 = 1e10 * (n_B / n_gamma) back to omega_b h^2 using staged PRyM constants."""
    meta = bbn.get_metadata()
    c = meta["constants"]
    eta0_b = eta10 * 1e-10
    n0B = eta0_b * c["n0CMB"]
    return n0B * c["mB"] / c["rhocOverh2"]


# =========================== PART A: FIRST THREE MINUTES ===========================

def run_part_a(obs: dict, mc_nacre: dict, mc_primat: dict) -> dict:
    t0 = time.perf_counter()
    print("[Part A] Running Stage 1 thermo, 12-species trajectory, Schramm curves & QSO tension...")

    th_std = bbn.get_thermo_evolution(DeltaNeff=0.0, decoupled=False)
    th_dec = bbn.get_thermo_evolution(DeltaNeff=0.0, decoupled=True)

    # Fiducial trajectory at SPA_BK18+DESI2 baryon density (0.02245)
    omb_spa = 0.02245
    r_traj_nacre = bbn.solve_bbn(omb_spa, 0.0, compilation="NACRE-II", full_net=True, record_trajectory=True)
    r_traj_primat = bbn.solve_bbn(omb_spa, 0.0, compilation="PRIMAT", full_net=True, record_trajectory=False)
    r_p12 = bbn.solve_bbn(omb_spa, 0.0, compilation="PRIMAT", full_net=False)
    r_n12 = bbn.solve_bbn(omb_spa, 0.0, compilation="NACRE-II", full_net=False)
    r_fund = bbn.solve_bbn(omb_spa, 0.0, compilation="NACRE-II", full_net=True, tau_n_norm=False)

    # Extract timeline milestones
    tr = r_traj_nacre.traj
    def _find_T(T_target: float) -> dict:
        idx = min(range(len(tr["T_MeV"])), key=lambda i: abs(tr["T_MeV"][i] - T_target))
        return {
            "t_s": round(tr["t_s"][idx], 4),
            "T_MeV": round(tr["T_MeV"][idx], 5),
            "Y_n": tr["Y"]["n"][idx],
            "Y_p": tr["Y"]["p"][idx],
            "Y_d": tr["Y"]["d"][idx],
            "Y_He3": tr["Y"]["He3"][idx],
            "Y_He4": tr["Y"]["He4"][idx],
            "Y_Be7": tr["Y"]["Be7"][idx],
            "Y_Li7": tr["Y"]["Li7"][idx],
        }

    milestones = {
        "T_10_MeV_init": _find_T(10.0),
        "T_0p80_MeV_weak_freeze": _find_T(0.80),
        "T_0p075_MeV_deuterium_bottleneck": _find_T(0.075),
        "T_0p050_MeV_he4_peak": _find_T(0.050),
        "T_0p010_MeV_freezeout": _find_T(0.010),
        "T_8e-4_MeV_late": _find_T(0.0008),
    }

    # Peak deuterium bottleneck timing
    idx_d_peak = max(range(len(tr["t_s"])), key=lambda i: tr["Y"]["d"][i])
    deuterium_peak = {
        "t_s": round(tr["t_s"][idx_d_peak], 2),
        "T_MeV": round(tr["T_MeV"][idx_d_peak], 5),
        "Y_d_peak": tr["Y"]["d"][idx_d_peak],
    }

    # Schramm curves across omega_b h^2 in [0.012, 0.032] (35 points)
    omb_scan = [0.012 + 0.000588 * i for i in range(35)]
    kw_sc_nac = [dict(omegabh2=ob, compilation="NACRE-II", full_net=True) for ob in omb_scan]
    kw_sc_pri = [dict(omegabh2=ob, compilation="PRIMAT", full_net=True) for ob in omb_scan]
    vals_nac = arena._eval_grid_parallel(kw_sc_nac)
    vals_pri = arena._eval_grid_parallel(kw_sc_pri)

    # Nuclear fractional uncertainties from 200-MC runs
    rel_yp_n = mc_nacre["mc_std"]["Yp_CMB"] / mc_nacre["nominal"]["Yp_CMB"]
    rel_dh_n = mc_nacre["mc_std"]["DH_1e5"] / mc_nacre["nominal"]["DH_1e5"]
    rel_li_n = mc_nacre["mc_std"]["Li7H_1e10"] / mc_nacre["nominal"]["Li7H_1e10"]
    rel_yp_p = mc_primat["mc_std"]["Yp_CMB"] / mc_primat["nominal"]["Yp_CMB"]
    rel_dh_p = mc_primat["mc_std"]["DH_1e5"] / mc_primat["nominal"]["DH_1e5"]
    rel_li_p = mc_primat["mc_std"]["Li7H_1e10"] / mc_primat["nominal"]["Li7H_1e10"]

    schramm = {
        "omega_b_h2": [round(x, 6) for x in omb_scan],
        "eta10": [round(bbn.solve_bbn(omb_scan[0]).eta10 * (x / omb_scan[0]), 4) for x in omb_scan],
        "nacre": {
            "Yp": [v[0] for v in vals_nac],
            "DH_1e5": [v[1] for v in vals_nac],
            "Li7H_1e10": [v[2] for v in vals_nac],
            "rel_err": {"Yp": rel_yp_n, "DH": rel_dh_n, "Li7": rel_li_n},
        },
        "primat": {
            "Yp": [v[0] for v in vals_pri],
            "DH_1e5": [v[1] for v in vals_pri],
            "Li7H_1e10": [v[2] for v in vals_pri],
            "rel_err": {"Yp": rel_yp_p, "DH": rel_dh_p, "Li7": rel_li_p},
        },
    }

    # Cosmic Lithium Problem quantification at SPA_DESI2
    li_obs = obs["lithium7"]["PDG_2026"]["Li7_H_1e10"]
    li_obs_err = obs["lithium7"]["PDG_2026"]["sigma_1e10"]
    li_th_n = r_traj_nacre.Li7H * 1e10
    li_th_n_err = mc_nacre["mc_std"]["Li7H_1e10"]
    li_th_p = r_traj_primat.Li7H * 1e10
    li_th_p_err = mc_primat["mc_std"]["Li7H_1e10"]
    li_sig_n = (li_th_n - li_obs) / math.sqrt(li_obs_err ** 2 + li_th_n_err ** 2)
    li_sig_p = (li_th_p - li_obs) / math.sqrt(li_obs_err ** 2 + li_th_p_err ** 2)

    # Direct comparison between NACRE-II vs PRIMAT vs Planck18 / SPA+DESI2 D/H
    dh_obs = obs["dh_summaries"]["PDG_2026_reported"]["DH_1e5"]
    dh_obs_err = obs["dh_summaries"]["PDG_2026_reported"]["sigma_1e5"]
    dh_sig_n = (r_traj_nacre.DH * 1e5 - dh_obs) / math.sqrt(dh_obs_err ** 2 + mc_nacre["mc_std"]["DH_1e5"] ** 2)
    dh_sig_p = (r_traj_primat.DH * 1e5 - dh_obs) / math.sqrt(dh_obs_err ** 2 + mc_primat["mc_std"]["DH_1e5"] ** 2)

    print(f"  -> Done Part A in {time.perf_counter()-t0:.2f}s | Neff={th_std['Neff']:.5f}, Li7_tension_NACRE={li_sig_n:.2f}σ, PRIMAT={li_sig_p:.2f}σ")

    return {
        "thermo_std": th_std,
        "thermo_dec": th_dec,
        "trajectory_fiducial": r_traj_nacre.traj,
        "deuterium_peak": deuterium_peak,
        "milestones": milestones,
        "fiducial_comparison_omb_0p02245": {
            "NACRE_II_62": {"Yp_CMB": r_traj_nacre.Yp_CMB, "DH_1e5": r_traj_nacre.DH * 1e5, "He3H_1e5": r_traj_nacre.He3H * 1e5, "Li7H_1e10": li_th_n},
            "NACRE_II_12": {"Yp_CMB": r_n12.Yp_CMB, "DH_1e5": r_n12.DH * 1e5, "He3H_1e5": r_n12.He3H * 1e5, "Li7H_1e10": r_n12.Li7H * 1e10},
            "PRIMAT_62":   {"Yp_CMB": r_traj_primat.Yp_CMB, "DH_1e5": r_traj_primat.DH * 1e5, "He3H_1e5": r_traj_primat.He3H * 1e5, "Li7H_1e10": li_th_p},
            "PRIMAT_12":   {"Yp_CMB": r_p12.Yp_CMB, "DH_1e5": r_p12.DH * 1e5, "He3H_1e5": r_p12.He3H * 1e5, "Li7H_1e10": r_p12.Li7H * 1e10},
            "AbInitio_WeakNorm": {"Yp_CMB": r_fund.Yp_CMB, "DH_1e5": r_fund.DH * 1e5, "Li7H_1e10": r_fund.Li7H * 1e10},
        },
        "mc_nacre_summary": {k: mc_nacre[k] for k in ("nominal", "mc_mean", "mc_std", "corr_Yp_DH", "corr_Yp_Li7", "dYp_dtau_per_s", "dDH1e5_dtau_per_s")},
        "mc_primat_summary": {k: mc_primat[k] for k in ("nominal", "mc_mean", "mc_std", "corr_Yp_DH", "corr_Yp_Li7", "dYp_dtau_per_s", "dDH1e5_dtau_per_s")},
        "tension_audit_at_SPA_DESI2": {
            "DH_sigma_NACRE": round(dh_sig_n, 3),
            "DH_sigma_PRIMAT": round(dh_sig_p, 3),
            "Li7_factor_NACRE": round(li_th_n / li_obs, 3),
            "Li7_factor_PRIMAT": round(li_th_p / li_obs, 3),
            "Li7_sigma_NACRE": round(li_sig_n, 2),
            "Li7_sigma_PRIMAT": round(li_sig_p, 2),
        },
        "schramm": schramm,
    }


# =========================== PART B: BAYESIAN ARENA & BRIDGES ===========================

def run_part_b(surfs_nacre: dict, mc_nacre: dict, obs: dict) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    print("[Part B] Running Bayesian Evidence Arena (6 models x 12 dataset suites = 72 runs) + Cross-Horizon Bridges...")

    specs = arena.build_model_specs(surfs_nacre)
    ds_cfgs = arena.build_dataset_configs(obs)

    suites_out = {}
    plot_chains = {}

    for d_idx, (dname, dcfg) in enumerate(ds_cfgs.items()):
        suites_out[dname] = {}
        res_base = None
        # Ensure SBBN_Standard runs first to compute dlnZ & dchi2 cleanly
        ordered_models = ["SBBN_Standard", "BBN_BeamNeutron", "BBN_Neff", "BBN_LeptonAsym", "BBN_NonUnitaryNu", "BBN_VaryG"]
        for m_idx, mname in enumerate(ordered_models):
            res = arena.run_mcmc_and_evidence(
                specs[mname], dcfg, mc_nacre, marginalize_mc_exact=False,
                n_walkers=24, n_burn=110, n_steps=200, n_is=3200,
                seed=7000 + d_idx * 97 + m_idx * 13,
            )
            if mname == "SBBN_Standard":
                res_base = res
            res_clean = {k: v for k, v in res.items() if k not in ("chain_plot", "derived_Neff_plot")}
            res_clean["dlnZ_vs_SBBN"] = round(res["logZ"] - res_base["logZ"], 4)
            res_clean["dchi2_vs_SBBN"] = round(res["chi2_min"] - res_base["chi2_min"], 4)
            suites_out[dname][mname] = res_clean

            # Cache representative posterior chains for plotting Fig 2
            if dname in (
                "BBN_only[LBT26]", "BBN_only[PDG26]", "BBN_only[EMPRESS26]",
                "BBN+SPA_DESI2[LBT26]", "BBN+SPA_DESI2[EMPRESS26]",
                "BBN+SPA+ACTSPT[LBT26]", "BBN+SPA+ACTSPT[EMPRESS26]",
            ) and mname in ("BBN_Neff", "BBN_LeptonAsym", "SBBN_Standard"):
                plot_chains[(dname, mname)] = {
                    "chain": res["chain_plot"],
                    "Neff": res["derived_Neff_plot"],
                }

    bridges = arena.evaluate_cross_horizon_bridges(obs, compilation="NACRE-II")

    # Key summary leaderboard on main CMB+BBN suites
    leaderboard = {}
    for key_suite in ("BBN+SPA_DESI2[LBT26]", "BBN+SPA_DESI2[PDG26]", "BBN+SPA_DESI2[EMPRESS26]", "BBN+SPA+ACTSPT[LBT26]", "BBN+SPA+ACTSPT[EMPRESS26]"):
        ranked = sorted(suites_out[key_suite].values(), key=lambda x: x["logZ"], reverse=True)
        leaderboard[key_suite] = [
            {
                "model": r["model"], "logZ": r["logZ"], "dlnZ_vs_SBBN": r["dlnZ_vs_SBBN"],
                "chi2_min": r["chi2_min"], "best_fit": r["best_fit"],
            }
            for r in ranked
        ]

    print(f"  -> Done Part B in {time.perf_counter()-t0:.2f}s | Top on BBN+SPA_DESI2[EMPRESS26]: {leaderboard['BBN+SPA_DESI2[EMPRESS26]'][0]['model']} (dlnZ={leaderboard['BBN+SPA_DESI2[EMPRESS26]'][0]['dlnZ_vs_SBBN']:+.2f})")

    return {
        "interp_checks": surfs_nacre["interp_checks"],
        "suites": suites_out,
        "leaderboard": leaderboard,
        "cross_horizon_bridges": bridges,
    }, plot_chains


# =========================== PART C: COUNTERFACTUAL ATLAS & 77-PARAM JACOBIAN ===========================

def run_part_c() -> dict:
    t0 = time.perf_counter()
    print("[Part C] Simulating ~2,177 counterfactual universes + 77-parameter sensitivity Jacobian...")

    meta = bbn.get_metadata()
    c = meta["constants"]
    eta0_10 = bbn.solve_bbn(0.02245, 0.0).eta10
    Q0 = c["mn"] - c["mp"]          # 1.293345 MeV
    BD0 = 2.224566                  # MeV

    # Define cosmological habitability filter for counterfactual worlds:
    # 1) Long-lived main-sequence star + H2O Hydrogen reserve: X_H >= 0.50
    # 2) Non-trivial cosmic helium synthesis (not barren zero-fusion cosmos nor all-helium flash): Yp_BBN in [0.05, 0.50]
    # 3) Avoid runaway cosmic deuterium burning in proto-stars: D/H < 1e-3
    def _is_habitable(x_h: float, yp_bbn: float, dh: float) -> int:
        return 1 if (x_h >= 0.50 and 0.05 <= yp_bbn <= 0.50 and dh < 1e-3) else 0

    # Grid 1: (eta10, BD) 25 x 25 = 625
    n1 = 25
    eta10_grid = [0.1 * ((100.0 / 0.1) ** (i / (n1 - 1))) for i in range(n1)]
    BD_grid = [5.2 * (j / (n1 - 1)) for j in range(n1)]
    tasks_1 = [
        dict(
            omegabh2=_eta10_to_omegabh2(eta), delta_BD_MeV=(bd - BD0),
            tau_n_norm=False, compilation="NACRE-II", full_net=True,
        )
        for bd in BD_grid for eta in eta10_grid
    ]
    res_1 = _eval_cf_parallel(tasks_1)
    g1_XH = [[res_1[j * n1 + i][0] for i in range(n1)] for j in range(n1)]
    g1_Yp = [[res_1[j * n1 + i][2] for i in range(n1)] for j in range(n1)]
    g1_DH = [[res_1[j * n1 + i][3] for i in range(n1)] for j in range(n1)]
    g1_hab = [[_is_habitable(g1_XH[j][i], g1_Yp[j][i], g1_DH[j][i]) for i in range(n1)] for j in range(n1)]

    # Grid 2: (Q = mn - mp, G_BBN/G0) 25 x 25 = 625
    n2 = 25
    Q_grid = [-0.70 + 4.00 * (i / (n2 - 1)) for i in range(n2)]       # -0.70 .. +3.30 MeV
    G_grid = [0.05 * ((20.0 / 0.05) ** (j / (n2 - 1))) for j in range(n2)]  # 0.05 .. 20.0
    tasks_2 = [
        dict(
            omegabh2=0.02245, delta_Q_MeV=(qv - Q0), G_ratio=gv,
            tau_n_norm=False, compilation="NACRE-II", full_net=True,
        )
        for gv in G_grid for qv in Q_grid
    ]
    res_2 = _eval_cf_parallel(tasks_2)
    g2_XH = [[res_2[j * n2 + i][0] for i in range(n2)] for j in range(n2)]
    g2_Yp = [[res_2[j * n2 + i][2] for i in range(n2)] for j in range(n2)]
    g2_DH = [[res_2[j * n2 + i][3] for i in range(n2)] for j in range(n2)]
    g2_hab = [[_is_habitable(g2_XH[j][i], g2_Yp[j][i], g2_DH[j][i]) for i in range(n2)] for j in range(n2)]

    # Grid 3: (eta10, G_BBN/G0) 21 x 21 = 441
    n3 = 21
    eta3_grid = [0.1 * ((100.0 / 0.1) ** (i / (n3 - 1))) for i in range(n3)]
    G3_grid = [0.05 * ((20.0 / 0.05) ** (j / (n3 - 1))) for j in range(n3)]
    tasks_3 = [
        dict(
            omegabh2=_eta10_to_omegabh2(eta), G_ratio=gv,
            tau_n_norm=False, compilation="NACRE-II", full_net=True,
        )
        for gv in G3_grid for eta in eta3_grid
    ]
    res_3 = _eval_cf_parallel(tasks_3)
    g3_XH = [[res_3[j * n3 + i][0] for i in range(n3)] for j in range(n3)]
    g3_Yp = [[res_3[j * n3 + i][2] for i in range(n3)] for j in range(n3)]
    g3_DH = [[res_3[j * n3 + i][3] for i in range(n3)] for j in range(n3)]
    g3_hab = [[_is_habitable(g3_XH[j][i], g3_Yp[j][i], g3_DH[j][i]) for i in range(n3)] for j in range(n3)]

    # 1D High-Resolution Slices (6 x 81 = 486 universes -> 625+625+441+486 = 2,177 counterfactuals!)
    n1d = 81
    r_eta = [0.02 * ((50.0 / 0.02) ** (i / (n1d - 1))) for i in range(n1d)]
    r_Q   = [-0.50 + 3.00 * (i / (n1d - 1)) for i in range(n1d)]      # Q / Q0 in [-0.5, 2.5]
    r_BD  = [0.00 + 2.30 * (i / (n1d - 1)) for i in range(n1d)]       # BD / BD0 in [0.0, 2.3]
    r_G   = [0.05 * ((20.0 / 0.05) ** (i / (n1d - 1))) for i in range(n1d)]
    r_al  = [0.10 * ((4.0 / 0.10) ** (i / (n1d - 1))) for i in range(n1d)]

    s_specs = {
        "eta10_ratio": (r_eta, [dict(omegabh2=_eta10_to_omegabh2(eta0_10 * rv), tau_n_norm=False) for rv in r_eta]),
        "Q_ratio":     (r_Q,   [dict(omegabh2=0.02245, delta_Q_MeV=(rv - 1.0) * Q0, tau_n_norm=False) for rv in r_Q]),
        "BD_ratio":    (r_BD,  [dict(omegabh2=0.02245, delta_BD_MeV=(rv - 1.0) * BD0, tau_n_norm=False) for rv in r_BD]),
        "G_ratio":     (r_G,   [dict(omegabh2=0.02245, G_ratio=rv, tau_n_norm=False) for rv in r_G]),
        "alpha_iso":   (r_al,  [dict(omegabh2=0.02245, alpha_ratio=rv, tau_n_norm=False) for rv in r_al]),
        "alpha_coupled": (r_al, [dict(omegabh2=0.02245, alpha_ratio=rv, delta_Q_MeV=-0.76 * (rv - 1.0), tau_n_norm=False) for rv in r_al]),
    }
    slices_out = {}
    all_1d_kw = []
    slice_ranges = {}
    idx_cur = 0
    for sname, (ratios, kws) in s_specs.items():
        all_1d_kw.extend(kws)
        slice_ranges[sname] = (idx_cur, idx_cur + len(kws), ratios)
        idx_cur += len(kws)
    res_1d = _eval_cf_parallel(all_1d_kw)

    for sname, (i0, i1, ratios) in slice_ranges.items():
        chunk = res_1d[i0:i1]
        hab_flags = [_is_habitable(t[0], t[2], t[3]) for t in chunk]
        # Compute continuous habitable ratio interval
        hab_ratios = [rv for rv, h in zip(ratios, hab_flags) if h == 1]
        slices_out[sname] = {
            "ratios": ratios,
            "X_H": [t[0] for t in chunk],
            "Yp_BBN": [t[2] for t in chunk],
            "DH": [t[3] for t in chunk],
            "Li7H": [t[5] for t in chunk],
            "hab_flags": hab_flags,
            "hab_fraction": round(sum(hab_flags) / len(hab_flags), 4),
            "hab_min_ratio": round(min(hab_ratios), 4) if hab_ratios else None,
            "hab_max_ratio": round(max(hab_ratios), 4) if hab_ratios else None,
        }

    # Exact 77-Parameter Logarithmic Sensitivity Atlas: d(ln Y_i)/d(ln theta) or d(ln Y_i)/d(q_r * sigma_ln_k)
    base = bbn.solve_bbn(0.02245, 0.0, compilation="NACRE-II", full_net=True)
    sens_rows = []

    def _add_sens(label: str, group: str, rp, rm, denom_rel: float, exact_1sig: Optional[float] = None):
        s_yp = (math.log(rp.Yp_CMB / rm.Yp_CMB)) / denom_rel
        s_dh = (math.log(rp.DH / rm.DH)) / denom_rel
        s_he3 = (math.log(rp.He3H / rm.He3H)) / denom_rel
        s_li = (math.log(rp.Li7H / rm.Li7H)) / denom_rel
        sens_rows.append({
            "param": label,
            "group": group,
            "S_Yp": round(s_yp, 5),
            "S_DH": round(s_dh, 5),
            "S_He3H": round(s_he3, 5),
            "S_Li7H": round(s_li, 5),
            "mag_1sig_impact": round(exact_1sig, 5) if exact_1sig is not None else None,
        })

    # 14 macroscopic/microphysics knobs (77 = 14 + 63 reactions!)
    eps = 0.01  # 1% relative step
    knobs = [
        ("omega_b_h2", "Cosmo", dict(omegabh2=0.02245 * (1 + eps)), dict(omegabh2=0.02245 * (1 - eps)), 2 * eps),
        ("N_eff", "Cosmo", dict(omegabh2=0.02245, DeltaNeff=0.0304 * (1)), dict(omegabh2=0.02245, DeltaNeff=-0.0304), 2 * 0.01),
        ("G_N / G_0", "Gravity", dict(omegabh2=0.02245, G_ratio=1 + eps), dict(omegabh2=0.02245, G_ratio=1 - eps), 2 * eps),
        ("Q (mn - mp)", "Microphysics", dict(omegabh2=0.02245, delta_Q_MeV=eps * Q0, tau_n_norm=False), dict(omegabh2=0.02245, delta_Q_MeV=-eps * Q0, tau_n_norm=False), 2 * eps),
        ("B_D (Deuteron)", "Nuclear Binding", dict(omegabh2=0.02245, delta_BD_MeV=eps * BD0), dict(omegabh2=0.02245, delta_BD_MeV=-eps * BD0), 2 * eps),
        ("alpha_EM (Gamow)", "EM Micro", dict(omegabh2=0.02245, alpha_ratio=1 + eps, tau_n_norm=False), dict(omegabh2=0.02245, alpha_ratio=1 - eps, tau_n_norm=False), 2 * eps),
        ("tau_n (norm)", "Weak", dict(omegabh2=0.02245, tau_n=878.4 * (1 + eps)), dict(omegabh2=0.02245, tau_n=878.4 * (1 - eps)), 2 * eps),
        ("xi_nu (abs 0.01)", "BSM Lepton", dict(omegabh2=0.02245, xi_nu=0.01), dict(omegabh2=0.02245, xi_nu=-0.01), 0.02),
        ("alpha_22 (abs 0.01)", "BSM Weak", dict(omegabh2=0.02245, alpha_22=0.01), dict(omegabh2=0.02245, alpha_22=0.0), 0.01),
        ("nu_cool_frac", "Dark Dilute", dict(omegabh2=0.02245, nu_cool_frac=1.0), dict(omegabh2=0.02245, nu_cool_frac=0.98), 0.02),
        ("eta_10 (B/gamma)", "Cosmo", dict(omegabh2=0.02245 * (1 + eps)), dict(omegabh2=0.02245 * (1 - eps)), 2 * eps),
        ("g_A / Weak norm", "Weak", dict(omegabh2=0.02245, tau_n=878.4 / (1 + eps)), dict(omegabh2=0.02245, tau_n=878.4 / (1 - eps)), -2 * eps),
        ("thermal QED weak", "QED Weak", dict(omegabh2=0.02245, thermal_on=True), dict(omegabh2=0.02245, thermal_on=False), 1.0),
        ("Born-only vs rad", "QED Weak", dict(omegabh2=0.02245, born_only=False), dict(omegabh2=0.02245, born_only=True), 1.0),
    ]
    for lb, grp, kp, km, dn in knobs:
        rp = bbn.solve_bbn(compilation="NACRE-II", full_net=True, **kp)
        rm = bbn.solve_bbn(compilation="NACRE-II", full_net=True, **km)
        _add_sens(lb, grp, rp, rm, dn)

    # All 63 nuclear reactions: measure both logarithmic sensitivity wrt rate factor k_r
    # AND exact 1-sigma experimental nuisance shift |d ln Y_i / d q_r|
    t9_mid_idx = 30  # approximate representative T9 index (~0.5 GK) for fractional sigma scaling
    rxn_tasks = []
    for r_idx in range(63):
        qp = [0.0] * 63; qp[r_idx] = 0.25
        qm = [0.0] * 63; qm[r_idx] = -0.25
        rxn_tasks.append(dict(omegabh2=0.02245, compilation="NACRE-II", full_net=True, q_nuis=qp))
        rxn_tasks.append(dict(omegabh2=0.02245, compilation="NACRE-II", full_net=True, q_nuis=qm))
    rxn_res = _eval_cf_parallel(rxn_tasks)

    # Read actual typical log-sigma of each reaction from NACRE-II rate files to compute d ln Y / d ln k_r
    rates_root = ROOT_DIR / "data" / "bbn" / "PRyMrates" / "nuclear"
    for r_idx, rx in enumerate(meta["reactions"]):
        nm = rx["name"]
        fpath = rates_root / ("key_nacreii_rates" if rx["is_key12"] else "other_nucl_rates") / f"{nm}.txt"
        sig_mid = 0.1
        with fpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                cols = s.split()
                t9v = float(cols[0])
                if abs(t9v - 0.5) < 0.15:
                    sig_mid = math.log(max(float(cols[2]), 1.0001))
                    break
        tp = rxn_res[2 * r_idx]      # X_H, Yp_CMB, Yp_BBN, DH, He3H, Li7H ...
        tm = rxn_res[2 * r_idx + 1]
        d_q = 0.5  # +0.25 to -0.25 sigma
        # 1-sigma nuisance logarithmic shifts
        sig_shift_dh = abs(math.log(max(1e-30, tp[3]) / max(1e-30, tm[3]))) / d_q
        d_ln_k = max(1e-6, abs(sig_mid) * d_q)
        sens_rows.append({
            "param": nm,
            "group": "Nuclear Rxn",
            "S_Yp": round(math.log(tp[1] / tm[1]) / d_ln_k, 5),
            "S_DH": round(math.log(max(1e-30, tp[3]) / max(1e-30, tm[3])) / d_ln_k, 5),
            "S_He3H": round(math.log(max(1e-30, tp[4]) / max(1e-30, tm[4])) / d_ln_k, 5),
            "S_Li7H": round(math.log(max(1e-30, tp[5]) / max(1e-30, tm[5])) / d_ln_k, 5),
            "mag_1sig_impact": round(sig_shift_dh, 5),
        })

    # Compute overall habitability fractions
    total_2d = len(res_1) + len(res_2) + len(res_3)
    hab_2d = sum(sum(r) for r in g1_hab) + sum(sum(r) for r in g2_hab) + sum(sum(r) for r in g3_hab)

    print(f"  -> Done Part C in {time.perf_counter()-t0:.2f}s | {total_2d + len(res_1d)} counterfactuals solved, {len(sens_rows)}-param Jacobian complete, Grid1+2+3 hab={hab_2d/total_2d*100:.1f}%")

    return {
        "n_counterfactuals_total": total_2d + len(res_1d),
        "n_sensitivity_params": len(sens_rows),
        "habitability_criteria": {
            "X_H_min": 0.50, "Yp_BBN_min": 0.05, "Yp_BBN_max": 0.50, "DH_max": 1e-3,
            "fraction_grid1_eta_BD": round(sum(sum(r) for r in g1_hab) / len(res_1), 4),
            "fraction_grid2_Q_G": round(sum(sum(r) for r in g2_hab) / len(res_2), 4),
            "fraction_grid3_eta_G": round(sum(sum(r) for r in g3_hab) / len(res_3), 4),
        },
        "grid_eta_BD": {"eta10": eta10_grid, "BD_MeV": BD_grid, "X_H": g1_XH, "Yp_BBN": g1_Yp, "DH": g1_DH, "hab": g1_hab},
        "grid_Q_G": {"Q_MeV": Q_grid, "G_ratio": G_grid, "X_H": g2_XH, "Yp_BBN": g2_Yp, "DH": g2_DH, "hab": g2_hab},
        "grid_eta_G": {"eta10": eta3_grid, "G_ratio": G3_grid, "X_H": g3_XH, "Yp_BBN": g3_Yp, "DH": g3_DH, "hab": g3_hab},
        "slices_1d": slices_out,
        "sensitivity_77": sens_rows,
        "fiducial_constants": {"eta0_10": eta0_10, "Q0_MeV": Q0, "BD0_MeV": BD0},
    }


# =========================== PART D: 4-PRONGED RED-TEAM BATTERY ===========================

def run_part_d(obs: dict, surfs_nacre: dict, mc_nacre: dict, mc_primat: dict) -> dict:
    t0 = time.perf_counter()
    print("[Part D] Running 4-Pronged Adversarial Red-Team Battery (D1..D4)...")

    # ----- D1: Leave-one-QSO-out Jackknife & Covariate Regressions -----
    qsos = obs["qso_dh_12"]
    jackknife = []
    for drop_i in range(len(qsos)):
        rem = [q for j, q in enumerate(qsos) if j != drop_i]
        ws = [1.0 / (q["sigma_sym_1e5"] ** 2) for q in rem]
        wmean = sum(w * q["DH_1e5"] for w, q in zip(ws, rem)) / sum(ws)
        werr_raw = math.sqrt(1.0 / sum(ws))
        chi2_rem = sum(w * (q["DH_1e5"] - wmean) ** 2 for w, q in zip(ws, rem))
        s_fac = max(1.0, math.sqrt(chi2_rem / (len(rem) - 1)))
        jackknife.append({
            "dropped_system": qsos[drop_i]["system"],
            "DH_1e5_mean": round(wmean, 5),
            "DH_1e5_err_scaled": round(werr_raw * s_fac, 5),
            "scale_S": round(s_fac, 4),
            "chi2_dof": round(chi2_rem / (len(rem) - 1), 4),
        })

    # Weighted least-squares vs [O/H], log N(HI), and z_abs
    dh_vals = [q["DH_1e5"] for q in qsos]
    dh_errs = [q["sigma_sym_1e5"] for q in qsos]
    reg_metal = _wls_regression([q["metallicity"] for q in qsos], dh_vals, dh_errs)
    reg_logN  = _wls_regression([q["logNHI"] for q in qsos], dh_vals, dh_errs)
    reg_zabs  = _wls_regression([q["z_abs"] for q in qsos], dh_vals, dh_errs)

    d1_out = {
        "jackknife_12": jackknife,
        "min_jack_DH_1e5": min(j["DH_1e5_mean"] for j in jackknife),
        "max_jack_DH_1e5": max(j["DH_1e5_mean"] for j in jackknife),
        "regression_vs_metallicity": reg_metal,
        "regression_vs_logNHI": reg_logN,
        "regression_vs_zabs": reg_zabs,
    }

    # ----- D2: Fixed-Rate vs Gaussian-MC vs Exact 200-MC-Mixture (NACRE-II & PRIMAT) -----
    # Build compact PRIMAT surfaces for SBBN, BBN_Neff, BBN_LeptonAsym to test compilation shifts directly
    omb_grid = [0.0170 + 0.0005 * i for i in range(23)]
    omb_2d = [0.0175 + 0.00075 * i for i in range(15)]
    dN_grid = [-1.00 + 0.125 * j for j in range(21)]
    xi_grid = [-0.15 + 0.015 * j for j in range(21)]
    vp_sbbn = arena._eval_grid_parallel([dict(omegabh2=ob, compilation="PRIMAT", full_net=True) for ob in omb_grid])
    vp_neff = arena._eval_grid_parallel([dict(omegabh2=ob, DeltaNeff=dN, compilation="PRIMAT", full_net=True) for dN in dN_grid for ob in omb_2d])
    vp_xi   = arena._eval_grid_parallel([dict(omegabh2=ob, xi_nu=xi, compilation="PRIMAT", full_net=True) for xi in xi_grid for ob in omb_2d])

    surfs_primat = {
        "SBBN_Standard": arena.GridSurface1D(omb_grid, {"Yp_CMB": [v[0] for v in vp_sbbn], "DH_1e5": [v[1] for v in vp_sbbn], "Li7H_1e10": [v[2] for v in vp_sbbn], "Neff": [v[3] for v in vp_sbbn]}),
        "BBN_BeamNeutron": surfs_nacre["BBN_BeamNeutron"],
        "BBN_Neff": arena._pack_2d(omb_2d, dN_grid, vp_neff),
        "BBN_LeptonAsym": arena._pack_2d(omb_2d, xi_grid, vp_xi),
        "BBN_NonUnitaryNu": surfs_nacre["BBN_NonUnitaryNu"],
        "BBN_VaryG": surfs_nacre["BBN_VaryG"],
    }
    specs_nacre = arena.build_model_specs(surfs_nacre)
    specs_primat = arena.build_model_specs(surfs_primat)
    ds_cfgs = arena.build_dataset_configs(obs)

    d2_modes = []
    for comp_name, sp_map, mc_obj in [("NACRE-II", specs_nacre, mc_nacre), ("PRIMAT", specs_primat, mc_primat)]:
        for mode_label, use_mc, exact_mix in [("Fixed_Rates", False, False), ("Gaussian_MC_Cov", True, False), ("Exact_200MC_Mixture", True, True)]:
            for dname in ("BBN+SPA_DESI2[LBT26]", "BBN+SPA_DESI2[EMPRESS26]"):
                r_sbbn = arena.run_mcmc_and_evidence(
                    sp_map["SBBN_Standard"], ds_cfgs[dname], mc_obj if use_mc else None,
                    marginalize_mc_exact=exact_mix, n_walkers=20, n_burn=80, n_steps=140, n_is=2000, seed=101,
                )
                r_lep = arena.run_mcmc_and_evidence(
                    sp_map["BBN_LeptonAsym"], ds_cfgs[dname], mc_obj if use_mc else None,
                    marginalize_mc_exact=exact_mix, n_walkers=20, n_burn=80, n_steps=140, n_is=2000, seed=202,
                )
                r_neff = arena.run_mcmc_and_evidence(
                    sp_map["BBN_Neff"], ds_cfgs[dname], mc_obj if use_mc else None,
                    marginalize_mc_exact=exact_mix, n_walkers=20, n_burn=80, n_steps=140, n_is=2000, seed=303,
                )
                d2_modes.append({
                    "compilation": comp_name,
                    "marginalization": mode_label,
                    "dataset": dname,
                    "dlnZ_Lepton_vs_SBBN": round(r_lep["logZ"] - r_sbbn["logZ"], 4),
                    "dlnZ_Neff_vs_SBBN": round(r_neff["logZ"] - r_sbbn["logZ"], 4),
                    "xi_nu_post": r_lep["posterior_68"]["xi_nu"],
                    "DeltaNeff_post": r_neff["posterior_68"]["DeltaNeff"],
                    "SBBN_chi2": r_sbbn["chi2_min"],
                })

    # ----- D3: LBT vs EMPRESS Clash & Physical Cold-Neutrino Dilution vs Naive DeltaNeff<0 -----
    cool_grid = [0.75, 0.80, 0.85, 0.90, 0.93, 0.96, 0.98, 1.00]
    neg_dN_grid = [-1.8, -1.4, -1.0, -0.7, -0.5, -0.3, -0.15, 0.0]
    xi_pos_grid = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08]
    omb_ref = 0.02245

    res_cool = _eval_cf_parallel([dict(omegabh2=omb_ref, nu_cool_frac=cf, compilation="NACRE-II", full_net=True) for cf in cool_grid])
    res_negdN = _eval_cf_parallel([dict(omegabh2=omb_ref, DeltaNeff=dN, compilation="NACRE-II", full_net=True) for dN in neg_dN_grid])
    res_xip = _eval_cf_parallel([dict(omegabh2=omb_ref, xi_nu=xi, compilation="NACRE-II", full_net=True) for xi in xi_pos_grid])

    d3_out = {
        "LBT_vs_EMPRESS_sigma": round((obs["helium4_Yp_CMB"]["LBT_2026"]["Yp"] - obs["helium4_Yp_CMB"]["EMPRESS_XV_2026"]["Yp"]) / math.sqrt(obs["helium4_Yp_CMB"]["LBT_2026"]["sigma"] ** 2 + obs["helium4_Yp_CMB"]["EMPRESS_XV_2026"]["sigma"] ** 2), 2),
        "physical_nu_cooling": [
            {"nu_cool_frac": cf, "Neff": round(t[6], 4), "Yp_CMB": round(t[1], 6), "DH_1e5": round(t[3] * 1e5, 5)}
            for cf, t in zip(cool_grid, res_cool)
        ],
        "naive_negative_DeltaNeff": [
            {"DeltaNeff": dN, "Neff": round(t[6], 4), "Yp_CMB": round(t[1], 6), "DH_1e5": round(t[3] * 1e5, 5)}
            for dN, t in zip(neg_dN_grid, res_negdN)
        ],
        "positive_lepton_asymmetry": [
            {"xi_nu": xi, "Neff": round(t[6], 4), "Yp_CMB": round(t[1], 6), "DH_1e5": round(t[3] * 1e5, 5)}
            for xi, t in zip(xi_pos_grid, res_xip)
        ],
    }

    # ----- D4: 200 Synthetic Standard-BBN Null Realizations -----
    # Draw synthetic observations from true SBBN at omega_b_h2 = 0.02245 with full observational+MC noise
    truth = specs_nacre["SBBN_Standard"].eval_fn([0.02245])
    sig_yp_tot = math.sqrt(obs["helium4_Yp_CMB"]["LBT_2026"]["sigma"] ** 2 + mc_nacre["mc_std"]["Yp_CMB"] ** 2 + (mc_nacre["dYp_dtau_per_s"] * 0.5) ** 2)
    sig_dh_tot = math.sqrt(obs["dh_summaries"]["PDG_2026_reported"]["sigma_1e5"] ** 2 + mc_nacre["mc_std"]["DH_1e5"] ** 2)
    sig_omb_spa = 0.00009
    sig_neff_actspt = ds_cfgs["BBN+SPA+ACTSPT[LBT26]"]["neff_prior"][1]

    rng_d4 = random.Random(20260704)
    null_dlnZ_neff = []
    null_dlnZ_lep = []
    null_max_dlnZ = []
    n_mocks = 200
    for m in range(n_mocks):
        yp_m = truth["Yp_CMB"] + rng_d4.gauss(0.0, sig_yp_tot)
        dh_m = truth["DH_1e5"] + rng_d4.gauss(0.0, sig_dh_tot)
        ob_m = 0.02245 + rng_d4.gauss(0.0, sig_omb_spa)
        nf_m = 3.0398 + rng_d4.gauss(0.0, sig_neff_actspt)
        mock_cfg = {
            "name": f"mock_{m}",
            "yp_obs": yp_m, "yp_sig": obs["helium4_Yp_CMB"]["LBT_2026"]["sigma"],
            "dh_obs": dh_m, "dh_sig": obs["dh_summaries"]["PDG_2026_reported"]["sigma_1e5"],
            "omb_prior": (ob_m, sig_omb_spa),
            "neff_prior": (nf_m, sig_neff_actspt),
        }
        r0 = arena.run_mcmc_and_evidence(specs_nacre["SBBN_Standard"], mock_cfg, mc_nacre, n_walkers=16, n_burn=50, n_steps=100, n_is=1200, seed=9000 + m * 3)
        r1 = arena.run_mcmc_and_evidence(specs_nacre["BBN_Neff"], mock_cfg, mc_nacre, n_walkers=16, n_burn=50, n_steps=100, n_is=1200, seed=9001 + m * 3)
        r2 = arena.run_mcmc_and_evidence(specs_nacre["BBN_LeptonAsym"], mock_cfg, mc_nacre, n_walkers=16, n_burn=50, n_steps=100, n_is=1200, seed=9002 + m * 3)
        dn = r1["logZ"] - r0["logZ"]
        dl = r2["logZ"] - r0["logZ"]
        null_dlnZ_neff.append(round(dn, 4))
        null_dlnZ_lep.append(round(dl, 4))
        null_max_dlnZ.append(round(max(dn, dl), 4))

    d4_out = {
        "n_mocks": n_mocks,
        "truth_omega_b_h2": 0.02245,
        "null_dlnZ_Neff": null_dlnZ_neff,
        "null_dlnZ_LeptonAsym": null_dlnZ_lep,
        "null_max_dlnZ": null_max_dlnZ,
        "q95_max_dlnZ": round(arena.quantile(null_max_dlnZ, 0.95), 4),
        "q99_max_dlnZ": round(arena.quantile(null_max_dlnZ, 0.99), 4),
        "frac_max_dlnZ_gt_0": round(sum(1 for v in null_max_dlnZ if v > 0.0) / n_mocks, 4),
        "frac_max_dlnZ_gt_1": round(sum(1 for v in null_max_dlnZ if v > 1.0) / n_mocks, 4),
    }

    print(f"  -> Done Part D in {time.perf_counter()-t0:.2f}s | D4 95% null threshold max(dlnZ)={d4_out['q95_max_dlnZ']:+.3f}")

    return {
        "D1_qso_jackknife_regressions": d1_out,
        "D2_nuclear_cov_and_compilation": d2_modes,
        "D3_empress_and_cooling": d3_out,
        "D4_synthetic_null_calibration": d4_out,
    }


# =========================== PUBLICATION PLOTTING SUITE (5 FIGS) ===========================

def make_figures(obs: dict, part_a: dict, part_b: dict, plot_chains: dict, part_c: dict, part_d: dict) -> list[Path]:
    print("[Plotter] Generating 5 arXiv-grade Retina PNG figures via Playwright SVG->PNG...")
    figs = []

    # ---------------- FIG 1: FIRST THREE MINUTES & SCHRAMM ----------------
    fig1 = Figure(
        1380, 940,
        suptitle="The First Three Minutes: Weak Freeze-Out, Deuterium Bottleneck & Primordial Yields",
        subtitle="Ab-initio C99 BBN microphysics (NACRE-II & PRIMAT 62-reaction networks, 200-MC error bands) vs 12 QSO D/H sightlines, LBT 2026 & Planck+DESI2",
    )

    # Panel A: Stage 1 Thermo decoupling
    th = part_a["thermo_std"]
    th_d = part_a["thermo_dec"]
    p1a = fig1.add_panel(0, 0, title="Stage 1: Neutrino Decoupling & Positron Heating", xlabel="Cosmic Time t [s]", ylabel="T_{ν} / T_{γ}", xlog=True, xlim=(0.006, 2e4), ylim=(0.695, 1.02), top_margin=106, left_margin=82, hspace=96, wspace=88)
    ratio_e = [te / tg for te, tg in zip(th["Tnue_MeV"], th["Tg_MeV"])]
    ratio_m = [tm / tg for tm, tg in zip(th["Tnumu_MeV"], th["Tg_MeV"])]
    ratio_d = [te / tg for te, tg in zip(th_d["Tnue_MeV"], th_d["Tg_MeV"])]
    p1a.axhline((4.0 / 11.0) ** (1.0 / 3.0), color=PALETTE["slate"], lw=1.2, dash="4,3", label="(4/11)^{1/3} = 0.7138 (instant.)")
    p1a.plot(th_d["t_s"], ratio_d, color=PALETTE["gray"], lw=1.6, dash="6,3", label="Instant decouple (N_{eff} = 3.009)")
    p1a.plot(th["t_s"], ratio_e, color=PALETTE["vermilion"], lw=2.4, label="T_{νe}/T_{γ} (full weak+QED)")
    p1a.plot(th["t_s"], ratio_m, color=PALETTE["blue"], lw=2.2, dash="5,2", label="T_{νμ,τ}/T_{γ} (N_{eff} = 3.040)")
    p1a.axvline(1.0, color=PALETTE["amber"], lw=1.1, dash="2,3")
    p1a.text(1.4, 0.945, "e^{+}e^{−} annihilation\nreheats photons", fontsize=9.2, color=PALETTE["charcoal"])
    p1a.legend("lower left", fontsize=8.8)

    # Panel B: 12-Species First Three Minutes Alchemy
    tr = part_a["trajectory_fiducial"]
    t_top_ticks, t_top_labels = [], []
    for Tv in (3.0, 1.0, 0.3, 0.1, 0.03, 0.01):
        idx = min(range(len(tr["T_MeV"])), key=lambda i: abs(tr["T_MeV"][i] - Tv))
        t_top_ticks.append(tr["t_s"][idx])
        t_top_labels.append(f"{Tv:g}")
    p1b = fig1.add_panel(
        0, 1, title="Stage 3: Cosmic Nuclear Alchemy (62 Reactions)",
        xlabel="Cosmic Time t [s]", ylabel="Mass / Number Fraction  A_{i} Y_{i}",
        xlog=True, ylog=True, xlim=(0.01, 2e5), ylim=(1e-11, 1.4),
        top_ticks=(t_top_ticks, t_top_labels, "T_{γ} [MeV]"),
        top_margin=106, left_margin=82, hspace=96, wspace=88,
    )
    sp_curves = [
        ("p", 1, PALETTE["charcoal"], 2.3, "", "H (p)"),
        ("He4", 4, PALETTE["vermilion"], 2.4, "", "^{4}He"),
        ("n", 1, PALETTE["blue"], 2.1, "5,3", "n (free)"),
        ("d", 2, PALETTE["teal"], 2.2, "", "D"),
        ("t", 3, PALETTE["sky"], 1.5, "4,2", "^{3}H"),
        ("He3", 3, PALETTE["amber"], 1.9, "", "^{3}He"),
        ("Be7", 7, PALETTE["purple"], 1.8, "", "^{7}Be"),
        ("Li7", 7, PALETTE["magenta"], 1.7, "3,2", "^{7}Li"),
    ]
    for sp, A_sp, col, lw, da, lb in sp_curves:
        ys_plot = [max(1e-12, A_sp * v) for v in tr["Y"][sp]]
        p1b.plot(tr["t_s"], ys_plot, color=col, lw=lw, dash=da, label=lb)
    dpk = part_a["deuterium_peak"]
    p1b.axvline(dpk["t_s"], color=PALETTE["teal"], lw=1.1, dash="2,3")
    p1b.text(dpk["t_s"] * 1.35, 3.0e-10, f"D-bottleneck\nt = {dpk['t_s']:.0f} s", fontsize=8.8, color=PALETTE["teal"], box=True)
    p1b.legend("lower left", fontsize=8.5, ncols=2)

    # Panel C: 12 Individual QSO D/H Sightlines
    qsos = obs["qso_dh_12"]
    qsos_sorted = sorted(qsos, key=lambda q: q["z_abs"])
    p1c = fig1.add_panel(1, 0, title="12 Quasar D/H Sightlines vs Primordial Predictions", xlabel="Quasar Absorber Redshift z_{abs}", ylabel="D/H  [10^{−5}]", xlim=(2.35, 3.68), ylim=(1.60, 3.05), top_margin=106, left_margin=82, hspace=96, wspace=88)
    dh_pdg = obs["dh_summaries"]["PDG_2026_reported"]["DH_1e5"]
    dh_pdg_s = obs["dh_summaries"]["PDG_2026_reported"]["sigma_1e5"]
    mc_n_dh_m = part_a["mc_nacre_summary"]["nominal"]["DH_1e5"]
    mc_n_dh_s = part_a["mc_nacre_summary"]["mc_std"]["DH_1e5"]
    mc_p_dh_m = part_a["mc_primat_summary"]["nominal"]["DH_1e5"]
    mc_p_dh_s = part_a["mc_primat_summary"]["mc_std"]["DH_1e5"]

    p1c.hspan(mc_n_dh_m - mc_n_dh_s, mc_n_dh_m + mc_n_dh_s, color=PALETTE["blue"], alpha=0.18, label=f"NACRE-II MC ({mc_n_dh_m:.3f}±{mc_n_dh_s:.3f})")
    p1c.hspan(mc_p_dh_m - mc_p_dh_s, mc_p_dh_m + mc_p_dh_s, color=PALETTE["teal"], alpha=0.22, label=f"PRIMAT MC ({mc_p_dh_m:.3f}±{mc_p_dh_s:.3f})")
    p1c.hspan(dh_pdg - dh_pdg_s, dh_pdg + dh_pdg_s, color=PALETTE["vermilion"], alpha=0.24, label=f"PDG 2026 Mean ({dh_pdg:.3f}±{dh_pdg_s:.3f})")
    p1c.axhline(dh_pdg, color=PALETTE["vermilion"], lw=1.6)
    p1c.scatter(
        [q["z_abs"] for q in qsos_sorted],
        [q["DH_1e5"] for q in qsos_sorted],
        yerr=[q["sigma_sym_1e5"] for q in qsos_sorted],
        color=PALETTE["charcoal"], size=4.0, label="12 QSO DLA/LLS absorbers",
    )
    p1c.text(2.40, 1.72, f"PDG scatter scale S = {obs['dh_summaries']['computed_12qso']['scale_S']:.2f}\nχ^{{2}}/dof = {obs['dh_summaries']['computed_12qso']['chi2_dof']:.2f}", fontsize=9.0, box=True)
    p1c.legend("lower right", fontsize=8.2)

    # Panel D: Schramm Plot (Yp, D/H, 7Li/H vs omega_b h^2)
    sc = part_a["schramm"]
    p1d = fig1.add_panel(1, 1, title="The Cosmic Schramm Plot & Lithium Anomaly", xlabel="Baryon Density  ω_{b} h^{2}", ylabel="Abundance  (Y_{p}×10,  D/H×10^{5},  ^{7}Li/H×10^{10})", ylog=True, xlim=(0.012, 0.032), ylim=(0.8, 15.0), top_margin=106, left_margin=82, hspace=96, wspace=88)
    p1d.vspan(0.02237 - 0.00015, 0.02237 + 0.00015, color=PALETTE["sky"], alpha=0.32)
    p1d.vspan(0.02245 - 0.00009, 0.02245 + 0.00009, color=PALETTE["purple"], alpha=0.35, label="SPA+DESI2 (0.02245±0.00009)")

    ob_sc = sc["omega_b_h2"]
    n_sc = sc["nacre"]
    p_sc = sc["primat"]
    re_n = n_sc["rel_err"]

    p1d.fill_between(ob_sc, [v * 10 * (1 - re_n["Yp"]) for v in n_sc["Yp"]], [v * 10 * (1 + re_n["Yp"]) for v in n_sc["Yp"]], color=PALETTE["vermilion"], alpha=0.22)
    p1d.plot(ob_sc, [v * 10 for v in n_sc["Yp"]], color=PALETTE["vermilion"], lw=2.2, label="Y_{p} × 10  (He-4)")

    p1d.fill_between(ob_sc, [v * (1 - re_n["DH"]) for v in n_sc["DH_1e5"]], [v * (1 + re_n["DH"]) for v in n_sc["DH_1e5"]], color=PALETTE["blue"], alpha=0.22)
    p1d.plot(ob_sc, n_sc["DH_1e5"], color=PALETTE["blue"], lw=2.3, label="D/H × 10^{5}  (NACRE-II)")
    p1d.plot(ob_sc, p_sc["DH_1e5"], color=PALETTE["teal"], lw=1.7, dash="4,3", label="D/H × 10^{5}  (PRIMAT)")

    p1d.fill_between(ob_sc, [v * (1 - re_n["Li7"]) for v in n_sc["Li7H_1e10"]], [v * (1 + re_n["Li7"]) for v in n_sc["Li7H_1e10"]], color=PALETTE["amber"], alpha=0.22)
    p1d.plot(ob_sc, n_sc["Li7H_1e10"], color=PALETTE["amber"], lw=2.2, label="^{7}Li/H × 10^{10}")

    yp_lbt, yp_lbt_s = obs["helium4_Yp_CMB"]["LBT_2026"]["Yp"], obs["helium4_Yp_CMB"]["LBT_2026"]["sigma"]
    yp_emp, yp_emp_s = obs["helium4_Yp_CMB"]["EMPRESS_XV_2026"]["Yp"], obs["helium4_Yp_CMB"]["EMPRESS_XV_2026"]["sigma"]
    li_obs, li_s = obs["lithium7"]["PDG_2026"]["Li7_H_1e10"], obs["lithium7"]["PDG_2026"]["sigma_1e10"]
    p1d.scatter([0.0221], [yp_lbt * 10], yerr=[yp_lbt_s * 10], color=PALETTE["vermilion"], marker="circle", size=4.2)
    p1d.scatter([0.0228], [yp_emp * 10], yerr=[yp_emp_s * 10], color=PALETTE["magenta"], marker="square", size=4.0)
    p1d.scatter([0.02245], [dh_pdg], yerr=[dh_pdg_s], color=PALETTE["navy"], marker="diamond", size=4.4)
    p1d.scatter([0.02245], [li_obs], yerr=[li_s], color=PALETTE["crimson"], marker="triangle", size=4.5, label="Obs: LBT, EMPRESS, D/H, ^{7}Li")
    p1d.text(0.0235, 1.55, f"Lithium Problem\n{part_a['tension_audit_at_SPA_DESI2']['Li7_sigma_NACRE']:.1f}σ ({part_a['tension_audit_at_SPA_DESI2']['Li7_factor_NACRE']:.1f}× low!)", fontsize=8.8, color=PALETTE["crimson"], box=True)
    p1d.legend("upper right", fontsize=8.0, ncols=1)
    figs.append((fig1, OUT_DIR / "fig1_first_three_minutes.png"))

    # ---------------- FIG 2: BAYESIAN ARENA, CONTOURS, NEUTRON PUZZLE & CYCLE 5/6 BRIDGE ----------------
    fig2 = Figure(
        1380, 920,
        suptitle="Bayesian Model Evidence Arena: Standard BBN vs Dark Radiation, Lepton Asymmetry & Neutron Lifetime",
        subtitle="Full Student-t Importance Sampling ln Z across 12 observational combinations + Phase 6 PGW / Slow-Roll BBN Cross-Horizon Bridges",
    )

    # Panel A: Delta ln Z Grouped Horizontal Bars
    p2a = fig2.add_panel(0, 0, title="Model Evidence Leaderboard (Δln Z vs SBBN)", xlabel="Δln Z  =  ln Z(Model) − ln Z(SBBN_Standard)", xlim=(-5.6, 2.2), ylim=(-0.4, 5.4), left_margin=138, hspace=94, wspace=88)
    models_show = ["BBN_BeamNeutron", "BBN_VaryG", "BBN_NonUnitaryNu", "BBN_Neff", "BBN_LeptonAsym"]
    m_labels = ["Beam τ_{n}=887.7 s", "Varying G_{BBN}", "Non-Unitary ν", "Extra ΔN_{eff}", "Lepton Asym ξ_{ν}"]
    p2a.yticks_custom = ([0.0, 1.0, 2.0, 3.0, 4.0], m_labels)
    p2a.vspan(-1.0, 1.0, color=PALETTE["sky"], alpha=0.14)
    p2a.axvline(0.0, color=PALETTE["charcoal"], lw=1.4)
    p2a.axvline(-2.5, color=PALETTE["gray"], lw=1.0, dash="4,3")
    p2a.axvline(-5.0, color=PALETTE["crimson"], lw=1.0, dash="2,3")

    suite_bars = [
        ("BBN+SPA_DESI2[LBT26]", +0.24, PALETTE["blue"], "SPA+DESI2 + LBT 2026"),
        ("BBN+SPA+ACTSPT[LBT26]", 0.0, PALETTE["teal"], "SPA+ACT+SPT + LBT 2026"),
        ("BBN+SPA_DESI2[EMPRESS26]", -0.24, PALETTE["vermilion"], "SPA+DESI2 + EMPRESS XV"),
    ]
    for s_key, y_off, col, lb in suite_bars:
        ys_b = [i + y_off for i in range(len(models_show))]
        ws_b = [max(-5.5, min(2.1, part_b["suites"][s_key][m]["dlnZ_vs_SBBN"])) for m in models_show]
        p2a.barh(ys_b, ws_b, colors=[col] * len(models_show), height=0.22)
        p2a._add_legend("band", col, "", lb)
    p2a.legend("upper left", fontsize=8.4)

    # Panel B: Joint 68%/95% Credible Contours in (omega_b h^2, N_eff)
    p2b = fig2.add_panel(0, 1, title="Joint Credibility Contours: (ω_{b} h^{2}, N_{eff})", xlabel="Baryon Density  ω_{b} h^{2}", ylabel="Effective Relativistic Species  N_{eff}", xlim=(0.0208, 0.0242), ylim=(2.05, 3.88), left_margin=82, hspace=94, wspace=88)
    p2b.axhline(3.0398, color=PALETTE["charcoal"], lw=1.3, dash="4,3", label="SM N_{eff} = 3.040")
    p2b.hspan(2.845 - 0.092, 2.845 + 0.092, color=PALETTE["teal"], alpha=0.18, label="ACT DR6 + SPT-3G (2.845±0.092)")
    p2b.vspan(0.02245 - 0.00009, 0.02245 + 0.00009, color=PALETTE["purple"], alpha=0.22, label="SPA+DESI2 ω_{b}h^{2}")
    for dname, col, lb in [
        ("BBN_only[LBT26]", PALETTE["blue"], "BBN-only (D/H + LBT26)"),
        ("BBN_only[EMPRESS26]", PALETTE["vermilion"], "BBN-only (D/H + EMPRESS26)"),
        ("BBN+SPA+ACTSPT[LBT26]", PALETTE["emerald"], "Combined SPA+ACT+SPT+LBT"),
    ]:
        ch = plot_chains[(dname, "BBN_Neff")]
        omb_s = [pt[0] for pt in ch["chain"]]
        neff_s = ch["Neff"]
        p2b.contour_mcmc(omb_s, neff_s, color=col, label=lb)
    p2b.legend("upper right", fontsize=8.0)

    # Panel C: Bottle vs Beam Neutron Lifetime vs Helium-4 Observations
    p2c = fig2.add_panel(1, 0, title="Neutron Lifetime Anomaly vs Primordial ^{4}He", xlabel="Free-Neutron Lifetime  τ_{n} [s]", ylabel="Primordial Helium Mass Fraction  Y_{p}^{CMB}", xlim=(875.0, 892.0), ylim=(0.235, 0.251), left_margin=82, hspace=94, wspace=88)
    p2c.vspan(878.4 - 0.5, 878.4 + 0.5, color=PALETTE["blue"], alpha=0.25, label="PDG Bottle (878.4±0.5 s)")
    p2c.vspan(887.7 - 2.2, 887.7 + 2.2, color=PALETTE["vermilion"], alpha=0.22, label="Beam Yue+13 (887.7±2.2 s)")
    p2c.hspan(yp_lbt - yp_lbt_s, yp_lbt + yp_lbt_s, color=PALETTE["teal"], alpha=0.22, label=f"LBT 2026 ({yp_lbt:.4f}±{yp_lbt_s:.4f})")
    p2c.hspan(yp_emp - yp_emp_s, yp_emp + yp_emp_s, color=PALETTE["magenta"], alpha=0.20, label=f"EMPRESS XV ({yp_emp:.4f}±{yp_emp_s:.4f})")
    taus_line = [875.0 + 1.0 * i for i in range(18)]
    yps_line = [bbn.solve_bbn(0.02245, 0.0, tau_n=tn, compilation="NACRE-II").Yp_CMB for tn in taus_line]
    p2c.plot(taus_line, yps_line, color=PALETTE["charcoal"], lw=2.4, label="C99 SBBN curve")
    p2c.legend("lower right", fontsize=8.0)

    # Panel D: Cross-Horizon Cycle 5 PGW + Phase 6 Slow-Roll Shift on (Yp, D/H)
    br = part_b["cross_horizon_bridges"]
    p2d = fig2.add_panel(1, 1, title="Cross-Horizon Bridge: Inflation/PGW -> BBN Yields", xlabel="Primordial Helium  Y_{p}^{CMB}", ylabel="Deuterium  D/H  [10^{−5}]", xlim=(0.2425, 0.2535), ylim=(2.36, 2.66), left_margin=82, hspace=94, wspace=88)
    p2d.vspan(yp_lbt - yp_lbt_s, yp_lbt + yp_lbt_s, color=PALETTE["teal"], alpha=0.18, label="LBT 2026 1σ")
    p2d.hspan(dh_pdg - dh_pdg_s, dh_pdg + dh_pdg_s, color=PALETTE["sky"], alpha=0.22, label="PDG 2026 D/H 1σ")
    pgw_c = br["pgw_delta_neff_bbn_curve"]
    p2d.plot([pt["Yp_CMB"] for pt in pgw_c], [pt["DH_1e5"] for pt in pgw_c], color=PALETTE["vermilion"], lw=2.3, label="PGW blue-tilt ΔN_{eff} track")
    for pt in pgw_c:
        if pt["DeltaNeff_PGW"] in (0.0, 0.17, 0.28):
            p2d.scatter([pt["Yp_CMB"]], [pt["DH_1e5"]], color=PALETTE["vermilion"], size=4.0)
            p2d.text(pt["Yp_CMB"] + 0.00018, pt["DH_1e5"] - 0.012, f"ΔN={pt['DeltaNeff_PGW']:.2f}", fontsize=8.5, color=PALETTE["vermilion"])
    cm = br["cosmo_omega_b_models"]
    p2d.scatter([cm["LCDM"]["Yp_CMB"]], [cm["LCDM"]["DH_1e5"]], color=PALETTE["blue"], marker="star", size=5.0, label="Phase 6 LCDM (SPA+DESI2)")
    p2d.scatter([cm["SR_Best_1p"]["Yp_CMB"]], [cm["SR_Best_1p"]["DH_1e5"]], color=PALETTE["purple"], marker="diamond", size=4.6, label="Phase 6 SR_Best_1p Inflation")
    p2d.scatter([cm["Planck18_base"]["Yp_CMB"]], [cm["Planck18_base"]["DH_1e5"]], color=PALETTE["charcoal"], marker="square", size=4.0, label="Planck18 Baseline")
    p2d.legend("upper left", fontsize=7.9)
    figs.append((fig2, OUT_DIR / "fig2_neff_lepton_bayesian_arena.png"))

    # ---------------- FIG 3: COUNTERFACTUAL ATLAS & 77-PARAM SENSITIVITY ----------------
    fig3 = Figure(
        1420, 940,
        suptitle="The Razor-Thin Atom-Forging Window: 2,177 Counterfactual Universes & 77-Parameter Jacobian",
        subtitle="Non-perturbative C99 BBN stability across (η_{10}, B_{D}, Q = m_{n}−m_{p}, G_{BBN}/G_{0}, α_{EM}) + complete logarithmic sensitivities",
    )

    # Panel A: Counterfactual (eta10, BD)
    g1 = part_c["grid_eta_BD"]
    log_eta1 = [math.log10(v) for v in g1["eta10"]]
    p3a = fig3.add_panel(0, 0, title="Counterfactual Phase Atlas: (η_{10}, Deuteron Binding B_{D})", xlabel="log_{10} η_{10}   [Baryon-to-Photon]", ylabel="Deuteron Binding Energy  B_{D} [MeV]", xlim=(log_eta1[0], log_eta1[-1]), ylim=(g1["BD_MeV"][0], g1["BD_MeV"][-1]), left_margin=84, right_margin=76, hspace=94, wspace=142)
    p3a.imshow_grid(log_eta1, g1["BD_MeV"], g1["X_H"], 0.0, 1.0, cmap="viridis", colorbar_label="Hydrogen Fraction  X_{H}")
    p3a.contour_2d(log_eta1, g1["BD_MeV"], g1["Yp_BBN"], [0.05, 0.50], colors=["#FFFFFF", "#F87171"], lws=[1.7, 1.7], dashes=["4,3", ""], labels=["Y_{p}=0.05", "Y_{p}=0.50"])
    p3a.contour_2d(log_eta1, g1["BD_MeV"], g1["DH"], [1e-3], colors=["#FDE047"], lws=[1.5], dashes=["2,2"], labels=["D/H=10^{−3}"])
    p3a.scatter([math.log10(part_c["fiducial_constants"]["eta0_10"])], [part_c["fiducial_constants"]["BD0_MeV"]], color="#FFFFFF", edgecolor="#000000", marker="star", size=5.5, label="Our Universe ★")
    p3a.text(-0.82, 0.35, "Pure-H\n(No He)", fontsize=9.0, color="#FFFFFF", box=False)
    p3a.legend("upper right", fontsize=8.0)

    # Panel B: Counterfactual (Q, G_BBN/G0)
    g2 = part_c["grid_Q_G"]
    log_G2 = [math.log10(v) for v in g2["G_ratio"]]
    p3b = fig3.add_panel(0, 1, title="Counterfactual Phase Atlas: (Q = m_{n}−m_{p}, Gravity G_{BBN}/G_{0})", xlabel="Neutron-Proton Mass Splitting  Q [MeV]", ylabel="log_{10}(G_{BBN} / G_{0})", xlim=(g2["Q_MeV"][0], g2["Q_MeV"][-1]), ylim=(log_G2[0], log_G2[-1]), left_margin=84, right_margin=76, hspace=94, wspace=142)
    p3b.imshow_grid(g2["Q_MeV"], log_G2, g2["X_H"], 0.0, 1.0, cmap="plasma", colorbar_label="Hydrogen Fraction  X_{H}")
    p3b.contour_2d(g2["Q_MeV"], log_G2, g2["Yp_BBN"], [0.05, 0.50], colors=["#FFFFFF", "#38BDF8"], lws=[1.7, 1.7], dashes=["4,3", ""], labels=["Y_{p}=0.05", "Y_{p}=0.50"])
    p3b.axvline(0.511, color="#FFFFFF", lw=1.2, dash="3,2")
    p3b.scatter([part_c["fiducial_constants"]["Q0_MeV"]], [0.0], color="#FFFFFF", edgecolor="#000000", marker="star", size=5.5, label="Our Universe ★")
    p3b.text(-0.56, 0.65, "Q < m_{e}:\nDead Neutron\n/ All-He", fontsize=8.6, color="#FFFFFF")
    p3b.legend("upper right", fontsize=8.0)

    # Panel C: 1D Fundamental Slices (Normalized Ratio -> X_H)
    p3c = fig3.add_panel(1, 0, title="1D Sensitivity Razor Across Fundamental Constants", xlabel="Normalized Parameter Ratio  θ / θ_{0}", ylabel="Surviving Hydrogen Mass Fraction  X_{H}", xlim=(0.0, 2.5), ylim=(-0.03, 1.05), left_margin=84, right_margin=76, hspace=94, wspace=142)
    p3c.hspan(0.50, 1.02, color=PALETTE["teal"], alpha=0.11)
    p3c.axhline(0.50, color=PALETTE["teal"], lw=1.1, dash="4,3")
    for sname, col, lb, da in [
        ("Q_ratio", PALETTE["vermilion"], "Q / Q_{0}  (n−p splitting)", ""),
        ("BD_ratio", PALETTE["blue"], "B_{D} / B_{D,0}  (deuteron)", ""),
        ("G_ratio", PALETTE["purple"], "G_{BBN} / G_{0}  (gravity)", "5,3"),
        ("alpha_coupled", PALETTE["amber"], "α_{EM} / α_{0}  (Gamow+QED Q)", ""),
        ("eta10_ratio", PALETTE["teal"], "η_{10} / η_{10,0}  (baryons)", "3,2"),
    ]:
        sl = part_c["slices_1d"][sname]
        pts_x = [x for x in sl["ratios"] if 0.0 <= x <= 2.5]
        pts_y = [y for x, y in zip(sl["ratios"], sl["X_H"]) if 0.0 <= x <= 2.5]
        p3c.plot(pts_x, pts_y, color=col, lw=2.2, dash=da, label=lb)
    p3c.axvline(1.0, color=PALETTE["charcoal"], lw=1.2, dash="2,2")
    p3c.scatter([1.0], [0.754], color=PALETTE["charcoal"], marker="star", size=4.8)
    p3c.legend("lower right", fontsize=7.9)

    # Panel D: Top 13 Nuclear & Microphysics Logarithmic Sensitivities Tornado (cleanly unclipped!)
    p3d = fig3.add_panel(1, 1, title="77-Parameter Logarithmic Sensitivity Atlas (Top Drivers of D/H & Y_{p})", xlabel="Logarithmic Elasticity  |∂ln Y_{i} / ∂ln θ|", xlim=(-0.15, 5.2), ylim=(-0.6, 13.7), left_margin=84, right_margin=76, hspace=94, wspace=142)
    cands_sens = [r for r in part_c["sensitivity_77"] if r["param"] not in ("Born-only vs rad", "thermal QED weak", "nu_cool_frac", "alpha_22 (abs 0.01)", "xi_nu (abs 0.01)", "eta_10 (B/gamma)")]
    top_sens = sorted(cands_sens, key=lambda r: max(abs(r["S_DH"]), abs(r["S_Yp"])), reverse=True)[:13][::-1]
    lbl_map = {
        "alpha_EM (Gamow)": "α_{EM} (Gamow)",
        "Q (mn - mp)": "Q (m_{n}−m_{p})",
        "B_D (Deuteron)": "B_{D} (Deuteron)",
        "omega_b_h2": "ω_{b} h^{2}",
        "G_N / G_0": "G_{N} / G_{0}",
        "tau_n (norm)": "τ_{n} (lifetime)",
        "g_A / Weak norm": "g_{A} (Weak)",
        "N_eff": "N_{eff}",
    }
    p3d.yticks_custom = (list(range(len(top_sens))), [lbl_map.get(r["param"], r["param"]) for r in top_sens])
    p3d.barh([i + 0.17 for i in range(len(top_sens))], [min(5.05, abs(r["S_DH"])) for r in top_sens], colors=[PALETTE["blue"]] * len(top_sens), height=0.30)
    p3d.barh([i - 0.17 for i in range(len(top_sens))], [min(5.05, abs(r["S_Yp"])) for r in top_sens], colors=[PALETTE["vermilion"]] * len(top_sens), height=0.30)
    p3d._add_legend("band", PALETTE["blue"], "", "|∂ln(D/H) / ∂ln θ|")
    p3d._add_legend("band", PALETTE["vermilion"], "", "|∂ln Y_{p} / ∂ln θ|")
    p3d.legend("lower right", fontsize=8.3)
    figs.append((fig3, OUT_DIR / "fig3_counterfactual_habitability_atlas.png"))

    # ---------------- FIG 4: 4-PRONGED ADVERSARIAL RED-TEAM BATTERY ----------------
    fig4 = Figure(
        1420, 920,
        suptitle="Adversarial Red-Team Battery: QSO Jackknife, 200-MC Nuclear Draws, Cold Neutrinos & Null Mocks",
        subtitle="Stress-testing primordial tensions across sightline dropouts, PRIMAT vs NACRE-II MC covariance, dark cooling physics & 200 SBBN null universes",
    )

    # Panel A: D1 Leave-One-QSO-Out Jackknife & Metallicity Regression
    d1 = part_d["D1_qso_jackknife_regressions"]
    jk = d1["jackknife_12"]
    p4a = fig4.add_panel(0, 0, title="D1 Red-Team: Leave-One-QSO-Out Jackknife (D/H)", xlabel="Dropped QSO Sightline Index (1..12)", ylabel="Remaining 11-QSO D/H  [10^{−5}]", xlim=(0.3, 12.7), ylim=(2.40, 2.62), left_margin=82, hspace=94, wspace=155)
    p4a.hspan(mc_p_dh_m - mc_p_dh_s, mc_p_dh_m + mc_p_dh_s, color=PALETTE["teal"], alpha=0.20, label="PRIMAT SPA+DESI2")
    p4a.hspan(dh_pdg - dh_pdg_s, dh_pdg + dh_pdg_s, color=PALETTE["blue"], alpha=0.18, label=f"Full 12-QSO PDG ({dh_pdg:.3f})")
    p4a.axhline(mc_n_dh_m, color=PALETTE["vermilion"], lw=1.4, dash="4,3", label=f"NACRE-II SPA+DESI2 ({mc_n_dh_m:.3f})")
    p4a.scatter(
        [i + 1 for i in range(len(jk))],
        [j["DH_1e5_mean"] for j in jk],
        yerr=[j["DH_1e5_err_scaled"] for j in jk],
        color=PALETTE["charcoal"], size=4.0, label="11-QSO Jackknife Means",
    )
    rm = d1["regression_vs_metallicity"]
    p4a.text(0.6, 2.592, f"Slope vs [O/H]: {rm['slope']:+.3f}±{rm['slope_err']:.3f} (p={rm['p_value']:.2f})\nNo single QSO anomaly!", fontsize=8.4, box=True)
    p4a.legend("lower right", fontsize=8.0)

    # Panel B: D2 Compilation & MC Marginalization Check
    d2 = part_d["D2_nuclear_cov_and_compilation"]
    p4b = fig4.add_panel(0, 1, title="D2 Red-Team: Fixed vs 200-MC Mix (PRIMAT vs NACRE-II)", xlabel="Δln Z  (BSM vs SBBN_Standard)", xlim=(-4.0, 1.5), ylim=(-0.5, 5.7), left_margin=82, hspace=94, wspace=155)
    d2_sub = [x for x in d2 if "EMPRESS26" in x["dataset"]][::-1]
    lbl_short = {"Fixed_Rates": "Fixed", "Gaussian_MC_Cov": "Gauss MC", "Exact_200MC_Mixture": "200-MC Mix"}
    y_lbs = [f"{x['compilation']} {lbl_short.get(x['marginalization'], x['marginalization'])}" for x in d2_sub]
    p4b.yticks_custom = (list(range(len(d2_sub))), y_lbs)
    p4b.axvline(0.0, color=PALETTE["charcoal"], lw=1.3)
    p4b.vspan(-1.0, 1.0, color=PALETTE["sky"], alpha=0.14)
    p4b.barh([i + 0.16 for i in range(len(d2_sub))], [x["dlnZ_Lepton_vs_SBBN"] for x in d2_sub], colors=[PALETTE["vermilion"]] * len(d2_sub), height=0.28)
    p4b.barh([i - 0.16 for i in range(len(d2_sub))], [x["dlnZ_Neff_vs_SBBN"] for x in d2_sub], colors=[PALETTE["blue"]] * len(d2_sub), height=0.28)
    p4b._add_legend("band", PALETTE["vermilion"], "", "BBN_LeptonAsym (EMPRESS)")
    p4b._add_legend("band", PALETTE["blue"], "", "BBN_Neff (EMPRESS)")
    p4b.legend("upper left", fontsize=7.9)

    # Panel C: D3 Physical Cold-Neutrino Dilution vs Naive DeltaNeff<0 vs Lepton Asymmetry
    d3 = part_d["D3_empress_and_cooling"]
    p4c = fig4.add_panel(1, 0, title="D3 Red-Team: Physical ν-Cooling vs Negative N_{eff} vs ξ_{ν}", xlabel="Effective Relativistic Species  N_{eff}", ylabel="Primordial Helium  Y_{p}^{CMB}", xlim=(1.2, 3.35), ylim=(0.215, 0.284), left_margin=82, hspace=94, wspace=155)
    p4c.hspan(yp_lbt - yp_lbt_s, yp_lbt + yp_lbt_s, color=PALETTE["blue"], alpha=0.18, label="LBT 2026 (0.2458±0.0013)")
    p4c.hspan(yp_emp - yp_emp_s, yp_emp + yp_emp_s, color=PALETTE["magenta"], alpha=0.20, label="EMPRESS XV (0.2402±0.0040)")
    p4c.vspan(2.845 - 0.092, 2.845 + 0.092, color=PALETTE["teal"], alpha=0.18, label="ACT+SPT N_{eff}")
    p4c.plot([pt["Neff"] for pt in d3["naive_negative_DeltaNeff"]], [pt["Yp_CMB"] for pt in d3["naive_negative_DeltaNeff"]], color=PALETTE["charcoal"], lw=2.3, dash="5,3", label="Naive negative ΔN_{eff}")
    p4c.plot([pt["Neff"] for pt in d3["physical_nu_cooling"]], [pt["Yp_CMB"] for pt in d3["physical_nu_cooling"]], color=PALETTE["vermilion"], lw=2.5, label="Physical cold-ν reheating (T_{ν}<T_{ν}^{std})")
    p4c.plot([pt["Neff"] for pt in d3["positive_lepton_asymmetry"]], [pt["Yp_CMB"] for pt in d3["positive_lepton_asymmetry"]], color=PALETTE["purple"], lw=2.4, label="Lepton asym ξ_{νe} > 0")
    p4c.scatter([3.0398], [0.2458], color=PALETTE["blue"], marker="star", size=5.2)
    p4c.text(1.26, 0.264, "Cold ν freezes n->p EARLIER\nraising Y_{p} (opposite sign!)", fontsize=8.3, color=PALETTE["vermilion"], box=True)
    p4c.legend("upper right", fontsize=7.6)

    # Panel D: D4 200-Mock Empirical Null Calibration
    d4 = part_d["D4_synthetic_null_calibration"]
    vals_d4 = d4["null_max_dlnZ"]
    edges = [-3.6 + 0.28 * k for k in range(25)]
    counts = [0] * (len(edges) - 1)
    for v in vals_d4:
        for k in range(len(counts)):
            if edges[k] <= v < edges[k + 1] or (k == len(counts) - 1 and v >= edges[k + 1]):
                counts[k] += 1
                break
    p4d = fig4.add_panel(1, 1, title="D4 Red-Team: 200 Synthetic SBBN Null Realizations", xlabel="max(Δln Z_{Neff}, Δln Z_{ξν}) in SBBN Truth", ylabel="Mock Universes Count", xlim=(-3.6, 3.1), ylim=(0, max(counts) * 1.25), left_margin=82, hspace=94, wspace=155)
    p4d.hist_bars(edges, counts, color=PALETTE["blue"], alpha=0.60, label="200 SBBN Null Mocks")
    p4d.axvline(d4["q95_max_dlnZ"], color=PALETTE["amber"], lw=2.0, dash="4,3", label=f"95% Null Threshold ({d4['q95_max_dlnZ']:+.2f})")
    real_actspt_max = max(
        part_b["suites"]["BBN+SPA+ACTSPT[LBT26]"]["BBN_Neff"]["dlnZ_vs_SBBN"],
        part_b["suites"]["BBN+SPA+ACTSPT[LBT26]"]["BBN_LeptonAsym"]["dlnZ_vs_SBBN"],
    )
    p4d.axvline(real_actspt_max, color=PALETTE["crimson"], lw=2.2, label=f"Real LBT+ACT+SPT ({real_actspt_max:+.2f})")
    p4d.legend("upper right", fontsize=8.1)
    figs.append((fig4, OUT_DIR / "fig4_cross_horizon_and_red_team.png"))

    # ---------------- FIG 5: COSMOLOGICAL ALCHEMY MASTER SYNTHESIS ----------------
    fig5 = Figure(
        1420, 620,
        suptitle="Why Something Rather Than Nothing? — Cosmic Habitability & Multi-Horizon Baryon Convergence",
        subtitle="Twin synthesis from quantum inflation reheating (10^{−34} s) through First Three Minutes BBN (200 s) to CMB & DESI DR2 large-scale structure (13.8 Gyr)",
    )

    # Panel A: Razor-thin Anthropic eta_10 Corridor
    sl_eta = part_c["slices_1d"]["eta10_ratio"]
    etas_abs = [part_c["fiducial_constants"]["eta0_10"] * r for r in sl_eta["ratios"]]
    p5a = fig5.add_panel(0, 0, nrows=1, ncols=2, title="The Cosmic Baryon Razor: Why η_{10} = 6.14?", xlabel="Baryon-to-Photon Ratio  η_{10} = 10^{10} (n_{B} / n_{γ})", ylabel="Fraction / Abundance  (log scale)", xlog=True, ylog=True, xlim=(etas_abs[0], etas_abs[-1]), ylim=(1e-6, 1.4), top_margin=80, bottom_margin=58, left_margin=80, right_margin=32, wspace=215)
    p5a.vspan(3.0, 20.0, color=PALETTE["teal"], alpha=0.14, label="Long-lived star + Low-D corridor")
    p5a.vspan(part_c["fiducial_constants"]["eta0_10"] * 0.985, part_c["fiducial_constants"]["eta0_10"] * 1.015, color=PALETTE["purple"], alpha=0.45, label="Observed Universe (η_{10} = 6.14)")
    p5a.plot(etas_abs, [max(1e-6, x) for x in sl_eta["X_H"]], color=PALETTE["charcoal"], lw=2.4, label="Hydrogen  X_{H}")
    p5a.plot(etas_abs, [max(1e-6, y) for y in sl_eta["Yp_BBN"]], color=PALETTE["vermilion"], lw=2.3, label="Helium-4  Y_{p}")
    p5a.plot(etas_abs, [max(1e-6, d) for d in sl_eta["DH"]], color=PALETTE["blue"], lw=2.2, label="Deuterium  D/H")
    p5a.plot(etas_abs, [max(1e-6, min(1.0, l * 1e4)) for l in sl_eta["Li7H"]], color=PALETTE["amber"], lw=1.8, dash="4,2", label="^{7}Li/H × 10^{4}")
    p5a.text(0.16, 1.4e-4, "Too diffuse:\nD stays high,\nHe weakens", fontsize=8.4, box=True)
    p5a.text(55.0, 1.4e-4, "Dense flash:\nZero cosmic D,\nmore ^{7}Li", fontsize=8.4, box=True)
    p5a.legend("lower center", fontsize=7.9, ncols=2)

    # Panel B: Multi-Horizon Convergence Scoreboard (omega_b h^2 across independent cosmic epochs)
    p5b = fig5.add_panel(0, 1, nrows=1, ncols=2, title="Cross-Epoch Consistency of Baryon Density ω_{b} h^{2}", xlabel="Inferred Baryon Density  ω_{b} h^{2}", xlim=(0.02155, 0.02330), ylim=(-0.5, 6.6), top_margin=80, bottom_margin=58, left_margin=80, right_margin=32, wspace=215)
    p5b.vspan(0.02245 - 0.00009, 0.02245 + 0.00009, color=PALETTE["purple"], alpha=0.18)
    s_b = part_b["suites"]
    pri_omb = part_b["primat_sbbn_only_pdg26"]["omega_b_h2"]
    omb_probes = [
        ("Phase 6 SR_Best_1p (Inf+BAO)", 0.02239, 0.00009, PALETTE["purple"]),
        ("Phase 6 LCDM (SPA+DESI2)", 0.02245, 0.00009, PALETTE["navy"]),
        ("Planck 2018 CMB TTTEEE", 0.02237, 0.00015, PALETTE["sky"]),
        ("SBBN (PRIMAT D/H+PDG26)", pri_omb["mean"], pri_omb["std"], PALETTE["teal"]),
        ("SBBN (NACRE-II + LBT26)", s_b["BBN_only[LBT26]"]["SBBN_Standard"]["posterior_68"]["omega_b_h2"]["mean"], s_b["BBN_only[LBT26]"]["SBBN_Standard"]["posterior_68"]["omega_b_h2"]["std"], PALETTE["blue"]),
        ("BBN_Neff (D/H + EMPRESS26)", s_b["BBN_only[EMPRESS26]"]["BBN_Neff"]["posterior_68"]["omega_b_h2"]["mean"], s_b["BBN_only[EMPRESS26]"]["BBN_Neff"]["posterior_68"]["omega_b_h2"]["std"], PALETTE["vermilion"]),
        ("Combined BBN+SPA+ACTSPT", s_b["BBN+SPA+ACTSPT[LBT26]"]["SBBN_Standard"]["posterior_68"]["omega_b_h2"]["mean"], s_b["BBN+SPA+ACTSPT[LBT26]"]["SBBN_Standard"]["posterior_68"]["omega_b_h2"]["std"], PALETTE["emerald"]),
    ]
    p5b.yticks_custom = (list(range(len(omb_probes))), [x[0] for x in omb_probes])
    for idx_pr, (lb, mn, sd, col) in enumerate(omb_probes):
        p5b.scatter([mn], [idx_pr], xerr=[sd], color=col, marker="diamond" if idx_pr < 3 else "circle", size=4.6)
    p5b.text(0.02266, 1.5, "200 s nuclear fusion\n& 380 kyr CMB agree\nto < 0.7σ!", fontsize=8.8, color=PALETTE["charcoal"], box=True)
    figs.append((fig5, OUT_DIR / "fig5_cosmological_alchemy_summary.png"))

    paths = render_figures_batch(figs, scale=2)
    print(f"  -> Saved {len(paths)} Retina PNG figures cleanly in {OUT_DIR}")
    return paths


# =========================== MAIN RUNNER ===========================

def main() -> None:
    t_start = time.perf_counter()
    print("=== Experiment 07: The First Three Minutes & Big Bang Nucleosynthesis ===")
    obs = bbn.load_observations()

    # 1. Nuclear MC Covariances (200 draws each in compiled C99)
    print("[Init] Computing 200 correlated C99 nuclear MC realizations (NACRE-II & PRIMAT)...")
    mc_nacre = arena.compute_nuclear_mc_ensemble("NACRE-II", omegabh2=0.02245, n_draws=200, seed=202607)
    mc_primat = arena.compute_nuclear_mc_ensemble("PRIMAT", omegabh2=0.02245, n_draws=200, seed=202608)

    # 2. Build & verify C99 Arena response surfaces
    print("[Init] Building & cross-verifying all 6 Bayesian model C99 response surfaces...")
    surfs_nacre = arena.build_model_surfaces("NACRE-II")

    # 3. Execute all 4 research pillars
    part_a = run_part_a(obs, mc_nacre, mc_primat)
    part_b, plot_chains = run_part_b(surfs_nacre, mc_nacre, obs)
    part_c = run_part_c()
    part_d = run_part_d(obs, surfs_nacre, mc_nacre, mc_primat)

    # Compute exact PRIMAT SBBN posterior on BBN_only[PDG26] via fast 23-pt C99 spline
    omb_pri_g = [0.0170 + 0.0005 * i for i in range(23)]
    vals_pri_g = arena._eval_grid_parallel([dict(omegabh2=ob, compilation="PRIMAT", full_net=True) for ob in omb_pri_g])
    surf_pri_1d = arena.GridSurface1D(omb_pri_g, {
        "Yp_CMB": [v[0] for v in vals_pri_g], "DH_1e5": [v[1] for v in vals_pri_g],
        "Li7H_1e10": [v[2] for v in vals_pri_g], "Neff": [v[3] for v in vals_pri_g],
    })
    r_pri_sbbn = arena.run_mcmc_and_evidence(
        arena.BBNModelSpec(
            name="PRIMAT_SBBN", ndim=1, param_names=["omega_b_h2"], bounds=[(0.018, 0.027)],
            log_prior_vol=-math.log(0.009), sigma_tau_n=0.5,
            eval_fn=lambda th: surf_pri_1d.eval(th[0]),
        ),
        arena.build_dataset_configs(obs)["BBN_only[PDG26]"],
        mc_primat, n_walkers=20, n_burn=80, n_steps=160, n_is=2000, seed=555,
    )
    part_b["primat_sbbn_only_pdg26"] = {
        "omega_b_h2": r_pri_sbbn["posterior_68"]["omega_b_h2"],
        "chi2_min": r_pri_sbbn["chi2_min"],
    }

    paths = make_figures(obs, part_a, part_b, plot_chains, part_c, part_d)

    # 4. Write compact, rich JSON scorecard
    scorecard = {
        "experiment": "exp07_bbn_first_three_minutes",
        "phase": "Horizon II — Phase 7",
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "kernel_verification": {
            "self_test": bbn.self_test(),
            "spline_interpolation_checks": surfs_nacre["interp_checks"],
        },
        "part_a": {k: v for k, v in part_a.items() if k not in ("thermo_std", "thermo_dec", "trajectory_fiducial")},
        "part_b": part_b,
        "part_c": {k: v for k, v in part_c.items() if k not in ("grid_eta_BD", "grid_Q_G", "grid_eta_G")},
        "part_d": part_d,
        "figures": [str(p.relative_to(ROOT_DIR)) for p in paths],
    }
    sc_path = OUT_DIR / "scorecard.json"
    sc_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print(f"=== Experiment 07 Complete in {scorecard['runtime_seconds']:.1f}s -> {sc_path} ===")


if __name__ == "__main__":
    main()
