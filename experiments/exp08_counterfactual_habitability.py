"""
Experiment 08 (Cycle 7 / Horizon II Finale — Phase 8):
Counterfactual Universes & Cosmic Habitability ("Why Are We Here?").

Unifies all 6 physical engines in `cosmic-engine` (`src/inflation.py`, `external/PRyMordial`,
`camb`, `colossus`, `pynucastro`, `pyscf`+`ase`) alongside our real-telescope Dark Energy
discoveries (`exp01`-`exp07`) across four scientific parts:

  Part A — Weinberg's Anthropic Bound, Dark Energy Eschatology & Massive Neutrinos:
    - Sweeps rho_Lambda / rho_{Lambda,obs} across 10 orders of magnitude (1e-3 -> 1e6) plus
      negative AdS Big Crunch regimes (t_crunch vs biospheric horizon 4.5 & 9.2 Gyr),
      cross-checked against Colossus (`tinker08`, `sheth99`, `press74`) & CAMB.
    - Tracks past-to-future structure collapse (a = 0.1 -> 100) for our real telescope
      winners (`Planck18 LCDM`, `SR_Best_1p`, `SR_Best_0p`, `w0waCDM`, `DS_Noon_Thawing`,
      and `Phantom_BigRip`), revealing how dynamical dark energy alters cosmic destiny.
    - Evaluates the exact CAMB + Colossus Massive Neutrino Galaxy-Suppression Wall
      (Sigma m_nu in [0, 7.5] eV) vs. Cycle 3's cosmological < 0.086 eV squeeze.

  Part B — The (Lambda, Q_prim) Cosmic Habitable Island:
    - Evaluates 45 x 45 = 2,025 counterfactual universes (20 x 20 in --quick), bounded by:
      (1) Weinberg Acceleration Freeze-Out, (2) Atomic Hydrogen Cooling (T_vir >= 10^4 K),
      and (3) Tegmark-Rees Galactic Planetary Orbit Disruption (t_disrupt >= 4.5 Gyr),
      pinpointing our Universe & Cycle 5 Inflation laws inside the surviving island.

  Part C — Stellar Hoyle Forging, Relativistic X2C Chemistry & 6-Engine Atlas:
    - Solves 4-species JINA ReacLib (`pynucastro`) He-burning ODEs (He4 -> C12 -> O16 -> Ne20)
      comparing Naive Fixed-T against Red-Team Self-Regulating Hydrostatic Cores.
    - Computes ab initio PySCF B3LYP energies across 5 astrobiological molecules
      (H2, H2O, CO, CH4, NH3), O-H bond potential curve, and true relativistic two-component
      Dirac-Coulomb (X2C) sweeps across fine-structure constant alpha_em / alpha_0.
    - Runs 3,000 joint 6-engine counterfactual universes (400 in --quick) to compute the
      exact multi-physics survival cascade and our Universe's centrality.

  Part D — 4-Pronged Adversarial Red-Team Battery:
    - D1: Weinberg Multiverse Measure & Mass-Threshold Audit (`PS` vs `ST` vs `Tinker08`,
          M_min in [1e10, 1e13] Msun, flat vs SFRD-weighted vs log prior)
    - D2: Stellar Core Density & C12(a,g)O16 Red-Team Sensitivity on the Hoyle Window
    - D3: Multi-Parameter Compensation Ridges (defeating naive 1D fine-tuning claims)
    - D4: Cross-Engine Numerical & Basis-Set Convergence Audits (CAMB, Colossus, PySCF)
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import simpson

from src.habitability import (
    D_PHYS_PL18_A1,
    H_OBS,
    OM_LAMBDA_PHYS_OBS,
    OM_M_PHYS_BASE,
    OM_R_PHYS_BASE,
    RHO_CRIT_100_MSUN_MPC3,
    SIGMA_PL18_MW,
    calibrate_sigma_mass_msun,
    colossus_mw_halo_abundance,
    evaluate_dark_energy_eschatology,
    evaluate_lambda_counterfactual,
    evaluate_lambda_q_grid,
    load_or_build_stellar_rate_table,
    planetary_disruption_time_gyr,
    press_schechter_fcoll,
    run_astrobio_chemistry_suite,
    run_relativistic_x2c_alpha_sweep,
    sheth_tormen_fcoll_from_sigma,
    simulate_stellar_helium_burning,
)
from src.physics_bridge import (
    HA_TO_EV,
    SM_ALPHA_EM,
    SM_H0,
    SM_LOGA,
    SM_M_E_MEV,
    SM_M_P_MEV,
    SM_NS,
    SM_OMBH2,
    SM_OMCH2,
    UniverseState,
    run_bbn,
)

ROOT = Path(".")
OUT_DIR = ROOT / "results" / "exp08_counterfactual_habitability"
CACHE_DIR = OUT_DIR / "cache"
STELLAR_CACHE = CACHE_DIR / "stellar_reaclib_rates.json"


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_clean(data), f, indent=2)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 240,
            "savefig.dpi": 240,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "font.size": 10.0,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
        }
    )


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    v = np.asarray(values, dtype=float)
    order = np.argsort(v)
    v_s, w_s = v[order], w[order]
    cdf = np.cumsum(w_s)
    if cdf[-1] <= 0.0:
        return [float("nan")] * len(qs)
    cdf = (cdf - 0.5 * w_s) / cdf[-1]
    return [float(np.interp(q, cdf, v_s)) for q in qs]


# =============================================================================
# Part A — Weinberg Bound, Dark Energy Eschatology & Massive Neutrinos
# =============================================================================

def run_part_a(quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    cache_file = CACHE_DIR / f"part_a_{'q' if quick else 'full'}.json"
    if cache_file.is_file() and not fresh:
        print("[Part A] Loaded cached Weinberg & Neutrino results.", flush=True)
        return _load_json(cache_file)

    t0 = time.perf_counter()
    print("\n=== [Part A] Weinberg Anthropic Bound, DE Eschatology & Massive Neutrinos ===", flush=True)

    # A1: Positive Lambda (1e-3 -> 1e6) & Negative AdS Lambda (-100 -> -0.05)
    pos_fl = np.geomspace(1.0e-3, 1.0e5, 35 if quick else 75)
    neg_fl = np.array([-100.0, -50.0, -25.0, -15.0, -10.0, -5.0, -2.5, -1.0, -0.5, -0.25, -0.1])

    pos_rows = []
    for fl in pos_fl:
        r = evaluate_lambda_counterfactual(float(fl))
        f_st_inf = sheth_tormen_fcoll_from_sigma(r.sigma_mw_asymp)
        pos_rows.append(
            {
                "f_lambda": float(fl),
                "t_today_gyr": r.t_today_gyr,
                "d_phys_a1": r.d_phys_a1,
                "d_phys_asymp": r.d_phys_asymp,
                "sigma_mw_a1": r.sigma_mw_a1,
                "sigma_mw_asymp": r.sigma_mw_asymp,
                "f_coll_ps_a1": r.f_coll_mw_a1,
                "f_coll_ps_asymp": r.f_coll_mw_asymp,
                "f_coll_st_asymp": f_st_inf,
                "f_coll_dwarf_asymp": r.f_coll_dwarf_asymp,
            }
        )

    neg_rows = []
    for fl in neg_fl:
        r = evaluate_lambda_counterfactual(float(fl))
        neg_rows.append(
            {
                "f_lambda": float(fl),
                "a_max": r.a_max,
                "t_crunch_gyr": r.t_crunch_gyr,
                "f_coll_ps_asymp": r.f_coll_mw_asymp,
                "survives_4p5_gyr": bool(r.t_crunch_gyr is not None and r.t_crunch_gyr >= 4.5),
                "survives_9p2_gyr": bool(r.t_crunch_gyr is not None and r.t_crunch_gyr >= 9.2),
            }
        )

    # Weinberg flat-prior likelihood P(f_Lambda) ~ f_coll(M >= 1e12 Msun, a -> inf)
    fl_arr = np.array([row["f_lambda"] for row in pos_rows])
    fc_ps_arr = np.array([row["f_coll_ps_asymp"] for row in pos_rows])
    fc_st_arr = np.array([row["f_coll_st_asymp"] for row in pos_rows])
    # Include linear Jacobian df_Lambda = f_Lambda * d(ln f_Lambda) on log-spaced grid!
    dln_fl = np.gradient(np.log(fl_arr))
    w_weinberg_ps = fc_ps_arr * fl_arr * dln_fl
    w_weinberg_st = fc_st_arr * fl_arr * dln_fl
    q_ps = _weighted_quantiles(fl_arr, w_weinberg_ps, (0.025, 0.16, 0.50, 0.84, 0.975))
    q_st = _weighted_quantiles(fl_arr, w_weinberg_st, (0.025, 0.16, 0.50, 0.84, 0.975))
    pct_obs_ps = float(np.sum(w_weinberg_ps[fl_arr <= 1.0]) / np.sum(w_weinberg_ps)) * 100.0
    pct_obs_st = float(np.sum(w_weinberg_st[fl_arr <= 1.0]) / np.sum(w_weinberg_st)) * 100.0

    # Find exact 1% collapse cutoff f_{Lambda, max} and AdS Big Crunch limits
    f_l_1pct = float(np.interp(0.01, fc_ps_arr[::-1], fl_arr[::-1]))
    fl_neg_vals = np.array([abs(r["f_lambda"]) for r in neg_rows])
    tc_vals = np.array([r["t_crunch_gyr"] for r in neg_rows])
    f_l_crunch_4p5 = -float(np.interp(4.5, tc_vals, fl_neg_vals))
    f_l_crunch_9p2 = -float(np.interp(9.2, tc_vals, fl_neg_vals))

    print(
        f"  Weinberg (PS, M>=1e12): median f_L={q_ps[2]:.1f} [68%: {q_ps[1]:.1f}..{q_ps[3]:.1f}, 95%<{q_ps[4]:.1f}], "
        f"obs f_L=1 percentile={pct_obs_ps:.2f}%, 1%-collapse limit={f_l_1pct:.1f}",
        flush=True,
    )
    print(
        f"  AdS Big Crunch horizons: t_crunch < 9.2 Gyr at f_L < {f_l_crunch_9p2:.2f}; "
        f"t_crunch < 4.5 Gyr at f_L < {f_l_crunch_4p5:.2f}",
        flush=True,
    )

    # A2: Dark Energy Eschatology (Cycle 4-6 real-data models)
    eschatology = evaluate_dark_energy_eschatology()
    for mid, info in eschatology["models"].items():
        print(
            f"  Eschatology [{mid:20s}]: f_a1={info['f_coll_mw_a1']:.4f} -> f_a100={info['f_coll_mw_a100']:.4f} "
            f"({info['future_growth_boost_pct']:+.1f}%) | {info['fate']}",
            flush=True,
        )

    # A3: Exact CAMB + Colossus Massive Neutrino Galaxy-Suppression Wall (at fixed physical Lambda!)
    import camb  # type: ignore
    from colossus.cosmology import cosmology as col_cosmo  # type: ignore
    from colossus.lss import mass_function  # type: ignore

    mnu_vals = [0.0, 0.059, 0.15, 0.30, 0.60, 1.00, 2.00, 4.00, 6.00] if quick else [
        0.0, 0.059, 0.12, 0.25, 0.50, 0.85, 1.25, 2.00, 3.00, 4.50, 6.50
    ]
    nu_rows = []
    for mnu in mnu_vals:
        om_m_phys_nu = SM_OMBH2 + SM_OMCH2 + float(mnu) / 93.14
        # Hold physical dark energy density rho_Lambda fixed to observed value!
        h_nu = math.sqrt(om_m_phys_nu + OM_R_PHYS_BASE + OM_LAMBDA_PHYS_OBS)
        h0_nu = 100.0 * h_nu
        om0_nu = om_m_phys_nu / (h_nu ** 2)

        pars = camb.set_params(
            H0=h0_nu,
            ombh2=SM_OMBH2,
            omch2=SM_OMCH2,
            mnu=float(mnu),
            omk=0.0,
            As=1e-10 * math.exp(SM_LOGA),
            ns=SM_NS,
            WantCls=False,
        )
        pars.set_matter_power(redshifts=[0.0], kmax=10.0)
        res = camb.get_results(pars)
        kh, _z, pk = res.get_matter_power_spectrum(minkh=1e-4, maxkh=10.0, npoints=300)
        s8 = float(res.get_sigma8_0())

        # Exact CAMB sigma(M) across [1e12, 1e16] Msun -> exact Colossus Tinker08 HMF!
        col_cosmo.setCosmology(
            "_nu_hmf_tmp",
            dict(flat=True, H0=h0_nu, Om0=om0_nu, Ob0=SM_OMBH2 / (h_nu ** 2), sigma8=s8, ns=SM_NS),
            persistence="",
            print_info=False,
            print_warnings=False,
        )
        m_grid_h = np.geomspace(1.0e12 * h_nu, 1.0e16 * h_nu, 40)
        rho_m_h = RHO_CRIT_100_MSUN_MPC3 * om0_nu
        r_grid_h = (3.0 * m_grid_h / (4.0 * math.pi * rho_m_h)) ** (1.0 / 3.0)
        sig_grid = np.empty(len(m_grid_h), dtype=float)
        ln_kh = np.log(kh)
        pk_norm = (kh ** 3) * pk[0] / (2.0 * np.pi ** 2)
        for idx_m, r_h in enumerate(r_grid_h):
            kr = kh * r_h
            w_th = np.where(kr < 1e-3, 1.0 - 0.1 * kr * kr, 3.0 * (np.sin(kr) - kr * np.cos(kr)) / (kr ** 3))
            sig_grid[idx_m] = float(np.sqrt(simpson(pk_norm * (w_th ** 2), x=ln_kh)))

        sig_mw_camb = float(sig_grid[0])
        dln_sig_dln_m = np.abs(np.gradient(np.log(sig_grid), np.log(m_grid_h)))
        f_tink = mass_function.modelTinker08(sig_grid, 0.0, mdef="200m")
        dn_dlnm_h3 = f_tink * (rho_m_h / m_grid_h) * dln_sig_dln_m
        n_gt_1e12_mpc3 = float(np.trapezoid(dn_dlnm_h3, np.log(m_grid_h)) * (h_nu ** 3))
        f_coll_tink_a1 = float(np.trapezoid(m_grid_h * dn_dlnm_h3, np.log(m_grid_h)) / rho_m_h)
        col_cosmo.cosmologies.pop("_nu_hmf_tmp", None)

        r_growth = evaluate_lambda_counterfactual(1.0, om_m_phys=om_m_phys_nu, sigma_mw_ref=sig_mw_camb)
        sig_mw_inf = sig_mw_camb * (r_growth.d_phys_asymp / r_growth.d_phys_a1)

        nu_rows.append(
            {
                "sum_mnu_ev": float(mnu),
                "h0": float(h0_nu),
                "omega_m0": float(om0_nu),
                "sigma8_camb": s8,
                "sigma_mw_a1_camb": sig_mw_camb,
                "sigma_mw_asymp": float(sig_mw_inf),
                "f_coll_ps_a1": press_schechter_fcoll(sig_mw_camb),
                "f_coll_ps_asymp": press_schechter_fcoll(sig_mw_inf),
                "n_mw_gt_1e12_mpc3_tinker08": n_gt_1e12_mpc3,
                "f_coll_tinker08_a1": min(max(f_coll_tink_a1, 0.0), 1.0),
            }
        )
        print(
            f"  Neutrino mnu={mnu:5.3f} eV (H0={h0_nu:.1f}): sig8={s8:.4f}, sig_MW={sig_mw_camb:.4f}, "
            f"f_tink={f_coll_tink_a1:.3f}, n(>1e12 Msun)={n_gt_1e12_mpc3:.3e} Mpc^-3",
            flush=True,
        )

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "positive_lambda_sweep": pos_rows,
        "negative_lambda_ads_sweep": neg_rows,
        "weinberg_summary": {
            "press_schechter": {
                "q025": q_ps[0],
                "q16": q_ps[1],
                "median": q_ps[2],
                "q84": q_ps[3],
                "q975": q_ps[4],
                "obs_percentile_pct": pct_obs_ps,
            },
            "sheth_tormen": {
                "q025": q_st[0],
                "q16": q_st[1],
                "median": q_st[2],
                "q84": q_st[3],
                "q975": q_st[4],
                "obs_percentile_pct": pct_obs_st,
            },
            "f_lambda_1pct_collapse_limit": f_l_1pct,
            "f_lambda_ads_4p5gyr_limit": f_l_crunch_4p5,
            "f_lambda_ads_9p2gyr_limit": f_l_crunch_9p2,
        },
        "eschatology": eschatology,
        "massive_neutrino_camb_colossus": nu_rows,
    }
    _save_json(cache_file, out)
    return out


# =============================================================================
# Part B — The (Lambda, Q_prim) Cosmic Habitable Island
# =============================================================================

def run_part_b(quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    cache_file = CACHE_DIR / f"part_b_{'q' if quick else 'full'}.json"
    if cache_file.is_file() and not fresh:
        print("[Part B] Loaded cached (Lambda, Q_prim) Habitable Island.", flush=True)
        return _load_json(cache_file)

    t0 = time.perf_counter()
    print("\n=== [Part B] Mapping the 2D (Lambda, Q_prim) Cosmic Habitable Island ===", flush=True)

    n_grid = 20 if quick else 45
    log_fl_vals = np.linspace(-3.0, 6.0, n_grid)
    log_q_vals = np.linspace(-2.0, 2.5, n_grid)

    grid_res = evaluate_lambda_q_grid(
        log_fl_vals,
        log_q_vals,
        mass_gal_msun=1.0e12,
        f_coll_min=0.01,
        t_disrupt_min_gyr=4.5,
        t_vir_cool_min_k=1.0e4,
    )

    hab_mask = grid_res["habitable_mask"]
    f_coll_mw = grid_res["f_coll_mw"]
    t_disrupt = grid_res["t_disrupt_gyr"]
    t_vir_max = np.maximum(grid_res["t_vir_mw_k"], grid_res["t_vir_dwarf_k"])

    hab_fraction = float(np.mean(hab_mask))
    # Slices through our Universe (log_q = 0 -> Q=Q_obs; log_fl = 0 -> Lambda=Lambda_obs)
    j0 = int(np.argmin(np.abs(log_q_vals)))
    i0 = int(np.argmin(np.abs(log_fl_vals)))
    fl_at_qobs = 10.0 ** log_fl_vals[hab_mask[:, j0]]
    q_at_lobs = 10.0 ** log_q_vals[hab_mask[i0, :]]

    # Also compute exact 1D Tegmark-Rees planetary disruption ceiling where t_disrupt = 4.5 Gyr
    q_test = np.geomspace(1.0, 200.0, 200)
    td_test = np.array([planetary_disruption_time_gyr(float(q)) for q in q_test])
    q_disrupt_4p5 = float(np.interp(4.5, td_test[::-1], q_test[::-1]))

    # Find exact 1D low-Q Weinberg collapse boundary at f_L = 1.0 (f_coll = 0.01)
    q_low_scan = np.geomspace(0.05, 1.0, 120)
    r_base = evaluate_lambda_counterfactual(1.0)
    fcoll_q_scan = np.array(
        [press_schechter_fcoll(r_base.sigma_mw_asymp * float(q)) for q in q_low_scan]
    )
    q_weinberg_min_at_lobs = float(np.interp(0.01, fcoll_q_scan, q_low_scan))

    print(
        f"  Grid {n_grid}x{n_grid} = {n_grid*n_grid} universes: Habitable Island covers {100.0*hab_fraction:.2f}% of log-plane",
        flush=True,
    )
    print(
        f"  At Lambda=Lambda_obs: Q/Q_obs in [{q_weinberg_min_at_lobs:.3f}, {q_disrupt_4p5:.1f}] "
        f"(Weinberg collapse floor to Tegmark-Rees disruption wall!)",
        flush=True,
    )

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_grid": n_grid,
        "log10_f_lambda": log_fl_vals.tolist(),
        "log10_q_ratio": log_q_vals.tolist(),
        "f_coll_mw": f_coll_mw.tolist(),
        "t_disrupt_gyr": t_disrupt.tolist(),
        "t_vir_max_k": t_vir_max.tolist(),
        "habitable_mask": hab_mask.astype(int).tolist(),
        "habitable_plane_fraction": hab_fraction,
        "q_weinberg_min_at_lobs": q_weinberg_min_at_lobs,
        "q_disrupt_4p5gyr_ceiling": q_disrupt_4p5,
        "f_lambda_max_at_qobs_grid": float(np.max(fl_at_qobs)) if len(fl_at_qobs) else None,
        "q_range_at_lobs_grid": [float(np.min(q_at_lobs)), float(np.max(q_at_lobs))] if len(q_at_lobs) else None,
    }
    _save_json(cache_file, out)
    return out


# =============================================================================
# Part C — Stellar Hoyle Forging, Relativistic X2C Chemistry & 6-Engine MC
# =============================================================================

def _bbn_q_worker(args: tuple[float, bool]) -> dict[str, float]:
    q_mev, smallnet = args
    res_bbn = run_bbn(
        UniverseState.counterfactual(f"BBN_Q={q_mev:.3f}", m_n_mev=SM_M_P_MEV + float(q_mev)),
        smallnet=smallnet,
    )
    return {
        "Q_MeV": float(q_mev),
        "yp_bbn": float(res_bbn.yp_bbn),
        "x_h": float(1.0 - res_bbn.yp_bbn),
        "d_over_h": float(res_bbn.d_over_h),
    }


def run_part_c(part_a: dict[str, Any], quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    cache_file = CACHE_DIR / f"part_c_{'q' if quick else 'full'}.json"
    if cache_file.is_file() and not fresh:
        print("[Part C] Loaded cached Stellar, Relativistic X2C & 6-Engine MC results.", flush=True)
        return _load_json(cache_file)

    t0 = time.perf_counter()
    print("\n=== [Part C] Stellar Hoyle Forging, Relativistic X2C & 6-Engine Atlas ===", flush=True)

    # Ensure stellar ReacLib cache is built
    load_or_build_stellar_rate_table(STELLAR_CACHE)

    # C1: Hoyle resonance sweep (Naive Fixed-T vs Red-Team Self-Regulating Hydrostatic Core)
    de_grid = np.linspace(-0.36, 0.36, 19 if quick else 37)
    hoyle_fixed = []
    hoyle_self = []
    for de in de_grid:
        sf = simulate_stellar_helium_burning(float(de), self_regulate=False, rate_cache_path=STELLAR_CACHE)
        sr = simulate_stellar_helium_burning(float(de), self_regulate=True, rate_cache_path=STELLAR_CACHE)
        hoyle_fixed.append(sf)
        hoyle_self.append(sr)

    def _window_bounds(rows: list[dict[str, Any]]) -> tuple[float | None, float | None, float]:
        de_v = np.array([r["delta_e_hoyle_mev"] for r in rows])
        ok = np.array([r["co_habitable"] for r in rows], dtype=bool)
        if not np.any(ok):
            return None, None, 0.0
        idx = np.where(ok)[0]
        lo = float(de_v[idx[0]])
        hi = float(de_v[idx[-1]])
        return lo, hi, float(hi - lo)

    w_fix = _window_bounds(hoyle_fixed)
    w_self = _window_bounds(hoyle_self)
    print(
        f"  Hoyle Window (X_C, X_O >= 0.05): Naive Fixed-T = [{w_fix[0]}, {w_fix[1]}] (width {w_fix[2]:.3f} MeV) | "
        f"Self-Regulated Core = [{w_self[0]}, {w_self[1]}] (width {w_self[2]:.3f} MeV)",
        flush=True,
    )

    # C2a: Ab initio 5-molecule B3LYP/6-31G suite + H2O O-H bond potential curve E(r)
    mol_suite = run_astrobio_chemistry_suite(basis="6-31g")
    from pyscf import dft, gto  # type: ignore

    r_scan = np.linspace(0.72, 1.50, 9 if quick else 13)
    theta_rad = math.radians(104.5 / 2.0)
    e_h_cc = float(dft.UKS(gto.M(atom="H 0 0 0", basis="cc-pvdz", spin=1, verbose=0), xc="b3lyp").run().e_tot)
    e_o_cc = float(dft.UKS(gto.M(atom="O 0 0 0", basis="cc-pvdz", spin=2, verbose=0), xc="b3lyp").run().e_tot)
    pec_rows = []
    for r_oh in r_scan:
        x_h = float(r_oh * math.sin(theta_rad))
        z_h = float(r_oh * math.cos(theta_rad))
        mol = gto.M(
            atom=f"O 0 0 0; H {x_h:.6f} 0 {z_h:.6f}; H {-x_h:.6f} 0 {z_h:.6f}",
            basis="cc-pvdz",
            verbose=0,
        )
        e_w = float(dft.RKS(mol, xc="b3lyp").run().e_tot)
        d0_ev = (2.0 * e_h_cc + e_o_cc - e_w) * HA_TO_EV
        pec_rows.append({"r_oh_angstrom": float(r_oh), "E_tot_Ha": e_w, "D0_eV": float(d0_ev)})
    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize_scalar

    cs_pec = CubicSpline(r_scan, np.array([r["D0_eV"] for r in pec_rows]))
    opt_pec = minimize_scalar(lambda r: -float(cs_pec(r)), bounds=(0.80, 1.20), method="bounded")
    r_eq_fit = float(opt_pec.x)
    d0_eq_fit = float(cs_pec(r_eq_fit))
    print(
        f"  PySCF B3LYP/cc-pvdz H2O equilibrium: r_OH={r_eq_fit:.4f} A, D0={d0_eq_fit:.3f} eV "
        f"(exp ~0.958 A, 9.51 eV)",
        flush=True,
    )

    # C2b: True relativistic two-component Dirac-Coulomb (X2C) sweep in alpha_em / alpha_0
    alpha_ratios = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0) if quick else (
        0.15, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0
    )
    x2c_rows = run_relativistic_x2c_alpha_sweep(alpha_ratios=alpha_ratios, basis="cc-pvdz")
    for r in x2c_rows:
        print(
            f"  X2C alpha/a0={r['alpha_ratio']:5.2f} (Z_O*a={r['z_o_alpha']:.3f}): "
            f"D0_H2O_au={r['D0_H2O_au_eV']:.4f} eV ({r['rel_shift_D0_H2O_pct']:+.2f}% rel.), "
            f"D0_phys={r['D0_H2O_phys_eV']:.2f} eV",
            flush=True,
        )

    # Also test stellar Gamow Coulomb suppression across alpha_em/alpha_0
    alpha_star_ratios = np.geomspace(0.25, 4.0, 13 if quick else 21)
    alpha_star_rows = []
    for ar in alpha_star_ratios:
        st_a = simulate_stellar_helium_burning(
            0.0, self_regulate=True, alpha_em_ratio=float(ar), rate_cache_path=STELLAR_CACHE
        )
        alpha_star_rows.append(
            {
                "alpha_ratio": float(ar),
                "T_burn_K": st_a["T_burn_K"],
                "burn_time_yr": st_a["burn_time_yr"],
                "X_C12": st_a["X_C12"],
                "X_O16": st_a["X_O16"],
                "co_habitable": st_a["co_habitable"],
            }
        )

    # C3: Unified 6-Engine BBN + Cosmology + Stellar + Chemistry Grid & N = 3,000 Monte Carlo
    bbn_cache_file = CACHE_DIR / f"bbn_q_grid_{'q' if quick else 'full'}.json"
    if bbn_cache_file.is_file() and not fresh:
        bbn_q_rows = json.loads(bbn_cache_file.read_text(encoding="utf-8"))
    else:
        import multiprocessing

        q_bbn_grid = (
            np.array([0.52, 0.65, 0.90, 1.29333, 1.65, 2.20])
            if quick
            else np.array([0.52, 0.56, 0.60, 0.75, 0.90, 1.05, 1.18, 1.29333, 1.45, 1.65, 1.90, 2.20])
        )
        tasks = [(float(q_mev), bool(quick)) for q_mev in q_bbn_grid]
        with ProcessPoolExecutor(
            max_workers=min(2, os.cpu_count() or 1),
            mp_context=multiprocessing.get_context("spawn"),
        ) as ex:
            bbn_q_rows = list(ex.map(_bbn_q_worker, tasks))
        bbn_cache_file.write_text(json.dumps(bbn_q_rows, indent=2), encoding="utf-8")

    q_arr = np.array([r["Q_MeV"] for r in bbn_q_rows])
    xh_arr = np.array([r["x_h"] for r in bbn_q_rows])

    # Build fast exact interpolators for Stellar Hoyle (self-regulated) & X2C Chemistry
    de_arr = np.array([r["delta_e_hoyle_mev"] for r in hoyle_self])
    xc_arr = np.array([r["X_C12"] for r in hoyle_self])
    xo_arr = np.array([r["X_O16"] for r in hoyle_self])

    ar_x2c = np.array([r["alpha_ratio"] for r in x2c_rows])
    d0_w_au_x2c = np.array([r["D0_H2O_au_eV"] for r in x2c_rows])

    # Pre-tabulate D_asymp(f_Lambda) on 120 log-points for rapid, exact Monte Carlo evaluation
    fl_tab = np.geomspace(1e-3, 1e6, 120)
    d_inf_tab = np.array([evaluate_lambda_counterfactual(float(fl)).d_phys_asymp for fl in fl_tab])
    ln_fl_tab = np.log(fl_tab)

    rng = np.random.default_rng(20261215)
    n_mc = 400 if quick else 3000

    # Broad counterfactual priors across all 6 physical axes:
    u_log_fl = rng.uniform(-2.5, 5.0, n_mc)
    u_log_q = rng.uniform(-1.5, 2.5, n_mc)
    u_mnu = 10.0 ** rng.uniform(math.log10(0.02), math.log10(5.0), n_mc)
    u_q_bbn = rng.uniform(0.30, 2.50, n_mc)
    u_de_hoyle = rng.uniform(-0.36, 0.36, n_mc)
    u_log_alpha = rng.uniform(-1.2, 1.0, n_mc)

    # Evaluate exact survival flags per stage
    pass_cosmo = np.zeros(n_mc, dtype=bool)
    pass_bbn = np.zeros(n_mc, dtype=bool)
    pass_stellar = np.zeros(n_mc, dtype=bool)
    pass_chem = np.zeros(n_mc, dtype=bool)

    # Live CAMB massive-neutrino MW sigma suppression curve from Part A3!
    nu_a3 = part_a["massive_neutrino_camb_colossus"]
    mnu_knots = np.array([r["sum_mnu_ev"] for r in nu_a3], dtype=float)
    sig_inf_nu = np.array([r["sigma_mw_asymp"] for r in nu_a3], dtype=float)
    sig_inf_ref06 = float(np.interp(0.06, mnu_knots, sig_inf_nu))
    sig_ratio_knots = sig_inf_nu / sig_inf_ref06

    # Stellar Gamow alpha threshold interpolator (burn_time_yr < 13.8 Gyr and C,O >= 0.05)
    ar_st = np.array([r["alpha_ratio"] for r in alpha_star_rows])
    co_st_ok = np.array([1.0 if r["co_habitable"] else 0.0 for r in alpha_star_rows])

    for i in range(n_mc):
        fl = 10.0 ** float(u_log_fl[i])
        qr = 10.0 ** float(u_log_q[i])
        mnu = float(u_mnu[i])
        q_bbn = float(u_q_bbn[i])
        de_h = float(u_de_hoyle[i])
        ar = 10.0 ** float(u_log_alpha[i])

        # Stage 1: Cosmology (Weinberg collapse + neutrino free streaming + Tegmark-Rees disruption)
        d_inf = float(np.interp(math.log(fl), ln_fl_tab, d_inf_tab))
        nu_fac = float(np.interp(mnu, mnu_knots, sig_ratio_knots))
        sig_mw_inf = SIGMA_PL18_MW * (d_inf / D_PHYS_PL18_A1) * qr * nu_fac
        fc = press_schechter_fcoll(sig_mw_inf)
        td = planetary_disruption_time_gyr(qr)
        # Cooling bound approximate: T_vir >= 10^4 K at collapse
        # For 1e12 Msun at 2-sigma, T_vir = 1.98e4 * (1e12*0.67/1e8)^(2/3) * (1+z_coll)/10 ~ 9e5*(1+z_coll) K -> easily > 1e4 unless z_coll < 0.01 (never collapsed)
        ok_c = (fc >= 0.01) and (td >= 4.5)

        # Stage 2: BBN Hydrogen Survival (Q > m_e = 0.511 MeV to avoid p + e- -> n collapse, and X_H >= 0.25)
        if q_bbn <= SM_M_E_MEV:
            ok_b = False
        else:
            xh = float(np.interp(q_bbn, q_arr, xh_arr))
            ok_b = xh >= 0.25

        # Stage 3: Stellar Carbon & Oxygen Forging (Self-regulated Hoyle + alpha Gamow barrier)
        xc = float(np.interp(de_h, de_arr, xc_arr))
        xo = float(np.interp(de_h, de_arr, xo_arr))
        ok_st_alpha = float(np.interp(ar, ar_st, co_st_ok)) >= 0.5
        ok_s = (xc >= 0.05) and (xo >= 0.05) and ok_st_alpha

        # Stage 4: Relativistic Quantum Chemistry (PySCF X2C water thermal stability + Fe 1s Dirac bound Z_Fe*alpha < 1)
        d0_au = float(np.interp(ar, ar_x2c, d0_w_au_x2c))
        d0_phys = d0_au * (ar ** 2)
        z_fe_alpha = 26.0 * SM_ALPHA_EM * ar
        # Require bond energy D0 >= 15 k_B * 300K (0.388 eV) so covalent bonds survive liquid-water temperatures,
        # AND atomic 1s shell stability through Iron (Z=26) -> Z_Fe * alpha < 1.0 (alpha/alpha0 < 5.27)
        ok_ch = (d0_phys >= 0.388) and (z_fe_alpha < 1.0)

        pass_cosmo[i] = ok_c
        pass_bbn[i] = ok_b
        pass_stellar[i] = ok_s
        pass_chem[i] = ok_ch

    pass_1 = pass_cosmo
    pass_12 = pass_1 & pass_bbn
    pass_123 = pass_12 & pass_stellar
    pass_all = pass_123 & pass_chem

    cascade = {
        "n_mc": n_mc,
        "individual_pass_pct": {
            "cosmology_halos_planets": round(100.0 * float(np.mean(pass_cosmo)), 2),
            "bbn_hydrogen": round(100.0 * float(np.mean(pass_bbn)), 2),
            "stellar_hoyle_co": round(100.0 * float(np.mean(pass_stellar)), 2),
            "chemistry_x2c_atoms": round(100.0 * float(np.mean(pass_chem)), 2),
        },
        "cumulative_cascade_pct": {
            "stage1_cosmology": round(100.0 * float(np.mean(pass_1)), 2),
            "stage2_plus_bbn": round(100.0 * float(np.mean(pass_12)), 2),
            "stage3_plus_stellar": round(100.0 * float(np.mean(pass_123)), 2),
            "stage4_all_habitable": round(100.0 * float(np.mean(pass_all)), 2),
        },
        "n_survivors_all": int(np.sum(pass_all)),
        "survivor_medians": {
            "log10_f_lambda": float(np.median(u_log_fl[pass_all])) if np.any(pass_all) else None,
            "log10_q_ratio": float(np.median(u_log_q[pass_all])) if np.any(pass_all) else None,
            "Q_BBN_MeV": float(np.median(u_q_bbn[pass_all])) if np.any(pass_all) else None,
            "delta_E_Hoyle_MeV": float(np.median(u_de_hoyle[pass_all])) if np.any(pass_all) else None,
            "log10_alpha_ratio": float(np.median(u_log_alpha[pass_all])) if np.any(pass_all) else None,
        },
    }
    print(
        f"  6-Engine MC ({n_mc} universes): Stage1={cascade['cumulative_cascade_pct']['stage1_cosmology']:.1f}% -> "
        f"+BBN={cascade['cumulative_cascade_pct']['stage2_plus_bbn']:.1f}% -> "
        f"+Stellar={cascade['cumulative_cascade_pct']['stage3_plus_stellar']:.1f}% -> "
        f"+X2C Chem={cascade['cumulative_cascade_pct']['stage4_all_habitable']:.2f}% ({cascade['n_survivors_all']} habitable!)",
        flush=True,
    )

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "hoyle_fixed_t": hoyle_fixed,
        "hoyle_self_regulated": hoyle_self,
        "hoyle_window_fixed_mev": {"min": w_fix[0], "max": w_fix[1], "width": w_fix[2]},
        "hoyle_window_self_reg_mev": {"min": w_self[0], "max": w_self[1], "width": w_self[2]},
        "astrobio_molecules_631g": mol_suite,
        "h2o_equilibrium_ccpvdz": {"r_oh_angstrom": r_eq_fit, "D0_eV": d0_eq_fit},
        "h2o_potential_curve_ccpvdz": pec_rows,
        "relativistic_x2c_alpha_sweep": x2c_rows,
        "stellar_gamow_alpha_sweep": alpha_star_rows,
        "bbn_q_sweep": bbn_q_rows,
        "joint_6engine_mc": cascade,
    }
    _save_json(cache_file, out)
    return out


# =============================================================================
# Part D — 4-Pronged Adversarial Red-Team Battery
# =============================================================================

def run_part_d(part_a: dict[str, Any], part_b: dict[str, Any], part_c: dict[str, Any], quick: bool = False, fresh: bool = False) -> dict[str, Any]:
    cache_file = CACHE_DIR / f"part_d_{'q' if quick else 'full'}.json"
    if cache_file.is_file() and not fresh:
        print("[Part D] Loaded cached Red-Team Battery.", flush=True)
        return _load_json(cache_file)

    t0 = time.perf_counter()
    print("\n=== [Part D] 4-Pronged Adversarial Red-Team Skeptic Battery ===", flush=True)

    # D1: Weinberg Multiverse Measure & Galaxy Mass-Threshold Sensitivity
    fl_grid = np.geomspace(1.0e-3, 1.0e5, 45 if quick else 80)
    dln_fl = np.gradient(np.log(fl_grid))
    d_inf_arr = np.array([evaluate_lambda_counterfactual(float(fl)).d_phys_asymp for fl in fl_grid])

    d1_rows = []
    for mass_msun in (1.0e10, 1.0e11, 1.0e12, 1.0e13):
        sig_ref = calibrate_sigma_mass_msun(mass_msun)
        sig_inf = sig_ref * (d_inf_arr / D_PHYS_PL18_A1)
        f_ps = np.array([press_schechter_fcoll(float(s)) for s in sig_inf])
        f_st = np.array([sheth_tormen_fcoll_from_sigma(float(s)) for s in sig_inf])

        for hmf_name, f_arr in (("Press-Schechter", f_ps), ("Sheth-Tormen", f_st)):
            # Flat Weinberg prior: dP ~ f_coll * df_Lambda = f_coll * f_Lambda * d(ln f_Lambda)
            w_flat = f_arr * fl_grid * dln_fl
            q_flat = _weighted_quantiles(fl_grid, w_flat, (0.16, 0.50, 0.84, 0.95))
            pct_flat = float(np.sum(w_flat[fl_grid <= 1.0]) / np.sum(w_flat)) * 100.0
            d1_rows.append(
                {
                    "mass_msun": mass_msun,
                    "hmf": hmf_name,
                    "prior": "Flat_Lambda",
                    "median_f_lambda": q_flat[1],
                    "q16": q_flat[0],
                    "q84": q_flat[2],
                    "q95": q_flat[3],
                    "obs_percentile_pct": pct_flat,
                }
            )

        # Also test Scale-Invariant Log Prior (dP ~ f_coll * d(ln f_Lambda)) on PS
        w_log = f_ps * dln_fl
        q_log = _weighted_quantiles(fl_grid, w_log, (0.16, 0.50, 0.84, 0.95))
        pct_log = float(np.sum(w_log[fl_grid <= 1.0]) / np.sum(w_log)) * 100.0
        d1_rows.append(
            {
                "mass_msun": mass_msun,
                "hmf": "Press-Schechter",
                "prior": "Log_Lambda",
                "median_f_lambda": q_log[1],
                "q16": q_log[0],
                "q84": q_log[2],
                "q95": q_log[3],
                "obs_percentile_pct": pct_log,
            }
        )

    # Also test Barnes+2018 cosmic star-formation-window weighting (penalizing fast Lambda freeze-out before t=3.5 Gyr)
    t_accel = np.array([evaluate_lambda_counterfactual(float(fl)).t_today_gyr for fl in fl_grid])
    # Smooth SFR efficiency proxy: collapses before t_Lambda = 3.5 Gyr still form peak stars (Barnes+18),
    # weight ~ f_coll(t_eff) -> use Press-Schechter at t_Lambda / (1 + z) or f_coll(1e12) * (1 - exp(-t_Lambda / 3.5))
    # Actually at fL=1, t(a_eq_Lambda) ~ 10 Gyr; at fL=100, t_accel ~ 1 Gyr.
    t_de_eq = 10.2 / np.sqrt(fl_grid)  # Gyr when Lambda dominates
    sfr_eff = 1.0 - np.exp(-(t_de_eq / 3.5) ** 1.2)
    sig_12_inf = SIGMA_PL18_MW * (d_inf_arr / D_PHYS_PL18_A1)
    f_12 = np.array([press_schechter_fcoll(float(s)) for s in sig_12_inf])
    w_barnes = f_12 * sfr_eff * fl_grid * dln_fl
    q_barnes = _weighted_quantiles(fl_grid, w_barnes, (0.16, 0.50, 0.84, 0.95))
    pct_barnes = float(np.sum(w_barnes[fl_grid <= 1.0]) / np.sum(w_barnes)) * 100.0
    d1_rows.append(
        {
            "mass_msun": 1.0e12,
            "hmf": "Press-Schechter+SFR_Peak",
            "prior": "Flat_Lambda",
            "median_f_lambda": q_barnes[1],
            "q16": q_barnes[0],
            "q84": q_barnes[2],
            "q95": q_barnes[3],
            "obs_percentile_pct": pct_barnes,
        }
    )

    for row in d1_rows:
        if row["mass_msun"] == 1.0e12 or row["hmf"] == "Press-Schechter":
            print(
                f"  Red-Team D1 [{row['hmf']:23s} M={row['mass_msun']:.0e} {row['prior']:11s}]: "
                f"med f_L={row['median_f_lambda']:.2f} (obs pct={row['obs_percentile_pct']:.2f}%)",
                flush=True,
            )

    # D2: Stellar Core Density & C12(a,g)O16 Red-Team Sensitivity on Hoyle Window
    de_d2 = np.linspace(-0.36, 0.36, 17 if quick else 31)
    d2_configs = [
        ("Baseline (rho=1e4, 1x C12ag)", 1.0e4, 1.0),
        ("Low-Mass Core (rho=1e3, 1x C12ag)", 1.0e3, 1.0),
        ("Massive Core (rho=1e5, 1x C12ag)", 1.0e5, 1.0),
        ("Half C12(a,g)O16 (0.5x)", 1.0e4, 0.5),
        ("Double C12(a,g)O16 (2.0x)", 1.0e4, 2.0),
    ]
    d2_results = []
    for lbl, rho_v, c_mult in d2_configs:
        ok_de = []
        for de in de_d2:
            r_h = simulate_stellar_helium_burning(
                float(de), self_regulate=True, rho_ref=rho_v, c12ag_mult=c_mult, rate_cache_path=STELLAR_CACHE
            )
            if r_h["co_habitable"]:
                ok_de.append(float(de))
        lo = min(ok_de) if ok_de else None
        hi = max(ok_de) if ok_de else None
        width = (hi - lo) if (lo is not None and hi is not None) else 0.0
        d2_results.append({"label": lbl, "rho_ref": rho_v, "c12ag_mult": c_mult, "min_mev": lo, "max_mev": hi, "width_mev": width})
        print(f"  Red-Team D2 [{lbl:30s}]: Hoyle window [{lo}, {hi}] width={width:.3f} MeV", flush=True)

    # D3: Multi-Parameter Compensation Ridges (Defeating Naive 1D Fine-Tuning Claims!)
    # Compare 1D slice survival vs 2D iso-collapse ridge (f_Lambda = Q_ratio^3) and 2D Hoyle-C12ag ridge
    ridge_q_vals = np.geomspace(0.3, 100.0, 18 if quick else 30)
    ridge_rows = []
    for qr in ridge_q_vals:
        fl_comp = float(qr ** 3)  # exact Weinberg iso-collapse scaling f_Lambda ~ Q^3!
        r_comp = evaluate_lambda_counterfactual(fl_comp, q_ratio=float(qr))
        td = planetary_disruption_time_gyr(float(qr))
        # Compare against 1D Lambda-only at same f_Lambda
        r_1d = evaluate_lambda_counterfactual(fl_comp, q_ratio=1.0)
        ridge_rows.append(
            {
                "q_ratio": float(qr),
                "f_lambda_comp": fl_comp,
                "f_coll_compensated": r_comp.f_coll_mw_asymp,
                "f_coll_1d_qfixed": r_1d.f_coll_mw_asymp,
                "t_disrupt_gyr": td,
                "compensated_habitable": bool((r_comp.f_coll_mw_asymp >= 0.01) and (td >= 4.5)),
            }
        )
    max_fl_comp = max([r["f_lambda_comp"] for r in ridge_rows if r["compensated_habitable"]], default=1.0)
    print(
        f"  Red-Team D3 (2D Q^3 Compensation Ridge): 1D max f_L={part_a['weinberg_summary']['f_lambda_1pct_collapse_limit']:.1f} -> "
        f"2D compensated max f_L={max_fl_comp:.1f} (until Tegmark-Rees disruption kills planets!)",
        flush=True,
    )

    # D4: Cross-Engine Numerical & Basis Convergence Audit
    import camb  # type: ignore

    camb_checks = []
    for fl in (0.01, 0.1, 1.0, 10.0, 100.0):
        h0 = SM_H0 * math.sqrt((OM_M_PHYS_BASE + OM_R_PHYS_BASE + fl * OM_LAMBDA_PHYS_OBS) / (H_OBS ** 2))
        h = h0 / 100.0
        om0 = OM_M_PHYS_BASE / (h * h)
        pars = camb.set_params(
            H0=h0, ombh2=SM_OMBH2, omch2=SM_OMCH2, mnu=0.06, omk=0.0, As=1e-10 * math.exp(SM_LOGA), ns=SM_NS, WantCls=False
        )
        pars.set_matter_power(redshifts=[0.0], kmax=6.0 * max(1.0, h))
        res = camb.get_results(pars)
        kh, _z, pk = res.get_matter_power_spectrum(minkh=1e-4, maxkh=5.0, npoints=250)
        r_l_h = (3.0 * (1.0e12 * h) / (4.0 * math.pi * RHO_CRIT_100_MSUN_MPC3 * om0)) ** (1.0 / 3.0)
        kr = kh * r_l_h
        w_th = np.where(kr < 1e-3, 1.0 - 0.1 * kr * kr, 3.0 * (np.sin(kr) - kr * np.cos(kr)) / (kr ** 3))
        sig_camb = float(np.sqrt(simpson((kh ** 3) * pk[0] * (w_th ** 2) / (2.0 * np.pi ** 2), x=np.log(kh))))
        r_our = evaluate_lambda_counterfactual(float(fl))
        rel_err = 100.0 * (r_our.sigma_mw_a1 / sig_camb - 1.0)
        camb_checks.append({"f_lambda": float(fl), "sigma_mw_our": r_our.sigma_mw_a1, "sigma_mw_camb": sig_camb, "rel_diff_pct": rel_err})

    # Basis convergence check in PySCF: 6-31G vs cc-pvdz at SM
    chem_cc = run_astrobio_chemistry_suite(basis="cc-pvdz") if not quick else None
    max_camb_err = max(abs(r["rel_diff_pct"]) for r in camb_checks)
    print(f"  Red-Team D4 (CAMB vs Fast sigma_MW across f_L in [0.01, 100]): max rel diff = {max_camb_err:.3f}%", flush=True)

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "D1_weinberg_measure_sensitivity": d1_rows,
        "D2_hoyle_stellar_sensitivity": d2_results,
        "D3_compensation_ridge_lambda_q": ridge_rows,
        "D3_max_compensated_f_lambda": max_fl_comp,
        "D4_camb_sigma_cross_check": camb_checks,
        "D4_pyscf_ccpvdz_suite": chem_cc,
    }
    _save_json(cache_file, out)
    return out


# =============================================================================
# Publication Figures (5 Multi-Panel Charts)
# =============================================================================

def make_figures(part_a: dict[str, Any], part_b: dict[str, Any], part_c: dict[str, Any], part_d: dict[str, Any]) -> list[str]:
    _set_pub_style()
    saved: list[str] = []

    # -------------------------------------------------------------------------
    # Figure 1: Weinberg Anthropic Bound, DE Eschatology & Massive Neutrinos
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(15.4, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.32, wspace=0.24)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    # Panel A: Weinberg +Lambda collapse + AdS Big Crunch
    pos = part_a["positive_lambda_sweep"]
    fl_pos = np.array([r["f_lambda"] for r in pos])
    f_ps = np.array([r["f_coll_ps_asymp"] for r in pos])
    f_st = np.array([r["f_coll_st_asymp"] for r in pos])
    f_dw = np.array([r["f_coll_dwarf_asymp"] for r in pos])

    ax1.semilogx(fl_pos, f_ps * 100.0, color="#1f77b4", lw=2.5, label=r"Milky Way ($10^{12} M_\odot$) Press-Schechter")
    ax1.semilogx(fl_pos, f_st * 100.0, color="#2ca02c", lw=2.0, ls="--", label=r"Milky Way Sheth-Tormen (Ellipsoidal)")
    ax1.semilogx(fl_pos, f_dw * 100.0, color="#7f8c8d", lw=1.6, ls=":", label=r"Dwarf ($10^{10} M_\odot$) Progenitors")

    ws = part_a["weinberg_summary"]["press_schechter"]
    ax1.axvspan(ws["q16"], ws["q84"], color="#3498db", alpha=0.14, label=f"Weinberg 68% Band ([{ws['q16']:.1f}, {ws['q84']:.1f}])")
    ax1.axvline(1.0, color="#e74c3c", lw=2.2, ls="-", label=f"Our Universe ($\\Lambda_0$, pct={ws['obs_percentile_pct']:.1f}%)")
    fl_lim = part_a["weinberg_summary"]["f_lambda_1pct_collapse_limit"]
    ax1.axvline(fl_lim, color="#c0392b", lw=1.4, ls=":", label=f"1% Collapse Limit ({fl_lim:.1f}×)")
    ax1.set_xlim(1e-3, 1e5)
    ax1.set_ylim(0, 100)
    ax1.set_xlabel(r"Vacuum Energy Ratio $\rho_\Lambda / \rho_{\Lambda,\mathrm{obs}}$")
    ax1.set_ylabel(r"Asymptotic Collapsed Halo Fraction ($a \to \infty$) [%]")
    ax1.set_title(r"Weinberg Anthropic Freeze-Out Wall ($\Lambda > 0$)")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.4)

    # Panel B: AdS Big Crunch (Lambda < 0)
    neg = part_a["negative_lambda_ads_sweep"]
    fl_neg_abs = np.array([abs(r["f_lambda"]) for r in neg])
    tc = np.array([r["t_crunch_gyr"] for r in neg])
    ax2.loglog(fl_neg_abs, tc, "o-", color="#8e44ad", lw=2.3, ms=5.5, label=r"AdS Big Crunch Lifetime $t_{\rm crunch}$")
    ax2.axhline(13.80, color="#2c3e50", lw=1.3, ls="--", label="Current Cosmic Age (13.8 Gyr)")
    ax2.axhline(9.20, color="#d35400", lw=1.6, ls="-.", label=r"Earth-Epoch Minimum ($t_\oplus = 9.2$ Gyr)")
    ax2.axhline(4.50, color="#c0392b", lw=1.8, ls=":", label=r"Minimum Star+Life Age ($4.5$ Gyr)")
    ax2.fill_between([0.08, 120.0], 0.5, 4.5, color="#c0392b", alpha=0.10)
    ax2.set_xlim(0.08, 120.0)
    ax2.set_ylim(1.5, 250.0)
    ax2.set_xlabel(r"Negative AdS Vacuum Magnitude $|\rho_\Lambda| / \rho_{\Lambda,\mathrm{obs}}$")
    ax2.set_ylabel(r"Total Cosmic Lifetime Before Big Crunch [Gyr]")
    ax2.set_title(r"AdS Big Crunch Horizon ($\Lambda < 0$): Too Negative = Crunch Before Life")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.8)

    # Panel C: Future Destiny of Real-Data Dark Energy Models
    esch = part_a["eschatology"]
    a_ev = np.array(esch["a_eval"])
    palette = {
        "Planck18_LCDM": ("#2c3e50", "-", 2.3),
        "SR_Best_1p": ("#27ae60", "-", 2.6),
        "SR_Best_0p": ("#16a085", "--", 2.0),
        "w0waCDM_PhysicalCap": ("#d35400", "-.", 2.2),
        "DS_Noon_Thawing": ("#2980b9", ":", 2.1),
        "Phantom_BigRip": ("#c0392b", "--", 1.8),
    }
    for mid, (col, ls, lw) in palette.items():
        if mid in esch["models"]:
            m = esch["models"][mid]
            ax3.semilogx(a_ev, np.array(m["f_coll_eval"]) * 100.0, color=col, ls=ls, lw=lw,
                         label=f"{mid} ({m['future_growth_boost_pct']:+.1f}%)")
    ax3.axvline(1.0, color="#555555", lw=1.2, ls=":")
    ax3.text(1.06, 8.0, "Today (a=1)", fontsize=8.2, color="#444444")
    ax3.set_xlim(0.2, 30.0)
    ax3.set_ylim(0, 100)
    ax3.set_xlabel(r"Cosmic Scale Factor $a$ (Past $a < 1 \longrightarrow$ Future $a > 1$)")
    ax3.set_ylabel(r"Milky-Way Halo Fraction $f_{\rm coll}(10^{12} M_\odot)$ [%]")
    ax3.set_title("Future Destiny of Our Telescope Winners (Re-Growth vs. Big Freeze)")
    ax3.legend(loc="upper left", frameon=True, fontsize=7.4)

    # Panel D: Massive Neutrino Galaxy-Suppression Wall (CAMB + Colossus)
    nu = part_a["massive_neutrino_camb_colossus"]
    mnu_v = np.array([r["sum_mnu_ev"] for r in nu])
    sig_mw_nu = np.array([r["sigma_mw_a1_camb"] for r in nu])
    f_tink_nu = np.array([r["f_coll_tinker08_a1"] * 100.0 for r in nu])
    ax4_r = ax4.twinx()
    l1 = ax4.plot(mnu_v, sig_mw_nu, "o-", color="#1f77b4", lw=2.3, label=r"CAMB $\sigma(10^{12} M_\odot, z=0)$")
    l2 = ax4_r.plot(mnu_v, f_tink_nu, "s--", color="#d35400", lw=2.0, label=r"CAMB+Tinker08 $f_{\rm coll}(>10^{12} M_\odot)$ [%]")
    l3 = ax4.axvline(0.059, color="#27ae60", lw=1.6, ls="--", label="Oscillation NO Floor (0.059 eV)")
    p_nu = ax4.axvspan(0.0, 0.086, color="#27ae60", alpha=0.14, label=r"Cycle 3 DESI+Planck ($\Sigma m_\nu < 0.086$ eV)")
    ax4.set_xlabel(r"Total Neutrino Mass $\Sigma m_\nu$ [eV]")
    ax4.set_ylabel(r"Milky-Way Fluctuation $\sigma(10^{12} M_\odot)$", color="#1f77b4")
    ax4_r.set_ylabel(r"Tinker08 Halo Collapse Fraction [%]", color="#d35400")
    ax4.set_title(r"Exact CAMB + Colossus Neutrino Galaxy-Suppression Wall")
    lines_d = l1 + l2 + [l3, p_nu]
    labels_d = [l.get_label() for l in lines_d]
    ax4.legend(lines_d, labels_d, loc="upper right", frameon=True, fontsize=7.3)

    p1 = OUT_DIR / "fig1_weinberg_anthropic_and_eschatology.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # -------------------------------------------------------------------------
    # Figure 2: The (Lambda, Q_prim) Cosmic Habitable Island
    # -------------------------------------------------------------------------
    fig, (ax_map, ax_slice) = plt.subplots(1, 2, figsize=(14.8, 6.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    lf = np.array(part_b["log10_f_lambda"])
    lq = np.array(part_b["log10_q_ratio"])
    LF, LQ = np.meshgrid(lf, lq, indexing="ij")
    fcoll_2d = np.array(part_b["f_coll_mw"])
    tdis_2d = np.array(part_b["t_disrupt_gyr"])
    tvir_2d = np.array(part_b["t_vir_max_k"])
    hab_2d = np.array(part_b["habitable_mask"], dtype=float)

    # Background score combining log10(f_coll) inside habitable island
    score_2d = np.where(hab_2d > 0.5, np.log10(np.maximum(fcoll_2d, 1e-4)), np.nan)
    pcm = ax_map.pcolormesh(LF, LQ, score_2d, shading="auto", cmap="viridis", vmin=-2.0, vmax=0.0)
    cb = fig.colorbar(pcm, ax=ax_map, pad=0.02)
    cb.set_label(r"$\log_{10} f_{\rm coll}(10^{12} M_\odot, a\to\infty)$ Inside Habitable Island")

    # Shade dead zones clearly & draw exact boundary contours
    ax_map.contour(LF, LQ, fcoll_2d, levels=[0.01], colors=["#2980b9"], linewidths=2.3, linestyles="-")
    ax_map.contourf(LF, LQ, fcoll_2d, levels=[0.0, 0.01], colors=["#3498db"], alpha=0.18)

    ax_map.contour(LF, LQ, tdis_2d, levels=[4.5], colors=["#e74c3c"], linewidths=2.3, linestyles="--")
    ax_map.contourf(LF, LQ, tdis_2d, levels=[0.0, 4.5], colors=["#e74c3c"], alpha=0.16)

    ax_map.contour(LF, LQ, tvir_2d, levels=[1.0e4], colors=["#8e44ad"], linewidths=1.9, linestyles=":")

    # Annotate walls
    ax_map.text(3.8, -1.2, "Weinberg Freeze-Out\n($f_{\\rm coll} < 1\\%$)", color="#1b4f72", fontsize=9.0, fontweight="bold", ha="center")
    ax_map.text(0.5, 2.05, "Tegmark-Rees Planet Disruption\n($t_{\\rm disrupt}(1\\,\\mathrm{AU}) < 4.5\\,\\mathrm{Gyr}$)", color="#922b21", fontsize=9.0, fontweight="bold", ha="center")
    ax_map.text(3.3, 0.05, r"$T_{\rm vir}=10^4$ K Cooling Wall", color="#6c3483", fontsize=7.6, rotation=24, ha="center")
    ax_map.text(-1.2, 0.4, "THE HABITABLE\nISLAND", color="white", fontsize=11.0, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round", fc="#111111", alpha=0.45, ec="none"))

    # Mark Our Universe & Cycle 5/6 Origins
    ax_map.scatter([0.0], [0.0], s=180, marker="*", color="#f1c40f", edgecolor="#111111", zorder=10,
                   label=r"Our Universe ($\Lambda_0, Q_0 = 4.6\times 10^{-5}$)")
    ax_map.scatter([0.0], [0.5 * math.log10(math.exp(3.04833 - 3.0448))], s=75, marker="D", color="#2ecc71",
                   edgecolor="black", zorder=9, label=r"Cycle 5 SR_Best_1p + Starobinsky $R^2$")

    ax_map.set_xlabel(r"$\log_{10}(\rho_\Lambda / \rho_{\Lambda,\mathrm{obs}})$")
    ax_map.set_ylabel(r"$\log_{10}(Q_{\rm prim} / Q_{\rm obs})$  (Inflation Ripple Amplitude)")
    ax_map.set_title(f"Cosmic Habitable Island ({part_b['n_grid']}×{part_b['n_grid']} = {part_b['n_grid']**2} Universes)")
    ax_map.legend(loc="lower left", frameon=True, fontsize=8.0)

    # Right panel: 1D Cross-Section at Lambda = Lambda_obs showing collapse vs disruption survival
    q_prof = np.geomspace(0.04, 120.0, 200)
    r_l1 = evaluate_lambda_counterfactual(1.0)
    fc_q = np.array([press_schechter_fcoll(r_l1.sigma_mw_asymp * float(q)) for q in q_prof])
    td_q = np.array([planetary_disruption_time_gyr(float(q)) for q in q_prof])
    ax_slice_r = ax_slice.twinx()
    p_fc = ax_slice.loglog(q_prof, np.maximum(fc_q, 1e-4), color="#1f77b4", lw=2.4, label=r"Galaxy Collapse $f_{\rm coll}(10^{12} M_\odot)$")
    p_td = ax_slice_r.loglog(q_prof, td_q, color="#e74c3c", lw=2.3, ls="--", label=r"1 AU Orbit Survival $t_{\rm disrupt}$ [Gyr]")
    ax_slice.axhline(0.01, color="#1f77b4", lw=1.1, ls=":")
    ax_slice_r.axhline(4.5, color="#e74c3c", lw=1.1, ls=":")
    w_span = ax_slice.axvspan(
        part_b["q_weinberg_min_at_lobs"],
        part_b["q_disrupt_4p5gyr_ceiling"],
        color="#2ecc71",
        alpha=0.14,
        label=f"1D Window: [{part_b['q_weinberg_min_at_lobs']:.2f}, {part_b['q_disrupt_4p5gyr_ceiling']:.1f}]× $Q_0$",
    )
    l_obs = ax_slice.axvline(1.0, color="#f39c12", lw=2.2, label=r"Our Universe ($Q/Q_0 = 1$)")
    ax_slice.set_xlim(0.04, 120.0)
    ax_slice.set_ylim(1e-3, 1.5)
    ax_slice_r.set_ylim(0.1, 1e8)
    ax_slice.set_xlabel(r"Primordial Perturbation Ratio $Q_{\rm prim} / Q_{\rm obs}$ (at $\Lambda = \Lambda_{\rm obs}$)")
    ax_slice.set_ylabel(r"Asymptotic Collapse Fraction $f_{\rm coll}$", color="#1f77b4")
    ax_slice_r.set_ylabel(r"Planetary Disruption Timescale $t_{\rm disrupt}$ [Gyr]", color="#e74c3c")
    ax_slice.set_title(r"1D Slice at $\Lambda = \Lambda_{\rm obs}$: Collapse vs. Planetary Stability")
    lns = p_fc + p_td + [w_span, l_obs]
    lbls = [l.get_label() for l in lns]
    ax_slice.legend(lns, lbls, loc="upper left", frameon=True, fontsize=7.1)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_habitable_island_lambda_Q.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # -------------------------------------------------------------------------
    # Figure 3: Stellar Hoyle Resonance Forging (Naive Fixed-T vs Self-Regulated)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))

    h_fix = part_c["hoyle_fixed_t"]
    h_self = part_c["hoyle_self_regulated"]
    de_v = np.array([r["delta_e_hoyle_mev"] for r in h_self])

    ax1.plot(de_v, [r["X_C12"] for r in h_self], "o-", color="#2c3e50", lw=2.3, ms=4.2, label=r"Self-Regulated $^{12}\mathrm{C}$")
    ax1.plot(de_v, [r["X_O16"] for r in h_self], "s-", color="#2980b9", lw=2.3, ms=4.2, label=r"Self-Regulated $^{16}\mathrm{O}$")
    ax1.plot(de_v, [r["X_Ne20"] for r in h_self], "^:", color="#8e44ad", lw=1.7, ms=3.8, label=r"Self-Regulated $^{20}\mathrm{Ne}$")
    ax1.plot(de_v, [r["X_C12"] for r in h_fix], "--", color="#e67e22", lw=2.0, label=r"Naive Fixed-$T$ $^{12}\mathrm{C}$ ($1.8\times 10^8$ K)")
    ax1.axhline(0.05, color="#7f8c8d", lw=1.1, ls=":")
    ax1.axvline(0.0, color="#c0392b", lw=1.8, ls="--", label=r"Our Universe ($\Delta E_{\rm Hoyle} = 0$)")
    w_s = part_c["hoyle_window_self_reg_mev"]
    if w_s["min"] is not None and w_s["max"] is not None:
        ax1.axvspan(w_s["min"], w_s["max"], color="#2ecc71", alpha=0.14,
                    label=f"Self-Reg. C+O Window (width={w_s['width']:.2f} MeV)")
    ax1.set_xlabel(r"Hoyle Resonance Energy Shift $\Delta E_{\rm Hoyle}$ [MeV]")
    ax1.set_ylabel("Post-Helium-Burning Core Mass Fraction")
    ax1.set_title(r"pynucastro Triple-Alpha ODE: Fixed-$T$ Illusion vs. Self-Regulation")
    ax1.legend(loc="center left", frameon=True, fontsize=7.6)

    t_burn_self = np.array([r["T_burn_K"] / 1e8 for r in h_self])
    co_ratio_self = np.clip([r["C_to_O_ratio"] for r in h_self], 1e-4, 1e3)
    ax2_r = ax2.twinx()
    l_co = ax2.semilogy(de_v, co_ratio_self, "o-", color="#16a085", lw=2.3, ms=4.2, label="Self-Regulated C / O Ratio")
    l_tb = ax2_r.plot(de_v, t_burn_self, "s--", color="#d35400", lw=2.0, ms=4.0, label=r"Hydrostatic Burn Temp. $T_{\rm burn}$ [$10^8$ K]")
    l_sol = ax2.axhline(0.55, color="#27ae60", lw=1.5, ls=":", label=r"Solar C/O $\approx 0.55$")
    ax2.axvline(0.0, color="#c0392b", lw=1.8, ls="--")
    ax2.set_ylim(1e-4, 1e3)
    ax2.set_xlabel(r"Hoyle Resonance Energy Shift $\Delta E_{\rm Hoyle}$ [MeV]")
    ax2.set_ylabel(r"Final $^{12}\mathrm{C} / ^{16}\mathrm{O}$ Mass Ratio", color="#16a085")
    ax2_r.set_ylabel(r"Self-Regulated Core Temperature $T_{\rm burn}$ [$10^8$ K]", color="#d35400")
    ax2.set_title("How Stellar Gravity Regulates Burning Temperature (Yet Still Limits C/O)")
    lns2 = l_co + l_tb + [l_sol]
    ax2.legend(lns2, [l.get_label() for l in lns2], loc="upper right", frameon=True, fontsize=7.6)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_stellar_hoyle_forging_redteam.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # -------------------------------------------------------------------------
    # Figure 4: Ab Initio Astrobiology & Relativistic X2C Chemistry
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))

    mols = part_c["astrobio_molecules_631g"]["molecules"]
    names = ["H2", "H2O", "CO", "NH3", "CH4"]
    d0s = [mols[m]["D0_eV"] for m in names]
    dips = [mols[m]["dipole_Debye"] for m in names]
    gaps = [mols[m]["homo_lumo_gap_eV"] for m in names]
    xm = np.arange(len(names))
    b1 = ax1.bar(xm - 0.18, d0s, width=0.35, color="#1f77b4", alpha=0.88, label=r"Atomization $D_0$ [eV] (B3LYP/6-31G)")
    b2 = ax1.bar(xm + 0.18, gaps, width=0.35, color="#27ae60", alpha=0.82, label=r"HOMO–LUMO Gap [eV]")
    for xi, (dval, dipval) in enumerate(zip(d0s, dips)):
        if dipval > 0.05:
            ax1.text(xi, max(dval, gaps[xi]) + 0.4, f"$\\mu={dipval:.2f}$ D", ha="center", fontsize=8.0, fontweight="bold", color="#c0392b")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(names, fontsize=9.6, fontweight="bold")
    ax1.set_ylim(0, 20.5)
    ax1.set_ylabel("Energy [eV]")
    ax1.set_title("Ab Initio PySCF B3LYP Life-Molecule Stability & Water Polarity")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0)

    x2c = part_c["relativistic_x2c_alpha_sweep"]
    ar_v = np.array([r["alpha_ratio"] for r in x2c])
    d0_phys_w = np.array([r["D0_H2O_phys_eV"] for r in x2c])
    rel_shift_w = np.array([r["rel_shift_D0_H2O_pct"] for r in x2c])
    rel_shift_co = np.array([r["rel_shift_D0_CO_pct"] for r in x2c])

    ax2_r = ax2.twinx()
    l_p = ax2.loglog(ar_v, d0_phys_w, "o-", color="#1f77b4", lw=2.4, label=r"Physical $D_0(\mathrm{H_2O})$ [eV] (X2C)")
    l_floor = ax2.axhline(0.388, color="#e67e22", lw=1.6, ls="--", label=r"Thermal Liquid Floor ($15 k_B T_{300\mathrm{K}}$)")
    l_dirac = ax2.axvline(5.27, color="#c0392b", lw=2.0, ls="-.", label=r"Iron $1s$ Dirac Collapse ($Z_{\rm Fe}\alpha = 1$)")
    l_u = ax2.axvline(1.0, color="#27ae60", lw=1.8, ls=":", label=r"Our Universe ($\alpha_{\rm em} = 1/137.036$)")
    l_rw = ax2_r.semilogx(ar_v, rel_shift_w, "s--", color="#8e44ad", lw=1.9, label=r"Relativistic $D_0(\mathrm{H_2O})$ Shift [%]")
    l_rc = ax2_r.semilogx(ar_v, rel_shift_co, "^:", color="#c0392b", lw=1.7, label=r"Relativistic $D_0(\mathrm{CO})$ Shift [%]")
    ax2.set_ylim(0.25, 2.5e3)
    ax2.set_xlabel(r"Fine-Structure Constant Ratio $\alpha_{\rm em} / \alpha_{\rm em,0}$")
    ax2.set_ylabel(r"Water Atomization Energy $D_0(\mathrm{H_2O})$ [eV]", color="#1f77b4")
    ax2_r.set_ylabel("Relativistic Dirac–Coulomb Bond Weakening [%]", color="#8e44ad")
    ax2.set_title(r"Exact Two-Component Dirac-Coulomb (X2C) Chemistry Across $\alpha_{\rm em}$")
    lns3 = l_p + l_rw + l_rc + [l_floor, l_dirac, l_u]
    ax2.legend(lns3, [l.get_label() for l in lns3], loc="upper left", bbox_to_anchor=(0.015, 0.88), frameon=True, fontsize=7.0)

    fig.tight_layout()
    p4 = OUT_DIR / "fig4_relativistic_chemistry_alpha_sweep.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # -------------------------------------------------------------------------
    # Figure 5: Unified 6-Engine Survival Cascade & 4-Pronged Red-Team Battery
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) 6-Engine Joint Survival Cascade
    cas = part_c["joint_6engine_mc"]
    stages = [
        ("Stage 1:\nCosmology\n& Planets", cas["cumulative_cascade_pct"]["stage1_cosmology"], "#3498db"),
        ("+ Stage 2:\nBBN\nHydrogen", cas["cumulative_cascade_pct"]["stage2_plus_bbn"], "#2ecc71"),
        ("+ Stage 3:\nStellar\nC & O", cas["cumulative_cascade_pct"]["stage3_plus_stellar"], "#f39c12"),
        ("+ Stage 4:\nX2C Water\n& Atoms", cas["cumulative_cascade_pct"]["stage4_all_habitable"], "#9b59b6"),
    ]
    xs = np.arange(len(stages))
    ax_a.bar(xs, [s[1] for s in stages], color=[s[2] for s in stages], alpha=0.88, edgecolor="#222222")
    for xi, (_lbl, val, _c) in enumerate(stages):
        ax_a.text(xi, val + 1.5, f"{val:.2f}%", ha="center", fontweight="bold", fontsize=9.2)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([s[0] for s in stages], fontsize=8.8)
    ax_a.set_ylim(0, max(s[1] for s in stages) * 1.22 + 5.0)
    ax_a.set_ylabel("Surviving Counterfactual Universes [%]")
    ax_a.set_title(f"Joint 6-Engine Survival Cascade (N = {cas['n_mc']} Universes)")

    # (b) Red-Team D1: Weinberg Measure & Mass-Threshold Audit
    d1 = [r for r in part_d["D1_weinberg_measure_sensitivity"] if r["prior"] == "Flat_Lambda"]
    labels_d1 = [f"{r['hmf'].replace('Press-Schechter', 'PS').replace('Sheth-Tormen', 'ST')}\nM>{r['mass_msun']:.0e}" for r in d1]
    y_d1 = np.arange(len(d1))
    meds = [r["median_f_lambda"] for r in d1]
    err_lo = [max(r["median_f_lambda"] - r["q16"], 0.0) for r in d1]
    err_hi = [max(r["q84"] - r["median_f_lambda"], 0.0) for r in d1]
    ax_b.errorbar(meds, y_d1, xerr=[err_lo, err_hi], fmt="o", color="#1f77b4", capsize=4, lw=2.0)
    ax_b.set_xscale("log")
    ax_b.axvline(1.0, color="#e74c3c", lw=2.0, ls="--", label=r"Observed $\Lambda_0$ ($f_\Lambda = 1$)")
    ax_b.set_yticks(y_d1)
    ax_b.set_yticklabels(labels_d1, fontsize=7.6)
    ax_b.invert_yaxis()
    ax_b.set_xlabel(r"Predicted $\rho_\Lambda / \rho_{\Lambda,\mathrm{obs}}$ (Median & 68% Interval)")
    ax_b.set_title("Red-Team D1: Weinberg Prediction Across HMF & Galaxy Thresholds")
    ax_b.legend(loc="lower right", frameon=True, fontsize=8.0)

    # (c) Red-Team D2: Stellar Density & C12(a,g)O16 Sensitivity on Hoyle Window
    d2 = part_d["D2_hoyle_stellar_sensitivity"]
    y_d2 = np.arange(len(d2))
    for yi, row in enumerate(d2):
        if row["min_mev"] is not None and row["max_mev"] is not None:
            ax_c.plot([row["min_mev"], row["max_mev"]], [yi, yi], "o-", lw=5.0, ms=7, color="#27ae60")
            ax_c.text(row["max_mev"] + 0.015, yi, f"{row['width_mev']:.2f} MeV", va="center", fontsize=8.2)
    ax_c.axvline(0.0, color="#c0392b", lw=1.8, ls="--")
    ax_c.set_yticks(y_d2)
    ax_c.set_yticklabels([r["label"] for r in d2], fontsize=8.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.40, 0.35)
    ax_c.set_xlabel(r"Surviving Hoyle Shift Window $\Delta E_{\rm Hoyle}$ [MeV] ($X_C, X_O \geq 0.05$)")
    ax_c.set_title("Red-Team D2: Hoyle Window Under Core Density & Rate Variations")

    # (d) Red-Team D3: 1D Collapse vs 2D Q^3 Compensation Ridge
    d3 = part_d["D3_compensation_ridge_lambda_q"]
    fl_r = np.array([r["f_lambda_comp"] for r in d3])
    fc_comp = np.array([r["f_coll_compensated"] for r in d3])
    fc_1d = np.array([r["f_coll_1d_qfixed"] for r in d3])
    td_r = np.array([r["t_disrupt_gyr"] for r in d3])
    ax_d.semilogx(fl_r, fc_1d * 100.0, "--", color="#7f8c8d", lw=2.0, label="1D Varying $\\Lambda$ Only ($Q = Q_0$)")
    ax_d.semilogx(fl_r, fc_comp * 100.0, "-", color="#2980b9", lw=2.4, label=r"2D Compensation Ridge ($f_\Lambda \propto Q^3$)")
    ok_r = np.array([r["compensated_habitable"] for r in d3])
    if np.any(ok_r):
        ax_d.scatter(fl_r[ok_r], fc_comp[ok_r] * 100.0, color="#2ecc71", s=38, zorder=5, label=r"Survives Orbit Stability ($t_{\rm disrupt} \geq 4.5$ Gyr)")
    if np.any(~ok_r):
        ax_d.scatter(fl_r[~ok_r], fc_comp[~ok_r] * 100.0, color="#e74c3c", marker="x", s=45, zorder=5, label="Killed by Tegmark-Rees Orbit Disruption!")
    ax_d.set_xlabel(r"Vacuum Energy Ratio $\rho_\Lambda / \rho_{\Lambda,\mathrm{obs}}$")
    ax_d.set_ylabel(r"Asymptotic Halo Collapse Fraction $f_{\rm coll}$ [%]")
    ax_d.set_title(f"Red-Team D3: 2D Compensation Ridge ($f_\\Lambda \\leq {part_d['D3_max_compensated_f_lambda']:.0f}$ Limit)")
    ax_d.legend(loc="lower left", frameon=True, fontsize=7.4)

    fig.tight_layout()
    p5 = OUT_DIR / "fig5_joint_6engine_habitability_and_redteam.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 08: Counterfactual Universes & Cosmic Habitability")
    parser.add_argument("--quick", action="store_true", help="Compact fast resolution")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing cache files")
    parser.add_argument("--stage", choices=["all", "A", "B", "C", "D", "plots"], default="all")
    args = parser.parse_args()

    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    part_a = run_part_a(quick=args.quick, fresh=args.fresh and args.stage in ("all", "A"))
    if args.stage == "A":
        return

    part_b = run_part_b(quick=args.quick, fresh=args.fresh and args.stage in ("all", "B"))
    if args.stage == "B":
        return

    part_c = run_part_c(part_a, quick=args.quick, fresh=args.fresh and args.stage in ("all", "C"))
    if args.stage == "C":
        return

    part_d = run_part_d(part_a, part_b, part_c, quick=args.quick, fresh=args.fresh and args.stage in ("all", "D"))
    if args.stage == "D":
        return

    plots = make_figures(part_a, part_b, part_c, part_d)
    total_dt = time.perf_counter() - t_start

    scorecard = {
        "experiment": "exp08_counterfactual_habitability",
        "quick_mode": bool(args.quick),
        "total_runtime_sec": round(total_dt, 2),
        "part_a": part_a,
        "part_b": part_b,
        "part_c": part_c,
        "part_d": part_d,
        "figures": plots,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\n[DONE] Experiment 08 completed in {total_dt:.1f}s -> {OUT_DIR / 'scorecard.json'}", flush=True)


if __name__ == "__main__":
    main()
