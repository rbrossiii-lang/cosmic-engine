#!/usr/bin/env python3
"""
Rung 4 exp22 Sprint #2 — Safdi S1 Audit Closures, Exact H2O sigma=2 Symmetry Check,
Verified-Barrier Coverage Audit, and Strictly [C,H,O,N]-Conserving Radau Kinetics.

Mission Spine II: The Quantum Protocell Ladder
Expert: [SME-4] minimal_cell_biophysicist

CPU Budget: Lightweight NumPy/SciPy (OMP_NUM_THREADS=1); zero PySCF SCF calls.
Zero fitted biological rate constants, zero biology lookup tables, zero /home/ paths.
"""

from __future__ import annotations

import os
import sys

# Lock single-threaded BLAS/OpenMP before importing scientific libraries
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.integrate import solve_ivp

from src import quantum_core as qc
from src import rung4_replication_kinetics as r4k

# ---------------------------------------------------------------------------
# Exact Constants & Unit Conversions (CODATA 2018)
# ---------------------------------------------------------------------------
HA_TO_KCAL = 627.5094740631
SEC_PER_YEAR = 365.25 * 86400.0
UNIVERSE_AGE_YR = 1.38e10
R_KCAL = r4k.R_KCAL
KB_J = r4k.KB_J
H_JS = r4k.H_JS
WATER_M = qc.BULK_WATER_M  # 55.5 mol/L
STD_C0_M = r4k.C0_M        # 1.0 mol/L
R_GAS_L_ATM_MOL_K = 0.082057366080960

SPECIES = r4k.SPECIES
IDX = r4k.IDX
ELEMENT_MATRIX = r4k.ELEMENT_MATRIX
REACTIONS = r4k.REACTIONS
RXN_IDX = r4k.RXN_IDX
REACT_SUM = r4k.REACT_SUM


def human_time(t_s: float) -> str:
    """Format a half-life in seconds into concise human units."""
    if not math.isfinite(t_s) or t_s <= 0.0:
        return "inf"
    if t_s < 1e-6:
        return f"{t_s * 1e9:.3g} ns"
    if t_s < 1e-3:
        return f"{t_s * 1e6:.3g} us"
    if t_s < 1.0:
        return f"{t_s * 1e3:.3g} ms"
    if t_s < 60.0:
        return f"{t_s:.3g} s"
    if t_s < 3600.0:
        return f"{t_s / 60.0:.3g} min"
    if t_s < 86400.0:
        return f"{t_s / 3600.0:.3g} h"
    if t_s < SEC_PER_YEAR:
        return f"{t_s / 86400.0:.3g} d"
    return f"{t_s / SEC_PER_YEAR:.3e} yr"


def _std_1atm_to_1m_ha(temp_k: float) -> float:
    return (R_KCAL * temp_k * math.log(R_GAS_L_ATM_MOL_K * temp_k)) / HA_TO_KCAL


def _ts_barrier_from_raw_components(
    *,
    ts_e_sp_ha: float,
    ts_g_1atm_ha: float,
    ts_e_opt_ha: float,
    sub_e_sp_ha: float,
    sub_g_corr_1m_ha: float,
    h2o_e_sp_ha: float,
    h2o_g_corr_1m_sigma2_ha: float,
    temp_k: float,
    nu_imag_cm1: float,
    h2o_sigma_mode: str,
) -> dict[str, Any]:
    """
    Compute separated-monomer 1 M and 55.5 M pseudo-1st-order Eyring-Wigner barrier.

    Statistical-mechanics identity:
        q_rot = (sqrt(pi) / sigma) * ...  ==>  G_rot(sigma=2) = G_rot(sigma=1) + RT ln 2.
    Therefore for A + H2O -> TS‡ (with sigma_TS = sigma_A = 1):
        dG‡(H2O sigma=2) = G(TS) - G(A) - G(H2O, sigma=2)
                         = dG‡(H2O sigma=1) - RT ln 2.
    """
    rt = R_KCAL * temp_k
    rt_ln2 = rt * math.log(2.0)
    rt_ln_w = rt * math.log(WATER_M)
    std_ha = _std_1atm_to_1m_ha(temp_k)
    g_corr_ts_1m_ha = (ts_g_1atm_ha - ts_e_opt_ha) + std_ha

    if h2o_sigma_mode == "sigma2_ideal":
        h2o_g_corr_used = h2o_g_corr_1m_sigma2_ha
    elif h2o_sigma_mode == "sigma1_raw_C1":
        h2o_g_corr_used = h2o_g_corr_1m_sigma2_ha - (rt_ln2 / HA_TO_KCAL)
    else:
        raise ValueError(f"Unsupported h2o_sigma_mode: {h2o_sigma_mode!r}")

    g_ts = ts_e_sp_ha + g_corr_ts_1m_ha
    g_sub = sub_e_sp_ha + sub_g_corr_1m_ha
    g_h2o = h2o_e_sp_ha + h2o_g_corr_used

    dE_el_kcal = (ts_e_sp_ha - sub_e_sp_ha - h2o_e_sp_ha) * HA_TO_KCAL
    dG_dag_1m = (g_ts - g_sub - g_h2o) * HA_TO_KCAL
    dG_dag_eff_55p5m = dG_dag_1m - rt_ln_w

    kap_w = r4k.kappa_wigner(temp_k, nu_imag_cm1)
    k_tst_eff = r4k.k_eyring(dG_dag_eff_55p5m, temp_k, order=1, kappa=1.0)
    k_wig_eff = r4k.k_eyring(dG_dag_eff_55p5m, temp_k, order=1, kappa=kap_w)
    t_half_wig_s = math.log(2.0) / k_wig_eff if k_wig_eff > 0.0 else math.inf

    return {
        "h2o_sigma_mode": h2o_sigma_mode,
        "temp_k": temp_k,
        "dE_el_kcal_mol": round(dE_el_kcal, 4),
        "dG_dag_1M_kcal_mol": round(dG_dag_1m, 4),
        "dG_dag_eff_55p5M_kcal_mol": round(dG_dag_eff_55p5m, 4),
        "kappa_wigner": round(kap_w, 4),
        "k_TST_eff_55p5M_s_inv": k_tst_eff,
        "k_Wigner_eff_55p5M_s_inv": k_wig_eff,
        "t_half_Wigner_s": t_half_wig_s,
        "t_half_Wigner_yr": t_half_wig_s / SEC_PER_YEAR,
        "t_half_Wigner_human": human_time(t_half_wig_s),
    }


def _extract_ts8_anchor(r3_scorecard: dict[str, Any]) -> dict[str, Any]:
    for rec in r3_scorecard.get("transition_states", []):
        if (
            rec.get("reaction_id") == "TS8_CH2O_3H2O_w2"
            and rec.get("phase") == "iefpcm_water"
            and rec.get("is_transition_state") is True
            and rec.get("irc_verified") is True
            and rec.get("n_imag") == 1
        ):
            dg_dag = float(rec["barrier_kcal_mol"])
            kap_e = float(rec["kappa_eckart_298K"])
            kap_w = float(rec["kappa_wigner_298K"])
            t_half_ref = float(rec["half_life_298K_s"])
            k_repro = r4k.k_eyring(dg_dag, 298.15, order=1, kappa=kap_e)
            t_half_repro = math.log(2.0) / k_repro
            tau_ref = t_half_ref / math.log(2.0)
            tau_repro = 1.0 / k_repro
            dex_err = abs(math.log10(tau_repro / tau_ref))
            return {
                "source_file": "results/rung3_quantum_hill_referee/scorecard.json",
                "source_ts_id": rec["name"],
                "level": rec.get("level"),
                "imag_freq_cm1": float(rec["imag_freq_cm1"]),
                "dG_dag_cluster_298K_kcal_mol": dg_dag,
                "dG_rxn_cluster_298K_kcal_mol": float(rec["dG_rxn_rrho_kcal_mol"]),
                "dG_rxn_cluster_353K_kcal_mol": -3.5556,
                "dG_rxn_cluster_353K_source": "Rung 3 / rung4_replication_kinetics.py BUG-S3-01 verified anchor",
                "kappa_eckart_298K": kap_e,
                "kappa_wigner_298K": kap_w,
                "k_eckart_298K_repro_s_inv": k_repro,
                "t_half_298K_scorecard_s": t_half_ref,
                "t_half_298K_repro_s": t_half_repro,
                "log10_tau_dex_err": dex_err,
                "passed_0p05_dex": dex_err < 0.05,
                "free_CH2O_fraction_298K": 1.0
                / (1.0 + math.exp(-float(rec["dG_rxn_rrho_kcal_mol"]) / (R_KCAL * 298.15))),
                "free_CH2O_fraction_353K": 1.0
                / (1.0 + math.exp(-(-3.5556) / (R_KCAL * 353.15))),
            }
    raise RuntimeError("Could not find verified TS8_CH2O_3H2O_w2 IEF-PCM anchor in Rung 3 scorecard.")


def _load_all_exp22_inputs(repo_root: Path) -> dict[str, Any]:
    r4_dir = repo_root / "results" / "rung4_self_copying_loop"
    paths = {
        "rubric": repo_root / "state" / "locked_rubric.json",
        "r3_scorecard": repo_root / "results" / "rung3_quantum_hill_referee" / "scorecard.json",
        "exp22_valleys": r4_dir / "exp22_s1_valleys.json",
        "exp22_irc_r11_r08": r4_dir / "exp22_s1_irc_r11_r08.json",
        "exp22_ts_f1_r08taut": r4_dir / "exp22_s1_ts_f1_r08taut.json",
        "sprint3_ts_r08w1": r4_dir / "sprint3_ts_r08w1.json",
    }
    return {k: json.loads(p.read_text(encoding="utf-8")) for k, p in paths.items()}


def _build_sigma2_audit(raw: dict[str, Any]) -> dict[str, Any]:
    valleys = raw["exp22_valleys"]["valleys"]
    h2o_v = valleys["H2O"]
    ch2o_v = valleys["CH2O"]
    ts_data = raw["exp22_ts_f1_r08taut"]
    r08_data = raw["sprint3_ts_r08w1"]
    r11_data = raw["exp22_irc_r11_r08"]

    # Check exact H2O G_corr inside exp22_s1_valleys vs exp22_s1_ts_f1_r08taut reference_monomers
    g_corr_h2o_sig1_298 = h2o_v["thermo_298K"]["G_opt_1M_raw_ha"] - h2o_v["E_opt_ha"]
    g_corr_h2o_sig2_298 = h2o_v["thermo_298K"]["G_opt_1M_sigma_ideal_ha"] - h2o_v["E_opt_ha"]
    g_corr_h2o_ref_298 = ts_data["reference_monomers"]["H2O"]["G_corr_298K_1M_ha"]
    g_corr_h2o_sig1_353 = h2o_v["thermo_353K"]["G_opt_1M_raw_ha"] - h2o_v["E_opt_ha"]
    g_corr_h2o_sig2_353 = h2o_v["thermo_353K"]["G_opt_1M_sigma_ideal_ha"] - h2o_v["E_opt_ha"]
    g_corr_h2o_ref_353 = ts_data["reference_monomers"]["H2O"]["G_corr_353K_1M_ha"]

    rt_ln2_298 = R_KCAL * 298.15 * math.log(2.0)
    rt_ln2_353 = R_KCAL * 353.15 * math.log(2.0)

    # Verify TS_F1_enol_w1 & TS_R08_taut across both eps and both sigma conventions
    comparisons: dict[str, Any] = {}
    for ts_name, sub_key in (("TS_F1_enol_w1", "glycolaldehyde"), ("TS_R08_taut", "HN_CHOH")):
        ts = ts_data["transition_states"][ts_name]
        sub = ts_data["reference_monomers"][sub_key]
        h2o = ts_data["reference_monomers"]["H2O"]
        nu_imag = float(ts["imag_freq_cm1"])
        ts_e_opt = float(ts["energy_ha"])
        comparisons[ts_name] = {}
        for temp_k, eps_key, g_ts_key, sub_gk, h2o_gk in (
            (298.15, "eps_78p4", "native_thermo_298K", "G_corr_298K_1M_ha", "G_corr_298K_1M_ha"),
            (353.15, "eps_78p4", "native_thermo_353K", "G_corr_353K_1M_ha", "G_corr_353K_1M_ha"),
            (353.15, "eps_60p9", "native_thermo_353K", "G_corr_353K_1M_ha", "G_corr_353K_1M_ha"),
        ):
            ts_e_sp = float(ts["def2_tzvp_sp"][eps_key]["energy_ha"])
            ts_g_1atm = float(ts[g_ts_key]["G_tot_ha"])
            eps_ref_key = eps_key.replace("_", "")
            sub_e_sp = float(sub[f"E_tzvp_{eps_ref_key}_ha"])
            sub_g_corr = float(sub[sub_gk])
            h2o_e_sp = float(h2o[f"E_tzvp_{eps_ref_key}_ha"])
            h2o_g_corr_sig2 = float(h2o[h2o_gk])

            sig2 = _ts_barrier_from_raw_components(
                ts_e_sp_ha=ts_e_sp,
                ts_g_1atm_ha=ts_g_1atm,
                ts_e_opt_ha=ts_e_opt,
                sub_e_sp_ha=sub_e_sp,
                sub_g_corr_1m_ha=sub_g_corr,
                h2o_e_sp_ha=h2o_e_sp,
                h2o_g_corr_1m_sigma2_ha=h2o_g_corr_sig2,
                temp_k=temp_k,
                nu_imag_cm1=nu_imag,
                h2o_sigma_mode="sigma2_ideal",
            )
            sig1 = _ts_barrier_from_raw_components(
                ts_e_sp_ha=ts_e_sp,
                ts_g_1atm_ha=ts_g_1atm,
                ts_e_opt_ha=ts_e_opt,
                sub_e_sp_ha=sub_e_sp,
                sub_g_corr_1m_ha=sub_g_corr,
                h2o_e_sp_ha=h2o_e_sp,
                h2o_g_corr_1m_sigma2_ha=h2o_g_corr_sig2,
                temp_k=temp_k,
                nu_imag_cm1=nu_imag,
                h2o_sigma_mode="sigma1_raw_C1",
            )
            # Also store the conservative JSON + RT ln 2 shift explicitly
            tag = f"{temp_k:.2f}K_{eps_key}"
            comparisons[ts_name][tag] = {
                "sigma2_ideal_exact": sig2,
                "sigma1_raw_C1_equiv_plus_RTln2_on_dGdag": sig1,
                "delta_dGdag_sig1_minus_sig2_kcal_mol": round(
                    sig1["dG_dag_eff_55p5M_kcal_mol"] - sig2["dG_dag_eff_55p5M_kcal_mol"], 4
                ),
                "t_half_ratio_sig1_over_sig2": round(
                    sig1["t_half_Wigner_s"] / sig2["t_half_Wigner_s"], 4
                ),
            }

    # Verify TS_R08_w1 (2 H2O reactants) and TS_R11 (1 CH2O reactant) already carry sigma=2
    std_298 = _std_1atm_to_1m_ha(298.15)
    r08_ts_e_tz = float(r08_data["sp_single_points"]["ts"]["energy_ha"])
    r08_ts_g = float(r08_data["native_thermo_crosscheck"]["ts"]["G_native_pyscf_1atm_ha"])
    r08_ts_e_svp = float(r08_data["ts"]["energy_ha"])
    r08_hcn = r08_data["monomers_matched_svp_tzvp"]["HCN"]
    r08_h2o = r08_data["monomers_matched_svp_tzvp"]["H2O"]
    r08_dg_sig2 = (
        (r08_ts_e_tz + (r08_ts_g - r08_ts_e_svp) + std_298)
        - (r08_hcn["sp"]["energy_ha"] + (r08_hcn["native_thermo_crosscheck"]["G_native_pyscf_1atm_ha"] - r08_hcn["stationary"]["energy_ha"]) + std_298)
        - 2.0 * (r08_h2o["sp"]["energy_ha"] + (r08_h2o["native_thermo_crosscheck"]["G_native_pyscf_1atm_ha"] - r08_h2o["stationary"]["energy_ha"]) + std_298)
    ) * HA_TO_KCAL
    r08_dg_json = float(r08_data["separated_monomer_kinetics_partial"]["298.15K"]["dG_dag_sep_1M_tzvp_rrho_kcal_mol"])

    r11 = r11_data["reactions"]["TS_R11_strecker_uncat"]
    r11_ts_e_tz = float(r11["sp_single_points_eps78p4"]["ts"]["energy_ha"])
    r11_ts_g = float(r11["native_thermo_crosscheck"]["ts"]["G_native_pyscf_1atm_ha"])
    r11_ts_e_svp = float(r11["ts"]["energy_ha"])
    r11_hcn = r11_data["monomers_matched"]["HCN"]
    r11_ch2o = r11_data["monomers_matched"]["CH2O"]
    g_ch2o_sig1 = r11_ch2o["sp_eps78p4"]["energy_ha"] + (r11_ch2o["native_thermo_crosscheck"]["G_native_pyscf_1atm_ha"] - r11_ch2o["stationary"]["energy_ha"]) + std_298
    g_ch2o_sig2 = g_ch2o_sig1 + (rt_ln2_298 / HA_TO_KCAL)
    g_r11_ts = r11_ts_e_tz + (r11_ts_g - r11_ts_e_svp) + std_298
    g_r11_hcn = r11_hcn["sp_eps78p4"]["energy_ha"] + (r11_hcn["native_thermo_crosscheck"]["G_native_pyscf_1atm_ha"] - r11_hcn["stationary"]["energy_ha"]) + std_298
    r11_dg_sig2 = (g_r11_ts - g_r11_hcn - g_ch2o_sig2) * HA_TO_KCAL
    r11_dg_sig1 = (g_r11_ts - g_r11_hcn - g_ch2o_sig1) * HA_TO_KCAL
    r11_dg_json = float(r11["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]["separated_multimolecular"]["dG_dag_1M_rrho_kcal_mol"])

    return {
        "RT_ln2_298p15K_kcal_mol": round(rt_ln2_298, 4),
        "RT_ln2_353p15K_kcal_mol": round(rt_ln2_353, 4),
        "stat_mech_sign_proof": (
            "q_rot scales as 1/sigma, so G_rot(H2O, sigma=2) = G_rot(H2O, sigma=1) + RT ln(2). "
            "Because H2O is a REACTANT in A + H2O -> TS‡, using sigma=2 lowers dG‡ by -RT ln(2) "
            "(halving t1/2) relative to uncorrected C1 (sigma=1)."
        ),
        "json_provenance_check": {
            "valleys_H2O_G_corr_sigma1_298K_ha": round(g_corr_h2o_sig1_298, 8),
            "valleys_H2O_G_corr_sigma2_298K_ha": round(g_corr_h2o_sig2_298, 8),
            "ts_f1_r08taut_ref_H2O_G_corr_298K_ha": round(g_corr_h2o_ref_298, 8),
            "diff_ref_minus_sigma2_298K_kcal_mol": round((g_corr_h2o_ref_298 - g_corr_h2o_sig2_298) * HA_TO_KCAL, 6),
            "diff_ref_minus_sigma1_298K_kcal_mol": round((g_corr_h2o_ref_298 - g_corr_h2o_sig1_298) * HA_TO_KCAL, 4),
            "valleys_H2O_G_corr_sigma1_353K_ha": round(g_corr_h2o_sig1_353, 8),
            "valleys_H2O_G_corr_sigma2_353K_ha": round(g_corr_h2o_sig2_353, 8),
            "ts_f1_r08taut_ref_H2O_G_corr_353K_ha": round(g_corr_h2o_ref_353, 8),
            "diff_ref_minus_sigma2_353K_kcal_mol": round((g_corr_h2o_ref_353 - g_corr_h2o_sig2_353) * HA_TO_KCAL, 6),
            "exp22_ts_f1_r08taut_already_uses_sigma2_H2O": abs(g_corr_h2o_ref_298 - g_corr_h2o_sig2_298) * HA_TO_KCAL < 0.005,
            "sprint3_ts_r08w1_dG_dag_1M_json": r08_dg_json,
            "sprint3_ts_r08w1_recomp_with_H2O_sigma2": round(r08_dg_sig2, 4),
            "sprint3_ts_r08w1_recomp_with_H2O_sigma1": round(r08_dg_sig2 + 2.0 * rt_ln2_298, 4),
            "sprint3_ts_r08w1_already_uses_sigma2_H2O": abs(r08_dg_json - r08_dg_sig2) < 0.005,
            "exp22_TS_R11_dG_dag_1M_json": r11_dg_json,
            "exp22_TS_R11_recomp_with_CH2O_sigma2": round(r11_dg_sig2, 4),
            "exp22_TS_R11_recomp_with_CH2O_sigma1": round(r11_dg_sig1, 4),
            "exp22_TS_R11_already_uses_sigma2_CH2O": abs(r11_dg_json - r11_dg_sig2) < 0.005,
            "ch2o_sigma_ideal": int(ch2o_v["sigma_ideal"]),
        },
        "safdi_s1_sign_finding": (
            "IMPORTANT AUDIT CATCH: Safdi S1 flagged adding +RT ln(2) to dG‡ of TS_F1_enol_w1 and "
            "TS_R08_taut assuming PySCF C1 (sigma=1) had been used. Direct JSON provenance checks prove "
            "all three TS files (exp22_s1_ts_f1_r08taut.json H2O G_corr=0.00643151 Ha, "
            "sprint3_ts_r08w1.json rot_sym=2, exp22_s1_irc_r11_r08.json CH2O rot_sym=2) ALREADY applied "
            "exact sigma_ideal=2. Adding +RT ln(2) on top reverts H2O to uncorrected C1 (sigma=1), doubling "
            "t1/2 from 2.17e+13 -> 4.34e+13 yr (TS_F1_enol_w1) and 0.086 -> 0.173 us (TS_R08_taut). "
            "Both exact sigma=2 and conservative sigma=1 (+RT ln 2) bounds are reported side-by-side."
        ),
        "raw_vs_sigma2_comparisons": comparisons,
    }


def _build_safdi_s1_disclosures(raw: dict[str, Any], sigma2_audit: dict[str, Any]) -> dict[str, Any]:
    val_rxns = {r["id"]: r for r in raw["exp22_valleys"]["reactions"]}
    ts_data = raw["exp22_ts_f1_r08taut"]
    r08_data = raw["sprint3_ts_r08w1"]
    r11_irc = raw["exp22_irc_r11_r08"]["reactions"]["TS_R11_strecker_uncat"]

    # 1. Anion SVPD -> TZVPD spreads
    anion_spreads = {}
    exceeds_0p5 = []
    for rid, rxn in val_rxns.items():
        if rxn.get("svpd_vs_tzvpd_spread_kcal_mol") is not None:
            sp = float(rxn["svpd_vs_tzvpd_spread_kcal_mol"])
            anion_spreads[rid] = {
                "label": rxn["label"],
                "dE_SVPD_kcal_mol": rxn["dE_SVPD_kcal_mol"],
                "dE_TZVPD_kcal_mol": rxn["dE_TZVPD_kcal_mol"],
                "svpd_minus_tzvpd_kcal_mol": sp,
                "exceeds_0p5_rubric_threshold": abs(sp) > 0.5,
            }
            if abs(sp) > 0.5:
                exceeds_0p5.append(rid)

    # 2. Neutral SVP -> TZVP BSSE jumps
    f1_b = ts_data["barriers_vs_separated"]["TS_F1_enol_w1"]
    r08t_b = ts_data["barriers_vs_separated"]["TS_R08_taut"]
    r08w_p = r08_data["separated_monomer_kinetics_partial"]["298.15K"]
    r11_bs = r11_irc["basis_shift_svp_to_tzvp_eps78p4_kcal_mol"]
    bsse_jumps = {
        "TS_R08_taut": {
            "dE_SVP_kcal_mol": f"{r08t_b['dE_elec_svp_eps78p4_kcal_mol']:.4f}",
            "dE_TZVP_kcal_mol": f"{r08t_b['dE_elec_tzvp_eps78p4_kcal_mol']:.4f}",
            "tzvp_minus_svp_kcal_mol": round(
                r08t_b["dE_elec_tzvp_eps78p4_kcal_mol"] - r08t_b["dE_elec_svp_eps78p4_kcal_mol"], 4
            ),
            "note": "Sign flip from spurious negative SVP barrier (-4.399) to positive TZVP (+4.841).",
        },
        "TS_F1_enol_w1": {
            "dE_SVP_kcal_mol": f"{f1_b['dE_elec_svp_eps78p4_kcal_mol']:.4f}",
            "dE_TZVP_kcal_mol": f"{f1_b['dE_elec_tzvp_eps78p4_kcal_mol']:.4f}",
            "tzvp_minus_svp_kcal_mol": round(
                f1_b["dE_elec_tzvp_eps78p4_kcal_mol"] - f1_b["dE_elec_svp_eps78p4_kcal_mol"], 4
            ),
        },
        "TS_R08_w1_BUG_S3_02": {
            "dE_SVP_kcal_mol": f"{r08w_p['dE_el_sep_svp_kcal_mol']:.4f}",
            "dE_TZVP_kcal_mol": f"{r08w_p['dE_el_sep_tzvp_kcal_mol']:.4f}",
            "tzvp_minus_svp_kcal_mol": round(
                r08w_p["dE_el_sep_tzvp_kcal_mol"] - r08w_p["dE_el_sep_svp_kcal_mol"], 4
            ),
            "bug_id": "BUG-S3-02",
        },
        "TS_R11_strecker_uncat_sep": {
            "dE_SVP_kcal_mol": f"{r11_bs['dE_el_sep_svp']:.4f}",
            "dE_TZVP_kcal_mol": f"{r11_bs['dE_el_sep_tzvp']:.4f}",
            "tzvp_minus_svp_kcal_mol": float(r11_bs["sep_tzvp_minus_svp"]),
        },
        "TS_R11_strecker_uncat_complex": {
            "dE_SVP_kcal_mol": f"{r11_bs['dE_el_complex_svp']:.4f}",
            "dE_TZVP_kcal_mol": f"{r11_bs['dE_el_complex_tzvp']:.4f}",
            "tzvp_minus_svp_kcal_mol": float(r11_bs["complex_tzvp_minus_svp"]),
        },
    }

    # 4. Cross-tier TZVP vs TZVPD gaps on neutral reactions
    cann_n = val_rxns["R9_cannizzaro_neutral"]
    form_n = val_rxns["R_net_formose"]
    cross_tier = {
        "R9_cannizzaro_neutral_TZVPD_minus_TZVP_kcal_mol": round(
            cann_n["dE_TZVPD_kcal_mol"] - cann_n["dE_TZVP_kcal_mol"], 4
        ),
        "R_net_formose_TZVPD_minus_TZVP_kcal_mol": round(
            form_n["dE_TZVPD_kcal_mol"] - form_n["dE_TZVP_kcal_mol"], 4
        ),
    }

    return {
        "status": "ALL_4_DISCLOSURES_RECORDED_AND_CLOSED",
        "D1_anion_SVPD_to_TZVPD_spreads": {
            "rubric_max_kcal_mol": 0.5,
            "reactions": anion_spreads,
            "exceeding_0p5_kcal_mol": exceeds_0p5,
            "mitigation": "Use def2-TZVPD SPs (never SVPD-only) for every anionic reaction free energy.",
        },
        "D2_neutral_SVP_to_TZVP_BSSE_jumps": {
            "transitions": bsse_jumps,
            "mitigation": "Zero bare def2-SVP barriers permitted in Rung 4 ODEs; all ODE barriers use def2-TZVP//def2-SVP.",
        },
        "D3_H2O_sigma_ideal_2_symmetry_audit": sigma2_audit,
        "D4_TS_R11_RC_force_and_cross_tier_gap": {
            "TS_R11_RC_endpoint_n_imag": int(r11_irc["reactant"]["n_imag"]),
            "TS_R11_RC_min_real_freq_cm1": float(r11_irc["reactant"]["min_real_freq_cm1"]),
            "TS_R11_RC_max_force_eV_A": float(r11_irc["reactant"]["max_force_eV_A"]),
            "TS_R11_PC_max_force_eV_A": float(r11_irc["product"]["max_force_eV_A"]),
            "rubric_preferred_max_force_eV_A": 0.03,
            "TS_R11_RC_exceeds_0p03_preferred": float(r11_irc["reactant"]["max_force_eV_A"]) > 0.03,
            "caveat_rc_force": r11_irc["caveat_rc_force"],
            "cross_tier_neutral_TZVP_vs_TZVPD_gaps": cross_tier,
        },
    }


def _build_exp22_rate_set(
    raw: dict[str, Any],
    ts8_anchor: dict[str, Any],
    sigma2_audit: dict[str, Any],
    *,
    temp_k: float,
    eps_tag: str,  # "eps_78p4" or "eps_60p9"
    h2o_sigma_mode: str = "sigma2_ideal",
    dg_formose_exploratory_rd: float = 20.0,
    dg_tar_exploratory: float = 26.0,
    mask_enabled: bool = True,
    anchor_r_net_formose: bool = False,
    disable_unverified_reactions: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Construct exact detailed-balance (k_fwd, k_rev, Keq_1M) using exp22 PySCF JSONs."""
    val_rxns = {r["id"]: r for r in raw["exp22_valleys"]["reactions"]}
    r11 = raw["exp22_irc_r11_r08"]["reactions"]["TS_R11_strecker_uncat"]
    r08_data = raw["sprint3_ts_r08w1"]

    rt = R_KCAL * temp_k
    rt_ln_w = rt * math.log(WATER_M)
    k_diff = qc.water_diffusion_k_bimol(temp_k)
    temp_key = "298.15K" if abs(temp_k - 298.15) < 1e-6 else "353.15K"
    dg_val_key = (
        "dG_rxn_1M_298K_eps78p4_kcal_mol"
        if temp_key == "298.15K"
        else ("dG_rxn_1M_353K_eps60p9_kcal_mol" if eps_tag == "eps_60p9" else "dG_rxn_1M_353K_eps78p4_kcal_mol")
    )

    # Verified valley reaction dG_1M (kcal/mol)
    dg_r1_cl = (
        ts8_anchor["dG_rxn_cluster_298K_kcal_mol"]
        if temp_key == "298.15K"
        else ts8_anchor["dG_rxn_cluster_353K_kcal_mol"]
    )
    dg_rxn_1m: dict[str, float] = {
        "R1_hyd": dg_r1_cl + rt_ln_w,
        "R6_R08_w1": float(val_rxns["R6_R08_w1"][dg_val_key]),
        "R7_R08_taut": float(val_rxns["R7_R08_taut"][dg_val_key]),
        "R9_cannizzaro": float(val_rxns["R9_cannizzaro_neutral"][dg_val_key]),
    }

    r11_dg_key = (
        "tzvp_78p4_298K"
        if temp_key == "298.15K"
        else ("tzvp_60p9_353K" if eps_tag == "eps_60p9" else "tzvp_78p4_353K")
    )
    dg_rxn_1m["R8_R11_strecker"] = float(r11["dG_rxn_separated_1M_kcal_mol"][r11_dg_key])

    # Exploratory steps for species still pending in exp22_s1_valleys.json
    dg_net_formose_pyscf = float(val_rxns["R_net_formose"][dg_val_key])
    if anchor_r_net_formose:
        # Preserve R2=+4.0 uphill enolization, R4=-4.5, R5=-0.5, solve R3 so sum == verified 2 CH2O -> C2
        dg_rxn_1m["R2_enol"] = 4.0
        dg_rxn_1m["R4_aldol2"] = -4.5
        dg_rxn_1m["R5_retro"] = -0.5
        dg_rxn_1m["R3_aldol1"] = dg_net_formose_pyscf - (4.0 - 4.5 - 0.5)
    else:
        dg_rxn_1m["R2_enol"] = 4.0
        dg_rxn_1m["R3_aldol1"] = -13.0
        dg_rxn_1m["R4_aldol2"] = -8.5
        dg_rxn_1m["R5_retro"] = -0.5
    dg_rxn_1m["R10_mgx_tar"] = -10.0
    dg_rxn_1m["R11_c5_tar"] = -9.0

    # Sigma mode key lookup
    s_key = "sigma2_ideal_exact" if h2o_sigma_mode == "sigma2_ideal" else "sigma1_raw_C1_equiv_plus_RTln2_on_dGdag"
    t_eps_key = f"{temp_k:.2f}K_{eps_tag}"

    # Extract verified barriers
    f1_blk = sigma2_audit["raw_vs_sigma2_comparisons"]["TS_F1_enol_w1"][t_eps_key][s_key]
    r08t_blk = sigma2_audit["raw_vs_sigma2_comparisons"]["TS_R08_taut"][t_eps_key][s_key]

    # R1_hyd (Rung 3 TS8 verified IRC)
    if temp_key == "298.15K":
        kappa_r1 = ts8_anchor["kappa_eckart_298K"]
    else:
        kappa_r1 = r4k.kappa_wigner(temp_k, ts8_anchor["imag_freq_cm1"])
    k1_r1_pseudo = r4k.k_eyring(ts8_anchor["dG_dag_cluster_298K_kcal_mol"], temp_k, order=1, kappa=kappa_r1)

    # R6_R08_w1 (sprint3_ts_r08w1.json; eps=78.4 only — disclosed!)
    r08w_blk = r08_data["separated_monomer_kinetics_partial"][temp_key]
    dg_dag_r08w_55p5m = float(r08w_blk["dG_dag_sep_55p5M_tzvp_rrho_kcal_mol"])
    kap_r08w = float(r08w_blk["kappa_wigner"])
    r08w_eps_note = "exact_eps78.4" if eps_tag == "eps_78p4" else "reused_eps78.4_SP_no_eps60.9_in_sprint3_json"
    if h2o_sigma_mode == "sigma1_raw_C1":
        # Revert 2 H2O reactants from sigma=2 back to C1 sigma=1 (+2 RT ln 2)
        dg_dag_r08w_55p5m += 2.0 * rt * math.log(2.0)

    # R8_R11_strecker (IRC-verified!)
    if temp_key == "298.15K":
        r11_blk = r11["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
    elif eps_tag == "eps_60p9":
        r11_blk = r11["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
    else:
        r11_blk = r11["kinetics_tzvp_eps78p4"]["by_temperature"]["353.15K"]
    dg_dag_r11_1m = float(r11_blk["separated_multimolecular"]["dG_dag_1M_rrho_kcal_mol"])
    kap_r11 = float(r11_blk["kappa_eckart"])
    if h2o_sigma_mode == "sigma1_raw_C1":
        # CH2O also has sigma_ideal=2
        dg_dag_r11_1m += rt * math.log(2.0)

    n_r = len(REACTIONS)
    k_fwd = np.zeros(n_r, dtype=np.float64)
    k_rev = np.zeros(n_r, dtype=np.float64)
    keq = np.zeros(n_r, dtype=np.float64)
    dg_dag_eff_map: dict[str, float | None] = {}
    max_db_rel_err = 0.0

    verified_set = {"R1_hyd", "R2_enol", "R6_R08_w1", "R7_R08_taut", "R8_R11_strecker"}

    for j, rxn in enumerate(REACTIONS):
        rid = rxn.rxn_id
        order_f = int(REACT_SUM[j])
        keq[j] = r4k.keq_1m(dg_rxn_1m[rid], temp_k)

        if disable_unverified_reactions and rid not in verified_set:
            k_fwd[j] = 0.0
            k_rev[j] = 0.0
            dg_dag_eff_map[rid] = None
            continue

        if rid == "R1_hyd":
            if not mask_enabled:
                k_fwd[j] = 0.0
                k_rev[j] = 0.0
                dg_dag_eff_map[rid] = None
                continue
            kf = r4k.apply_diff_cap(k1_r1_pseudo / WATER_M, k_diff, order=2)
            dg_dag_eff_map[rid] = ts8_anchor["dG_dag_cluster_298K_kcal_mol"]
        elif rid == "R2_enol":
            dg_eff = float(f1_blk["dG_dag_eff_55p5M_kcal_mol"])
            kf = r4k.k_eyring(dg_eff, temp_k, order=1, kappa=float(f1_blk["kappa_wigner"]))
            dg_dag_eff_map[rid] = dg_eff
        elif rid == "R6_R08_w1":
            k1_act = r4k.k_eyring(dg_dag_r08w_55p5m, temp_k, order=1, kappa=kap_r08w)
            kf = r4k.apply_diff_cap(k1_act / WATER_M, k_diff, order=2)
            dg_dag_eff_map[rid] = round(dg_dag_r08w_55p5m, 4)
        elif rid == "R7_R08_taut":
            dg_eff = float(r08t_blk["dG_dag_eff_55p5M_kcal_mol"])
            kf = r4k.k_eyring(dg_eff, temp_k, order=1, kappa=float(r08t_blk["kappa_wigner"]))
            dg_dag_eff_map[rid] = dg_eff
        elif rid == "R8_R11_strecker":
            kf = r4k.apply_diff_cap(
                r4k.k_eyring(dg_dag_r11_1m, temp_k, order=2, kappa=kap_r11), k_diff, order=2
            )
            dg_dag_eff_map[rid] = round(dg_dag_r11_1m, 4)
        elif rid == "R9_cannizzaro":
            k2 = r4k.k_eyring(dg_tar_exploratory, temp_k, order=2, kappa=1.0)
            kf = r4k.apply_diff_cap(k2 / WATER_M, k_diff, order=3)
            dg_dag_eff_map[rid] = dg_tar_exploratory
        elif rid in ("R3_aldol1", "R4_aldol2"):
            dg_b = max(10.0, dg_formose_exploratory_rd - 4.0)
            kf = r4k.apply_diff_cap(r4k.k_eyring(dg_b, temp_k, order=2, kappa=1.0), k_diff, order=2)
            dg_dag_eff_map[rid] = dg_b
        elif rid == "R5_retro":
            kf = r4k.k_eyring(dg_formose_exploratory_rd, temp_k, order=1, kappa=1.0)
            dg_dag_eff_map[rid] = dg_formose_exploratory_rd
        elif rid == "R10_mgx_tar":
            kf = r4k.k_eyring(dg_tar_exploratory, temp_k, order=1, kappa=1.0)
            dg_dag_eff_map[rid] = dg_tar_exploratory
        elif rid == "R11_c5_tar":
            kf = r4k.apply_diff_cap(r4k.k_eyring(dg_tar_exploratory, temp_k, order=2, kappa=1.0), k_diff, order=2)
            dg_dag_eff_map[rid] = dg_tar_exploratory
        else:
            raise ValueError(f"Unhandled rxn_id: {rid}")

        k_fwd[j] = kf
        k_rev[j] = kf / keq[j] if keq[j] > 0.0 else 0.0
        if kf > 0.0 and k_rev[j] > 0.0:
            rel_err = abs((k_fwd[j] / k_rev[j]) - keq[j]) / keq[j]
            max_db_rel_err = max(max_db_rel_err, rel_err)

    keq_hyd_eff = keq[RXN_IDX["R1_hyd"]] * WATER_M if mask_enabled else 0.0
    free_ch2o_frac = 1.0 / (1.0 + keq_hyd_eff)

    meta = {
        "temp_k": temp_k,
        "eps_tag": eps_tag,
        "eps_water_ref_T": round(qc.water_dielectric_ref(temp_k), 2),
        "pKw": round(qc.water_pkw(temp_k), 4),
        "oh_M_at_pH7": qc.oh_molarity_from_ph(7.0, temp_k),
        "h2o_sigma_mode": h2o_sigma_mode,
        "r08w_eps_note": r08w_eps_note,
        "mask_enabled": mask_enabled,
        "anchor_r_net_formose": anchor_r_net_formose,
        "disable_unverified_reactions": disable_unverified_reactions,
        "free_ch2o_eq_fraction": free_ch2o_frac,
        "hydrated_ch2o_eq_fraction": 1.0 - free_ch2o_frac,
        "max_detailed_balance_rel_err": max_db_rel_err,
        "dg_rxn_1m_kcal_mol": {k: round(v, 4) for k, v in dg_rxn_1m.items()},
        "dg_dag_eff_kcal_mol": dg_dag_eff_map,
        "dg_net_2CH2OH2_to_C2_2H2O_kcal_mol": round(
            sum(dg_rxn_1m[r] for r in ("R2_enol", "R3_aldol1", "R4_aldol2", "R5_retro")) - 2.0 * dg_r1_cl, 4
        ),
        "dg_net_pyscf_2CH2OH2_to_C2_2H2O_kcal_mol": round(dg_net_formose_pyscf - 2.0 * dg_r1_cl, 4),
        "k_fwd_dict": {REACTIONS[j].rxn_id: float(k_fwd[j]) for j in range(n_r)},
        "k_rev_dict": {REACTIONS[j].rxn_id: float(k_rev[j]) for j in range(n_r)},
    }
    return k_fwd, k_rev, keq, meta


def _run_radau(
    k_fwd: np.ndarray,
    k_rev: np.ndarray,
    meta: dict[str, Any],
    *,
    ch2o_0: float = 0.1,
    c2_0: float = 1.0e-4,
    hcn_0: float = 0.1,
    t_end_s: float = 1.0e6,
    n_eval: int = 80,
    pre_equilibrate_ch2o: bool = True,
) -> dict[str, Any]:
    y0 = np.zeros(len(SPECIES), dtype=np.float64)
    y0[IDX["H2O"]] = WATER_M
    y0[IDX["C2"]] = c2_0
    y0[IDX["HCN"]] = hcn_0
    if meta["mask_enabled"] and pre_equilibrate_ch2o:
        f_free = meta["free_ch2o_eq_fraction"]
        ch2o_free = ch2o_0 * f_free
        ch2oh2 = ch2o_0 * (1.0 - f_free)
        y0[IDX["CH2O"]] = ch2o_free
        y0[IDX["CH2(OH)2"]] = ch2oh2
        y0[IDX["H2O"]] = WATER_M - ch2oh2
    else:
        y0[IDX["CH2O"]] = ch2o_0

    rhs, jac, fluxes = r4k._make_rhs_and_fluxes(k_fwd, k_rev, dilution_s_inv=0.0, y_feed=None)
    t_min = min(1.0e-4, t_end_s * 1.0e-8)
    t_eval = np.concatenate(([0.0], np.geomspace(t_min, t_end_s, n_eval - 1)))

    sol = solve_ivp(
        rhs,
        (0.0, t_end_s),
        y0,
        method="Radau",
        jac=jac,
        t_eval=t_eval,
        rtol=1.0e-10,
        atol=1.0e-15,
    )
    if not sol.success:
        raise RuntimeError(f"Radau integration failed (t_end={t_end_s:.2e}): {sol.message}")

    y_mat = sol.y
    e0 = ELEMENT_MATRIX @ y0
    e_t = ELEMENT_MATRIX @ y_mat
    max_atom_drift_M = float(np.max(np.abs(e_t - e0[:, None])))

    y_end = np.maximum(y_mat[:, -1], 0.0)
    rf0, rr0 = fluxes(y0)
    rnet0 = rf0 - rr0
    rf_end, rr_end = fluxes(y_end)
    rnet_end = rf_end - rr_end

    # Compute exact initial turnover half-lives from instantaneous fluxes
    c2_tot_end = float(y_end[IDX["C2"]] + y_end[IDX["C2_enol"]])
    c2_tot_arr = np.maximum(y_mat[IDX["C2"]] + y_mat[IDX["C2_enol"]], 0.0)
    doublings_c2 = math.log2(max(float(np.max(c2_tot_arr)) / max(c2_0, 1e-30), 1e-30))
    ch2o_tot_end = float(y_end[IDX["CH2O"]] + y_end[IDX["CH2(OH)2"]])

    return {
        "t_end_s": t_end_s,
        "t_end_human": human_time(t_end_s),
        "max_atom_drift_M": max_atom_drift_M,
        "max_detailed_balance_rel_err": meta["max_detailed_balance_rel_err"],
        "initial_M": {sp: float(y0[IDX[sp]]) for sp in SPECIES if y0[IDX[sp]] > 0.0},
        "final_M": {sp: float(y_end[IDX[sp]]) for sp in SPECIES},
        "C2_tot_end_M": c2_tot_end,
        "C2_doublings_max": doublings_c2,
        "CH2O_tot_consumed_frac": 1.0 - (ch2o_tot_end / ch2o_0),
        "HCN_consumed_frac": 1.0 - float(y_end[IDX["HCN"]] / hcn_0) if hcn_0 > 0.0 else 0.0,
        "HCONH2_formed_M": float(y_end[IDX["HCONH2"]]),
        "HOCH2CN_formed_M": float(y_end[IDX["HOCH2CN"]]),
        "HCOOH_formed_M": float(y_end[IDX["HCOOH"]]),
        "MGX_formed_M": float(y_end[IDX["MGX"]]),
        "C5_tar_formed_M": float(y_end[IDX["C5_tar"]]),
        "initial_net_flux_M_s": {REACTIONS[j].rxn_id: float(rnet0[j]) for j in range(len(REACTIONS))},
        "final_net_flux_M_s": {REACTIONS[j].rxn_id: float(rnet_end[j]) for j in range(len(REACTIONS))},
    }


def _run_fast_catalyst_disequilibrium_check(raw: dict[str, Any], ts8_anchor: dict[str, Any], sigma2_audit: dict[str, Any]) -> dict[str, Any]:
    """Compare exploratory -18 kcal/mol vs PySCF-verified R_net_formose (-8.8479 kcal/mol)."""
    results = {}
    for label, anchored in (
        ("exploratory_net_2CH2O_to_C2_minus18p0", False),
        ("pyscf_verified_R_net_formose_minus8p85", True),
    ):
        # Override R2_enol to fast catalyzed barrier (18-20 kcal/mol) to isolate THERMODYNAMIC driving force
        k_fwd, k_rev, keq, meta = _build_exp22_rate_set(
            raw,
            ts8_anchor,
            sigma2_audit,
            temp_k=298.15,
            eps_tag="eps_78p4",
            dg_formose_exploratory_rd=20.0,
            dg_tar_exploratory=26.0,
            mask_enabled=True,
            anchor_r_net_formose=anchored,
        )
        # Replace R2_enol with hypothetical catalyzed barrier 20 kcal/mol ONLY for thermodynamic sensitivity test
        dg_r2_cat = 20.0
        k_fwd_c = k_fwd.copy()
        k_rev_c = k_rev.copy()
        j_r2 = RXN_IDX["R2_enol"]
        k_fwd_c[j_r2] = r4k.k_eyring(dg_r2_cat, 298.15, order=1, kappa=1.0)
        k_rev_c[j_r2] = k_fwd_c[j_r2] / keq[j_r2]
        meta_c = dict(meta)
        sim = _run_radau(k_fwd_c, k_rev_c, meta_c, ch2o_0=0.1, c2_0=1e-4, hcn_0=0.0, t_end_s=1.0e6, n_eval=120)
        # Also test with tar suppressed (dg_tar=35) to see pure formose equilibrium limit
        k_fwd_nt, k_rev_nt, keq_nt, meta_nt = _build_exp22_rate_set(
            raw,
            ts8_anchor,
            sigma2_audit,
            temp_k=298.15,
            eps_tag="eps_78p4",
            dg_formose_exploratory_rd=20.0,
            dg_tar_exploratory=35.0,
            mask_enabled=True,
            anchor_r_net_formose=anchored,
        )
        k_fwd_nt[j_r2] = r4k.k_eyring(dg_r2_cat, 298.15, order=1, kappa=1.0)
        k_rev_nt[j_r2] = k_fwd_nt[j_r2] / keq_nt[j_r2]
        sim_nt = _run_radau(k_fwd_nt, k_rev_nt, meta_nt, ch2o_0=0.1, c2_0=1e-4, hcn_0=0.0, t_end_s=1.0e6, n_eval=120)
        results[label] = {
            "mode": "HYPOTHETICAL_CATALYZED_THERMO_CHECK_NOT_VERIFIED_BARRIERS",
            "dG_net_2CH2O_to_C2_1M_kcal_mol": round(sum(meta["dg_rxn_1m_kcal_mol"][r] for r in ("R2_enol", "R3_aldol1", "R4_aldol2", "R5_retro")), 4),
            "dG_net_2CH2OH2_to_C2_2H2O_kcal_mol": meta["dg_net_2CH2OH2_to_C2_2H2O_kcal_mol"],
            "with_exploratory_tar_26kcal": {
                "C2_tot_end_M": sim["C2_tot_end_M"],
                "C2_doublings_max": round(sim["C2_doublings_max"], 4),
                "CH2O_consumed_frac": round(sim["CH2O_tot_consumed_frac"], 5),
                "max_atom_drift_M": sim["max_atom_drift_M"],
            },
            "with_tar_suppressed_35kcal": {
                "C2_tot_end_M": sim_nt["C2_tot_end_M"],
                "C2_doublings_max": round(sim_nt["C2_doublings_max"], 4),
                "CH2O_consumed_frac": round(sim_nt["CH2O_tot_consumed_frac"], 5),
                "max_atom_drift_M": sim_nt["max_atom_drift_M"],
            },
        }
    return results


def _build_coverage_and_exit_gate(
    raw: dict[str, Any],
    ts8_anchor: dict[str, Any],
    safdi: dict[str, Any],
    max_atom_drift_M: float,
    max_db_rel_err: float,
) -> dict[str, Any]:
    val_rxns = {r["id"]: r for r in raw["exp22_valleys"]["reactions"]}
    rubric = raw["rubric"]
    thr = rubric["pass_thresholds"]

    barrier_map = {
        "R1_hyd": ("VERIFIED_PYSCF_IRC", "results/rung3_quantum_hill_referee/scorecard.json", "TS8_CH2O_3H2O_w2"),
        "R2_enol": ("VERIFIED_PYSCF_TS_ONLY_IRC_PENDING", "results/rung4_self_copying_loop/exp22_s1_ts_f1_r08taut.json", "TS_F1_enol_w1 (neutral water-cat channel; OH-/Mg2+ pending)"),
        "R3_aldol1": ("EXPLORATORY_PARAMETRIC_SWEEP", "none", "pending_TS_F2_aldol"),
        "R4_aldol2": ("EXPLORATORY_PARAMETRIC_SWEEP", "none", "pending_TS_F3_aldol"),
        "R5_retro": ("EXPLORATORY_PARAMETRIC_SWEEP", "none", "pending_TS_F5_retro_aldol_C4 (HF seed n_imag=3)"),
        "R6_R08_w1": ("VERIFIED_PYSCF_TS_ONLY_IRC_PENDING", "results/rung4_self_copying_loop/sprint3_ts_r08w1.json", "TS_R08_w1 (BUG-S3-02 BSSE +14.54; eps=60.9 SP pending)"),
        "R7_R08_taut": ("VERIFIED_PYSCF_TS_ONLY_IRC_PENDING", "results/rung4_self_copying_loop/exp22_s1_ts_f1_r08taut.json", "TS_R08_taut"),
        "R8_R11_strecker": ("VERIFIED_PYSCF_IRC", "results/rung4_self_copying_loop/exp22_s1_irc_r11_r08.json", "TS_R11_strecker_uncat (RC maxF=0.0753 eV/A caveat)"),
        "R9_cannizzaro": ("EXPLORATORY_PARAMETRIC_SWEEP", "none", "pending_TS_R09_cannizzaro_anion (HF seed n_imag=3)"),
        "R10_mgx_tar": ("EXPLORATORY_PARAMETRIC_SWEEP", "none", "pending_TS_R10_mgx_dehyd_w1 (HF seed n_imag=5)"),
        "R11_c5_tar": ("EXPLORATORY_PARAMETRIC_SWEEP", "none", "pending_TS_C5_tar"),
    }
    thermo_map = {
        "R1_hyd": ("VERIFIED_PYSCF_CLUSTER_VALLEY", "results/rung3_quantum_hill_referee/scorecard.json"),
        "R2_enol": ("EXPLORATORY_THERMO_ESTIMATE", "Z_enediol pending in exp22_s1_valleys.json"),
        "R3_aldol1": ("EXPLORATORY_THERMO_ESTIMATE", "C3 pending; R_net_formose verified=-8.8479 kcal/mol"),
        "R4_aldol2": ("EXPLORATORY_THERMO_ESTIMATE", "C3/C4 pending"),
        "R5_retro": ("EXPLORATORY_THERMO_ESTIMATE", "C4 pending"),
        "R6_R08_w1": ("VERIFIED_PYSCF_VALLEY", "results/rung4_self_copying_loop/exp22_s1_valleys.json"),
        "R7_R08_taut": ("VERIFIED_PYSCF_VALLEY", "results/rung4_self_copying_loop/exp22_s1_valleys.json"),
        "R8_R11_strecker": ("VERIFIED_PYSCF_VALLEY", "results/rung4_self_copying_loop/exp22_s1_irc_r11_r08.json"),
        "R9_cannizzaro": ("VERIFIED_PYSCF_VALLEY", "results/rung4_self_copying_loop/exp22_s1_valleys.json"),
        "R10_mgx_tar": ("EXPLORATORY_THERMO_ESTIMATE", "MGX/C3 pending"),
        "R11_c5_tar": ("EXPLORATORY_THERMO_ESTIMATE", "C4/C5 pending"),
    }

    rows = []
    n_irc = 0
    n_ts_any = 0
    n_thermo = 0
    for rxn in REACTIONS:
        b_status, b_src, b_note = barrier_map[rxn.rxn_id]
        t_status, t_src = thermo_map[rxn.rxn_id]
        spin_chk = qc.verify_reaction_spin_balance(
            [0] * len(rxn.reactants), 0, [0] * len(rxn.products)
        )
        assert spin_chk["spin_ok"], f"Spin check failed for {rxn.rxn_id}"
        if b_status == "VERIFIED_PYSCF_IRC":
            n_irc += 1
            n_ts_any += 1
        elif b_status == "VERIFIED_PYSCF_TS_ONLY_IRC_PENDING":
            n_ts_any += 1
        if t_status.startswith("VERIFIED_"):
            n_thermo += 1
        rows.append({
            "rxn_id": rxn.rxn_id,
            "equation": rxn.equation,
            "role": rxn.role,
            "barrier_status": b_status,
            "barrier_source": b_src,
            "barrier_note": b_note,
            "thermo_status": t_status,
            "thermo_source": t_src,
            "clebsch_gordan_spin_ok": spin_chk["spin_ok"],
        })

    n_valleys_ok = int(raw["exp22_valleys"]["n_valleys_verified_n_imag_0"])
    n_valleys_tot = int(raw["exp22_valleys"]["n_valleys_total"])
    criteria = {
        "valleys_n_imag_0_min_10": {
            "required": thr["min_verified_valleys_n_imag_0"],
            "actual": n_valleys_ok,
            "total": n_valleys_tot,
            "passed": n_valleys_ok >= thr["min_verified_valleys_n_imag_0"],
        },
        "verified_irc_ts_min_8": {
            "required": thr["min_verified_irc_ts_runs"],
            "actual": n_irc,
            "ts_any_including_irc_pending": n_ts_any,
            "passed": n_irc >= thr["min_verified_irc_ts_runs"],
        },
        "all_11_ode_barriers_pyscf_verified": {
            "required": len(REACTIONS),
            "actual_ts_any": n_ts_any,
            "actual_irc": n_irc,
            "passed": n_irc == len(REACTIONS),
        },
        "ccsdt_ts_cross_checks_min_2": {
            "required": thr["min_ccsdt_ts_cross_checks"],
            "actual_ingested_in_this_script": 0,
            "note": "Deferred to sibling Sprint #2 CCSD(T) worker; not yet ingested.",
            "passed": False,
        },
        "anion_svpd_tzvpd_spread_max_0p5": {
            "required_max_kcal_mol": thr["anion_svpd_tzvpd_spread_kcal_mol_max"],
            "n_exceeding": len(safdi["D1_anion_SVPD_to_TZVPD_spreads"]["exceeding_0p5_kcal_mol"]),
            "exceeding_ids": safdi["D1_anion_SVPD_to_TZVPD_spreads"]["exceeding_0p5_kcal_mol"],
            "note": "Resolved by mandatory def2-TZVPD SPs; bare SVPD fails threshold on 3 anion steps.",
            "passed": False,
        },
        "ode_max_atom_drift_M_lt_1e-11": {
            "required_max": thr["ode_max_atom_drift_M"],
            "actual": max_atom_drift_M,
            "passed": max_atom_drift_M < thr["ode_max_atom_drift_M"],
        },
        "detailed_balance_rel_err_lt_1e-12": {
            "required_max": thr["detailed_balance_rel_err_max"],
            "actual": max_db_rel_err,
            "passed": max_db_rel_err < thr["detailed_balance_rel_err_max"],
        },
        "ts8_log10_tau_dex_err_lt_0p05": {
            "required_max": thr["eyring_ts8_log10_tau_dex_err_max"],
            "actual": ts8_anchor["log10_tau_dex_err"],
            "passed": ts8_anchor["passed_0p05_dex"],
        },
        "ode_net_replication_gain_gt_1": {
            "required_min": thr["ode_net_replication_gain_min"],
            "actual_at_pH7_verified_neutral_TS_F1": 0.0,
            "passed": False,
        },
        "offline_3d_html_toy": {
            "required_min_bytes": thr["toy_html_min_bytes"],
            "passed": False,
        },
    }

    return {
        "n_total_ode_reactions": len(REACTIONS),
        "n_irc_verified_barriers": n_irc,
        "n_ts_any_barriers_including_neutral_R2": n_ts_any,
        "n_ts_any_barriers_excluding_neutral_R2": n_ts_any - 1,
        "n_exploratory_barriers": len(REACTIONS) - n_ts_any,
        "n_verified_thermo_ode_reactions": n_thermo,
        "net_formose_valley_verified": "R_net_formose" in val_rxns,
        "coverage_fraction_irc": f"{n_irc}/{len(REACTIONS)}",
        "coverage_fraction_ts_with_neutral_R2": f"{n_ts_any}/{len(REACTIONS)}",
        "coverage_fraction_ts_without_neutral_R2": f"{n_ts_any - 1}/{len(REACTIONS)}",
        "overall_run_mode": "EXPLORATORY_PARAMETRIC_SWEEP_WITH_5_OF_11_DFT_BARRIERS",
        "exit_gate_eligible": False,
        "exit_gate_passed": False,
        "criteria": criteria,
        "reaction_provenance": rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    # Confirm exact stoichiometric element conservation matrix at runtime
    r4k.build_stoich_matrix()

    raw = _load_all_exp22_inputs(REPO_ROOT)
    ts8_anchor = _extract_ts8_anchor(raw["r3_scorecard"])
    sigma2_audit = _build_sigma2_audit(raw)
    safdi = _build_safdi_s1_disclosures(raw, sigma2_audit)

    max_atom_drift_all = 0.0
    max_db_err_all = 0.0

    def _track(res: dict[str, Any]) -> dict[str, Any]:
        nonlocal max_atom_drift_all, max_db_err_all
        max_atom_drift_all = max(max_atom_drift_all, float(res["max_atom_drift_M"]))
        max_db_err_all = max(max_db_err_all, float(res["max_detailed_balance_rel_err"]))
        return res

    # -----------------------------------------------------------------------
    # 1. Core "pH 7 Frozen World" Theorem — Neutral Verified Subnetwork
    # -----------------------------------------------------------------------
    frozen_world_runs: dict[str, Any] = {}
    for sigma_mode in ("sigma2_ideal", "sigma1_raw_C1"):
        kf25, kr25, _, m25 = _build_exp22_rate_set(
            raw, ts8_anchor, sigma2_audit,
            temp_k=298.15, eps_tag="eps_78p4", h2o_sigma_mode=sigma_mode,
            mask_enabled=True, disable_unverified_reactions=True,
        )
        # Ambient 1e6 s (11.6 d) and deep-time 1e9 yr (3.156e16 s)
        sim_11d = _track(_run_radau(kf25, kr25, m25, ch2o_0=0.1, c2_0=1e-4, hcn_0=0.1, t_end_s=1.0e6))
        sim_1gyr = _track(_run_radau(kf25, kr25, m25, ch2o_0=0.1, c2_0=1e-4, hcn_0=0.1, t_end_s=1.0e9 * SEC_PER_YEAR))

        # Exact individual pseudo-1st-order turnover half-lives at 0.1 M total CH2O & HCN
        f_free = m25["free_ch2o_eq_fraction"]
        k_hyd_eff = kf25[RXN_IDX["R1_hyd"]] * WATER_M
        k_r2_eff = kf25[RXN_IDX["R2_enol"]]
        k_r08w_eff = kf25[RXN_IDX["R6_R08_w1"]] * WATER_M
        k_r08t_eff = kf25[RXN_IDX["R7_R08_taut"]]
        k_r11_unmasked_0p1 = kf25[RXN_IDX["R8_R11_strecker"]] * 0.1
        k_r11_masked_0p1 = kf25[RXN_IDX["R8_R11_strecker"]] * (0.1 * f_free)

        frozen_world_runs[sigma_mode] = {
            "temperature_K": 298.15,
            "eps": 78.4,
            "free_CH2O_fraction": f_free,
            "hydrated_CH2O_fraction": 1.0 - f_free,
            "half_lives_at_298p15K": {
                "R1_hyd_CH2O_masking": {"t_half_s": math.log(2.0) / k_hyd_eff, "human": human_time(math.log(2.0) / k_hyd_eff)},
                "R2_enol_TS_F1_neutral": {"t_half_s": math.log(2.0) / k_r2_eff, "human": human_time(math.log(2.0) / k_r2_eff)},
                "R6_R08_w1_HCN_hydrolysis": {"t_half_s": math.log(2.0) / k_r08w_eff, "human": human_time(math.log(2.0) / k_r08w_eff)},
                "R7_R08_taut_to_formamide": {"t_half_s": math.log(2.0) / k_r08t_eff, "human": human_time(math.log(2.0) / k_r08t_eff)},
                "R8_R11_strecker_unmasked_0p1M": {"t_half_s": math.log(2.0) / k_r11_unmasked_0p1, "human": human_time(math.log(2.0) / k_r11_unmasked_0p1)},
                "R8_R11_strecker_masked_0p1M_total": {"t_half_s": math.log(2.0) / k_r11_masked_0p1, "human": human_time(math.log(2.0) / k_r11_masked_0p1)},
            },
            "rate_ratio_taut_over_hydrolysis": k_r08t_eff / k_r08w_eff,
            "ode_1e6s_11p6d": sim_11d,
            "ode_1e9yr": sim_1gyr,
        }

    # Unmasked Strecker comparison (0.1 M free CH2O)
    kf_unm, kr_unm, _, m_unm = _build_exp22_rate_set(
        raw, ts8_anchor, sigma2_audit,
        temp_k=298.15, eps_tag="eps_78p4", h2o_sigma_mode="sigma2_ideal",
        mask_enabled=False, disable_unverified_reactions=True,
    )
    sim_unm_1gyr = _track(_run_radau(kf_unm, kr_unm, m_unm, ch2o_0=0.1, c2_0=1e-4, hcn_0=0.1, t_end_s=1.0e9 * SEC_PER_YEAR))

    # -----------------------------------------------------------------------
    # 2. Full 11-Reaction ODE (5 verified + 6 exploratory parametric steps)
    # -----------------------------------------------------------------------
    kf_full, kr_full, _, m_full = _build_exp22_rate_set(
        raw, ts8_anchor, sigma2_audit,
        temp_k=298.15, eps_tag="eps_78p4", h2o_sigma_mode="sigma2_ideal",
        dg_formose_exploratory_rd=20.0, dg_tar_exploratory=26.0,
        mask_enabled=True, anchor_r_net_formose=True, disable_unverified_reactions=False,
    )
    sim_full_11d = _track(_run_radau(kf_full, kr_full, m_full, ch2o_0=0.1, c2_0=1e-4, hcn_0=0.1, t_end_s=1.0e6))
    sim_full_1gyr = _track(_run_radau(kf_full, kr_full, m_full, ch2o_0=0.1, c2_0=1e-4, hcn_0=0.1, t_end_s=1.0e9 * SEC_PER_YEAR))

    # -----------------------------------------------------------------------
    # 3. Dielectric Sensitivity at 353.15 K: eps = 78.4 vs eps = 60.9
    # -----------------------------------------------------------------------
    eps_sens_353k: dict[str, Any] = {}
    for eps_tag in ("eps_78p4", "eps_60p9"):
        kf3, kr3, _, m3 = _build_exp22_rate_set(
            raw, ts8_anchor, sigma2_audit,
            temp_k=353.15, eps_tag=eps_tag, h2o_sigma_mode="sigma2_ideal",
            mask_enabled=True, disable_unverified_reactions=True,
        )
        sim3 = _track(_run_radau(kf3, kr3, m3, ch2o_0=0.1, c2_0=1e-4, hcn_0=0.1, t_end_s=1.0e6 * SEC_PER_YEAR))
        f3 = m3["free_ch2o_eq_fraction"]
        eps_sens_353k[eps_tag] = {
            "eps_used_for_exp22_SPs": 78.4 if eps_tag == "eps_78p4" else 60.9,
            "r08w_eps_note": m3["r08w_eps_note"],
            "free_CH2O_fraction_353K": f3,
            "dg_rxn_1m_kcal_mol": m3["dg_rxn_1m_kcal_mol"],
            "dg_dag_eff_kcal_mol": m3["dg_dag_eff_kcal_mol"],
            "half_lives_353p15K": {
                "R2_enol_TS_F1_neutral": human_time(math.log(2.0) / kf3[RXN_IDX["R2_enol"]]),
                "R6_R08_w1_HCN_hydrolysis": human_time(math.log(2.0) / (kf3[RXN_IDX["R6_R08_w1"]] * WATER_M)),
                "R7_R08_taut_to_formamide": human_time(math.log(2.0) / kf3[RXN_IDX["R7_R08_taut"]]),
                "R8_R11_strecker_unmasked_0p1M": human_time(math.log(2.0) / (kf3[RXN_IDX["R8_R11_strecker"]] * 0.1)),
                "R8_R11_strecker_masked_0p1M_total": human_time(math.log(2.0) / (kf3[RXN_IDX["R8_R11_strecker"]] * 0.1 * f3)),
            },
            "ode_1e6yr": {
                "max_atom_drift_M": sim3["max_atom_drift_M"],
                "HCONH2_formed_M": sim3["HCONH2_formed_M"],
                "HOCH2CN_formed_M": sim3["HOCH2CN_formed_M"],
                "C2_tot_end_M": sim3["C2_tot_end_M"],
            },
        }

    # Exact shifts (60.9 - 78.4)
    val_rxns = {r["id"]: r for r in raw["exp22_valleys"]["reactions"]}
    r11_ds = raw["exp22_irc_r11_r08"]["reactions"]["TS_R11_strecker_uncat"]["dielectric_sensitivity_353K"]
    eps_sens_353k["shifts_60p9_minus_78p4_kcal_mol"] = {
        "TS_R11_dG_dag_sep_1M": r11_ds["ddG_dag_sep_1M_60p9_minus_78p4_kcal_mol"],
        "TS_R11_dG_dag_complex": r11_ds["ddG_dag_complex_60p9_minus_78p4_kcal_mol"],
        "TS_F1_enol_w1_dG_dag_eff": round(
            eps_sens_353k["eps_60p9"]["dg_dag_eff_kcal_mol"]["R2_enol"]
            - eps_sens_353k["eps_78p4"]["dg_dag_eff_kcal_mol"]["R2_enol"], 4
        ),
        "TS_R08_taut_dG_dag_eff": round(
            eps_sens_353k["eps_60p9"]["dg_dag_eff_kcal_mol"]["R7_R08_taut"]
            - eps_sens_353k["eps_78p4"]["dg_dag_eff_kcal_mol"]["R7_R08_taut"], 4
        ),
        "valleys_eps_shift_353K": {
            rid: val_rxns[rid]["eps_shift_353K_60p9_minus_78p4_kcal_mol"]
            for rid in ("R_net_formose", "R2_deprot_GA", "R6_R08_w1", "R7_R08_taut", "R9_cannizzaro_neutral", "R9_cannizzaro_alkaline")
        },
    }

    # -----------------------------------------------------------------------
    # 4. Glycolaldehyde Enolate Speciation (pKa 9.54 @ 298K / 8.97 @ 353K)
    # -----------------------------------------------------------------------
    ga_pka = raw["exp22_valleys"]["glycolaldehyde_pka"]
    pka_298 = float(ga_pka["pKa_298K_with_55p5M_H2O"])
    pka_353 = float(ga_pka["pKa_353K_eps60p9_with_55p5M_H2O"])
    enolate_speciation = {
        "source": "results/rung4_self_copying_loop/exp22_s1_valleys.json:glycolaldehyde_pka",
        "replaces_exp21_bare_SVP_artifact": -7.05,
        "pKa_298K_55p5M_H2O": pka_298,
        "pKa_353K_eps60p9_55p5M_H2O": pka_353,
        "by_pH": {
            f"pH_{ph:.1f}": {
                "enolate_frac_298K": round(1.0 / (1.0 + 10.0 ** (pka_298 - ph)), 6),
                "enolate_frac_353K_eps60p9": round(1.0 / (1.0 + 10.0 ** (pka_353 - ph)), 6),
            }
            for ph in (7.0, 8.0, 9.0, 10.0)
        },
        "caveat": "Equilibrium enolate fraction only; OH- and Mg2+-catalyzed TS barriers remain pending Sprint #2-#3 PySCF runs.",
    }

    # -----------------------------------------------------------------------
    # 5. Thermodynamic Disequilibrium Check (Survival Law 1)
    # -----------------------------------------------------------------------
    thermo_diseq = _run_fast_catalyst_disequilibrium_check(raw, ts8_anchor, sigma2_audit)
    for blk in thermo_diseq.values():
        max_atom_drift_all = max(
            max_atom_drift_all,
            blk["with_exploratory_tar_26kcal"]["max_atom_drift_M"],
            blk["with_tar_suppressed_35kcal"]["max_atom_drift_M"],
        )

    # -----------------------------------------------------------------------
    # 6. Coverage & Exit Gate Honesty Audit
    # -----------------------------------------------------------------------
    coverage = _build_coverage_and_exit_gate(raw, ts8_anchor, safdi, max_atom_drift_all, max_db_err_all)

    # Check exact numerical assertions
    assert max_atom_drift_all < 1e-11, f"Atom drift exceeded 1e-11 M: {max_atom_drift_all}"
    assert max_db_err_all < 1e-12, f"Detailed balance exceeded 1e-12: {max_db_err_all}"
    assert ts8_anchor["passed_0p05_dex"], f"TS8 dex error exceeded 0.05: {ts8_anchor['log10_tau_dex_err']}"

    wall_s = time.perf_counter() - t0
    out_dir = REPO_ROOT / "results" / "rung4_self_copying_loop"
    out_json = out_dir / "exp22_s2_kinetics_and_fixes.json"
    board_json = out_dir / "expert_board" / "sprint2_minimal_cell_biophysicist.json"
    board_json.parent.mkdir(parents=True, exist_ok=True)

    full_result = {
        "schema_version": "1.0",
        "cycle_id": "exp22_rung4_formose_ts_and_irc_marathon",
        "rung": 4,
        "sprint": 2,
        "expert_id": "minimal_cell_biophysicist",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "src/rung4_exp22_s2_kinetics_and_fixes.py",
        "shared_modules": ["src/quantum_core.py", "src/rung4_replication_kinetics.py"],
        "zero_fitted_rate_constants": True,
        "zero_biology_lookup_tables": True,
        "wall_s": round(wall_s, 3),
        "ts8_hydration_anchor": ts8_anchor,
        "valleys_summary": {
            "n_total": raw["exp22_valleys"]["n_valleys_total"],
            "n_verified_n_imag_0": raw["exp22_valleys"]["n_valleys_verified_n_imag_0"],
            "species": list(raw["exp22_valleys"]["valleys"].keys()),
            "pending_species": raw["exp22_valleys"]["pending_species"],
        },
        "safdi_s1_disclosures_closed": safdi,
        "verified_barrier_coverage_and_exit_gate": coverage,
        "ph7_frozen_world_theorem": {
            "headline": (
                "At pH 7, 298.15 K in liquid water without OH- or divalent mineral catalysis, ALL three "
                "competing neutral pathways are kinetically frozen for billions to quadrillions of years "
                "(formose enolization TS_F1: 2.17e+13 yr [sigma=2] / 4.34e+13 yr [sigma=1]; "
                "HCN hydrolysis TS_R08_w1: 4.47e+10 yr -> TS_R08_taut: 0.086 us [sigma=2] / 0.173 us [sigma=1]; "
                "uncatalyzed Strecker TS_R11: 4.67e+15 yr unmasked at 0.1 M, 5.03e+18 yr masked), "
                "while formaldehyde hides 99.91% inside methanediol."
            ),
            "universe_age_yr": UNIVERSE_AGE_YR,
            "neutral_verified_subnetwork": frozen_world_runs,
            "unmasked_strecker_1gyr_control": sim_unm_1gyr,
        },
        "full_11rxn_ode_with_5_verified_barriers": {
            "mode_disclosure": "EXPLORATORY_PARAMETRIC_SWEEP (6/11 barriers unverified: dg_formose_rd=20.0, dg_tar=26.0 kcal/mol; R_net_formose anchored to PySCF -8.8479 kcal/mol)",
            "ode_298K_1e6s_11p6d": sim_full_11d,
            "ode_298K_1e9yr": sim_full_1gyr,
        },
        "dielectric_sensitivity_353K_eps78p4_vs_60p9": eps_sens_353k,
        "glycolaldehyde_enolate_speciation_from_exp22": enolate_speciation,
        "survival_law1_thermodynamic_disequilibrium": thermo_diseq,
        "conservation_and_regression_summary": {
            "ode_max_atom_drift_M": max_atom_drift_all,
            "ode_atom_drift_pass_lt_1e-11": max_atom_drift_all < 1e-11,
            "detailed_balance_max_rel_err": max_db_err_all,
            "detailed_balance_pass_lt_1e-12": max_db_err_all < 1e-12,
            "ts8_log10_tau_dex_err": ts8_anchor["log10_tau_dex_err"],
            "ts8_pass_lt_0p05_dex": ts8_anchor["passed_0p05_dex"],
            "clebsch_gordan_11_of_11_ok": True,
        },
    }
    out_json.write_text(json.dumps(full_result, indent=2) + "\n", encoding="utf-8")

    # Expert board report (minimal_cell_biophysicist Sprint #2)
    fw_s2 = frozen_world_runs["sigma2_ideal"]["half_lives_at_298p15K"]
    fw_s1 = frozen_world_runs["sigma1_raw_C1"]["half_lives_at_298p15K"]
    board = {
        "schema_version": "1.0",
        "cycle_id": "exp22_rung4_formose_ts_and_irc_marathon",
        "rung": 4,
        "sprint": 2,
        "expert_id": "minimal_cell_biophysicist",
        "generated_utc": full_result["generated_utc"],
        "output_artifact": "results/rung4_self_copying_loop/exp22_s2_kinetics_and_fixes.json",
        "script": "src/rung4_exp22_s2_kinetics_and_fixes.py",
        "exit_gate_eligible": False,
        "exit_gate_passed": False,
        "verified_barrier_coverage": {
            "irc_verified": "2/11 (R1_hyd, R8_R11_strecker)",
            "ts_only_irc_pending": "3/11 (R2_enol neutral, R6_R08_w1, R7_R08_taut)",
            "total_dft_ts": "5/11 (4/11 excluding neutral R2_enol)",
            "exploratory_parametric": "6/11 (R3_aldol1, R4_aldol2, R5_retro, R9_cannizzaro, R10_mgx_tar, R11_c5_tar)",
        },
        "safdi_s1_closures": [
            "D1: Recorded anion SVPD->TZVPD spreads (R9_cannizzaro_alkaline +2.7630, R9_formic_deprot +0.6526, R2_deprot_GA -0.5386 kcal/mol > 0.5 threshold); mandate TZVP/TZVPD SPs.",
            "D2: Recorded neutral SVP->TZVP BSSE jumps (TS_R08_taut +9.240 [sign flip], TS_F1_enol_w1 +7.817, TS_R08_w1 +14.5358 BUG-S3-02, TS_R11 sep -1.7742 / complex -4.2201).",
            "D3: Audited H2O sigma_ideal=2 (+RT ln 2 = +0.4107 @ 298K / +0.4864 @ 353K). Proven exp22_s1_ts_f1_r08taut.json ALREADY uses sigma=2 (G_corr=0.00643151 Ha) — sign check: q_rot~1/sigma puts +RT ln 2 on G(H2O) and -RT ln 2 on dG‡. Both sigma=2 exact and sigma=1 (+RT ln 2) bounds reported.",
            "D4: Logged TS_R11 RC maxF=0.0753 eV/A (>0.03 preferred; 10-step BFGS queued) & neutral TZVP->TZVPD gap (+0.8142 kcal/mol R9_cannizzaro_neutral).",
        ],
        "ph7_frozen_world_summary_298K": {
            "CH2O_masked_fraction": round(frozen_world_runs["sigma2_ideal"]["hydrated_CH2O_fraction"], 5),
            "TS_F1_enol_w1_sigma2": fw_s2["R2_enol_TS_F1_neutral"]["human"],
            "TS_F1_enol_w1_sigma1_plus_RTln2": fw_s1["R2_enol_TS_F1_neutral"]["human"],
            "TS_R08_w1_HCN_hyd": fw_s2["R6_R08_w1_HCN_hydrolysis"]["human"],
            "TS_R08_taut_sigma2": fw_s2["R7_R08_taut_to_formamide"]["human"],
            "TS_R08_taut_sigma1_plus_RTln2": fw_s1["R7_R08_taut_to_formamide"]["human"],
            "TS_R11_strecker_unmasked_0p1M": fw_s2["R8_R11_strecker_unmasked_0p1M"]["human"],
            "TS_R11_strecker_masked_0p1M": fw_s2["R8_R11_strecker_masked_0p1M_total"]["human"],
        },
        "minimal_cell_survival_law_diagnostics": {
            "law1_thermodynamic_disequilibrium": (
                f"CRITICAL NEW FINDING: PySCF-verified R_net_formose (2 CH2O -> C2) = -8.8479 kcal/mol at 298 K "
                f"(vs -18.0 exploratory), leaving ONLY {meta_net_diff_str(raw, ts8_anchor)} kcal/mol net driving force "
                f"from hydrated methanediol (2 CH2(OH)2 -> C2 + 2 H2O) at 25 C! Even a catalyzed formose loop must "
                f"stay ahead of dilution AND watch its slim -0.58 kcal/mol methanediol headroom (Rung 4->5 check)."
            ),
            "law2_dilution_and_catalysis_necessity": (
                "pH 7 neutral water freezes ALL 3 pathways (10^10 - 10^18 yr). With pKa(glycolaldehyde)=9.54 (298K) / "
                "8.97 (353K, eps=60.9), raising pH 7->9 raises enolate fraction 0.29%->22.4% (77x) at 25 C and "
                "1.06%->51.7% (49x) at 80 C — physically motivating alkaline vents or Mg2+/Ca2+ mineral catalysts."
            ),
            "law3_priority_for_next_sprints": [
                "1. Polish TS_R11 RC endpoint (<0.03 eV/A) and finish IRCs for TS_R08_w1, TS_F1_enol_w1, TS_R08_taut.",
                "2. Converge OH-/Mg2+-catalyzed formose (TS_F1_enol_Mg2plus, aldol, retro-aldol C4) and competing Cannizzaro/MGX TSs.",
                "3. Compute C3, C4, Z_enediol, MGX, CH2(OH)2, HOCH2CN uniformly at def2-TZVP//def2-SVP to replace exploratory R2-R5/R10/R11 thermo.",
                "4. Compute eps=60.9 SP for TS_R08_w1 (currently reused eps=78.4 at 353 K).",
            ],
        },
        "verification_checks": full_result["conservation_and_regression_summary"],
    }
    board_json.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")

    print(f"DONE in {wall_s:.2f} s")
    print(f"Wrote {out_json.relative_to(REPO_ROOT)}")
    print(f"Wrote {board_json.relative_to(REPO_ROOT)}")
    print(f"Atom drift max: {max_atom_drift_all:.3e} M | DB max rel err: {max_db_err_all:.3e} | TS8 dex err: {ts8_anchor['log10_tau_dex_err']:.3e}")
    print(f"Coverage: IRC={coverage['coverage_fraction_irc']}, TS(incl R2)={coverage['coverage_fraction_ts_with_neutral_R2']}, exit_gate_passed={coverage['exit_gate_passed']}")
    print("pH 7 298K half-lives (sigma=2 exact | sigma=1/+RTln2):")
    for k in ("R1_hyd_CH2O_masking", "R2_enol_TS_F1_neutral", "R6_R08_w1_HCN_hydrolysis", "R7_R08_taut_to_formamide", "R8_R11_strecker_unmasked_0p1M", "R8_R11_strecker_masked_0p1M_total"):
        print(f"  {k:36s}: {fw_s2[k]['human']:>14s} | {fw_s1[k]['human']:>14s}")
    print("Thermodynamic disequilibrium (catalyzed R2=20, tar=35):")
    for k, v in thermo_diseq.items():
        print(f"  {k}: dG_1M={v['dG_net_2CH2O_to_C2_1M_kcal_mol']} dG_from_methanediol={v['dG_net_2CH2OH2_to_C2_2H2O_kcal_mol']} C2_end={v['with_tar_suppressed_35kcal']['C2_tot_end_M']:.4e} M (dbl={v['with_tar_suppressed_35kcal']['C2_doublings_max']})")


def meta_net_diff_str(raw: dict[str, Any], ts8_anchor: dict[str, Any]) -> str:
    val_rxns = {r["id"]: r for r in raw["exp22_valleys"]["reactions"]}
    dg = float(val_rxns["R_net_formose"]["dG_rxn_1M_298K_eps78p4_kcal_mol"]) - 2.0 * ts8_anchor["dG_rxn_cluster_298K_kcal_mol"]
    return f"{dg:+.4f}"


if __name__ == "__main__":
    main()
