#!/usr/bin/env python3
"""exp23_rung4_sprint1.py — Deterministic Rung 4 Scorecard Assembler (exp23 Sprint #1).

Aggregates verified exp21 + exp22 + exp23 Sprint #1 JSON outputs from
results/rung4_self_copying_loop/ into results/rung4_self_copying_loop/scorecard.json,
preserving all previously verified blocks (ccsdt_checks, oh_basis_ladder,
ch2o_hydration_mask_ode, hf321g_sprint2_seeds, deliverables) while promoting
exp23 Sprint #1 verified valleys, bidirectional IRCs, def2-TZVPPD basis ladder,
in-progress TS scaffolds, and alkaline-race K_add sensitivity analysis.

Strictly honest status: PARTIAL_PROGRESS_IN_PROGRESS (exit_gate_passed = false).
Zero PySCF runs, zero biology lookup tables, zero fitted rate constants,
zero hardcoded /home/ paths.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
R4_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = R4_DIR / "checkpoints"
BOARD_DIR = R4_DIR / "expert_board"
TOY_HTML = REPO_ROOT / "docs" / "toys" / "rung4_self_copying_loop.html"
SCORECARD_PATH = R4_DIR / "scorecard.json"

CYCLE_ID = "exp23_rung4_alkaline_race_and_irc_s1"
PRIOR_CYCLE_ID = "exp22_rung4_formose_ts_and_irc_marathon"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required input JSON: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _rel(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _formula_str(counts: dict[str, int]) -> str:
    order = ["C", "H", "N", "O", "P", "S", "Mg", "Fe", "Ni"]
    keys = [k for k in order if counts.get(k, 0) > 0] + sorted(
        k for k in counts if k not in order and counts[k] > 0
    )
    return "".join(f"{k}{counts[k] if counts[k] > 1 else ''}" for k in keys)


def _check_sign_bug_fixed() -> dict[str, Any]:
    target = REPO_ROOT / "src" / "rung4_exp23_s1_alkaline_race.py"
    text = target.read_text(encoding="utf-8")
    target_line = ""
    line_no = None
    for idx, line in enumerate(text.splitlines(), start=1):
        if "pka_ga_353_78 =" in line:
            line_no = idx
            target_line = line.strip()
            break
    if line_no is None:
        raise RuntimeError("Could not locate pka_ga_353_78 assignment")
    has_plus = "+ math.log10(qc.BULK_WATER_M)" in target_line
    has_minus = "- math.log10(qc.BULK_WATER_M)" in target_line
    if not has_plus or has_minus:
        raise RuntimeError(
            f"Sign bug NOT fixed at line {line_no}: {target_line}"
        )
    return {
        "file": _rel(target),
        "line": line_no,
        "fixed_in_source": True,
        "code_excerpt": target_line,
    }


def _extract_new_valley_entry(name: str, raw: dict[str, Any], source_rel: str) -> dict[str, Any]:
    assert raw["n_imag"] == 0, f"Valley {name} has n_imag={raw['n_imag']}"
    t298 = raw["thermo_298K"]
    freqs = raw["freqs_cm1"]
    return {
        "name": raw["name"],
        "canonical_name": name,
        "promoted_in_exp22": False,
        "promoted_in_exp23_s1": True,
        "source_file": source_rel,
        "group": raw["group"],
        "formula": _formula_str(raw["formula_counts"]),
        "n_atoms": int(raw["n_atoms"]),
        "n_electrons": int(raw["n_electrons"]),
        "charge": int(raw["charge"]),
        "spin": int(raw["spin"]),
        "basis_opt": raw["opt_basis"],
        "basis_sp": raw["sp_basis"],
        "n_imag": int(raw["n_imag"]),
        "min_real_freq_cm1": round(float(freqs[0]), 2),
        "max_force_eV_A": float(raw["max_force_eV_A"]),
        "E_opt_ha": raw["E_opt_ha"],
        "E_svpd_ha": raw.get("E_svpd_ha"),
        "E_svpd_eps60p9_ha": raw.get("E_svpd_eps60p9_ha"),
        "E_tzvp_ha": raw.get("E_tzvp_ha"),
        "E_tzvp_eps60p9_ha": raw.get("E_tzvp_eps60p9_ha"),
        "E_tzvpd_ha": raw.get("E_tzvpd_ha"),
        "E_tzvpd_eps60p9_ha": raw.get("E_tzvpd_eps60p9_ha"),
        "dipole_com_debye": raw["dipole"]["norm_debye"],
        "dipole_origin": raw["dipole"]["origin"],
        "sigma_pyscf": int(raw["sigma_pyscf"]),
        "sigma_ideal": int(raw["sigma_ideal"]),
        "dG_opt_1M_298K_sigma_ideal_ha": t298["G_opt_1M_sigma_ideal_ha"],
        "dG_tzvp_1M_298K_sigma_ideal_ha": t298.get("G_tzvp_1M_sigma_ideal_ha"),
        "dG_tzvpd_1M_298K_sigma_ideal_ha": t298.get("G_tzvpd_1M_sigma_ideal_ha"),
    }


def _build_verified_ts_saddles(
    prior_saddles: list[dict[str, Any]],
    irc_json: dict[str, Any],
    irc_rel: str,
) -> list[dict[str, Any]]:
    by_id = {s["id"]: dict(s) for s in prior_saddles}

    # 1) Update TS_R11_strecker_uncat with polished RC endpoint (Safdi D4 CLOSED)
    r11 = irc_json["reactions"]["TS_R11_strecker_uncat"]
    assert r11["ts_verified"] and r11["irc_verified"] and r11["both_endpoints_n_imag_0"]
    assert r11["both_endpoints_maxF_lt_0p03"] and r11["safdi_d4_status"] == "CLOSED"
    r11_k298 = r11["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
    r11_k353_78 = r11["kinetics_tzvp_eps78p4"]["by_temperature"]["353.15K"]
    r11_k353_61 = r11["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
    r11_svp_298 = r11["kinetics_svp_eps78p4"]["by_temperature"]["298.15K"]
    r11_pol = r11["polish_summary"]

    s_r11 = by_id["TS_R11_strecker_uncat"]
    s_r11.update(
        {
            "exp23_s1_polish_source": irc_rel,
            "safdi_d4_status": "CLOSED",
            "both_endpoints_maxF_lt_0p03": True,
            "rc_endpoint_max_force_eV_A": r11_pol["new_max_force_eV_A"],
            "rc_endpoint_old_max_force_eV_A": r11_pol["old_max_force_eV_A"],
            "rc_endpoint_min_real_freq_cm1": r11_pol["rc_min_freq_cm1"],
            "rc_polish_dE_svp_kcal_mol": r11_pol["dE_polish_svp_kcal_mol"],
            "pc_endpoint_max_force_eV_A": r11_pol["pc_max_force_eV_A"],
            "irc_closure_err_298K_kcal_mol": r11_k298["thermodynamic_closure_err_kcal_mol"],
            "irc_closure_err_298K_svp_kcal_mol": r11_svp_298["thermodynamic_closure_err_kcal_mol"],
            "irc_closure_err_353K_eps78p4_kcal_mol": r11_k353_78["thermodynamic_closure_err_kcal_mol"],
            "irc_closure_err_353K_eps60p9_kcal_mol": r11_k353_61["thermodynamic_closure_err_kcal_mol"],
            "dG_dag_fwd_complex_298K_tzvp_kcal_mol": r11_k298["dG_dag_fwd_rrho_kcal_mol"],
            "kappa_wigner_298K": r11_k298["kappa_wigner"],
            "kappa_eckart_298K": r11_k298["kappa_eckart"],
            "t_half_unimol_complex_298K": r11_k298["half_life_eckart_human"],
            "t_half_unimol_complex_353K_eps78p4": r11_k353_78["half_life_eckart_human"],
            "t_half_unimol_complex_353K_eps60p9": r11_k353_61["half_life_eckart_human"],
            "caveat_rc_force": None,
        }
    )

    # 2) Promote TS_R08_taut to COMPLETE_IRC_VERIFIED
    taut = irc_json["reactions"]["TS_R08_taut"]
    assert taut["ts_verified"] and taut["irc_verified"] and taut["irc_matches_target_equation"]
    assert taut["both_endpoints_n_imag_0"] and taut["both_endpoints_maxF_lt_0p03"]
    t_k298 = taut["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
    t_k353_78 = taut["kinetics_tzvp_eps78p4"]["by_temperature"]["353.15K"]
    t_k353_61 = taut["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
    t_sep298 = t_k298["separated_multimolecular"]
    t_sep353_61 = t_k353_61["separated_multimolecular"]
    t_sig298 = taut["h2o_sigma_ideal_2_verification"]["by_temperature"]["298.15K"]
    t_sig353 = taut["h2o_sigma_ideal_2_verification"]["by_temperature"]["353.15K"]

    s_taut = by_id["TS_R08_taut"]
    s_taut.update(
        {
            "exp23_s1_irc_source": irc_rel,
            "status": "COMPLETE_IRC_VERIFIED",
            "ts_verified": True,
            "irc_verified": True,
            "irc_matches_target_equation": True,
            "both_endpoints_n_imag_0": True,
            "both_endpoints_maxF_lt_0p03": True,
            "irc_orientation": taut["irc_orientation"],
            "irc_frames_count": len(taut["irc_path_15_frames"]),
            "endpoint_distance_rmsd_A": taut["endpoint_distance_rmsd_A"],
            "rc_endpoint_n_imag": taut["reactant"]["n_imag"],
            "rc_endpoint_max_force_eV_A": taut["reactant"]["max_force_eV_A"],
            "rc_endpoint_min_real_freq_cm1": taut["reactant"]["min_real_freq_cm1"],
            "pc_endpoint_n_imag": taut["product"]["n_imag"],
            "pc_endpoint_max_force_eV_A": taut["product"]["max_force_eV_A"],
            "pc_endpoint_min_real_freq_cm1": taut["product"]["min_real_freq_cm1"],
            "irc_closure_err_298K_kcal_mol": t_k298["thermodynamic_closure_err_kcal_mol"],
            "irc_closure_err_353K_eps78p4_kcal_mol": t_k353_78["thermodynamic_closure_err_kcal_mol"],
            "irc_closure_err_353K_eps60p9_kcal_mol": t_k353_61["thermodynamic_closure_err_kcal_mol"],
            "dG_dag_fwd_complex_298K_tzvp_kcal_mol": t_k298["dG_dag_fwd_rrho_kcal_mol"],
            "dG_dag_sep_1M_298K_tzvp_kcal_mol": t_sep298["dG_dag_1M_rrho_kcal_mol"],
            "dG_dag_sep_55p5M_298K_tzvp_kcal_mol": t_sep298["dG_dag_at_partner_conc_rrho_kcal_mol"],
            "dG_dag_sep_55p5M_353K_eps60p9_kcal_mol": t_sep353_61["dG_dag_at_partner_conc_rrho_kcal_mol"],
            "dG_rxn_sep_1M_298K_tzvp_kcal_mol": taut["dG_rxn_separated_1M_kcal_mol"]["tzvp_78p4_298K"],
            "dE_pcm_tzvp_sep_kcal_mol": taut["basis_shift_svp_to_tzvp_eps78p4_kcal_mol"]["dE_el_sep_tzvp"],
            "bsse_sep_tzvp_minus_svp_kcal_mol": taut["basis_shift_svp_to_tzvp_eps78p4_kcal_mol"]["sep_tzvp_minus_svp"],
            "h2o_sigma_ideal_applied": 2,
            "h2o_sigma2_verification_298K": t_sig298,
            "h2o_sigma2_verification_353K": t_sig353,
            "kappa_wigner_298K": t_k298["kappa_wigner"],
            "kappa_eckart_298K": t_k298["kappa_eckart"],
            "t_half_unimol_complex_298K": t_k298["half_life_eckart_human"],
            "t_half_Wigner_complex_298K": t_k298["half_life_wigner_human"],
            "t_half_55p5M_298K": t_sep298["t_half_at_partner_conc_human"],
            "t_half_55p5M_353K_eps60p9": t_sep353_61["t_half_at_partner_conc_human"],
            "t_half_unimol_complex_353K_eps60p9": t_k353_61["half_life_eckart_human"],
            "connectivity_proof": taut["connectivity_proof"],
        }
    )

    ordered_ids = [
        "TS_R11_strecker_uncat",
        "TS_R08_taut",
        "TS_R08_w1",
        "TS_F1_enol_w1",
    ]
    out = [by_id[i] for i in ordered_ids]
    assert len(out) == 4
    assert all(s["ts_verified"] and s["n_imag"] == 1 for s in out)
    assert sum(1 for s in out if s["irc_verified"]) == 2
    return out


def _build_in_progress_scaffolds(
    alk_race: dict[str, Any],
    r09_polish: dict[str, Any],
    r09_final: dict[str, Any],
    alk_rel: str,
    pol_rel: str,
    fin_rel: str,
) -> list[dict[str, Any]]:
    r09_ts = r09_final["ts_R09_final"]
    r09_bar = r09_final["barriers_R09_final"]
    r09_k298 = r09_bar["kinetics_298K_eps78p4"]
    r09_k353_61 = r09_bar["kinetics_353K_eps60p9"]
    assert r09_ts["ts_verified"] is False
    assert r09_ts["hess_is_exact_verified"] is False

    f2_ts = alk_race["ts_results"]["TS_F2_aldol_enolate_CH2O"]
    f2_bar = alk_race["barriers"]["TS_F2_aldol_enolate_CH2O"]
    f2_k298 = f2_bar["kinetics_298K_eps78p4"]
    f2_k353_61 = f2_bar["kinetics_353K_eps60p9"]
    assert f2_ts["ts_verified"] is False
    assert f2_ts["hess_is_exact_verified"] is False

    return [
        {
            "id": "TS_R09_cannizzaro_anion",
            "equation": r09_ts["equation"],
            "reaction_class": r09_ts["reaction_class"],
            "source_file": fin_rel,
            "progression_sources": [alk_rel, pol_rel, fin_rel],
            "status": "IN_PROGRESS_BOFILL_UNVERIFIED_TS",
            "ts_verified": False,
            "irc_verified": False,
            "hess_is_exact_verified": False,
            "hess_source": "Bofill-updated from step-0 exact DF-B3LYP/def2-SVPD analytical Hessian",
            "n_atoms": int(r09_ts["n_atoms"]),
            "charge": int(r09_ts["charge"]),
            "spin": int(r09_ts["spin"]),
            "opt_basis": r09_ts["opt_basis"],
            "sp_basis": r09_ts["sp_basis"],
            "n_imag": int(r09_ts["n_imag"]),
            "imag_freq_cm1": r09_ts["imag_freq_cm1"],
            "min_real_cm1": r09_ts["min_real_cm1"],
            "max_force_eV_A": r09_ts["max_force_eV_A"],
            "rms_force_eV_A": r09_ts["rms_force_eV_A"],
            "progression": r09_final["progression"],
            "dE_elec_svpd_eps78p4_kcal_mol": r09_bar["dE_elec_svpd_eps78p4_kcal_mol"],
            "dE_elec_tzvpd_eps78p4_kcal_mol": r09_bar["dE_elec_tzvpd_eps78p4_kcal_mol"],
            "svpd_to_tzvpd_shift_kcal_mol": r09_bar["svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol"],
            "dG_dag_1M_298K_tzvpd_kcal_mol": r09_bar["dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol"],
            "dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol": r09_bar["dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol"],
            "kappa_eckart_298K": r09_k298["kappa_eckart"],
            "kappa_wigner_298K": r09_k298["kappa_wigner"],
            "k_bimol_diff_capped_298K_M1_s1": r09_k298["k_bimol_diff_capped_M1_s1"],
            "k_bimol_diff_capped_353K_eps60p9_M1_s1": r09_k353_61["k_bimol_diff_capped_M1_s1"],
            "t_half_direct_1M_298K": r09_k298["t_half_direct_1M_human"],
            "t_half_direct_1M_353K_eps60p9": r09_k353_61["t_half_direct_1M_human"],
            "checkpoint_pkl": r09_final["saved_final_pkl"],
            "remaining_work": "Relax maxF 0.204 -> <0.03 eV/A, run final exact analytical SVPD Hessian (n_imag=1), and bidirectional IRC.",
        },
        {
            "id": "TS_F2_aldol_enolate_CH2O",
            "equation": f2_ts["equation"],
            "reaction_class": f2_ts["reaction_class"],
            "source_file": alk_rel,
            "status": "IN_PROGRESS_UNRELAXED_PLACEHOLDER_THERMO",
            "ts_verified": False,
            "irc_verified": False,
            "hess_is_exact_verified": False,
            "thermo_source": f2_ts["thermo_source"],
            "eckart_mode_298K": f2_k298["eckart_mode"],
            "n_atoms": int(f2_ts["n_atoms"]),
            "charge": int(f2_ts["charge"]),
            "spin": int(f2_ts["spin"]),
            "opt_basis": f2_ts["opt_basis"],
            "sp_basis": f2_ts["sp_basis"],
            "n_imag": int(f2_ts["n_imag"]),
            "imag_freq_cm1": f2_ts["imag_freq_cm1"],
            "min_real_cm1": f2_ts["min_real_cm1"],
            "max_force_eV_A": f2_ts["max_force_eV_A"],
            "rms_force_eV_A": f2_ts["rms_force_eV_A"],
            "dE_elec_svpd_eps78p4_kcal_mol": f2_bar["dE_elec_svpd_eps78p4_kcal_mol"],
            "dE_elec_tzvpd_eps78p4_kcal_mol": f2_bar["dE_elec_tzvpd_eps78p4_kcal_mol"],
            "svpd_to_tzvpd_shift_kcal_mol": f2_bar["svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol"],
            "dG_dag_1M_298K_tzvpd_approx_kcal_mol": f2_bar["dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol"],
            "dG_dag_1M_353K_tzvpd_eps60p9_approx_kcal_mol": f2_bar["dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol"],
            "kappa_eckart_298K_sym_fallback": f2_k298["kappa_eckart"],
            "k_bimol_diff_capped_298K_approx_M1_s1": f2_k298["k_bimol_diff_capped_M1_s1"],
            "k_bimol_diff_capped_353K_eps60p9_approx_M1_s1": f2_k353_61["k_bimol_diff_capped_M1_s1"],
            "t_half_direct_1M_298K_approx": f2_k298["t_half_direct_1M_human"],
            "t_half_direct_1M_353K_eps60p9_approx": f2_k353_61["t_half_direct_1M_human"],
            "remaining_work": "Relax DF-B3LYP/def2-SVPD geometry (maxF 1.92 -> <0.03 eV/A), run exact analytical Hessian (n_imag=1), optimize C3 alkoxide product valley, and bidirectional IRC.",
        },
    ]


def _build_alkaline_race_sensitivity(
    r09_final: dict[str, Any],
    valleys_json: dict[str, Any],
    safdi_json: dict[str, Any],
    sign_fix_check: dict[str, Any],
    fin_rel: str,
    safdi_rel: str,
) -> dict[str, Any]:
    race = r09_final["alkaline_race_vs_orig_TS_F2_prelim"]
    r298 = race["298K_eps78p4"]
    r353_61 = race["353K_eps60p9"]
    p298_by_ph = {row["pH"]: row for row in r298["pH_rows"]}
    p353_by_ph = {row["pH"]: row for row in r353_61["pH_rows"]}

    safdi_sens = safdi_json["quantitative_receipts"]["sensitivity_checks"]
    safdi_bug = safdi_json["quantitative_receipts"]["bug_pka_ga_353K_eps78p4"]

    # Independent verification of TZVPPD pKa(GA)=9.15 & mixed K_add=4.52e6 M^-1 effects
    R_KCAL = 0.00198720425864083
    T = 298.15
    pka_tzvppd = float(valleys_json["tzvppd_basis_convergence"]["glycolaldehyde_pka_ladder"]["pKa_298K_55p5M_H2O_TZVPPD"])
    k_r09_298 = float(r09_final["barriers_R09_final"]["kinetics_298K_eps78p4"]["k_bimol_diff_capped_M1_s1"])
    f_free_298 = float(r298["f_free_CH2O_neutral_anchor"])
    k_f2_298 = p298_by_ph[9.0]["k_F2_obs_M1_s1"] / p298_by_ph[9.0]["f_enolate_GA"] / p298_by_ph[9.0]["f_free_CH2O_eff"]
    k_hyd_ts8 = (1.0 - f_free_298) / f_free_298
    r9_dep_1M = next(
        rxn["dG_rxn_1M_298K_eps78p4_kcal_mol"]
        for rxn in valleys_json["newly_unlocked_reactions"]
        if rxn["id"] == "R9_methanediol_deprot"
    )
    # CH2(OH)2 + OH- <-> CH2(OH)O- + H2O => [CH2(OH)O-] / ([CH2(OH)2][OH-]) = K_1M / [H2O]
    k_dep_cont_55p5M = math.exp(-r9_dep_1M / (R_KCAL * T)) / 55.5
    k_add_mixed = k_hyd_ts8 * k_dep_cont_55p5M

    def _ratio(pH: float, pka: float, k_add: float) -> float:
        oh = 10.0 ** (pH - 14.0)
        f_en = 1.0 / (1.0 + 10.0 ** (pka - pH))
        f_fr = 1.0 / (1.0 / f_free_298 + k_add * oh)
        f_mon = k_add * oh * f_fr
        return (k_f2_298 * f_en * f_fr) / (k_r09_298 * f_mon * f_fr)

    r_ph9_tzvppd = _ratio(9.0, pka_tzvppd, float(r298["K_add_M1"]))
    r_ph10_tzvppd = _ratio(10.0, pka_tzvppd, float(r298["K_add_M1"]))
    r_ph9_mixed_exact = _ratio(9.0, float(r298["pKa_GA_used"]), k_add_mixed)
    r_ph10_mixed_exact = _ratio(10.0, float(r298["pKa_GA_used"]), k_add_mixed)
    scale_factor = k_add_mixed / float(r298["K_add_M1"])
    r_ph9_mixed_lin = p298_by_ph[9.0]["ratio_rF2_over_rR09_1to1"] / scale_factor
    r_ph10_mixed_lin = p298_by_ph[10.0]["ratio_rF2_over_rR09_1to1"] / scale_factor

    assert abs(k_add_mixed - safdi_sens["K_add_mixed_TS8_x_cont_Kdep_298K_M1"]) / k_add_mixed < 0.001
    assert abs(r_ph9_mixed_lin - safdi_sens["rF2_over_rR09_298K_pH9_mixed_Kadd"]) < 0.002
    assert abs(r_ph10_mixed_lin - safdi_sens["rF2_over_rR09_298K_pH10_mixed_Kadd"]) < 0.002

    return {
        "status": "PRELIMINARY_SENSITIVITY_NOT_FINAL_VERDICT",
        "caveat": (
            "Uses Bofill-only TS_R09 (maxF=0.204 eV/A, n_imag=1, ts_verified=false) and "
            "unrelaxed TS_F2 (maxF=1.92 eV/A, n_imag=2, HF/3-21G placeholder thermo, ts_verified=false). "
            "Explicit-water K_add uncertainty flips the 298 K winner by >10^4x."
        ),
        "source_files": [fin_rel, safdi_rel],
        "safdi_exp23_s1_sign_bug_fix": {
            "location": safdi_bug["location"],
            "description": "Fixed `- math.log10(qc.BULK_WATER_M)` -> `+ math.log10(qc.BULK_WATER_M)` in 353K_eps78p4 control block.",
            "source_verification": sign_fix_check,
            "buggy_pKa_GA_353K_eps78p4": safdi_bug["buggy_value"],
            "corrected_pKa_GA_353K_eps78p4": safdi_bug["corrected_value"],
            "error_pH_units": safdi_bug["error_pH_units"],
            "pH7_ratio_buggy": safdi_bug["ratio_rF2_rR09_pH7_buggy"],
            "pH7_ratio_corrected": safdi_bug["ratio_rF2_rR09_pH7_corrected"],
            "inflation_factor_pH7": safdi_bug["inflation_factor_pH7"],
            "note": "Saved exp23_s1 JSON artifacts retain original pre-fix 353K_eps78p4 control block; primary 298K_eps78p4 (9.54) and 353K_eps60p9 (8.97) blocks were never affected.",
        },
        "model_1_pure_continuum_K_add": {
            "description": "Direct continuum IEF-PCM def2-TZVPD//def2-SVPD K_add = exp(-dG_add_1M/RT) for CH2O + OH- -> CH2(OH)O-.",
            "K_add_298K_M1": float(r298["K_add_M1"]),
            "dG_add_1M_298K_kcal_mol": float(r298["dG_add_CH2O_OH_1M_TZVPD_kcal_mol"]),
            "K_add_353K_eps60p9_M1": float(r353_61["K_add_M1"]),
            "pKa_GA_baseline_TZVPD_298K": float(r298["pKa_GA_used"]),
            "pKa_GA_TZVPPD_298K": pka_tzvppd,
            "ratios_rF2_over_rR09_1to1": {
                "298K_eps78p4_pKa9p54_pH7": p298_by_ph[7.0]["ratio_rF2_over_rR09_1to1"],
                "298K_eps78p4_pKa9p54_pH8": p298_by_ph[8.0]["ratio_rF2_over_rR09_1to1"],
                "298K_eps78p4_pKa9p54_pH9": p298_by_ph[9.0]["ratio_rF2_over_rR09_1to1"],
                "298K_eps78p4_pKa9p54_pH10": p298_by_ph[10.0]["ratio_rF2_over_rR09_1to1"],
                "298K_eps78p4_TZVPPD_pKa9p15_pH9": round(r_ph9_tzvppd, 1),
                "298K_eps78p4_TZVPPD_pKa9p15_pH10": round(r_ph10_tzvppd, 1),
                "353K_eps60p9_pKa8p97_pH7": p353_by_ph[7.0]["ratio_rF2_over_rR09_1to1"],
                "353K_eps60p9_pKa8p97_pH8": p353_by_ph[8.0]["ratio_rF2_over_rR09_1to1"],
                "353K_eps60p9_pKa8p97_pH9": p353_by_ph[9.0]["ratio_rF2_over_rR09_1to1"],
                "353K_eps60p9_pKa8p97_pH10": p353_by_ph[10.0]["ratio_rF2_over_rR09_1to1"],
            },
            "winner_298K": "formose_F2_aldol",
            "safdi_cross_check": {
                "pH9_pKa9p15": safdi_sens["rF2_over_rR09_298K_pH9_pKa9p15_TZVPPD"],
                "pH10_pKa9p15": safdi_sens["rF2_over_rR09_298K_pH10_pKa9p15_TZVPPD"],
            },
        },
        "model_2_mixed_TS8_Khyd_x_continuum_Kdep": {
            "description": "Explicit-water TS8 hydration K_hyd=(1-f_free)/f_free multiplied by continuum def2-TZVPD CH2(OH)2 deprotonation K_dep = exp(-dG_1M/RT)/55.5 M.",
            "K_hyd_TS8_298K": round(k_hyd_ts8, 2),
            "K_dep_continuum_55p5M_298K_M1": round(k_dep_cont_55p5M, 2),
            "K_add_mixed_298K_M1": round(k_add_mixed, 1),
            "ratio_mixed_over_continuum_K_add": round(scale_factor, 1),
            "ratios_rF2_over_rR09_1to1_298K_pKa9p54_fixed_ffree": {
                "pH9": round(r_ph9_mixed_lin, 3),
                "pH10": round(r_ph10_mixed_lin, 3),
            },
            "ratios_rF2_over_rR09_1to1_298K_pKa9p54_mass_conserved": {
                "pH9": round(r_ph9_mixed_exact, 3),
                "pH10": round(r_ph10_mixed_exact, 3),
                "note": "Exact CH2O reservoir balance [CH2O_tot]=[CH2O_free]*(1/f_free + K_add*[OH-]) accounts for CH2(OH)O- buffering; still decisively favors Cannizzaro (<1).",
            },
            "safdi_cross_check": {
                "K_add_mixed_M1": safdi_sens["K_add_mixed_TS8_x_cont_Kdep_298K_M1"],
                "pH9": safdi_sens["rF2_over_rR09_298K_pH9_mixed_Kadd"],
                "pH10": safdi_sens["rF2_over_rR09_298K_pH10_mixed_Kadd"],
            },
            "winner_298K": "cannizzaro_R09_FLIPPED",
            "decisive_next_test": "Explicit-water microsolvation of CH2(OH)O-(H2O)n & OH-(H2O)3 (plus CH2(OH)2 + OH-(H2O)n) in exp23 Sprint #2 to settle the 18,548x winner-flipping gap.",
        },
    }


def _enumerate_pkls() -> list[dict[str, Any]]:
    rows = []
    for p in sorted(CKPT_DIR.rglob("*.pkl")):
        rows.append({"path": _rel(p), "bytes": p.stat().st_size})
    return rows


def main() -> None:
    prior = _load_json(SCORECARD_PATH)
    irc_path = R4_DIR / "exp23_s1_irc_taut_r08w1.json"
    val_path = R4_DIR / "exp23_s1_valleys_and_tzvppd.json"
    alk_path = R4_DIR / "exp23_s1_alkaline_race.json"
    pol_path = R4_DIR / "exp23_s1_alkaline_race_r09_polish.json"
    fin_path = R4_DIR / "exp23_s1_r09_final.json"
    safdi_path = BOARD_DIR / "exp23_s1_safdi_blind_auditor.json"

    irc_json = _load_json(irc_path)
    val_json = _load_json(val_path)
    alk_json = _load_json(alk_path)
    pol_json = _load_json(pol_path)
    fin_json = _load_json(fin_path)
    safdi_json = _load_json(safdi_path)

    sign_fix_check = _check_sign_bug_fixed()

    # Merge valleys idempotently: 13 from exp22 + 4 new from exp23 S1 = 17 unique N_imag=0
    val_rel = _rel(val_path)
    merged_valleys: dict[str, dict[str, Any]] = {}
    for v in prior["verified_valleys"]:
        if not v.get("promoted_in_exp23_s1"):
            merged_valleys[v["canonical_name"]] = dict(v)
    assert len(merged_valleys) == 13, f"Expected 13 pre-exp23 valleys, got {len(merged_valleys)}"
    newly_added_exp23 = sorted(val_json["new_valleys"].keys())
    assert len(newly_added_exp23) == 4
    for name in newly_added_exp23:
        assert name not in merged_valleys, f"Duplicate valley {name}"
        merged_valleys[name] = _extract_new_valley_entry(
            name, val_json["new_valleys"][name], val_rel
        )
    verified_valleys = [merged_valleys[k] for k in sorted(merged_valleys)]
    assert len(verified_valleys) == 17
    assert all(v["n_imag"] == 0 for v in verified_valleys)

    # Update TS saddles (4 exact-Hessian N_imag=1, now 2 fully bidirectionally IRC-verified)
    irc_rel = _rel(irc_path)
    verified_ts_saddles = _build_verified_ts_saddles(
        prior["verified_ts_saddles"], irc_json, irc_rel
    )

    # Build honest in-progress scaffolds
    in_progress_scaffolds = _build_in_progress_scaffolds(
        alk_json, pol_json, fin_json, _rel(alk_path), _rel(pol_path), _rel(fin_path)
    )

    # Build def2-TZVPPD basis ladder
    tzvppd_conv = val_json["tzvppd_basis_convergence"]
    tzvppd_ladder_rows = {}
    for rxn in tzvppd_conv["ladder_reactions"]:
        tzvppd_ladder_rows[rxn["id"]] = {
            "label": rxn["label"],
            "atoms_ok": rxn["atoms_ok"],
            "charge_ok": rxn["charge_ok"],
            "spin_ok": rxn["spin_ok"],
            "dE_SVPD_kcal_mol": rxn["dE_SVPD_kcal_mol"],
            "dE_TZVPD_kcal_mol": rxn["dE_TZVPD_kcal_mol"],
            "dE_TZVPPD_kcal_mol": rxn["dE_TZVPPD_kcal_mol"],
            "shift_TZVPD_minus_SVPD_kcal_mol": rxn["shift_TZVPD_minus_SVPD_kcal_mol"],
            "shift_TZVPPD_minus_TZVPD_kcal_mol": rxn["shift_TZVPPD_minus_TZVPD_kcal_mol"],
            "shift_TZVPPD_minus_SVPD_kcal_mol": rxn["shift_TZVPPD_minus_SVPD_kcal_mol"],
            "dG_1M_298K_SVPD_kcal_mol": rxn["dG_1M_298K_SVPD_kcal_mol"],
            "dG_1M_298K_TZVPD_kcal_mol": rxn["dG_1M_298K_TZVPD_kcal_mol"],
            "dG_1M_298K_TZVPPD_kcal_mol": rxn["dG_1M_298K_TZVPPD_kcal_mol"],
        }
    tzvppd_basis_ladder = {
        "source_file": val_rel,
        "method": tzvppd_conv["method"],
        "geometry_source": tzvppd_conv["geometry_source"],
        "safdi_d1_status": "CLOSED_VIA_TZVPD_AND_TZVPPD_LADDER_GA_FLAGGED",
        "ladder_reactions": tzvppd_ladder_rows,
        "glycolaldehyde_pka_ladder": tzvppd_conv["glycolaldehyde_pka_ladder"],
        "basis_convergence_note": (
            "R9_cannizzaro_alkaline (-0.025 kcal/mol), R9_formic_deprot (-0.044), and "
            "R9_methoxide_protonation (0.000) plateau cleanly at TZVPD -> TZVPPD. "
            "R2_deprot_GA (-0.533 kcal/mol; pKa 9.93 -> 9.54 -> 9.15) has NOT plateaued, "
            "pointing to explicit first-shell water microsolvation in Sprint #2."
        ),
        "newly_unlocked_valleys_reactions_exp23_s1": val_json["newly_unlocked_reactions"],
    }

    # Build alkaline race sensitivity block
    alkaline_race_sensitivity = _build_alkaline_race_sensitivity(
        fin_json, val_json, safdi_json, sign_fix_check, _rel(fin_path), _rel(safdi_path)
    )

    # Update preserved ODE block's provenance strings for verified valleys & TS_R08_taut IRC
    ode_block = dict(prior["ch2o_hydration_mask_ode"])
    updated_prov = []
    for row in ode_block["reactions_provenance"]:
        r = dict(row)
        if r["rxn_id"] == "R2_enol":
            r["thermo_status"] = "VERIFIED_PYSCF_VALLEY"
            r["thermo_source"] = val_rel
        elif r["rxn_id"] == "R7_R08_taut":
            r["barrier_status"] = "VERIFIED_PYSCF_IRC"
            r["barrier_source"] = irc_rel
            r["barrier_note"] = "TS_R08_taut bidirectional IRC verified (686.18 ps cplx / 24.50 ns at 55.5 M, H2O sigma=2 exact)"
        elif r["rxn_id"] == "R8_R11_strecker":
            r["barrier_source"] = irc_rel
            r["barrier_note"] = "TS_R11_strecker_uncat bidirectional IRC verified; RC polished maxF=0.00732 eV/A (Safdi D4 closed)"
            r["thermo_source"] = val_rel
        elif r["rxn_id"] == "R10_mgx_tar":
            r["thermo_note"] = "MGX valley verified in exp23 S1; C3 (glyceraldehyde/DHA) pending"
        elif r["rxn_id"] == "R1_hyd":
            r["monomer_ch2oh2_valley_source"] = val_rel
        updated_prov.append(r)
    ode_block["reactions_provenance"] = updated_prov

    # Update Safdi closures
    safdi_closures = dict(prior["safdi_audit_closures"])
    safdi_closures["exp23_sprint1_audit"] = {
        "source_file": _rel(safdi_path),
        "verdict": safdi_json["verdict"],
        "exit_gate_recommendation": safdi_json["exit_gate_recommendation"],
        "spine_guard_check_drift": safdi_json["quantitative_receipts"]["spine_guard_check_drift"],
        "spine_guard_self_test": safdi_json["quantitative_receipts"]["spine_guard_self_test"],
        "sign_bug_line_947_fixed": True,
        "safdi_d4_closed": True,
        "safdi_d1_tzvppd_ladder_added": True,
        "decisive_finding": "Mixed TS8 K_hyd(1075) x continuum K_dep(4207) = K_add 4.52e6 M^-1 (18,548x above continuum 243.81) flips 298 K winner to Cannizzaro (rF2/rR09=0.48 pH 9 / 0.16 pH 10).",
    }

    # Update gate checks, headline metrics, valleys summary
    gate_checks = dict(prior["gate_checks"])
    gate_checks["min_8_verified_irc_ts_runs"] = False
    gate_checks["ode_all_11_loop_and_tar_steps_pyscf_verified"] = False
    gate_checks["ode_exit_gate_eligible"] = False
    gate_checks["ode_exit_gate_passed"] = False
    gate_checks["anion_tzvppd_basis_ladder_verified"] = True
    gate_checks["r11_rc_endpoint_maxF_lt_0p03_d4_closed"] = True
    gate_checks["exp23_s1_sign_bug_line_947_fixed"] = True
    gate_checks["alkaline_winner_robust_across_K_add_models"] = False

    headline = dict(prior["headline_metrics"])
    headline.update(
        {
            "exp22_verified_valleys_n_imag_0": 13,
            "exp23_s1_verified_valleys_n_imag_0": 17,
            "newly_added_valleys_exp23_s1": newly_added_exp23,
            "pending_valleys_count": 4,
            "rung4_ts_saddles_n_imag_1": 4,
            "rung4_ts_irc_verified": 2,
            "rung4_saddles_awaiting_irc": 2,
            "in_progress_unverified_ts_scaffolds": 2,
            "ode_dft_ts_coverage": "5/11",
            "ode_irc_coverage": "3/11",
            "glycolaldehyde_pKa_TZVPD_SVPD_298K_55p5M": 9.54,
            "glycolaldehyde_pKa_TZVPPD_SVPD_298K_55p5M": 9.15,
            "ts_r11_rc_polished_maxF_eV_A": 0.007323,
            "ts_r11_t_half_unimol_298K": "5.08e+11 yr",
            "ts_r08_taut_t_half_eckart_cplx_298K": "686.18 ps",
            "ts_r08_taut_t_half_55p5M_298K": "24.50 ns",
            "ts_r08_taut_irc_closure_err_298K_kcal_mol": 1.78e-15,
            "ts_r09_prelim_bofill_dG_1M_298K_kcal_mol": 14.179,
            "ts_r09_prelim_bofill_dG_1M_353K_eps60p9_kcal_mol": 15.518,
            "ts_r09_prelim_k_cap_298K_M1_s1": 843.99,
            "r_mgx_from_CH2O_GA_298K_kcal_mol": -18.8556,
            "exp23_s1_wall_times_s": {
                "irc_taut_r08w1_s": irc_json["summary"]["total_wall_s"],
                "valleys_and_tzvppd_s": val_json["total_wall_s"],
                "alkaline_race_initial_finalize_s": alk_json["total_wall_s_finalize"],
                "r09_bofill_polish_s": pol_json["total_wall_s"],
                "r09_damped_bofill_final_s": fin_json["total_wall_s"],
            },
        }
    )

    valleys_summary = dict(prior["valleys_upgrade_summary"])
    valleys_summary.update(
        {
            "exp22_s1_count": 13,
            "exp23_s1_count": 17,
            "newly_added_in_exp23_s1": newly_added_exp23,
            "pending_species": ["DHA", "glyceraldehyde", "erythrulose", "C3_enolate"],
            "n_unlocked_reactions_evaluated_exp23_s1": len(val_json["newly_unlocked_reactions"]),
            "exp23_s1_valleys_wall_s": val_json["total_wall_s"],
        }
    )

    next_run_handoff = {
        "target_cycle": "exp23_rung4_sprint2_microsolvation_and_ts_closure",
        "priority_queue": [
            "1. TS_R09_cannizzaro_anion final polish (maxF 0.204 -> <0.03 eV/A) + exact analytical def2-SVPD Hessian (n_imag=1) + bidirectional IRC from exp23_TS_R09_final_state.pkl.",
            "2. TS_F2_aldol_enolate_CH2O DF-B3LYP/def2-SVPD relaxation (maxF 1.92 -> <0.03 eV/A) + exact analytical Hessian (n_imag=1) + C3 alkoxide product valley + bidirectional IRC.",
            "3. Decisive explicit-water microsolvation check of CH2(OH)O-(H2O)3 & OH-(H2O)3 (and CH2(OH)2 + OH-(H2O)3) to settle the 18,548x continuum-vs-TS8 K_add winner flip (formose vs Cannizzaro) and GA pKa non-plateau.",
            "4. Complete TS_R08_w1 bidirectional IRC + endpoint Hessians (and confirm eps=60.9 SP at 353.15 K).",
            "5. Converge TS_F5_retro_aldol_C4 (def2-SVPD/TZVPD) and TS_F1_enol_Mg2plus (divalent metal check against the 2.17e+13 yr pH 7 neutral enolization wall).",
            "6. Relax and verify N_imag=0 for remaining 4 pending valleys: DHA, glyceraldehyde, erythrulose, and C3_enolate (def2-SVPD/TZVPD).",
        ],
        "pkl_checkpoints_on_disk": _enumerate_pkls(),
    }

    transparent_caveats = [
        "EXIT GATE STRICTLY NOT PASSED (PARTIAL_PROGRESS_IN_PROGRESS): 2/8 Rung 4 transition states have completed bidirectional IRC closure (TS_R11_strecker_uncat & TS_R08_taut; TS_R08_w1 & TS_F1_enol_w1 TS-only); 5/11 ODE reactions carry DFT TS barriers and 3/11 are IRC-verified.",
        "IN-PROGRESS UNVERIFIED TS SCAFFOLDS: TS_R09_cannizzaro_anion (Bofill n_imag=1, maxF=0.204 eV/A, hess_exact=false) and TS_F2_aldol_enolate_CH2O (n_imag=2, maxF=1.92 eV/A, HF/3-21G gas-phase placeholder thermo, symmetric Eckart fallback) are strictly marked ts_verified=false.",
        "WINNER-FLIPPING K_add UNCERTAINTY (18,548x): Pure continuum K_add=243.81 M^-1 favors formose F2 (rF2/rR09=8.8e3 pH 9 / 2.9e3 pH 10 at 298 K; 1.64e4 at pH 9 with TZVPPD pKa=9.15), whereas mixed TS8 K_hyd=1075 x continuum K_dep=4207 = 4.52e6 M^-1 flips 298 K winner to Cannizzaro (rF2/rR09=0.48 pH 9 / 0.16 pH 10). Explicit-water microsolvation in Sprint #2 is decisive.",
        "SAFDI EXP23 S1 SIGN-BUG FIX & D1/D4 CLOSURES: Fixed `-` -> `+ math.log10(qc.BULK_WATER_M)` at src/rung4_exp23_s1_alkaline_race.py:947 (353K_eps78p4 pKa(GA) 5.528 -> 9.017; primary 298K/353K_eps60p9 unaffected). TS_R11 RC polish (maxF 0.0753 -> 0.00732 eV/A) closed Safdi D4. TZVPPD ladder confirmed Cannizzaro/formic/methoxide plateau (<=0.044 kcal/mol) while R2_deprot_GA (-0.533 kcal/mol; pKa 9.93 -> 9.54 -> 9.15) still needs explicit water.",
        "CCSD(T) TS-ONLY MAE DISCLOSURE (preserved from exp22): Combined 5-check MAE = 3.4658 kcal/mol passes <= 4.0 (3 valleys MAE = 2.7529), while 2-TS subset alone is 4.5351 kcal/mol (> 4.0), driven by zwitterionic TS_R11_strecker_uncat (-7.5241 kcal/mol, T1 = 0.024566).",
        "NEUTRAL BSSE & METHANEDIOL SINK DISCLOSURES (preserved): Bare def2-SVP underestimates H-bonded barriers (TS_R08_w1 +14.54, TS_R08_taut +9.06/+9.24, TS_F1_enol_w1 +7.82 kcal/mol vs TZVP) and is banned from ODE ingestion. Net 2 CH2(OH)2(1M) -> C2(1M) + 2 H2O(55.5M) = -0.5767 kcal/mol; R_mgx_from_CH2O_GA = -18.8556 kcal/mol (strong tar sink).",
        "D3 H2O ROTATIONAL SYMMETRY (SIGMA=2) VERIFIED EXACT: TS_R08_taut IRC verifies H2O sigma=2 lowers dG‡ by exactly -0.4107 kcal/mol at 298.15 K (-0.4864 at 353.15 K, 2.000x faster). CH2(OH)2 C2 symmetry sigma=2 (+0.4107 kcal/mol) applied identically.",
    ]

    scorecard = {
        "schema_version": "1.2",
        "mission": prior["mission"],
        "rung": 4,
        "rung_name": prior["rung_name"],
        "cycle_id": CYCLE_ID,
        "prior_cycle_id": PRIOR_CYCLE_ID,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": _rel(Path(__file__)),
        "status": "PARTIAL_PROGRESS_IN_PROGRESS",
        "exit_gate_passed": False,
        "zero_biology_or_chemistry_lookup_tables": True,
        "zero_fitted_rate_constants": True,
        "ambient_box": prior["ambient_box"],
        "gate_checks": gate_checks,
        "headline_metrics": headline,
        "valleys_upgrade_summary": valleys_summary,
        "verified_valleys": verified_valleys,
        "verified_ts_saddles": verified_ts_saddles,
        "in_progress_scaffolds": in_progress_scaffolds,
        "tzvppd_basis_ladder": tzvppd_basis_ladder,
        "alkaline_race_sensitivity": alkaline_race_sensitivity,
        "ccsdt_checks": prior["ccsdt_checks"],
        "oh_basis_ladder": prior["oh_basis_ladder"],
        "ch2o_hydration_mask_ode": ode_block,
        "safdi_audit_closures": safdi_closures,
        "hf321g_sprint2_seeds": prior["hf321g_sprint2_seeds"],
        "next_run_handoff": next_run_handoff,
        "transparent_caveats": transparent_caveats,
        "deliverables": {
            **prior["deliverables"],
            "toy_html_exists": TOY_HTML.is_file(),
        },
    }

    with SCORECARD_PATH.open("w", encoding="utf-8") as fh:
        json.dump(scorecard, fh, indent=2)
        fh.write("\n")

    print(
        f"Wrote {_rel(SCORECARD_PATH)} | valleys={len(verified_valleys)} "
        f"| verified_TS={len(verified_ts_saddles)} (IRC=2) "
        f"| in_progress_TS={len(in_progress_scaffolds)} "
        f"| sign_bug_fixed={sign_fix_check['fixed_in_source']} "
        f"| exit_gate_passed=False"
    )


if __name__ == "__main__":
    main()
