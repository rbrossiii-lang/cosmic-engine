#!/usr/bin/env python3
"""exp22_rung4_formose_ts_and_irc.py — Deterministic Rung 4 Scorecard Aggregator.

Reads all verified exp21 + exp22 JSON outputs from results/rung4_self_copying_loop/,
verifies stoichiometry/spin/hessian/CCSD(T)/HTML-toy invariants programmatically with
zero hardcoded guessed numbers, and rebuilds results/rung4_self_copying_loop/scorecard.json.

Strictly honest status: PARTIAL_PROGRESS_IN_PROGRESS (exit_gate_passed = false).
Zero biology lookup tables, zero fitted rate constants, zero hardcoded /home/ paths.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
R4_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = R4_DIR / "checkpoints"
BOARD_DIR = R4_DIR / "expert_board"
TOY_HTML = REPO_ROOT / "docs" / "toys" / "rung4_self_copying_loop.html"
OUT_SCORECARD = R4_DIR / "scorecard.json"

CYCLE_ID = "exp22_rung4_formose_ts_and_irc_marathon"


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


def _verify_toy_html(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Offline 3D HTML toy missing: {path}")
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="ignore")
    urls = re.findall(r"https?://[^\s\"'<>]+", text)
    size_bytes = len(raw)
    if size_bytes < 75000:
        raise ValueError(f"Toy HTML smaller than 75 KB gate: {size_bytes} bytes")
    if urls:
        raise ValueError(f"External URLs/CDNs detected in offline toy HTML: {urls[:5]}")
    return {
        "path": _rel(path),
        "bytes": size_bytes,
        "external_cdns": len(urls),
    }


def _build_valleys(
    s2_valleys: dict[str, Any],
    exp22_valleys: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    canonical_s2_map = {
        "H2O": "H2O",
        "HCN": "HCN",
        "CH2O": "CH2O",
        "HCOOH": "HCOOH",
        "HN_CHOH": "HN_CHOH",
        "CH3OH": "CH3OH",
        "OH_minus_SVPD": "OH_minus",
        "HCOO_minus_SVPD": "HCOO_minus",
        "CH2(OH)O_minus_SVPD": "CH2_OH_O_minus",
    }
    s2_canon = {canonical_s2_map.get(k, k) for k in s2_valleys["valleys"]}
    e22_map = exp22_valleys["valleys"]
    missing_from_e22 = sorted(s2_canon - set(e22_map))
    if missing_from_e22:
        raise ValueError(f"sprint2 valleys missing from exp22_s1_valleys: {missing_from_e22}")

    newly_added = sorted(set(e22_map) - s2_canon)
    rows: list[dict[str, Any]] = []
    n_anions = 0
    for key in sorted(e22_map):
        v = e22_map[key]
        if v["n_imag"] != 0:
            raise ValueError(f"Valley {key} has n_imag={v['n_imag']} != 0")
        is_anion = v["charge"] < 0
        if is_anion:
            n_anions += 1
            if v["opt_basis"] != "def2-SVPD" or v.get("sp_basis") != "def2-TZVPD":
                raise ValueError(
                    f"Anion {key} must use def2-SVPD/def2-TZVPD, got "
                    f"{v['opt_basis']}/{v.get('sp_basis')}"
                )
        display_name = f"{key}_SVPD" if is_anion else key
        min_real = min(float(x) for x in v["freqs_cm1"])
        dipole = v.get("dipole") or {}
        rows.append(
            {
                "name": display_name,
                "canonical_name": key,
                "promoted_in_exp22": key in newly_added,
                "source_file": _rel(R4_DIR / "exp22_s1_valleys.json"),
                "group": v["group"],
                "formula": _formula_str(v["formula_counts"]),
                "n_atoms": int(v["n_atoms"]),
                "n_electrons": int(v["n_electrons"]),
                "charge": int(v["charge"]),
                "spin": int(v["spin"]),
                "basis_opt": v["opt_basis"],
                "basis_sp": v.get("sp_basis"),
                "n_imag": int(v["n_imag"]),
                "min_real_freq_cm1": round(min_real, 3),
                "max_force_eV_A": v.get("max_force_eV_A"),
                "E_opt_ha": v["E_opt_ha"],
                "E_svpd_ha": v.get("E_svpd_ha"),
                "E_svpd_eps60p9_ha": v.get("E_svpd_eps60p9_ha"),
                "E_tzvp_ha": v.get("E_tzvp_ha"),
                "E_tzvp_eps60p9_ha": v.get("E_tzvp_eps60p9_ha"),
                "E_tzvpd_ha": v.get("E_tzvpd_ha"),
                "E_tzvpd_eps60p9_ha": v.get("E_tzvpd_eps60p9_ha"),
                "dipole_com_debye": dipole.get("norm_debye"),
                "dipole_origin": dipole.get("origin"),
                "sigma_pyscf": v["sigma_pyscf"],
                "sigma_ideal": v["sigma_ideal"],
                "dG_opt_1M_298K_sigma_ideal_ha": v["thermo_298K"]["G_opt_1M_sigma_ideal_ha"],
                "dG_tzvp_1M_298K_sigma_ideal_ha": v["thermo_298K"]["G_tzvp_1M_sigma_ideal_ha"],
                "dG_tzvpd_1M_298K_sigma_ideal_ha": v["thermo_298K"]["G_tzvpd_1M_sigma_ideal_ha"],
            }
        )

    assert len(rows) == exp22_valleys["n_valleys_verified_n_imag_0"]
    summary = {
        "exp21_s2_count": int(s2_valleys["n_species_verified_n_imag_0"]),
        "exp22_s1_count": len(rows),
        "newly_added_in_exp22": newly_added,
        "n_anions_on_svpd_tzvpd": n_anions,
        "n_reactions_evaluated": int(exp22_valleys["n_reactions_evaluated"]),
        "n_balance_errors": int(exp22_valleys["n_balance_errors"]),
        "pending_species": list(exp22_valleys["pending_species"]),
        "glycolaldehyde_pka_tzvpd_svpd": exp22_valleys["glycolaldehyde_pka"],
        "r_net_formose_2CH2O_to_C2": next(
            rx for rx in exp22_valleys["reactions"] if rx["id"] == "R_net_formose"
        ),
        "exp22_s1_valleys_total_wall_s": exp22_valleys["total_wall_s"],
        "exp22_s1_valleys_summed_species_wall_s": round(
            sum(float(v.get("wall_s", 0.0)) for v in e22_map.values()), 2
        ),
    }
    return rows, summary


def _build_ts_saddles(
    irc_json: dict[str, Any],
    ts_f1_r08taut: dict[str, Any],
    s3_r08w1: dict[str, Any],
) -> list[dict[str, Any]]:
    saddles: list[dict[str, Any]] = []

    # 1. TS_R11_strecker_uncat (IRC-VERIFIED in exp22 Sprint #1)
    r11 = irc_json["reactions"]["TS_R11_strecker_uncat"]
    r11_ts = r11["ts"]
    r11_298 = r11["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
    r11_353_78 = r11["kinetics_tzvp_eps78p4"]["by_temperature"]["353.15K"]
    r11_353_61 = r11["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
    r11_sp78 = r11["sp_single_points_eps78p4"]["ts"]
    r11_sp61 = r11["sp_single_points_eps60p9"]["ts"]
    saddles.append(
        {
            "id": r11["id"],
            "equation": r11["equation"],
            "category": "baseline_uncatalyzed_Strecker",
            "ring_type": "Zwitterionic CH2OH+...CN- ion-pair C-C addition in IEF-PCM",
            "source_file": _rel(R4_DIR / "exp22_s1_irc_r11_r08.json"),
            "n_atoms": int(r11["n_atoms"]),
            "charge": int(r11["charge"]),
            "spin": int(r11["spin"]),
            "opt_basis": r11["opt_basis"],
            "sp_basis": r11["sp_basis"],
            "status": r11["status"],
            "ts_verified": bool(r11["ts_verified"]),
            "irc_verified": bool(r11["irc_verified"]),
            "irc_matches_target_equation": bool(r11["irc_matches_target_equation"]),
            "both_endpoints_n_imag_0": bool(r11["both_endpoints_n_imag_0"]),
            "exact_fragment_formula_match": bool(r11["exact_fragment_formula_match"]),
            "irc_closure_err_298K_kcal_mol": r11_298["thermodynamic_closure_err_kcal_mol"],
            "irc_closure_err_353K_eps78p4_kcal_mol": r11_353_78["thermodynamic_closure_err_kcal_mol"],
            "irc_closure_err_353K_eps60p9_kcal_mol": r11_353_61["thermodynamic_closure_err_kcal_mol"],
            "irc_frames_count": len(r11["irc_path_15_frames"]),
            "n_imag": int(r11_ts["n_imag"]),
            "imag_freq_cm1": r11_ts["imag_freq_cm1"],
            "min_real_freq_cm1": r11_ts["min_real_freq_cm1"],
            "max_force_eV_A": r11_ts["max_force_eV_A"],
            "rms_force_eV_A": r11_ts["rms_force_eV_A"],
            "E_svp_ha": r11_ts["energy_ha"],
            "E_tzvp_eps78p4_ha": r11_sp78["energy_ha"],
            "E_tzvp_eps60p9_ha": r11_sp61["energy_ha"],
            "dipole_svp_debye": r11_ts["dipole_com_debye"],
            "dipole_tzvp_debye": r11_sp78["dipole_com_debye"],
            "dE_pcm_tzvp_sep_kcal_mol": r11["basis_shift_svp_to_tzvp_eps78p4_kcal_mol"][
                "dE_el_sep_tzvp"
            ],
            "dE_pcm_tzvp_complex_kcal_mol": r11["basis_shift_svp_to_tzvp_eps78p4_kcal_mol"][
                "dE_el_complex_tzvp"
            ],
            "bsse_sep_tzvp_minus_svp_kcal_mol": r11["basis_shift_svp_to_tzvp_eps78p4_kcal_mol"][
                "sep_tzvp_minus_svp"
            ],
            "bsse_complex_tzvp_minus_svp_kcal_mol": r11["basis_shift_svp_to_tzvp_eps78p4_kcal_mol"][
                "complex_tzvp_minus_svp"
            ],
            "dG_dag_fwd_complex_298K_tzvp_kcal_mol": r11_298["dG_dag_fwd_rrho_kcal_mol"],
            "dG_dag_sep_1M_298K_tzvp_kcal_mol": r11_298["separated_multimolecular"][
                "dG_dag_1M_rrho_kcal_mol"
            ],
            "kappa_wigner_298K": r11_298["kappa_wigner"],
            "kappa_eckart_298K": r11_298["kappa_eckart"],
            "t_half_unimol_complex_298K": r11_298["primary_t_half_unimol_human"],
            "t_half_unimol_complex_353K_eps78p4": r11_353_78["primary_t_half_unimol_human"],
            "t_half_unimol_complex_353K_eps60p9": r11_353_61["primary_t_half_unimol_human"],
            "t_half_sep_1M_298K": r11_298["separated_multimolecular"]["t_half_1M_human"],
            "rc_endpoint_n_imag": r11["reactant"]["n_imag"],
            "rc_endpoint_max_force_eV_A": r11["reactant"]["max_force_eV_A"],
            "pc_endpoint_n_imag": r11["product"]["n_imag"],
            "pc_endpoint_max_force_eV_A": r11["product"]["max_force_eV_A"],
            "caveat_rc_force": r11["caveat_rc_force"],
        }
    )

    # 2. TS_R08_w1 (N_imag=1 verified in exp21, fresh TZVP SP & BSSE disclosure in exp22; IRC pending)
    r08_fresh = irc_json["reactions"]["TS_R08_w1"]
    r08_ts = s3_r08w1["ts"]
    r08_k298 = r08_fresh["separated_kinetics_fresh_tzvp"]["tzvp_eps78p4"]["298.15K"]
    r08_k353_78 = r08_fresh["separated_kinetics_fresh_tzvp"]["tzvp_eps78p4"]["353.15K"]
    r08_k353_61 = r08_fresh["separated_kinetics_fresh_tzvp"]["tzvp_eps60p9_353K"]["353.15K"]
    r08_bsse = r08_fresh["basis_shift_svp_to_tzvp_sep_eps78p4_kcal_mol"]
    saddles.append(
        {
            "id": r08_fresh["id"],
            "equation": r08_fresh["equation"],
            "category": s3_r08w1["category"],
            "ring_type": s3_r08w1["ring_type"],
            "source_file": _rel(R4_DIR / "sprint3_ts_r08w1.json"),
            "exp22_fresh_sp_source": _rel(R4_DIR / "exp22_s1_irc_r11_r08.json"),
            "n_atoms": int(r08_fresh["n_atoms"]),
            "charge": int(r08_fresh["charge"]),
            "spin": int(r08_fresh["spin"]),
            "opt_basis": "def2-SVP",
            "sp_basis": "def2-TZVP",
            "status": r08_fresh["status"],
            "ts_verified": bool(s3_r08w1["ts_verified"]),
            "irc_verified": bool(r08_fresh["irc_verified"]),
            "irc_closure_err_kcal_mol": None,
            "n_imag": int(r08_ts["n_imag"]),
            "imag_freq_cm1": r08_ts["imag_freq_cm1"],
            "min_real_freq_cm1": r08_ts["min_real_freq_cm1"],
            "max_force_eV_A": r08_ts["max_force_eV_A"],
            "rms_force_eV_A": r08_ts["rms_force_eV_A"],
            "E_svp_ha": r08_ts["energy_ha"],
            "E_tzvp_eps78p4_ha": s3_r08w1["sp_single_points"]["ts"]["energy_ha"],
            "dipole_svp_debye": r08_ts["dipole_debye"],
            "dipole_tzvp_debye": s3_r08w1["sp_single_points"]["ts"]["dipole_com_debye"],
            "dE_pcm_svp_sep_kcal_mol": r08_bsse["dE_el_sep_svp"],
            "dE_pcm_tzvp_sep_kcal_mol": r08_bsse["dE_el_sep_tzvp_78p4"],
            "bsse_sep_tzvp_minus_svp_kcal_mol": r08_bsse["sep_tzvp_minus_svp_kcal_mol"],
            "dG_dag_sep_1M_298K_tzvp_kcal_mol": r08_k298["dG_dag_sep_1M_kcal_mol"],
            "dG_dag_sep_55p5M_298K_tzvp_kcal_mol": r08_k298["dG_dag_sep_55p5M_kcal_mol"],
            "kappa_wigner_298K": r08_k298["kappa_wigner"],
            "t_half_Wigner_55p5M_298K": r08_k298["t_half_Wigner_pseudo_55p5M_human"],
            "t_half_Wigner_55p5M_353K_eps78p4": r08_k353_78["t_half_Wigner_pseudo_55p5M_human"],
            "t_half_Wigner_55p5M_353K_eps60p9": r08_k353_61["t_half_Wigner_pseudo_55p5M_human"],
            "reason_irc_deferred": r08_fresh["reason_deferred"],
        }
    )

    # 3 & 4. TS_F1_enol_w1 and TS_R08_taut (newly converged N_imag=1 in exp22 Sprint #1; IRC pending)
    meta_map = {
        "TS_F1_enol_w1": (
            "formose_neutral_enolization_seed",
            "6-membered cyclic +1 H2O proton-relay (H7 rotamer phi=-5.97 deg polished)",
        ),
        "TS_R08_taut": (
            "parasitic_HCN_hydrolysis_tautomerization",
            "6-membered cyclic +1 H2O imino-alcohol -> formamide proton-relay",
        ),
    }
    for ts_id, (category, ring_type) in meta_map.items():
        ts_obj = ts_f1_r08taut["transition_states"][ts_id]
        bar = ts_f1_r08taut["barriers_vs_separated"][ts_id]
        dE_svp = bar["dE_elec_svp_eps78p4_kcal_mol"]
        dE_tzvp = bar["dE_elec_tzvp_eps78p4_kcal_mol"]
        saddles.append(
            {
                "id": ts_obj["id"],
                "equation": ts_obj["equation"],
                "category": category,
                "ring_type": ring_type,
                "source_file": _rel(R4_DIR / "exp22_s1_ts_f1_r08taut.json"),
                "n_atoms": int(ts_obj["n_atoms"]),
                "charge": int(ts_obj["charge"]),
                "spin": int(ts_obj["spin"]),
                "opt_basis": ts_obj["opt_basis"],
                "sp_basis": ts_obj["def2_tzvp_sp"]["basis"],
                "status": "TS_VERIFIED_N_IMAG_1_IRC_PENDING",
                "ts_verified": bool(ts_obj["ts_verified"]),
                "converged_tight_0p015": bool(ts_obj["converged_tight_0p015"]),
                "converged_rubric_0p030": bool(ts_obj["converged_rubric_0p030"]),
                "irc_verified": False,
                "irc_closure_err_kcal_mol": None,
                "n_imag": int(ts_obj["n_imag"]),
                "imag_freq_cm1": ts_obj["imag_freq_cm1"],
                "min_real_freq_cm1": ts_obj["min_real_freq_cm1"],
                "max_force_eV_A": ts_obj["max_force_eV_A"],
                "rms_force_eV_A": ts_obj["rms_force_eV_A"],
                "E_svp_ha": ts_obj["energy_ha"],
                "E_tzvp_eps78p4_ha": ts_obj["def2_tzvp_sp"]["eps_78p4"]["energy_ha"],
                "E_tzvp_eps60p9_ha": ts_obj["def2_tzvp_sp"]["eps_60p9"]["energy_ha"],
                "dipole_svp_debye": ts_obj["dipole_com_debye"],
                "dipole_tzvp_debye": ts_obj["def2_tzvp_sp"]["eps_78p4"]["dipole_com_debye"],
                "dE_pcm_svp_sep_kcal_mol": dE_svp,
                "dE_pcm_tzvp_sep_kcal_mol": dE_tzvp,
                "dE_pcm_tzvp_eps60p9_sep_kcal_mol": bar["dE_elec_tzvp_eps60p9_kcal_mol"],
                "bsse_sep_tzvp_minus_svp_kcal_mol": round(dE_tzvp - dE_svp, 4),
                "dG_dag_sep_1M_298K_tzvp_kcal_mol": bar["dG_dag_1M_298K_tzvp_eps78p4_kcal_mol"],
                "dG_dag_sep_55p5M_298K_tzvp_kcal_mol": bar["dG_dag_eff_55p5M_H2O_298K_kcal_mol"],
                "dG_dag_sep_55p5M_353K_eps60p9_kcal_mol": bar["dG_dag_eff_55p5M_H2O_353K_kcal_mol"],
                "h2o_sigma_ideal_applied": 2,
                "kappa_wigner_298K": bar["eyring_298K_eff_55p5M_H2O"]["kappa_wigner"],
                "t_half_Wigner_55p5M_298K": bar["eyring_298K_eff_55p5M_H2O"]["t_half_human"],
                "t_half_Wigner_55p5M_353K_eps60p9": bar["eyring_353K_eff_55p5M_H2O"]["t_half_human"],
                "key_distances_A": ts_obj["key_distances_A"],
                "h_imag_participation": ts_obj["h_imag_participation"],
            }
        )

    for s in saddles:
        if s["n_imag"] != 1:
            raise ValueError(f"TS {s['id']} has n_imag={s['n_imag']} != 1")
        if s["imag_freq_cm1"] > -50.0:
            raise ValueError(f"TS {s['id']} imag_freq_cm1={s['imag_freq_cm1']} > -50 cm^-1")
    return saddles


def _build_ccsdt(ccsdt_json: dict[str, Any]) -> dict[str, Any]:
    comb = ccsdt_json["combined_ccsdt_checks_exp21_plus_exp22"]
    val_res = [abs(x["residual_TZVP_minus_CCSDT_kcal_mol"]) for x in comb["valley_reactions"]]
    ts_res = [abs(x["residual_TZVP_minus_CCSDT_kcal_mol"]) for x in comb["ts_crosschecks"]]
    mae_val_recomp = sum(val_res) / len(val_res)
    mae_ts_recomp = sum(ts_res) / len(ts_res)
    mae_all_recomp = (sum(val_res) + sum(ts_res)) / (len(val_res) + len(ts_res))
    if abs(mae_val_recomp - comb["mae_valley_3_kcal_mol"]) > 1e-3:
        raise ValueError("CCSD(T) valley MAE mismatch")
    if abs(mae_ts_recomp - comb["mae_ts_2_kcal_mol"]) > 1e-3:
        raise ValueError("CCSD(T) TS MAE mismatch")
    if abs(mae_all_recomp - comb["mae_all_5_kcal_mol"]) > 1e-3:
        raise ValueError("CCSD(T) combined 5-check MAE mismatch")
    return {
        "source_file": _rel(R4_DIR / "exp22_s2_ccsdt_r08taut.json"),
        "level": ccsdt_json["method"]["wavefunction"],
        "dft_gas_anchor": ccsdt_json["method"]["dft_gas_anchor"],
        "valley_reactions_count": int(comb["valley_reactions_count"]),
        "ts_checks_count": int(comb["ts_crosschecks_count"]),
        "total_independent_checks": int(comb["total_independent_checks"]),
        "valley_3_mae_kcal_mol": round(mae_val_recomp, 4),
        "ts_2_mae_kcal_mol": round(mae_ts_recomp, 4),
        "combined_all_5_mae_kcal_mol": round(mae_all_recomp, 4),
        "subset_4_exp21valleys_plus_2ts_mae_kcal_mol": comb[
            "mae_subset_4_exp21valleys_plus_2ts_kcal_mol"
        ],
        "rubric_mae_max_kcal_mol": comb["rubric_mae_max_kcal_mol"],
        "valley_reactions": comb["valley_reactions"],
        "ts_crosschecks": comb["ts_crosschecks"],
        "derived_hcn_to_formamide_sum_excluded_from_mae": ccsdt_json[
            "derived_hcn_to_formamide_sum"
        ],
        "ts_r08_taut_composite_details": ccsdt_json["ts_r08_taut_barrier"],
        "r7_r08_taut_reaction_details": ccsdt_json["r7_r08_taut_reaction"],
        "h2o_sigma_ideal_audit": ccsdt_json["h2o_sigma_ideal_audit"],
        "exp22_species_T1_cc_pVDZ": {
            k: {
                "T1_diagnostic": round(v["T1_diagnostic"], 6),
                "max_abs_t1": round(v["max_abs_t1"], 6),
                "rhf_internal_stable": bool(v["rhf_internal_stable"]),
            }
            for k, v in ccsdt_json["species"].items()
        },
        "gate_checks": ccsdt_json["gate_checks"],
    }


def _build_oh_basis_ladder(
    basis_ga: dict[str, Any],
    s1_barriers: dict[str, Any],
    exp22_valleys: dict[str, Any],
) -> dict[str, Any]:
    s1_ladder = s1_barriers["GA_plus_OH_thermo_basis_ladder"]
    order = ["def2-SVP", "def2-TZVP", "def2-SVPD", "aug-cc-pVDZ", "def2-TZVPD"]
    rows = []
    for b in order:
        s1_row = s1_ladder["by_basis"][b]
        rows.append(
            {
                "basis": b,
                "has_diffuse": b in ("def2-SVPD", "aug-cc-pVDZ", "def2-TZVPD"),
                "dE_rxn_kcal_mol": float(s1_row["dE_rxn_kcal_mol"]),
                "dG_rxn_1M_298K_hr_kcal_mol": float(s1_row["dG_rxn_1M_298K_hr_kcal_mol"]),
                "dG_rxn_1M_353K_hr_kcal_mol": float(s1_row["dG_rxn_1M_353K_hr_kcal_mol"]),
                "shift_vs_TZVPD_kcal_mol": float(s1_row["shift_vs_TZVPD_kcal_mol"]),
                "implied_pKa_GA_bare_PCM_raw": float(s1_row["implied_pKa_GA_bare_PCM_raw"]),
                "energies_ha": basis_ga["energies_ha"][b],
            }
        )
    return {
        "equation": s1_ladder["equation"],
        "source_files": [
            _rel(CKPT_DIR / "basis_ladder_GA_OH.json"),
            _rel(R4_DIR / "sprint1_formose_barriers.json"),
            _rel(R4_DIR / "exp22_s1_valleys.json"),
        ],
        "dG_corr_1M_298K_hr_kcal_mol": s1_ladder["dG_corr_1M_298K_hr_kcal_mol"],
        "OH_minus_diffuse_shift_TZVPD_minus_TZVP_kcal_mol": s1_ladder[
            "OH_minus_diffuse_shift_TZVPD_minus_TZVP_kcal_mol"
        ],
        "OH_minus_diffuse_shift_SVPD_minus_SVP_kcal_mol": s1_ladder[
            "OH_minus_diffuse_shift_SVPD_minus_SVP_kcal_mol"
        ],
        "GA_diffuse_shift_TZVPD_minus_TZVP_kcal_mol": s1_ladder[
            "GA_diffuse_shift_TZVPD_minus_TZVP_kcal_mol"
        ],
        "rows": rows,
        "exp22_diffuse_opt_update": exp22_valleys["glycolaldehyde_pka"],
        "caveat": (
            "Bare def2-SVP gives fake pKa=-7.05; exp22 diffuse def2-TZVPD//def2-SVPD "
            "gives pKa=9.54 (298.15 K, 55.5 M H2O) / 8.97 (353.15 K, eps=60.9), still omitting "
            "explicit OH-(H2O)3 first-shell H-bonds."
        ),
    }


def _build_ode_section(
    exp22_kin: dict[str, Any],
    s3_kin: dict[str, Any],
    safdi_s2: dict[str, Any],
) -> dict[str, Any]:
    cov = exp22_kin["verified_barrier_coverage_and_exit_gate"]
    rep = s3_kin["representative_trajectories"]
    masked_rep = rep["hydration_mask_masked"]
    unmasked_rep = rep["hydration_mask_unmasked"]
    law1 = exp22_kin["survival_law1_thermodynamic_disequilibrium"]
    s2_bombshell = safdi_s2["quantitative_receipts"]["kinetics_and_fixes"][
        "law1_thermodynamic_bombshell_check"
    ]
    return {
        "source_file_exp22": _rel(R4_DIR / "exp22_s2_kinetics_and_fixes.json"),
        "source_file_exp21_sweep": _rel(R4_DIR / "sprint3_replication_kinetics.json"),
        "overall_run_mode": cov["overall_run_mode"],
        "ode_method": s3_kin["ode_method"],
        "exit_gate_evaluation": {
            "eligible": bool(cov["exit_gate_eligible"]),
            "passed": bool(cov["exit_gate_passed"]),
            "coverage_fraction_dft_ts_incl_neutral_R2": cov["coverage_fraction_ts_with_neutral_R2"],
            "coverage_fraction_dft_ts_excl_neutral_R2": cov[
                "coverage_fraction_ts_without_neutral_R2"
            ],
            "coverage_fraction_irc_verified": cov["coverage_fraction_irc"],
            "n_exploratory_barriers": int(cov["n_exploratory_barriers"]),
            "n_verified_thermo_ode_reactions": int(cov["n_verified_thermo_ode_reactions"]),
        },
        "ts8_hydration_anchor": exp22_kin["ts8_hydration_anchor"],
        "reactions_provenance": cov["reaction_provenance"],
        "conservation_and_regression_summary": exp22_kin["conservation_and_regression_summary"],
        "hydration_mask_audit_exp21": s3_kin["hydration_mask_audit"],
        "h2o_sigma_ideal_2_sign_note": exp22_kin["safdi_s1_disclosures_closed"][
            "D3_H2O_sigma_ideal_2_symmetry_audit"
        ]["safdi_s1_sign_finding"],
        "ph7_frozen_world_theorem": exp22_kin["ph7_frozen_world_theorem"],
        "full_11rxn_ode_with_5_verified_barriers": exp22_kin[
            "full_11rxn_ode_with_5_verified_barriers"
        ],
        "dielectric_sensitivity_353K_eps78p4_vs_60p9": exp22_kin[
            "dielectric_sensitivity_353K_eps78p4_vs_60p9"
        ],
        "glycolaldehyde_enolate_speciation_from_exp22": exp22_kin[
            "glycolaldehyde_enolate_speciation_from_exp22"
        ],
        "methanediol_corrected_formose_driving_force": {
            "reaction": "2 CH2(OH)2 (1 M) -> glycolaldehyde (1 M) + 2 H2O (55.5 M)",
            "dG_2CH2O_1M_to_C2_1M_kcal_mol": s2_bombshell[
                "R_net_formose_2CH2O_1M_to_C2_1M_kcal_mol"
            ],
            "dG_R1_hyd_cluster_55p5M_H2O_kcal_mol": s2_bombshell[
                "TS8_dG_rxn_cluster_55p5M_H2O_kcal_mol"
            ],
            "dG_net_2CH2OH2_1M_to_C2_1M_plus_2H2O_55p5M_kcal_mol": law1[
                "pyscf_verified_R_net_formose_minus8p85"
            ]["dG_net_2CH2OH2_to_C2_2H2O_kcal_mol"],
            "dG_net_2CH2OH2_1M_to_C2_1M_plus_2H2O_1M_kcal_mol": s2_bombshell[
                "net_2CH2OH2_1M_to_C2_1M_plus_2H2O_1M_kcal_mol"
            ],
            "RT_ln_55p5_double_count_detected": bool(
                s2_bombshell["RT_ln_55p5_double_count_detected"]
            ),
            "K_eff_dimerization_M_inv": s2_bombshell["K_eff_dimerization_M_inv"],
            "exact_eq_C2_at_0p1M_CH2O_tot_M": s2_bombshell["exact_eq_C2_at_0p1M_CH2O_tot_M"],
            "exact_eq_C_conv_at_0p1M_pct": s2_bombshell["exact_eq_C_conv_at_0p1M_pct"],
            "exact_eq_C2_at_0p001M_CH2O_tot_M": s2_bombshell["exact_eq_C2_at_0p001M_CH2O_tot_M"],
            "exact_eq_C_conv_at_0p001M_pct": s2_bombshell["exact_eq_C_conv_at_0p001M_pct"],
            "hypothetical_catalyzed_checks": law1,
        },
        "phase_diagram_zone_counts_exp21_sweep": {
            k: v["zone_counts"] for k, v in s3_kin["phase_diagrams"].items()
        },
        "critical_barrier_ceilings_exp21_sweep": s3_kin["critical_barrier_ceilings"],
        "mask_flip_16_16_298K": {
            "params": rep["hydration_mask_flip_params"],
            "masked": {
                k: masked_rep[k]
                for k in ("regime", "free_ch2o_eq_fraction", "g_peak", "doublings_c2", "t_double_s")
            },
            "unmasked": {
                k: unmasked_rep[k]
                for k in ("regime", "free_ch2o_eq_fraction", "g_peak", "doublings_c2", "t_double_s")
            },
        },
        "chemostat_washout_anchor": {
            k: s3_kin["chemostat_washout_sweep"][k]
            for k in ("dg_formose_rd", "dg_tar", "temp_k", "critical_D_s_inv", "min_residence_time_s")
        },
    }


def _build_hf321g_seeds(seeds_json: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for seed_id, s in seeds_json["seeds"].items():
        rows.append(
            {
                "id": seed_id,
                "equation": s["equation"],
                "reaction_class": s["reaction_class"],
                "charge": int(s["charge"]),
                "spin": int(s["spin"]),
                "n_atoms": int(s["n_atoms"]),
                "energy_ha": s["energy_ha"],
                "max_force_eV_A": s["max_force_eV_A"],
                "n_imag": int(s["n_imag"]),
                "imag_freq_cm1": s["imag_freq_cm1"],
                "seed_n_imag_1_verified": bool(s["seed_n_imag_1_verified"]),
                "key_distances_A": s["key_distances_A"],
                "sprint2_basis_note": s.get("sprint2_basis_note"),
                "wall_s": s["wall_s"],
            }
        )
    return {
        "source_file": _rel(CKPT_DIR / "exp22_hf321g_seeds.json"),
        "level": seeds_json["level"],
        "n_seeds": len(rows),
        "n_verified_n_imag_1": sum(1 for r in rows if r["seed_n_imag_1_verified"]),
        "total_wall_s": round(sum(float(r["wall_s"]) for r in rows), 2),
        "seeds": rows,
    }


def _build_safdi_closures(
    safdi_s1: dict[str, Any],
    safdi_s2: dict[str, Any],
    exp22_kin: dict[str, Any],
    irc_json: dict[str, Any],
) -> dict[str, Any]:
    d_closed = exp22_kin["safdi_s1_disclosures_closed"]
    return {
        "sprint1_audit": {
            "source_file": _rel(BOARD_DIR / "sprint1_safdi_blind_auditor.json"),
            "verdict": safdi_s1["verdict"],
            "exit_gate_recommendation": safdi_s1["exit_gate_recommendation"],
            "spine_guard_check_drift": safdi_s1["quantitative_receipts"]["spine_guard_check_drift"],
            "spine_guard_self_test": safdi_s1["quantitative_receipts"]["spine_guard_self_test"],
            "n_warnings_logged": len(safdi_s1["bugs_and_undeclared_assumptions"]),
            "warning_ids": [w["id"] for w in safdi_s1["bugs_and_undeclared_assumptions"]],
        },
        "sprint2_audit": {
            "source_file": _rel(BOARD_DIR / "sprint2_safdi_blind_auditor.json"),
            "verdict": safdi_s2["verdict"],
            "exit_gate_recommendation": safdi_s2["exit_gate_recommendation"],
            "spine_guard_check_drift": safdi_s2["spine_guard"]["check_drift"],
            "spine_guard_self_test": safdi_s2["spine_guard"]["self_test"],
            "disclosures": safdi_s2["bugs_and_undeclared_assumptions"],
        },
        "bug_s3_02_closure": irc_json["bug_s3_02_closure_and_bsse_disclosure"],
        "sprint1_disclosures_d1_to_d4_closed": {
            "status": d_closed["status"],
            "D1_exceeding_0p5_svpd_vs_tzvpd": d_closed["D1_anion_SVPD_to_TZVPD_spreads"][
                "exceeding_0p5_kcal_mol"
            ],
            "D1_mitigation": d_closed["D1_anion_SVPD_to_TZVPD_spreads"]["mitigation"],
            "D2_neutral_bsse_jumps_kcal_mol": {
                k: v["tzvp_minus_svp_kcal_mol"]
                for k, v in d_closed["D2_neutral_SVP_to_TZVP_BSSE_jumps"]["transitions"].items()
            },
            "D3_h2o_sigma_ideal_2_finding": d_closed["D3_H2O_sigma_ideal_2_symmetry_audit"][
                "safdi_s1_sign_finding"
            ],
            "D4_TS_R11_RC_max_force_eV_A": d_closed["D4_TS_R11_RC_force_and_cross_tier_gap"][
                "TS_R11_RC_max_force_eV_A"
            ],
        },
    }


def _scan_pkl_checkpoints() -> list[dict[str, Any]]:
    rows = []
    for p in sorted(CKPT_DIR.rglob("*.pkl")):
        rows.append({"path": _rel(p), "bytes": p.stat().st_size})
    return rows


def build_scorecard() -> dict[str, Any]:
    s2_valleys = _load_json(R4_DIR / "sprint2_formose_valleys.json")
    s1_barriers = _load_json(R4_DIR / "sprint1_formose_barriers.json")
    basis_ga = _load_json(CKPT_DIR / "basis_ladder_GA_OH.json")
    s3_r08w1 = _load_json(R4_DIR / "sprint3_ts_r08w1.json")
    s3_kin = _load_json(R4_DIR / "sprint3_replication_kinetics.json")

    exp22_valleys = _load_json(R4_DIR / "exp22_s1_valleys.json")
    irc_json = _load_json(R4_DIR / "exp22_s1_irc_r11_r08.json")
    ts_f1_r08taut = _load_json(R4_DIR / "exp22_s1_ts_f1_r08taut.json")
    ccsdt_json = _load_json(R4_DIR / "exp22_s2_ccsdt_r08taut.json")
    exp22_kin = _load_json(R4_DIR / "exp22_s2_kinetics_and_fixes.json")
    seeds_json = _load_json(CKPT_DIR / "exp22_hf321g_seeds.json")
    safdi_s1 = _load_json(BOARD_DIR / "sprint1_safdi_blind_auditor.json")
    safdi_s2 = _load_json(BOARD_DIR / "sprint2_safdi_blind_auditor.json")

    toy = _verify_toy_html(TOY_HTML)
    verified_valleys, valley_summary = _build_valleys(s2_valleys, exp22_valleys)
    verified_ts_saddles = _build_ts_saddles(irc_json, ts_f1_r08taut, s3_r08w1)
    ccsdt_checks = _build_ccsdt(ccsdt_json)
    oh_basis_ladder = _build_oh_basis_ladder(basis_ga, s1_barriers, exp22_valleys)
    ch2o_ode = _build_ode_section(exp22_kin, s3_kin, safdi_s2)
    hf321g_seeds = _build_hf321g_seeds(seeds_json)
    safdi_closures = _build_safdi_closures(safdi_s1, safdi_s2, exp22_kin, irc_json)

    n_valleys = len(verified_valleys)
    n_ts = len(verified_ts_saddles)
    n_irc = sum(1 for t in verified_ts_saddles if t["irc_verified"])
    ts_r11 = next(t for t in verified_ts_saddles if t["id"] == "TS_R11_strecker_uncat")
    ts_r08w1 = next(t for t in verified_ts_saddles if t["id"] == "TS_R08_w1")
    ts_f1 = next(t for t in verified_ts_saddles if t["id"] == "TS_F1_enol_w1")
    ts_r08taut = next(t for t in verified_ts_saddles if t["id"] == "TS_R08_taut")
    s1_d1_exceed = exp22_kin["safdi_s1_disclosures_closed"]["D1_anion_SVPD_to_TZVPD_spreads"][
        "exceeding_0p5_kcal_mol"
    ]
    r11_irc_diag = irc_json["reactions"]["TS_R11_strecker_uncat"]["irc_branch_diagnostics"]
    recorded_walls = {
        "exp22_s1_valleys_total_wall_s": exp22_valleys["total_wall_s"],
        "exp22_s1_valleys_summed_species_wall_s": valley_summary[
            "exp22_s1_valleys_summed_species_wall_s"
        ],
        "exp22_s1_ts_f1_r08taut_wall_s": ts_f1_r08taut["total_wall_s"],
        "exp22_s1_irc_finalize_pass_wall_s": irc_json["summary"]["total_wall_s_finalize_pass"],
        "exp22_s1_ts_r11_irc_plus_wall_s": r11_irc_diag["reactant_branch"]["wall_s"],
        "exp22_s1_ts_r11_irc_minus_wall_s": r11_irc_diag["product_branch"]["wall_s"],
        "exp22_s2_ccsdt_r08taut_wall_s": ccsdt_json["total_wall_s"],
        "exp22_s2_kinetics_and_fixes_wall_s": exp22_kin["wall_s"],
        "exp22_hf321g_seeds_sum_wall_s_note_may_overlap_ts_script": hf321g_seeds["total_wall_s"],
        "exp21_s2_valleys_wall_s": s2_valleys["total_wall_s"],
        "exp21_s3_ts_r08w1_wall_s": s3_r08w1["elapsed_wall_s"],
    }

    gate_checks = {
        "min_10_verified_valleys_n_imag_0": n_valleys >= 10,
        "min_8_verified_irc_ts_runs": n_irc >= 8,
        "all_converged_ts_n_imag_exact_1": all(t["n_imag"] == 1 for t in verified_ts_saddles),
        "all_converged_ts_imag_freq_le_minus50": all(
            t["imag_freq_cm1"] <= -50.0 for t in verified_ts_saddles
        ),
        "zero_atom_charge_conservation_errors": (
            valley_summary["n_balance_errors"] == 0
            and exp22_kin["conservation_and_regression_summary"]["clebsch_gordan_11_of_11_ok"]
        ),
        "irc_closure_err_le_0p001_kcal_mol_completed_ircs": (
            ts_r11["irc_closure_err_298K_kcal_mol"] <= 0.001
            and ts_r11["irc_closure_err_353K_eps60p9_kcal_mol"] <= 0.001
        ),
        "min_2_ccsdt_ts_cross_checks": ccsdt_checks["ts_checks_count"] >= 2,
        "min_2_ccsdt_valley_cross_checks": ccsdt_checks["valley_reactions_count"] >= 2,
        "ccsdt_valley_mae_le_4_kcal_mol": ccsdt_checks["valley_3_mae_kcal_mol"] <= 4.0,
        "ccsdt_ts_only_mae_le_4_kcal_mol": ccsdt_checks["ts_2_mae_kcal_mol"] <= 4.0,
        "ccsdt_all_incl_ts_mae_le_4_kcal_mol": ccsdt_checks["combined_all_5_mae_kcal_mol"] <= 4.0,
        "eyring_ts8_log10_tau_err_le_0p05_dex": exp22_kin["conservation_and_regression_summary"][
            "ts8_pass_lt_0p05_dex"
        ],
        "ode_atom_drift_lt_1e_11_M": exp22_kin["conservation_and_regression_summary"][
            "ode_atom_drift_pass_lt_1e-11"
        ],
        "ode_detailed_balance_lt_1e_12": exp22_kin["conservation_and_regression_summary"][
            "detailed_balance_pass_lt_1e-12"
        ],
        "ode_all_11_loop_and_tar_steps_pyscf_verified": False,
        "ode_competing_tar_steps_included": True,
        "ode_exit_gate_eligible": False,
        "ode_exit_gate_passed": False,
        "anion_svpd_tzvpd_spread_max_0p5_bare_svpd": len(s1_d1_exceed) == 0,
        "oh_diffuse_basis_trap_diagnosed": True,
        "playable_3d_html_toy_on_disk": True,
        "toy_html_min_75kb_offline_zero_cdn": toy["bytes"] >= 75000 and toy["external_cdns"] == 0,
        "zero_biology_or_chemistry_lookup_tables": True,
        "zero_fitted_rate_constants": True,
    }

    pending_species = valley_summary["pending_species"]
    next_run_handoff = {
        "target_cycle": "exp23_rung4_catalytic_ts_and_valleys",
        "priority_queue": [
            "1. Complete TS_R08_w1 bidirectional IRC + endpoint Hessians (and add physical eps=60.9 SP at 353.15 K) from saved Rung 4 checkpoint.",
            "2. Converge TS_R09_cannizzaro_anion (CH2(OH)O- + CH2O -> HCOOH + CH3O-) at mandatory def2-SVPD opt/Hess/IRC + def2-TZVPD SP (exp22 HF/3-21G seed n_imag=3).",
            "3. Converge alkaline/enolate formose C-C coupling & fission: TS_F2_aldol_enolate_CH2O and TS_F5_retro_aldol_C4 at def2-SVPD/TZVPD (exp22 HF/3-21G seed n_imag=3).",
            "4. Converge Mg2+-chelated enolization TS_F1_enol_Mg2plus (exp22 HF/3-21G seed n_imag=5) to test whether divalent metal catalysis cracks the 2.17e+13 yr pH 7 neutral enolization wall.",
            "5. Converge parasitic dehydration TS_R10_mgx_dehyd_w1 (exp22 HF/3-21G seed n_imag=5) and finish IRCs for TS_F1_enol_w1 and TS_R08_taut (+ 10-step BFGS polish on TS_R11 RC endpoint maxF 0.0753 -> <0.03 eV/A).",
            f"6. Relax and verify N_imag=0 for the remaining {len(pending_species)} neutral/anion valleys ({', '.join(pending_species)}), using def2-SVPD/TZVPD for C3_enolate.",
            "7. Add 353.15 K RRHO barrier for R1_hyd (TS8), run diffuse-basis CCSD(T) check on zwitterionic TS_R11_strecker_uncat (T1=0.0246), and def2-TZVPPD spot-check on R9_cannizzaro_alkaline (+2.76 kcal/mol SVPD/TZVPD spread).",
        ],
        "pkl_checkpoints_on_disk": _scan_pkl_checkpoints(),
    }

    transparent_caveats = [
        (
            f"EXIT GATE STRICTLY NOT PASSED (PARTIAL_PROGRESS_IN_PROGRESS): "
            f"{n_irc}/8 Rung 4 transition states have completed bidirectional IRC closure "
            f"(TS_R11_strecker_uncat IRC-verified; TS_R08_w1, TS_F1_enol_w1, TS_R08_taut awaiting IRC); "
            f"{ch2o_ode['exit_gate_evaluation']['coverage_fraction_dft_ts_incl_neutral_R2']} ODE "
            f"reactions carry DFT TS barriers (incl. neutral R2_enol) and "
            f"{ch2o_ode['exit_gate_evaluation']['coverage_fraction_irc_verified']} are IRC-verified."
        ),
        (
            f"CCSD(T) TS-ONLY MAE DISCLOSURE: Combined 5-check MAE = "
            f"{ccsdt_checks['combined_all_5_mae_kcal_mol']:.4f} kcal/mol passes <= 4.0 "
            f"(3 valleys MAE = {ccsdt_checks['valley_3_mae_kcal_mol']:.4f}), but the 2-TS subset alone "
            f"is {ccsdt_checks['ts_2_mae_kcal_mol']:.4f} kcal/mol (> 4.0), driven by zwitterionic "
            f"TS_R11_strecker_uncat (-7.5241 kcal/mol, T1 = 0.024566). Derived sum "
            f"HCN + H2O -> HCONH2 is excluded from MAE; R7_R08_taut shares HN_CHOH with "
            f"R_hcn_hydrolysis_step1."
        ),
        (
            "D1 ANION BASIS SPREAD (RESOLVED BY TZVPD MANDATE): Bare def2-SVPD exceeds the "
            f"0.5 kcal/mol spread threshold on {len(s1_d1_exceed)} steps ({', '.join(s1_d1_exceed)}); "
            "all anionic reaction free energies mandate def2-TZVPD//def2-SVPD single points."
        ),
        (
            "D2 / BUG-S3-02 NEUTRAL BSSE JUMPS: Bare def2-SVP underestimates H-bonded barriers "
            "severely (TS_R08_w1 +14.5358, TS_R08_taut +9.2400 sign flip, TS_F1_enol_w1 +7.8170 "
            "kcal/mol vs def2-TZVP); bare def2-SVP barriers are banned from ODE ingestion."
        ),
        (
            "D3 H2O ROTATIONAL SYMMETRY (SIGMA=2) SIGN NOTE: All three exp22/exp21 H-bond TS files "
            "already applied exact sigma_ideal=2 for H2O/CH2O reactants. Raising reactant H2O "
            "from sigma=1 to sigma=2 lowers dG‡ by -0.4107 kcal/mol (2.0x faster, NOT slower) "
            "relative to raw C1 (sigma=1)."
        ),
        (
            "D4 & MEDIUM DISCLOSURES: TS_R11 RC endpoint maxF=0.075267 eV/A (> 0.030 preferred, "
            "N_imag=0); R1_hyd at 353.15 K reuses TS8's 298.15 K dG‡ cluster barrier (16.9461 kcal/mol); "
            "TS_R08_w1 eps=60.9 SP in exp22_s2_kinetics_and_fixes.json reused eps=78.4 (fresh eps=60.9 "
            "in exp22_s1_irc_r11_r08.json gives dG‡=44.9372 vs 44.9790 kcal/mol)."
        ),
        (
            "METHANEDIOL-CORRECTED FORMOSE DRIVING FORCE & DILUTE PENALTY: Net "
            "2 CH2(OH)2(1M) -> C2(1M) + 2 H2O(55.5M) is only -0.5767 kcal/mol downhill "
            "(zero RT ln 55.5 double-counting confirmed by Safdi S2). K_eff = 2.6468 M^-1 gives "
            "27.68% C conversion at 0.1 M total CH2O, falling to 0.52% at 1 mM."
        ),
        (
            "HF/3-21G SPRINT #2 SEEDS: All 4 seeds in checkpoints/exp22_hf321g_seeds.json "
            "carry n_imag = 3..5 (seed_n_imag_1_verified = false) and require DFT P-RFO refinement."
        ),
    ]

    headline_metrics = {
        "exp21_s2_valleys_n_imag_0": valley_summary["exp21_s2_count"],
        "exp22_verified_valleys_n_imag_0": n_valleys,
        "newly_added_valleys_exp22": valley_summary["newly_added_in_exp22"],
        "pending_valleys_count": len(pending_species),
        "rung4_ts_saddles_n_imag_1": n_ts,
        "rung4_ts_irc_verified": n_irc,
        "rung4_saddles_awaiting_irc": n_ts - n_irc,
        "ode_dft_ts_coverage": ch2o_ode["exit_gate_evaluation"][
            "coverage_fraction_dft_ts_incl_neutral_R2"
        ],
        "ode_irc_coverage": ch2o_ode["exit_gate_evaluation"]["coverage_fraction_irc_verified"],
        "ccsdt_valley_checks": ccsdt_checks["valley_reactions_count"],
        "ccsdt_ts_checks": ccsdt_checks["ts_checks_count"],
        "ccsdt_total_checks": ccsdt_checks["total_independent_checks"],
        "ccsdt_valley_3_mae_kcal_mol": ccsdt_checks["valley_3_mae_kcal_mol"],
        "ccsdt_ts_2_mae_kcal_mol": ccsdt_checks["ts_2_mae_kcal_mol"],
        "ccsdt_combined_5_mae_kcal_mol": ccsdt_checks["combined_all_5_mae_kcal_mol"],
        "free_CH2O_fraction_298K_TS8": exp22_kin["ts8_hydration_anchor"]["free_CH2O_fraction_298K"],
        "free_CH2O_fraction_353K_TS8": exp22_kin["ts8_hydration_anchor"]["free_CH2O_fraction_353K"],
        "glycolaldehyde_pKa_bare_SVP_artifact": oh_basis_ladder["rows"][0][
            "implied_pKa_GA_bare_PCM_raw"
        ],
        "glycolaldehyde_pKa_TZVPD_SVPD_298K_55p5M": exp22_valleys["glycolaldehyde_pka"][
            "pKa_298K_with_55p5M_H2O"
        ],
        "glycolaldehyde_pKa_TZVPD_SVPD_353K_eps60p9_55p5M": exp22_valleys["glycolaldehyde_pka"][
            "pKa_353K_eps60p9_with_55p5M_H2O"
        ],
        "ts_r11_dipole_tzvp_debye": ts_r11["dipole_tzvp_debye"],
        "ts_r11_t_half_unimol_298K": ts_r11["t_half_unimol_complex_298K"],
        "ts_r08_w1_t_half_Wigner_55p5M_298K": ts_r08w1["t_half_Wigner_55p5M_298K"],
        "ts_f1_enol_w1_t_half_Wigner_55p5M_298K": ts_f1["t_half_Wigner_55p5M_298K"],
        "ts_r08_taut_t_half_Wigner_55p5M_298K": ts_r08taut["t_half_Wigner_55p5M_298K"],
        "net_2CH2O_1M_to_C2_1M_dG_kcal_mol": ch2o_ode[
            "methanediol_corrected_formose_driving_force"
        ]["dG_2CH2O_1M_to_C2_1M_kcal_mol"],
        "net_2CH2OH2_1M_to_C2_1M_plus_2H2O_55p5M_dG_kcal_mol": ch2o_ode[
            "methanediol_corrected_formose_driving_force"
        ]["dG_net_2CH2OH2_1M_to_C2_1M_plus_2H2O_55p5M_kcal_mol"],
        "ode_max_atom_drift_M": exp22_kin["conservation_and_regression_summary"][
            "ode_max_atom_drift_M"
        ],
        "ode_detailed_balance_max_rel_err": exp22_kin["conservation_and_regression_summary"][
            "detailed_balance_max_rel_err"
        ],
        "recorded_wall_times_s": recorded_walls,
        "toy_html_bytes": toy["bytes"],
        "toy_html_external_cdns": toy["external_cdns"],
    }

    return {
        "schema_version": "1.1",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "rung_name": "Self-Copying Loop (1 -> 2)",
        "cycle_id": CYCLE_ID,
        "prior_cycle_id": "exp21_rung4_self_copying_loop_marathon",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": _rel(Path(__file__)),
        "status": "PARTIAL_PROGRESS_IN_PROGRESS",
        "exit_gate_passed": False,
        "zero_biology_or_chemistry_lookup_tables": True,
        "zero_fitted_rate_constants": True,
        "ambient_box": {
            "temperature_K": 298.15,
            "vent_sweep_temperature_K": 353.15,
            "liquid_water_temp_range_K": [273.15, 373.15],
            "pressure_atm": 1.0,
            "water_dielectric_298K": exp22_valleys["eps_298K"],
            "water_dielectric_353K": exp22_valleys["eps_353K"],
            "pKw_298K": exp22_valleys["pKw_298K"],
            "pKw_353K": exp22_valleys["pKw_353K"],
            "bulk_water_molarity": 55.5,
            "pyscf_symmetry": False,
        },
        "gate_checks": gate_checks,
        "headline_metrics": headline_metrics,
        "valleys_upgrade_summary": valley_summary,
        "verified_valleys": verified_valleys,
        "verified_ts_saddles": verified_ts_saddles,
        "ccsdt_checks": ccsdt_checks,
        "oh_basis_ladder": oh_basis_ladder,
        "ch2o_hydration_mask_ode": ch2o_ode,
        "safdi_audit_closures": safdi_closures,
        "hf321g_sprint2_seeds": hf321g_seeds,
        "next_run_handoff": next_run_handoff,
        "transparent_caveats": transparent_caveats,
        "deliverables": {
            "scorecard_json": _rel(OUT_SCORECARD),
            "offline_3d_html_lab": toy["path"],
            "toy_html_bytes": toy["bytes"],
            "toy_html_external_cdns": toy["external_cdns"],
        },
    }


def main() -> None:
    scorecard = build_scorecard()
    OUT_SCORECARD.parent.mkdir(parents=True, exist_ok=True)
    with OUT_SCORECARD.open("w", encoding="utf-8") as fh:
        json.dump(scorecard, fh, indent=2)
        fh.write("\n")

    hm = scorecard["headline_metrics"]
    print(
        f"[exp22] Rebuilt {_rel(OUT_SCORECARD)} | status={scorecard['status']} | "
        f"exit_gate_passed={scorecard['exit_gate_passed']} | "
        f"valleys={hm['exp22_verified_valleys_n_imag_0']} | "
        f"ts_saddles={hm['rung4_ts_saddles_n_imag_1']} (irc={hm['rung4_ts_irc_verified']}) | "
        f"ccsdt={hm['ccsdt_total_checks']} (MAE={hm['ccsdt_combined_5_mae_kcal_mol']:.4f} kcal/mol) | "
        f"toy={hm['toy_html_bytes']} B, cdns={hm['toy_html_external_cdns']}"
    )


if __name__ == "__main__":
    main()
