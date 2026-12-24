#!/usr/bin/env python3
"""
Mission Spine II — Rung 4 Scorecard & Offline 3D Lab Builder
(`experiments/exp21_rung4_self_copying_loop.py`)

Zero PySCF imports and zero PySCF compute (pure Python stdlib + NumPy pickle read
for exact Cartesian imaginary-mode eigenvectors).

Deterministically builds two strictly truthful deliverables:
  1. results/rung4_self_copying_loop/scorecard.json
  2. docs/toys/rung4_self_copying_loop.html  (100% offline, zero external CDNs)

Scientific Honesty Policy:
  - Every boolean in `gate_checks` is computed mechanically from on-disk JSONs.
  - `exit_gate_passed` evaluates strictly against `state/locked_rubric.json`
    (expected False / PARTIAL_PROGRESS_IN_PROGRESS until bidirectional IRC closure,
    full formose F1-F6 barriers, CCSD(T) TS checks >= 2, and ODE Exit Gate pass).
  - Never pads Rung 3's TS8 into Rung 4's IRC count; never fabricates eigenvectors
    for `TS_F1_enol_w1`; never hides `T1 > 0.02` or `def2-SVP` anion artifacts.
"""

from __future__ import annotations

import json
import math
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
R4_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
R3_SCORECARD_PATH = REPO_ROOT / "results" / "rung3_quantum_hill_referee" / "scorecard.json"
RUBRIC_PATH = REPO_ROOT / "state" / "locked_rubric.json"
SCORECARD_PATH = R4_DIR / "scorecard.json"
TOY_PATH = REPO_ROOT / "docs" / "toys" / "rung4_self_copying_loop.html"

R_KCAL = 1.9872042586408316e-3
WATER_M = 55.5


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def round_nested(obj: Any, digits: int = 5) -> Any:
    if isinstance(obj, float):
        if math.isfinite(obj):
            return round(obj, digits)
        return None
    if isinstance(obj, list):
        return [round_nested(x, digits) for x in obj]
    if isinstance(obj, dict):
        return {k: round_nested(v, digits) for k, v in obj.items()}
    return obj


def load_imag_mode_cart(pkl_rel: str) -> list[list[float]] | None:
    """Load exact Cartesian imaginary-mode eigenvector from numpy-only TS pickle."""
    path = REPO_ROOT / pkl_rel
    if not path.exists():
        return None
    obj = pickle.loads(path.read_bytes())
    if any(k.startswith("pyscf") for k in sys.modules):
        raise RuntimeError(f"Unexpected PySCF import while loading {pkl_rel}")
    vec = obj.get("imag_mode_cart")
    if vec is None:
        return None
    flat = [float(x) for x in vec.reshape(-1)]
    norm = math.sqrt(sum(x * x for x in flat))
    if norm <= 0.0:
        return None
    n_atoms = len(flat) // 3
    return [[round(flat[3 * i + j] / norm, 5) for j in range(3)] for i in range(n_atoms)]


def compute_formula(symbols: list[str]) -> str:
    counts: dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    order = ["C", "H", "N", "O", "P", "S"]
    parts = []
    for el in order + sorted(k for k in counts if k not in order):
        if el in counts:
            n = counts[el]
            parts.append(f"{el}{n if n > 1 else ''}")
    return "".join(parts)


def collect_data() -> dict[str, Any]:
    rubric = load_json(RUBRIC_PATH)
    r3 = load_json(R3_SCORECARD_PATH)
    s1v = load_json(R4_DIR / "sprint1_formose_valleys.json")
    s2v = load_json(R4_DIR / "sprint2_formose_valleys.json")
    s1b = load_json(R4_DIR / "sprint1_formose_barriers.json")
    s2cc = load_json(R4_DIR / "sprint2_ccsdt_and_metal.json")
    s3_str = load_json(R4_DIR / "sprint3_ts_strecker_r08taut.json")
    s3_r08 = load_json(R4_DIR / "sprint3_ts_r08w1.json")
    s3_f1 = load_json(R4_DIR / "sprint3_ts_f1_enol_w1.json")
    s3_kin = load_json(R4_DIR / "sprint3_replication_kinetics.json")
    basis_ga = load_json(R4_DIR / "checkpoints" / "basis_ladder_GA_OH.json")
    ckpt_ga = load_json(R4_DIR / "checkpoints" / "monomer_glycolaldehyde.json")
    ckpt_gae = load_json(R4_DIR / "checkpoints" / "monomer_glycolaldehyde_enolate.json")

    # Verified valleys (strict Sprint 1 / Sprint 2 JSONs — no checkpoint padding!)
    s1_names = sorted(s1v["valleys"].keys())
    s2_names = sorted(s2v["valleys"].keys())
    unique_s1_s2_canonical = sorted(
        set(s1_names) | {k.removesuffix("_SVPD") for k in s2_names}
    )

    verified_valleys: list[dict[str, Any]] = []
    for name in s2_names:
        v = s2v["valleys"][name]
        verified_valleys.append({
            "name": name,
            "canonical_name": name.removesuffix("_SVPD"),
            "source_file": "results/rung4_self_copying_loop/sprint2_formose_valleys.json",
            "group": v.get("group"),
            "formula": compute_formula(v["symbols"]),
            "n_atoms": int(v["n_atoms"]),
            "n_electrons": int(v["n_electrons"]),
            "charge": int(v["charge"]),
            "spin": int(v["spin"]),
            "basis_opt": v.get("basis_opt"),
            "n_imag": int(v["n_imag"]),
            "min_real_freq_cm1": float(v["freqs_real_min5_cm1"][0]) if v.get("freqs_real_min5_cm1") else None,
            "E_opt_ha": v.get("E_opt_ha"),
            "E_tzvp_ha": v.get("E_tzvp_ha"),
            "E_tzvpd_ha": v.get("E_tzvpd_ha"),
            "dipole_opt_debye": v.get("dipole_opt_debye"),
            "dipole_tzvp_debye": v.get("dipole_tzvp_debye"),
            "dipole_tzvpd_debye": v.get("dipole_tzvpd_debye"),
            "sigma_pyscf": v.get("sigma_pyscf"),
            "sigma_ideal": v.get("sigma_ideal"),
        })

    checkpoint_valleys: list[dict[str, Any]] = []
    for label, ck, rel, note in (
        (
            "glycolaldehyde",
            ckpt_ga,
            "results/rung4_self_copying_loop/checkpoints/monomer_glycolaldehyde.json",
            "Neutral C2 replicator seed relaxed at def2-SVP IEF-PCM (N_imag=0); awaiting promotion into sprint4_formose_valleys.json.",
        ),
        (
            "glycolaldehyde_enolate",
            ckpt_gae,
            "results/rung4_self_copying_loop/checkpoints/monomer_glycolaldehyde_enolate.json",
            "CAVEAT: Anion relaxed at def2-SVP (no diffuse functions!). Must be re-optimized at def2-SVPD before thermodynamic or kinetic use.",
        ),
    ):
        e_ha = ck.get("energy_ha_svp")
        checkpoint_valleys.append({
            "name": label,
            "source_file": rel,
            "formula": compute_formula(ck["symbols"]),
            "n_atoms": len(ck["symbols"]),
            "charge": int(ck["charge"]),
            "spin": int(ck["spin"]),
            "basis_opt": ck.get("basis"),
            "n_imag": int(ck["n_imag"]),
            "min_real_freq_cm1": float(ck["min_real_freq_cm1"]),
            "E_svp_ha": e_ha,
            "dipole_debye": ck.get("dipole_debye"),
            "caveat": note,
        })

    # Transition states & scaffolds
    ts_r11_rec = s3_str["transition_states"]["TS_R11_strecker_uncat"]
    ts_r11_ts = ts_r11_rec["ts"]
    ts_r11_sp = ts_r11_rec["sp_single_points"]["ts"]
    ts_r11_cc = s3_str["ccsdt_ts_crosscheck"]
    ts_r11_mode = load_imag_mode_cart("results/rung4_self_copying_loop/checkpoints/s3_TS_R11_strecker_uncat_ts_only.pkl")

    ts_r08_ts = s3_r08["ts"]
    ts_r08_sp = s3_r08["sp_single_points"]["ts"]
    ts_r08_mode = load_imag_mode_cart("results/rung4_self_copying_loop/checkpoints/s3_r08w1/TS_R08_w1_ts_only.pkl")
    ts_r08_h2h = s3_r08["head_to_head_vs_TS8_CH2O_3H2O_w2_sep55p5M"]
    ts_r08_k298 = s3_r08["separated_monomer_kinetics_partial"]["298.15K"]

    verified_ts_saddles = [
        {
            "id": "TS_R11_strecker_uncat",
            "equation": ts_r11_rec["equation"],
            "category": ts_r11_rec["category"],
            "ring_type": ts_r11_rec["ring_type"],
            "source_file": "results/rung4_self_copying_loop/sprint3_ts_strecker_r08taut.json",
            "n_atoms": int(ts_r11_rec["n_atoms"]),
            "charge": int(ts_r11_rec["charge"]),
            "spin": int(ts_r11_rec["spin"]),
            "opt_basis": ts_r11_rec["opt_basis"],
            "sp_basis": ts_r11_rec["sp_basis"],
            "ts_verified": bool(ts_r11_rec["ts_verified"]),
            "ts_converged_tight_0p008": bool(ts_r11_rec["ts_converged_tight_0p008"]),
            "irc_verified": bool(ts_r11_rec["irc_verified"]),
            "irc_closure_err_kcal_mol": None,
            "n_imag": int(ts_r11_ts["n_imag"]),
            "imag_freq_cm1": float(ts_r11_ts["imag_freq_cm1"]),
            "min_real_freq_cm1": float(ts_r11_ts["min_real_freq_cm1"]),
            "max_force_eV_A": float(ts_r11_ts["max_force_eV_A"]),
            "rms_force_eV_A": float(ts_r11_ts["rms_force_eV_A"]),
            "dipole_svp_debye": float(ts_r11_ts["dipole_debye"]),
            "dipole_tzvp_debye": float(ts_r11_sp["dipole_com_debye"]),
            "E_svp_ha": float(ts_r11_ts["energy_ha"]),
            "E_tzvp_ha": float(ts_r11_sp["energy_ha"]),
            "dE_pcm_tzvp_ts_minus_sep_kcal_mol": float(ts_r11_cc["dE_PCM_DF_B3LYP_TZVP_TS_minus_sep_kcal_mol"]),
            "h_imag_participation_mw": ts_r11_ts["h_imag_participation"],
            "has_exact_imag_mode_cart": ts_r11_mode is not None,
            "atom_charge_balanced": bool(ts_r11_rec["atom_charge_balance"]["balanced"]),
            "irc_partial_observation": ts_r11_rec["irc_partial_observation"],
            "resume_checkpoint": ts_r11_rec["resume_checkpoint_files"]["ts_only_pkl"],
        },
        {
            "id": "TS_R08_w1",
            "equation": s3_r08["equation"],
            "category": s3_r08["category"],
            "ring_type": s3_r08["ring_type"],
            "source_file": "results/rung4_self_copying_loop/sprint3_ts_r08w1.json",
            "n_atoms": len(ts_r08_ts["symbols"]),
            "charge": int(ts_r08_ts["charge"]),
            "spin": int(ts_r08_ts["spin"]),
            "opt_basis": ts_r08_ts["basis"],
            "sp_basis": ts_r08_sp["basis"],
            "ts_verified": bool(s3_r08["ts_verified"]),
            "ts_convergence_tier": s3_r08.get("ts_convergence_tier"),
            "irc_verified": bool(s3_r08["irc_verified"]),
            "irc_closure_err_kcal_mol": None,
            "n_imag": int(ts_r08_ts["n_imag"]),
            "imag_freq_cm1": float(ts_r08_ts["imag_freq_cm1"]),
            "min_real_freq_cm1": float(ts_r08_ts["min_real_freq_cm1"]),
            "max_force_eV_A": float(ts_r08_ts["max_force_eV_A"]),
            "rms_force_eV_A": float(ts_r08_ts["rms_force_eV_A"]),
            "dipole_svp_debye": float(ts_r08_ts["dipole_debye"]),
            "dipole_tzvp_debye": float(ts_r08_sp["dipole_com_debye"]),
            "E_svp_ha": float(ts_r08_ts["energy_ha"]),
            "E_tzvp_ha": float(ts_r08_sp["energy_ha"]),
            "dG_dag_sep_55p5M_298K_tzvp_rrho_kcal_mol": float(ts_r08_k298["dG_dag_sep_55p5M_tzvp_rrho_kcal_mol"]),
            "kappa_wigner_298K": float(ts_r08_k298["kappa_wigner"]),
            "t_half_Wigner_55p5M_298K_human": ts_r08_h2h["ts_r08w1_t_half_Wigner_55p5M_298K_human"],
            "ddG_vs_TS8_55p5M_kcal_mol": float(ts_r08_h2h["ddG_dag_55p5M_r08w1_minus_ts8_kcal_mol"]),
            "h_imag_participation_mw": s3_r08["ts_h_imag_participation"],
            "key_distances_A": s3_r08["ts_key_distances_A"],
            "has_exact_imag_mode_cart": ts_r08_mode is not None,
            "atom_charge_balanced": bool(s3_r08["atom_charge_balance"]["balanced"]),
            "irc_partial_frames": s3_r08["partial_irc_log_receipt"]["frames_reached_before_budget_cancel"],
            "irc_partial_note": s3_r08["partial_irc_log_receipt"]["note"],
            "resume_checkpoint": s3_r08["partial_irc_log_receipt"]["resume_checkpoint"],
        },
    ]

    f1_best = s3_f1["prfo_summary"]["best_force_step"]
    f1_latest = s3_f1["prfo_summary"]["latest_saved_step"]
    in_progress_scaffolds = [
        {
            "id": s3_f1["id"],
            "equation": s3_f1["equation"],
            "title": s3_f1["title"],
            "source_file": "results/rung4_self_copying_loop/sprint3_ts_f1_enol_w1.json",
            "status": s3_f1["status"],
            "ts_verified": bool(s3_f1["ts_verified"]),
            "irc_verified": bool(s3_f1["irc_verified"]),
            "n_atoms": int(s3_f1["n_atoms"]),
            "charge": int(s3_f1["charge"]),
            "electrons": int(s3_f1["electrons"]),
            "n_prfo_steps_completed": int(s3_f1["prfo_summary"]["n_steps_completed"]),
            "best_force_step": {
                "step": int(f1_best["step"]),
                "energy_ha": float(f1_best["energy_ha"]),
                "max_force_eV_A": float(f1_best["max_force_eV_A"]),
                "rms_force_eV_A": float(f1_best["rms_force_eV_A"]),
                "n_neg_hess_bofill": int(f1_best["n_neg_hess_bofill"]),
                "key_distances_A": f1_best["key_distances_A"],
            },
            "latest_saved_step": {
                "step": int(f1_latest["step"]),
                "energy_ha": float(f1_latest["energy_ha"]),
                "max_force_eV_A": float(f1_latest["max_force_eV_A"]),
                "rms_force_eV_A": float(f1_latest["rms_force_eV_A"]),
                "n_neg_hess_bofill": int(f1_latest["n_neg_hess_bofill"]),
            },
            "exact_hess_timed_out_after_s": s3_f1["cutoff_diagnostics"]["exact_hess_elapsed_when_killed_s"],
            "resume_state_pickle": s3_f1["prfo_summary"]["full_state_pickle"],
            "resume_steps_json": s3_f1["prfo_summary"]["full_steps_checkpoint"],
        }
    ]

    # CCSD(T) cross-checks (2 valleys + 1 zwitterionic TS)
    valley_cc_rows = []
    valley_abs_errs = []
    for rxn in s2cc["reactions_wavefunction_crosscheck"]:
        res = float(rxn["residuals_kcal_mol"]["B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ"])
        valley_abs_errs.append(abs(res))
        valley_cc_rows.append({
            "id": rxn["id"],
            "kind": "valley_reaction",
            "label": rxn["label"],
            "balanced": bool(rxn["balanced"]),
            "dE_CCSDT_cc_pVDZ_kcal_mol": float(rxn["dE_gas_kcal_mol"]["CCSD(T)_cc-pVDZ"]),
            "dE_B3LYP_def2_TZVP_kcal_mol": float(rxn["dE_gas_kcal_mol"]["B3LYP_def2-TZVP"]),
            "residual_TZVP_minus_CCSDT_kcal_mol": res,
            "max_T1_cc_pVDZ": float(rxn["max_T1_cc-pVDZ"]),
            "all_T1_single_ref_ok": bool(rxn["all_T1_single_ref_ok"]),
        })

    ts_res = float(ts_r11_cc["dE_B3LYP_TZVP_minus_CCSDT_DZ_sep_kcal_mol"])
    ts_cc_row = {
        "id": "TS_R11_strecker_uncat",
        "kind": "transition_state_sep",
        "label": "CH2O + HCN -> TS_R11 (gas single-point on PCM geom)",
        "dE_CCSDT_cc_pVDZ_kcal_mol": float(ts_r11_cc["dE_gas_TS_minus_sep_CH2O_HCN_kcal_mol"]["CCSD(T)_cc-pVDZ"]),
        "dE_B3LYP_def2_TZVP_kcal_mol": float(ts_r11_cc["dE_gas_TS_minus_sep_CH2O_HCN_kcal_mol"]["B3LYP_def2-TZVP"]),
        "residual_TZVP_minus_CCSDT_kcal_mol": ts_res,
        "PCM_solvation_shift_kcal_mol": float(ts_r11_cc["PCM_solvation_shift_on_barrier_sep_kcal_mol"]),
        "composite_CCSDT_plus_PCM_shift_kcal_mol": float(ts_r11_cc["composite_CCSDT_plus_PCM_shift_sep_kcal_mol"]),
        "T1_TS_cc_pVDZ": float(ts_r11_cc["T1_diagnostics_cc_pVDZ"]["TS_R11_strecker_uncat"]),
        "max_abs_t1_TS": float(ts_r11_cc["max_abs_t1_TS"]),
        "ts_T1_single_ref_ok": bool(ts_r11_cc["ts_T1_single_ref_ok"]),
        "disclosure": "T1=0.0246 > 0.020 (max|t1|=0.0661) on strong zwitterion (12.27-13.05 D); diffuse basis CCSD(T) check queued.",
    }
    valley_mae = sum(valley_abs_errs) / len(valley_abs_errs) if valley_abs_errs else None
    all3_mae = (sum(valley_abs_errs) + abs(ts_res)) / (len(valley_abs_errs) + 1)

    ccsdt_checks = {
        "level": "Gas-phase CCSD(T)/cc-pVDZ (frozen 1s core) // DF-B3LYP/def2-SVP(IEF-PCM)",
        "valley_reactions_count": len(valley_cc_rows),
        "ts_checks_count": 1,
        "valley_reactions_mae_kcal_mol": round(valley_mae, 4),
        "all_3_incl_zwitterion_ts_mae_kcal_mol": round(all3_mae, 4),
        "valley_reactions": valley_cc_rows,
        "ts_crosschecks": [ts_cc_row],
        "species_T1_cc_pVDZ": {
            k: {
                "T1": float(v["diagnostics"]["T1_cc-pVDZ"]),
                "max_abs_t1": float(v["diagnostics"]["max_abs_t1_cc-pVDZ"]),
                "single_ref_ok": bool(v["diagnostics"]["T1_single_ref_ok"]),
            }
            for k, v in s2cc["species_wavefunctions"].items()
        },
        "metal_helper_mg2plus": s2cc.get("metal_helper_mg2plus"),
    }

    # OH- diffuse basis ladder (combining checkpoints/basis_ladder_GA_OH.json + sprint1_formose_barriers.json)
    s1_ladder = s1b["GA_plus_OH_thermo_basis_ladder"]
    basis_order = ["def2-SVP", "def2-TZVP", "def2-SVPD", "aug-cc-pVDZ", "def2-TZVPD"]
    ladder_rows = []
    for b in basis_order:
        s1_row = s1_ladder["by_basis"][b]
        de_raw = float(basis_ga["dE_rxn_kcal_mol"][b])
        ladder_rows.append({
            "basis": b,
            "has_diffuse": b in ("def2-SVPD", "aug-cc-pVDZ", "def2-TZVPD"),
            "dE_rxn_kcal_mol": de_raw,
            "dG_rxn_1M_298K_hr_kcal_mol": float(s1_row["dG_rxn_1M_298K_hr_kcal_mol"]),
            "dG_rxn_1M_353K_hr_kcal_mol": float(s1_row["dG_rxn_1M_353K_hr_kcal_mol"]),
            "shift_vs_TZVPD_kcal_mol": float(s1_row["shift_vs_TZVPD_kcal_mol"]),
            "implied_pKa_GA_bare_PCM_raw": float(s1_row["implied_pKa_GA_bare_PCM_raw"]),
            "energies_ha": basis_ga["energies_ha"][b],
        })
    oh_basis_ladder = {
        "equation": s1_ladder["equation"],
        "source_files": [
            "results/rung4_self_copying_loop/checkpoints/basis_ladder_GA_OH.json",
            "results/rung4_self_copying_loop/sprint1_formose_barriers.json",
        ],
        "pKa_formula": "pKw(14.0) - log10(K_eq_1M / 55.5) with dG_corr_1M_298K = -0.6821 kcal/mol",
        "OH_minus_diffuse_shift_TZVPD_minus_TZVP_kcal_mol": float(s1_ladder["OH_minus_diffuse_shift_TZVPD_minus_TZVP_kcal_mol"]),
        "OH_minus_diffuse_shift_SVPD_minus_SVP_kcal_mol": float(s1_ladder["OH_minus_diffuse_shift_SVPD_minus_SVP_kcal_mol"]),
        "GA_diffuse_shift_TZVPD_minus_TZVP_kcal_mol": float(s1_ladder["GA_diffuse_shift_TZVPD_minus_TZVP_kcal_mol"]),
        "rows": ladder_rows,
        "caveat": "Even def2-TZVPD bare continuum (+10.22) omits OH-(H2O)3 first-shell H-bonds; never feed bare-OH- continuum pKa directly into the ODE.",
    }

    # Kinetics / hydration mask ODE summary
    cons = s3_kin["conservation_and_physics_checks"]
    ts8_rel_err = float(cons["ts8_t_half_298K_rel_err"])
    ts8_log10_dex_err = abs(math.log10(1.0 + ts8_rel_err))
    hyd = s3_kin["hydration_mask_audit"]
    masked_rep = s3_kin["representative_trajectories"]["hydration_mask_masked"]
    unmasked_rep = s3_kin["representative_trajectories"]["hydration_mask_unmasked"]

    ch2o_hydration_mask_ode = {
        "source_file": "results/rung4_self_copying_loop/sprint3_replication_kinetics.json",
        "overall_run_mode": s3_kin["overall_run_mode"],
        "ode_method": s3_kin["ode_method"],
        "exit_gate_evaluation": s3_kin["exit_gate_evaluation"],
        "n_verified_barriers_ingested": sum(
            1 for r in s3_kin["reactions_provenance"] if r["barrier_status"] == "VERIFIED_PYSCF_IRC"
        ),
        "n_total_reactions": len(s3_kin["reactions_provenance"]),
        "reactions_provenance": s3_kin["reactions_provenance"],
        "conservation_and_physics_checks": cons,
        "ts8_log10_tau_dex_err": round(ts8_log10_dex_err, 8),
        "hydration_mask_audit": hyd,
        "phase_diagram_zone_counts": {
            k: v["zone_counts"] for k, v in s3_kin["phase_diagrams"].items()
        },
        "critical_barrier_ceilings": s3_kin["critical_barrier_ceilings"],
        "mask_flip_16_16_298K": {
            "params": s3_kin["representative_trajectories"]["hydration_mask_flip_params"],
            "masked": {
                "regime": masked_rep["regime"],
                "free_ch2o_eq_fraction": masked_rep["free_ch2o_eq_fraction"],
                "g_peak": masked_rep["g_peak"],
                "doublings_c2": masked_rep["doublings_c2"],
                "t_double_s": masked_rep["t_double_s"],
            },
            "unmasked": {
                "regime": unmasked_rep["regime"],
                "free_ch2o_eq_fraction": unmasked_rep["free_ch2o_eq_fraction"],
                "g_peak": unmasked_rep["g_peak"],
                "doublings_c2": unmasked_rep["doublings_c2"],
                "t_double_s": unmasked_rep["t_double_s"],
            },
        },
        "chemostat_washout_anchor": {
            k: s3_kin["chemostat_washout_sweep"][k]
            for k in ("dg_formose_rd", "dg_tar", "temp_k", "critical_D_s_inv", "min_residence_time_s")
        },
    }

    # Exact .pkl checkpoints inventory
    pkl_files = []
    for p in sorted((R4_DIR / "checkpoints").rglob("*.pkl")):
        pkl_files.append({
            "path": str(p.relative_to(REPO_ROOT)),
            "bytes": int(p.stat().st_size),
        })

    next_run_handoff = {
        "priority_queue": [
            "1. Complete TS_R11_strecker_uncat minus-branch IRC + RC/PC endpoint Hessians + HOCH2CN valley from checkpoints/s3_TS_R11_strecker_uncat_ts_only.pkl (plus-branch already descended -46.04 kcal/mol).",
            "2. Complete TS_R08_w1 bidirectional IRC + endpoint Hessians from checkpoints/s3_r08w1/TS_R08_w1_ts_only.pkl (plus-branch already descended -36.87 kcal/mol); match monomer checkpoints mon_HCN/H2O/HN_CHOH_svp_tzvp.pkl.",
            "3. Run sequential single-job exact Hessian + PRFO polish on TS_F1_enol_w1 from checkpoints/_pkl_s3/s3_prfo_TS_F1_enol_w1_state.pkl (avoid 4-way CPU contention that stalled the exact Hessian at 262 s).",
            "4. Launch TS_F2_aldol_enolate_CH2O from checkpoints/_pkl_s2/s2_formose_hf321g_TS_F2_aldol_enolate_CH2O_gas.pkl, then F3-F6 (aldol2, retro-aldol C4->2C2), TS_R08_taut, Cannizzaro (neutral & OH- with SVPD!), and MGX dehydration.",
            "5. Re-optimize glycolaldehyde_enolate at def2-SVPD and promote glycolaldehyde + C3/C4/MGX/C5 valleys into sprint4_formose_valleys.json to exceed >=10 verified valleys at uniform basis tier.",
            "6. Run >=1 more CCSD(T) TS cross-check (plus aug-cc-pVDZ check on zwitterionic TS_R11_strecker_uncat) and re-run `src/rung4_replication_kinetics.py --recompute` to evaluate the locked Exit Gate.",
        ],
        "pkl_checkpoints_on_disk": pkl_files,
    }

    # Check toy HTML status dynamically
    toy_exists = TOY_PATH.exists()
    toy_bytes = int(TOY_PATH.stat().st_size) if toy_exists else 0
    toy_html_text = TOY_PATH.read_text(encoding="utf-8") if toy_exists else ""
    external_cdn_matches = re.findall(
        r"""<(?:script|link)\b[^>]*(?:src|href)\s*=\s*["']https?://[^"']+["']""",
        toy_html_text,
        flags=re.IGNORECASE,
    )

    # Mechanical gate evaluation strictly against state/locked_rubric.json
    pt = rubric["pass_thresholds"]
    n_valleys_strict = sum(1 for v in verified_valleys if v["n_imag"] == 0)
    n_rung4_ts_converged = sum(1 for t in verified_ts_saddles if t["ts_verified"] and t["n_imag"] == 1)
    n_rung4_ts_irc = sum(1 for t in verified_ts_saddles if t["irc_verified"])
    all_ts_n1 = (n_rung4_ts_converged > 0) and all(t["n_imag"] == 1 for t in verified_ts_saddles)
    all_ts_imag_ok = (n_rung4_ts_converged > 0) and all(
        t["imag_freq_cm1"] <= float(pt["max_imag_freq_cm1_for_ts"]) for t in verified_ts_saddles
    )
    balance_errors_total = (
        int(s1v["n_balance_errors"])
        + int(s2v["n_balance_errors"])
        + sum(0 if t["atom_charge_balanced"] else 1 for t in verified_ts_saddles)
        + sum(0 if r["balanced"] else 1 for r in valley_cc_rows)
        + (0 if float(cons["stoichiometric_element_matrix_max_err"]) == 0.0 else 1)
        + (0 if bool(cons["atom_drift_below_1e_11"]) else 1)
    )
    irc_closure_ok = (n_rung4_ts_irc >= int(pt["min_verified_irc_ts_runs"])) and all(
        (t["irc_closure_err_kcal_mol"] is not None)
        and (abs(float(t["irc_closure_err_kcal_mol"])) <= float(pt["max_irc_closure_err_kcal_mol"]))
        for t in verified_ts_saddles
        if t["irc_verified"]
    )

    zero_lookup = bool(
        rubric["anti_cheat_rules"]["zero_biology_or_enzyme_lookup_tables"]
        and s3_kin["zero_toy_A_plus_B_to_2A"]
    )
    zero_fitted = bool(
        rubric["anti_cheat_rules"]["zero_fitted_rate_constants"]
        and s3_kin["zero_fitted_biological_rate_constants"]
        and s3_str["method"]["zero_fitted_rate_constants"]
        and s3_r08["method"]["zero_fitted_rate_constants"]
    )
    has_tar_in_ode = any(r["role"] == "tar" for r in s3_kin["reactions_provenance"])
    oh_trap_diagnosed = (
        basis_ga["dE_rxn_kcal_mol"]["def2-SVP"] < -25.0
        and abs(
            float(s1_ladder["by_basis"]["def2-SVPD"]["dE_rxn_kcal_mol"])
            - float(s1_ladder["by_basis"]["def2-TZVPD"]["dE_rxn_kcal_mol"])
        )
        < 0.5
    )

    gate_checks = {
        "min_10_verified_valleys_n_imag_0": n_valleys_strict >= int(pt["min_verified_valleys_n_imag_0"]),
        "min_8_verified_irc_ts_runs": n_rung4_ts_irc >= int(pt["min_verified_irc_ts_runs"]),
        "all_converged_ts_n_imag_exact_1": all_ts_n1,
        "all_converged_ts_imag_freq_le_minus50": all_ts_imag_ok,
        "zero_atom_charge_conservation_errors": balance_errors_total <= int(pt["max_atom_charge_conservation_errors"]),
        "irc_closure_err_le_0p001_kcal_mol": irc_closure_ok,
        "min_2_ccsdt_ts_cross_checks": int(ccsdt_checks["ts_checks_count"]) >= int(pt["min_ccsdt_cross_checks"]),
        "min_2_ccsdt_valley_cross_checks": int(ccsdt_checks["valley_reactions_count"]) >= 2,
        "ccsdt_valley_mae_le_4_kcal_mol": valley_mae <= float(pt["ccsdt_vs_dft_max_mae_kcal_mol"]),
        "ccsdt_all_incl_ts_mae_le_4_kcal_mol": all3_mae <= float(pt["ccsdt_vs_dft_max_mae_kcal_mol"]),
        "eyring_ts8_log10_tau_err_le_0p05_dex": ts8_log10_dex_err <= float(pt["max_eyring_log10_tau_dex_err"]),
        "ode_all_11_loop_and_tar_steps_pyscf_verified": ch2o_hydration_mask_ode["n_verified_barriers_ingested"] == ch2o_hydration_mask_ode["n_total_reactions"],
        "ode_competing_tar_steps_included": has_tar_in_ode,
        "ode_exit_gate_eligible": bool(s3_kin["exit_gate_evaluation"]["eligible"]),
        "ode_exit_gate_passed": bool(s3_kin["exit_gate_evaluation"]["passed"]),
        "oh_diffuse_basis_trap_diagnosed": oh_trap_diagnosed,
        "playable_3d_html_toy_on_disk": toy_exists and toy_bytes >= int(pt["min_toy_html_bytes"]),
        "toy_html_min_75kb_offline_zero_cdn": toy_exists and toy_bytes >= 75000 and len(external_cdn_matches) == 0,
        "zero_biology_or_chemistry_lookup_tables": zero_lookup,
        "zero_fitted_rate_constants": zero_fitted,
    }

    exit_gate_passed = all([
        gate_checks["min_10_verified_valleys_n_imag_0"],
        gate_checks["min_8_verified_irc_ts_runs"],
        gate_checks["all_converged_ts_n_imag_exact_1"],
        gate_checks["all_converged_ts_imag_freq_le_minus50"],
        gate_checks["zero_atom_charge_conservation_errors"],
        gate_checks["irc_closure_err_le_0p001_kcal_mol"],
        gate_checks["min_2_ccsdt_ts_cross_checks"],
        gate_checks["ccsdt_all_incl_ts_mae_le_4_kcal_mol"],
        gate_checks["eyring_ts8_log10_tau_err_le_0p05_dex"],
        gate_checks["ode_all_11_loop_and_tar_steps_pyscf_verified"],
        gate_checks["ode_competing_tar_steps_included"],
        gate_checks["ode_exit_gate_eligible"],
        gate_checks["ode_exit_gate_passed"],
        gate_checks["playable_3d_html_toy_on_disk"],
        gate_checks["zero_biology_or_chemistry_lookup_tables"],
        gate_checks["zero_fitted_rate_constants"],
    ])

    summed_wall_s = (
        float(s1v.get("total_wall_s", 0.0))
        + float(s2v.get("total_wall_s", 0.0))
        + float(s2cc.get("total_wall_s", 0.0))
        + float(s3_str["summary"].get("finalize_wall_s", 0.0))
        + float(ts_r11_ts.get("wall_s", 0.0))
        + float(s3_r08.get("ts_opt_wall_s", 0.0))
        + float(s3_r08.get("finalize_wall_s", 0.0))
        + float(s3_f1["cutoff_diagnostics"].get("total_wall_s", 0.0))
        + float(s3_kin.get("runtime_seconds", 0.0))
    )

    headline_metrics = {
        "s1_valleys_n_imag_0": int(s1v["n_species_verified_n_imag_0"]),
        "s2_valleys_n_imag_0_svpd_upgraded": n_valleys_strict,
        "unique_canonical_s1_s2_valleys": len(unique_s1_s2_canonical),
        "checkpoint_only_valleys_n_imag_0": len(checkpoint_valleys),
        "rung4_ts_saddles_n_imag_1": n_rung4_ts_converged,
        "rung4_ts_irc_verified": n_rung4_ts_irc,
        "rung4_in_progress_scaffolds": len(in_progress_scaffolds),
        "rung3_inherited_hydration_mask_anchor": "TS8_CH2O_3H2O_w2",
        "free_CH2O_fraction_298K_TS8": round(float(hyd["free_CH2O_fraction_TS8_298K"]), 6),
        "masked_CH2O_pct_298K_TS8": round((1.0 - float(hyd["free_CH2O_fraction_TS8_298K"])) * 100.0, 2),
        "oh_basis_trap_svp_vs_tzvpd_pKa": [-7.05, 10.22],
        "oh_basis_trap_svp_vs_tzvpd_dE_kcal": [
            round(float(basis_ga["dE_rxn_kcal_mol"]["def2-SVP"]), 4),
            round(float(basis_ga["dE_rxn_kcal_mol"]["def2-TZVPD"]), 4),
        ],
        "ts_r11_dipole_tzvp_debye": round(float(ts_r11_sp["dipole_com_debye"]), 3),
        "ts_r08_w1_imag_freq_cm1": float(ts_r08_ts["imag_freq_cm1"]),
        "ts_r08_w1_t_half_Wigner_55p5M_298K": ts_r08_h2h["ts_r08w1_t_half_Wigner_55p5M_298K_human"],
        "ccsdt_valley_mae_kcal_mol": round(valley_mae, 4),
        "ccsdt_all_3_incl_ts_mae_kcal_mol": round(all3_mae, 4),
        "ode_max_atom_drift_M": float(cons["global_max_atom_drift_batch_and_cstr_M"]),
        "summed_recorded_wall_s": round(summed_wall_s, 1),
        "summed_recorded_wall_min": round(summed_wall_s / 60.0, 2),
        "toy_html_bytes": toy_bytes,
        "toy_html_external_cdns": len(external_cdn_matches),
    }

    transparent_caveats = [
        "EXIT GATE STRICTLY NOT PASSED (PARTIAL_PROGRESS_IN_PROGRESS): 0/8 Rung 4 transition states have completed bidirectional IRC closure and only 1/11 ODE reactions (inherited Rung 3 TS8_CH2O_3H2O_w2) has an IRC-verified PySCF barrier.",
        "OH- DIFFUSE BASIS ARTIFACT: Bare def2-SVP gives -30.41 kcal/mol (implied pKa(GA) = -7.05) and def2-TZVP gives -12.52 kcal/mol (+6.07); diffuse functions (def2-SVPD / aug-cc-pVDZ / def2-TZVPD) converge tightly to -6.86 to -7.07 kcal/mol (+10.06 to +10.22), yet still omit OH-(H2O)3 explicit first-shell H-bonds.",
        "CHECKPOINT ENOLATE CAVEAT: checkpoints/monomer_glycolaldehyde_enolate.json was relaxed at def2-SVP (no diffuse functions) and must be re-optimized at def2-SVPD before use.",
        "CCSD(T) ZWITTERION T1 DISCLOSURE: TS_R11_strecker_uncat yields T1 = 0.024566 (> 0.020 threshold, max|t1| = 0.066123) and B3LYP/TZVP - CCSD(T)/cc-pVDZ = -7.5241 kcal/mol on its 12.27-13.05 D zwitterion; diffuse-basis CCSD(T) check queued.",
        "TS_F1_enol_w1 SCAFFOLD: PRFO reached step 12 max force 0.069843 eV/A (1 Bofill negative mode), but exact Hessian timed out at 262 s due to concurrent CPU contention; no imaginary-mode vector is fabricated.",
        "HYDRATION MASK MODEL SENSITIVITY: Rung 3 TS8 cluster leaves 0.0929% free CH2O (99.91% masked); separated-monomer CCSD(T)/CBS IEF-PCM leaves 41.35% free CH2O (~445x swing).",
        "DIELECTRIC AT 353.15 K: Sprint 2/3 IEF-PCM calculations reuse eps=78.4 (298.15 K water); real liquid water dielectric at 353.15 K is ~60.9 (BUG-R4-01 disclosed).",
    ]

    scorecard = {
        "schema_version": "1.0",
        "mission": rubric["mission"],
        "rung": int(rubric["rung"]),
        "rung_name": rubric["rung_name"],
        "cycle_id": rubric["cycle_id"],
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "experiments/exp21_rung4_self_copying_loop.py",
        "status": "EXIT_GATE_PASSED" if exit_gate_passed else "PARTIAL_PROGRESS_IN_PROGRESS",
        "exit_gate_passed": exit_gate_passed,
        "zero_biology_or_chemistry_lookup_tables": zero_lookup,
        "zero_fitted_rate_constants": zero_fitted,
        "ambient_box": rubric["ambient_box"],
        "gate_checks": gate_checks,
        "headline_metrics": headline_metrics,
        "verified_valleys": verified_valleys,
        "checkpoint_valleys": checkpoint_valleys,
        "verified_ts_saddles": verified_ts_saddles,
        "in_progress_scaffolds": in_progress_scaffolds,
        "ccsdt_checks": ccsdt_checks,
        "oh_basis_ladder": oh_basis_ladder,
        "ch2o_hydration_mask_ode": ch2o_hydration_mask_ode,
        "next_run_handoff": next_run_handoff,
        "transparent_caveats": transparent_caveats,
        "deliverables": {
            "scorecard_json": "results/rung4_self_copying_loop/scorecard.json",
            "offline_3d_html_lab": "docs/toys/rung4_self_copying_loop.html",
            "toy_html_bytes": toy_bytes,
            "toy_html_external_cdns": len(external_cdn_matches),
        },
    }

    # Build embedded payload for the 100% offline 3D HTML lab
    molecules: list[dict[str, Any]] = []

    def add_ts(
        mid: str,
        short_name: str,
        badge: str,
        kind: str,
        eq: str,
        symbols: list[str],
        coords: list[list[float]],
        charge: int,
        basis: str,
        e_svp: float | None,
        e_tzvp: float | None,
        dipole: float | None,
        dip_vec: list[float] | None,
        n_imag: int | None,
        imag_freq: float | None,
        imag_mode: list[list[float]] | None,
        extra_bonds: list[list[Any]],
        h_part: dict[str, float] | None,
        notes: str,
        status_tone: str,
        stats: dict[str, Any],
    ) -> None:
        molecules.append({
            "id": mid,
            "short_name": short_name,
            "badge": badge,
            "kind": kind,
            "equation": eq,
            "formula": compute_formula(symbols),
            "symbols": symbols,
            "coords": round_nested(coords, 4),
            "charge": charge,
            "electrons": sum({"H": 1, "C": 6, "N": 7, "O": 8}[s] for s in symbols) - charge,
            "basis": basis,
            "E_svp_ha": round(e_svp, 6) if e_svp is not None else None,
            "E_tzvp_ha": round(e_tzvp, 6) if e_tzvp is not None else None,
            "dipole_D": round(dipole, 3) if dipole is not None else None,
            "dipole_vec": round_nested(dip_vec, 3) if dip_vec is not None else None,
            "n_imag": n_imag,
            "imag_freq_cm1": round(imag_freq, 2) if imag_freq is not None else None,
            "imag_mode": imag_mode,
            "extra_bonds": extra_bonds,
            "h_part": round_nested(h_part, 4) if h_part else None,
            "notes": notes,
            "status_tone": status_tone,
            "stats": stats,
        })

    # 1. TS_R11_strecker_uncat (exact imag_mode_cart!)
    add_ts(
        "TS_R11_strecker_uncat",
        "TS R11 Strecker",
        "N_imag = 1 · IRC pending",
        "ts",
        "CH2O + HCN → HOCH2CN (zwitterion ion-pair)",
        ts_r11_ts["symbols"],
        ts_r11_ts["coords_ang"],
        0,
        "def2-TZVP//def2-SVP (IEF-PCM)",
        ts_r11_ts["energy_ha"],
        ts_r11_sp["energy_ha"],
        ts_r11_sp["dipole_com_debye"],
        ts_r11_sp["dipole_com_vec_debye"],
        1,
        ts_r11_ts["imag_freq_cm1"],
        ts_r11_mode,
        [[0, 4, "forming C–C (2.79 Å)"]],
        ts_r11_ts["h_imag_participation"],
        "Tightly converged zwitterionic saddle (max force 0.0038 eV/Å, dipole 13.05 D in TZVP PCM). Plus-branch IRC descended −46.04 kcal/mol; minus branch & RC/PC Hessians queued. CCSD(T)/cc-pVDZ T1 = 0.0246 disclosed.",
        "amber",
        {
            "max_force_eV_A": round(float(ts_r11_ts["max_force_eV_A"]), 5),
            "min_real_freq_cm1": round(float(ts_r11_ts["min_real_freq_cm1"]), 2),
            "dE_pcm_tzvp_sep": round(float(ts_r11_cc["dE_PCM_DF_B3LYP_TZVP_TS_minus_sep_kcal_mol"]), 2),
            "T1_cc_pVDZ": round(float(ts_r11_cc["T1_diagnostics_cc_pVDZ"]["TS_R11_strecker_uncat"]), 4),
            "irc_plus_drop_kcal": -46.04,
            "source": "sprint3_ts_strecker_r08taut.json",
        },
    )

    # 2. TS_R08_w1 (exact imag_mode_cart!)
    add_ts(
        "TS_R08_w1",
        "TS R08 (+1 H2O)",
        "N_imag = 1 · 6-ring relay",
        "ts",
        "HCN + 2 H2O → HN=CHOH + H2O",
        ts_r08_ts["symbols"],
        ts_r08_ts["coords_ang"],
        0,
        "def2-TZVP//def2-SVP (IEF-PCM)",
        ts_r08_ts["energy_ha"],
        ts_r08_sp["energy_ha"],
        ts_r08_sp["dipole_com_debye"],
        ts_r08_sp["dipole_com_vec_debye"],
        1,
        ts_r08_ts["imag_freq_cm1"],
        ts_r08_mode,
        [
            [0, 3, "C–O attack (1.66 Å)"],
            [3, 5, "O3–H5 (1.22 Å)"],
            [5, 6, "H5–O6 (1.20 Å)"],
            [6, 8, "O6–H8 (1.11 Å)"],
            [8, 2, "H8–N2 (1.46 Å)"],
        ],
        s3_r08["ts_h_imag_participation"],
        "6-membered cyclic proton-relay saddle (H5 carries 53.1% and H8 27.8% of mass-weighted mode!). Plus-branch IRC descended −36.87 kcal/mol; separated 55.5 M t½(Wigner, 298 K) = 4.47×10¹⁰ yr (+17.96 kcal/mol slower than Rung 3 TS8).",
        "amber",
        {
            "max_force_eV_A": round(float(ts_r08_ts["max_force_eV_A"]), 5),
            "min_real_freq_cm1": round(float(ts_r08_ts["min_real_freq_cm1"]), 2),
            "dG_dag_55p5M_298K": round(float(ts_r08_k298["dG_dag_sep_55p5M_tzvp_rrho_kcal_mol"]), 2),
            "kappa_wigner_298K": round(float(ts_r08_k298["kappa_wigner"]), 3),
            "t_half_55p5M": ts_r08_h2h["ts_r08w1_t_half_Wigner_55p5M_298K_human"],
            "irc_plus_drop_kcal": -36.87,
            "source": "sprint3_ts_r08w1.json",
        },
    )

    # 3. TS_F1_enol_w1 PRFO Step 12 Scaffold (NO fabricated imag_mode!)
    add_ts(
        "TS_F1_enol_w1",
        "TS F1 Enol (step 12)",
        "PRFO scaffold · Hess pending",
        "scaffold",
        "HOCH2-CHO + H2O → Z-HOCH=CHOH + H2O",
        s3_f1["hf321g_pcm_seed"]["symbols"],
        f1_best["coords_ang"],
        0,
        "DF-B3LYP/def2-SVP PRFO (IEF-PCM)",
        f1_best["energy_ha"],
        None,
        None,
        None,
        None,
        None,
        None,
        [
            [3, 5, "C2–H2a (1.57 Å)"],
            [5, 8, "H2a–Ow (1.17 Å)"],
            [8, 9, "Ow–Hw1 (1.04 Å)"],
            [9, 1, "Hw1–O1 (1.57 Å)"],
        ],
        None,
        "Unverified near-saddle scaffold (PRFO Step 12: max force 0.0698 eV/Å, 1 Bofill negative eigenvalue, mode overlap 1.00). Exact Hessian timed out at 262 s under CPU contention; oscillation intentionally disabled until exact Hessian converges.",
        "slate",
        {
            "max_force_eV_A": round(float(f1_best["max_force_eV_A"]), 5),
            "rms_force_eV_A": round(float(f1_best["rms_force_eV_A"]), 5),
            "dE_from_step0_kcal": round(float(f1_best["dE_from_step0_kcal_mol"]), 2),
            "bofill_neg_modes": int(f1_best["n_neg_hess_bofill"]),
            "source": "sprint3_ts_f1_enol_w1.json",
        },
    )

    # Relaxed valleys (prompt highlights + complete S2 suite!)
    valley_specs = [
        ("glycolaldehyde", "Glycolaldehyde (C2)", "ckpt · N_imag=0", "ckpt", ckpt_ga, "Primary 1-copy formose replicator seed (def2-SVP IEF-PCM checkpoint; promotion to Sprint #4 queued)."),
        ("glycolaldehyde_enolate", "GA Enolate⁻", "ckpt · SVP caveat", "ckpt_warn", ckpt_gae, "CAVEAT: Relaxed at def2-SVP without diffuse functions (see Tab 3 basis trap!). Re-opt at def2-SVPD queued."),
        ("HCOOH", "HCOOH", "N_imag=0 · S2", "s2", s2v["valleys"]["HCOOH"], "Cannizzaro disproportionation acid product (def2-TZVP//def2-SVP IEF-PCM)."),
        ("HCOO_minus_SVPD", "HCOO⁻ (SVPD)", "N_imag=0 · S2", "s2", s2v["valleys"]["HCOO_minus_SVPD"], "Formate anion relaxed with diffuse def2-SVPD functions (def2-TZVPD//def2-SVPD IEF-PCM)."),
        ("CH2O", "CH2O", "N_imag=0 · S2", "s2", s2v["valleys"]["CH2O"], "Formaldehyde raw feedstock monomer feeding both the formose loop and Cannizzaro/Strecker drains."),
        ("CH2(OH)O_minus_SVPD", "CH2(OH)O⁻ (SVPD)", "N_imag=0 · S2", "s2", s2v["valleys"]["CH2(OH)O_minus_SVPD"], "Methanediol monoanion (alkaline Cannizzaro hydride-donor precursor; def2-TZVPD//def2-SVPD)."),
        ("HCN", "HCN", "N_imag=0 · S2", "s2", s2v["valleys"]["HCN"], "Hydrogen cyanide co-feed (competing Strecker & hydrolysis drain)."),
        ("HN_CHOH", "HN=CHOH", "N_imag=0 · S2", "s2", s2v["valleys"]["HN_CHOH"], "Formimidic acid (HCN hydrolysis intermediate; CCSD(T) residual −4.02 kcal/mol disclosed)."),
        ("CH3OH", "CH3OH", "N_imag=0 · S2", "s2", s2v["valleys"]["CH3OH"], "Methanol (Cannizzaro disproportionation reduced product)."),
        ("H2O", "H2O", "N_imag=0 · S2", "s2", s2v["valleys"]["H2O"], "Liquid water solvent & explicit proton-relay catalyst (bulk 55.5 M)."),
        ("OH_minus_SVPD", "OH⁻ (SVPD)", "N_imag=0 · S2", "s2", s2v["valleys"]["OH_minus_SVPD"], "Hydroxide ion relaxed with diffuse def2-SVPD (shifted −49.96 kcal/mol vs SVP!)."),
    ]
    for vid, short_n, badge, vkind, rec, note in valley_specs:
        is_ckpt = vkind.startswith("ckpt")
        e_svp = rec.get("energy_ha_svp") if is_ckpt else rec.get("E_opt_ha")
        e_tz = None if is_ckpt else (rec.get("E_tzvpd_ha") if rec.get("E_tzvpd_ha") is not None else rec.get("E_tzvp_ha"))
        dip = rec.get("dipole_debye") if is_ckpt else (
            rec.get("dipole_tzvpd_debye") if rec.get("dipole_tzvpd_debye") is not None else rec.get("dipole_tzvp_debye")
        )
        basis_lbl = "def2-SVP (IEF-PCM ckpt)" if is_ckpt else (
            "def2-TZVPD//def2-SVPD (IEF-PCM)" if rec.get("basis_opt") == "def2-SVPD" else "def2-TZVP//def2-SVP (IEF-PCM)"
        )
        add_ts(
            vid,
            short_n,
            badge,
            "valley",
            f"Relaxed aqueous valley ({compute_formula(rec['symbols'])})",
            rec["symbols"],
            rec["coords_ang"],
            int(rec["charge"]),
            basis_lbl,
            float(e_svp) if e_svp is not None else None,
            float(e_tz) if e_tz is not None else None,
            float(dip) if dip is not None else None,
            None,
            0,
            None,
            None,
            [],
            None,
            note,
            "warn" if vkind == "ckpt_warn" else "teal",
            {
                "min_real_freq_cm1": round(float(rec["min_real_freq_cm1"] if is_ckpt else rec["freqs_real_min5_cm1"][0]), 1),
                "max_force_eV_A": round(float(rec.get("max_force_eV_A", 0.0)), 5),
                "source": f"checkpoints/monomer_{vid}.json" if is_ckpt else "sprint2_formose_valleys.json",
            },
        )

    # Compact phase diagrams payload (exact 3 x 11x11 grids from sprint3_replication_kinetics.json)
    pd_compact: dict[str, Any] = {}
    for pk, pv in s3_kin["phase_diagrams"].items():
        grid_compact = []
        for row in pv["grid"]:
            r_out = []
            for cell in row:
                r_out.append({
                    "f": cell["dg_formose_rd"],
                    "t": cell["dg_tar"],
                    "r": cell["regime"][0],  # l, t, h, w
                    "g": round(float(cell["g_peak"]), 4) if cell["g_peak"] is not None else None,
                    "d": round(float(cell["doublings_c2"]), 3) if cell["doublings_c2"] is not None else 0.0,
                    "td": round(float(cell["t_double_s"]), 2) if cell["t_double_s"] is not None else None,
                    "fc": round(float(cell["food_consumed_frac"]), 4) if cell["food_consumed_frac"] is not None else 0.0,
                })
            grid_compact.append(r_out)
        pd_compact[pk] = {
            "temp_k": pv["temp_k"],
            "ph": pv["ph"],
            "ch2o_0": pv["ch2o_0"],
            "c2_0": pv["c2_0"],
            "hcn_0": pv["hcn_0"],
            "t_end_s": pv["t_end_s"],
            "f_vals": pv["dg_formose_vals"],
            "t_vals": pv["dg_tar_vals"],
            "zone_counts": pv["zone_counts"],
            "max_atom_drift": pv["max_atom_drift"],
            "grid": grid_compact,
        }

    # Exact ODE constants pulled straight from Rung 3 + Rung 4 JSONs
    ts8_rec = next(
        t for t in r3["transition_states"]
        if t.get("reaction_id") == "TS8_CH2O_3H2O_w2" and t.get("phase") == "iefpcm_water"
    )
    ode_params = {
        "water_M": WATER_M,
        "ts8": {
            "dG_dag_cluster_298K": float(ts8_rec["barrier_kcal_mol"]),
            "dG_rxn_cluster_298K": float(ts8_rec["dG_rxn_rrho_kcal_mol"]),
            "kappa_eckart_298K": float(ts8_rec["kappa_eckart_298K"]),
            "imag_freq_cm1": float(ts8_rec["imag_freq_cm1"]),
        },
        "verified_valleys_dg_1m": {
            "R9_cannizzaro": {
                "dG_298": float(s3_kin["verified_valleys_dg_1m"]["R9_cannizzaro"]["dG_1M_298K_kcal_mol"]),
                "dG_353": float(s3_kin["verified_valleys_dg_1m"]["R9_cannizzaro"]["dG_1M_353K_kcal_mol"]),
            },
            "R6_R08_w1": {
                "dG_298": float(s3_kin["verified_valleys_dg_1m"]["R6_R08_w1"]["dG_1M_298K_kcal_mol"]),
                "dG_353": float(s3_kin["verified_valleys_dg_1m"]["R6_R08_w1"]["dG_1M_353K_kcal_mol"]),
            },
        },
        "exploratory_dg_rxn_1m": {
            "R2_enol": 4.0,
            "R3_aldol1": -13.0,
            "R4_aldol2": -8.5,
            "R5_retro": -0.5,
            "R7_R08_taut": -11.0,
            "R8_R11_strecker": -7.0,
            "R10_mgx_tar": -10.0,
            "R11_c5_tar": -9.0,
        },
        "hydration_models": hyd["models_298K"],
    }

    toy_payload = {
        "generated_utc": scorecard["generated_utc"],
        "status": scorecard["status"],
        "headline": headline_metrics,
        "molecules": molecules,
        "basis_ladder": oh_basis_ladder,
        "ccsdt_checks": ccsdt_checks,
        "phase_diagrams": pd_compact,
        "ode_params": ode_params,
        "caveats": transparent_caveats,
    }

    return {"scorecard": scorecard, "toy_payload": toy_payload}


def render_toy_html(payload: dict[str, Any]) -> str:
    data_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    # Prevent closing script tag inside JSON
    data_json = data_json.replace("</", "<\\/")

    html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0" />
<title>Rung 4 — Self-Copying Loop (1 → 2) &amp; Tar Races</title>
<style>
  :root {
    --bg: #FFFFFF;
    --panel: #F7F8FA;
    --canvas-bg: #FAFBFD;
    --ink: #111827;
    --ink-2: #374151;
    --muted: #6B7280;
    --line: #E5E7EB;
    --line-strong: #CBD5E1;
    --accent: #0F766E;
    --accent-soft: #ECFDF5;
    --blue: #2563EB;
    --amber: #B45309;
    --amber-soft: #FFFBEB;
    --red: #B91C1C;
    --red-soft: #FEF2F2;
    --purple: #6D28D9;
    --slate: #475569;
  }
  *, *::before, *::after { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg); color: var(--ink);
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.48;
    -webkit-font-smoothing: antialiased;
  }
  .num { font-variant-numeric: tabular-nums; }
  .wrap { max-width: 1200px; margin: 0 auto; padding: 16px 20px 64px; }

  .topbar {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
    gap: 10px; padding-bottom: 12px; border-bottom: 1px solid var(--line);
    font-size: 0.82rem; color: var(--muted);
  }
  .topbar-links { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
  .topbar a { color: var(--ink-2); text-decoration: none; font-weight: 500; }
  .topbar a:hover { color: var(--ink); text-decoration: underline; }
  .topbar a.cur { color: var(--accent); font-weight: 700; }

  header.hero { padding: 20px 0 14px; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 14px; align-items: flex-start; }
  .hero-copy { max-width: 74ch; }
  header.hero h1 {
    margin: 0 0 6px; font-size: clamp(1.5rem, 2.7vw, 2.05rem);
    font-weight: 720; letter-spacing: -0.025em; line-height: 1.15;
  }
  header.hero p.lead { margin: 0; font-size: 0.96rem; color: var(--ink-2); }

  .status-pill {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 6px 12px; border-radius: 999px;
    font-size: 0.76rem; font-weight: 700; letter-spacing: 0.02em;
    border: 1px solid #F59E0B; background: var(--amber-soft); color: #92400E;
    white-space: nowrap;
  }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; background: #D97706; }

  .kpi-strip {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px; margin: 12px 0 18px;
  }
  .kpi {
    border: 1px solid var(--line); border-radius: 10px;
    padding: 11px 14px; background: var(--bg);
  }
  .kpi-label { font-size: 0.74rem; color: var(--muted); font-weight: 600; margin-bottom: 2px; }
  .kpi-val { font-size: 1.15rem; font-weight: 720; color: var(--ink); letter-spacing: -0.015em; }
  .kpi-sub { font-size: 0.74rem; color: var(--ink-2); margin-top: 2px; }

  /* Primary 3 Tabs */
  .main-tabs {
    display: flex; gap: 6px; flex-wrap: wrap; padding: 4px;
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 11px; margin-bottom: 18px;
  }
  .main-tab {
    flex: 1 1 200px; text-align: left; padding: 10px 14px;
    border: 1px solid transparent; border-radius: 8px; background: transparent;
    cursor: pointer; font-family: inherit; color: var(--ink-2);
    transition: background 0.14s, color 0.14s, border-color 0.14s;
  }
  .main-tab:hover { background: rgba(255,255,255,0.72); color: var(--ink); }
  .main-tab.active { background: #FFFFFF; color: var(--ink); border-color: var(--line-strong); }
  .mt-title { display: block; font-size: 0.9rem; font-weight: 700; }
  .mt-sub { display: block; font-size: 0.75rem; color: var(--muted); margin-top: 1px; }

  .tab-pane { display: none; }
  .tab-pane.active { display: block; }

  .section-note {
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    padding: 9px 13px; border: 1px solid #FDE68A; background: var(--amber-soft);
    border-radius: 9px; font-size: 0.82rem; color: #78350F; margin-bottom: 14px;
  }
  .section-note strong { color: #92400E; }

  /* Tab 1 Layout */
  .mol-groups { display: flex; flex-direction: column; gap: 8px; margin-bottom: 14px; }
  .mol-group-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .group-tag {
    font-size: 0.72rem; font-weight: 700; color: var(--muted);
    min-width: 112px; text-transform: uppercase; letter-spacing: 0.04em;
  }
  .mol-pill {
    display: inline-flex; flex-direction: column; align-items: flex-start;
    padding: 6px 10px; border: 1px solid var(--line); border-radius: 8px;
    background: var(--bg); color: var(--ink-2); cursor: pointer;
    font-family: inherit; font-size: 0.78rem; transition: all 0.12s;
  }
  .mol-pill:hover { border-color: var(--line-strong); background: var(--panel); }
  .mol-pill.active { background: var(--ink); color: #FFFFFF; border-color: var(--ink); }
  .mol-pill .mp-sub { font-size: 0.67rem; opacity: 0.78; }
  .mol-pill.warn-pill:not(.active) { border-color: #F59E0B; background: #FFFDF5; }

  .viewer-grid {
    display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(300px, 1fr);
    gap: 16px; align-items: start;
  }
  .canvas-card {
    position: relative; border: 1px solid var(--line); border-radius: 12px;
    background: var(--canvas-bg); overflow: hidden;
  }
  #molCanvas { width: 100%; height: 460px; display: block; cursor: grab; touch-action: none; }
  #molCanvas:active { cursor: grabbing; }
  .hud-tl { position: absolute; top: 12px; left: 14px; pointer-events: none; max-width: 68%; }
  .hud-eq { font-size: 0.88rem; font-weight: 700; color: var(--ink); background: rgba(250,251,253,0.88); padding: 2px 7px 2px 2px; border-radius: 5px; }
  .hud-meta { font-size: 0.74rem; color: var(--muted); margin-top: 2px; background: rgba(250,251,253,0.85); display: inline-block; padding: 1px 6px 1px 2px; border-radius: 4px; }
  .hud-tr { position: absolute; top: 10px; right: 10px; display: flex; flex-wrap: wrap; gap: 5px; justify-content: flex-end; max-width: 48%; }
  .hud-bl {
    position: absolute; bottom: 10px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
    pointer-events: none; font-size: 0.73rem; color: var(--muted);
  }
  .legend-inline { display: flex; gap: 10px; align-items: center; background: rgba(250,251,253,0.9); padding: 3px 8px; border-radius: 6px; border: 1px solid var(--line); }
  .sw { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 3px; vertical-align: middle; }
  .mini-btn {
    pointer-events: auto;
    background: rgba(255,255,255,0.94); border: 1px solid var(--line-strong);
    border-radius: 7px; padding: 4px 9px; font-size: 0.73rem; font-weight: 600;
    color: var(--ink-2); cursor: pointer; font-family: inherit;
  }
  .mini-btn:hover { background: #FFFFFF; color: var(--ink); }
  .mini-btn.on { background: var(--ink); color: #FFFFFF; border-color: var(--ink); }
  .mini-btn:disabled { opacity: 0.45; cursor: not-allowed; }

  .spec-panel { border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; background: var(--bg); }
  .spec-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 8px; }
  .spec-head h2 { margin: 0; font-size: 1.08rem; font-weight: 720; }
  .tone-badge { font-size: 0.7rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--line); }
  .tone-amber { background: var(--amber-soft); color: #92400E; border-color: #FCD34D; }
  .tone-teal { background: var(--accent-soft); color: #065F46; border-color: #6EE7B7; }
  .tone-warn { background: var(--red-soft); color: #991B1B; border-color: #FCA5A5; }
  .tone-slate { background: var(--panel); color: var(--slate); border-color: var(--line-strong); }

  .spec-dl { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 12px; margin: 10px 0; font-size: 0.8rem; }
  .spec-item { border-bottom: 1px solid var(--line); padding-bottom: 4px; }
  .spec-k { color: var(--muted); font-size: 0.71rem; display: block; }
  .spec-v { font-weight: 650; color: var(--ink); }
  .spec-note { font-size: 0.81rem; color: var(--ink-2); background: var(--panel); padding: 9px 11px; border-radius: 8px; border: 1px solid var(--line); margin-top: 10px; }

  .bar-list { margin-top: 10px; display: flex; flex-direction: column; gap: 5px; }
  .bar-row { display: grid; grid-template-columns: 64px 1fr 48px; gap: 8px; align-items: center; font-size: 0.75rem; }
  .bar-track { height: 7px; background: var(--panel); border-radius: 999px; overflow: hidden; border: 1px solid var(--line); }
  .bar-fill { height: 100%; background: var(--accent); border-radius: 999px; }

  /* Tab 2 ODE Simulator */
  .ode-grid { display: grid; grid-template-columns: 310px minmax(0, 1fr); gap: 16px; align-items: start; }
  .controls-card {
    border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; background: var(--panel);
  }
  .preset-row { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 12px; }
  .preset-btn {
    flex: 1 1 46%; padding: 6px 8px; font-size: 0.73rem; font-weight: 650;
    border: 1px solid var(--line-strong); border-radius: 7px; background: #FFFFFF;
    color: var(--ink-2); cursor: pointer; font-family: inherit;
  }
  .preset-btn:hover { border-color: var(--accent); color: var(--accent); }
  .ctrl { margin-bottom: 12px; }
  .ctrl label { display: flex; justify-content: space-between; font-size: 0.79rem; font-weight: 650; color: var(--ink-2); margin-bottom: 4px; }
  .ctrl input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .toggle-row { display: flex; gap: 6px; margin-top: 4px; }
  .tog-btn {
    flex: 1; padding: 6px 8px; font-size: 0.75rem; font-weight: 650;
    border: 1px solid var(--line-strong); border-radius: 7px; background: #FFFFFF;
    color: var(--ink-2); cursor: pointer; font-family: inherit;
  }
  .tog-btn.active { background: var(--ink); color: #FFFFFF; border-color: var(--ink); }
  .check-line { display: flex; align-items: center; gap: 7px; font-size: 0.78rem; color: var(--ink-2); cursor: pointer; margin-top: 8px; }

  .ode-main { display: flex; flex-direction: column; gap: 12px; }
  .ode-kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; }
  .mini-kpi { border: 1px solid var(--line); border-radius: 9px; padding: 8px 10px; background: var(--bg); }
  .mini-kpi .mk-l { font-size: 0.69rem; color: var(--muted); font-weight: 600; }
  .mini-kpi .mk-v { font-size: 0.96rem; font-weight: 720; color: var(--ink); }
  .regime-life { border-color: #34D399; background: var(--accent-soft); }
  .regime-life .mk-v { color: #065F46; }
  .regime-tar { border-color: #FCA5A5; background: var(--red-soft); }
  .regime-tar .mk-v { color: #991B1B; }
  .regime-stall { border-color: #FCD34D; background: var(--amber-soft); }
  .regime-stall .mk-v { color: #92400E; }
  .regime-wash { border-color: #CBD5E1; background: #F1F5F9; }
  .regime-wash .mk-v { color: #334155; }

  .plot-card { border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px 10px; background: var(--bg); }
  .plot-head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 6px; }
  .plot-head h3 { margin: 0; font-size: 0.92rem; font-weight: 700; }
  .plot-legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 0.72rem; color: var(--ink-2); }
  .pl-item { display: inline-flex; align-items: center; gap: 4px; }
  .pl-sw { width: 12px; height: 3px; border-radius: 2px; display: inline-block; }
  #odeCanvas { width: 100%; height: 330px; display: block; }

  .atom-bar {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    border: 1px solid var(--line); border-radius: 9px; padding: 8px 12px; background: var(--panel);
    font-size: 0.76rem; color: var(--ink-2);
  }
  .atom-chips { display: flex; flex-wrap: wrap; gap: 10px; }
  .carbon-bar-wrap { border: 1px solid var(--line); border-radius: 9px; padding: 9px 12px; background: var(--bg); }
  .carbon-bar-label { font-size: 0.74rem; font-weight: 650; color: var(--ink-2); margin-bottom: 5px; display: flex; justify-content: space-between; }
  .carbon-stack { display: flex; width: 100%; height: 16px; border-radius: 6px; overflow: hidden; border: 1px solid var(--line); background: var(--panel); }
  .carbon-legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 0.71rem; color: var(--muted); margin-top: 6px; }

  /* Tab 3 Basis Trap & Phase Diagrams */
  .t3-grid { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1.15fr); gap: 16px; align-items: start; }
  #basisCanvas { width: 100%; height: 300px; display: block; }
  #phaseCanvas { width: 100%; height: 340px; display: block; cursor: pointer; }
  .zone-summary { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; font-size: 0.74rem; }
  .z-chip { display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px; border-radius: 999px; border: 1px solid var(--line); background: var(--panel); }
  .z-dot { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
  .hover-readout { font-size: 0.76rem; color: var(--ink-2); margin-top: 6px; min-height: 20px; }

  /* Native Clean Tables */
  h3.sub-h { margin: 24px 0 8px; font-size: 0.96rem; font-weight: 700; }
  .tbl-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
  thead th {
    text-align: left; padding: 8px 10px; background: var(--panel);
    border-bottom: 1px solid var(--line); font-weight: 700; color: var(--ink-2); white-space: nowrap;
  }
  tbody td { padding: 7px 10px; border-bottom: 1px solid var(--line); color: var(--ink); vertical-align: top; }
  tbody tr:last-child td { border-bottom: none; }
  .caveat-box {
    margin-top: 22px; padding: 12px 15px; border: 1px solid var(--line); border-radius: 10px;
    background: var(--panel); font-size: 0.79rem; color: var(--ink-2);
  }
  .caveat-box h4 { margin: 0 0 6px; font-size: 0.82rem; color: var(--ink); }
  .caveat-box ul { margin: 0; padding-left: 18px; }
  .caveat-box li { margin-bottom: 3px; }
  footer { margin-top: 28px; padding-top: 12px; border-top: 1px solid var(--line); font-size: 0.76rem; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }

  @media (max-width: 920px) {
    .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .viewer-grid, .ode-grid, .t3-grid { grid-template-columns: 1fr; }
    .ode-kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    #molCanvas { height: 360px; }
  }
  @media (max-width: 520px) {
    .wrap { padding: 12px 12px 48px; }
    .ode-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .spec-dl { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="wrap">
  <nav class="topbar" aria-label="Mission Spine II navigation">
    <div class="topbar-links">
      <a href="../report/">Progress Brief</a>
      <a href="rung1_quarks_to_atoms.html">Rung 1</a>
      <a href="rung2_water_and_food.html">Rung 2</a>
      <a href="rung3_quantum_hill_referee.html">Rung 3</a>
      <a href="rung4_self_copying_loop.html" class="cur">Rung 4 (Active)</a>
    </div>
    <span>100% offline self-contained · zero external CDNs · zero fitted biological rates</span>
  </nav>

  <header class="hero">
    <div class="hero-copy">
      <h1>Rung 4 — Self-Copying Loop (1 → 2) &amp; Tar Races</h1>
      <p class="lead">
        Inspect real quantum-chemistry 3D valleys and freshly converged saddle-point transition states from PySCF, run the exact 15-species atom-conserving formose vs. tar kinetics in liquid water, and audit the OH⁻ diffuse-basis trap and 11×11 survival phase diagrams.
      </p>
    </div>
    <div class="status-pill"><span class="status-dot"></span>PARTIAL PROGRESS · EXIT GATE PENDING</div>
  </header>

  <section class="kpi-strip" id="kpiStrip"></section>

  <div class="main-tabs" role="tablist">
    <button class="main-tab active" data-tab="tab1" role="tab" aria-selected="true">
      <span class="mt-title">1. 3D Quantum Structures</span>
      <span class="mt-sub">Real PySCF valleys, TS_R11, TS_R08_w1 &amp; TS_F1 scaffold</span>
    </button>
    <button class="main-tab" data-tab="tab2" role="tab" aria-selected="false">
      <span class="mt-title">2. Live 1 → 2 Loop vs Tar &amp; Water Mask</span>
      <span class="mt-sub">Exact 15-species [C,H,O,N]-conserving ODE in browser</span>
    </button>
    <button class="main-tab" data-tab="tab3" role="tab" aria-selected="false">
      <span class="mt-title">3. OH⁻ Diffuse Basis Trap &amp; Phase Diagrams</span>
      <span class="mt-sub">SVP −7.05 → TZVPD +10.22 pKa &amp; 3 × 11×11 maps</span>
    </button>
  </div>

  <!-- TAB 1 -->
  <section id="tab1" class="tab-pane active">
    <div class="mol-groups" id="molGroups"></div>
    <div class="viewer-grid">
      <div class="canvas-card">
        <canvas id="molCanvas"></canvas>
        <div class="hud-tl">
          <div class="hud-eq" id="molHudEq"></div>
          <div class="hud-meta" id="molHudMeta"></div>
        </div>
        <div class="hud-tr">
          <button class="mini-btn on" id="btnMode" title="Toggle exact PySCF imaginary-mode vibration">Vibrate Mode</button>
          <button class="mini-btn on" id="btnLabels">Labels</button>
          <button class="mini-btn on" id="btnDipole">Dipole</button>
          <button class="mini-btn" id="btnSpin">Spin</button>
          <button class="mini-btn" id="btnReset">Reset</button>
        </div>
        <div class="hud-bl">
          <div class="legend-inline">
            <span><i class="sw" style="background:#334155"></i>C</span>
            <span><i class="sw" style="background:#DC2626"></i>O</span>
            <span><i class="sw" style="background:#2563EB"></i>N</span>
            <span><i class="sw" style="background:#CBD5E1;border:1px solid #94A3B8"></i>H</span>
          </div>
          <span style="background:rgba(250,251,253,0.9);padding:2px 7px;border-radius:5px;border:1px solid var(--line);">Drag to rotate · Scroll / pinch to zoom</span>
        </div>
      </div>
      <aside class="spec-panel" id="specPanel"></aside>
    </div>

    <h3 class="sub-h">All Embedded PySCF Structures &amp; Verification Tier</h3>
    <div class="tbl-wrap">
      <table id="molTable">
        <thead>
          <tr>
            <th>Structure</th><th>Formula</th><th>Charge</th><th>Basis (IEF-PCM)</th>
            <th>N_imag / ν_imag</th><th>μ_COM (D)</th><th>E_TZVP/D (Ha)</th><th>Status</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <!-- TAB 2 -->
  <section id="tab2" class="tab-pane">
    <div class="section-note">
      <strong>Exploratory Phase-Space Explorer — Full Formose DFT Closure In Progress.</strong>
      <span>Only R1_hyd (Rung 3 TS8_CH2O_3H2O_w2) + valley ΔG° for R9_cannizzaro &amp; R6_R08_w1 are PySCF-verified here; F1–F6, R08_taut, R11, Cannizzaro, MGX &amp; C5 barriers are interactive swept parameters.</span>
    </div>

    <div class="ode-grid">
      <div class="controls-card">
        <div class="preset-row">
          <button class="preset-btn" data-preset="life">Life Window (18/26)</button>
          <button class="preset-btn" data-preset="tar">Tar Death (22/22 +HCN)</button>
          <button class="preset-btn" data-preset="maskflip">Mask Flip (16/16)</button>
          <button class="preset-btn" data-preset="hot">Hot Vent 80 °C (20/26)</button>
        </div>

        <div class="ctrl">
          <label><span>Temperature</span><span class="num" id="lblTemp">25 °C (298.15 K)</span></label>
          <div class="toggle-row">
            <button class="tog-btn active" id="btnT298">25 °C (298 K)</button>
            <button class="tog-btn" id="btnT353">80 °C (353 K)</button>
          </div>
          <input type="range" id="slTemp" min="273.15" max="373.15" step="0.5" value="298.15" />
        </div>

        <div class="ctrl">
          <label><span>CH₂O Water Mask (Rung 3 TS8)</span><span class="num" id="lblMask">ON</span></label>
          <div class="toggle-row">
            <button class="tog-btn active" id="btnMaskOn">ON (99.91% hidden)</button>
            <button class="tog-btn" id="btnMaskOff">OFF (unmasked)</button>
          </div>
        </div>

        <div class="ctrl">
          <label><span>Formose Rate-Limiting Hill</span><span class="num" id="lblFormose">18.0 kcal/mol</span></label>
          <input type="range" id="slFormose" min="12" max="32" step="0.2" value="18.0" />
        </div>

        <div class="ctrl">
          <label><span>Cannizzaro / Tar Hill</span><span class="num" id="lblTar">26.0 kcal/mol</span></label>
          <input type="range" id="slTar" min="16" max="36" step="0.2" value="26.0" />
        </div>

        <div class="ctrl">
          <label><span>[HCN] Co-Feed</span><span class="num" id="lblHcn">5 mM</span></label>
          <input type="range" id="slHcn" min="0" max="100" step="1" value="5" />
        </div>

        <div class="ctrl">
          <label><span>Ocean Dilution D (CSTR)</span><span class="num" id="lblDil">0 (Batch)</span></label>
          <input type="range" id="slDil" min="0" max="7" step="0.05" value="0" />
          <div style="font-size:0.69rem;color:var(--muted);margin-top:2px;">0 = closed batch · 0.05–7 maps 10⁻⁸ → 10⁻¹ s⁻¹</div>
        </div>

        <label class="check-line">
          <input type="checkbox" id="chkCompareMask" checked />
          <span>Overlay dashed curve for opposite Water Mask state</span>
        </label>
        <div style="font-size:0.71rem;color:var(--muted);margin-top:10px;line-height:1.4;">
          Fixed feedstock: [CH₂O]₀_tot = 0.10 M, [C2]₀ = 0.10 mM, [H₂O]₀ = 55.5 M, pH 7.0, t_end = 10⁶ s (~11.6 d). Exact Rosenbrock2 implicit solver matching <code>src/rung4_replication_kinetics.py</code>.
        </div>
      </div>

      <div class="ode-main">
        <div class="ode-kpis">
          <div class="mini-kpi" id="kpiRegime"><div class="mk-l">Regime</div><div class="mk-v">—</div></div>
          <div class="mini-kpi"><div class="mk-l">G_peak (birth / loss)</div><div class="mk-v num" id="kpiGpeak">—</div></div>
          <div class="mini-kpi"><div class="mk-l">C2 Doublings</div><div class="mk-v num" id="kpiDoub">—</div></div>
          <div class="mini-kpi"><div class="mk-l">First Doubling Time</div><div class="mk-v num" id="kpiTdoub">—</div></div>
          <div class="mini-kpi"><div class="mk-l">Free CH₂O Fraction</div><div class="mk-v num" id="kpiFree">—</div></div>
        </div>

        <div class="plot-card">
          <div class="plot-head">
            <h3>Species Concentrations vs. Log Time (0 → 10⁶ s)</h3>
            <div class="plot-legend">
              <span class="pl-item"><i class="pl-sw" style="background:#0F766E"></i>C2 replicator</span>
              <span class="pl-item"><i class="pl-sw" style="background:#059669;border-top:1px dotted #059669"></i>C2+C3+2·C4</span>
              <span class="pl-item"><i class="pl-sw" style="background:#2563EB"></i>Food (CH₂O+hyd)</span>
              <span class="pl-item"><i class="pl-sw" style="background:#DC2626"></i>Cannizzaro</span>
              <span class="pl-item"><i class="pl-sw" style="background:#B45309"></i>MGX + C5 tar</span>
              <span class="pl-item"><i class="pl-sw" style="background:#6D28D9"></i>HCN drains</span>
            </div>
          </div>
          <canvas id="odeCanvas"></canvas>
          <div class="hover-readout num" id="odeReadout">Move cursor over plot to inspect concentrations &amp; instantaneous replication gain.</div>
        </div>

        <div class="atom-bar">
          <div><strong>Live [C, H, O, N] Balance Audit:</strong> <span id="atomStatus" class="num">—</span></div>
          <div class="atom-chips num" id="atomDrifts"></div>
        </div>

        <div class="carbon-bar-wrap">
          <div class="carbon-bar-label">
            <span>Final Carbon Fate at t = 10⁶ s</span>
            <span class="num" id="carbonTotalLbl">—</span>
          </div>
          <div class="carbon-stack" id="carbonStack"></div>
          <div class="carbon-legend" id="carbonLegend"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section id="tab3" class="tab-pane">
    <div class="t3-grid">
      <div class="plot-card">
        <div class="plot-head">
          <h3>OH⁻ Diffuse Basis Trap (GA + OH⁻ → Enolate⁻ + H₂O)</h3>
          <div class="toggle-row" style="margin:0;">
            <button class="tog-btn active" data-bmode="pka">pKa(GA)</button>
            <button class="tog-btn" data-bmode="de">ΔE (kcal/mol)</button>
            <button class="tog-btn" data-bmode="err">Shift vs TZVPD</button>
          </div>
        </div>
        <canvas id="basisCanvas"></canvas>
        <div class="hover-readout" id="basisReadout">
          Without diffuse functions, def2-SVP under-stabilizes OH⁻ by 49.96 kcal/mol — creating a spurious pKa = −7.05 artifact. Adding diffuse functions (SVPD / aug-cc-pVDZ / TZVPD) converges tightly within 0.22 kcal/mol.
        </div>
      </div>

      <div class="plot-card">
        <div class="plot-head">
          <h3>11×11 Survival Phase Diagrams (from Sprint #3 Radau ODE)</h3>
          <div class="toggle-row" style="margin:0;">
            <button class="tog-btn active" data-pd="298K_pH7_pure_formose">298 K Pure</button>
            <button class="tog-btn" data-pd="353K_pH7_pure_formose">353 K Pure</button>
            <button class="tog-btn" data-pd="298K_pH7_with_50mM_HCN">298 K +50 mM HCN</button>
          </div>
        </div>
        <canvas id="phaseCanvas"></canvas>
        <div class="zone-summary" id="zoneSummary"></div>
        <div class="hover-readout num" id="phaseReadout">Hover any cell to inspect; click a cell to open it live in Tab 2 ODE Simulator.</div>
      </div>
    </div>

    <h3 class="sub-h">Independent CCSD(T)/cc-pVDZ Wavefunction Cross-Checks (Gas Single-Points)</h3>
    <div class="tbl-wrap">
      <table id="ccsdtTable">
        <thead>
          <tr>
            <th>Reaction / TS</th><th>Kind</th><th>CCSD(T)/cc-pVDZ (kcal/mol)</th>
            <th>B3LYP/def2-TZVP (kcal/mol)</th><th>Residual (kcal/mol)</th><th>max T₁</th><th>Single-Ref Check</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>

    <h3 class="sub-h">Rung 3 → Rung 4 CH₂O Hydration Mask Model Sensitivity (298.15 K)</h3>
    <div class="tbl-wrap">
      <table id="hydTable">
        <thead>
          <tr>
            <th>Model</th><th>ΔG_box (55.5 M H₂O, kcal/mol)</th><th>ΔG_1M equiv (kcal/mol)</th><th>Free CH₂O %</th><th>Masked %</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section class="caveat-box">
    <h4>Scientific Honesty &amp; Open Caveats</h4>
    <ul id="caveatList"></ul>
  </section>

  <footer>
    <span>Mission Spine II · Cosmic Engine · Rung 4 Exploratory Workbench</span>
    <span class="num" id="footerStamp"></span>
  </footer>
</div>

<script id="rung4Data" type="application/json">__RUNG4_DATA_JSON__</script>
<script>
(() => {
  "use strict";
  const DATA = JSON.parse(document.getElementById("rung4Data").textContent);

  // -------------------------------------------------------------------------
  // Header KPIs & Caveats
  // -------------------------------------------------------------------------
  const H = DATA.headline;
  const kpiHtml = [
    { l: "Verified Valleys (N_imag=0)", v: `${H.s2_valleys_n_imag_0_svpd_upgraded} S2 + ${H.checkpoint_only_valleys_n_imag_0} ckpt`, s: "Gate ≥ 10 strict (Sprint #4 queued)" },
    { l: "Rung 4 TS Saddles", v: `${H.rung4_ts_saddles_n_imag_1} N_imag=1 · ${H.rung4_ts_irc_verified} IRC`, s: "Plus TS_F1 PRFO step 12 scaffold" },
    { l: "CH₂O Water Mask (298 K)", v: `${H.masked_CH2O_pct_298K_TS8.toFixed(2)}% hidden`, s: `${(H.free_CH2O_fraction_298K_TS8 * 100).toFixed(4)}% free (Rung 3 TS8)` },
    { l: "OH⁻ Diffuse Basis Trap", v: `pKa ${H.oh_basis_trap_svp_vs_tzvpd_pKa[0]} → +${H.oh_basis_trap_svp_vs_tzvpd_pKa[1]}`, s: `SVP ${H.oh_basis_trap_svp_vs_tzvpd_dE_kcal[0]} → TZVPD ${H.oh_basis_trap_svp_vs_tzvpd_dE_kcal[1]} kcal/mol` },
  ].map(k => `<div class="kpi"><div class="kpi-label">${k.l}</div><div class="kpi-val num">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`).join("");
  document.getElementById("kpiStrip").innerHTML = kpiHtml;
  document.getElementById("caveatList").innerHTML = DATA.caveats.map(c => `<li>${c}</li>`).join("");
  document.getElementById("footerStamp").textContent = `Generated ${DATA.generated_utc} · Status: ${DATA.status}`;

  // -------------------------------------------------------------------------
  // Main Tab Switching
  // -------------------------------------------------------------------------
  function activateTab(tabId) {
    document.querySelectorAll(".main-tab").forEach(b => {
      const on = b.dataset.tab === tabId;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.toggle("active", p.id === tabId));
    if (tabId === "tab1") { resizeMolCanvas(); drawMolecule(); }
    if (tabId === "tab2") { runAndDrawODE(); }
    if (tabId === "tab3") { drawBasisChart(); drawPhaseChart(); }
  }
  document.querySelectorAll(".main-tab").forEach(b => b.addEventListener("click", () => activateTab(b.dataset.tab)));

  // -------------------------------------------------------------------------
  // TAB 1: High-DPI HTML5 Canvas 3D Molecule Viewer (Drag-to-Rotate + Mode)
  // -------------------------------------------------------------------------
  const ATOM_STYLE = {
    C: { color: "#334155", hi: "#64748B", rad: 0.42, cov: 0.77 },
    O: { color: "#DC2626", hi: "#F87171", rad: 0.39, cov: 0.73 },
    N: { color: "#2563EB", hi: "#60A5FA", rad: 0.40, cov: 0.74 },
    H: { color: "#F1F5F9", hi: "#FFFFFF", rad: 0.24, cov: 0.35 },
  };

  let curMol = DATA.molecules[0];
  let rotX = -0.35, rotY = 0.55, zoom = 1.0;
  let showVibe = true, showLabels = true, showDipole = true, autoSpin = false;
  let dragging = false, lastX = 0, lastY = 0, animPhase = 0;

  const molCanvas = document.getElementById("molCanvas");
  const mctx = molCanvas.getContext("2d");

  function resizeMolCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = molCanvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      molCanvas.width = Math.round(rect.width * dpr);
      molCanvas.height = Math.round(rect.height * dpr);
      mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }

  function centerCoords(coords) {
    let cx = 0, cy = 0, cz = 0;
    for (const c of coords) { cx += c[0]; cy += c[1]; cz += c[2]; }
    const n = coords.length || 1;
    cx /= n; cy /= n; cz /= n;
    return coords.map(c => [c[0] - cx, c[1] - cy, c[2] - cz]);
  }

  function inferBonds(mol) {
    const bonds = [];
    const n = mol.symbols.length;
    const extraPairs = new Set((mol.extra_bonds || []).map(b => `${Math.min(b[0],b[1])}-${Math.max(b[0],b[1])}`));
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (extraPairs.has(`${i}-${j}`)) continue;
        const a = mol.coords[i], b = mol.coords[j];
        const dx = a[0]-b[0], dy = a[1]-b[1], dz = a[2]-b[2];
        const dist = Math.sqrt(dx*dx + dy*dy + dz*dz);
        const rsum = ATOM_STYLE[mol.symbols[i]].cov + ATOM_STYLE[mol.symbols[j]].cov;
        if (dist <= rsum * 1.24) {
          let order = 1;
          const pair = [mol.symbols[i], mol.symbols[j]].sort().join("");
          if (pair === "CN" && dist < 1.22) order = dist < 1.17 ? 3 : 2;
          else if (pair === "CO" && dist < 1.28) order = 2;
          else if (pair === "CC" && dist < 1.38) order = 2;
          bonds.push([i, j, order, false, ""]);
        }
      }
    }
    for (const eb of (mol.extra_bonds || [])) {
      bonds.push([eb[0], eb[1], 1, true, eb[2]]);
    }
    return bonds;
  }

  function rotPoint(p, rx, ry) {
    // Y then X rotation
    const cy = Math.cos(ry), sy = Math.sin(ry);
    const x1 = p[0] * cy + p[2] * sy;
    const z1 = -p[0] * sy + p[2] * cy;
    const cx = Math.cos(rx), sx = Math.sin(rx);
    const y2 = p[1] * cx - z1 * sx;
    const z2 = p[1] * sx + z1 * cx;
    return [x1, y2, z2];
  }

  function drawMolecule() {
    const w = molCanvas.getBoundingClientRect().width;
    const h = molCanvas.getBoundingClientRect().height;
    if (w <= 0 || h <= 0) return;
    mctx.clearRect(0, 0, w, h);

    // Subtle scientific radial vignette on #FAFBFD
    const bg = mctx.createRadialGradient(w*0.5, h*0.46, 20, w*0.5, h*0.5, Math.max(w, h)*0.65);
    bg.addColorStop(0, "#FFFFFF");
    bg.addColorStop(1, "#F3F6FA");
    mctx.fillStyle = bg;
    mctx.fillRect(0, 0, w, h);

    const baseCentered = centerCoords(curMol.coords);
    const amp = (showVibe && curMol.imag_mode) ? 0.38 * Math.sin(animPhase) : 0.0;
    const pts = baseCentered.map((p, i) => {
      if (amp === 0) return p;
      const v = curMol.imag_mode[i];
      return [p[0] + v[0] * amp, p[1] + v[1] * amp, p[2] + v[2] * amp];
    });

    let maxR = 1.0;
    for (const p of baseCentered) {
      const r = Math.sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
      if (r > maxR) maxR = r;
    }
    const baseScale = Math.min(w, h) * 0.34 / (maxR + 0.55) * zoom;
    const fov = 7.5;
    const cx = w * 0.5, cy = h * 0.52;

    const proj = pts.map(p => {
      const rp = rotPoint(p, rotX, rotY);
      const persp = fov / (fov - rp[2] * 0.55);
      return { x: cx + rp[0] * baseScale * persp, y: cy - rp[1] * baseScale * persp, z: rp[2], persp };
    });

    const bonds = inferBonds(curMol);
    const drawList = [];

    for (const [i, j, order, isDashed, lbl] of bonds) {
      const a = proj[i], b = proj[j];
      drawList.push({ type: "bond", z: (a.z + b.z) * 0.5 - 0.05, a, b, order, isDashed, lbl });
    }
    for (let i = 0; i < curMol.symbols.length; i++) {
      drawList.push({ type: "atom", z: proj[i].z, i, p: proj[i], el: curMol.symbols[i] });
    }

    drawList.sort((u, v) => u.z - v.z);

    for (const item of drawList) {
      if (item.type === "bond") {
        const { a, b, order, isDashed, lbl } = item;
        const dx = b.x - a.x, dy = b.y - a.y;
        const len = Math.sqrt(dx*dx + dy*dy) || 1;
        const nx = -dy / len, ny = dx / len;
        mctx.save();
        if (isDashed) {
          mctx.strokeStyle = "#D97706";
          mctx.lineWidth = 2.6;
          mctx.setLineDash([6, 5]);
          mctx.beginPath(); mctx.moveTo(a.x, a.y); mctx.lineTo(b.x, b.y); mctx.stroke();
          mctx.setLineDash([]);
          if (showLabels && lbl) {
            const mx = (a.x + b.x) * 0.5, my = (a.y + b.y) * 0.5;
            mctx.font = "600 10px system-ui, sans-serif";
            const tw = mctx.measureText(lbl).width;
            mctx.fillStyle = "rgba(255,251,235,0.92)";
            mctx.fillRect(mx - tw/2 - 3, my - 8, tw + 6, 14);
            mctx.fillStyle = "#92400E";
            mctx.textAlign = "center"; mctx.textBaseline = "middle";
            mctx.fillText(lbl, mx, my - 1);
          }
        } else {
          const offsets = order === 1 ? [0] : order === 2 ? [-3.4, 3.4] : [-5.0, 0, 5.0];
          mctx.strokeStyle = "#64748B";
          mctx.lineCap = "round";
          mctx.lineWidth = Math.max(2.5, (order === 1 ? 6.2 : 3.4) * Math.min(a.persp, b.persp));
          for (const off of offsets) {
            mctx.beginPath();
            mctx.moveTo(a.x + nx * off, a.y + ny * off);
            mctx.lineTo(b.x + nx * off, b.y + ny * off);
            mctx.stroke();
          }
        }
        mctx.restore();
      } else {
        const { i, p, el } = item;
        const st = ATOM_STYLE[el];
        const r = Math.max(6, st.rad * baseScale * p.persp);
        const grad = mctx.createRadialGradient(p.x - r * 0.34, p.y - r * 0.36, r * 0.1, p.x, p.y, r);
        grad.addColorStop(0, st.hi);
        grad.addColorStop(0.75, st.color);
        grad.addColorStop(1, el === "H" ? "#94A3B8" : "#0F172A");
        mctx.beginPath();
        mctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        mctx.fillStyle = grad;
        mctx.fill();
        mctx.strokeStyle = el === "H" ? "#64748B" : "rgba(15,23,42,0.35)";
        mctx.lineWidth = 1.0;
        mctx.stroke();

        // Highlight active H-relay participation ring
        const hFrac = (curMol.h_part && el === "H") ? (curMol.h_part[String(i)] || 0) : 0;
        if (hFrac >= 0.15) {
          mctx.beginPath();
          mctx.arc(p.x, p.y, r + 4.5, 0, Math.PI * 2);
          mctx.strokeStyle = "rgba(15,118,110,0.75)";
          mctx.lineWidth = 2;
          mctx.stroke();
        }

        if (showLabels) {
          mctx.font = `700 ${Math.max(10, Math.round(r * 0.72))}px system-ui, sans-serif`;
          mctx.textAlign = "center"; mctx.textBaseline = "middle";
          mctx.fillStyle = el === "H" ? "#1E293B" : "#FFFFFF";
          mctx.fillText(`${el}${i}`, p.x, p.y + 0.5);
        }
      }
    }

    // Dipole vector arrow (if exact COM vector exists)
    if (showDipole && curMol.dipole_vec) {
      const dv = curMol.dipole_vec;
      const dmag = Math.sqrt(dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2]) || 1;
      const arrowLen = Math.min(2.2, 0.7 + dmag * 0.11);
      const end3 = [dv[0]/dmag * arrowLen, dv[1]/dmag * arrowLen, dv[2]/dmag * arrowLen];
      const o2 = rotPoint([0,0,0], rotX, rotY);
      const e2 = rotPoint(end3, rotX, rotY);
      const sx = cx + o2[0] * baseScale, sy = cy - o2[1] * baseScale;
      const ex = cx + e2[0] * baseScale, ey = cy - e2[1] * baseScale;
      mctx.save();
      mctx.strokeStyle = "#7C3AED";
      mctx.fillStyle = "#7C3AED";
      mctx.lineWidth = 3;
      mctx.beginPath(); mctx.moveTo(sx, sy); mctx.lineTo(ex, ey); mctx.stroke();
      const ang = Math.atan2(ey - sy, ex - sx);
      mctx.beginPath();
      mctx.moveTo(ex, ey);
      mctx.lineTo(ex - 11 * Math.cos(ang - 0.42), ey - 11 * Math.sin(ang - 0.42));
      mctx.lineTo(ex - 11 * Math.cos(ang + 0.42), ey - 11 * Math.sin(ang + 0.42));
      mctx.closePath(); mctx.fill();
      mctx.font = "700 11px system-ui, sans-serif";
      mctx.fillText(`μ = ${curMol.dipole_D.toFixed(2)} D`, ex + 8, ey - 8);
      mctx.restore();
    }
  }

  function renderSpecPanel(mol) {
    const toneCls = { amber: "tone-amber", teal: "tone-teal", warn: "tone-warn", slate: "tone-slate" }[mol.status_tone] || "tone-slate";
    const items = [
      ["Formula / Charge", `${mol.formula} (${mol.charge >= 0 ? "+" : ""}${mol.charge}, ${mol.electrons} e⁻)`],
      ["Basis / Solvent", mol.basis],
      ["N_imag / ν_imag", mol.n_imag === null ? "Exact Hess pending" : `${mol.n_imag}${mol.imag_freq_cm1 ? ` (${mol.imag_freq_cm1} cm⁻¹)` : ""}`],
      ["Dipole μ_COM", mol.dipole_D !== null ? `${mol.dipole_D.toFixed(3)} D` : "pending SP"],
      ["E_opt (Ha)", mol.E_svp_ha !== null ? mol.E_svp_ha.toFixed(6) : "—"],
      ["E_TZVP/D (Ha)", mol.E_tzvp_ha !== null ? mol.E_tzvp_ha.toFixed(6) : "pending SP"],
    ];
    if (mol.stats) {
      if (mol.stats.max_force_eV_A !== undefined) items.push(["Max Force", `${mol.stats.max_force_eV_A} eV/Å`]);
      if (mol.stats.min_real_freq_cm1 !== undefined) items.push(["Lowest Real Freq", `${mol.stats.min_real_freq_cm1} cm⁻¹`]);
      if (mol.stats.dE_pcm_tzvp_sep !== undefined) items.push(["ΔE‡ PCM TZVP (sep)", `${mol.stats.dE_pcm_tzvp_sep} kcal/mol`]);
      if (mol.stats.T1_cc_pVDZ !== undefined) items.push(["CCSD(T) T₁", `${mol.stats.T1_cc_pVDZ} (>0.02 disclosed)`]);
      if (mol.stats.dG_dag_55p5M_298K !== undefined) items.push(["ΔG‡ 55.5 M (298 K)", `${mol.stats.dG_dag_55p5M_298K} kcal/mol`]);
      if (mol.stats.t_half_55p5M !== undefined) items.push(["t½ Wigner (55.5 M)", mol.stats.t_half_55p5M]);
      if (mol.stats.irc_plus_drop_kcal !== undefined) items.push(["Partial IRC (+)", `${mol.stats.irc_plus_drop_kcal} kcal/mol`]);
      if (mol.stats.bofill_neg_modes !== undefined) items.push(["Bofill Neg. Modes", `${mol.stats.bofill_neg_modes} (approx)`]);
    }
    let hHtml = "";
    if (mol.h_part) {
      const rows = Object.entries(mol.h_part)
        .sort((a, b) => b[1] - a[1])
        .map(([idx, val]) => `<div class="bar-row num"><span>H${idx}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, val*100).toFixed(1)}%"></div></div><span>${(val*100).toFixed(1)}%</span></div>`).join("");
      hHtml = `<div style="margin-top:10px;font-size:0.74rem;font-weight:700;color:var(--ink-2);">H Mass-Weighted Imaginary-Mode Share</div><div class="bar-list">${rows}</div>`;
    }
    document.getElementById("specPanel").innerHTML = `
      <div class="spec-head"><h2>${mol.short_name}</h2><span class="tone-badge ${toneCls}">${mol.badge}</span></div>
      <div style="font-size:0.78rem;color:var(--muted);">${mol.equation}</div>
      <div class="spec-dl">${items.map(([k, v]) => `<div class="spec-item"><span class="spec-k">${k}</span><span class="spec-v num">${v}</span></div>`).join("")}</div>
      ${hHtml}
      <div class="spec-note">${mol.notes}</div>
    `;
  }

  function selectMolecule(id) {
    const found = DATA.molecules.find(m => m.id === id);
    if (!found) return;
    curMol = found;
    document.querySelectorAll(".mol-pill").forEach(b => b.classList.toggle("active", b.dataset.id === id));
    document.getElementById("molHudEq").textContent = curMol.equation;
    document.getElementById("molHudMeta").textContent = `${curMol.formula} · ${curMol.basis} · ${curMol.imag_mode ? "Exact PySCF imag_mode_cart available" : curMol.kind === "scaffold" ? "Exact Hessian pending (oscillation off)" : "Stationary valley (N_imag = 0)"}`;
    const bm = document.getElementById("btnMode");
    bm.disabled = !curMol.imag_mode;
    bm.textContent = curMol.imag_mode ? (showVibe ? "Vibrate: ON" : "Vibrate: OFF") : "No Mode";
    bm.classList.toggle("on", Boolean(curMol.imag_mode && showVibe));
    const bd = document.getElementById("btnDipole");
    bd.disabled = !curMol.dipole_vec;
    bd.classList.toggle("on", Boolean(curMol.dipole_vec && showDipole));
    renderSpecPanel(curMol);
    drawMolecule();
  }

  // Build selector pills grouped by TS/scaffold vs valleys
  const tsList = DATA.molecules.filter(m => m.kind === "ts" || m.kind === "scaffold");
  const valList = DATA.molecules.filter(m => m.kind === "valley");
  const pillHtml = m => `<button class="mol-pill ${m.status_tone === "warn" ? "warn-pill" : ""}" data-id="${m.id}"><strong>${m.short_name}</strong><span class="mp-sub">${m.badge}</span></button>`;
  document.getElementById("molGroups").innerHTML = `
    <div class="mol-group-row"><span class="group-tag">TS &amp; Scaffolds</span>${tsList.map(pillHtml).join("")}</div>
    <div class="mol-group-row"><span class="group-tag">Valleys (N=0)</span>${valList.map(pillHtml).join("")}</div>
  `;
  document.querySelectorAll(".mol-pill").forEach(b => b.addEventListener("click", () => selectMolecule(b.dataset.id)));

  // Populate summary table
  document.querySelector("#molTable tbody").innerHTML = DATA.molecules.map(m => `
    <tr>
      <td><strong>${m.short_name}</strong></td>
      <td class="num">${m.formula}</td>
      <td class="num">${m.charge >= 0 ? "+" : ""}${m.charge}</td>
      <td>${m.basis}</td>
      <td class="num">${m.n_imag === null ? "pending" : `${m.n_imag}${m.imag_freq_cm1 ? ` / ${m.imag_freq_cm1} cm⁻¹` : ""}`}</td>
      <td class="num">${m.dipole_D !== null ? m.dipole_D.toFixed(3) : "—"}</td>
      <td class="num">${m.E_tzvp_ha !== null ? m.E_tzvp_ha.toFixed(6) : "pending"}</td>
      <td>${m.badge}</td>
    </tr>
  `).join("");

  // Canvas pointer controls
  molCanvas.addEventListener("pointerdown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; molCanvas.setPointerCapture(e.pointerId); });
  molCanvas.addEventListener("pointermove", e => {
    if (!dragging) return;
    rotY += (e.clientX - lastX) * 0.011;
    rotX = Math.max(-1.45, Math.min(1.45, rotX + (e.clientY - lastY) * 0.011));
    lastX = e.clientX; lastY = e.clientY;
    drawMolecule();
  });
  molCanvas.addEventListener("pointerup", () => { dragging = false; });
  molCanvas.addEventListener("pointercancel", () => { dragging = false; });
  molCanvas.addEventListener("wheel", e => {
    e.preventDefault();
    zoom = Math.max(0.55, Math.min(2.3, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
    drawMolecule();
  }, { passive: false });

  document.getElementById("btnMode").addEventListener("click", () => { showVibe = !showVibe; selectMolecule(curMol.id); });
  document.getElementById("btnLabels").addEventListener("click", e => { showLabels = !showLabels; e.target.classList.toggle("on", showLabels); drawMolecule(); });
  document.getElementById("btnDipole").addEventListener("click", e => { showDipole = !showDipole; e.target.classList.toggle("on", showDipole); drawMolecule(); });
  document.getElementById("btnSpin").addEventListener("click", e => { autoSpin = !autoSpin; e.target.classList.toggle("on", autoSpin); });
  document.getElementById("btnReset").addEventListener("click", () => { rotX = -0.35; rotY = 0.55; zoom = 1.0; drawMolecule(); });

  // Animation loop (lightweight: only runs when Tab 1 visible & vibrating or spinning)
  let lastTs = 0;
  function tick(ts) {
    const dt = Math.min(0.05, (ts - lastTs) / 1000 || 0.016);
    lastTs = ts;
    if (document.getElementById("tab1").classList.contains("active")) {
      let dirty = false;
      if (autoSpin && !dragging) { rotY += dt * 0.55; dirty = true; }
      if (showVibe && curMol.imag_mode) { animPhase += dt * 4.2; dirty = true; }
      if (dirty) drawMolecule();
    }
    requestAnimationFrame(tick);
  }
  resizeMolCanvas();
  selectMolecule(DATA.molecules[0].id);
  requestAnimationFrame(tick);

  // -------------------------------------------------------------------------
  // TAB 2: Exact 15-Species Atom-Conserving Mass-Action ODE in Pure JS
  // Matches src/rung4_replication_kinetics.py verbatim (CODATA 2018 + ROS2)
  // -------------------------------------------------------------------------
  const KB_J = 1.380649e-23, H_JS = 6.62607015e-34, NA = 6.02214076e23;
  const R_KCAL = (KB_J * NA) / (4.184 * 1000.0);
  const C_LIGHT_CM_S = 2.99792458e10;
  const WATER_M = DATA.ode_params.water_M;
  const ODE_P = DATA.ode_params;
  const ELEM_NAMES = ["C", "H", "O", "N"];
  // 4 x 15 element matrix matching src/rung4_replication_kinetics.py
  const ELEM_MAT = [
    [1, 1, 0, 2, 2, 3, 4, 1, 1, 1, 2, 1, 1, 3, 5], // C
    [2, 4, 2, 4, 4, 6, 8, 1, 3, 3, 3, 2, 4, 4,10], // H
    [1, 2, 1, 2, 2, 3, 4, 0, 1, 1, 1, 2, 1, 2, 5], // O
    [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], // N
  ];

  function kDiff(T) { return 7.0e9 * (T / 298.15); }
  function kappaWigner(T, imagCm1) {
    const u = (H_JS * C_LIGHT_CM_S * Math.abs(imagCm1)) / (KB_J * T);
    return 1.0 + (u * u) / 24.0;
  }
  function kEyring(dg, T, kappa = 1.0) {
    const ex = Math.min(Math.max(-dg / (R_KCAL * T), -700.0), 50.0);
    return kappa * (KB_J * T / H_JS) * Math.exp(ex);
  }
  function keq1M(dg, T) {
    const ex = Math.min(Math.max(-dg / (R_KCAL * T), -700.0), 700.0);
    return Math.exp(ex);
  }
  function diffCap(kAct, kd, order) {
    if (order < 2 || kAct <= 0) return kAct;
    return 1.0 / (1.0 / kAct + 1.0 / kd);
  }
  function interpT(v298, v353, T) {
    return v298 + ((T - 298.15) / (353.15 - 298.15)) * (v353 - v298);
  }

  function buildRates(tempK, dgFormose, dgTar, maskOn) {
    const kd = kDiff(tempK);
    const rtLnW = R_KCAL * tempK * Math.log(WATER_M);
    const kapR1 = Math.abs(tempK - 298.15) < 1e-6 ? ODE_P.ts8.kappa_eckart_298K : kappaWigner(tempK, ODE_P.ts8.imag_freq_cm1);
    const k1R1Pseudo = kEyring(ODE_P.ts8.dG_dag_cluster_298K, tempK, kapR1);
    const dgRxn = {
      R1: ODE_P.ts8.dG_rxn_cluster_298K + rtLnW,
      R2: ODE_P.exploratory_dg_rxn_1m.R2_enol,
      R3: ODE_P.exploratory_dg_rxn_1m.R3_aldol1,
      R4: ODE_P.exploratory_dg_rxn_1m.R4_aldol2,
      R5: ODE_P.exploratory_dg_rxn_1m.R5_retro,
      R6: interpT(ODE_P.verified_valleys_dg_1m.R6_R08_w1.dG_298, ODE_P.verified_valleys_dg_1m.R6_R08_w1.dG_353, tempK),
      R7: ODE_P.exploratory_dg_rxn_1m.R7_R08_taut,
      R8: ODE_P.exploratory_dg_rxn_1m.R8_R11_strecker,
      R9: interpT(ODE_P.verified_valleys_dg_1m.R9_cannizzaro.dG_298, ODE_P.verified_valleys_dg_1m.R9_cannizzaro.dG_353, tempK),
      R10: ODE_P.exploratory_dg_rxn_1m.R10_mgx_tar,
      R11: ODE_P.exploratory_dg_rxn_1m.R11_c5_tar,
    };
    const dgDag = {
      R2: dgFormose,
      R3: Math.max(10.0, dgFormose - 4.0),
      R4: Math.max(10.0, dgFormose - 4.0),
      R5: dgFormose,
      R6: dgTar + 4.0,
      R7: dgTar + 2.0,
      R8: Math.max(12.0, dgTar - 4.0),
      R9: dgTar,
      R10: dgTar,
      R11: dgTar,
    };
    const orders = [2, 1, 2, 2, 1, 2, 1, 2, 3, 1, 2];
    const ids = ["R1","R2","R3","R4","R5","R6","R7","R8","R9","R10","R11"];
    const kf = new Float64Array(11), kr = new Float64Array(11), keq = new Float64Array(11);
    for (let j = 0; j < 11; j++) {
      const id = ids[j];
      keq[j] = keq1M(dgRxn[id], tempK);
      let k;
      if (id === "R1") {
        if (!maskOn) { kf[0] = 0; kr[0] = 0; continue; }
        k = diffCap(k1R1Pseudo / WATER_M, kd, 2);
      } else if (id === "R6") {
        k = diffCap(kEyring(dgDag.R6, tempK) / WATER_M, kd, 2);
      } else if (id === "R9") {
        k = diffCap(kEyring(dgDag.R9, tempK) / WATER_M, kd, 3);
      } else {
        k = diffCap(kEyring(dgDag[id], tempK), kd, orders[j]);
      }
      kf[j] = k;
      kr[j] = keq[j] > 0 ? k / keq[j] : 0;
    }
    const freeFrac = maskOn ? 1.0 / (1.0 + keq[0] * WATER_M) : 1.0;
    return { kf, kr, freeFrac };
  }

  function evalRHS(y, kf, kr, D, yf, out) {
    const y0 = y[0]>0?y[0]:0, y1 = y[1]>0?y[1]:0, y2 = y[2]>0?y[2]:0, y3 = y[3]>0?y[3]:0, y4 = y[4]>0?y[4]:0;
    const y5 = y[5]>0?y[5]:0, y6 = y[6]>0?y[6]:0, y7 = y[7]>0?y[7]:0, y8 = y[8]>0?y[8]:0, y9 = y[9]>0?y[9]:0;
    const y10 = y[10]>0?y[10]:0, y11 = y[11]>0?y[11]:0, y12 = y[12]>0?y[12]:0, y13 = y[13]>0?y[13]:0, y14 = y[14]>0?y[14]:0;
    const v0 = kf[0]*y0*y2 - kr[0]*y1;
    const v1 = kf[1]*y3 - kr[1]*y4;
    const v2 = kf[2]*y4*y0 - kr[2]*y5;
    const v3 = kf[3]*y5*y0 - kr[3]*y6;
    const v4 = kf[4]*y6 - kr[4]*y3*y3;
    const v5 = kf[5]*y7*y2 - kr[5]*y8;
    const v6 = kf[6]*y8 - kr[6]*y9;
    const v7 = kf[7]*y0*y7 - kr[7]*y10;
    const v8 = kf[8]*y0*y0*y2 - kr[8]*y11*y12;
    const v9 = kf[9]*y5 - kr[9]*y13*y2;
    const v10 = kf[10]*y6*y0 - kr[10]*y14;
    out[0] = -v0 - v2 - v3 - v7 - 2*v8 - v10;
    out[1] = v0;
    out[2] = -v0 - v5 - v8 + v9;
    out[3] = -v1 + 2*v4;
    out[4] = v1 - v2;
    out[5] = v2 - v3 - v9;
    out[6] = v3 - v4 - v10;
    out[7] = -v5 - v7;
    out[8] = v5 - v6;
    out[9] = v6;
    out[10] = v7;
    out[11] = v8;
    out[12] = v8;
    out[13] = v9;
    out[14] = v10;
    if (D > 0) for (let i = 0; i < 15; i++) out[i] += D * (yf[i] - y[i]);
  }

  function evalJac(y, kf, kr, D, J) {
    J.fill(0);
    const y0 = y[0]>0?y[0]:0, y2 = y[2]>0?y[2]:0, y3 = y[3]>0?y[3]:0, y4 = y[4]>0?y[4]:0;
    const y5 = y[5]>0?y[5]:0, y6 = y[6]>0?y[6]:0, y7 = y[7]>0?y[7]:0, y11 = y[11]>0?y[11]:0, y12 = y[12]>0?y[12]:0, y13 = y[13]>0?y[13]:0;
    const add = (r, c, v) => { J[r*15 + c] += v; };
    let a, b, c, d;
    a = y[0]>0?kf[0]*y2:0; b = y[2]>0?kf[0]*y0:0; c = y[1]>0?-kr[0]:0;
    add(0,0,-a); add(1,0,a); add(2,0,-a); add(0,2,-b); add(1,2,b); add(2,2,-b); add(0,1,-c); add(1,1,c); add(2,1,-c);
    a = y[3]>0?kf[1]:0; c = y[4]>0?-kr[1]:0;
    add(3,3,-a); add(4,3,a); add(3,4,-c); add(4,4,c);
    a = y[4]>0?kf[2]*y0:0; b = y[0]>0?kf[2]*y4:0; c = y[5]>0?-kr[2]:0;
    add(0,4,-a); add(4,4,-a); add(5,4,a); add(0,0,-b); add(4,0,-b); add(5,0,b); add(0,5,-c); add(4,5,-c); add(5,5,c);
    a = y[5]>0?kf[3]*y0:0; b = y[0]>0?kf[3]*y5:0; c = y[6]>0?-kr[3]:0;
    add(0,5,-a); add(5,5,-a); add(6,5,a); add(0,0,-b); add(5,0,-b); add(6,0,b); add(0,6,-c); add(5,6,-c); add(6,6,c);
    a = y[6]>0?kf[4]:0; c = y[3]>0?-2*kr[4]*y3:0;
    add(6,6,-a); add(3,6,2*a); add(6,3,-c); add(3,3,2*c);
    a = y[7]>0?kf[5]*y2:0; b = y[2]>0?kf[5]*y7:0; c = y[8]>0?-kr[5]:0;
    add(7,7,-a); add(2,7,-a); add(8,7,a); add(7,2,-b); add(2,2,-b); add(8,2,b); add(7,8,-c); add(2,8,-c); add(8,8,c);
    a = y[8]>0?kf[6]:0; c = y[9]>0?-kr[6]:0;
    add(8,8,-a); add(9,8,a); add(8,9,-c); add(9,9,c);
    a = y[7]>0?kf[7]*y0:0; b = y[0]>0?kf[7]*y7:0; c = y[10]>0?-kr[7]:0;
    add(0,0,-a); add(7,0,-a); add(10,0,a); add(0,7,-b); add(7,7,-b); add(10,7,b); add(0,10,-c); add(7,10,-c); add(10,10,c);
    a = y[0]>0?2*kf[8]*y0*y2:0; b = y[2]>0?kf[8]*y0*y0:0; c = y[11]>0?-kr[8]*y12:0; d = y[12]>0?-kr[8]*y11:0;
    add(0,0,-2*a); add(2,0,-a); add(11,0,a); add(12,0,a);
    add(0,2,-2*b); add(2,2,-b); add(11,2,b); add(12,2,b);
    add(0,11,-2*c); add(2,11,-c); add(11,11,c); add(12,11,c);
    add(0,12,-2*d); add(2,12,-d); add(11,12,d); add(12,12,d);
    a = y[5]>0?kf[9]:0; c = y[13]>0?-kr[9]*y2:0; d = y[2]>0?-kr[9]*y13:0;
    add(5,5,-a); add(13,5,a); add(2,5,a); add(5,13,-c); add(13,13,c); add(2,13,c); add(5,2,-d); add(13,2,d); add(2,2,d);
    a = y[6]>0?kf[10]*y0:0; b = y[0]>0?kf[10]*y6:0; c = y[14]>0?-kr[10]:0;
    add(6,6,-a); add(0,6,-a); add(14,6,a); add(6,0,-b); add(0,0,-b); add(14,0,b); add(6,14,-c); add(0,14,-c); add(14,14,c);
    if (D > 0) for (let i = 0; i < 15; i++) add(i, i, -D);
  }

  function luDecomp(A, piv) {
    for (let i = 0; i < 15; i++) piv[i] = i;
    for (let k = 0; k < 15; k++) {
      let mx = Math.abs(A[k*15+k]), mi = k;
      for (let i = k+1; i < 15; i++) {
        const av = Math.abs(A[i*15+k]);
        if (av > mx) { mx = av; mi = i; }
      }
      if (mx === 0) return false;
      if (mi !== k) {
        const tmpP = piv[k]; piv[k] = piv[mi]; piv[mi] = tmpP;
        for (let j = 0; j < 15; j++) { const t = A[k*15+j]; A[k*15+j] = A[mi*15+j]; A[mi*15+j] = t; }
      }
      const d = A[k*15+k];
      for (let i = k+1; i < 15; i++) {
        const f = A[i*15+k] / d;
        A[i*15+k] = f;
        for (let j = k+1; j < 15; j++) A[i*15+j] -= f * A[k*15+j];
      }
    }
    return true;
  }

  function luSolve(A, piv, b, x) {
    for (let i = 0; i < 15; i++) {
      let s = b[piv[i]];
      for (let j = 0; j < i; j++) s -= A[i*15+j] * x[j];
      x[i] = s;
    }
    for (let i = 14; i >= 0; i--) {
      let s = x[i];
      for (let j = i+1; j < 15; j++) s -= A[i*15+j] * x[j];
      x[i] = s / A[i*15+i];
    }
  }

  // Adaptive L-stable ROS2 (linearly-implicit 2-stage Rosenbrock; exact [C,H,O,N] conservation!)
  function simulateODE(params) {
    const { tempK, dgFormose, dgTar, maskOn, ch2o0 = 0.1, c20 = 1e-4, hcn0 = 0.0, D = 0.0, tEnd = 1e6 } = params;
    const { kf, kr, freeFrac } = buildRates(tempK, dgFormose, dgTar, maskOn);
    const y = new Float64Array(15);
    y[2] = WATER_M; y[3] = c20; y[7] = hcn0;
    if (maskOn) {
      y[0] = ch2o0 * freeFrac;
      y[1] = ch2o0 * (1.0 - freeFrac);
      y[2] = WATER_M - y[1];
    } else {
      y[0] = ch2o0;
    }
    const y0 = new Float64Array(y);
    const yf = new Float64Array(15);
    if (D > 0) { yf[0] = y[0]; yf[1] = y[1]; yf[2] = y[2]; yf[7] = hcn0; }

    const e0 = [0,0,0,0], ef = [0,0,0,0];
    for (let e = 0; e < 4; e++) {
      for (let i = 0; i < 15; i++) { e0[e] += ELEM_MAT[e][i]*y0[i]; ef[e] += ELEM_MAT[e][i]*yf[i]; }
    }

    const gamma = 1.0 - 1.0 / Math.SQRT2;
    const J = new Float64Array(225), M = new Float64Array(225);
    const piv = new Int32Array(15);
    const f0 = new Float64Array(15), f1 = new Float64Array(15);
    const rhs = new Float64Array(15), k1 = new Float64Array(15), k2 = new Float64Array(15), yTmp = new Float64Array(15), yNew = new Float64Array(15);

    const nOut = 110;
    const tEval = [0.0];
    for (let i = 0; i < nOut - 1; i++) tEval.push(1e-3 * Math.pow(tEnd / 1e-3, i / (nOut - 2)));

    const traj = [];
    const maxDrifts = [0, 0, 0, 0];
    let gPeak = 0.0, c2Max = c20, tDouble = null;

    function record(t, state) {
      const c2 = Math.max(0, state[3] + state[4]);
      const pPool = Math.max(0, state[3] + state[4] + state[5] + 2*state[6]);
      const food = Math.max(0, state[0] + state[1]);
      const cann = Math.max(0, state[11]); // stoichiometric 1:1 with CH3OH
      const tar = Math.max(0, state[13] + state[14]);
      const hcnDrain = Math.max(0, state[8] + state[9] + state[10]);
      // Exact Python G_inst = r_birth / r_loss (C4->2C2 retro-aldol vs MGX + 2*C5 + washout)
      const v4 = Math.max(0, kf[4]*Math.max(0,state[6]) - kr[4]*Math.max(0,state[3])*Math.max(0,state[3]));
      const v9 = Math.max(0, kf[9]*Math.max(0,state[5]) - kr[9]*Math.max(0,state[13])*Math.max(0,state[2]));
      const v10 = Math.max(0, kf[10]*Math.max(0,state[6])*Math.max(0,state[0]) - kr[10]*Math.max(0,state[14]));
      const rBirth = v4;
      const rLoss = v9 + 2.0 * v10 + D * pPool;
      if (rBirth > (c20 / tEnd) * 1e-3) {
        const g = rLoss > 1e-30 ? rBirth / rLoss : 1e12;
        if (g > gPeak && isFinite(g)) gPeak = Math.min(g, 1e12);
      }
      if (c2 > c2Max) c2Max = c2;
      if (tDouble === null && c2 >= 2.0 * c20) tDouble = t;

      for (let e = 0; e < 4; e++) {
        let sum = 0;
        for (let i = 0; i < 15; i++) sum += ELEM_MAT[e][i] * state[i];
        const exact = D > 0 ? ef[e] + (e0[e] - ef[e]) * Math.exp(-D * t) : e0[e];
        const dr = Math.abs(sum - exact);
        if (dr > maxDrifts[e]) maxDrifts[e] = dr;
      }
      traj.push({ t, c2, pPool, food, cann, tar, hcnDrain, state: Array.from(state) });
    }

    let t = 0.0, h = 1e-4;
    record(0.0, y);
    let evalIdx = 1, steps = 0;
    const rtol = D > 0 ? 1e-6 : 1e-4, atol = 1e-12;

    while (t < tEnd && steps < 25000) {
      steps++;
      const tTarget = tEval[evalIdx];
      let hStep = Math.min(h, tTarget - t);
      if (hStep <= 0) { evalIdx++; continue; }

      evalRHS(y, kf, kr, D, yf, f0);
      evalJac(y, kf, kr, D, J);
      for (let i = 0; i < 225; i++) M[i] = -gamma * hStep * J[i];
      for (let i = 0; i < 15; i++) M[i*15 + i] += 1.0;
      if (!luDecomp(M, piv)) { h *= 0.25; continue; }

      luSolve(M, piv, f0, k1);
      for (let i = 0; i < 15; i++) yTmp[i] = y[i] + hStep * k1[i];
      evalRHS(yTmp, kf, kr, D, yf, f1);
      for (let i = 0; i < 15; i++) rhs[i] = f1[i] - 2.0 * k1[i];
      luSolve(M, piv, rhs, k2);

      let errNorm = 0.0, negBad = false;
      for (let i = 0; i < 15; i++) {
        yNew[i] = y[i] + 1.5 * hStep * k1[i] + 0.5 * hStep * k2[i];
        if (yNew[i] < -1e-12) negBad = true;
        const sc = atol + rtol * Math.max(Math.abs(y[i]), Math.abs(yNew[i]));
        const e = Math.abs(0.5 * hStep * (k1[i] + k2[i])) / sc;
        if (e > errNorm) errNorm = e;
      }

      if ((errNorm <= 1.0 && !negBad) || hStep <= 1e-11) {
        t += hStep;
        y.set(yNew);
        if (Math.abs(t - tTarget) <= 1e-12 * Math.max(1, tTarget)) {
          t = tTarget;
          record(t, y);
          evalIdx++;
          if (evalIdx >= tEval.length) break;
        }
        const fac = errNorm > 0 ? Math.min(5.0, Math.max(0.5, 0.9 / Math.sqrt(errNorm))) : 4.0;
        h = Math.max(1e-10, hStep * fac);
      } else {
        h = Math.max(1e-11, hStep * (negBad ? 0.35 : Math.max(0.2, 0.85 / Math.sqrt(Math.max(errNorm, 1e-6)))));
      }
    }

    const last = traj[traj.length - 1];
    const doublings = c2Max > c20 ? Math.log2(c2Max / c20) : 0.0;
    const foodConsumed = Math.max(0, Math.min(1, 1.0 - last.food / ch2o0));
    let regime = "washout_zone";
    if (D > 0) {
      const lifeOk = (last.pPool >= 1.5 * c20) && (doublings >= 1.0 || gPeak >= 0.99);
      regime = lifeOk ? "life_zone" : "washout_zone";
    } else if (gPeak > 1.0 && doublings >= 1.0) {
      regime = "life_zone";
    } else if (foodConsumed < 0.05 && doublings < 1.0) {
      regime = "washout_zone";
    } else {
      regime = "tar_death_zone";
    }

    // Final carbon fate fractions
    const sF = last.state;
    const cTot = 0.1 + 2*c20 + hcn0; // total initial carbon
    const fFood = Math.max(0, sF[0] + sF[1]) / cTot;
    const fRep = Math.max(0, 2*sF[3] + 2*sF[4] + 3*sF[5] + 4*sF[6]) / cTot;
    const fCann = Math.max(0, sF[11] + sF[12]) / cTot;
    const fMgx = Math.max(0, 3*sF[13]) / cTot;
    const fC5 = Math.max(0, 5*sF[14]) / cTot;
    const fHcn = Math.max(0, sF[7] + sF[8] + sF[9] + 2*sF[10]) / cTot;

    return {
      traj, freeFrac, gPeak, doublings, tDouble, regime, maxDrifts,
      carbon: { fFood, fRep, fCann, fMgx, fC5, fHcn },
      cTot, steps,
    };
  }

  let odeState = { tempK: 298.15, maskOn: true, dgFormose: 18.0, dgTar: 26.0, hcnMm: 5, dilSlider: 0, compareMask: true };
  let lastOdeRes = null, lastGhostRes = null;

  function dilFromSlider(v) { return v <= 0.01 ? 0.0 : Math.pow(10, -8 + (v / 7.0) * 7.0); }
  function fmtTime(s) {
    if (s === null || !isFinite(s)) return "never";
    if (s < 1) return `${(s*1000).toFixed(1)} ms`;
    if (s < 120) return `${s.toFixed(1)} s`;
    if (s < 7200) return `${(s/60).toFixed(1)} min`;
    if (s < 172800) return `${(s/3600).toFixed(1)} hr`;
    return `${(s/86400).toFixed(1)} d`;
  }
  function fmtG(g) {
    if (g >= 1e4) return g.toExponential(1);
    if (g >= 10) return g.toFixed(0);
    return g.toFixed(2);
  }

  const odeCanvas = document.getElementById("odeCanvas");
  const octx = odeCanvas.getContext("2d");

  function drawODEPlot(res, ghost, hoverX = null) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = odeCanvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    odeCanvas.width = Math.round(rect.width * dpr);
    odeCanvas.height = Math.round(rect.height * dpr);
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const w = rect.width, h = rect.height;
    const pl = 52, pr = 16, pt = 14, pb = 34;
    const pw = w - pl - pr, ph = h - pt - pb;

    octx.clearRect(0, 0, w, h);
    octx.fillStyle = "#FFFFFF";
    octx.fillRect(0, 0, w, h);

    const xMin = -3, xMax = 6; // log10(t_s) from 1e-3 to 1e6
    const yMax = Math.max(0.105, Math.ceil((0.105 + odeState.hcnMm * 0.001) * 20) / 20);
    const tx = t => pl + ((Math.log10(Math.max(t, 1e-3)) - xMin) / (xMax - xMin)) * pw;
    const ty = c => pt + ph - (Math.min(Math.max(c, 0), yMax) / yMax) * ph;

    // Grid
    octx.strokeStyle = "#F1F5F9"; octx.lineWidth = 1;
    for (let lx = -3; lx <= 6; lx++) {
      const gx = pl + ((lx - xMin) / (xMax - xMin)) * pw;
      octx.beginPath(); octx.moveTo(gx, pt); octx.lineTo(gx, pt + ph); octx.stroke();
      octx.fillStyle = "#6B7280"; octx.font = "11px system-ui, sans-serif"; octx.textAlign = "center";
      const lbl = lx === -3 ? "1 ms" : lx === 0 ? "1 s" : lx === 3 ? "10³ s" : lx === 6 ? "10⁶ s" : `10^${lx}`;
      octx.fillText(lbl, gx, h - 12);
    }
    for (let k = 0; k <= 4; k++) {
      const v = (yMax * k) / 4;
      const gy = ty(v);
      octx.beginPath(); octx.moveTo(pl, gy); octx.lineTo(pl + pw, gy); octx.stroke();
      octx.fillStyle = "#6B7280"; octx.textAlign = "right"; octx.textBaseline = "middle";
      octx.fillText(`${(v*1000).toFixed(0)}`, pl - 7, gy);
    }
    octx.fillStyle = "#475569"; octx.font = "600 11px system-ui, sans-serif";
    octx.save(); octx.translate(14, pt + ph/2); octx.rotate(-Math.PI/2); octx.textAlign = "center";
    octx.fillText("Concentration (mM)", 0, 0); octx.restore();

    function drawLine(arr, key, color, lw, dash = []) {
      octx.save();
      octx.strokeStyle = color; octx.lineWidth = lw; octx.setLineDash(dash);
      octx.beginPath();
      let started = false;
      for (const ptObj of arr) {
        if (ptObj.t < 1e-3) continue;
        const x = tx(ptObj.t), y = ty(ptObj[key]);
        if (!started) { octx.moveTo(x, y); started = true; } else octx.lineTo(x, y);
      }
      octx.stroke();
      octx.restore();
    }

    if (ghost) {
      drawLine(ghost.traj, "c2", "rgba(15,118,110,0.45)", 1.9, [5, 5]);
      drawLine(ghost.traj, "cann", "rgba(220,38,38,0.35)", 1.6, [5, 5]);
    }
    drawLine(res.traj, "food", "#2563EB", 2.0);
    drawLine(res.traj, "hcnDrain", "#6D28D9", 1.8);
    drawLine(res.traj, "tar", "#B45309", 2.0);
    drawLine(res.traj, "cann", "#DC2626", 2.2);
    drawLine(res.traj, "pPool", "#059669", 1.7, [2, 3]);
    drawLine(res.traj, "c2", "#0F766E", 2.8);

    // Axis border
    octx.strokeStyle = "#CBD5E1"; octx.lineWidth = 1;
    octx.strokeRect(pl, pt, pw, ph);

    if (hoverX !== null && hoverX >= pl && hoverX <= pl + pw) {
      const logT = xMin + ((hoverX - pl) / pw) * (xMax - xMin);
      const targetT = Math.pow(10, logT);
      let best = res.traj[0], bd = Infinity;
      for (const ptObj of res.traj) {
        if (ptObj.t <= 0) continue;
        const d = Math.abs(Math.log10(ptObj.t) - logT);
        if (d < bd) { bd = d; best = ptObj; }
      }
      octx.strokeStyle = "rgba(17,24,39,0.28)"; octx.lineWidth = 1; octx.setLineDash([3, 3]);
      octx.beginPath(); octx.moveTo(hoverX, pt); octx.lineTo(hoverX, pt + ph); octx.stroke();
      octx.setLineDash([]);
      document.getElementById("odeReadout").textContent =
        `t = ${fmtTime(best.t)}  ·  C2 = ${(best.c2*1000).toFixed(2)} mM  ·  Food = ${(best.food*1000).toFixed(2)} mM  ·  Cann = ${(best.cann*1000).toFixed(2)} mM  ·  MGX+C5 = ${(best.tar*1000).toFixed(2)} mM  ·  HCN drains = ${(best.hcnDrain*1000).toFixed(2)} mM`;
    }
  }

  function runAndDrawODE() {
    const D = dilFromSlider(odeState.dilSlider);
    document.getElementById("lblTemp").textContent = `${(odeState.tempK - 273.15).toFixed(1)} °C (${odeState.tempK.toFixed(2)} K)`;
    document.getElementById("lblMask").textContent = odeState.maskOn ? "ON" : "OFF";
    document.getElementById("lblFormose").textContent = `${odeState.dgFormose.toFixed(1)} kcal/mol`;
    document.getElementById("lblTar").textContent = `${odeState.dgTar.toFixed(1)} kcal/mol`;
    document.getElementById("lblHcn").textContent = `${odeState.hcnMm} mM`;
    document.getElementById("lblDil").textContent = D === 0 ? "0 (Batch)" : `${D.toExponential(1)} s⁻¹`;
    document.getElementById("btnT298").classList.toggle("active", Math.abs(odeState.tempK - 298.15) < 0.6);
    document.getElementById("btnT353").classList.toggle("active", Math.abs(odeState.tempK - 353.15) < 0.6);
    document.getElementById("btnMaskOn").classList.toggle("active", odeState.maskOn);
    document.getElementById("btnMaskOff").classList.toggle("active", !odeState.maskOn);

    const hcn0 = odeState.hcnMm * 0.001;
    lastOdeRes = simulateODE({ tempK: odeState.tempK, dgFormose: odeState.dgFormose, dgTar: odeState.dgTar, maskOn: odeState.maskOn, hcn0, D });
    lastGhostRes = odeState.compareMask
      ? simulateODE({ tempK: odeState.tempK, dgFormose: odeState.dgFormose, dgTar: odeState.dgTar, maskOn: !odeState.maskOn, hcn0, D })
      : null;

    const rMap = {
      life_zone: ["LIFE ZONE", "regime-life"],
      tar_death_zone: ["TAR DEATH", "regime-tar"],
      hydration_stall_zone: ["HYDRATION STALL", "regime-stall"],
      washout_zone: ["WASHOUT", "regime-wash"],
    };
    const [rLbl, rCls] = rMap[lastOdeRes.regime];
    const rk = document.getElementById("kpiRegime");
    rk.className = `mini-kpi ${rCls}`;
    rk.querySelector(".mk-v").textContent = rLbl;
    document.getElementById("kpiGpeak").textContent = fmtG(lastOdeRes.gPeak);
    document.getElementById("kpiDoub").textContent = `${lastOdeRes.doublings.toFixed(2)}×`;
    document.getElementById("kpiTdoub").textContent = fmtTime(lastOdeRes.tDouble);
    document.getElementById("kpiFree").textContent = `${(lastOdeRes.freeFrac * 100).toFixed(odeState.maskOn ? 4 : 1)}%`;

    const maxD = Math.max(...lastOdeRes.maxDrifts);
    document.getElementById("atomStatus").textContent = maxD < 1e-9 ? `CONSERVED (max drift ${maxD.toExponential(1)} M)` : `drift ${maxD.toExponential(1)} M`;
    document.getElementById("atomStatus").style.color = maxD < 1e-9 ? "#065F46" : "#B91C1C";
    document.getElementById("atomDrifts").innerHTML = ELEM_NAMES.map((el, i) => `<span>Δ${el}: ${lastOdeRes.maxDrifts[i].toExponential(1)}</span>`).join("");

    // Carbon fate stacked bar
    const c = lastOdeRes.carbon;
    const segs = [
      ["Replicator C2–C4", c.fRep, "#0F766E"],
      ["Food CH₂O+hyd", c.fFood, "#2563EB"],
      ["Cannizzaro", c.fCann, "#DC2626"],
      ["MGX tar", c.fMgx, "#D97706"],
      ["C5 tar", c.fC5, "#92400E"],
      ["HCN / Strecker", c.fHcn, "#6D28D9"],
    ];
    document.getElementById("carbonStack").innerHTML = segs.map(([l, f, col]) => f > 0.0005 ? `<div title="${l}: ${(f*100).toFixed(2)}%" style="width:${(f*100).toFixed(2)}%;background:${col}"></div>` : "").join("");
    document.getElementById("carbonLegend").innerHTML = segs.map(([l, f, col]) => `<span><i class="sw" style="background:${col};border-radius:2px"></i>${l} ${(f*100).toFixed(1)}%</span>`).join("");
    document.getElementById("carbonTotalLbl").textContent = `Total C₀ = ${(lastOdeRes.cTot*1000).toFixed(1)} mM · ${lastOdeRes.steps} ROS2 steps`;

    drawODEPlot(lastOdeRes, lastGhostRes);
  }

  function syncSliders() {
    document.getElementById("slTemp").value = odeState.tempK;
    document.getElementById("slFormose").value = odeState.dgFormose;
    document.getElementById("slTar").value = odeState.dgTar;
    document.getElementById("slHcn").value = odeState.hcnMm;
    document.getElementById("slDil").value = odeState.dilSlider;
  }
  document.getElementById("btnT298").addEventListener("click", () => { odeState.tempK = 298.15; syncSliders(); runAndDrawODE(); });
  document.getElementById("btnT353").addEventListener("click", () => { odeState.tempK = 353.15; syncSliders(); runAndDrawODE(); });
  document.getElementById("btnMaskOn").addEventListener("click", () => { odeState.maskOn = true; runAndDrawODE(); });
  document.getElementById("btnMaskOff").addEventListener("click", () => { odeState.maskOn = false; runAndDrawODE(); });
  document.getElementById("slTemp").addEventListener("input", e => { odeState.tempK = +e.target.value; runAndDrawODE(); });
  document.getElementById("slFormose").addEventListener("input", e => { odeState.dgFormose = +e.target.value; runAndDrawODE(); });
  document.getElementById("slTar").addEventListener("input", e => { odeState.dgTar = +e.target.value; runAndDrawODE(); });
  document.getElementById("slHcn").addEventListener("input", e => { odeState.hcnMm = +e.target.value; runAndDrawODE(); });
  document.getElementById("slDil").addEventListener("input", e => { odeState.dilSlider = +e.target.value; runAndDrawODE(); });
  document.getElementById("chkCompareMask").addEventListener("change", e => { odeState.compareMask = e.target.checked; runAndDrawODE(); });

  document.querySelectorAll(".preset-btn").forEach(b => b.addEventListener("click", () => {
    const p = b.dataset.preset;
    if (p === "life") odeState = { ...odeState, tempK: 298.15, maskOn: true, dgFormose: 18.0, dgTar: 26.0, hcnMm: 5, dilSlider: 0 };
    if (p === "tar") odeState = { ...odeState, tempK: 298.15, maskOn: true, dgFormose: 22.0, dgTar: 22.0, hcnMm: 50, dilSlider: 0 };
    if (p === "maskflip") odeState = { ...odeState, tempK: 298.15, maskOn: true, dgFormose: 16.0, dgTar: 16.0, hcnMm: 0, dilSlider: 0, compareMask: true };
    if (p === "hot") odeState = { ...odeState, tempK: 353.15, maskOn: true, dgFormose: 20.0, dgTar: 26.0, hcnMm: 0, dilSlider: 0 };
    document.getElementById("chkCompareMask").checked = odeState.compareMask;
    syncSliders(); runAndDrawODE();
  }));

  odeCanvas.addEventListener("pointermove", e => {
    if (!lastOdeRes) return;
    const rect = odeCanvas.getBoundingClientRect();
    drawODEPlot(lastOdeRes, lastGhostRes, e.clientX - rect.left);
  });
  odeCanvas.addEventListener("pointerleave", () => { if (lastOdeRes) drawODEPlot(lastOdeRes, lastGhostRes, null); });

  // -------------------------------------------------------------------------
  // TAB 3: OH- Diffuse Basis Trap Bar Chart + 11x11 Phase Diagrams
  // -------------------------------------------------------------------------
  let basisMode = "pka";
  let activePdKey = "298K_pH7_pure_formose";
  const basisCanvas = document.getElementById("basisCanvas");
  const bctx = basisCanvas.getContext("2d");

  function drawBasisChart(hoverIdx = -1) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = basisCanvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    basisCanvas.width = Math.round(rect.width * dpr);
    basisCanvas.height = Math.round(rect.height * dpr);
    bctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const w = rect.width, h = rect.height;
    const pl = 52, pr = 18, pt = 22, pb = 54;
    const pw = w - pl - pr, ph = h - pt - pb;
    const rows = DATA.basis_ladder.rows;

    let vals, yMin, yMax, titleUnit, zeroLine;
    if (basisMode === "pka") {
      vals = rows.map(r => r.implied_pKa_GA_bare_PCM_raw);
      yMin = -10; yMax = 14; titleUnit = "Implied bare-PCM pKa(GA)"; zeroLine = 0;
    } else if (basisMode === "de") {
      vals = rows.map(r => r.dE_rxn_kcal_mol);
      yMin = -35; yMax = 5; titleUnit = "ΔE_rxn (kcal/mol)"; zeroLine = 0;
    } else {
      vals = rows.map(r => r.shift_vs_TZVPD_kcal_mol);
      yMin = -28; yMax = 4; titleUnit = "Error vs TZVPD (kcal/mol)"; zeroLine = 0;
    }
    const ty = v => pt + ph - ((v - yMin) / (yMax - yMin)) * ph;
    const y0 = ty(zeroLine);

    bctx.clearRect(0, 0, w, h);
    bctx.fillStyle = "#FFFFFF"; bctx.fillRect(0, 0, w, h);

    // Horizontal grid
    bctx.strokeStyle = "#F1F5F9"; bctx.lineWidth = 1;
    const step = basisMode === "pka" ? 4 : 5;
    for (let v = Math.ceil(yMin/step)*step; v <= yMax; v += step) {
      const gy = ty(v);
      bctx.beginPath(); bctx.moveTo(pl, gy); bctx.lineTo(pl + pw, gy); bctx.stroke();
      bctx.fillStyle = "#6B7280"; bctx.font = "11px system-ui, sans-serif"; bctx.textAlign = "right"; bctx.textBaseline = "middle";
      bctx.fillText(String(v), pl - 7, gy);
    }
    // Zero line
    bctx.strokeStyle = "#64748B"; bctx.lineWidth = 1.2;
    bctx.beginPath(); bctx.moveTo(pl, y0); bctx.lineTo(pl + pw, y0); bctx.stroke();

    const slot = pw / rows.length;
    const bw = Math.min(54, slot * 0.62);
    rows.forEach((r, i) => {
      const cx = pl + slot * (i + 0.5);
      const yv = ty(vals[i]);
      const top = Math.min(yv, y0), bh = Math.max(2, Math.abs(y0 - yv));
      bctx.fillStyle = r.has_diffuse ? "#0F766E" : (i === 0 ? "#DC2626" : "#D97706");
      if (i === hoverIdx) bctx.fillStyle = r.has_diffuse ? "#047857" : "#991B1B";
      bctx.fillRect(cx - bw/2, top, bw, bh);
      // Label value
      bctx.fillStyle = "#111827"; bctx.font = "700 11px system-ui, sans-serif"; bctx.textAlign = "center";
      const lblY = vals[i] >= 0 ? top - 10 : top + bh + 12;
      bctx.fillText((vals[i] > 0 && basisMode === "pka" ? "+" : "") + vals[i].toFixed(2), cx, lblY);
      // Basis name
      bctx.fillStyle = "#374151"; bctx.font = "600 10.5px system-ui, sans-serif";
      bctx.fillText(r.basis, cx, h - 28);
      bctx.fillStyle = r.has_diffuse ? "#0F766E" : "#B91C1C";
      bctx.font = "600 9.5px system-ui, sans-serif";
      bctx.fillText(r.has_diffuse ? "diffuse" : "no diff.", cx, h - 14);
    });
    bctx.fillStyle = "#475569"; bctx.font = "600 11px system-ui, sans-serif"; bctx.textAlign = "left";
    bctx.fillText(titleUnit, pl, 12);
    if (hoverIdx >= 0) {
      const r = rows[hoverIdx];
      document.getElementById("basisReadout").textContent =
        `${r.basis}: ΔE = ${r.dE_rxn_kcal_mol.toFixed(4)} kcal/mol · ΔG_1M(298 K) = ${r.dG_rxn_1M_298K_hr_kcal_mol.toFixed(4)} kcal/mol · shift vs TZVPD = ${r.shift_vs_TZVPD_kcal_mol.toFixed(4)} kcal/mol · implied bare-PCM pKa(GA) = ${r.implied_pKa_GA_bare_PCM_raw.toFixed(2)}`;
    }
  }

  document.querySelectorAll("[data-bmode]").forEach(b => b.addEventListener("click", () => {
    basisMode = b.dataset.bmode;
    document.querySelectorAll("[data-bmode]").forEach(x => x.classList.toggle("active", x === b));
    drawBasisChart();
  }));
  basisCanvas.addEventListener("pointermove", e => {
    const rect = basisCanvas.getBoundingClientRect();
    const pl = 52, pr = 18, pw = rect.width - pl - pr;
    const x = e.clientX - rect.left;
    const idx = Math.floor(((x - pl) / pw) * DATA.basis_ladder.rows.length);
    drawBasisChart(idx >= 0 && idx < DATA.basis_ladder.rows.length ? idx : -1);
  });

  const ZONE_META = {
    l: { label: "Life Zone", col: "#10B981", text: "#FFFFFF" },
    t: { label: "Tar Death", col: "#EF4444", text: "#FFFFFF" },
    h: { label: "Hydration Stall", col: "#F59E0B", text: "#111827" },
    w: { label: "Washout / Slow", col: "#CBD5E1", text: "#1E293B" },
  };
  const phaseCanvas = document.getElementById("phaseCanvas");
  const pctx = phaseCanvas.getContext("2d");

  function drawPhaseChart(hoverIJ = null) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = phaseCanvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    phaseCanvas.width = Math.round(rect.width * dpr);
    phaseCanvas.height = Math.round(rect.height * dpr);
    pctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pd = DATA.phase_diagrams[activePdKey];
    const w = rect.width, h = rect.height;
    const pl = 52, pr = 12, pt = 14, pb = 42;
    const pw = w - pl - pr, ph = h - pt - pb;
    const nR = pd.f_vals.length, nC = pd.t_vals.length;
    const cw = pw / nC, ch = ph / nR;

    pctx.clearRect(0, 0, w, h);
    pctx.fillStyle = "#FFFFFF"; pctx.fillRect(0, 0, w, h);

    for (let i = 0; i < nR; i++) {
      for (let j = 0; j < nC; j++) {
        const cell = pd.grid[i][j];
        const x = pl + j * cw;
        const y = pt + (nR - 1 - i) * ch;
        const zm = ZONE_META[cell.r];
        pctx.fillStyle = zm.col;
        pctx.fillRect(x + 1, y + 1, cw - 2, ch - 2);
        if (hoverIJ && hoverIJ[0] === i && hoverIJ[1] === j) {
          pctx.strokeStyle = "#111827"; pctx.lineWidth = 2.2;
          pctx.strokeRect(x + 1, y + 1, cw - 2, ch - 2);
        }
        if (cw >= 32 && ch >= 20 && cell.r === "l" && cell.d > 0) {
          pctx.fillStyle = zm.text;
          pctx.font = "700 9.5px system-ui, sans-serif";
          pctx.textAlign = "center"; pctx.textBaseline = "middle";
          pctx.fillText(`${cell.d.toFixed(1)}×`, x + cw/2, y + ch/2);
        }
      }
    }
    pctx.fillStyle = "#374151"; pctx.font = "600 10.5px system-ui, sans-serif";
    for (let j = 0; j < nC; j += 2) {
      pctx.textAlign = "center"; pctx.textBaseline = "top";
      pctx.fillText(String(pd.t_vals[j]), pl + (j + 0.5) * cw, pt + ph + 6);
    }
    for (let i = 0; i < nR; i += 2) {
      pctx.textAlign = "right"; pctx.textBaseline = "middle";
      pctx.fillText(String(pd.f_vals[i]), pl - 7, pt + (nR - 1 - i + 0.5) * ch);
    }
    pctx.fillStyle = "#111827"; pctx.font = "600 11px system-ui, sans-serif";
    pctx.textAlign = "center"; pctx.fillText("Cannizzaro / Tar Hill ΔG‡ (kcal/mol)", pl + pw/2, h - 14);
    pctx.save(); pctx.translate(14, pt + ph/2); pctx.rotate(-Math.PI/2); pctx.textAlign = "center";
    pctx.fillText("Formose Hill ΔG‡ (kcal/mol)", 0, 0); pctx.restore();

    const zc = pd.zone_counts;
    document.getElementById("zoneSummary").innerHTML = [
      ["l", `Life: ${zc.life_zone}`],
      ["t", `Tar: ${zc.tar_death_zone}`],
      ["h", `Hydration Stall: ${zc.hydration_stall_zone}`],
      ["w", `Washout: ${zc.washout_zone}`],
    ].map(([k, txt]) => `<span class="z-chip num"><i class="z-dot" style="background:${ZONE_META[k].col}"></i>${txt}</span>`).join("");
  }

  function phaseCoordsFromEvent(e) {
    const pd = DATA.phase_diagrams[activePdKey];
    const rect = phaseCanvas.getBoundingClientRect();
    const pl = 52, pr = 12, pt = 14, pb = 42;
    const cw = (rect.width - pl - pr) / pd.t_vals.length;
    const ch = (rect.height - pt - pb) / pd.f_vals.length;
    const j = Math.floor((e.clientX - rect.left - pl) / cw);
    const i = pd.f_vals.length - 1 - Math.floor((e.clientY - rect.top - pt) / ch);
    if (i >= 0 && i < pd.f_vals.length && j >= 0 && j < pd.t_vals.length) return [i, j];
    return null;
  }

  document.querySelectorAll("[data-pd]").forEach(b => b.addEventListener("click", () => {
    activePdKey = b.dataset.pd;
    document.querySelectorAll("[data-pd]").forEach(x => x.classList.toggle("active", x === b));
    drawPhaseChart();
  }));
  phaseCanvas.addEventListener("pointermove", e => {
    const ij = phaseCoordsFromEvent(e);
    drawPhaseChart(ij);
    if (ij) {
      const pd = DATA.phase_diagrams[activePdKey];
      const cell = pd.grid[ij[0]][ij[1]];
      document.getElementById("phaseReadout").textContent =
        `Formose ${cell.f} / Tar ${cell.t} kcal/mol → ${ZONE_META[cell.r].label} · G_peak=${cell.g !== null ? fmtG(cell.g) : "—"} · doublings=${cell.d}× · t_d=${fmtTime(cell.td)} · food used=${(cell.fc*100).toFixed(1)}% (click to run live in Tab 2)`;
    }
  });
  phaseCanvas.addEventListener("click", e => {
    const ij = phaseCoordsFromEvent(e);
    if (!ij) return;
    const pd = DATA.phase_diagrams[activePdKey];
    const cell = pd.grid[ij[0]][ij[1]];
    odeState = {
      ...odeState,
      tempK: pd.temp_k,
      dgFormose: cell.f,
      dgTar: cell.t,
      hcnMm: Math.round(pd.hcn_0 * 1000),
      maskOn: true,
      dilSlider: 0,
    };
    syncSliders();
    activateTab("tab2");
  });

  // CCSD(T) table
  const ccRows = [];
  for (const r of DATA.ccsdt_checks.valley_reactions) {
    ccRows.push(`<tr>
      <td><strong>${r.id}</strong><br><span style="color:var(--muted);font-size:0.73rem">${r.label}</span></td>
      <td>Valley rxn</td>
      <td class="num">${r.dE_CCSDT_cc_pVDZ_kcal_mol.toFixed(2)}</td>
      <td class="num">${r.dE_B3LYP_def2_TZVP_kcal_mol.toFixed(2)}</td>
      <td class="num">${r.residual_TZVP_minus_CCSDT_kcal_mol.toFixed(2)}</td>
      <td class="num">${r.max_T1_cc_pVDZ.toFixed(4)}</td>
      <td style="color:#065F46;font-weight:600">OK (&lt; 0.02)</td>
    </tr>`);
  }
  for (const t of DATA.ccsdt_checks.ts_crosschecks) {
    ccRows.push(`<tr>
      <td><strong>${t.id}</strong><br><span style="color:var(--muted);font-size:0.73rem">${t.label}</span></td>
      <td>TS (sep)</td>
      <td class="num">${t.dE_CCSDT_cc_pVDZ_kcal_mol.toFixed(2)}</td>
      <td class="num">${t.dE_B3LYP_def2_TZVP_kcal_mol.toFixed(2)}</td>
      <td class="num" style="color:#92400E;font-weight:700">${t.residual_TZVP_minus_CCSDT_kcal_mol.toFixed(2)}</td>
      <td class="num" style="color:#92400E;font-weight:700">${t.T1_TS_cc_pVDZ.toFixed(4)}</td>
      <td style="color:#92400E;font-weight:600">Disclosed (&gt; 0.02)</td>
    </tr>`);
  }
  document.querySelector("#ccsdtTable tbody").innerHTML = ccRows.join("");

  // Hydration mask sensitivity table
  document.querySelector("#hydTable tbody").innerHTML = DATA.ode_params.hydration_models.map(m => `
    <tr>
      <td><strong>${m.model}</strong></td>
      <td class="num">${m.dG_box_55p5M_kcal_mol.toFixed(3)}</td>
      <td class="num">${m.dG_1M_equiv_kcal_mol.toFixed(3)}</td>
      <td class="num">${(m.free_CH2O_fraction_298K * 100).toFixed(3)}%</td>
      <td class="num">${((1 - m.free_CH2O_fraction_298K) * 100).toFixed(3)}%</td>
    </tr>
  `).join("");

  window.addEventListener("resize", () => {
    if (document.getElementById("tab1").classList.contains("active")) { resizeMolCanvas(); drawMolecule(); }
    if (document.getElementById("tab2").classList.contains("active") && lastOdeRes) drawODEPlot(lastOdeRes, lastGhostRes);
    if (document.getElementById("tab3").classList.contains("active")) { drawBasisChart(); drawPhaseChart(); }
  });
})();
</script>
</body>
</html>
"""
    return html.replace("__RUNG4_DATA_JSON__", data_json)


def main() -> int:
    # Step 1: Collect data and generate offline 3D HTML lab FIRST so scorecard inspects its real byte size & CDN audit
    bundle = collect_data()
    html = render_toy_html(bundle["toy_payload"])
    TOY_PATH.parent.mkdir(parents=True, exist_ok=True)
    TOY_PATH.write_text(html, encoding="utf-8")

    # Step 2: Re-collect (now inspecting the freshly written HTML file on disk!) and write scorecard.json
    bundle = collect_data()
    sc = bundle["scorecard"]
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(sc, indent=2) + "\n", encoding="utf-8")

    if any(k.startswith("pyscf") for k in sys.modules):
        raise RuntimeError("Forbidden pyscf import detected!")

    print(f"Wrote {SCORECARD_PATH.relative_to(REPO_ROOT)} ({SCORECARD_PATH.stat().st_size} B)")
    print(f"Wrote {TOY_PATH.relative_to(REPO_ROOT)} ({TOY_PATH.stat().st_size} B)")
    print(f"status={sc['status']} exit_gate_passed={sc['exit_gate_passed']} external_cdns={sc['deliverables']['toy_html_external_cdns']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
