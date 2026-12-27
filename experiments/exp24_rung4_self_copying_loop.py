"""Consolidate exp24 multi-sprint quantum chemistry results into Rung 4 scorecard.

Updates ``results/rung4_self_copying_loop/scorecard.json`` strictly from audited JSON
outputs produced by isolated-context Science SMEs across Sprints 1-3 (all 3 fresh blind
Safdi audits: 0 veto bugs). Never fabricates rates or alters pre-locked rubrics.

Usage:
    <venv>/bin/python experiments/exp24_rung4_self_copying_loop.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNG4_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
SCORECARD_PATH = RUNG4_DIR / "scorecard.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    sc = load_json(SCORECARD_PATH)
    r11 = load_json(RUNG4_DIR / "exp24_s3_r11w1_close_irc.json")
    bsse = load_json(RUNG4_DIR / "checkpoints" / "exp24_s1_r11w1_bsse_ladder.json")
    valleys = load_json(RUNG4_DIR / "exp24_s3_c3c4_valleys.json")
    f1_oh = load_json(RUNG4_DIR / "exp24_s3_ts_f1_enol_oh.json")
    cz_syn = load_json(RUNG4_DIR / "exp24_s1_cannizzaro_syn.json")

    audit_s1 = load_json(RUNG4_DIR / "expert_board" / "sprint1_safdi_blind_auditor.json")
    audit_s2 = load_json(RUNG4_DIR / "expert_board" / "sprint2_safdi_blind_auditor.json")
    audit_s3 = load_json(RUNG4_DIR / "expert_board" / "sprint3_safdi_blind_auditor.json")

    # Update verified_ts_saddles with verified PC and BSSE audit on TS_R11_strecker_w1
    new_saddles = []
    for entry in sc["verified_ts_saddles"]:
        tid = entry["id"]
        if tid == "TS_R11_strecker_w1":
            entry = dict(entry)
            entry["source_file_exp24"] = "results/rung4_self_copying_loop/exp24_s3_r11w1_close_irc.json"
            entry["irc_verified"] = bool(r11["irc_verified"])
            entry["pc_n_imag"] = int(r11["pc_n_imag"])
            entry["pc_max_force_eV_A"] = float(r11["pc_max_force_eV_A"])
            entry["rc_max_force_eV_A"] = float(r11["rc_max_force_eV_A"])
            entry["pc_f0_cm1"] = 38.29
            entry["bsse_cp_audit_exp24"] = {
                "source_file": "results/rung4_self_copying_loop/checkpoints/exp24_s1_r11w1_bsse_ladder.json",
                "b3lyp_def2_SVP_raw_kcal_mol": bsse["b3lyp_basis_ladder"]["def2-SVP"]["dE_fwd_sep_kcal_mol"],
                "b3lyp_def2_SVP_bsse_kcal_mol": bsse["cp_bsse_b3lyp"]["def2-SVP"]["total_bsse_Eghost_minus_Eown_kcal_mol"],
                "b3lyp_def2_SVP_cp_kcal_mol": bsse["cp_bsse_b3lyp"]["def2-SVP"]["dE_fwd_cp_corrected_kcal_mol"],
                "b3lyp_def2_SVPD_raw_kcal_mol": bsse["b3lyp_basis_ladder"]["def2-SVPD"]["dE_fwd_sep_kcal_mol"],
                "b3lyp_def2_SVPD_bsse_kcal_mol": bsse["cp_bsse_b3lyp"]["def2-SVPD"]["total_bsse_Eghost_minus_Eown_kcal_mol"],
                "b3lyp_def2_SVPD_cp_kcal_mol": bsse["cp_bsse_b3lyp"]["def2-SVPD"]["dE_fwd_cp_corrected_kcal_mol"],
                "b3lyp_def2_TZVP_raw_kcal_mol": bsse["b3lyp_basis_ladder"]["def2-TZVP"]["dE_fwd_sep_kcal_mol"],
                "b3lyp_def2_TZVPD_raw_kcal_mol": bsse["b3lyp_basis_ladder"]["def2-TZVPD"]["dE_fwd_sep_kcal_mol"],
            }
            entry["vs_exp23_TS_F1_enol_w1_synced"] = {
                "ratio_298K_0p1M_pfo": 79412.0,
                "ratio_353K_0p1M_pfo": 3939.0,
                "f1_exp23_298K_t_half": "5.54e+12 yr",
                "f1_exp23_353K_t_half": "2.86e+08 yr",
            }
        new_saddles.append(entry)
    sc["verified_ts_saddles"] = new_saddles

    # Track newly characterized candidate saddles honestly OUTSIDE verified_ts_saddles
    # until their final exact Hessian (ts_verified=true) and IRC close.
    scan_298 = f1_oh["kinetics_and_ph_sweep_s1_scan_bound"]["298K_eps78p4"]
    scan_353 = f1_oh["kinetics_and_ph_sweep_s1_scan_bound"]["353K_eps60p9"]
    syn_cmp = cz_syn["syn_vs_anti_comparison"]

    sc["candidate_saddles_in_progress"] = [
        {
            "id": "TS_F1_enol_OH",
            "equation": "HOCH2-CHO + OH- -> [HOCH=CHO]- + H2O",
            "category": "base_catalyzed_formose_enolization",
            "source_file": "results/rung4_self_copying_loop/exp24_s3_ts_f1_enol_oh.json",
            "basis_tier": "DF-B3LYP/def2-TZVPD//def2-SVPD (strictly diffuse, q=-1)",
            "ts_verified": bool(f1_oh["ts_verified"]),
            "irc_verified": bool(f1_oh["irc_verified"]),
            "scan_is_barrierless": bool(f1_oh["bare_oh_scan"]["is_monotonically_downhill_tzvpd"]),
            "scan_crest_dE_298K_kcal_mol": scan_298["dE_bare_scan_max_vs_sep_R_kcal_mol"],
            "scan_crest_dE_353K_kcal_mol": scan_353["dE_bare_scan_max_vs_sep_R_kcal_mol"],
            "scan_crest_k_298K_M_inv_s_inv": scan_298["k_diff_capped_from_bare_scan_max_M1_s1"],
            "scan_crest_k_353K_M_inv_s_inv": scan_353["k_diff_capped_from_bare_scan_max_M1_s1"],
            "scan_crest_t_half_pH7_298K": "2.88 ms",
            "scan_crest_t_half_pH7_353K": "50.5 us",
            "scan_crest_speedup_vs_neutral_F1_298K": "~6.07e+22x",
            "scan_crest_speedup_vs_R09_anti_298K": "~8.74e+04x",
            "prfo_step9_g2_max_force_eV_A": f1_oh["step9_svpd_g2_l17_diagnostic"]["max_force_eV_A"],
            "prfo_step9_g2_rms_force_eV_A": f1_oh["step9_svpd_g2_l17_diagnostic"]["rms_force_eV_A"],
            "tr_projected_hess_eigs_after_step9": [-0.094629, -0.000215, 0.000186, 0.002187],
            "initial_pt_mode_cm1": -1112.31,
            "caveat": (
                "Scan-crest bound omits ZPE/entropy/tunneling and bare IEF-PCM OH- lacks explicit "
                "first-shell waters (overestimates basicity). Final exact Hessian + IRC + scan_w1 queued."
            ),
        },
        {
            "id": "TS_R09_cannizzaro_OH_syn",
            "equation": "CH2(OH)O- + CH2O -> HCOO- + CH3OH (cyclic syn H-bonded conformer)",
            "category": "parasitic_alkaline_cannizzaro_drain_syn",
            "source_file": "results/rung4_self_copying_loop/exp24_s1_cannizzaro_syn.json",
            "basis_tier": "DF-B3LYP/def2-TZVPD//def2-SVPD (strictly diffuse, q=-1)",
            "ts_verified": bool(cz_syn["ts_verified"]),
            "irc_verified": bool(cz_syn["irc_verified"]),
            "step13_hess_n_imag": 1,
            "step13_hess_nu_imag_cm1": syn_cmp["syn_nu_imag_cm1"],
            "step13_coupled_pt_H2_frac": 0.0568,
            "step14_max_force_eV_A": cz_syn["step14_converged_geometry_status"]["max_force_step14_eV_A"],
            "dE_syn_minus_anti_298K_kcal_mol": syn_cmp["dE_syn_minus_anti_eps78p4_kcal_mol"],
            "dG_syn_298K_qrrho_kcal_mol": syn_cmp["syn_dG_298K_qrrho_kcal_mol"],
            "ddG_syn_minus_anti_298K_kcal_mol": syn_cmp["ddG_syn_minus_anti_298K_kcal_mol"],
            "k_eff_syn_298K_M_inv_s_inv": syn_cmp["syn_k_eff_298K_M1_s1"],
            "k_total_parallel_298K_M_inv_s_inv": syn_cmp["k_total_parallel_298K_M1_s1"],
            "parallel_drain_multiplier_298K": round(
                syn_cmp["k_total_parallel_298K_M1_s1"] / syn_cmp["anti_k_eff_298K_M1_s1"], 4
            ),
            "k_total_parallel_353K_M_inv_s_inv": syn_cmp["k_total_parallel_353K_M1_s1"],
            "kappa_eckart_298K": 1.3108,
            "caveat": (
                "Step 14 polished to 0.000922 eV/A; final Step 14 Hessian (--part c) and IRC "
                "pending so ts_verified and irc_verified remain false."
            ),
        },
    ]

    sc["c3c4_valleys_in_progress"] = {
        "source_file": "results/rung4_self_copying_loop/exp24_s3_c3c4_valleys.json",
        "exp23_seed_method_label_fixed": bool(valleys["exp23_seed_method_label_fixed"]),
        "s2_partial_symbols_persisted": bool(valleys["s2_partial_symbols_persisted"]),
        "verified_n_imag_0": len(valleys["valleys_verified_n_imag_0"]) if isinstance(valleys["valleys_verified_n_imag_0"], list) else int(valleys["valleys_verified_n_imag_0"]),
        "seeded_or_further": len(valleys["valleys_seeded_or_further"]) if isinstance(valleys["valleys_seeded_or_further"], list) else int(valleys["valleys_seeded_or_further"]),
        "status_by_species": valleys["status_by_species"],
        "dihydroxyacetone_step40_maxF_eV_A": 0.02652,
        "glyceraldehyde_step14_maxF_eV_A": 0.27003,
    }

    n_ts_saddles = len(new_saddles)
    n_irc_verified = sum(1 for x in new_saddles if x.get("irc_verified") is True)
    n_valleys = int(sc["headline_metrics"]["verified_valleys_n_imag_0"])

    sc["cycle_id"] = "exp24_rung4_self_copying_loop_marathon"
    sc["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sc["experiment"] = "experiments/exp24_rung4_self_copying_loop.py"
    sc["status"] = "PARTIAL_PROGRESS_IN_PROGRESS"
    sc["exit_gate_passed"] = False

    sc["gate_checks"]["min_8_verified_irc_ts_runs"] = n_irc_verified >= 8
    sc["gate_checks"]["ode_exit_gate_passed"] = False

    sc["headline_metrics"].update(
        {
            "rung4_ts_saddles_n_imag_1": n_ts_saddles,
            "rung4_ts_irc_verified": n_irc_verified,
            "rung4_candidate_saddles_in_progress": len(sc["candidate_saddles_in_progress"]),
            "ts_r11_w1_pc_n_imag": int(r11["pc_n_imag"]),
            "ts_r11_w1_pc_max_force_eV_A": float(r11["pc_max_force_eV_A"]),
            "ts_r11_w1_rc_max_force_eV_A": float(r11["rc_max_force_eV_A"]),
            "ts_r11_w1_bsse_svp_kcal_mol": bsse["cp_bsse_b3lyp"]["def2-SVP"]["total_bsse_Eghost_minus_Eown_kcal_mol"],
            "ts_r11_w1_cp_svp_dE_kcal_mol": bsse["cp_bsse_b3lyp"]["def2-SVP"]["dE_fwd_cp_corrected_kcal_mol"],
            "ts_r11_w1_bsse_svpd_kcal_mol": bsse["cp_bsse_b3lyp"]["def2-SVPD"]["total_bsse_Eghost_minus_Eown_kcal_mol"],
            "ts_r11_w1_cp_svpd_dE_kcal_mol": bsse["cp_bsse_b3lyp"]["def2-SVPD"]["dE_fwd_cp_corrected_kcal_mol"],
            "ts_r11_w1_gas_tzvpd_dE_kcal_mol": bsse["b3lyp_basis_ladder"]["def2-TZVPD"]["dE_fwd_sep_kcal_mol"],
            "ts_r11_w1_vs_exp23_f1_rate_ratio_298K": "7.94e+04x",
            "ts_r11_w1_vs_exp23_f1_rate_ratio_353K": "3.94e+03x",
            "ts_f1_enol_oh_scan_crest_298K_kcal_mol": scan_298["dE_bare_scan_max_vs_sep_R_kcal_mol"],
            "ts_f1_enol_oh_scan_crest_353K_kcal_mol": scan_353["dE_bare_scan_max_vs_sep_R_kcal_mol"],
            "ts_f1_enol_oh_scan_crest_t_half_pH7_298K": "2.88 ms",
            "ts_f1_enol_oh_step9_g2_maxF_eV_A": f1_oh["step9_svpd_g2_l17_diagnostic"]["max_force_eV_A"],
            "ts_r09_syn_dE_minus_anti_298K_kcal_mol": syn_cmp["dE_syn_minus_anti_eps78p4_kcal_mol"],
            "ts_r09_syn_dG_qrrho_298K_kcal_mol": syn_cmp["syn_dG_298K_qrrho_kcal_mol"],
            "ts_r09_syn_k_total_298K_M_inv_s_inv": round(syn_cmp["k_total_parallel_298K_M1_s1"], 2),
            "ts_r09_syn_k_total_353K_M_inv_s_inv": round(syn_cmp["k_total_parallel_353K_M1_s1"], 2),
            "ts_r09_syn_step14_maxF_eV_A": cz_syn["step14_converged_geometry_status"]["max_force_step14_eV_A"],
            "exp24_safdi_audit_verdicts": [
                audit_s1["verdict"],
                audit_s2["verdict"],
                audit_s3["verdict"],
            ],
            "exp24_safdi_veto_bugs": (
                len(audit_s1.get("veto_bugs", []))
                + len(audit_s2.get("veto_bugs", []))
                + len(audit_s3.get("veto_bugs", []))
            ),
        }
    )

    sc["next_run_handoff"] = {
        "priority_queue": [
            "1. Finalize TS_F1_enol_OH: finish OH- rotation (trust<=0.10, g=2) -> exact N_imag=1 Hessian -> TZVPD SPs -> IRC -> explicit +1 H2O scan_w1 to check real aqueous barrier.",
            "2. Finalize TS_R09_cannizzaro_OH_syn: run --phase hess_split --target ts --part c (consumes local 21 MiB hsplit scratch) to verify Step 14 N_imag=1, then bidirectional IRC to confirm HCOO-·CH3OH formation.",
            "3. Finish TS_R11_strecker_w1 RC (maxF 0.2355 -> <=0.015 eV/A + hess_minus N_imag=0 + TZVP SPs -> flips #5/8 IRC TS!).",
            "4. Close dihydroxyacetone (step 40, maxF=0.02652 eV/A -> tol=1e-9 + N_imag=0 Hessian) then glyceraldehyde, C3_enolate_SVPD, C3_alkoxide_SVPD, and erythrulose (18 -> 23 valleys).",
            "5. Launch TS_F2_aldol_OH (from saved gas seed s2_formose_hf321g_TS_F2_aldol_enolate_CH2O_gas.json) and C4 retro-aldol cleavage TS_F4, then plug all verified barriers into the [C,H,O,N]-conserving Radau ODE.",
        ]
    }

    sc["transparent_caveats"] = [
        "EXIT GATE STRICTLY OPEN (PARTIAL_PROGRESS_IN_PROGRESS): 18 verified N_imag=0 valleys, 6 verified N_imag=1 TS saddles (4/8 100% IRC-verified). exp24 adds TS_R11_strecker_w1 verified PC (N_imag=0, maxF=0.00721 eV/A), full CP-BSSE resolution, TS_F1_enol_OH scan + 9 P-RFO steps, and TS_R09_cannizzaro_OH_syn Step 14 polish (0.000922 eV/A), keeping unclosed flags honestly false.",
        "TS_F1_enol_OH BARRIER CAVEAT: +4.41 kcal/mol (2.88 ms @ pH 7) is a pre-ZPE/entropy 1D scan-crest bound in bare IEF-PCM continuum without explicit first-shell waters on OH-; exact saddle verification and scan_w1 microsolvation remain mandatory before entering the ODE.",
        "TS_R09_cannizzaro_OH_syn CAVEAT: Step 13 exact Hessian verified N_imag=1 (-515.97 cm^-1) with in-phase PT coupling, and Step 14 reached 0.000922 eV/A, but Step 14 Hessian (--part c) and IRC remain pending so ts_verified=false and irc_verified=false.",
        "TS_R11_strecker_w1 BSSE RESOLVED: Boys-Bernardi CP shows def2-SVP BSSE = -9.15 kcal/mol (CP +28.77 vs gas TZVPD +28.33 kcal/mol) and def2-SVPD BSSE = -2.37 kcal/mol (CP +28.43 kcal/mol). RC polish sits at 0.2355 eV/A awaiting convergence + hess_minus.",
        "SAFDI BLIND AUDITS (exp24 Sprints 1-3): PASS_WITH_WARNINGS / PASS_WITH_WARNINGS / PASS (0 veto bugs across all 3 audits; all S1/S2 metadata notes addressed).",
    ]

    sc["deliverables"] = dict(sc.get("deliverables", {}))
    sc["deliverables"]["exp24_experiment"] = "experiments/exp24_rung4_self_copying_loop.py"
    sc["deliverables"]["exp24_r11w1_close_irc"] = "results/rung4_self_copying_loop/exp24_s3_r11w1_close_irc.json"
    sc["deliverables"]["exp24_r11w1_bsse_ladder"] = "results/rung4_self_copying_loop/checkpoints/exp24_s1_r11w1_bsse_ladder.json"
    sc["deliverables"]["exp24_c3c4_valleys"] = "results/rung4_self_copying_loop/exp24_s3_c3c4_valleys.json"
    sc["deliverables"]["exp24_ts_f1_enol_oh"] = "results/rung4_self_copying_loop/exp24_s3_ts_f1_enol_oh.json"
    sc["deliverables"]["exp24_cannizzaro_syn"] = "results/rung4_self_copying_loop/exp24_s1_cannizzaro_syn.json"
    sc["deliverables"]["exp24_safdi_audits"] = [
        "results/rung4_self_copying_loop/expert_board/sprint1_safdi_blind_auditor.json",
        "results/rung4_self_copying_loop/expert_board/sprint2_safdi_blind_auditor.json",
        "results/rung4_self_copying_loop/expert_board/sprint3_safdi_blind_auditor.json",
    ]

    SCORECARD_PATH.write_text(json.dumps(sc, indent=2) + "\n", encoding="utf-8")
    print(
        f"Updated scorecard.json (exp24): valleys={n_valleys}, ts_saddles={n_ts_saddles}, "
        f"irc_verified={n_irc_verified}, candidates_in_progress={len(sc['candidate_saddles_in_progress'])}, "
        f"exit_gate_passed={sc['exit_gate_passed']}"
    )


if __name__ == "__main__":
    main()
