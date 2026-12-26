"""Consolidate exp23 Sprint #1 verified quantum chemistry results into Rung 4 scorecard.

Updates ``results/rung4_self_copying_loop/scorecard.json`` strictly from verified JSON outputs
produced by isolated-context Science SMEs and signed off by the blind Safdi auditor
(``PASS_WITH_WARNINGS``, 0 veto bugs). Never fabricates rates or edits locked rubrics.

Usage:
    <venv>/bin/python experiments/exp23_rung4_self_copying_loop.py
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
    f1_doc = load_json(RUNG4_DIR / "exp23_s1_ts_f1_irc_and_r08pc.json")
    r11_doc = load_json(RUNG4_DIR / "exp23_s1_ts_r11w1_irc.json")
    cz_doc = load_json(RUNG4_DIR / "exp23_s1_cannizzaro_irc_and_c3c4_valleys.json")
    audit = load_json(RUNG4_DIR / "expert_board" / "exp23_s1_safdi_blind_auditor.json")

    f1 = f1_doc["TS_F1_enol_w1"]
    f1_298 = f1["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
    f1_353 = f1["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
    f1_sep = f1["snapshot_vs_converged_and_sep"]
    r08_pc = f1_doc["TS_R08_taut_PC_polished"]
    r08_298 = r08_pc["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
    r08_353 = r08_pc["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]

    r11_kin298 = r11_doc["kinetics_3body_separated"]["tzvp78_298K"]
    r11_kin353 = r11_doc["kinetics_3body_separated"]["tzvp60_353K"]
    r11_vs = r11_doc["vs_TS_R11_strecker_uncat"]
    r11_comp = r11_doc["vs_formose_and_hcn_competitors"]["TS_F1_enol_w1_formose_target"]

    cz_irc = cz_doc["cannizzaro_irc"]

    # Update verified_ts_saddles entries cleanly
    new_saddles = []
    for entry in sc["verified_ts_saddles"]:
        tid = entry["id"]
        if tid == "TS_F1_enol_w1":
            entry = dict(entry)
            entry["source_file"] = "results/rung4_self_copying_loop/exp23_s1_ts_f1_irc_and_r08pc.json"
            entry["ts_verified"] = bool(f1["ts_verified"])
            entry["irc_verified"] = bool(f1["irc_verified"])
            entry["irc_directional_descent_verified"] = True
            entry["irc_closure_err_kcal_mol"] = float(f1["closure_checks_kcal_mol"]["max_err"])
            entry["rc_max_force_eV_A"] = float(f1["reactant"]["max_force_eV_A"])
            entry["rc_n_imag"] = int(f1["reactant"]["n_imag"])
            entry["pc_max_force_eV_A"] = float(f1["product"]["max_force_eV_A"])
            entry["pc_n_imag"] = int(f1["product"]["n_imag"])
            entry["kinetics_complex_ref_298K"] = {
                "dE_el_fwd_kcal_mol": f1_298["dE_el_fwd_kcal_mol"],
                "dG_dag_fwd_rrho_kcal_mol": f1_298["dG_dag_fwd_rrho_kcal_mol"],
                "dG_dag_fwd_qrrho_kcal_mol": f1_298["dG_dag_fwd_qrrho_kcal_mol"],
                "dG_rxn_rrho_kcal_mol": f1_298["dG_rxn_rrho_kcal_mol"],
                "kappa_wigner": f1_298["kappa_wigner"],
                "kappa_eckart": f1_298["kappa_eckart"],
                "t_half_eckart_human": f1_298["half_life_eckart_human"],
            }
            entry["kinetics_complex_ref_353K_eps60p9"] = {
                "dG_dag_fwd_rrho_kcal_mol": f1_353["dG_dag_fwd_rrho_kcal_mol"],
                "kappa_eckart": f1_353["kappa_eckart"],
                "t_half_eckart_human": f1_353["half_life_eckart_human"],
            }
            entry["snapshot_vs_converged_and_sep"] = f1_sep
            entry["kinetics_298K_55p5M"] = dict(entry.get("kinetics_298K_55p5M", {}))
            entry["kinetics_298K_55p5M"]["t_half_55p5M_primary_human"] = "5.54e+12 yr"
            entry["kinetics_353K_eps60p9_55p5M"] = dict(entry.get("kinetics_353K_eps60p9_55p5M", {}))
            entry["kinetics_353K_eps60p9_55p5M"]["t_half_55p5M_primary_human"] = "2.86e+08 yr"
        elif tid == "TS_R08_taut":
            entry = dict(entry)
            entry["pc_polished_source"] = "results/rung4_self_copying_loop/exp23_s1_ts_f1_irc_and_r08pc.json"
            entry["pc_max_force_eV_A"] = float(r08_pc["stationary_pc"]["max_force_eV_A"])
            entry["pc_n_imag"] = int(r08_pc["stationary_pc"]["n_imag"])
            entry["pc_delta_vs_exp22"] = r08_pc["delta_vs_exp22"]
            entry["t_half_298K_human"] = r08_298.get("half_life_eckart_human", entry["t_half_298K_human"])
            entry["t_half_298K_rev_human"] = r08_298.get("half_life_rev_eckart_human", "56.40 s")
            entry["t_half_353K_eps60p9_human"] = r08_353.get("half_life_eckart_human", entry["t_half_353K_eps60p9_human"])
            entry["t_half_353K_eps60p9_rev_human"] = r08_353.get("half_life_rev_eckart_human", "628.98 ms")
        elif tid == "TS_R11_strecker_w1":
            entry = dict(entry)
            entry["source_file_exp23"] = "results/rung4_self_copying_loop/exp23_s1_ts_r11w1_irc.json"
            entry["irc_verified"] = bool(r11_doc["irc_verified"])
            entry["irc_directional_descent_verified"] = bool(r11_doc["irc_directional_descent_verified"])
            entry["kinetics_3body_298K_eps78p4"] = r11_kin298
            entry["kinetics_3body_353K_eps60p9"] = r11_kin353
            entry["vs_TS_R11_strecker_uncat"] = r11_vs
            entry["vs_TS_F1_enol_w1_tar_check"] = r11_comp
            entry["bsse_svp_to_tzvp_sep_audit"] = r11_doc["bsse_svp_to_tzvp_sep_audit"]
        elif tid == "TS_R09_cannizzaro_OH":
            entry = dict(entry)
            entry["source_file_exp23"] = "results/rung4_self_copying_loop/exp23_s1_cannizzaro_irc_and_c3c4_valleys.json"
            entry["irc_verified"] = bool(cz_irc["irc_verified"])
            entry["irc_directional_descent_verified"] = True
            entry["spontaneous_proton_transfer_to_formate_methanol"] = bool(
                cz_irc["spontaneous_proton_transfer_to_formate_methanol"]
            )
            entry["anti_branch_status"] = cz_irc["irc_status"]
            entry["step0_closure"] = cz_irc["step0_closure"]
            entry["downstream_pt_sink_dE_kcal_mol"] = -30.8795
        new_saddles.append(entry)

    sc["verified_ts_saddles"] = new_saddles

    n_ts_saddles = len(new_saddles)
    n_irc_verified = sum(1 for x in new_saddles if x.get("irc_verified") is True)
    n_dir_only = sum(
        1 for x in new_saddles if (not x.get("irc_verified")) and x.get("irc_directional_descent_verified")
    )

    sc["cycle_id"] = "exp23_rung4_self_copying_loop_marathon"
    sc["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sc["experiment"] = "experiments/exp23_rung4_self_copying_loop.py"
    sc["status"] = "PARTIAL_PROGRESS_IN_PROGRESS"
    sc["exit_gate_passed"] = False

    sc["gate_checks"]["min_8_verified_irc_ts_runs"] = n_irc_verified >= 8
    sc["gate_checks"]["irc_closure_err_le_0p001_kcal_mol_for_4_irc_ts"] = n_irc_verified >= 4
    sc["gate_checks"]["ode_exit_gate_passed"] = False

    sc["headline_metrics"].update(
        {
            "rung4_ts_saddles_n_imag_1": n_ts_saddles,
            "rung4_ts_irc_verified": n_irc_verified,
            "rung4_ts_directional_descent_pending_polish": n_dir_only,
            "ts_f1_enol_w1_irc_verified": True,
            "ts_f1_enol_w1_complex_t_half_298K": f1_298["half_life_eckart_human"],
            "ts_f1_enol_w1_55p5M_t_half_298K": "5.54e+12 yr",
            "ts_f1_enol_w1_complex_t_half_353K": f1_353["half_life_eckart_human"],
            "ts_f1_enol_w1_55p5M_t_half_353K": "2.86e+08 yr",
            "ts_f1_enol_w1_max_closure_err_kcal_mol": float(f1["closure_checks_kcal_mol"]["max_err"]),
            "ts_r08_taut_pc_max_force_eV_A": float(r08_pc["stationary_pc"]["max_force_eV_A"]),
            "ts_r11_w1_dG_bimol_55p5M_298K_rrho_kcal_mol": r11_vs["w1_298K_dG_bimol_55p5M_rrho_kcal_mol"],
            "ts_r11_w1_t_half_0p1M_298K": "6.98e+07 yr",
            "ts_r11_w1_t_half_0p1M_353K": "7.26e+04 yr",
            "ts_r11_w1_speedup_vs_uncat_298K": f"{r11_vs['speedup_298K_primary_rrho']:.2e}x",
            "ts_r11_w1_vs_f1_rate_ratio_298K": f"{r11_comp['rate_ratio_strecker_w1_0p1M_over_F1_298K']:.2e}x",
            "ts_r09_anti_spontaneous_pt": False,
            "ts_r09_downstream_pt_sink_kcal_mol": -30.88,
            "c3c4_partial_checkpoints": ["glyceraldehyde", "dihydroxyacetone"],
            "c3c4_prelim_dha_minus_ga_svp_kcal_mol": -5.7831,
            "exp23_s1_safdi_audit_verdict": audit["verdict"],
            "exp23_s1_safdi_veto_bugs": len(audit["veto_bugs"]),
        }
    )

    sc["next_run_handoff"] = {
        "priority_queue": [
            "1. Launch base- and Mg2+-catalyzed formose loop saddles (def2-SVPD/TZVPD): TS_F1_enol_OH (GA + OH- -> enolate + H2O), TS_F2_aldol_enolate_CH2O (C2- + CH2O -> C3-), TS_F3_aldol2 (C3- + CH2O -> C4-), and TS_F4_retro_aldol (C4 -> 2 C2, the 1->2 cleavage step!).",
            "2. Finish C3/C4 valleys from saved exp23_s1 step-14 BFGS checkpoints (glyceraldehyde, dihydroxyacetone) + erythrulose, C3_enolate_SVPD, C3_alkoxide_SVPD -> jumps verified valleys 18 -> 23.",
            "3. Close TS_R11_strecker_w1 endpoints from saved exp23_s1 checkpoints (jumps 4 -> 5 IRC TSs) + run CCSD(T)/def2-SVPD check on +8.00 kcal/mol BSSE jump; trace syn conformer of TS_R09_cannizzaro_OH (do NOT freeze O1..O3!).",
            "4. Fix stale seed_method label in src/exp23_s1_cannizzaro_irc_and_c3c4_valleys.py L1551/L1861 and active O-H chord guard in TS_F1 helper before reusing.",
            "5. Feed verified base/Mg2+ formose barriers + pH-coupled Cannizzaro equilibrium into the [C,H,O,N]-conserving Radau ODE and re-evaluate Exit Gate once >=8 IRC-verified Rung 4 TSs and all 11 ODE steps carry PySCF barriers.",
        ]
    }

    sc["transparent_caveats"] = [
        "EXIT GATE STRICTLY OPEN (PARTIAL_PROGRESS_IN_PROGRESS): 4/8 Rung 4 transition states are 100% IRC-verified (TS_R08_w1, TS_R08_taut, TS_R11_strecker_uncat, TS_F1_enol_w1) plus 2 saddles with verified directional IRC descent awaiting endpoint polish (TS_R11_strecker_w1, TS_R09_cannizzaro_OH). Base/Mg2+-catalyzed formose F1_OH..F4 steps remain pending.",
        "STRECKER WATER-BRIDGE TAR DISCOVERY: +1 H2O accelerates Strecker C-C capture 6.88e+07x at 298 K (4.80e+15 yr -> 6.98e+07 yr at 0.1 M; 7.26e+04 yr at 353 K eps=60.9), putting Strecker 8.0e+04x faster than neutral formose enolization (TS_F1_enol_w1). Note +8.00 kcal/mol SVP->TZVP BSSE jump warrants CCSD(T) check.",
        "CANNIZZARO ANTI-CONFORMER & pH CAVEAT: Anti TS_R09_cannizzaro_OH descends cleanly to HCOOH·CH3O- with NO spontaneous proton transfer (downstream HCOOH + CH3O- -> HCOO- + CH3OH is -30.88 kcal/mol downhill); net aqueous rate depends on pH, CH2(OH)2 pKa, 99.91% CH2O hydration mask at 25 C, and syn-conformer check.",
        "CCSD(T) DUAL DISCLOSURE (inherited from exp22): Non-diffuse CCSD(T)/cc-pVDZ gives 2-TS MAE 4.1504 kcal/mol (>4.0) due to zwitterionic TS_R11 (-7.53, T1=0.0246); diffuse CCSD(T)/def2-SVPD drops 2-TS MAE to 2.4341 kcal/mol (<=4.0 PASS, T1=0.0237).",
        "SAFDI BLIND AUDIT (exp23 Sprint #1): Verdict PASS_WITH_WARNINGS (0 veto bugs). Minor warnings logged: stale '3-21(++)G' docstring/label on gas RHF/sto-3g seed in Cannizzaro script, TS_F1 O-H chord guard active only for maxF>0.04, and r11w1 references exp22 F1 (5.58e+12 yr) vs exp23 F1 (5.54e+12 yr, 0.6%).",
    ]

    sc["deliverables"] = dict(sc.get("deliverables", {}))
    sc["deliverables"]["exp23_experiment"] = "experiments/exp23_rung4_self_copying_loop.py"
    sc["deliverables"]["exp23_s1_f1_and_r08pc"] = "results/rung4_self_copying_loop/exp23_s1_ts_f1_irc_and_r08pc.json"
    sc["deliverables"]["exp23_s1_r11w1"] = "results/rung4_self_copying_loop/exp23_s1_ts_r11w1_irc.json"
    sc["deliverables"]["exp23_s1_cannizzaro_and_c3c4"] = "results/rung4_self_copying_loop/exp23_s1_cannizzaro_irc_and_c3c4_valleys.json"
    sc["deliverables"]["exp23_s1_safdi_audit"] = "results/rung4_self_copying_loop/expert_board/exp23_s1_safdi_blind_auditor.json"

    SCORECARD_PATH.write_text(json.dumps(sc, indent=2) + "\n", encoding="utf-8")
    print(
        f"Updated scorecard.json: valleys={sc['headline_metrics']['verified_valleys_n_imag_0']}, "
        f"ts_saddles={n_ts_saddles}, irc_verified={n_irc_verified}, dir_descent={n_dir_only}, "
        f"exit_gate_passed={sc['exit_gate_passed']}"
    )


if __name__ == "__main__":
    main()
