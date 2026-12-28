"""Regression & mutation tests for scripts/spine_guard.py against live Rung 1..4 scorecards."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import spine_guard  # noqa: E402


class TestSpineGuardLiveScorecards(unittest.TestCase):
    def test_live_scorecards_are_actively_scanned_and_clean(self) -> None:
        rung2 = json.loads((REPO_ROOT / "results/rung2_water_and_food/scorecard.json").read_text(encoding="utf-8"))
        rung3 = json.loads((REPO_ROOT / "results/rung3_quantum_hill_referee/scorecard.json").read_text(encoding="utf-8"))
        rung4 = json.loads((REPO_ROOT / "results/rung4_self_copying_loop/scorecard.json").read_text(encoding="utf-8"))

        v2, _h2 = spine_guard.extract_scorecard_valleys_and_hills(rung2)
        v3, h3 = spine_guard.extract_scorecard_valleys_and_hills(rung3)
        v4, h4 = spine_guard.extract_scorecard_valleys_and_hills(rung4)

        self.assertGreaterEqual(len(v2), 30)
        self.assertGreaterEqual(len(v3), 15)
        self.assertGreaterEqual(len(h3), 18)
        self.assertGreaterEqual(len(v4), 20, "Rung 4 verified_valleys must not be silently skipped!")
        self.assertGreaterEqual(len(h4), 8, "Rung 4 verified_ts_saddles must not be silently skipped!")

        for label, sc in (("rung2", rung2), ("rung3", rung3), ("rung4", rung4)):
            errs = spine_guard.validate_scorecard_physics(sc, label=label)
            self.assertEqual(errs, [], f"Unexpected physics errors on live {label}: {errs}")

    def test_rung4_schema_mutations_are_caught(self) -> None:
        rung4 = json.loads((REPO_ROOT / "results/rung4_self_copying_loop/scorecard.json").read_text(encoding="utf-8"))

        # 1. Negative min_real_freq_cm1 on a verified_valley
        mut_v = copy.deepcopy(rung4)
        mut_v["verified_valleys"][0]["min_real_freq_cm1"] = -12.5
        errs_v = spine_guard.validate_scorecard_physics(mut_v, label="mut_v")
        self.assertTrue(any("FAKE VALLEY" in e for e in errs_v), errs_v)

        # 2. Fake saddle n_imag=2 on verified_ts_saddles
        mut_h = copy.deepcopy(rung4)
        mut_h["verified_ts_saddles"][0]["n_imag"] = 2
        errs_h = spine_guard.validate_scorecard_physics(mut_h, label="mut_h")
        self.assertTrue(any("INVALID HILLTOP" in e for e in errs_h), errs_h)

        # 3. Fake IRC endpoint (rc_n_imag=1)
        mut_irc = copy.deepcopy(rung4)
        mut_irc["verified_ts_saddles"][0]["rc_n_imag"] = 1
        errs_irc = spine_guard.validate_scorecard_physics(mut_irc, label="mut_irc")
        self.assertTrue(any("FAKE IRC ENDPOINT" in e for e in errs_irc), errs_irc)

        # 4. Equation atom conservation leak
        mut_eq = copy.deepcopy(rung4)
        mut_eq["verified_ts_saddles"][0]["equation"] = "HCN + 2 H2O -> HN=CHOH"
        errs_eq = spine_guard.validate_scorecard_physics(mut_eq, label="mut_eq")
        self.assertTrue(any("ATOM CONSERVATION VIOLATION" in e for e in errs_eq), errs_eq)

        # 5. Eyring clock-time sign/unit flip on Rung 4 human time field
        mut_t = copy.deepcopy(rung4)
        # TS_R08_w1 has dG_dag_298K_55p5M_kcal_mol = 42.9932 (~1e10 yr); claim 1.0 ms!
        mut_t["verified_ts_saddles"][0]["t_half_298K_55p5M_human"] = "1.0 ms"
        errs_t = spine_guard.validate_scorecard_physics(mut_t, label="mut_t")
        self.assertTrue(any("SAFDI SIGN/UNIT CLOCK ERROR" in e for e in errs_t), errs_t)

    def test_completed_rung_requires_exit_gate_passed_and_rung4_skips_legacy_toy(self) -> None:
        base_state = spine_guard.load_state()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # Create fake scorecards for Rungs 1..4
            for r in base_state["rungs"][:4]:
                sc_p = tmp_root / r["required_scorecard"]
                sc_p.parent.mkdir(parents=True, exist_ok=True)
                sc_p.write_text(json.dumps({"exit_gate_passed": True}), encoding="utf-8")
                if int(r["rung"]) <= 3:
                    toy_p = tmp_root / r["required_toy"]
                    toy_p.parent.mkdir(parents=True, exist_ok=True)
                    toy_p.write_text("<html></html>", encoding="utf-8")

            # Mark Rung 4 COMPLETED with NO required_toy on disk, exit_gate_passed=True -> MUST PASS
            state_ok = copy.deepcopy(base_state)
            state_ok["rungs"][3]["status"] = "COMPLETED"
            state_ok["rungs"][4]["status"] = "IN_PROGRESS"
            state_ok["active_rung"] = 5
            state_ok["cycle_history"] = []
            with (
                mock.patch.object(spine_guard, "REPO_ROOT", tmp_root),
                mock.patch.object(spine_guard, "load_state", return_value=state_ok),
                mock.patch.object(spine_guard, "check_src_portability", return_value=[]),
                mock.patch("subprocess.run", return_value=mock.Mock(stdout="")),
            ):
                rc_ok = spine_guard.cmd_check_drift(mock.Mock())
            self.assertEqual(rc_ok, 0)

            # Now set Rung 4 scorecard exit_gate_passed=False -> MUST FAIL
            (tmp_root / base_state["rungs"][3]["required_scorecard"]).write_text(
                json.dumps({"exit_gate_passed": False}), encoding="utf-8"
            )
            with (
                mock.patch.object(spine_guard, "REPO_ROOT", tmp_root),
                mock.patch.object(spine_guard, "load_state", return_value=state_ok),
                mock.patch.object(spine_guard, "check_src_portability", return_value=[]),
                mock.patch("subprocess.run", return_value=mock.Mock(stdout="")),
            ):
                rc_fail = spine_guard.cmd_check_drift(mock.Mock())
            self.assertEqual(rc_fail, 1)


if __name__ == "__main__":
    unittest.main()
