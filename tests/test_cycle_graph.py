"""Unit tests for cycle_graph.py scoped-worker plan, file locks, and verifier gates."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
CYCLE_GRAPH_PATH = (
    REPO_ROOT / ".agents" / "skills" / "cosmic-research-loop" / "scripts" / "cycle_graph.py"
)


def _load_cycle_graph():
    spec = importlib.util.spec_from_file_location("cycle_graph_mod", CYCLE_GRAPH_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cg = _load_cycle_graph()


class TestSprintPlanValidation(unittest.TestCase):
    def _valid_plan(self) -> dict:
        return {
            "cycle_id": "exp99_rung4_test",
            "sprint": 1,
            "previous_step": "Locked rubric for Rung 4",
            "plan": [
                {
                    "worker_id": "quantum_chemist",
                    "step": "Converge TS_F1_enol_OH_w1 saddle",
                    "allowed_files": [
                        "src/exp99_s1_f1.py",
                        "results/rung4_self_copying_loop/ts_f1_*.json",
                        "results/rung4_self_copying_loop/expert_board/sprint1_quantum_chemist.json",
                    ],
                    "acceptance_check": "python -m unittest tests/test_quantum_core.py",
                },
                {
                    "worker_id": "water_kinetics_physicist",
                    "step": "Compute microsolvated OH-(H2O)2 pKa and Eyring clocks",
                    "allowed_files": [
                        "src/exp99_s1_kinetics.py",
                        "results/rung4_self_copying_loop/kinetics_*.json",
                        "results/rung4_self_copying_loop/expert_board/sprint1_water_kinetics_physicist.json",
                    ],
                    "acceptance_check": "python src/exp99_s1_kinetics.py --verify",
                },
            ],
            "next_step": "Run safdi_blind_auditor on Sprint 1 outputs",
        }

    def test_valid_disjoint_sprint_plan_passes(self) -> None:
        errors = cg.validate_sprint_plan(self._valid_plan(), expected_sprint=1)
        self.assertEqual(errors, [])

    def test_missing_previous_or_next_step_fails(self) -> None:
        bad = self._valid_plan()
        bad["previous_step"] = ""
        bad["next_step"] = ""
        errors = cg.validate_sprint_plan(bad, expected_sprint=1)
        self.assertTrue(any("previous_step" in e for e in errors))
        self.assertTrue(any("next_step" in e for e in errors))

    def test_overlapping_allowed_files_between_workers_fails(self) -> None:
        bad = self._valid_plan()
        bad["plan"][1]["allowed_files"].append("src/exp99_s1_f1.py")
        errors = cg.validate_sprint_plan(bad, expected_sprint=1)
        self.assertTrue(any("overlap" in e.lower() for e in errors), errors)

    def test_glob_overlapping_concrete_file_fails(self) -> None:
        bad = self._valid_plan()
        bad["plan"][0]["allowed_files"] = ["src/*.py"]
        bad["plan"][1]["allowed_files"] = ["src/exp99_s1_kinetics.py"]
        errors = cg.validate_sprint_plan(bad, expected_sprint=1)
        self.assertTrue(any("overlap" in e.lower() for e in errors), errors)

    def test_absolute_or_parent_traversal_path_fails(self) -> None:
        bad = self._valid_plan()
        bad["plan"][0]["allowed_files"] = ["/tmp/escape.py", "../outside.py"]
        errors = cg.validate_sprint_plan(bad, expected_sprint=1)
        self.assertTrue(any("relative" in e.lower() or "traversal" in e.lower() for e in errors), errors)


class TestWorkerBriefAndFileLocks(unittest.TestCase):
    def test_worker_brief_inside_allowed_files_passes(self) -> None:
        plan_entry = {
            "worker_id": "quantum_chemist",
            "step": "Converge TS_F1",
            "allowed_files": [
                "src/exp99_s1_f1.py",
                "results/rung4_self_copying_loop/ts_f1_*.json",
            ],
            "acceptance_check": "python -m unittest tests/test_quantum_core.py",
        }
        brief = {
            "sprint": 1,
            "rung": 4,
            "expert_id": "quantum_chemist",
            "verdict": "PASS",
            "files_changed": [
                "src/exp99_s1_f1.py",
                "results/rung4_self_copying_loop/ts_f1_w1.json",
            ],
            "commands_run": ["python src/exp99_s1_f1.py"],
        }
        self.assertEqual(cg.validate_worker_brief(brief, plan_entry), [])

    def test_worker_brief_touching_unscoped_file_fails(self) -> None:
        plan_entry = {
            "worker_id": "quantum_chemist",
            "step": "Converge TS_F1",
            "allowed_files": ["src/exp99_s1_f1.py"],
            "acceptance_check": "pytest",
        }
        brief = {
            "sprint": 1,
            "expert_id": "quantum_chemist",
            "verdict": "PASS",
            "files_changed": ["src/quantum_core.py"],
            "commands_run": ["python src/exp99_s1_f1.py"],
        }
        errors = cg.validate_worker_brief(brief, plan_entry)
        self.assertTrue(any("allowed_files" in e for e in errors), errors)

    def test_worker_brief_missing_required_receipt_fields_fails(self) -> None:
        brief = {"sprint": 1, "expert_id": "quantum_chemist", "verdict": "PASS"}
        errors = cg.validate_worker_brief(brief, None)
        self.assertTrue(any("files_changed" in e for e in errors), errors)
        self.assertTrue(any("commands_run" in e for e in errors), errors)


class TestAuditorGateAndVetoBounce(unittest.TestCase):
    def test_auditor_brief_detects_pass_stale_and_veto(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            board = Path(td)
            now = time.time()

            # Missing file
            status, msg = cg.validate_auditor_brief(board, 1, min_mtime=now, cycle_id="exp99")
            self.assertEqual(status, "MISSING")

            # Stale file from older cycle with old mtime
            auditor_path = board / "sprint1_safdi_blind_auditor.json"
            auditor_path.write_text(
                json.dumps({"sprint": 1, "cycle_id": "exp20_old", "verdict": "PASS"}),
                encoding="utf-8",
            )
            os.utime(auditor_path, (now - 1000, now - 1000))
            status, msg = cg.validate_auditor_brief(board, 1, min_mtime=now, cycle_id="exp99")
            self.assertEqual(status, "STALE")

            # Fresh VETO_FIX_REQUIRED
            auditor_path.write_text(
                json.dumps(
                    {
                        "sprint": 1,
                        "cycle_id": "exp99",
                        "verdict": "VETO_FIX_REQUIRED",
                        "veto_bugs": ["Missing diffuse basis on OH-"],
                    }
                ),
                encoding="utf-8",
            )
            status, msg = cg.validate_auditor_brief(board, 1, min_mtime=now, cycle_id="exp99")
            self.assertEqual(status, "VETO")
            self.assertIn("diffuse basis", msg)

            # Fresh PASS_WITH_WARNINGS
            auditor_path.write_text(
                json.dumps(
                    {
                        "sprint": 1,
                        "cycle_id": "exp99",
                        "verdict": "PASS_WITH_WARNINGS",
                        "veto_bugs": [],
                    }
                ),
                encoding="utf-8",
            )
            status, msg = cg.validate_auditor_brief(board, 1, min_mtime=now, cycle_id="exp99")
            self.assertEqual(status, "PASS")

    def test_dual_veto_audit_bounces_to_build_on_veto_and_advances_on_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            state_dir = tmp / "state"
            board_dir = tmp / "results" / "rung4" / "expert_board"
            state_dir.mkdir(parents=True)
            board_dir.mkdir(parents=True)

            cycle_state_file = state_dir / "cycle_state.json"
            rubric_file = state_dir / "locked_rubric.json"
            plan_file = state_dir / "sprint_plan.json"
            rubric_file.write_text(
                json.dumps(
                    {
                        "rung": 4,
                        "independent_benchmarks": ["CCSD(T)"],
                        "pass_thresholds": {"mae_kcal_mol": 3.0},
                    }
                ),
                encoding="utf-8",
            )
            rubric_hash = cg.compute_rubric_sha256.__wrapped__(rubric_file) if hasattr(cg.compute_rubric_sha256, "__wrapped__") else None
            # Write initial cycle_state at DUAL_VETO_AUDIT
            now = time.time()
            cstate = {
                "status": "IN_PROGRESS",
                "cycle_id": "exp99_rung4_veto",
                "initial_rung": 4,
                "last_seen_rung": 4,
                "step": "DUAL_VETO_AUDIT",
                "current_sprint": 1,
                "sprints_completed": 0,
                "started_at_epoch": now,
                "sprint_started_epoch": now - 10,
                "last_verified_work_mtime": now - 5,
                "locked_rubric_sha256": "",
                "locked_rubric_rung": 4,
                "rejected_approaches": [],
            }
            cycle_state_file.write_text(json.dumps(cstate), encoding="utf-8")

            auditor_file = board_dir / "sprint1_safdi_blind_auditor.json"
            auditor_file.write_text(
                json.dumps(
                    {
                        "sprint": 1,
                        "cycle_id": "exp99_rung4_veto",
                        "verdict": "VETO_FIX_REQUIRED",
                        "veto_bugs": ["Sign error in Eyring barrier"],
                    }
                ),
                encoding="utf-8",
            )

            fake_pstate = {
                "active_rung": 4,
                "marathon_config": {
                    "min_sprints_per_run": 4,
                    "min_active_minutes": 55,
                    "wrapup_cap_minutes": 75,
                },
                "rungs": [{"rung": 4, "required_scorecard": "results/rung4/scorecard.json"}],
            }

            with (
                mock.patch.object(cg, "REPO_ROOT", tmp),
                mock.patch.object(cg, "CYCLE_STATE_PATH", cycle_state_file),
                mock.patch.object(cg, "LOCKED_RUBRIC_PATH", rubric_file),
                mock.patch.object(cg, "SPRINT_PLAN_PATH", plan_file),
                mock.patch.object(cg.spine_guard, "load_state", return_value=fake_pstate),
                mock.patch.object(cg.spine_guard, "cmd_check_drift", return_value=0),
                mock.patch.object(cg.spine_guard, "is_stall_circuit_breaker_tripped", return_value=(False, "")),
            ):
                rc = cg.cmd_advance()
                self.assertEqual(rc, 1)
                after_veto = json.loads(cycle_state_file.read_text(encoding="utf-8"))
                self.assertEqual(after_veto["step"], "BUILD_OR_FIX")
                self.assertEqual(after_veto["sprints_completed"], 0)
                self.assertEqual(after_veto["current_sprint"], 1)

                # Now simulate auditor passing after fix
                after_veto["step"] = "DUAL_VETO_AUDIT"
                cycle_state_file.write_text(json.dumps(after_veto), encoding="utf-8")
                auditor_file.write_text(
                    json.dumps(
                        {
                            "sprint": 1,
                            "cycle_id": "exp99_rung4_veto",
                            "verdict": "PASS",
                            "veto_bugs": [],
                        }
                    ),
                    encoding="utf-8",
                )
                rc2 = cg.cmd_advance()
                self.assertEqual(rc2, 0)
                after_pass = json.loads(cycle_state_file.read_text(encoding="utf-8"))
                self.assertEqual(after_pass["sprints_completed"], 1)
                self.assertEqual(after_pass["current_sprint"], 2)
                self.assertEqual(after_pass["step"], "BUILD_OR_FIX")

    def test_build_or_fix_enforces_sprint_plan_and_worker_file_locks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            state_dir = tmp / "state"
            src_dir = tmp / "src"
            board_dir = tmp / "results" / "rung4" / "expert_board"
            state_dir.mkdir(parents=True)
            src_dir.mkdir(parents=True)
            board_dir.mkdir(parents=True)

            cycle_state_file = state_dir / "cycle_state.json"
            rubric_file = state_dir / "locked_rubric.json"
            plan_file = state_dir / "sprint_plan.json"
            rubric_file.write_text(
                json.dumps(
                    {
                        "rung": 4,
                        "independent_benchmarks": ["CCSD(T)"],
                        "pass_thresholds": {"mae_kcal_mol": 3.0},
                    }
                ),
                encoding="utf-8",
            )
            work_file = src_dir / "exp99_s1_f1.py"
            work_file.write_text("# fresh work\n", encoding="utf-8")
            now = time.time()
            cycle_state_file.write_text(
                json.dumps(
                    {
                        "status": "IN_PROGRESS",
                        "cycle_id": "exp99_rung4_build",
                        "initial_rung": 4,
                        "last_seen_rung": 4,
                        "step": "BUILD_OR_FIX",
                        "current_sprint": 1,
                        "sprints_completed": 0,
                        "started_at_epoch": now - 60,
                        "sprint_started_epoch": now - 30,
                        "last_verified_work_mtime": now - 60,
                        "locked_rubric_sha256": "",
                        "locked_rubric_rung": 4,
                        "rejected_approaches": [],
                    }
                ),
                encoding="utf-8",
            )
            fake_pstate = {
                "active_rung": 4,
                "marathon_config": {
                    "min_sprints_per_run": 4,
                    "min_active_minutes": 55,
                    "wrapup_cap_minutes": 75,
                },
                "rungs": [{"rung": 4, "required_scorecard": "results/rung4/scorecard.json"}],
            }

            with (
                mock.patch.object(cg, "REPO_ROOT", tmp),
                mock.patch.object(cg, "CYCLE_STATE_PATH", cycle_state_file),
                mock.patch.object(cg, "LOCKED_RUBRIC_PATH", rubric_file),
                mock.patch.object(cg, "SPRINT_PLAN_PATH", plan_file),
                mock.patch.object(cg.spine_guard, "load_state", return_value=fake_pstate),
            ):
                # 1. Missing sprint_plan.json -> blocked
                self.assertEqual(cg.cmd_advance(), 1)

                # 2. Write valid sprint_plan.json, but worker edits out-of-scope file -> blocked
                plan_file.write_text(
                    json.dumps(
                        {
                            "cycle_id": "exp99_rung4_build",
                            "sprint": 1,
                            "previous_step": "Locked rubric",
                            "plan": [
                                {
                                    "worker_id": "quantum_chemist",
                                    "step": "Run TS_F1",
                                    "allowed_files": ["src/exp99_s1_f1.py"],
                                    "acceptance_check": "python src/exp99_s1_f1.py",
                                }
                            ],
                            "next_step": "Blind audit Sprint 1",
                        }
                    ),
                    encoding="utf-8",
                )
                worker_brief = board_dir / "sprint1_quantum_chemist.json"
                worker_brief.write_text(
                    json.dumps(
                        {
                            "cycle_id": "exp99_rung4_build",
                            "sprint": 1,
                            "expert_id": "quantum_chemist",
                            "verdict": "PASS",
                            "files_changed": ["src/quantum_core.py"],
                            "commands_run": ["python src/exp99_s1_f1.py"],
                        }
                    ),
                    encoding="utf-8",
                )
                self.assertEqual(cg.cmd_advance(), 1)

                # 3. Worker stays strictly inside allowed_files -> advances to DUAL_VETO_AUDIT
                worker_brief.write_text(
                    json.dumps(
                        {
                            "cycle_id": "exp99_rung4_build",
                            "sprint": 1,
                            "expert_id": "quantum_chemist",
                            "verdict": "PASS",
                            "files_changed": ["src/exp99_s1_f1.py"],
                            "commands_run": ["python src/exp99_s1_f1.py"],
                        }
                    ),
                    encoding="utf-8",
                )
                self.assertEqual(cg.cmd_advance(), 0)
                after = json.loads(cycle_state_file.read_text(encoding="utf-8"))
                self.assertEqual(after["step"], "DUAL_VETO_AUDIT")


class TestDiskDiffAtomicAndLocking(unittest.TestCase):
    def test_disk_diff_catches_unreported_out_of_scope_edit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            state_dir = tmp / "state"
            src_dir = tmp / "src"
            board_dir = tmp / "results" / "rung4" / "expert_board"
            state_dir.mkdir(parents=True)
            src_dir.mkdir(parents=True)
            board_dir.mkdir(parents=True)

            cycle_state_file = state_dir / "cycle_state.json"
            rubric_file = state_dir / "locked_rubric.json"
            plan_file = state_dir / "sprint_plan.json"
            lock_file = state_dir / ".marathon.lock"
            rubric_file.write_text(
                json.dumps(
                    {
                        "rung": 4,
                        "independent_benchmarks": ["CCSD(T)"],
                        "pass_thresholds": {"mae_kcal_mol": 3.0},
                    }
                ),
                encoding="utf-8",
            )

            now = time.time()
            # Previous-sprint file (older than last_verified_work_mtime -> must be ignored)
            old_file = src_dir / "old_sprint_file.py"
            old_file.write_text("# old\n", encoding="utf-8")
            os.utime(old_file, (now - 120, now - 120))

            # Allowed file + secret out-of-scope file modified during THIS sprint
            (src_dir / "exp99_s1_f1.py").write_text("# ok\n", encoding="utf-8")
            secret_edit = src_dir / "quantum_core.py"
            secret_edit.write_text("# sneaky edit\n", encoding="utf-8")

            cycle_state_file.write_text(
                json.dumps(
                    {
                        "status": "IN_PROGRESS",
                        "cycle_id": "exp99_rung4_disk",
                        "initial_rung": 4,
                        "last_seen_rung": 4,
                        "step": "BUILD_OR_FIX",
                        "current_sprint": 1,
                        "sprints_completed": 0,
                        "started_at_epoch": now - 60,
                        "sprint_started_epoch": now - 30,
                        "last_verified_work_mtime": now - 60,
                        "locked_rubric_sha256": "",
                        "locked_rubric_rung": 4,
                        "rejected_approaches": [],
                    }
                ),
                encoding="utf-8",
            )
            plan_file.write_text(
                json.dumps(
                    {
                        "cycle_id": "exp99_rung4_disk",
                        "sprint": 1,
                        "previous_step": "Locked rubric",
                        "plan": [
                            {
                                "worker_id": "quantum_chemist",
                                "step": "Run TS_F1",
                                "allowed_files": ["src/exp99_s1_f1.py"],
                                "acceptance_check": "python src/exp99_s1_f1.py",
                            }
                        ],
                        "next_step": "Blind audit Sprint 1",
                    }
                ),
                encoding="utf-8",
            )
            # Worker lies in its brief and omits src/quantum_core.py!
            (board_dir / "sprint1_quantum_chemist.json").write_text(
                json.dumps(
                    {
                        "cycle_id": "exp99_rung4_disk",
                        "sprint": 1,
                        "expert_id": "quantum_chemist",
                        "verdict": "PASS",
                        "files_changed": ["src/exp99_s1_f1.py"],
                        "commands_run": ["python src/exp99_s1_f1.py"],
                    }
                ),
                encoding="utf-8",
            )
            fake_pstate = {
                "active_rung": 4,
                "marathon_config": {
                    "min_sprints_per_run": 4,
                    "min_active_minutes": 55,
                    "wrapup_cap_minutes": 75,
                },
                "rungs": [{"rung": 4, "required_scorecard": "results/rung4/scorecard.json"}],
            }

            with (
                mock.patch.object(cg, "REPO_ROOT", tmp),
                mock.patch.object(cg, "CYCLE_STATE_PATH", cycle_state_file),
                mock.patch.object(cg, "LOCKED_RUBRIC_PATH", rubric_file),
                mock.patch.object(cg, "SPRINT_PLAN_PATH", plan_file),
                mock.patch.object(cg, "MARATHON_LOCK_PATH", lock_file),
                mock.patch.object(cg.spine_guard, "load_state", return_value=fake_pstate),
            ):
                # Blocked because src/quantum_core.py was modified on disk outside allowed_files
                self.assertEqual(cg.cmd_advance(), 1)

                # Once the out-of-scope file is reverted (older mtime / removed), advance succeeds
                secret_edit.unlink()
                self.assertEqual(cg.cmd_advance(), 0)

    def test_atomic_write_text_replaces_cleanly_without_leftover_temps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "cycle_state.json"
            cg.atomic_write_text(target, '{"status": "IDLE"}\n')
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"status": "IDLE"})
            self.assertEqual([p.name for p in Path(td).iterdir()], ["cycle_state.json"])

    def test_nonblocking_flock_rejects_concurrent_holder(self) -> None:
        import fcntl

        with tempfile.TemporaryDirectory() as td:
            lock_file = Path(td) / ".marathon.lock"
            with mock.patch.object(cg, "MARATHON_LOCK_PATH", lock_file):
                with lock_file.open("a") as holder:
                    fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with self.assertRaises(BlockingIOError):
                        with cg.marathon_state_lock():
                            pass
                    fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
                # Once released, acquiring succeeds cleanly
                with cg.marathon_state_lock():
                    pass

    def test_cmd_init_blocks_overlapping_active_marathon_unless_forced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            state_dir = tmp / "state"
            state_dir.mkdir(parents=True)
            cycle_state_file = state_dir / "cycle_state.json"
            lock_file = state_dir / ".marathon.lock"
            now = time.time()
            cycle_state_file.write_text(
                json.dumps(
                    {
                        "status": "IN_PROGRESS",
                        "cycle_id": "exp98_active_run",
                        "step": "BUILD_OR_FIX",
                        "started_at_epoch": now - 600,  # 10 min ago -> active!
                    }
                ),
                encoding="utf-8",
            )
            fake_pstate = {
                "active_rung": 4,
                "dead_ends": [],
                "marathon_config": {
                    "min_sprints_per_run": 4,
                    "min_active_minutes": 55,
                    "wrapup_cap_minutes": 75,
                },
                "rungs": [{"rung": 4, "required_scorecard": "results/rung4/scorecard.json"}],
            }
            with (
                mock.patch.object(cg, "REPO_ROOT", tmp),
                mock.patch.object(cg, "CYCLE_STATE_PATH", cycle_state_file),
                mock.patch.object(cg, "LOCKED_RUBRIC_PATH", state_dir / "locked_rubric.json"),
                mock.patch.object(cg, "SPRINT_PLAN_PATH", state_dir / "sprint_plan.json"),
                mock.patch.object(cg, "BRIEFING_PATH", state_dir / "latest_briefing.md"),
                mock.patch.object(cg, "MARATHON_LOCK_PATH", lock_file),
                mock.patch.object(cg.spine_guard, "load_state", return_value=fake_pstate),
            ):
                # Refuses to clobber active marathon without force
                self.assertEqual(cg.cmd_init("exp99_overlap_attempt"), 1)
                still = json.loads(cycle_state_file.read_text(encoding="utf-8"))
                self.assertEqual(still["cycle_id"], "exp98_active_run")

                # Explicit force=True overrides
                self.assertEqual(cg.cmd_init("exp99_forced_override", force=True), 0)
                replaced = json.loads(cycle_state_file.read_text(encoding="utf-8"))
                self.assertEqual(replaced["cycle_id"], "exp99_forced_override")


if __name__ == "__main__":
    unittest.main()
