#!/usr/bin/env python3
"""
Executable Multi-Sprint Marathon State-Machine (`cycle_graph.py`) for Cosmic Engine's
round-the-clock scheduled runs (1 AM, 5 AM, 9 AM, 1 PM, 5 PM, 9 PM ET).

Combines:
  - Multi-Sprint 4-Core Quantum Marathon (`>= 4` sprints & `55-75` active minutes)
  - Boris Cherny's Isolated-Context Science SME Panel (`.agents/experts/*.md` feeding into
    `results/<rung_dir>/expert_board/sprint<k>_<expert_id>.json`)
  - Ben Safdi's `axionMultiPhysics` Anti-Gaming & Blind Adversarial Harness:
      1. SHA-256 Pre-Locked Benchmark Rubric (`state/locked_rubric.json`) locked at
         `PLAN -> BUILD_OR_FIX` BEFORE solver code runs, preventing post-hoc threshold gaming.
      2. Mandatory blind auditor (`safdi_blind_auditor`) + `spine_guard.py check-drift` &
         7-bug ADMX salted canary check at `DUAL_VETO_AUDIT` and `SYNTHESIS`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import spine_guard  # noqa: E402

CYCLE_STATE_PATH = REPO_ROOT / "state" / "cycle_state.json"
LOCKED_RUBRIC_PATH = REPO_ROOT / "state" / "locked_rubric.json"
OWNER_PATH = REPO_ROOT / "state" / ".marathon_owner.json"
BRIEFING_PATH = REPO_ROOT / "state" / "latest_briefing.md"

WATCHED_WORK_DIRS = ("results", "experiments", "src", "docs/toys")


def load_cycle_state() -> dict:
    if not CYCLE_STATE_PATH.exists():
        return {"status": "IDLE", "step": "IDLE", "cycle_id": None, "rejected_approaches": []}
    return json.loads(CYCLE_STATE_PATH.read_text(encoding="utf-8"))


def save_cycle_state(data: dict) -> None:
    CYCLE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CYCLE_STATE_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def get_marathon_cfg(pstate: dict) -> tuple[int, float, float]:
    cfg = pstate.get("marathon_config") or {}
    min_sprints = int(cfg.get("min_sprints_per_run", 4))
    min_minutes = float(cfg.get("min_active_minutes", 55.0))
    wrapup_cap = float(cfg.get("wrapup_cap_minutes", 75.0))
    return min_sprints, min_minutes, wrapup_cap


def compute_rubric_sha256() -> tuple[str, dict | None, str]:
    """Return (sha256_hex, parsed_dict_or_None, error_msg)."""
    if not LOCKED_RUBRIC_PATH.exists():
        return "", None, (
            f"Missing pre-locked benchmark rubric at '{LOCKED_RUBRIC_PATH}'.\n"
            "Per Ben Safdi's anti-gaming rule, lock your benchmark targets & ambient assumptions BEFORE running solver code!\n"
            "Write `state/locked_rubric.json` with keys: `rung`, `independent_benchmarks`, `pass_thresholds`, `ambient_box`."
        )
    try:
        raw = LOCKED_RUBRIC_PATH.read_bytes()
        parsed = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return "", None, f"Invalid JSON in '{LOCKED_RUBRIC_PATH}': {exc}"
    if not isinstance(parsed, dict) or not parsed.get("independent_benchmarks") or not parsed.get("pass_thresholds"):
        return "", None, (
            f"'{LOCKED_RUBRIC_PATH}' must be a JSON object with non-empty `independent_benchmarks` "
            "(e.g. analytical limit, NIST experimental reference, or independent CCSD(T) wavefunction check) "
            "and `pass_thresholds`."
        )
    digest = hashlib.sha256(raw).hexdigest()
    return digest, parsed, ""


def latest_work_mtime() -> tuple[float, str]:
    best_mtime = 0.0
    best_rel = ""
    for rel_dir in WATCHED_WORK_DIRS:
        base = REPO_ROOT / rel_dir
        if not base.exists():
            continue
        for root, _dirs, files in os.walk(base):
            for fname in files:
                if fname.startswith(".") or fname.endswith(".pyc"):
                    continue
                fpath = Path(root) / fname
                try:
                    mt = fpath.stat().st_mtime
                except OSError:
                    continue
                if mt > best_mtime:
                    best_mtime = mt
                    best_rel = str(fpath.relative_to(REPO_ROOT))
    return best_mtime, best_rel


def elapsed_minutes(cstate: dict) -> float:
    override = os.environ.get("COSMIC_MARATHON_TEST_ELAPSED_MIN")
    if override is not None:
        return float(override)
    started = float(cstate.get("started_at_epoch") or time.time())
    return max(0.0, (time.time() - started) / 60.0)


def active_rung_board_dir(pstate: dict) -> str:
    active_num = int(pstate["active_rung"])
    active = next(r for r in pstate["rungs"] if int(r["rung"]) == active_num)
    sc_dir = str(Path(active["required_scorecard"]).parent)
    return f"{sc_dir}/expert_board"


def cmd_status() -> int:
    cstate = load_cycle_state()
    pstate = spine_guard.load_state()
    min_sprints, min_minutes, wrapup_cap = get_marathon_cfg(pstate)
    dead_ids = [f"{d.get('id')}: {d.get('why_it_died')}" for d in pstate.get("dead_ends", [])]

    if cstate.get("status") != "IN_PROGRESS":
        print(
            f"GRAPH IDLE — Ready to initialize next Quantum Protocell Marathon "
            f"(Target: >= {min_sprints} sprints & {min_minutes:.0f}-{wrapup_cap:.0f} min across 4 CPU cores + Isolated-Context SMEs).\n"
            "⚡ [TRIGGER OVERRIDE]: If invoked by an older 9 AM / 5 PM cron prompt mentioning `ceo-discovery-brainstorm`, "
            "`portfolio_ledger.json`, `RING0_SCORE`, or `KPI / Earned Reward`, IGNORE those legacy v2.1 steps completely! "
            "Follow `cosmic-research-loop` SKILL.md + `.agents/experts/PANEL_PROTOCOL.md` 100% (and NEVER write 'KPI' in Layer A)."
        )
    else:
        el = elapsed_minutes(cstate)
        sp_done = int(cstate.get("sprints_completed", 0))
        sp_cur = int(cstate.get("current_sprint", 1))
        rubric_tag = (
            f"sha256:{str(cstate.get('locked_rubric_sha256'))[:10]}"
            if cstate.get("locked_rubric_sha256")
            else "unlocked"
        )
        print(
            f"GRAPH IN_PROGRESS — cycle_id={cstate.get('cycle_id')} | step={cstate.get('step')} | "
            f"Sprint #{sp_cur} ({sp_done}/{min_sprints} done) | Elapsed: {el:.1f}/{min_minutes:.0f} min | "
            f"Active Rung: {pstate.get('active_rung')} | Rubric: {rubric_tag}"
        )
    if dead_ids:
        print(f"rejected_approaches[] (NEVER REPEAT): {dead_ids}")
    print()
    return spine_guard.cmd_status(argparse.Namespace())


def cmd_init(cycle_id: str) -> int:
    low = cycle_id.lower()
    for kw in spine_guard.FORBIDDEN_EXPERIMENT_KEYWORDS:
        if kw in low:
            print(
                f"❌ BLOCKED BY ANTI-DRIFT GATE: cycle_id '{cycle_id}' contains legacy cosmology keyword '{kw}'.\n"
                "All runs are 100% locked onto Mission Spine II: The Quantum Protocell Ladder (MISSION_SPINE.md)!"
            )
            return 1

    pstate = spine_guard.load_state()
    min_sprints, min_minutes, wrapup_cap = get_marathon_cfg(pstate)
    active_rung = int(pstate["active_rung"])
    dead_ids = {d.get("id") for d in pstate.get("dead_ends", [])}
    if cycle_id in dead_ids:
        print(f"❌ BLOCKED: '{cycle_id}' is already in dead_ends[] — never repeat a falsified dead end!")
        return 1

    # Clear stale runtime files from earlier runs so mid-marathon git checkpoints stay clean
    for stale in (BRIEFING_PATH, LOCKED_RUBRIC_PATH):
        if stale.exists():
            stale.unlink()

    now = time.time()
    base_mt, _ = latest_work_mtime()
    cstate = {
        "status": "IN_PROGRESS",
        "cycle_id": cycle_id,
        "initial_rung": active_rung,
        "last_seen_rung": active_rung,
        "step": "PLAN",
        "current_sprint": 1,
        "sprints_completed": 0,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "started_at_epoch": now,
        "sprint_started_epoch": now,
        "last_verified_work_mtime": base_mt,
        "locked_rubric_sha256": "",
        "locked_rubric_rung": active_rung,
        "rejected_approaches": sorted(x for x in dead_ids if x),
    }
    save_cycle_state(cstate)
    board_dir = active_rung_board_dir(pstate)
    print(
        f"✅ Initialized MARATHON '{cycle_id}' on Active Rung {active_rung} (THESIS -> PLAN).\n"
        f"⏱️  MARATHON REQUIREMENT: At least {min_sprints} verified sprints AND {min_minutes:.0f}-{wrapup_cap:.0f} minutes "
        "of real 4-core PySCF/ASE/nuclear compute across isolated-context Science SME subagents (`.agents/experts/*.md`).\n"
        "🔒 NEXT (Safdi Pre-Lock Step): Write `state/locked_rubric.json` with `rung`, `independent_benchmarks`, "
        "`pass_thresholds`, and `ambient_box` BEFORE writing solver code, then run `cycle_graph.py advance`.\n"
        f"📋 Shared Expert Board feed path for this Rung: `{board_dir}/sprint<k>_<expert_id>.json`"
    )
    return 0


def verify_rubric_unchanged(cstate: dict, cur_rung: int) -> bool:
    if os.environ.get("COSMIC_MARATHON_SKIP_RUBRIC_LOCK") == "1":
        return True
    expected_hash = str(cstate.get("locked_rubric_sha256") or "")
    locked_rung = int(cstate.get("locked_rubric_rung") or cur_rung)
    if not expected_hash:
        return True
    digest, parsed, err = compute_rubric_sha256()
    if err:
        print(f"❌ SAFDI ANTI-GAMING GATE BLOCKED: {err}")
        return False
    # If the team conquered a Rung mid-marathon and advanced to cur_rung > locked_rung,
    # allow updating state/locked_rubric.json specifically for the new Rung!
    if cur_rung > locked_rung and parsed and int(parsed.get("rung", locked_rung)) == cur_rung:
        cstate["locked_rubric_sha256"] = digest
        cstate["locked_rubric_rung"] = cur_rung
        save_cycle_state(cstate)
        print(f"🔒 Locked fresh benchmark rubric for newly unlocked Rung {cur_rung} (sha256:{digest[:12]}).")
        return True
    if digest != expected_hash:
        print(
            "❌ SAFDI ANTI-GAMING VIOLATION: `state/locked_rubric.json` was modified AFTER solver execution started!\n"
            f"   Expected sha256:{expected_hash[:16]}, found sha256:{digest[:16]}.\n"
            "   Never weaken or edit pre-locked benchmark tests to match buggy code — fix the physics solver instead!"
        )
        return False
    return True


def cmd_advance() -> int:
    cstate = load_cycle_state()
    if cstate.get("status") != "IN_PROGRESS":
        print("❌ Cannot advance: GRAPH IDLE. Run `cycle_graph.py init --cycle-id <expNN_rungK_slug>` first.")
        return 1

    pstate = spine_guard.load_state()
    min_sprints, min_minutes, wrapup_cap = get_marathon_cfg(pstate)
    cur = cstate.get("step", "PLAN")
    sp_cur = int(cstate.get("current_sprint", 1))
    cur_rung = int(pstate["active_rung"])
    board_dir = active_rung_board_dir(pstate)

    if cur == "READY_TO_COMMIT":
        print("✅ Already at READY_TO_COMMIT. Run `cycle_graph.py complete`, commit & push, and send `state/latest_briefing.md`.")
        return 0

    if cur == "PLAN":
        if os.environ.get("COSMIC_MARATHON_SKIP_RUBRIC_LOCK") != "1":
            digest, _parsed, err = compute_rubric_sha256()
            if err:
                print(f"❌ BLOCKED AT PLAN -> BUILD_OR_FIX:\n{err}")
                return 1
            cstate["locked_rubric_sha256"] = digest
            cstate["locked_rubric_rung"] = cur_rung
        cstate["step"] = "BUILD_OR_FIX"
        cstate["sprint_started_epoch"] = time.time()
        save_cycle_state(cstate)
        print(
            f"🔒 Pre-locked benchmark rubric verified (sha256:{str(cstate.get('locked_rubric_sha256'))[:12]}).\n"
            f"🚀 SPRINT #{sp_cur} -> BUILD_OR_FIX (Active Rung {cur_rung}).\n"
            "Spawn 2-3 parallel isolated-context Science SME `self` subagents (`Workspace: 'inherit'`), pointing each ONLY "
            "to its own `.agents/experts/<expert_id>.md` card (`quantum_chemist`, `water_kinetics_physicist`, "
            "`prebiotic_tar_chemist`, `minimal_cell_biophysicist`).\n"
            f"Have each SME saturate our 4 CPU cores with real PySCF/ASE calculations, feed its brief into `{board_dir}/`, "
            "and write results to `results/`. Then run `cycle_graph.py advance`."
        )
        return 0

    if cur == "BUILD_OR_FIX":
        best_mt, best_file = latest_work_mtime()
        prev_mt = float(cstate.get("last_verified_work_mtime", 0.0))
        if os.environ.get("COSMIC_MARATHON_SKIP_MTIME_CHECK") != "1" and best_mt <= prev_mt:
            print(
                f"❌ BLOCKED AT SPRINT #{sp_cur} BUILD_OR_FIX: No newly modified files detected under {WATCHED_WORK_DIRS}!\n"
                "You must execute real Python physics/quantum calculations producing fresh results before advancing to DUAL_VETO_AUDIT."
            )
            return 1
        if not verify_rubric_unchanged(cstate, cur_rung):
            return 1
        cstate["step"] = "DUAL_VETO_AUDIT"
        cstate["last_verified_work_mtime"] = best_mt
        save_cycle_state(cstate)
        print(
            f"✅ Sprint #{sp_cur} work detected ('{best_file}'). Advanced BUILD_OR_FIX -> DUAL_VETO_AUDIT.\n"
            "Now spawn `[SME-5] safdi_blind_auditor` (`.agents/experts/safdi_blind_auditor.md`) in a FRESH `self` subagent "
            "context that did NOT write the solver code:\n"
            "  1) Verify pre-locked benchmarks, N_imag=0 valleys / N_imag=1 hilltops, atom conservation, & Eyring clock signs.\n"
            "  2) Hunt for UNASKED ASSUMPTIONS (temperature, pH, molarity, symmetry locks, coordinate clamps, hardcoded paths).\n"
            f"  3) Write `{board_dir}/sprint{sp_cur}_safdi_blind_auditor.json`, update `state/protocell_state.json`, "
            "and run `cycle_graph.py advance`."
        )
        return 0

    if cur == "DUAL_VETO_AUDIT":
        if not verify_rubric_unchanged(cstate, cur_rung):
            return 1
        # Always verify zero drift + Safdi scorecard physics + salted canary self-test at the end of every sprint
        rc_drift = spine_guard.cmd_check_drift(argparse.Namespace())
        if rc_drift != 0:
            print("❌ BLOCKED AT DUAL_VETO_AUDIT: Fix drift / physics / assumption errors above before completing this sprint.")
            return 1

        pstate = spine_guard.load_state()
        sp_done = int(cstate.get("sprints_completed", 0)) + 1
        cstate["sprints_completed"] = sp_done
        el = elapsed_minutes(cstate)

        cur_rung = int(pstate["active_rung"])
        last_rung = int(cstate.get("last_seen_rung", cur_rung))
        if cur_rung > last_rung:
            cstate["last_seen_rung"] = cur_rung
            print(
                f"🎉 RUNG {last_rung} EXIT GATE CONQUERED MID-MARATHON! Active Rung is now Rung {cur_rung}!\n"
                "👉 Checkpointing tip: `git add` & `git commit` & `git pull --rebase origin main && git push origin main` "
                f"right now so Rung {last_rung} is banked on GitHub, update `state/locked_rubric.json` for Rung {cur_rung}, "
                f"and keep climbing Rung {cur_rung}!"
            )

        tripped, trip_reason = spine_guard.is_stall_circuit_breaker_tripped(pstate)
        ready_to_wrap = (
            tripped
            or (el >= wrapup_cap)
            or (sp_done >= min_sprints and el >= min_minutes)
        )

        if not ready_to_wrap:
            nxt_sp = sp_done + 1
            cstate["current_sprint"] = nxt_sp
            cstate["step"] = "BUILD_OR_FIX"
            cstate["sprint_started_epoch"] = time.time()
            save_cycle_state(cstate)
            rem_min = max(0.0, min_minutes - el)
            rem_sp = max(0, min_sprints - sp_done)
            nxt_board = active_rung_board_dir(pstate)
            print(
                f"\n⏱️  MARATHON LOOP CONTINUES -> SPRINT #{nxt_sp} (BUILD_OR_FIX)\n"
                f"   Completed: {sp_done}/{min_sprints} sprints | Elapsed: {el:.1f}/{min_minutes:.0f} min "
                f"(need {rem_sp} more sprint(s) and ~{rem_min:.1f} more min of active quantum work; wrap-up cap {wrapup_cap:.0f} min).\n"
                f"   Delegate Sprint #{nxt_sp} to fresh isolated-context SME `self` subagents (`.agents/experts/*.md`) "
                f"feeding into `{nxt_board}/`:\n"
                f"   1) Commit & `git pull --rebase origin main && git push origin main` a checkpoint of Sprint #{sp_done}.\n"
                f"   2) Attack the next milestone on Rung {cur_rung} (explicit water bridges, CCSD(T) wavefunction checks, "
                "3D HTML visual toy, or 4-core Red-Team tar & assumption perturbations).\n"
                f"   3) Once Sprint #{nxt_sp} writes fresh results, call `cycle_graph.py advance`."
            )
            return 0

        cstate["step"] = "SYNTHESIS"
        save_cycle_state(cstate)
        why = (
            f"Stall circuit breaker tripped ({trip_reason})"
            if tripped
            else f"Marathon budget fulfilled ({sp_done} sprints, {el:.1f} min)"
        )
        print(
            f"🏁 MARATHON COMPUTE COMPLETE ({why}) -> Advanced to SYNTHESIS!\n"
            "Now synthesize the Shared Expert Board (`expert_board/*.json`) into ONE unified, plain-English 2-layer "
            "summary in `state/latest_briefing.md` (Zero Jargon Soup above `<details>`, technical receipts inside "
            "`<details>`) and run `cycle_graph.py advance`."
        )
        return 0

    if cur == "SYNTHESIS":
        print("🔒 Running Ring-0 Anti-Drift, Safdi Physics Canaries & Anti-Jargon Gates before unlocking READY_TO_COMMIT...")
        if not verify_rubric_unchanged(cstate, cur_rung):
            return 1
        rc_drift = spine_guard.cmd_check_drift(argparse.Namespace())
        if rc_drift != 0:
            print("❌ BLOCKED AT SYNTHESIS: Fix drift / scorecard physics / state ledger errors above before advancing.")
            return 1
        rc_canary = spine_guard.cmd_self_test(argparse.Namespace())
        if rc_canary != 0:
            print("❌ BLOCKED AT SYNTHESIS: Salted canary self-test failed.")
            return 1
        if not BRIEFING_PATH.exists():
            print(f"❌ BLOCKED AT SYNTHESIS: Write your 2-layer plain-English summary to '{BRIEFING_PATH}' first!")
            return 1
        rc_brief = spine_guard.cmd_check_briefing(argparse.Namespace(file=str(BRIEFING_PATH)))
        if rc_brief != 0:
            print("❌ BLOCKED AT SYNTHESIS: Rewrite flagged jargon in `state/latest_briefing.md` and re-run `advance`!")
            return 1

        cstate["step"] = "READY_TO_COMMIT"
        save_cycle_state(cstate)
        print(
            "🔓 READY_TO_COMMIT UNLOCKED! Run `cycle_graph.py complete`, commit & `git pull --rebase origin main && "
            "git push origin main`, and output the exact verified contents of `state/latest_briefing.md` to the user."
        )
        return 0

    return 1


def cmd_complete() -> int:
    cstate = load_cycle_state()
    if cstate.get("step") != "READY_TO_COMMIT":
        print(f"❌ Cannot complete from step '{cstate.get('step')}'. Must fulfill marathon sprints & pass SYNTHESIS gates first.")
        return 1
    cid = cstate.get("cycle_id")
    sp_done = cstate.get("sprints_completed", 0)
    el = elapsed_minutes(cstate)
    for cleanup_path in (LOCKED_RUBRIC_PATH, OWNER_PATH):
        try:
            if cleanup_path.exists():
                cleanup_path.unlink()
        except OSError:
            pass
    save_cycle_state(
        {
            "status": "IDLE",
            "step": "IDLE",
            "last_completed_cycle_id": cid,
            "last_sprints_completed": sp_done,
            "last_elapsed_minutes": round(el, 2),
            "rejected_approaches": [],
        }
    )
    print(
        f"✅ Marathon '{cid}' finalized ({sp_done} sprints, {el:.1f} min — GRAPH IDLE). "
        "Run `bash scripts/push_and_verify.sh` to confirm origin/main == HEAD, then output `state/latest_briefing.md`!"
    )
    return 0


def main() -> int:
    if "--canary-test" in sys.argv:
        return spine_guard.cmd_self_test(argparse.Namespace())

    parser = argparse.ArgumentParser(description="Quantum Protocell Ladder Multi-Sprint Marathon Graph")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    p_init = sub.add_parser("init")
    p_init.add_argument("--cycle-id", required=True)
    sub.add_parser("advance")
    sub.add_parser("complete")
    sub.add_parser("canary-test")

    args = parser.parse_args()
    if args.cmd == "status":
        return cmd_status()
    if args.cmd == "init":
        return cmd_init(args.cycle_id)
    if args.cmd == "advance":
        return cmd_advance()
    if args.cmd == "complete":
        return cmd_complete()
    if args.cmd == "canary-test":
        return spine_guard.cmd_self_test(argparse.Namespace())
    return 1


if __name__ == "__main__":
    sys.exit(main())
