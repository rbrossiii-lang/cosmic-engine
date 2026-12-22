#!/usr/bin/env python3
"""
Executable Multi-Sprint Marathon State-Machine (`cycle_graph.py`) for Cosmic Engine's
round-the-clock scheduled runs (1 AM, 5 AM, 9 AM, 1 PM, 5 PM, 9 PM ET).

Eliminates "5-minute one-and-done" runs and enforces deep productive quantum compute:
  1. Boots straight into Mission Spine II: The Quantum Protocell Ladder (Rungs 1..6).
  2. Rejects off-topic cosmology/CMB/dark-energy cycle IDs at `init`.
  3. Drives a MULTI-SPRINT MARATHON LOOP across all 4 CPU cores & parallel `self` subagents:
       IDLE -> PLAN -> [BUILD_OR_FIX -> DUAL_VETO_AUDIT] x (4+ Sprints, >= 55 min) -> SYNTHESIS -> READY_TO_COMMIT -> IDLE
  4. Anti-Fake-Sprint Verification:
     `BUILD_OR_FIX -> DUAL_VETO_AUDIT` verifies that fresh files in `results/`, `src/`,
     `experiments/`, or `docs/toys/` were actually written/modified during the current sprint.
  5. Automatic Mid-Marathon Rung Climbing & Checkpointing:
     If a Rung Exit Gate passes in Sprint 2 (e.g., at minute 25), the run checkpoints to GitHub
     and immediately climbs straight into the NEXT Rung in Sprint 3 instead of quitting early!
  6. Hard Ring-0 Exit Gates (`SYNTHESIS -> READY_TO_COMMIT`):
     Requires BOTH `spine_guard.py check-drift` == 0 AND `spine_guard.py check-briefing` == 0.
"""

from __future__ import annotations

import argparse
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


def cmd_status() -> int:
    cstate = load_cycle_state()
    pstate = spine_guard.load_state()
    min_sprints, min_minutes, wrapup_cap = get_marathon_cfg(pstate)
    dead_ids = [f"{d.get('id')}: {d.get('why_it_died')}" for d in pstate.get("dead_ends", [])]

    if cstate.get("status") != "IN_PROGRESS":
        print(
            f"GRAPH IDLE — Ready to initialize next Quantum Protocell Marathon "
            f"(Target: >= {min_sprints} sprints & {min_minutes:.0f}-{wrapup_cap:.0f} min across 4 CPU cores)."
        )
    else:
        el = elapsed_minutes(cstate)
        sp_done = int(cstate.get("sprints_completed", 0))
        sp_cur = int(cstate.get("current_sprint", 1))
        print(
            f"GRAPH IN_PROGRESS — cycle_id={cstate.get('cycle_id')} | step={cstate.get('step')} | "
            f"Sprint #{sp_cur} ({sp_done}/{min_sprints} done) | Elapsed: {el:.1f}/{min_minutes:.0f} min | "
            f"Active Rung: {pstate.get('active_rung')}"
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

    # Clear any stale briefing from an earlier run so mid-marathon git checkpoints are clean
    if BRIEFING_PATH.exists():
        BRIEFING_PATH.unlink()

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
        "rejected_approaches": sorted(x for x in dead_ids if x),
    }
    save_cycle_state(cstate)
    print(
        f"✅ Initialized MARATHON '{cycle_id}' on Active Rung {active_rung} (THESIS -> PLAN).\n"
        f"⏱️  MARATHON REQUIREMENT: At least {min_sprints} verified sprints AND {min_minutes:.0f}-{wrapup_cap:.0f} minutes "
        "of real 4-core PySCF/ASE/nuclear work (delegated across fresh parallel `self` subagents so main context never bloats).\n"
        "Next: plan your multi-sprint wave, then run `cycle_graph.py advance` to enter BUILD_OR_FIX (Sprint #1)."
    )
    return 0


def cmd_advance() -> int:
    cstate = load_cycle_state()
    if cstate.get("status") != "IN_PROGRESS":
        print("❌ Cannot advance: GRAPH IDLE. Run `cycle_graph.py init --cycle-id <expNN_rungK_slug>` first.")
        return 1

    pstate = spine_guard.load_state()
    min_sprints, min_minutes, wrapup_cap = get_marathon_cfg(pstate)
    cur = cstate.get("step", "PLAN")
    sp_cur = int(cstate.get("current_sprint", 1))

    if cur == "READY_TO_COMMIT":
        print("✅ Already at READY_TO_COMMIT. Run `cycle_graph.py complete`, commit & push, and send `state/latest_briefing.md`.")
        return 0

    if cur == "PLAN":
        cstate["step"] = "BUILD_OR_FIX"
        cstate["sprint_started_epoch"] = time.time()
        save_cycle_state(cstate)
        print(
            f"🚀 SPRINT #{sp_cur} -> BUILD_OR_FIX (Active Rung {pstate['active_rung']}).\n"
            "Spawn fresh parallel `self` subagents (`Workspace: 'inherit'`) and use 4 CPU cores (`ProcessPoolExecutor(max_workers=4)`) "
            "to run real PySCF/ASE/nuclear calculations and write outputs to `results/`. Then run `cycle_graph.py advance`."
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
        cstate["step"] = "DUAL_VETO_AUDIT"
        cstate["last_verified_work_mtime"] = best_mt
        save_cycle_state(cstate)
        print(
            f"✅ Sprint #{sp_cur} work detected ('{best_file}'). Advanced BUILD_OR_FIX -> DUAL_VETO_AUDIT.\n"
            "Now run [3A] Numerical Quantum Verifier (0 imag freqs for valleys, 1 imag freq for hilltops, zero lookup cheats) "
            "& [3B] Adversarial Red-Team Tar/Artifact Skeptic, update `state/protocell_state.json`, then run `cycle_graph.py advance`."
        )
        return 0

    if cur == "DUAL_VETO_AUDIT":
        # Always verify zero drift at the end of every sprint
        rc_drift = spine_guard.cmd_check_drift(argparse.Namespace())
        if rc_drift != 0:
            print("❌ BLOCKED AT DUAL_VETO_AUDIT: Fix drift / state ledger errors above before completing this sprint.")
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
                "👉 Checkpointing tip: `git add` & `git commit` & `git push origin main` right now so Rung "
                f"{last_rung} is banked on GitHub before you keep climbing Rung {cur_rung}!"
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
            print(
                f"\n⏱️  MARATHON LOOP CONTINUES -> SPRINT #{nxt_sp} (BUILD_OR_FIX)\n"
                f"   Completed: {sp_done}/{min_sprints} sprints | Elapsed: {el:.1f}/{min_minutes:.0f} min "
                f"(need {rem_sp} more sprint(s) and ~{rem_min:.1f} more min of active quantum work; wrap-up cap {wrapup_cap:.0f} min).\n"
                "   DO NOT STOP AT A 5-MINUTE RUN! Delegate Sprint #"
                f"{nxt_sp} to fresh parallel `self` subagents (`Workspace: 'inherit'`) on Active Rung {cur_rung}:\n"
                "   1) Commit & push a quick git checkpoint of Sprint #"
                f"{sp_done} so progress is safely banked.\n"
                f"   2) Attack the next milestone on Rung {cur_rung} (more molecules/hills, explicit water shells, "
                "larger basis/CCSD(T) checks, 3D HTML visual toy, or a 4-core Red-Team tar side-reaction sweep).\n"
                "   3) Once Sprint #"
                f"{nxt_sp} writes fresh results, call `cycle_graph.py advance`."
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
            "Now write ONE unified, plain-English 2-layer summary covering all sprints in `state/latest_briefing.md` "
            "(Zero Jargon Soup above `<details>`, technical receipts inside `<details>`) and run `cycle_graph.py advance`."
        )
        return 0

    if cur == "SYNTHESIS":
        print("🔒 Running Ring-0 Anti-Drift & Anti-Jargon Gates before unlocking READY_TO_COMMIT...")
        rc_drift = spine_guard.cmd_check_drift(argparse.Namespace())
        if rc_drift != 0:
            print("❌ BLOCKED AT SYNTHESIS: Fix drift / state ledger errors above before advancing.")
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
            "🔓 READY_TO_COMMIT UNLOCKED! Run `cycle_graph.py complete`, commit & push cleanly to `main`, "
            "and output the exact verified contents of `state/latest_briefing.md` to the user."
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
        "Commit & push to `main` and output `state/latest_briefing.md`!"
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
