#!/usr/bin/env python3
"""
Executable State-Machine Graph Runner (`cycle_graph.py`) for Cosmic Engine's
9:00 AM & 5:00 PM scheduled runs — wired directly to `scripts/spine_guard.py`
and `state/protocell_state.json`.

Guarantees that every scheduled trigger execution:
  1. Boots straight into Mission Spine II: The Quantum Protocell Ladder (Rungs 1..6).
  2. Rejects off-topic cosmology/CMB/dark-energy cycle IDs at `init`.
  3. Steps cleanly through:
       IDLE -> PLAN -> BUILD_OR_FIX -> DUAL_VETO_AUDIT -> SYNTHESIS -> READY_TO_COMMIT -> IDLE
  4. HARD-BLOCKS `SYNTHESIS -> READY_TO_COMMIT` unless BOTH:
       - `scripts/spine_guard.py check-drift` exits 0 (zero off-topic drift, valid Rung gates)
       - `scripts/spine_guard.py check-briefing state/latest_briefing.md` exits 0 (zero jargon soup!)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import spine_guard  # noqa: E402

CYCLE_STATE_PATH = REPO_ROOT / "state" / "cycle_state.json"
BRIEFING_PATH = REPO_ROOT / "state" / "latest_briefing.md"

ORDERED_STEPS = [
    "PLAN",
    "BUILD_OR_FIX",
    "DUAL_VETO_AUDIT",
    "SYNTHESIS",
    "READY_TO_COMMIT",
]


def load_cycle_state() -> dict:
    if not CYCLE_STATE_PATH.exists():
        return {"status": "IDLE", "step": "IDLE", "cycle_id": None, "rejected_approaches": []}
    return json.loads(CYCLE_STATE_PATH.read_text(encoding="utf-8"))


def save_cycle_state(data: dict) -> None:
    CYCLE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CYCLE_STATE_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def cmd_status() -> int:
    cstate = load_cycle_state()
    pstate = spine_guard.load_state()
    dead_ids = [f"{d.get('id')}: {d.get('why_it_died')}" for d in pstate.get("dead_ends", [])]

    if cstate.get("status") != "IN_PROGRESS":
        print("GRAPH IDLE — Ready to initialize next Quantum Protocell Ladder cycle.")
    else:
        print(
            f"GRAPH IN_PROGRESS — cycle_id={cstate.get('cycle_id')} | "
            f"current_step={cstate.get('step')} | active_rung={pstate.get('active_rung')}"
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
    active_rung = int(pstate["active_rung"])
    dead_ids = {d.get("id") for d in pstate.get("dead_ends", [])}
    if cycle_id in dead_ids:
        print(f"❌ BLOCKED: '{cycle_id}' is already in dead_ends[] — never repeat a falsified dead end!")
        return 1

    cstate = {
        "status": "IN_PROGRESS",
        "cycle_id": cycle_id,
        "active_rung": active_rung,
        "step": "PLAN",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "rejected_approaches": sorted(x for x in dead_ids if x),
    }
    save_cycle_state(cstate)
    print(f"✅ Initialized cycle '{cycle_id}' on Active Rung {active_rung}. Transitioned THESIS -> PLAN.")
    print("Next: lock files_to_change on Active Rung, then run `cycle_graph.py advance` to enter BUILD_OR_FIX.")
    return 0


def cmd_advance() -> int:
    cstate = load_cycle_state()
    if cstate.get("status") != "IN_PROGRESS":
        print("❌ Cannot advance: GRAPH IDLE. Run `cycle_graph.py init --cycle-id <expNN_rungK_slug>` first.")
        return 1

    cur = cstate.get("step", "PLAN")
    if cur == "READY_TO_COMMIT":
        print("✅ Already at READY_TO_COMMIT. Run `cycle_graph.py complete`, commit & push, and send `state/latest_briefing.md`.")
        return 0

    idx = ORDERED_STEPS.index(cur)
    nxt = ORDERED_STEPS[idx + 1]

    # Hard Gate at SYNTHESIS -> READY_TO_COMMIT
    if nxt == "READY_TO_COMMIT":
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

    cstate["step"] = nxt
    save_cycle_state(cstate)
    print(f"✅ Advanced {cur} -> {nxt} (cycle_id={cstate.get('cycle_id')}).")
    if nxt == "BUILD_OR_FIX":
        print("Now execute real PySCF/ASE/nuclear calculations on the Active Rung, then run `advance`.")
    elif nxt == "DUAL_VETO_AUDIT":
        print(
            "Now run [3A] Numerical Quantum Verifier (0 imag freqs for valleys, 1 imag freq for hilltops, zero lookup cheats) "
            "& [3B] Adversarial Red-Team Tar/Artifact Skeptic, update `state/protocell_state.json`, then run `advance`."
        )
    elif nxt == "SYNTHESIS":
        print(
            "Now write your plain-English user briefing (with <details> technical drawer) to `state/latest_briefing.md` "
            "and run `advance` to pass `spine_guard.py` and unlock READY_TO_COMMIT."
        )
    elif nxt == "READY_TO_COMMIT":
        print(
            "🔓 READY_TO_COMMIT UNLOCKED! Run `cycle_graph.py complete`, commit & push cleanly to `main`, "
            "and output the exact verified contents of `state/latest_briefing.md` to the user."
        )
    return 0


def cmd_complete() -> int:
    cstate = load_cycle_state()
    if cstate.get("step") != "READY_TO_COMMIT":
        print(f"❌ Cannot complete from step '{cstate.get('step')}'. Must pass gates to reach READY_TO_COMMIT first.")
        return 1
    cid = cstate.get("cycle_id")
    save_cycle_state({"status": "IDLE", "step": "IDLE", "last_completed_cycle_id": cid, "rejected_approaches": []})
    print(f"✅ Cycle '{cid}' finalized (GRAPH IDLE). Commit & push to `main` and output `state/latest_briefing.md`!")
    return 0


def main() -> int:
    if "--canary-test" in sys.argv:
        return spine_guard.cmd_self_test(argparse.Namespace())

    parser = argparse.ArgumentParser(description="Quantum Protocell Ladder Cycle Graph")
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
