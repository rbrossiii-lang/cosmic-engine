#!/usr/bin/env python3
"""
Antigravity Lifecycle Hook Handler (`.agents/hooks/enforce_spine.py`)
Enforces the User's Two Never-Break Laws + Multi-Sprint Marathon Mode at runtime:
  1. `PreToolUse` on `run_command` (`git commit` / `git push`):
     Hard-denies (`"decision": "deny"`) any commit or push that fails
     `spine_guard.py check-drift` OR has jargon soup in `state/latest_briefing.md`.
  2. `Stop` on autonomous marathon runs:
     Blocks premature "5-minute" exits (`"decision": "continue"`, up to 8 continuations
     or 85 elapsed minutes) whenever `state/cycle_state.json` is still `IN_PROGRESS`
     and the 55-75 minute / 4+ sprint marathon has not finished `cycle_graph.py complete`.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import spine_guard  # noqa: E402

BRIEFING_PATH = REPO_ROOT / "state" / "latest_briefing.md"
CYCLE_STATE_PATH = REPO_ROOT / "state" / "cycle_state.json"


def handle_pre_tool_use(payload: dict) -> dict:
    tool_call = payload.get("toolCall") or {}
    if tool_call.get("name") != "run_command":
        return {"decision": "allow"}

    args = tool_call.get("args") or {}
    cmd = str(args.get("CommandLine") or "")
    if "git commit" not in cmd and "git push" not in cmd:
        return {"decision": "allow"}

    # 1. Run drift check (capture stdout so hook stdout stays pure JSON!)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc_drift = spine_guard.cmd_check_drift(argparse.Namespace())
    if rc_drift != 0:
        return {
            "decision": "deny",
            "reason": f"Blocked by Anti-Drift Gate (scripts/spine_guard.py):\n{buf.getvalue().strip()}",
        }

    # 2. If state/latest_briefing.md exists, lint it for jargon soup before allowing commit/push!
    if BRIEFING_PATH.exists():
        state = spine_guard.load_state()
        errors = spine_guard.check_briefing_text(BRIEFING_PATH.read_text(encoding="utf-8"), state)
        if errors:
            joined = "\n".join(f"- {e}" for e in errors[:6])
            return {
                "decision": "deny",
                "reason": (
                    "Blocked by Anti-Jargon Linter (state/latest_briefing.md failed check-briefing):\n"
                    f"{joined}\nRewrite Layer A in plain everyday English & clock time before committing!"
                ),
            }

    return {"decision": "allow"}


def handle_stop(payload: dict) -> dict:
    # Only intercept normal NO_TOOL_CALL stops; cap at 8 continuations as a hard safety valve
    if payload.get("terminationReason") != "NO_TOOL_CALL":
        return {"decision": "allow"}
    if int(payload.get("executionNum") or 0) >= 8:
        return {"decision": "allow"}

    if CYCLE_STATE_PATH.exists():
        try:
            cstate = json.loads(CYCLE_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cstate = {}
        if cstate.get("status") == "IN_PROGRESS":
            started = float(cstate.get("started_at_epoch") or time.time())
            elapsed_min = max(0.0, (time.time() - started) / 60.0)
            if elapsed_min < 85.0:
                sp_done = int(cstate.get("sprints_completed") or 0)
                sp_cur = int(cstate.get("current_sprint") or 1)
                return {
                    "decision": "continue",
                    "reason": (
                        f"MARATHON STILL IN PROGRESS: '{cstate.get('cycle_id')}' is at step '{cstate.get('step')}' "
                        f"(Sprint #{sp_cur}, {sp_done}/4 sprints completed, {elapsed_min:.1f}/55.0 min elapsed). "
                        "Do NOT stop after a 5-minute run! Keep stepping `cycle_graph.py` with fresh parallel `self` "
                        "subagents across all 4 CPU cores until `SYNTHESIS -> READY_TO_COMMIT -> complete` unlocks, "
                        "push to main, and output your jargon-free `state/latest_briefing.md`."
                    ),
                }

    return {"decision": "allow"}


def main() -> int:
    raw = sys.stdin.read().strip()
    payload = json.loads(raw) if raw else {}
    event = payload.get("hookEventName", "")

    if event == "PreToolUse":
        result = handle_pre_tool_use(payload)
    elif event == "Stop":
        result = handle_stop(payload)
    else:
        result = {}

    sys.stdout.write(json.dumps(result))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
