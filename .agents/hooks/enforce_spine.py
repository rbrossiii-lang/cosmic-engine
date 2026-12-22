#!/usr/bin/env python3
"""
Antigravity Lifecycle Hook Handler (`.agents/hooks/enforce_spine.py`)
Enforces the User's Two Never-Break Laws at the runtime hook level:
  1. `PreToolUse` on `run_command` (`git commit` / `git push`):
     Hard-denies (`"decision": "deny"`) any commit or push that fails
     `spine_guard.py check-drift` OR has jargon soup in `state/latest_briefing.md`.
  2. `Stop` on autonomous runs:
     Blocks premature turn exit (`"decision": "continue"`) if an autonomous
     `cycle_graph.py` run was left `IN_PROGRESS` without passing the anti-jargon
     briefing linter and completing cleanly.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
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
    # Never loop more than once or interrupt non-normal stops
    if payload.get("continuationActive") or payload.get("terminationReason") != "NO_TOOL_CALL":
        return {"decision": "allow"}

    if CYCLE_STATE_PATH.exists():
        try:
            cstate = json.loads(CYCLE_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cstate = {}
        if cstate.get("status") == "IN_PROGRESS":
            return {
                "decision": "continue",
                "reason": (
                    f"Autonomous cycle '{cstate.get('cycle_id')}' is still IN_PROGRESS at step '{cstate.get('step')}'. "
                    "Finish advancing cycle_graph.py (passing scripts/spine_guard.py check-drift and "
                    "check-briefing state/latest_briefing.md), run `cycle_graph.py complete`, push to main, "
                    "and output the verified plain-English briefing."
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
