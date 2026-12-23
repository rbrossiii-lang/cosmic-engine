#!/usr/bin/env python3
"""
Antigravity Lifecycle Hook Handler (`.agents/hooks/enforce_spine.py`)
Enforces the User's Two Never-Break Laws + Multi-Sprint Marathon Mode + Subagent Isolation:
  1. `PreToolUse` on `run_command`:
     - Records the Lab Director's `conversationId` in `state/.marathon_owner.json` whenever
       `cycle_graph.py init` runs (and clears it on `cycle_graph.py complete`).
     - Hard-denies (`"decision": "deny"`) any `git commit` or `git push` that fails
       `spine_guard.py check-drift` (including Safdi scorecard physics, assumption-smuggle,
       and portable-path checks) OR has jargon soup in `state/latest_briefing.md`.
  2. `Stop` on autonomous marathon runs:
     - Allows spawned `self` SME subagents (`conversationId != owner_conversation_id`) to
       stop immediately and return their expert board briefs to the Lab Director with zero
       wasted loop turns!
     - Blocks premature "5-minute" exits by the Lab Director (`"decision": "continue"`, up
       to 8 continuations or 85 elapsed minutes) whenever `state/cycle_state.json` is still
       `IN_PROGRESS`.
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
OWNER_PATH = REPO_ROOT / "state" / ".marathon_owner.json"


def record_or_clear_owner(cmd: str, conversation_id: str) -> None:
    if "cycle_graph.py" not in cmd:
        return
    if " init " in f" {cmd} " and conversation_id:
        try:
            OWNER_PATH.parent.mkdir(parents=True, exist_ok=True)
            OWNER_PATH.write_text(
                json.dumps({"owner_conversation_id": conversation_id, "recorded_at": time.time()}) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
    elif " complete" in cmd:
        try:
            if OWNER_PATH.exists():
                OWNER_PATH.unlink()
        except OSError:
            pass


def get_owner_conversation_id() -> str:
    if not OWNER_PATH.exists():
        return ""
    try:
        data = json.loads(OWNER_PATH.read_text(encoding="utf-8"))
        return str(data.get("owner_conversation_id") or "")
    except Exception:
        return ""


def handle_pre_tool_use(payload: dict) -> dict:
    tool_call = payload.get("toolCall") or {}
    if tool_call.get("name") != "run_command":
        return {"decision": "allow"}

    args = tool_call.get("args") or {}
    cmd = str(args.get("CommandLine") or "")
    conv_id = str(payload.get("conversationId") or "")
    record_or_clear_owner(cmd, conv_id)

    if "git commit" not in cmd and "git push" not in cmd:
        return {"decision": "allow"}

    # 1. Run drift + Safdi scorecard physics/portability check (capture stdout so hook stdout stays pure JSON!)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc_drift = spine_guard.cmd_check_drift(argparse.Namespace())
    if rc_drift != 0:
        return {
            "decision": "deny",
            "reason": f"Blocked by Anti-Drift & Safdi Physics Gate (scripts/spine_guard.py):\n{buf.getvalue().strip()}",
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

    # Subagent isolation: if an SME subagent (different conversationId than the Lab Director
    # that ran `cycle_graph.py init`) finishes its task, let it return immediately!
    owner_cid = get_owner_conversation_id()
    cur_cid = str(payload.get("conversationId") or "")
    if owner_cid and cur_cid and cur_cid != owner_cid:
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
                        "Do NOT stop early! Keep stepping `cycle_graph.py` with fresh isolated-context SME `self` "
                        "subagents (`.agents/experts/*.md`) across all 4 CPU cores until `SYNTHESIS -> READY_TO_COMMIT "
                        "-> complete` unlocks, `git pull --rebase origin main && git push origin main`, and output "
                        "your jargon-free `state/latest_briefing.md`."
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
