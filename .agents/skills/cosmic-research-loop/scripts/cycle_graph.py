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
import contextlib
import fcntl
import fnmatch
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import spine_guard  # noqa: E402

CYCLE_STATE_PATH = REPO_ROOT / "state" / "cycle_state.json"
LOCKED_RUBRIC_PATH = REPO_ROOT / "state" / "locked_rubric.json"
SPRINT_PLAN_PATH = REPO_ROOT / "state" / "sprint_plan.json"
OWNER_PATH = REPO_ROOT / "state" / ".marathon_owner.json"
MARATHON_LOCK_PATH = REPO_ROOT / "state" / ".marathon.lock"
BRIEFING_PATH = REPO_ROOT / "state" / "latest_briefing.md"

WATCHED_WORK_DIRS = ("results", "experiments", "src", "docs/toys")
ACTIVE_LEASE_MINUTES = 90.0


def atomic_write_text(path: Path, content: str) -> None:
    """Write text via same-directory temp file + fsync + atomic os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = ""
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if tmp_name and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


@contextlib.contextmanager
def marathon_state_lock():
    """Acquire an exclusive non-blocking advisory lock around state-mutating operations."""
    MARATHON_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MARATHON_LOCK_PATH.open("a", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def load_cycle_state() -> dict:
    if not CYCLE_STATE_PATH.exists():
        return {"status": "IDLE", "step": "IDLE", "cycle_id": None, "rejected_approaches": []}
    return json.loads(CYCLE_STATE_PATH.read_text(encoding="utf-8"))


def save_cycle_state(data: dict) -> None:
    atomic_write_text(CYCLE_STATE_PATH, json.dumps(data, indent=2) + "\n")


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


def _is_ignored_work_file(rel: str) -> bool:
    parts = Path(rel).parts
    if any(p.startswith(".") or p == "__pycache__" or "_ckpt" in p for p in parts):
        return True
    name = parts[-1] if parts else ""
    return name.endswith((".pyc", ".pyo", ".partial.json")) or ("hsplit" in name and name.endswith(".json"))


def latest_work_mtime() -> tuple[float, str]:
    best_mtime = 0.0
    best_rel = ""
    for rel_dir in WATCHED_WORK_DIRS:
        base = REPO_ROOT / rel_dir
        if not base.exists():
            continue
        for root, _dirs, files in os.walk(base):
            for fname in files:
                fpath = Path(root) / fname
                rel = str(fpath.relative_to(REPO_ROOT)).replace("\\", "/")
                if _is_ignored_work_file(rel):
                    continue
                try:
                    mt = fpath.stat().st_mtime
                except OSError:
                    continue
                if mt > best_mtime:
                    best_mtime = mt
                    best_rel = rel
    return best_mtime, best_rel


def modified_work_files_since(min_mtime: float) -> list[str]:
    """Return repo-relative files under WATCHED_WORK_DIRS with mtime strictly > min_mtime."""
    changed: list[str] = []
    for rel_dir in WATCHED_WORK_DIRS:
        base = REPO_ROOT / rel_dir
        if not base.exists():
            continue
        for root, _dirs, files in os.walk(base):
            for fname in files:
                fpath = Path(root) / fname
                rel = str(fpath.relative_to(REPO_ROOT)).replace("\\", "/")
                if _is_ignored_work_file(rel):
                    continue
                try:
                    mt = fpath.stat().st_mtime
                except OSError:
                    continue
                if mt > min_mtime:
                    changed.append(rel)
    return sorted(changed)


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


def _normalize_rel_pattern(pat: str) -> str:
    return pat.strip().replace("\\", "/").lstrip("./")


def _path_matches_glob(rel_path: str, pattern: str) -> bool:
    rel = _normalize_rel_pattern(rel_path)
    pat = _normalize_rel_pattern(pattern)
    if not rel or not pat:
        return False
    if pat.endswith("/**"):
        prefix = pat[:-2]  # includes trailing '/'
        return rel.startswith(prefix)
    return fnmatch.fnmatchcase(rel, pat)


def _globs_overlap(pat_a: str, pat_b: str) -> bool:
    a = _normalize_rel_pattern(pat_a)
    b = _normalize_rel_pattern(pat_b)
    if a == b:
        return True
    if _path_matches_glob(a, b) or _path_matches_glob(b, a):
        return True
    if a.endswith("/**") and b.startswith(a[:-2]):
        return True
    if b.endswith("/**") and a.startswith(b[:-2]):
        return True
    return False


def validate_sprint_plan(plan_data: dict, expected_sprint: int | None = None) -> list[str]:
    """Validate state/sprint_plan.json (previous_step, plan[], next_step, disjoint allowed_files)."""
    errors: list[str] = []
    if not isinstance(plan_data, dict):
        return ["sprint_plan.json must be a JSON object."]

    for key in ("previous_step", "next_step"):
        val = plan_data.get(key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Missing non-empty `{key}` in sprint_plan.json.")

    if expected_sprint is not None and "sprint" in plan_data:
        try:
            if int(plan_data["sprint"]) != int(expected_sprint):
                errors.append(
                    f"sprint_plan.json is for sprint {plan_data['sprint']}, expected sprint {expected_sprint}."
                )
        except (TypeError, ValueError):
            errors.append("sprint_plan.json `sprint` must be an integer.")

    entries = plan_data.get("plan")
    if not isinstance(entries, list) or not (1 <= len(entries) <= 6):
        errors.append("`plan` must be a list of 1 to 6 scoped worker steps.")
        return errors

    seen_workers: set[str] = set()
    claimed_globs: list[tuple[str, str]] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            errors.append(f"plan[{idx}] must be an object.")
            continue
        wid = str(item.get("worker_id") or "").strip()
        step = str(item.get("step") or "").strip()
        check = str(item.get("acceptance_check") or "").strip()
        allowed = item.get("allowed_files")
        if not wid:
            errors.append(f"plan[{idx}] missing non-empty `worker_id`.")
        elif wid in seen_workers:
            errors.append(f"Duplicate `worker_id` '{wid}' in sprint plan.")
        else:
            seen_workers.add(wid)
        if not step:
            errors.append(f"plan[{idx}] ({wid or '?'}) missing non-empty `step`.")
        if not check:
            errors.append(f"plan[{idx}] ({wid or '?'}) missing non-empty `acceptance_check`.")
        if not isinstance(allowed, list) or not allowed:
            errors.append(f"plan[{idx}] ({wid or '?'}) must declare a non-empty `allowed_files` list.")
            continue
        for raw_pat in allowed:
            if not isinstance(raw_pat, str) or not raw_pat.strip():
                errors.append(f"Worker '{wid}' has an empty entry in `allowed_files`.")
                continue
            pat_s = raw_pat.strip()
            if pat_s.startswith("/") or ".." in Path(pat_s).parts:
                errors.append(
                    f"Worker '{wid}' allowed_files entry '{pat_s}' must be a repo-relative path with no `..` traversal."
                )
                continue
            norm = _normalize_rel_pattern(pat_s)
            for other_wid, other_pat in claimed_globs:
                if other_wid != wid and _globs_overlap(norm, other_pat):
                    errors.append(
                        f"Disjoint file-lock overlap: workers '{other_wid}' ('{other_pat}') and "
                        f"'{wid}' ('{norm}') both claim overlapping paths."
                    )
            claimed_globs.append((wid, norm))

    return errors


def validate_worker_brief(brief: dict, plan_entry: dict | None = None) -> list[str]:
    """Validate a worker's expert_board JSON brief and enforce its allowed_files write scope."""
    errors: list[str] = []
    if not isinstance(brief, dict):
        return ["Worker brief must be a JSON object."]

    if not (str(brief.get("expert_id") or "").strip() or str(brief.get("worker_id") or "").strip()):
        errors.append("Worker brief missing `expert_id` or `worker_id`.")
    if not (str(brief.get("verdict") or "").strip() or str(brief.get("result") or "").strip()):
        errors.append("Worker brief missing `verdict` or `result`.")

    files_changed = brief.get("files_changed")
    if not isinstance(files_changed, list) or not all(isinstance(p, str) for p in files_changed):
        errors.append("Worker brief must include `files_changed` as a list of repo-relative paths.")
        files_changed = []

    commands_run = brief.get("commands_run")
    if not isinstance(commands_run, list) or not all(isinstance(c, str) for c in commands_run):
        errors.append("Worker brief must include `commands_run` as a list of command strings.")

    if plan_entry and files_changed:
        allowed = list(plan_entry.get("allowed_files") or [])
        wid = str(plan_entry.get("worker_id") or "").strip()
        for fpath in files_changed:
            norm = _normalize_rel_pattern(fpath)
            if wid and norm.endswith(f"/expert_board/sprint{brief.get('sprint')}_{wid}.json"):
                continue
            if not any(_path_matches_glob(norm, pat) for pat in allowed):
                errors.append(
                    f"File-lock violation for worker '{wid or '?'}': modified '{norm}', "
                    f"which is outside `allowed_files` ({allowed})."
                )

    return errors


def validate_auditor_brief(
    board_dir: Path,
    sprint: int,
    min_mtime: float,
    cycle_id: str | None = None,
) -> tuple[str, str]:
    """Return (status, detail) where status in {'PASS', 'VETO', 'MISSING', 'STALE', 'INVALID'}."""
    auditor_path = board_dir / f"sprint{sprint}_safdi_blind_auditor.json"
    if not auditor_path.exists():
        return "MISSING", f"Missing blind auditor brief at '{auditor_path}'."
    try:
        data = json.loads(auditor_path.read_text(encoding="utf-8"))
        mtime = auditor_path.stat().st_mtime
    except Exception as exc:
        return "INVALID", f"Invalid JSON in '{auditor_path}': {exc}"

    brief_cid = str(data.get("cycle_id") or "").strip()
    is_fresh = (bool(cycle_id) and brief_cid == str(cycle_id)) or (mtime >= float(min_mtime))
    if not is_fresh:
        return (
            "STALE",
            f"'{auditor_path}' is stale (cycle_id='{brief_cid or 'none'}', expected '{cycle_id or '?'}'). "
            "Spawn a fresh blind safdi_blind_auditor for this sprint.",
        )

    verdict = str(data.get("verdict") or "").strip().upper()
    if not verdict:
        return "INVALID", f"'{auditor_path}' is missing a `verdict` field."

    if "VETO" in verdict or verdict in ("FAIL", "REJECT", "REVISE"):
        bugs = data.get("veto_bugs") or data.get("risks_or_tar_warnings") or []
        summary = "; ".join(str(b) for b in bugs[:5]) if isinstance(bugs, list) and bugs else str(data.get("next_sprint_handoff") or "See auditor brief")
        return "VETO", f"safdi_blind_auditor returned '{verdict}': {summary}"

    if verdict in ("PASS", "PASS_WITH_WARNINGS", "PASS_FALSIFIED"):
        return "PASS", f"safdi_blind_auditor verified Sprint #{sprint} ({verdict})."

    return "INVALID", f"Unrecognized auditor verdict '{verdict}' in '{auditor_path}'."


def cmd_check_plan() -> int:
    if not SPRINT_PLAN_PATH.exists():
        print(
            f"❌ Missing '{SPRINT_PLAN_PATH}'. Write `previous_step`, `sprint`, `plan[]` "
            "(worker_id, step, allowed_files, acceptance_check), and `next_step` before spawning workers."
        )
        return 1
    try:
        plan_data = json.loads(SPRINT_PLAN_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"❌ Invalid JSON in '{SPRINT_PLAN_PATH}': {exc}")
        return 1
    cstate = load_cycle_state()
    expected = int(cstate.get("current_sprint", 1)) if cstate.get("status") == "IN_PROGRESS" else None
    errors = validate_sprint_plan(plan_data, expected_sprint=expected)
    if errors:
        print("❌ SPRINT PLAN VALIDATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1
    workers = [w["worker_id"] for w in plan_data["plan"]]
    print(f"✅ Sprint plan valid ({len(workers)} disjoint scoped workers: {', '.join(workers)}).")
    return 0


def validate_disk_changes_against_plan(
    modified_files: list[str],
    plan_data: dict,
    sprint: int,
) -> list[str]:
    """Verify actual modified files on disk fall within the union of planned allowed_files."""
    errors: list[str] = []
    entries = plan_data.get("plan") or []
    all_allowed: list[str] = []
    planned_brief_suffixes: set[str] = set()
    for entry in entries:
        all_allowed.extend(entry.get("allowed_files") or [])
        wid = str(entry.get("worker_id") or "").strip()
        if wid:
            planned_brief_suffixes.add(f"/expert_board/sprint{sprint}_{wid}.json")

    for rel in modified_files:
        norm = _normalize_rel_pattern(rel)
        if any(norm.endswith(suf) for suf in planned_brief_suffixes):
            continue
        if not any(_path_matches_glob(norm, pat) for pat in all_allowed):
            errors.append(
                f"Unplanned disk modification detected: '{norm}' changed during Sprint #{sprint}, "
                "outside all planned workers' `allowed_files`."
            )
    return errors


def cmd_init(cycle_id: str, force: bool = False) -> int:
    low = cycle_id.lower()
    for kw in spine_guard.FORBIDDEN_EXPERIMENT_KEYWORDS:
        if kw in low:
            print(
                f"❌ BLOCKED BY ANTI-DRIFT GATE: cycle_id '{cycle_id}' contains legacy cosmology keyword '{kw}'.\n"
                "All runs are 100% locked onto Mission Spine II: The Quantum Protocell Ladder (MISSION_SPINE.md)!"
            )
            return 1

    existing = load_cycle_state()
    if existing.get("status") == "IN_PROGRESS" and not force:
        active_el = elapsed_minutes(existing)
        if active_el < ACTIVE_LEASE_MINUTES:
            print(
                f"❌ BLOCKED: Active marathon '{existing.get('cycle_id')}' is already IN_PROGRESS "
                f"(step={existing.get('step')}, elapsed={active_el:.1f}/{ACTIVE_LEASE_MINUTES:.0f} min).\n"
                "Wait for it to finish, resume it, or pass `--force` to explicitly override."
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
    for stale in (BRIEFING_PATH, LOCKED_RUBRIC_PATH, SPRINT_PLAN_PATH):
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
        "🔒 NEXT (Safdi Pre-Lock Step): Write `state/locked_rubric.json` (and optional Read-Only Deep Design check on new/hard Rungs), "
        "write Sprint #1's disjoint scoped worker plan to `state/sprint_plan.json` (verify via `cycle_graph.py check-plan`), "
        "then run `cycle_graph.py advance`.\n"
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
        if os.environ.get("COSMIC_MARATHON_SKIP_PLAN_CHECK") != "1":
            if not SPRINT_PLAN_PATH.exists():
                print(
                    f"❌ BLOCKED AT SPRINT #{sp_cur} BUILD_OR_FIX: Missing '{SPRINT_PLAN_PATH}'.\n"
                    "Write `state/sprint_plan.json` (`previous_step`, `sprint`, `plan[]` with disjoint `allowed_files` "
                    "and `acceptance_check`, `next_step`) before spawning parallel SMEs, then verify with `cycle_graph.py check-plan`."
                )
                return 1
            try:
                plan_data = json.loads(SPRINT_PLAN_PATH.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"❌ BLOCKED AT SPRINT #{sp_cur} BUILD_OR_FIX: Invalid JSON in '{SPRINT_PLAN_PATH}': {exc}")
                return 1
            plan_errors = validate_sprint_plan(plan_data, expected_sprint=sp_cur)
            if plan_errors:
                print(f"❌ BLOCKED AT SPRINT #{sp_cur} BUILD_OR_FIX: Invalid `state/sprint_plan.json`:")
                for err in plan_errors:
                    print(f"  - {err}")
                return 1
            board_abs = REPO_ROOT / board_dir
            min_mt = float(cstate.get("sprint_started_epoch") or 0.0)
            cid = str(cstate.get("cycle_id") or "")
            brief_errors: list[str] = []
            for entry in plan_data["plan"]:
                wid = entry["worker_id"]
                bpath = board_abs / f"sprint{sp_cur}_{wid}.json"
                if not bpath.exists():
                    brief_errors.append(f"Missing worker brief '{bpath.relative_to(REPO_ROOT)}' for planned worker '{wid}'.")
                    continue
                try:
                    bdata = json.loads(bpath.read_text(encoding="utf-8"))
                    bmt = bpath.stat().st_mtime
                except Exception as exc:
                    brief_errors.append(f"Invalid JSON in '{bpath.relative_to(REPO_ROOT)}': {exc}")
                    continue
                bcid = str(bdata.get("cycle_id") or "").strip()
                if not ((cid and bcid == cid) or bmt >= min_mt):
                    brief_errors.append(
                        f"Stale worker brief '{bpath.relative_to(REPO_ROOT)}' (cycle_id='{bcid or 'none'}', expected '{cid}')."
                    )
                    continue
                brief_errors.extend(validate_worker_brief(bdata, entry))
            if os.environ.get("COSMIC_MARATHON_SKIP_DISK_DIFF_CHECK") != "1":
                disk_changed = modified_work_files_since(prev_mt)
                brief_errors.extend(validate_disk_changes_against_plan(disk_changed, plan_data, sp_cur))
            if brief_errors:
                print(f"❌ BLOCKED AT SPRINT #{sp_cur} BUILD_OR_FIX: Worker brief / disk file-lock check failed:")
                for err in brief_errors:
                    print(f"  - {err}")
                return 1

        cstate["step"] = "DUAL_VETO_AUDIT"
        cstate["last_verified_work_mtime"] = best_mt
        save_cycle_state(cstate)
        print(
            f"✅ Sprint #{sp_cur} work & disk-verified disjoint file locks passed ('{best_file}'). Advanced BUILD_OR_FIX -> DUAL_VETO_AUDIT.\n"
            "Now spawn `[SME-5] safdi_blind_auditor` (`.agents/experts/safdi_blind_auditor.md`) in a FRESH `self` subagent "
            "context that did NOT write the solver code:\n"
            "  1) Verify pre-locked benchmarks, N_imag=0 valleys / N_imag=1 hilltops, atom conservation, & Eyring clock signs.\n"
            "  2) Hunt for UNASKED ASSUMPTIONS (temperature, pH, molarity, symmetry locks, coordinate clamps, hardcoded paths).\n"
            f"  3) Write `{board_dir}/sprint{sp_cur}_safdi_blind_auditor.json` (with `cycle_id`, `verdict`, `veto_bugs`), "
            "update `state/protocell_state.json`, and run `cycle_graph.py advance`."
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

        if os.environ.get("COSMIC_MARATHON_SKIP_AUDIT_CHECK") != "1":
            aud_status, aud_msg = validate_auditor_brief(
                REPO_ROOT / board_dir,
                sp_cur,
                min_mtime=float(cstate.get("sprint_started_epoch") or 0.0),
                cycle_id=str(cstate.get("cycle_id") or ""),
            )
            if aud_status == "VETO":
                cstate["step"] = "BUILD_OR_FIX"
                cstate["last_veto_reason"] = aud_msg
                save_cycle_state(cstate)
                print(
                    f"🛑 VETO AT SPRINT #{sp_cur} DUAL_VETO_AUDIT -> Bounced back to BUILD_OR_FIX!\n"
                    f"   {aud_msg}\n"
                    "   Fix the flagged issue(s) with scoped worker step(s), refresh the worker brief(s), "
                    "re-advance to DUAL_VETO_AUDIT, and have a fresh blind auditor re-verify."
                )
                return 1
            if aud_status != "PASS":
                print(f"❌ BLOCKED AT SPRINT #{sp_cur} DUAL_VETO_AUDIT ({aud_status}): {aud_msg}")
                return 1

        pstate = spine_guard.load_state()
        sp_done = int(cstate.get("sprints_completed", 0)) + 1
        cstate["sprints_completed"] = sp_done
        cstate.pop("last_veto_reason", None)
        el = elapsed_minutes(cstate)

        cur_rung = int(pstate["active_rung"])
        last_rung = int(cstate.get("last_seen_rung", cur_rung))
        if cur_rung > last_rung:
            cstate["last_seen_rung"] = cur_rung
            print(
                f"🎉 RUNG {last_rung} EXIT GATE CONQUERED MID-MARATHON! Active Rung is now Rung {cur_rung}!\n"
                "👉 Checkpointing tip: `git add` & `git commit` & `bash scripts/push_and_verify.sh` "
                f"right now so Rung {last_rung} is banked on GitHub, update `state/locked_rubric.json` for Rung {cur_rung}, "
                f"run a Read-Only Deep Design pass on Rung {cur_rung}, and keep climbing!"
            )

        tripped, trip_reason = spine_guard.is_stall_circuit_breaker_tripped(pstate)
        ready_to_wrap = (
            tripped
            or (el >= wrapup_cap)
            or (sp_done >= min_sprints and el >= min_minutes)
        )

        if not ready_to_wrap:
            nxt_sp = sp_done + 1
            post_audit_mt, _ = latest_work_mtime()
            cstate["current_sprint"] = nxt_sp
            cstate["step"] = "BUILD_OR_FIX"
            cstate["sprint_started_epoch"] = time.time()
            cstate["last_verified_work_mtime"] = max(
                float(cstate.get("last_verified_work_mtime", 0.0)),
                post_audit_mt,
            )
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
                f"   1) Commit & `bash scripts/push_and_verify.sh` a checkpoint of Sprint #{sp_done}.\n"
                f"   2) Update `state/sprint_plan.json` for Sprint #{nxt_sp} (`previous_step`, disjoint `allowed_files`, "
                "`acceptance_check`, `next_step`) and verify via `cycle_graph.py check-plan`.\n"
                f"   3) Once Sprint #{nxt_sp} writes fresh results & worker briefs, call `cycle_graph.py advance`."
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
            "🔓 READY_TO_COMMIT UNLOCKED! Run `cycle_graph.py complete`, commit & `bash scripts/push_and_verify.sh`, "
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
    for cleanup_path in (LOCKED_RUBRIC_PATH, SPRINT_PLAN_PATH, OWNER_PATH):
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
    p_init.add_argument("--force", action="store_true", help="Override an active IN_PROGRESS marathon lease")
    sub.add_parser("check-plan")
    sub.add_parser("advance")
    sub.add_parser("complete")
    sub.add_parser("canary-test")

    args = parser.parse_args()
    if args.cmd == "status":
        return cmd_status()
    if args.cmd == "check-plan":
        return cmd_check_plan()
    if args.cmd == "canary-test":
        return spine_guard.cmd_self_test(argparse.Namespace())

    try:
        with marathon_state_lock():
            if args.cmd == "init":
                return cmd_init(args.cycle_id, force=args.force)
            if args.cmd == "advance":
                return cmd_advance()
            if args.cmd == "complete":
                return cmd_complete()
    except BlockingIOError:
        print("❌ BLOCKED: Another `cycle_graph.py` process currently holds `state/.marathon.lock`. Try again shortly.")
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
