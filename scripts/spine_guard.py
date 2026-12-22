#!/usr/bin/env python3
"""
Executable Hard-Rule Gatekeeper for Cosmic Engine Mission Spine II:
The Quantum Protocell Ladder.

Mechanically enforces the User's TWO NEVER-BREAK LAWS on every 9 AM & 5 PM run:
  Rule 1 — NO JARGON SOUP in user briefings (`check-briefing <file>`):
    - Requires a 2-layer format: plain-English Layer A above `<details>`, technical receipts inside `<details>`.
    - Requires the `YOU ARE HERE` 6-rung Subway Map + 1-line plain scoreboard at the top.
    - Hard-bans PhD chemistry/physics/cosmology acronyms & raw energy units (`kcal/mol`, `eV`, `Hartree`, `B3LYP`,
      `ddCOSMO`, `Hessian`, `ΔG`, `autocatalytic`, `ln Z`, `χ²`, etc.) anywhere in Layer A — forcing real clock-time
      translations ("snaps together in 4 seconds" vs "blocked by a 20,000-year hill").
    - Enforces <= 230 prose words and <= 3 numbers per sentence in Layer A.

  Rule 2 — NO UNPRODUCTIVE DRIFT (`status`, `check-drift`):
    - Locks all runs strictly onto `state/protocell_state.json` (active Rung 1..6).
    - Blocks off-topic edits to legacy cosmology/CMB/supernova/LIGO modules (`src/cmb_spa.py`, `src/full_cmb.py`, etc.).
    - Blocks advancing to Rung N+1 unless Rung N's `required_scorecard` AND `required_toy` exist on disk.
    - Blocks consecutive plumbing-only (`INFRASTRUCTURE`) runs without testing real atoms/molecules.
    - Blocks repeating any falsified pathway already recorded in `dead_ends[]`.
    - Trips a loud `[STALL ALERT — YOUR INPUT NEEDED]` circuit breaker if 3 consecutive runs on the same rung fail
      to achieve an `ADVANCE`, preventing fake progress or wheel-spinning.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = REPO_ROOT / "state" / "protocell_state.json"

# Legacy off-topic cosmology files that autonomous runs must NOT drift back into modifying.
FORBIDDEN_DRIFT_PATHS = {
    "src/ccbh.py",
    "src/cmb_spa.py",
    "src/cosmology.py",
    "src/dark_sector.py",
    "src/equation_discovery.py",
    "src/full_cmb.py",
    "src/growth.py",
    "src/gwtc_ccbh.py",
    "src/inflation.py",
    "src/inflation_arena.py",
    "src/no_boundary.py",
    "src/origin_showdown.py",
    "src/quantum_bounce.py",
    "src/singularity_wall.py",
    "src/sr1_physics.py",
    "src/tunneling_eternal.py",
}

FORBIDDEN_EXPERIMENT_KEYWORDS = (
    "cmb",
    "desi",
    "supernova",
    "pantheon",
    "dovekie",
    "dark_energy",
    "w0wa",
    "ccbh",
    "ligo",
    "inflation",
    "no_boundary",
    "ekpyrotic",
)

# Banned jargon patterns in Layer A (the user-facing plain-English briefing above <details>).
# Every tuple is (regex_pattern, plain_english_hint).
BANNED_JARGON_PATTERNS: list[tuple[str, str]] = [
    (r"\bb3lyp\b", "Say 'our quantum electron solver' instead of functional acronyms."),
    (r"\bpbe0?\b", "Move DFT functional names inside <details>."),
    (r"\bwb97\w*\b", "Move DFT functional names inside <details>."),
    (r"\bdef2[-\w]*\b", "Move basis-set names inside <details>."),
    (r"\b6-31\w*\b", "Move basis-set names inside <details>."),
    (r"\bcc-pv\w*\b", "Move basis-set names inside <details>."),
    (r"\bdzp[-\w]*\b", "Move basis-set names inside <details>."),
    (r"\bccsd\b|\bccsd\(t\)", "Say 'our gold-standard quantum check' in Layer A; put CCSD(T) in <details>."),
    (r"\bmp2\b", "Move MP2 inside <details>."),
    (r"\b[ru]hf\b|\b[ru]ks\b", "Move RHF/UHF/RKS/UKS inside <details>."),
    (r"\bdft\b", "Say 'quantum electron math' instead of DFT in Layer A."),
    (r"\bx2c\b", "Move X2C inside <details>."),
    (r"\bddcosmo\b|\bpcm\b", "Say 'simulated liquid water' instead of ddCOSMO/PCM."),
    (r"\bhessian\w*\b", "Say 'vibration test' or 'hilltop check' instead of Hessian."),
    (r"\beigenvalue\w*\b|\beigenvector\w*\b", "Explain as 'vibration direction' or move to <details>."),
    (r"\bjacobian\w*\b|\bwronskian\w*\b", "Move Jacobian/Wronskian inside <details>."),
    (r"\bhamiltonian\w*\b|\blagrangian\w*\b", "Say 'master quantum equation' in Layer A; put technical names in <details>."),
    (r"\bansatz\w*\b", "Say 'candidate shape' or 'test formula' instead of ansatz."),
    (r"\badiabatic\w*\b", "Explain in plain words or move to <details>."),
    (r"\bgibbs\b|\benthalp\w*\b", "Talk about 'valley depth' or 'energy hill' and translate into clock time."),
    (r"\bhartree\w*\b", "Never use raw Hartree energy in Layer A; translate hills into clock time (seconds/years)."),
    (r"\bkcal\s*/\s*mol\b|\bkj\s*/\s*mol\b", "Translate energy hills into real clock time (seconds/minutes/years) in Layer A."),
    (r"\b\d+(\.\d+)?\s*(ev|mev|gev)\b", "Translate raw eV/MeV numbers into clock time or plain comparisons; put eV in <details>."),
    (r"Δg|δg|\bdg‡|\bdg\b|Δh", "No ΔG/ΔH symbols in Layer A — describe the hill height in clock time."),
    (r"\bzpve\b", "Say 'quantum jitter' instead of ZPVE."),
    (r"\bstoichiometr\w*\b", "Say 'atom budget' or 'part count' instead of stoichiometry."),
    (r"\bautocataly\w*\b", "Say 'self-copying' instead of autocatalytic in Layer A."),
    (r"\bamphiphil\w*\b", "Say 'bubble-forming' or 'soap-like bubble wall' instead of amphiphilic."),
    (r"\bhomochiral\w*\b|\benantiomer\w*\b|\bdiastereomer\w*\b", "Say 'left-handed vs right-handed molecules'."),
    (r"\bnucleophil\w*\b|\belectrophil\w*\b", "Say 'electron-rich' or 'electron-hungry' spot."),
    (r"\beyring\b", "Say 'clock-time rule' in Layer A; put Eyring equation details in <details>."),
    (r"\blcdm\b|λcdm|\bw0wa\w*\b|\bcamspec\b|\bplik\w*\b|\bmultipole\w*\b", "Off-topic cosmology jargon is banned."),
    (r"\bln\s*z\b|\bchi2\b|χ²|\bmcmc\b|\bboltzmann\b|\bfriedmann\b", "No statistical/cosmology jargon in Layer A."),
    (r"\bkpi\w*\b|earned reward", "No corporate 'KPI / Earned Reward' buzzwords in Layer A — keep it 100% plain science."),
]


def load_state(path: Path = STATE_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing state ledger: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def is_stall_circuit_breaker_tripped(state: dict[str, Any]) -> tuple[bool, str]:
    history = state.get("cycle_history", [])
    active_rung = state.get("active_rung", 1)
    limit = int(state.get("max_consecutive_non_advance_before_alert", 3))
    same_rung_recent: list[dict[str, Any]] = []
    for entry in reversed(history):
        if int(entry.get("rung", -1)) == active_rung:
            same_rung_recent.append(entry)
        else:
            break
    if len(same_rung_recent) >= limit:
        window = same_rung_recent[:limit]
        if all(item.get("outcome") != "ADVANCE" for item in window):
            return (
                True,
                f"{limit} consecutive runs on Rung {active_rung} had no ADVANCE "
                f"({[w.get('outcome') for w in reversed(window)]}).",
            )
    if len(history) >= 2:
        if history[-1].get("outcome") == "INFRASTRUCTURE" and history[-2].get("outcome") == "INFRASTRUCTURE":
            return True, "2 consecutive INFRASTRUCTURE runs detected (plumbing drift without testing molecules)."
    return False, ""


def render_subway_map(state: dict[str, Any]) -> str:
    active_rung = int(state["active_rung"])
    parts = []
    for r in state["rungs"]:
        num = int(r["rung"])
        name = r["short_name"]
        status = r["status"]
        if num == active_rung:
            parts.append(f"📍 [Rung {num}: {name} (YOU ARE HERE)]")
        elif status == "COMPLETED":
            parts.append(f"✅ Rung {num}: {name}")
        else:
            parts.append(f"🔒 Rung {num}: {name}")
    return " -> ".join(parts)


def cmd_status(_args: argparse.Namespace) -> int:
    state = load_state()
    tripped, reason = is_stall_circuit_breaker_tripped(state)
    active_num = int(state["active_rung"])
    active = next(r for r in state["rungs"] if int(r["rung"]) == active_num)

    print("=" * 78)
    print(f"MISSION LOCK: {state['mission_title']}")
    print("=" * 78)
    print("SUBWAY MAP:")
    print(f"  {render_subway_map(state)}\n")
    print(f"ACTIVE RUNG {active_num} GOAL:")
    print(f"  {active['plain_goal']}")
    print(f"EXIT GATE TO UNLOCK RUNG {min(active_num + 1, 6)}:")
    print(f"  {active['exit_gate']}")
    print(f"  Required Scorecard: {active['required_scorecard']}")
    print(f"  Required 3D Toy:    {active['required_toy']}\n")
    print("CURRENT PLAIN SCOREBOARD:")
    print(f"  {state['scoreboard']['plain_status_line']}")
    dead_ends = state.get("dead_ends", [])
    print(f"\nRECORDED DEAD ENDS (NEVER REPEAT — {len(dead_ends)} logged):")
    for d in dead_ends[-5:]:
        print(f"  - [{d.get('id')}] {d.get('why_it_died')}")
    if tripped:
        print("\n⚠️  [STALL CIRCUIT BREAKER TRIPPED]:", reason)
        print("   Your next briefing MUST begin with '[STALL ALERT — YOUR INPUT NEEDED]' and ask the user to pick A vs B.")
    else:
        print("\n✅ DRIFT & STALL STATUS: Healthy — stay 100% locked on Active Rung", active_num)
    return 0


def cmd_check_drift(_args: argparse.Namespace) -> int:
    errors: list[str] = []
    state = load_state()

    # 1. Validate linear rung locking & physical existence of gate artifacts
    rungs = sorted(state["rungs"], key=lambda r: int(r["rung"]))
    active_rung = int(state["active_rung"])
    for r in rungs:
        num = int(r["rung"])
        st = r["status"]
        if st == "COMPLETED":
            sc = REPO_ROOT / r["required_scorecard"]
            toy = REPO_ROOT / r["required_toy"]
            if not sc.exists():
                errors.append(f"Rung {num} marked COMPLETED, missing scorecard: {r['required_scorecard']}")
            if not toy.exists():
                errors.append(f"Rung {num} marked COMPLETED, missing HTML toy: {r['required_toy']}")
        if num > 1 and st in {"IN_PROGRESS", "COMPLETED"}:
            prev = rungs[num - 2]
            if prev["status"] != "COMPLETED":
                errors.append(f"Rung {num} cannot be {st} while Rung {num - 1} is {prev['status']}.")
        if num == active_rung and st not in {"IN_PROGRESS", "COMPLETED"}:
            errors.append(f"Active Rung {num} has invalid status {st}.")

    # 2. Check cycle_history rules (no consecutive INFRASTRUCTURE, no repeated dead_ends, valid scorecard paths)
    history = state.get("cycle_history", [])
    dead_ids = [d.get("id") for d in state.get("dead_ends", []) if d.get("id")]
    if len(dead_ids) != len(set(dead_ids)):
        errors.append("Duplicate ID detected in dead_ends[] — agent retried an already-falsified dead end!")

    for i, entry in enumerate(history):
        outcome = entry.get("outcome")
        if outcome not in {"ADVANCE", "FALSIFIED", "INFRASTRUCTURE"}:
            errors.append(f"Cycle #{i + 1} has invalid outcome '{outcome}' (must be ADVANCE, FALSIFIED, or INFRASTRUCTURE).")
        if i > 0 and outcome == "INFRASTRUCTURE" and history[i - 1].get("outcome") == "INFRASTRUCTURE":
            errors.append(
                f"Cycle '{entry.get('cycle_id')}' ran 2 consecutive INFRASTRUCTURE cycles. "
                "Every plumbing run must be followed immediately by a real molecule/quantum test!"
            )
        sc_rel = entry.get("scorecard_path")
        if not sc_rel or not (REPO_ROOT / sc_rel).exists():
            errors.append(f"Cycle '{entry.get('cycle_id')}' missing real on-disk scorecard_path: {sc_rel}")

    # 3. Check git working tree against off-topic cosmology drift
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            rel_path = line[3:].strip().split(" -> ")[-1]
            if rel_path in FORBIDDEN_DRIFT_PATHS:
                errors.append(
                    f"OFF-TOPIC DRIFT BLOCKED: '{rel_path}' belongs to legacy cosmology, NOT The Quantum Protocell Ladder!"
                )
            if rel_path.startswith("experiments/") and rel_path.endswith(".py"):
                low = Path(rel_path).name.lower()
                for kw in FORBIDDEN_EXPERIMENT_KEYWORDS:
                    if kw in low:
                        errors.append(f"OFF-TOPIC EXPERIMENT BLOCKED: '{rel_path}' matches banned cosmology keyword '{kw}'.")
    except subprocess.CalledProcessError as exc:
        errors.append(f"Failed running git status: {exc}")

    if errors:
        print("❌ DRIFT GATE FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    tripped, reason = is_stall_circuit_breaker_tripped(state)
    print("✅ DRIFT GATE PASSED: Repository & state ledger are strictly locked on The Quantum Protocell Ladder.")
    if tripped:
        print(f"⚠️  NOTE — STALL CIRCUIT BREAKER ACTIVE: {reason}")
    return 0


def check_briefing_text(text: str, state: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    if "<details" not in text or "</details>" not in text:
        errors.append(
            "Missing `<details>...</details>` drawer. Put plain English in Layer A above `<details>` "
            "and tuck all technical quantum receipts/code links inside `<details>`."
        )
        return errors

    layer_a, _sep, layer_b = text.partition("<details")
    layer_a_clean = layer_a.strip()

    if not layer_a_clean:
        errors.append("Layer A (above `<details>`) is empty.")
        return errors

    # 1. Subway Map check
    if "YOU ARE HERE" not in layer_a_clean.upper() and "📍" not in layer_a_clean:
        errors.append("Layer A must include the '📍 ... YOU ARE HERE' Subway Map near the top.")

    active_num = int(state["active_rung"])
    if f"rung {active_num}" not in layer_a_clean.lower():
        errors.append(f"Layer A must explicitly mention active 'Rung {active_num}'.")

    # 2. Stall circuit breaker honesty check
    tripped, reason = is_stall_circuit_breaker_tripped(state)
    if tripped and "[STALL ALERT" not in layer_a_clean.upper():
        errors.append(
            f"Stall circuit breaker is active ({reason}), so Layer A MUST start with '[STALL ALERT — YOUR INPUT NEEDED]'."
        )

    # 3. Strip Subway Map code/quote lines when counting prose words & numbers
    prose_lines = []
    for line in layer_a_clean.splitlines():
        s = line.strip()
        if not s:
            continue
        if "YOU ARE HERE" in s.upper() or ("Rung 1" in s and "Rung 2" in s):
            continue
        prose_lines.append(s)
    prose_text = "\n".join(prose_lines)

    # Strip markdown links [label](url) -> label before word/jargon checks
    prose_no_urls = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", prose_text)

    words = re.findall(r"[A-Za-z0-9'-]+", prose_no_urls)
    if len(words) > 230:
        errors.append(
            f"Layer A is too long ({len(words)} prose words > 230 max). Cut the fluff so the user can read it in 45 seconds."
        )

    # 4. Banned jargon scan on Layer A
    for pattern, hint in BANNED_JARGON_PATTERNS:
        match = re.search(pattern, prose_no_urls, flags=re.IGNORECASE)
        if match:
            errors.append(f"JARGON SOUP DETECTED in Layer A: '{match.group(0)}' -> {hint}")

    # 5. Number-stuffing check per sentence (max 3 numbers per prose sentence; exclude '1 -> 2', 'Rung N', and '5:00' split)
    normalized_for_nums = re.sub(r"\b1\s*(?:->|→)\s*2\b", "one-to-two", prose_no_urls)
    normalized_for_nums = re.sub(r"\bRung\s+\d+\b", "RungX", normalized_for_nums, flags=re.IGNORECASE)
    normalized_for_nums = re.sub(r"\b(\d{1,2}):\d{2}\b", r"\1pm", normalized_for_nums)
    sentences = [
        s for line in normalized_for_nums.splitlines() if not line.lstrip().startswith("#")
        for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()
    ]
    for sent in sentences:
        nums = re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?(?:e[+-]?\d+)?", sent)
        if len(nums) > 3:
            errors.append(
                f"NUMBER STUFFING in Layer A ({len(nums)} numbers in one sentence, max 3): \"{sent.strip()[:110]}...\""
            )

    # 6. Verify Layer B actually contains technical receipts
    if "results/" not in layer_b and "experiments/" not in layer_b and "src/" not in layer_b:
        errors.append("Layer B (`<details>`) must link to the real `src/`, `experiments/`, or `results/` files.")

    return errors


def cmd_check_briefing(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.exists():
        print(f"❌ Briefing file not found: {path}")
        return 1
    state = load_state()
    text = path.read_text(encoding="utf-8")
    errors = check_briefing_text(text, state)
    if errors:
        print(f"❌ BRIEFING LINTER REJECTED '{path}' ({len(errors)} violation(s)):")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(f"✅ BRIEFING LINTER PASSED: '{path}' is jargon-free, concise, and properly structured!")
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    state = load_state()

    bad_briefing = """
📍 Rung 1: Quarks -> Atoms (YOU ARE HERE) -> 🔒 Rung 2
Today we ran B3LYP/def2-SVP with ddCOSMO and computed Hessian eigenvalues showing ΔG‡ = 18.4 kcal/mol (0.798 eV, -76.421 Hartree, chi2 = 1.04) for an autocatalytic stoichiometric cycle.
<details><summary>Technical Receipts</summary>See `results/test/scorecard.json`.</details>
"""
    bad_errors = check_briefing_text(bad_briefing, state)
    assert len(bad_errors) >= 5, f"Expected bad briefing to trigger >=5 jargon/number errors, got: {bad_errors}"

    good_briefing = """
**Subway Map:** `📍 Rung 1: Quarks -> Atoms (YOU ARE HERE)` → `🔒 Rung 2: Water & Food` → `🔒 Rung 3: Hill Referee` → `🔒 Rung 4: Self-Copying Loop` → `🔒 Rung 5: Bubble + Memory` → `🔒 Rung 6: Arena`
**Scoreboard:** 6 core life atoms verified directly from electron-cloud math (0 lookup tables used).

### What We Tested & What Nature Said
We tested whether our computer can build the electron clouds of hydrogen, carbon, nitrogen, oxygen, phosphorus, and sulfur from scratch using only their nuclear charges. All 6 atoms settled into stable shapes and predicted the exact number of chemical bonds each atom likes to form. Even better, a red-team check showed that tweaking the proton-to-neutron balance slightly breaks carbon stability—explaining why water-based chemistry relies on this exact atomic toolkit.

### 1-Minute Visual Takeaway
Think of an atom's nucleus like a magnet at the bottom of a bowl, and electrons like marbles settling into rings around it. Carbon lands with 4 open slots in its outer ring, turning it into nature's 4-way LEGO connector, while hydrogen only has 1 slot (an end-cap).

### Next Move (5:00 PM Run)
Unlock Rung 2: drop these 6 atoms into simulated liquid water and watch raw food molecules snap into 3D valleys.

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

- Solver & scorecard: `src/protocell_atoms.py`, `results/rung1_quarks_to_atoms/scorecard.json`
- Mean ionization residual vs NIST: `0.14 eV` (`UKS B3LYP/def2-TZVP`).
</details>
"""
    good_errors = check_briefing_text(good_briefing, state)
    if good_errors:
        print("❌ SELF-TEST FAILED on good_briefing:", good_errors)
        return 1

    print(f"✅ SELF-TEST PASSED: Rejected bad jargon soup ({len(bad_errors)} violations caught) & approved clean briefing!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Mission Spine II Anti-Jargon & Anti-Drift Gatekeeper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show current Subway Map, active Rung gate, and stall status")
    sub.add_parser("check-drift", help="Verify repo changes and state ledger against off-topic drift")
    p_brief = sub.add_parser("check-briefing", help="Lint a 9am/5pm user briefing against jargon soup")
    p_brief.add_argument("file", help="Path to markdown briefing file (e.g. state/latest_briefing.md)")
    sub.add_parser("self-test", help="Run built-in unit tests on the jargon & drift gatekeeper")

    args = parser.parse_args()
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "check-drift":
        return cmd_check_drift(args)
    if args.cmd == "check-briefing":
        return cmd_check_briefing(args)
    if args.cmd == "self-test":
        return cmd_self_test(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
