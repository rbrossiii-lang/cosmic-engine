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
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = REPO_ROOT / "state" / "protocell_state.json"

# Default physical operating box for Mission Spine II (prevents silent "12-meter ceiling"
# environment smuggling across agent sessions; any override must carry explicit justification).
DEFAULT_AMBIENT_WATER_BOX: dict[str, Any] = {
    "temperature_K": 298.15,
    "liquid_water_temp_range_K": (273.15, 373.15),
    "pressure_atm": 1.0,
    "water_dielectric": 78.4,
    "max_feedstock_molarity": 1.0,
    "allowed_pH_range": (4.0, 10.0),
    "pyscf_symmetry": False,
}

# Portable-solver guardrail ("No E.T. Phoning Home" hardcoded machine paths in src/*.py)
HARDCODED_MACHINE_PATH_PATTERNS: tuple[str, ...] = (
    r"/home/antigravity\b",
    r"/opt/antigravity\b",
    r"/Users/[A-Za-z0-9_-]+",
)

# Physical constants for Eyring clock-time sanity verification
KB_J_PER_K = 1.380649e-23
PLANCK_H_J_S = 6.62607015e-34
EV_TO_J = 1.602176634e-19
KCAL_MOL_TO_EV = 1.0 / 23.06054783061903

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


def check_code_portability_text(code_text: str, rel_path: str) -> list[str]:
    """Catch hardcoded machine/user paths ('E.T. phoning home' bug from Safdi's article)."""
    errs: list[str] = []
    for line_no, line in enumerate(code_text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        for pat in HARDCODED_MACHINE_PATH_PATTERNS:
            m = re.search(pat, line)
            if m:
                errs.append(
                    f"PORTABILITY VIOLATION in '{rel_path}:{line_no}': hardcoded path '{m.group(0)}' "
                    "(use relative/Path(__file__) resolution so solvers never 'phone home')."
                )
    return errs


def check_src_portability(repo_root: Path = REPO_ROOT) -> list[str]:
    errs: list[str] = []
    src_dir = repo_root / "src"
    if not src_dir.exists():
        return errs
    for py_file in sorted(src_dir.glob("*.py")):
        rel = str(py_file.relative_to(repo_root))
        try:
            txt = py_file.read_text(encoding="utf-8")
        except OSError:
            continue
        errs.extend(check_code_portability_text(txt, rel))
    return errs


def _strip_equation_annotation(eq: str) -> str:
    """Remove trailing prose annotations like '(6-ring water-assisted proton relay)' while keeping chemical groups like '(OH)'."""
    return re.sub(r"\s+\([^()]*\s+[^()]*\)\s*$", "", eq.strip())


def parse_chemical_side(side: str | list[str]) -> dict[str, int]:
    """Parse chemical formulas like '2 H2O + HCN', '[HOCH=CH-O]- + H2O', or ['H2O', 'HCN'] into element totals."""
    tokens = [side] if isinstance(side, str) else list(side)
    counts: dict[str, int] = {}
    for raw in tokens:
        cleaned = _strip_equation_annotation(str(raw))
        for part in cleaned.split("+"):
            s = part.strip()
            if not s:
                continue
            # Strip trailing charge markers like +, -, 2+, 2-
            s = re.sub(r"(?:\^\s*\d*[+-]|\s+\d*[+-]|[+-])$", "", s).strip()
            m_coef = re.match(r"^(\d+)\s*(.+)$", s)
            coef = int(m_coef.group(1)) if m_coef else 1
            formula = m_coef.group(2).strip() if m_coef else s
            # Strip stereochemistry prefixes (Z-, E-, cis-, trans-, anti-, syn-)
            formula = re.sub(r"^(?:cis|trans|anti|syn|[ZE])-", "", formula)
            # Strip square brackets around complex ions and structural bond markers (-, =)
            formula = formula.replace("[", "").replace("]", "").replace("=", "").replace("-", "")
            # Expand parenthesized groups e.g. Mg(OH)2 or CH2(OH)O
            while "(" in formula and ")" in formula:
                formula_new = re.sub(
                    r"\(([^()]+)\)(\d*)",
                    lambda m: "".join(
                        f"{el}{int(n or '1') * int(m.group(2) or '1')}"
                        for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", m.group(1))
                    ),
                    formula,
                )
                if formula_new == formula:
                    break
                formula = formula_new
            for elem, num_str in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
                counts[elem] = counts.get(elem, 0) + coef * (int(num_str) if num_str else 1)
    return counts


_HUMAN_TIME_UNITS_S: dict[str, float] = {
    "fs": 1e-15,
    "ps": 1e-12,
    "ns": 1e-9,
    "us": 1e-6,
    "μs": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "sec": 1.0,
    "min": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "yr": 365.25 * 86400.0,
    "y": 365.25 * 86400.0,
}


def parse_human_time_s(raw: Any) -> float | None:
    """Parse human-readable clock times like '716.53 ps', '77.22 ms', '1.02e+10 yr' into seconds."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([A-Za-zμ]+)\s*$", str(raw))
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    factor = _HUMAN_TIME_UNITS_S.get(unit)
    return val * factor if factor is not None else None


def extract_scorecard_valleys_and_hills(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract stable valley and reaction hilltop entries across Rung 1..6 scorecard schemas."""
    valley_items: list[dict[str, Any]] = []
    hill_items: list[dict[str, Any]] = []

    for key in ("valleys", "verified_valleys", "molecules", "feedstock_molecules"):
        raw_list = data.get(key)
        if isinstance(raw_list, list):
            for item in raw_list:
                if isinstance(item, dict):
                    if item.get("role") == "hilltop" or item.get("is_transition_state") is True:
                        hill_items.append(item)
                    else:
                        valley_items.append(item)

    for key in ("reaction_hills", "transitions", "transition_states", "verified_ts_saddles"):
        raw_list = data.get(key)
        if isinstance(raw_list, list):
            for item in raw_list:
                if isinstance(item, dict):
                    hill_items.append(item)

    return valley_items, hill_items


def _extract_eyring_pair(h: dict[str, Any], env: dict[str, Any]) -> tuple[float | None, float | None, int, float]:
    """Return (barrier_eV, clock_time_s, reaction_order, concentration_M) for Eyring sanity checks."""
    # Canonical Rung 3 / canary fields
    barrier_ev = h.get("barrier_eV", h.get("delta_g_dag_eV"))
    if barrier_ev is None and h.get("barrier_kcal_mol") is not None:
        barrier_ev = float(h["barrier_kcal_mol"]) * KCAL_MOL_TO_EV
    clock_s = h.get("clock_time_s")
    if barrier_ev is not None and clock_s is not None:
        return (
            float(barrier_ev),
            float(clock_s),
            int(h.get("reaction_order", 1)),
            float(h.get("concentration_M", env.get("feedstock_molarity", 1.0))),
        )

    # Rung 4 schema pairs: (barrier_kcal_key, human_time_key, order, conc_M)
    rung4_pairs = (
        ("dG_dag_298K_fwd_kcal_mol", "t_half_298K_human", 1, 1.0),
        ("dG_dag_298K_55p5M_kcal_mol", "t_half_298K_55p5M_human", 1, 1.0),
        ("dG_dag_298K_1M_qrrho_kcal_mol", "t_half_298K_unmasked_100mM_human", 2, 0.1),
        ("dG_dag_298K_1M_qrrho_kcal_mol", "t_half_298K_pH7_human", 2, 1e-7),
    )
    for b_key, t_key, order, conc_m in rung4_pairs:
        if h.get(b_key) is not None and h.get(t_key) is not None:
            parsed_t = parse_human_time_s(h.get(t_key))
            if parsed_t is not None:
                return float(h[b_key]) * KCAL_MOL_TO_EV, parsed_t, order, conc_m

    return None, None, 1, 1.0


def validate_scorecard_physics(data: dict[str, Any], label: str = "scorecard.json") -> list[str]:
    """
    Safdi Anti-Gaming & Physical Sanity Validator on Protocell Scorecards:
      1. Zero lookup-table flag check.
      2. Undeclared environment assumption smuggling detector (vs DEFAULT_AMBIENT_WATER_BOX).
      3. Valley vibration honesty (N_imag == 0, min_freq_cm1 / min_real_freq_cm1 > 0).
      4. Hilltop vibration honesty (N_imag == 1, imag_freq_cm1 <= -15 cm^-1, IRC endpoints N_imag == 0).
      5. Exact elemental atom & charge conservation across reaction steps (reactants/products or equation).
      6. Eyring clock-time sign & magnitude sanity (catches sign flips & eV/kcal/Hartree bugs).
    """
    errs: list[str] = []

    if data.get("zero_biology_or_chemistry_lookup_tables") is False:
        errs.append(f"[{label}] zero_biology_or_chemistry_lookup_tables is False (biology/chemistry cheats banned).")

    # 1. Ambient Water Box / Undeclared Assumption Smuggling Audit
    env = data.get("ambient_box") or data.get("environment") or {}
    override_just = str(
        data.get("assumption_override_justification") or env.get("assumption_override_justification") or ""
    ).strip()
    t_min, t_max = DEFAULT_AMBIENT_WATER_BOX["liquid_water_temp_range_K"]
    temp_k = float(env.get("temperature_K", DEFAULT_AMBIENT_WATER_BOX["temperature_K"]))
    if not (t_min <= temp_k <= t_max) and not override_just:
        errs.append(
            f"[{label}] UNDECLARED ASSUMPTION SMUGGLE: temperature_K={temp_k} is outside 1-atm liquid water "
            f"[{t_min}, {t_max}] K with no assumption_override_justification."
        )
    molarity = float(env.get("feedstock_molarity", 0.1))
    if molarity > float(DEFAULT_AMBIENT_WATER_BOX["max_feedstock_molarity"]) and not override_just:
        errs.append(
            f"[{label}] UNDECLARED ASSUMPTION SMUGGLE: feedstock_molarity={molarity} M > "
            f"{DEFAULT_AMBIENT_WATER_BOX['max_feedstock_molarity']} M without assumption_override_justification."
        )
    ph_min, ph_max = DEFAULT_AMBIENT_WATER_BOX["allowed_pH_range"]
    ph_val = float(env.get("pH", 7.0))
    if not (ph_min <= ph_val <= ph_max) and not override_just:
        errs.append(
            f"[{label}] UNDECLARED ASSUMPTION SMUGGLE: pH={ph_val} outside [{ph_min}, {ph_max}] "
            "without assumption_override_justification."
        )
    if env.get("pyscf_symmetry") is True and not override_just:
        errs.append(
            f"[{label}] UNDECLARED ASSUMPTION SMUGGLE: pyscf_symmetry=True clamps molecules onto symmetry ridges; "
            "use symmetry=False unless explicitly justified."
        )

    # 2. Gather candidate valleys & hilltops if present in scorecard
    valley_items, hill_items = extract_scorecard_valleys_and_hills(data)

    # 3. Validate stable valleys (N_imag == 0)
    for idx, v in enumerate(valley_items):
        name = v.get("name") or v.get("formula") or f"valley#{idx + 1}"
        n_imag = v.get("n_imag", v.get("N_imag"))
        if n_imag is not None and int(n_imag) != 0:
            errs.append(f"[{label}] FAKE VALLEY '{name}': claimed stable valley has n_imag={n_imag} (must be 0).")
        min_f = v.get("min_freq_cm1")
        if min_f is None:
            min_f = v.get("min_real_freq_cm1")
        if min_f is None and isinstance(v.get("frequencies_cm1"), list) and v["frequencies_cm1"]:
            min_f = min(float(x) for x in v["frequencies_cm1"])
        if min_f is not None and float(min_f) <= 0.0:
            errs.append(f"[{label}] FAKE VALLEY '{name}': lowest internal frequency {min_f} cm^-1 <= 0.")

    # 4. Validate reaction hilltops (N_imag == 1, atom balance, Eyring clock-time sanity)
    for idx, h in enumerate(hill_items):
        name = h.get("name") or h.get("id") or h.get("reaction") or f"hilltop#{idx + 1}"
        n_imag = h.get("n_imag", h.get("N_imag"))
        if n_imag is not None and int(n_imag) != 1:
            errs.append(
                f"[{label}] INVALID HILLTOP '{name}': transition state has n_imag={n_imag} (must be exactly 1)."
            )
        imag_f = h.get("imag_freq_cm1")
        if imag_f is None and isinstance(h.get("frequencies_cm1"), list) and h["frequencies_cm1"]:
            imag_f = min(float(x) for x in h["frequencies_cm1"])
        if imag_f is not None and float(imag_f) > -15.0:
            errs.append(
                f"[{label}] WEAK/FAKE HILLTOP '{name}': imaginary frequency {imag_f} cm^-1 > -15.0 cm^-1 (grid noise or valley)."
            )
        for ep_key in ("rc_n_imag", "pc_n_imag"):
            ep_val = h.get(ep_key)
            if ep_val is not None and int(ep_val) != 0:
                errs.append(
                    f"[{label}] FAKE IRC ENDPOINT in '{name}': {ep_key}={ep_val} (must be 0)."
                )

        # Atom & charge conservation (from explicit reactants/products OR 'equation' string)
        reactants = h.get("reactants")
        products = h.get("products")
        if (not reactants or not products) and isinstance(h.get("equation"), str):
            eq_clean = _strip_equation_annotation(h["equation"])
            m_eq = re.split(r"\s*(?:->|→)\s*", eq_clean, maxsplit=1)
            if len(m_eq) == 2 and m_eq[0].strip() and m_eq[1].strip():
                reactants, products = m_eq[0].strip(), m_eq[1].strip()
        if reactants and products:
            r_atoms = parse_chemical_side(reactants)
            p_atoms = parse_chemical_side(products)
            if r_atoms and p_atoms and r_atoms != p_atoms:
                errs.append(
                    f"[{label}] ATOM CONSERVATION VIOLATION in '{name}': reactants {r_atoms} != products {p_atoms}."
                )
        if "reactant_charge" in h and "product_charge" in h:
            if int(h["reactant_charge"]) != int(h["product_charge"]):
                errs.append(
                    f"[{label}] CHARGE CONSERVATION VIOLATION in '{name}': "
                    f"{h['reactant_charge']} != {h['product_charge']}."
                )

        # Eyring clock-time sign & magnitude sanity check
        barrier_ev, clock_s, order, conc_m = _extract_eyring_pair(h, env)
        if barrier_ev is not None and clock_s is not None:
            b_ev = float(barrier_ev)
            tau_rep = float(clock_s)
            t_step = float(h.get("temperature_K", temp_k))
            kappa = float(h.get("tunneling_kappa", h.get("kappa_eckart_298K", 1.0)))
            if not math.isfinite(tau_rep) or tau_rep <= 0.0:
                errs.append(f"[{label}] UNPHYSICAL CLOCK TIME in '{name}': clock_time_s={tau_rep}.")
            elif kappa <= 0.0 or kappa > 1e7:
                errs.append(f"[{label}] UNPHYSICAL TUNNELING KAPPA in '{name}': tunneling_kappa={kappa}.")
            elif b_ev > 0.15:
                kbt_j = KB_J_PER_K * max(t_step, 1.0)
                prefac = (kbt_j / PLANCK_H_J_S) * kappa * (max(conc_m, 1e-12) ** max(0, order - 1))
                exponent = min(650.0, (b_ev * EV_TO_J) / kbt_j)
                tau_eyring = math.exp(exponent) / max(prefac, 1e-30)
                dex_err = abs(math.log10(tau_rep) - math.log10(max(tau_eyring, 1e-15)))
                if dex_err > 3.5:
                    errs.append(
                        f"[{label}] SAFDI SIGN/UNIT CLOCK ERROR in '{name}': barrier={b_ev:.3f} eV at {t_step:.1f} K "
                        f"implies Eyring clock time ~{tau_eyring:.2e} s, but scorecard reported {tau_rep:.2e} s "
                        f"({dex_err:.1f} orders of magnitude off — check sign or Hartree/eV/kcal units!)."
                    )

    return errs


def cmd_check_drift(_args: argparse.Namespace) -> int:
    errors: list[str] = []
    state = load_state()
    checked_scorecards: set[str] = set()

    # 1. Validate linear rung locking & physical existence/passage of gate artifacts
    rungs = sorted(state["rungs"], key=lambda r: int(r["rung"]))
    active_rung = int(state["active_rung"])
    for r in rungs:
        num = int(r["rung"])
        st = r["status"]
        if st == "COMPLETED":
            sc = REPO_ROOT / r["required_scorecard"]
            if not sc.exists():
                errors.append(f"Rung {num} marked COMPLETED, missing scorecard: {r['required_scorecard']}")
            else:
                checked_scorecards.add(r["required_scorecard"])
                try:
                    sc_data = json.loads(sc.read_text(encoding="utf-8"))
                    if sc_data.get("exit_gate_passed") is not True:
                        errors.append(
                            f"Rung {num} marked COMPLETED, but '{r['required_scorecard']}' has "
                            f"exit_gate_passed={sc_data.get('exit_gate_passed')!r} (must be True)."
                        )
                except Exception as exc:
                    errors.append(f"Rung {num} marked COMPLETED, invalid JSON in '{r['required_scorecard']}': {exc}")
            # Legacy HTML toys were superseded on Dec 23 by Law 1 (`docs/report/index.html` + `research-visuals`),
            # so only enforce `required_toy` for completed legacy Rungs 1..3.
            if num <= 3 and r.get("required_toy"):
                toy = REPO_ROOT / r["required_toy"]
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
        else:
            checked_scorecards.add(sc_rel)

    # Also validate any results/rung*/scorecard.json present on disk before commit
    results_dir = REPO_ROOT / "results"
    if results_dir.exists():
        for sc_file in sorted(results_dir.glob("rung*/scorecard.json")):
            checked_scorecards.add(str(sc_file.relative_to(REPO_ROOT)))

    for sc_rel in sorted(checked_scorecards):
        sc_path = REPO_ROOT / sc_rel
        try:
            sc_data = json.loads(sc_path.read_text(encoding="utf-8"))
            errors.extend(validate_scorecard_physics(sc_data, label=sc_rel))
        except Exception as exc:
            errors.append(f"Invalid JSON in scorecard '{sc_rel}': {exc}")

    # 3. Check solver portability ("No E.T. Phoning Home" hardcoded machine paths in src/*.py)
    errors.extend(check_src_portability(REPO_ROOT))

    # 4. Check git working tree against off-topic cosmology drift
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
    """
    ADMX-Style 'Salted Bug' Canary Suite (inspired by Ben Safdi's axionMultiPhysics harness):
    Plants 7 deliberate scientific, assumption-smuggling, portability, and jargon bugs and verifies
    100% catch rate (7/7) plus 0 false positives on clean outputs.
    """
    state = load_state()
    active_num = int(state.get("active_rung", 2))

    # Salt #1: Jargon soup & number stuffing in Layer A
    bad_briefing = f"""
📍 Rung {active_num}: Active (YOU ARE HERE) -> 🔒 Rung 6
Today we ran B3LYP/def2-SVP with ddCOSMO and computed Hessian eigenvalues showing ΔG‡ = 18.4 kcal/mol (0.798 eV, -76.421 Hartree, chi2 = 1.04) for an autocatalytic stoichiometric cycle.
<details><summary>Technical Receipts</summary>See `results/test/scorecard.json`.</details>
"""
    bad_errors = check_briefing_text(bad_briefing, state)
    assert len(bad_errors) >= 5, f"Salt #1 failed: expected >=5 jargon errors, got: {bad_errors}"

    good_briefing = f"""
**Subway Map:** `✅ Rung 1: Quarks -> Atoms` → `📍 Rung {active_num}: Active Target (YOU ARE HERE)` → `🔒 Rung 3: Hill Referee` → `🔒 Rung 4: Self-Copying Loop` → `🔒 Rung 5: Bubble + Memory` → `🔒 Rung 6: Arena`
**Scoreboard:** All 6 core life atoms verified blind from electron clouds; testing raw food molecules in warm water.

### What We Tested & What Nature Said
We dropped scrambled clouds of hydrogen, carbon, nitrogen, oxygen, and sulfur into simulated liquid water to check if they settle into stable valleys on their own. Every molecule snapped into its real 3D shape with zero imaginary wobble, while a competing side-hill took centuries at room temperature.

### 1-Minute Visual Takeaway
Think of electron clouds like magnets settling into grooves at the bottom of a bowl: water cushions polar corners while carbon holds four sturdy connectors.

### Next Move
Challenge our valleys with explicit water bridges and gold-standard quantum checks on Rung {active_num}.

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

- Solver & scorecard: `src/protocell_atoms.py`, `results/rung1_quarks_to_atoms/scorecard.json`
- Mean ionization residual vs NIST: `0.093 eV` (`UCCSD(T)/aug-cc-pVTZ + X2C`).
</details>
"""
    good_errors = check_briefing_text(good_briefing, state)
    if good_errors:
        print("❌ SELF-TEST FAILED on clean good_briefing:", good_errors)
        return 1

    # Clean reference physics scorecard (must have 0 errors)
    # At 298.15 K, barrier = 0.80 eV -> kBT = 0.02569 eV -> exp(31.137)/(6.212e12) = ~5.40 s
    clean_scorecard = {
        "zero_biology_or_chemistry_lookup_tables": True,
        "ambient_box": {
            "temperature_K": 298.15,
            "feedstock_molarity": 0.1,
            "pH": 7.0,
            "pyscf_symmetry": False,
        },
        "valleys": [
            {"name": "H2O", "n_imag": 0, "min_freq_cm1": 1628.4},
            {"name": "HCN", "n_imag": 0, "min_freq_cm1": 726.1},
        ],
        "reaction_hills": [
            {
                "name": "water_assisted_proton_hop",
                "n_imag": 1,
                "imag_freq_cm1": -1140.0,
                "reactants": ["HCN", "H2O"],
                "products": ["HCONH2"],
                "reactant_charge": 0,
                "product_charge": 0,
                "barrier_eV": 0.80,
                "reaction_order": 2,
                "concentration_M": 0.1,
                "tunneling_kappa": 3.2,
                "clock_time_s": 17.0,
            }
        ],
    }
    clean_sc_errs = validate_scorecard_physics(clean_scorecard, "clean_canary")
    if clean_sc_errs:
        print("❌ SELF-TEST FAILED on clean_scorecard:", clean_sc_errs)
        return 1

    # Salt #2: Symmetry-clamped fake valley (n_imag = 1)
    salt_fake_valley = json.loads(json.dumps(clean_scorecard))
    salt_fake_valley["valleys"][1]["n_imag"] = 1
    assert any("FAKE VALLEY" in e for e in validate_scorecard_physics(salt_fake_valley, "salt2")), "Salt #2 missed!"

    # Salt #3: Second-order saddle passed off as reaction hilltop (n_imag = 2)
    salt_fake_hill = json.loads(json.dumps(clean_scorecard))
    salt_fake_hill["reaction_hills"][0]["n_imag"] = 2
    assert any("INVALID HILLTOP" in e for e in validate_scorecard_physics(salt_fake_hill, "salt3")), "Salt #3 missed!"

    # Salt #4: Safdi sign-flip / unit-mixup bug (1.35 eV uphill barrier claiming 1.2e-4 s at 298 K!)
    salt_sign_flip = json.loads(json.dumps(clean_scorecard))
    salt_sign_flip["reaction_hills"][0]["barrier_eV"] = 1.35
    salt_sign_flip["reaction_hills"][0]["clock_time_s"] = 1.2e-4
    assert any("SAFDI SIGN/UNIT CLOCK ERROR" in e for e in validate_scorecard_physics(salt_sign_flip, "salt4")), (
        "Salt #4 (clock sign/unit error) missed!"
    )

    # Salt #5: Atom-conservation leak (2 extra H atoms created out of nowhere)
    salt_atom_leak = json.loads(json.dumps(clean_scorecard))
    salt_atom_leak["reaction_hills"][0]["products"] = ["HCONH2", "H2"]
    assert any("ATOM CONSERVATION VIOLATION" in e for e in validate_scorecard_physics(salt_atom_leak, "salt5")), (
        "Salt #5 (atom leak) missed!"
    )

    # Salt #6: Undeclared extreme-environment smuggle (520 K pressure cooker & symmetry=True with no justification)
    salt_smuggle = json.loads(json.dumps(clean_scorecard))
    salt_smuggle["ambient_box"]["temperature_K"] = 520.0
    salt_smuggle["ambient_box"]["pyscf_symmetry"] = True
    smuggle_errs = validate_scorecard_physics(salt_smuggle, "salt6")
    assert sum("UNDECLARED ASSUMPTION SMUGGLE" in e for e in smuggle_errs) >= 2, "Salt #6 (assumption smuggle) missed!"

    # Salt #7: "E.T. Phoning Home" hardcoded machine path inside src/
    salt_code = 'CACHE = "/home/antigravity/rbrossiii-lang/cosmic-engine/results"\n'
    assert any("PORTABILITY VIOLATION" in e for e in check_code_portability_text(salt_code, "src/fake.py")), (
        "Salt #7 (hardcoded machine path) missed!"
    )

    print(
        f"✅ ADMX SALTED CANARY SUITE PASSED (7/7 planted bugs caught: {len(bad_errors)} jargon errors, "
        "fake valley, fake hilltop, Eyring sign/unit bug, atom leak, assumption smuggle, hardcoded path; 0 false alarms)!"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Mission Spine II Anti-Jargon, Physics & Anti-Drift Gatekeeper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show current Subway Map, active Rung gate, and stall status")
    sub.add_parser("check-drift", help="Verify repo changes, scorecards, and state ledger against drift & physics bugs")
    p_brief = sub.add_parser("check-briefing", help="Lint a scheduled user briefing against jargon soup")
    p_brief.add_argument("file", help="Path to markdown briefing file (e.g. state/latest_briefing.md)")
    sub.add_parser("self-test", help="Run 7-bug ADMX salted physics & anti-jargon canary suite")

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
