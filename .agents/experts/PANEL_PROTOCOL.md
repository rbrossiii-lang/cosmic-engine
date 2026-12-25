# Isolated-Context Science SME Panel & Shared Expert Board

> **Why This Exists (Boris Cherny Context-Window Isolation × Ben Safdi Blind Adversarial Review):**
> Loading nuclear physics, quantum wavefunctions, liquid-water tunneling kinetics, prebiotic tar chemistry, minimal-cell biophysics, and red-team code auditing into **one** agent's context window bloats tokens and dilutes attention.
> Instead, these expert playbooks live in `.agents/experts/` (**NOT** `.agents/rules/`), so they cost **zero tokens** in the Lab Director's context window. Each sprint, the **Lab Director** spawns focused `self` subagents (`Workspace: "inherit"`), each loading **only its own SME card** in a fresh 100%-dedicated context window and writing structured findings into the **Shared Expert Board**:
> `results/<active_rung_dir>/expert_board/sprint<k>_<expert_id>.json`

---

## The Iron Firewall: "Domain Experts Propose & Attack; Only the Schrödinger Equation Decides"

1. **No Authority Cheats (`Zero Biology Lookup Tables`):**
   - `[SME-3] Prebiotic Network & Tar-Hunter Chemist` and `[SME-4] Minimal-Cell Biophysicist & Origins Microbiologist` bring full domain intuition about *what physical problems a living machine in water must solve* (avoiding tar sinks, dilution death, equilibrium stall, osmotic bursting, and memory scrambling).
   - However, **zero biological or chemical claims are ever accepted on textbook authority**. Every candidate molecule, metal helper, bubble-wall monomer, bond valley (`0` imaginary vibrations), and energy hill (`1` imaginary vibration) MUST be computed from scratch by `[SME-1]` and `[SME-2]` using `PySCF` + `ASE`.
2. **No Self-Grading (`Safdi Blind Review Rule`):**
   - `[SME-5] Safdi Blind Assumption & Bug Red-Team Auditor` MUST always run in a **fresh `self` subagent context that did NOT write the sprint's solver code**, checking the immutable `state/locked_rubric.json` and hunting for undeclared assumptions.

---

## Which Experts to Dispatch by Rung

| Rung | Active Builder / Domain SMEs (Parallel `BUILD_OR_FIX` Wave) | Mandatory Blind Auditor (`DUAL_VETO_AUDIT`) |
| :--- | :--- | :--- |
| **Rung 2 (`Atoms -> Water & Food`)** | `quantum_chemist` + `water_kinetics_physicist` + `prebiotic_tar_chemist` | `safdi_blind_auditor` |
| **Rung 3 (`Quantum Hill Referee`)** | `quantum_chemist` + `water_kinetics_physicist` + `prebiotic_tar_chemist` | `safdi_blind_auditor` |
| **Rung 4 (`Self-Copying Loop 1 -> 2`)** | `prebiotic_tar_chemist` + `minimal_cell_biophysicist` + `quantum_chemist` + `water_kinetics_physicist` | `safdi_blind_auditor` |
| **Rung 5 (`Bubble Wall + Memory`)** | `minimal_cell_biophysicist` + `quantum_chemist` + `water_kinetics_physicist` + `prebiotic_tar_chemist` | `safdi_blind_auditor` |
| **Rung 6 (`Smaller & Tougher Arena`)** | All 4 Domain SMEs competing to shrink atom count & speed slowest hill | `safdi_blind_auditor` |

**Morning & Evening User Recaps ONLY (`9:00 AM` & `5:00 PM ET`):** After `safdi_blind_auditor` signs off, dispatch **`[SME-6] research_visuals_reporter`** (`.agents/experts/media_storyteller.md`) using `.agents/skills/research-visuals/SKILL.md` to generate **2–4 subtractive pure-`#FFFFFF` visuals** (2× HTML/SVG charts/timelines + restrained editorial Nano Banana illustrations on `#FFFFFF`) + a newcomer-first 4-part brief (Big Goal, What We Did & Why, Findings, Next Step). Off-hour runs (`1 AM`, `5 AM`, `1 PM`, `9 PM ET`) skip `[SME-6]` and log silently.

**Weekly RSI-Light Maintenance (`Sunday 7:00 PM ET` or Post-Rung):** Dispatch **`[SME-7] lab_hr_improver`** (`.agents/experts/lab_hr_improver.md`) to turn the week's `safdi_blind_auditor` bugs into crisp 1-line SME card rules, prune stale/conflicting instructions, consolidate duplicated boilerplate into `src/quantum_core.py`, and flag the single biggest bottleneck on `active_rung`—never modifying the Mission Spine II scientific goal or rubric gates.

**Shared Verified Primitives (`src/quantum_core.py`):** All builder SMEs (`[SME-1]`–`[SME-4]`) MUST import shared quantum/aqueous utilities from `src/quantum_core.py` (diffuse anion basis selection, `def2-universal-jkfit` DF-solvent SCF builder, `2D <-> 4D` Hessian conversion, positive-mode TS thermo filter, COM dipoles, exact Clebsch-Gordan spin balance, `water_pkw(T)`, aligned Eckart/Wigner switch, and diffusion caps) rather than re-implementing them per file.

---

## Shared Expert Board Feed Schema (`results/<rung_dir>/expert_board/sprint<k>_<expert_id>.json`)

Every spawned SME subagent writes its machine-readable brief to the Shared Expert Board before returning a `<250-word` digest to the Lab Director:

```json
{
  "sprint": 1,
  "rung": 2,
  "expert_id": "quantum_chemist",
  "verdict": "PASS",
  "key_findings": [
    "All 9 feedstock molecules relaxed from 0.25 A scrambled 3D coordinates with symmetry=False to N_imag = 0 valleys."
  ],
  "quantitative_receipts": {
    "molecules_verified": 9,
    "ccsd_t_vs_dft_mae_eV": 0.084
  },
  "declared_assumptions": [
    "PySCF symmetry=False, T=298.15 K, ddCOSMO eps=78.4, 1 atm"
  ],
  "risks_or_tar_warnings": [
    "HCN hydrolysis requires explicit H2O proton-shuttle check on Rung 3."
  ],
  "next_sprint_handoff": "Escalate basis to def2-TZVPPD + explicit H2O microsolvation check."
}
```
