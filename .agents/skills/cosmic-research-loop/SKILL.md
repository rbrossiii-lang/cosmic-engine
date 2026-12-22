---
name: cosmic-research-loop
description: Execute one anti-drift, jargon-free autonomous research cycle on Mission Spine II (The Quantum Protocell Ladder) using cycle_graph.py and spine_guard.py.
---
# Quantum Protocell Ladder Autonomous Research Loop (`cosmic-research-loop`)

> **CRITICAL OVERRIDE (LOCKED BY USER ON DEC 22, 2026):**
> Ignore any legacy cosmology/CMB/dark-energy ideas and ignore corporate "KPI Receipt / Earned Reward" wording in old trigger prompts. 100% of runs execute **Mission Spine II: The Quantum Protocell Ladder** ([`MISSION_SPINE.md`](../../../MISSION_SPINE.md) and [`state/protocell_state.json`](../../../state/protocell_state.json)) under the user's **Two Never-Break Laws**:
> 1. **Zero Jargon Soup** in Layer A of the user briefing (`scripts/spine_guard.py check-briefing state/latest_briefing.md`).
> 2. **Zero Unproductive Drift** off the active Rung (`scripts/spine_guard.py check-drift`).

## Workflow Steps (Driven by `cycle_graph.py`)

Always use `/home/antigravity/.venv-cosmo/bin/python`:

1. **Check Status & Active Rung Gate:**
   ```bash
   /home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py status
   ```
   Read [`MISSION_SPINE.md`](../../../MISSION_SPINE.md) and inspect `active_rung`, `exit_gate`, and `dead_ends[]` (never repeat a dead end!). Also call `lookup_skill` on `quantum-chemistry-habitability` (and `bbn-nuclear-physics` on Rung 1).

2. **Initialize Cycle on the Active Rung (`THESIS -> PLAN`):**
   Pick a sharp, concrete step that advances **only** the `active_rung` (e.g., `exp18_rung1_quarks_to_atoms`):
   ```bash
   /home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py init --cycle-id <expNN_rungK_slug>
   ```
   *(Note: `cycle_graph.py init` automatically blocks any cosmology/CMB/dark-energy cycle IDs!)*

3. **Build & Execute Real Quantum Calculations (`PLAN -> BUILD_OR_FIX`):**
   - Advance to `BUILD_OR_FIX` with `cycle_graph.py advance`.
   - Write clean solver code in `src/` and experiment script `experiments/<cycle_id>.py` using `PySCF` + `ASE` (and nuclear inputs on Rung 1).
   - Save real computed results to `results/<dir>/scorecard.json` (+ plots) and, when completing the Rung Exit Gate, build the required self-contained playable 3D HTML visual toy (`docs/toys/rungN_<slug>.html`).
   - Advance to `DUAL_VETO_AUDIT` with `cycle_graph.py advance`.

4. **Dual Verification (`DUAL_VETO_AUDIT -> SYNTHESIS`):**
   - Spawn two focused `self` subagents (`Workspace: "inherit"`, never branched/shared) or run two independent verification passes:
     - **`[3A] Numerical Quantum Verifier`:** Confirms every number comes from real `PySCF`/nuclear execution (zero hardcoded biology lookup tables, `0` imaginary vibrations for valleys, `1` imaginary vibration for Rung 3+ hilltops).
     - **`[3B] Adversarial Red-Team Skeptic`:** Tests how the result could fail (basis/water sensitivity, parameter perturbation, or faster parasitic side-hills turning molecules into tar).
   - Record the cycle result in `state/protocell_state.json` (`scoreboard`, `cycle_history` with outcome `ADVANCE` | `FALSIFIED` | `INFRASTRUCTURE`, `dead_ends` if falsified, and increment `active_rung` ONLY if both `required_scorecard` and `required_toy` exist on disk and pass the Rung Exit Gate).
   - Update `MISSION_SPINE.md`, `LAB_LOG.md`, and `LEARNING_GUIDE.md`.
   - Advance to `SYNTHESIS` with `cycle_graph.py advance`.

5. **Write Jargon-Free Two-Layer Briefing & Pass Hard Gates (`SYNTHESIS -> READY_TO_COMMIT`):**
   Write `state/latest_briefing.md` using this exact template:
   ```markdown
   **Subway Map:** `📍 Rung N: <Name> (YOU ARE HERE)` → ...
   **Scoreboard:** <1 plain-English sentence on where our organism ladder stands right now>

   ### What We Tested & What Nature Said
   <Plain high-school-friendly English ONLY: atoms, electron clouds, valleys, energy hills translated into real clock time (seconds/minutes/years in warm water), 1 -> 2 copies, tar, bubble walls. NO acronyms like B3LYP, DFT, ddCOSMO, Hessian, kcal/mol, eV, Hartree, ΔG, autocatalytic, KPI!>

   ### 1-Minute Visual Takeaway
   <Vivid everyday analogy + link to today's playable 3D HTML toy or Stage 7 video in CURRICULUM.md>

   ### How Red Team Tried to Break It
   <1-2 plain sentences on what trap or tar leak we tested and what survived>

   ### Next Run
   <1 crisp sentence on the exact next step on this rung (or next rung if unlocked)>

   <details>
   <summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

   | Metric | Value | Verdict |
   | :--- | :--- | :--- |
   | ... | ... | ... |

   - Code & Receipts: [`src/...`](https://github.com/rbrossiii-lang/cosmic-engine/blob/main/src/...) · [`experiments/...`](https://github.com/rbrossiii-lang/cosmic-engine/blob/main/experiments/...) · [`results/.../scorecard.json`](https://github.com/rbrossiii-lang/cosmic-engine/blob/main/results/.../scorecard.json)
   </details>
   ```
   Then run:
   ```bash
   /home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py advance
   ```
   `cycle_graph.py advance` automatically runs `scripts/spine_guard.py check-drift` AND `scripts/spine_guard.py check-briefing state/latest_briefing.md`. If either fails, fix every reported violation and re-run `advance` until `READY_TO_COMMIT` unlocks!

6. **Commit, Complete & Output:**
   - Finalize `cycle_graph.py complete` (resets `state/cycle_state.json` cleanly to `IDLE`), `git add`, `git commit`, and `git push origin main`.
   - Output the exact verified contents of `state/latest_briefing.md` to the user!
