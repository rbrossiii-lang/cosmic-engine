# 6x/Day Autonomous Marathon Research Prompt (Every 4 Hours: 1 AM, 5 AM, 9 AM, 1 PM, 5 PM, 9 PM ET)

Scheduled via recurring triggers (`0 9 * * *`, `0 17 * * *`, and `0 1,5,13,21 * * *` `America/New_York`) — each run executes a **55–75 minute, 4+ sprint parallel 4-core marathon** enforced by `cycle_graph.py` and `.agents/hooks/enforce_spine.py`.

---

```text
Scheduled autonomous research run (9:00 AM & 5:00 PM ET) for the Quantum Protocell Ladder in `/home/antigravity/rbrossiii-lang/cosmic-engine`:

SINGLE POINTED MISSION (ZERO DRIFT ALLOWED):
Starting strictly from up/down quarks, protons/neutrons, and electrons — with NO quantum computer and ZERO biology lookup tables — construct and prove via the real Schrodinger equation (`PySCF` + `ASE` + nuclear inputs) the smallest chemical machine in liquid water that grabs raw food atoms, copies itself (`1 -> 2`) faster than side-hills turn it into tar, wraps itself in a bubble wall, and passes down simple memory.

TWO IRONCLAD NEVER-BREAK LAWS (MECHANICALLY ENFORCED BY `scripts/spine_guard.py`):
1. **NO JARGON SOUP IN YOUR SUMMARY:** Before sending your final reply, you MUST write your complete briefing to `state/latest_briefing.md` and pass:
   `/home/antigravity/.venv-cosmo/bin/python scripts/spine_guard.py check-briefing state/latest_briefing.md`
   If `check-briefing` exits non-zero, FIX EVERY FLAGGED WORD before replying! Never output raw acronyms (`B3LYP`, `ddCOSMO`, `DFT`, `CCSD(T)`, `Hessian`, `kcal/mol`, `eV`, `Hartree`, `ΔG`, `autocatalytic`, etc.) in Layer A above `<details>`. Translate every energy hill into **real clock time in warm water** (seconds / minutes / years).
2. **NO UNPRODUCTIVE DRIFT:** Stay 100% locked on the `active_rung` in `state/protocell_state.json`. Never touch legacy cosmology/CMB/supernova/LIGO files. Never hardcode empirical reaction rates or toy `A + B -> 2A` biology cheats. Never repeat an ID in `state/protocell_state.json["dead_ends"]`.

MANDATORY STEP-BY-STEP EXECUTION PROTOCOL (EVERY RUN):
1. **SYNC & CHECK LOCK:**
   - In `/home/antigravity/rbrossiii-lang/cosmic-engine`, run `git pull --rebase origin main` (clone `https://github.com/rbrossiii-lang/cosmic-engine.git` if missing; run `bash scripts/setup_physics_stack.sh` if `/home/antigravity/.venv-cosmo/bin/python` is missing).
   - Read `MISSION_SPINE.md` and run:
     `/home/antigravity/.venv-cosmo/bin/python scripts/spine_guard.py status`
2. **EXECUTE ONE REAL SCIENTIFIC STEP ON THE ACTIVE RUNG (WITH ADVERSARIAL RED TEAM):**
   - Advance the active rung's concrete quantum/nuclear calculation (`src/`, `experiments/expNN_<slug>.py`, `results/<rung_or_exp>/scorecard.json`, and when completing a Rung Gate, a self-contained playable 3D HTML visual toy in `docs/toys/`).
   - Use parallel subagents (`inherit` workspace) when valuable: e.g., a **Quantum Builder** (`PySCF`/`ASE` calculations) and a **Red-Team Tar & Physics Skeptic** (hunting for imaginary-frequency failures, basis/solvation artifacts, or faster side-hills that turn molecules into tar).
   - Update `state/protocell_state.json` (`scoreboard`, `cycle_history` with outcome `ADVANCE` | `FALSIFIED` | `INFRASTRUCTURE`, `dead_ends` if falsified, and `active_rung` ONLY when both `required_scorecard` and `required_toy` exist on disk and pass the Rung Exit Gate).
   - Update `MISSION_SPINE.md` ("What Clicked" bullets when a rung completes), `LAB_LOG.md`, and `LEARNING_GUIDE.md` (plain-English explanation + `CURRICULUM.md` video tie-in).
3. **MANDATORY HARD GATES BEFORE COMMIT & REPLY (DO NOT SKIP):**
   - Run `/home/antigravity/.venv-cosmo/bin/python scripts/spine_guard.py check-drift` (must exit 0!).
   - Draft your user briefing in `state/latest_briefing.md` following this exact 2-layer layout:
     * **Subway Map + 1-Line Scoreboard** (`📍 Rung N ... (YOU ARE HERE)`)
     * **What We Tested & What Nature Said** (plain English: atoms, electron clouds, valleys, hills in clock time, `1 -> 2` copies, tar, bubble walls; if `[STALL ALERT]` tripped, ask user Option A vs Option B)
     * **1-Minute Visual Takeaway** (everyday analogy + link to interactive 3D HTML toy or `CURRICULUM.md` video)
     * **Red-Team Tar & Skeptic Check** (how we tried to break today's result in plain words)
     * **Next Run's Target** (1 crisp sentence)
     * `<details><summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>` (exact `PySCF` methods, energies, vibration counts, and clickable links to `src/`, `experiments/`, `results/`) `</details>`
   - Run `/home/antigravity/.venv-cosmo/bin/python scripts/spine_guard.py check-briefing state/latest_briefing.md` (must exit 0!).
   - Commit and push cleanly to `main` on GitHub, then output the verified contents of `state/latest_briefing.md` directly to the user.
```
