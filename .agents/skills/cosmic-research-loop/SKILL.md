---
name: cosmic-research-loop
description: Execute a 55-75 minute, 4+ sprint parallel marathon on Mission Spine II (The Quantum Protocell Ladder) using cycle_graph.py and spine_guard.py.
---
# Quantum Protocell Ladder — Multi-Sprint Marathon Loop (`cosmic-research-loop`)

> **CRITICAL OVERRIDE (LOCKED BY USER ON DEC 22, 2026):**
> 1. **100% Mission Focus:** Execute **Mission Spine II: The Quantum Protocell Ladder** ([`MISSION_SPINE.md`](../../../MISSION_SPINE.md) and [`state/protocell_state.json`](../../../state/protocell_state.json)). Ignore legacy cosmology/CMB/dark-energy topics and corporate "KPI / Earned Reward" fluff.
> 2. **NO 5-MINUTE RUNS — DEEP MARATHON MODE (`55–75` Minutes, `4+` Sprints, `4` CPU Cores):**
>    `cycle_graph.py` and `.agents/hooks/enforce_spine.py` **mechanically block** wrapping up early! You are the **Lab Director** on a 4-CPU, 15-GB RAM VM: delegate heavy quantum work across **waves of fresh parallel `self` subagents** (`Workspace: "inherit"`) so your main coordinator context never bloats, checkpoint commits to GitHub after each sprint, and **if a Rung Exit Gate finishes mid-run, promote `active_rung` and keep climbing straight into the NEXT Rung inside the same session!**
> 3. **Two Never-Break Laws:**
>    - **Zero Jargon Soup** in Layer A (`scripts/spine_guard.py check-briefing state/latest_briefing.md`).
>    - **Zero Unproductive Drift** (`scripts/spine_guard.py check-drift`).

---

## Multi-Sprint Marathon Execution Playbook

Always use `/home/antigravity/.venv-cosmo/bin/python`:

### 1. Sync & Inspect Active Rung (`status`)
```bash
/home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py status
```
Read [`MISSION_SPINE.md`](../../../MISSION_SPINE.md), inspect `active_rung`, `exit_gate`, and `dead_ends[]` (never repeat a dead end!), and call `lookup_skill` on `quantum-chemistry-habitability` (plus `bbn-nuclear-physics` on Rung 1).

### 2. Initialize Marathon (`init` -> `PLAN` -> `BUILD_OR_FIX`)
```bash
/home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py init --cycle-id <expNN_rungK_marathon_slug>
/home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py advance
```

### 3. Execute 4+ Deep Sprints Across Parallel Subagents (`BUILD_OR_FIX <-> DUAL_VETO_AUDIT`)
Repeat this loop until `cycle_graph.py advance` unlocks `SYNTHESIS` (`>= 4` sprints AND `>= 55` active minutes, wrap-up ceiling `75` min):

- **In `BUILD_OR_FIX` (Sprint `#k`):**
  - Spawn **2–3 parallel `self` subagents** (`Workspace: "inherit"`, `Model: "inherit"`) and use 4-core Python multiprocessing (`ProcessPoolExecutor(max_workers=4)`) so all 4 CPU cores stay saturated with real Schrödinger (`PySCF` + `ASE`) & nuclear calculations—NOT trivial 10-second toy scripts!
  - Examples of high-value multi-sprint progression inside a single 60-minute marathon:
    - **Sprint 1:** Core `PySCF` / nuclear solver + first full molecule/atom batch (`src/`, `experiments/`, `results/.../scorecard.json`).
    - **Sprint 2:** Accuracy & water-solvation escalation (upgrading basis sets / `CCSD(T)` or `MP2` spot-checks, explicit water molecules, `PySCF` analytical Hessian vibration verification: `0` imaginary frequencies for valleys, `1` imaginary frequency for hilltops).
    - **Sprint 3:** Adversarial Red-Team Tar & Dead-End Sweep (testing perturbed parameters, competing side-hills into tar, and building the playable 3D HTML visual toy `docs/toys/rungN_<slug>.html`).
    - **Sprint 4+:** If the current Rung Exit Gate is now satisfied, mark it `COMPLETED` and increment `active_rung` in `state/protocell_state.json`, `git commit && git push` a mid-marathon checkpoint, and **immediately start Sprint 4 on the NEXT Rung!** Otherwise, test the next wave of candidate molecules/reaction rings on the current Rung.
  - Once fresh files are written under `results/` (or `docs/toys/`), run:
    ```bash
    /home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py advance
    ```
- **In `DUAL_VETO_AUDIT` (Sprint `#k`):**
  - Verify **Numerical Quantum Honesty** (`0` lookup-table cheats, real `PySCF` execution, exact imaginary-vibration counts) and **Red-Team Skeptic Audit**.
  - Update `state/protocell_state.json` (`scoreboard`, `cycle_history`, `dead_ends` if falsified, and `active_rung` if Exit Gate passed) and commit/push an intermediate checkpoint when a Rung completes.
  - Run:
    ```bash
    /home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py advance
    ```
  - If `< 4` sprints or `< 55` minutes have elapsed, `cycle_graph.py` automatically loops you into **`BUILD_OR_FIX` for Sprint `#(k+1)`**—keep going! Once the marathon budget is met, it advances to **`SYNTHESIS`**.

### 4. Write ONE Unified Jargon-Free Briefing & Pass Ring-0 Gates (`SYNTHESIS -> READY_TO_COMMIT`)
Update `MISSION_SPINE.md`, `LAB_LOG.md`, and `LEARNING_GUIDE.md`, then write `state/latest_briefing.md` summarizing the **entire marathon** in under 230 plain-English words above `<details>`:
- Open with the **`📍 YOU ARE HERE` 6-Rung Subway Map** + **1-line plain Scoreboard**.
- Use **ONLY everyday words**: atoms, electron clouds, valleys, energy hills in **real clock time in warm water** (seconds / minutes / years), `1 → 2` copies, tar, and bubble walls.
- **ZERO** banned acronyms or raw energy units (`B3LYP`, `def2-SVP`, `DFT`, `CCSD(T)`, `ddCOSMO`, `Hessian`, `kcal/mol`, `eV`, `Hartree`, `ΔG`, `autocatalytic`, `amphiphilic`, `KPI`, `ln Z`, `χ²`) in Layer A!
- Put the full multi-sprint technical table, `PySCF` energies/vibrations, and clickable GitHub links inside `<details><summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>...</details>`.
- Run:
  ```bash
  /home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py advance
  ```
  (Must exit `0` and unlock `READY_TO_COMMIT`!)

### 5. Finalize, Push & Report (`complete`)
- Run `/home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py complete`
- Clean temporary files, `git add`, `git commit`, and `git push origin main`
- Output the exact verified contents of `state/latest_briefing.md` to the user.
