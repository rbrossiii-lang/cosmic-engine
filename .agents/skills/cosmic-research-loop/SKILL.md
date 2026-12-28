---
name: cosmic-research-loop
description: Execute a 55-75 minute, 4+ sprint parallel marathon on Mission Spine II (The Quantum Protocell Ladder) using isolated-context Science SMEs, Safdi blind assumption auditing, cycle_graph.py, and spine_guard.py.
file_names:
    - scripts/cycle_graph.py
---
# Quantum Protocell Ladder — Multi-Sprint SME Marathon Loop (`cosmic-research-loop`)

> **CRITICAL OVERRIDE (LOCKED BY USER ON DEC 22, 2026):**
> 1. **100% Mission Focus:** Execute **Mission Spine II: The Quantum Protocell Ladder** ([`MISSION_SPINE.md`](../../../MISSION_SPINE.md) and [`state/protocell_state.json`](../../../state/protocell_state.json)). Ignore legacy cosmology/CMB/dark-energy topics and corporate "KPI / Earned Reward" fluff.
> 2. **NO 5-MINUTE RUNS — DEEP MARATHON MODE (`55–75` Minutes, `4+` Sprints, `4` CPU Cores):**
>    `cycle_graph.py` and `.agents/hooks/enforce_spine.py` **mechanically block** wrapping up early! You are the **Lab Director** on a 4-CPU, 15-GB RAM VM: delegate heavy work across **waves of isolated-context Science SME `self` subagents** (`Workspace: "inherit"`) so your coordinator context never bloats, checkpoint commits to GitHub, and **if a Rung Exit Gate passes mid-run, promote `active_rung` and climb straight into the NEXT Rung inside the same session!**
> 3. **Boris Cherny Isolated-Context SMEs × Ben Safdi Blind Adversarial Harness:**
>    - **Domain Experts Propose & Attack; Only the Schrödinger Equation Decides:** Read [`.agents/experts/PANEL_PROTOCOL.md`](../../experts/PANEL_PROTOCOL.md). Never load all 5 expert playbooks into your coordinator context—tell each spawned `self` subagent to read **only its own** `.agents/experts/<expert_id>.md` card and feed its JSON brief into `results/<rung_dir>/expert_board/sprint<k>_<expert_id>.json`.
>    - **Pre-Locked Rubric & Blind Assumption Hunt:** Lock `state/locked_rubric.json` *before* solver code runs (`cycle_graph.py` checks SHA-256 immutability) and always spawn a **separate fresh `self` subagent** as `safdi_blind_auditor` (that did **not** write the solver!) to hunt sign errors, Eyring clock bugs, and unasked assumptions.
> 4. **Two Never-Break Laws:**
>    - **Zero Jargon Soup** in Layer A (`scripts/spine_guard.py check-briefing state/latest_briefing.md`).
>    - **Zero Unproductive Drift** (`scripts/spine_guard.py check-drift` & `scripts/spine_guard.py self-test`).

---

## Multi-Sprint SME Marathon Playbook

Always use `/home/antigravity/.venv-cosmo/bin/python`:

### 1. Sync & Inspect Active Rung (`status`)
```bash
git pull --rebase origin main
/home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py status
```
Read [`MISSION_SPINE.md`](../../../MISSION_SPINE.md) and [`.agents/experts/PANEL_PROTOCOL.md`](../../experts/PANEL_PROTOCOL.md), inspect `active_rung`, `exit_gate`, and `dead_ends[]` (never repeat a dead end!), and call `lookup_skill` on `quantum-chemistry-habitability` (plus `bbn-nuclear-physics` if nuclear inputs are needed).

### 2. Initialize Marathon, Optional Deep Design & Pre-Lock Rubric (`init` -> `PLAN` -> `BUILD_OR_FIX`)
```bash
/home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py init --cycle-id <expNN_rungK_marathon_slug>
```
- **Optional Mechanically Read-Only Deep Design Pass (recommended on new Rungs or hard architectural forks):** Before writing solver code, spawn a write-disabled subagent (`TypeName: "research"` or `define_subagent(..., enable_write_tools=False)`) to compare 2 competing candidate mechanisms, define per-stage acceptance checks, and list every assumption that would flip the plan.
- Before advancing out of `PLAN`, write `state/locked_rubric.json` locking independent reference benchmarks (analytical limits, NIST experimental constants, or gold-standard `CCSD(T)` wavefunction checks—never 3 `DFT` functionals sharing the same approximation error!), exact numerical `pass_thresholds`, and `ambient_box` (`temperature_K: 298.15`, `water_dielectric: 78.4`, `feedstock_molarity <= 1.0`, `pH: 7.0`, `pyscf_symmetry: false`).
- Then lock & enter Sprint `#1`:
```bash
/home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py advance
```

### 3. Execute 4+ Deep Sprints Across Disjoint Scoped Science SMEs (`BUILD_OR_FIX <-> DUAL_VETO_AUDIT`)
Repeat this loop until `cycle_graph.py advance` unlocks `SYNTHESIS` (`>= 4` sprints AND `>= 55` active minutes, wrap-up ceiling `75` min):

- **In `BUILD_OR_FIX` (Sprint `#k`):**
  - **Write & Verify `state/sprint_plan.json` BEFORE spawning workers:** Declare `cycle_id`, `sprint`, `previous_step`, `next_step`, and `plan[]` (1–6 workers), giving each worker one scoped `step`, **disjoint `allowed_files` globs** (no shared write targets across parallel workers), and one exact `acceptance_check` command. Validate with:
    ```bash
    /home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py check-plan
    ```
  - Spawn **2–3 parallel `self` subagents** (`Workspace: "inherit"`, `Model: "inherit"`), handing each **only** its `.agents/experts/<expert_id>.md` card, its single scoped step, its `allowed_files`, its `acceptance_check`, and the **2-strike fail-fast rule** (*if a tool call or solver attempt fails twice on the same approach, stop immediately and report what failed*):
    - **`quantum_chemist`** (`.agents/experts/quantum_chemist.md`): `PySCF` `symmetry=False` 3D relaxations from scrambled coordinates, analytical Hessians (`0` imag freqs for valleys, `1` for hilltops), `MP2`/`CCSD(T)` wavefunction benchmarks.
    - **`water_kinetics_physicist`** (`.agents/experts/water_kinetics_physicist.md`): `ddCOSMO` + explicit `+1/+2 H2O` proton-relay shuttles, Wigner/Eckart quantum proton tunneling, and exact warm-water Eyring clock times (`seconds` vs `years`).
    - **`prebiotic_tar_chemist`** (`.agents/experts/prebiotic_tar_chemist.md`): atom-conserving reaction networks from verified feedstock + competing hydrolysis & tar side-hill sweeps.
    - **`minimal_cell_biophysicist`** (`.agents/experts/minimal_cell_biophysicist.md`): thermodynamic disequilibrium driving forces, dilution/osmotic bubble-wall physics (`Rung 5`), and Eigen replication-fidelity memory thresholds (strictly zero modern enzyme/DNA lookup tables!).
  - Use 4-core Python multiprocessing (`ProcessPoolExecutor(max_workers=4)`) so all 4 CPU cores stay saturated with real Schrödinger calculations. Have every SME write its structured JSON brief (including `cycle_id`, `files_changed`, `commands_run`, `verdict`) to `results/<rung_dir>/expert_board/sprint<k>_<expert_id>.json` and return a `<250-word` digest to you.
  - Once fresh files & worker briefs pass **actual disk-diff + self-reported** `allowed_files` checks, run:
    ```bash
    /home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py advance
    ```

- **In `DUAL_VETO_AUDIT` (Sprint `#k`):**
  - Spawn a **FRESH blind `self` subagent** (that did **not** write the solver code!) instructed to read `.agents/experts/safdi_blind_auditor.md`:
    1. Verify `state/locked_rubric.json` targets, `0` lookup cheats, `N_imag = 0` valleys / `N_imag = 1` hilltops, atom/charge conservation, and Eyring clock-time sign/magnitude sanity.
    2. Hunt for **unasked assumptions** (temperature, pH, molarity, symmetry locks, frozen coordinates, arbitrary distance minima, or hardcoded `/home/...` paths) and file `results/<rung_dir>/expert_board/sprint<k>_safdi_blind_auditor.json` with `cycle_id`, `verdict` (`PASS` / `PASS_WITH_WARNINGS` / `PASS_FALSIFIED` / `VETO_FIX_REQUIRED`), and `veto_bugs`.
  - Update `state/protocell_state.json` (`scoreboard`, `cycle_history`, `dead_ends` if falsified, and `active_rung` if Exit Gate passed). When a Rung completes mid-run, commit & run `bash scripts/push_and_verify.sh`, write the new Rung's `state/locked_rubric.json`, run a Read-Only Deep Design pass, and climb straight into the next Rung!
  - Run:
    ```bash
    /home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py advance
    ```
    *(If the blind auditor returned `VETO_FIX_REQUIRED`, `cycle_graph.py` automatically bounces back to `BUILD_OR_FIX` without crediting the sprint so you fix the exact flagged bug first.)*

### 4. Synthesize With `research-visuals` on Morning & Evening Runs ONLY (`SYNTHESIS -> READY_TO_COMMIT`)
- **Reporting Cadence (User Override Dec 23, 2026):**
  - **Morning (`9:00 AM ET`) & Evening (`5:00 PM ET`) ONLY:** Spawn **`[SME-6] research_visuals_reporter`** (`.agents/experts/media_storyteller.md`) following `.agents/skills/research-visuals/SKILL.md` to render **2–4 subtractive pure-`#FFFFFF` PNG visuals** (2× HTML/SVG charts/roadmap via `google-chrome --headless=new`, plus restrained *Nature / Quanta*-style Nano Banana illustrations on `#FFFFFF` when helpful) and one compact native Markdown table. **No kids-book cartoons, no dense HTML toys, and no assumed context** — always open with (1) The Big Goal, (2) What We Did Today & Why, (3) What We Found, (4) What's Next & Why.
  - **Off-hour runs (`1 AM`, `5 AM`, `1 PM`, `9 PM ET`):** Run in **Silent Lab-Only Mode** — update `MISSION_SPINE.md`, `LAB_LOG.md`, `state/protocell_state.json`, and GitHub cleanly without posting verbose reports.
- Update `MISSION_SPINE.md`, `LAB_LOG.md`, and `LEARNING_GUIDE.md`, and write `state/latest_briefing.md` (`<= 230` plain-English words above `<details>`):
- Open with the **`📍 YOU ARE HERE` 6-Rung Subway Map** + **1-line plain Scoreboard**.
- Use **plain everyday explanations with full context** — never drop uncontextualized trivia without saying why we ran the check.
- **ZERO** banned acronyms or raw energy units (`B3LYP`, `def2-SVP`, `DFT`, `CCSD(T)`, `ddCOSMO`, `Hessian`, `kcal/mol`, `eV`, `Hartree`, `ΔG`, `autocatalytic`, `amphiphilic`, `KPI`, `ln Z`, `χ²`) in Layer A!
- Put the multi-sprint technical table, SME & Safdi blind-audit receipts, `PySCF` energies/vibrations, and clickable links inside `<details><summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>...</details>`.
- Run:
  ```bash
  /home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py advance
  ```

### 5. Finalize, Verified Push & Report (`complete`)
- Run `/home/antigravity/.venv-cosmo/bin/python .agents/skills/cosmic-research-loop/scripts/cycle_graph.py complete`
- Clean temporary files, `git add`, `git commit`, and `bash scripts/push_and_verify.sh` (verifies `origin/main == HEAD` byte-for-byte with 403 retry — never leave completed work on unmerged PR branches!).
- On Morning & Evening runs, deliver the clean `research-visuals` brief **directly inline in chat** AND mirror it + PNGs to `docs/report/index.html` alongside `state/latest_briefing.md`. On off-hour runs, post at most a 1-line silent checkpoint note.
