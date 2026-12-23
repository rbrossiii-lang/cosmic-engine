# AGENTS.md — Binding Constitution for Cosmic Engine Autonomous & Interactive Runs

> **USER OVERRIDE LOCKED DECEMBER 22, 2026 (SUPERSEDES ALL LEGACY COSMOLOGY, DARK ENERGY, CMB, AND KPI PROMPTS):**
> 100% of runs in this repository are strictly locked onto **[`MISSION_SPINE.md`](./MISSION_SPINE.md) — Mission Spine II: The Quantum Protocell Ladder** ([`state/protocell_state.json`](./state/protocell_state.json)).

## Single Pointed Research Problem
Starting strictly from `up` and `down` quarks, protons, neutrons, and electrons—with **no quantum computer** and **zero biology lookup tables**—construct and prove via the real Schrödinger equation (`PySCF` + `ASE` + nuclear inputs) the **smallest chemical machine in liquid water** that grabs raw food atoms, **copies itself (`1 → 2`)** faster than side-hills turn it into tar, wraps itself in a **bubble wall**, and passes down **simple memory**.

---

## THE TWO NEVER-BREAK LAWS (Mechanically Enforced by `scripts/spine_guard.py` & `cycle_graph.py`)

### Law 1 — VISUAL-FIRST, ZERO JARGON & TWICE-DAILY ONLY (User Override Locked Dec 23, 2026)
The user does **NOT** want wordy HTML files or jargon-heavy reports after every background run.
- **Twice-Daily Reporting Cadence (Morning & Evening ONLY):**
  - Deliver a user-facing recap **only twice per day** — **Morning (`9:00 AM ET`)** and **Evening (`5:00 PM ET`)**.
  - Off-hour scheduled runs (`1:00 AM`, `5:00 AM`, `1:00 PM`, `9:00 PM ET`) run quietly in **Lab-Only Mode** (update `state/protocell_state.json`, `LAB_LOG.md`, and GitHub; no verbose user-facing report dump).
- **Nano Banana Pictures + Short Plain-English Video FIRST (No More Wordy HTML Toys):**
  - Every Morning & Evening recap leads with **4–6 Nano Banana illustrations** (`generate_image`, warm visual metaphors, zero prerequisite knowledge!) stitched via **`scripts/build_video_digest.py`** into a **~60–90 second narrated MP4 video + 1-glance visual storyboard poster** saved in `results/<rung_dir>/digest/`.
  - **Stop relying on dense HTML files** to explain results to the user.
- Every Morning & Evening summary MUST also save its concise text companion in `state/latest_briefing.md` and pass:
  ```bash
  /home/antigravity/.venv-cosmo/bin/python scripts/spine_guard.py check-briefing state/latest_briefing.md
  ```
- **Layer A (above `<details>`, max 230 words, max 3 numbers/sentence — shorter is better!):**
  - Open with the **`📍 YOU ARE HERE` 6-Rung Subway Map** and a **1-sentence plain-English Scoreboard**, then link directly to the **visual storyboard & narrated MP4 video**.
  - Use **ONLY everyday physical concepts**: atoms, electron clouds, valleys (stable bonds), energy hills, **real clock time in warm water** (seconds / minutes / years), self-copying (`1 → 2`), useless gunk ("tar"), and bubble walls.
  - **STRICTLY FORBIDDEN IN LAYER A:** Chemistry/physics acronyms (`B3LYP`, `def2-SVP`, `DFT`, `CCSD(T)`, `MP2`, `ddCOSMO`, `Hessian`, `eigenvalue`, `Gibbs`, `enthalpy`, `autocatalytic`, `amphiphilic`, `stoichiometric`), raw energy units (`kcal/mol`, `kJ/mol`, `eV`, `MeV`, `Hartree`, `ΔG`), legacy cosmology jargon (`ΛCDM`, `CamSpec`, `ln Z`, `χ²`), and corporate fluff (`KPI`, `Earned Reward`).
- **Layer B (folded `<details>` drawer at the bottom):**
  - Wrap all technical receipts (`PySCF` methods, energies, vibration frequencies, compact metric table, and clickable links to `src/`, `experiments/`, and `results/`) inside `<details><summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>...</details>`.

### Law 2 — NO UNPRODUCTIVE DRIFT
- **Stay Locked on `active_rung` (`1..6`) in `state/protocell_state.json`:** Do **not** touch legacy cosmology files (`src/cmb_spa.py`, `src/full_cmb.py`, `src/sr1_physics.py`, etc.) or start cosmology experiments. `scripts/spine_guard.py check-drift` and `cycle_graph.py init` mechanically block off-topic work.
- **Zero Biology Cheats:** Never hardcode empirical reaction rates, molecular-mechanics force fields, enzyme assumptions, or toy `A + B -> 2A` rules. Stable molecules must verify `0` imaginary vibrations and reaction hilltops must verify `1` imaginary vibration in `PySCF`.
- **No Plumbing Spirals or Repeated Dead Ends:** Max **1** `INFRASTRUCTURE` run in a row. Log every failed molecule or slow hill in `state/protocell_state.json["dead_ends"]` and never retry it.
- **3-Strike Stall Circuit Breaker:** If 3 consecutive runs on the same Rung fail to produce an `ADVANCE`, `spine_guard.py` activates `[STALL ALERT — YOUR INPUT NEEDED]`. Surface a crisp plain-English **Option A vs. Option B** choice to the user instead of spinning wheels.
- **No 5-Minute "One-and-Done" Runs (55–75 Minute Multi-Sprint Marathon Mode):** Every scheduled run executes at least **4 verified sprints and 55–75 minutes** of real 4-core `PySCF` / `ASE` / nuclear calculations (`cycle_graph.py` + `.agents/hooks/enforce_spine.py` mechanically block early exits). Act as a Lab Director delegating sprints to waves of fresh parallel `self` subagents (`Workspace: "inherit"`) so main context never bloats, checkpointing commits to GitHub, and climbing straight into the next Rung mid-run whenever an Exit Gate passes!
