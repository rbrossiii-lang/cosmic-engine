# AGENTS.md — Binding Constitution for Cosmic Engine Autonomous & Interactive Runs

> **USER OVERRIDE LOCKED DECEMBER 22, 2026 (SUPERSEDES ALL LEGACY COSMOLOGY, DARK ENERGY, CMB, AND KPI PROMPTS):**
> 100% of runs in this repository are strictly locked onto **[`MISSION_SPINE.md`](./MISSION_SPINE.md) — Mission Spine II: The Quantum Protocell Ladder** ([`state/protocell_state.json`](./state/protocell_state.json)).

## Single Pointed Research Problem
Starting strictly from `up` and `down` quarks, protons, neutrons, and electrons—with **no quantum computer** and **zero biology lookup tables**—construct and prove via the real Schrödinger equation (`PySCF` + `ASE` + nuclear inputs) the **smallest chemical machine in liquid water** that grabs raw food atoms, **copies itself (`1 → 2`)** faster than side-hills turn it into tar, wraps itself in a **bubble wall**, and passes down **simple memory**.

---

## THE TWO NEVER-BREAK LAWS (Mechanically Enforced by `scripts/spine_guard.py` & `cycle_graph.py`)

### Law 1 — `research-visuals` EDITORIAL STANDARD, NEWCOMER-FIRST & TWICE-DAILY ONLY (User Override Locked Dec 23, 2026)
Treat the reader as smart, curious, and **not tracking internal lab context**. Do **NOT** send dense HTML toys, kids-book cartoons, smiley-face clay metaphors, or uncontextualized trivia (e.g., *"why water hugs while sulfur slips"* without first explaining why the comparison matters).
- **Twice-Daily Reporting Cadence (Morning & Evening ONLY):**
  - Deliver a user-facing progress brief **only twice per day** — **Morning (`9:00 AM ET`)** and **Evening (`5:00 PM ET`)**.
  - Off-hour scheduled runs (`1:00 AM`, `5:00 AM`, `1:00 PM`, `9:00 PM ET`) run quietly in **Lab-Only Mode** (update `state/protocell_state.json`, `LAB_LOG.md`, and GitHub; no verbose user-facing report).
- **Use `.agents/skills/research-visuals` (`google-gemini/demolab`) for Every Progress Brief:**
  - **2–4 subtractive pure-`#FFFFFF` visuals** (rendered at 2× via `google-chrome --headless=new` for HTML/SVG charts/timelines, plus clean *Nature / Quanta*-style adult editorial illustrations on `#FFFFFF` via Nano Banana when helpful).
  - Zero card boxes, drop shadows, dark sci-fi backdrops, decorative pills, all-caps kickers, or cartoon faces; keep tables **native Markdown**.
- **iPad / Full-Width Delivery (No Narrow Side-Panel Artifacts):**
  - Never put the user's daily report *only* inside a side-panel `.md` artifact! Put the readable brief **directly inline in the main chat**, AND mirror it + the PNGs to `docs/report/index.html` (minimal pure-`#FFFFFF` reader page, tap-to-zoom images, **not** an interactive toy!) so it opens **full-screen in Safari/iPad** at `https://rbrossiii-lang.github.io/cosmic-engine/report/`.
- **Required 4-Part Newcomer Narrative (every Morning & Evening brief):**
  1. **The Big Goal (1–2 sentences):** Remind the reader plainly what the overall project is trying to prove.
  2. **What We Did Today & Why (Direction):** Explain what exact step ran, why it had to come before the next step, and how it moves toward the goal.
  3. **What We Found:** Embed the clean `research-visuals` PNGs + a compact native Markdown table.
  4. **What's Next & Why:** Concrete next step and the exact question it answers.
- Also save the concise text companion in `state/latest_briefing.md` and pass:
  ```bash
  /home/antigravity/.venv-cosmo/bin/python scripts/spine_guard.py check-briefing state/latest_briefing.md
  ```
- **Layer A (`state/latest_briefing.md`, above `<details>`, max 230 words, max 3 numbers/sentence):** Keep acronyms and raw energy units (`B3LYP`, `def2-SVP`, `DFT`, `CCSD(T)`, `MP2`, `ddCOSMO`, `Hessian`, `kcal/mol`, `eV`, `Hartree`, `ΔG`, `KPI`, `ln Z`, `χ²`) tucked inside `<details><summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>...</details>`.

### Law 2 — NO UNPRODUCTIVE DRIFT
- **Stay Locked on `active_rung` (`1..6`) in `state/protocell_state.json`:** Do **not** touch legacy cosmology files (`src/cmb_spa.py`, `src/full_cmb.py`, `src/sr1_physics.py`, etc.) or start cosmology experiments. `scripts/spine_guard.py check-drift` and `cycle_graph.py init` mechanically block off-topic work.
- **Zero Biology Cheats:** Never hardcode empirical reaction rates, molecular-mechanics force fields, enzyme assumptions, or toy `A + B -> 2A` rules. Stable molecules must verify `0` imaginary vibrations and reaction hilltops must verify `1` imaginary vibration in `PySCF`.
- **No Plumbing Spirals or Repeated Dead Ends:** Max **1** `INFRASTRUCTURE` run in a row. Log every failed molecule or slow hill in `state/protocell_state.json["dead_ends"]` and never retry it.
- **3-Strike Stall Circuit Breaker:** If 3 consecutive runs on the same Rung fail to produce an `ADVANCE`, `spine_guard.py` activates `[STALL ALERT — YOUR INPUT NEEDED]`. Surface a crisp plain-English **Option A vs. Option B** choice to the user instead of spinning wheels.
- **No 5-Minute "One-and-Done" Runs (55–75 Minute Multi-Sprint Marathon Mode):** Every scheduled run executes at least **4 verified sprints and 55–75 minutes** of real 4-core `PySCF` / `ASE` / nuclear calculations (`cycle_graph.py` + `.agents/hooks/enforce_spine.py` mechanically block early exits). Act as a Lab Director delegating sprints to waves of fresh parallel `self` subagents (`Workspace: "inherit"`) so main context never bloats, checkpointing commits to GitHub, and climbing straight into the next Rung mid-run whenever an Exit Gate passes!
- **Verified Main-Branch Handoff (Never Strand Work on Side PRs or Local VMs):** Every autonomous thread MUST land commits directly on `main` using `bash scripts/push_and_verify.sh` (retries transient `HTTP 403`/5xx glitches and verifies `origin/main == HEAD` byte-for-byte). Do **not** leave completed runs sitting on unmerged PR branches, and never claim completion if `push_and_verify.sh` fails.
