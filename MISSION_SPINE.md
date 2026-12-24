# Mission Spine II: The Quantum Protocell Ladder (Active Autonomous Directive)

> **Single Pointed Question:** Starting strictly from `up` and `down` quarks, protons, neutrons, and electrons—with **no quantum computer** and **zero biology lookup tables**—what is the **smallest chemical machine in liquid water** that grabs raw food atoms, **copies itself (`1 → 2`)** faster than side-hills turn it into tar, wraps itself in a **bubble wall**, and passes down **simple memory**?

*Locked in by the user on December 22, 2026. State ledger: [`state/protocell_state.json`](state/protocell_state.json) · Executable gatekeeper: [`scripts/spine_guard.py`](scripts/spine_guard.py).*

---

## THE TWO NEVER-BREAK LAWS (Enforced by `scripts/spine_guard.py`)

### Law 1 — ZERO JARGON SOUP in 9:00 AM & 5:00 PM Summaries
Every 9:00 AM and 5:00 PM briefing MUST be saved to `state/latest_briefing.md` and pass `python scripts/spine_guard.py check-briefing state/latest_briefing.md` **before** you reply to the user:
1. **Plain Everyday Words Only in Layer A (`<= 230` words above `<details>`):** Explain every result using **atoms, electron clouds, valleys (stable bonds), energy hills, real clock time (seconds / minutes / years in warm water), self-copying (`1 → 2`), useless gunk ("tar"), and bubble walls**.
2. **Banned Acronyms & Raw Energy Units in Layer A:** `spine_guard.py` automatically **rejects** your briefing if Layer A contains PhD chemistry/physics acronyms or raw energy units (`B3LYP`, `def2-SVP`, `CCSD(T)`, `DFT`, `ddCOSMO`, `Hessian`, `eigenvalue`, `kcal/mol`, `eV`, `Hartree`, `ΔG`, `Gibbs`, `autocatalytic`, `stoichiometric`, `amphiphilic`, `ln Z`, `χ²`, etc.). Always translate hills into **clock time** (*"snaps together in 4 seconds"* vs. *"blocked by a 20,000-year hill"*).
3. **Always Open With the "You Are Here" Subway Map + 1-Line Scoreboard:** Show the 6-rung ladder with `📍 YOU ARE HERE` and one plain sentence on our current best result.
4. **Tuck Heavy Math Under the Hood:** Put all exact quantum receipts (`PySCF` method/basis, energies, vibration checks, code & plot links) inside a collapsible `<details><summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>...</details>` drawer at the bottom.

### Law 2 — ZERO UNPRODUCTIVE DRIFT (Strict Single-Ladder Lock & Circuit Breaker)
Every 9:00 AM and 5:00 PM run MUST start with `python scripts/spine_guard.py status` and pass `python scripts/spine_guard.py check-drift` **before** committing:
1. **Stay 100% on the Active Rung:** Do **not** touch legacy cosmology, dark energy, CMB, supernova, or LIGO modules (`spine_guard.py` blocks off-topic edits). Do **not** skip ahead to Rung `N+1` until Rung `N`'s scorecard JSON and interactive 3D HTML toy exist on disk and satisfy the Exit Gate.
2. **Zero Biology Cheats:** Never hardcode empirical reaction rates, biology textbook pathways, molecular-mechanics force fields, or abstract `A + B -> 2A` toy rules. Every bond valley (`0` imaginary vibrations) and reaction hill (`1` imaginary vibration) must be solved from electron-cloud quantum mechanics (`PySCF` + `ASE`).
3. **No Plumbing Spiral & No Repeated Dead Ends:** At most **1** `INFRASTRUCTURE` run is allowed in a row—the very next run must test real atoms/molecules. Every failed molecule or slow hill gets logged in `state/protocell_state.json["dead_ends"]` and must never be retried.
4. **3-Strike Stall Circuit Breaker:** If **3 consecutive runs** on the same Rung fail to produce a real `ADVANCE`, `spine_guard.py` trips `[STALL ALERT — YOUR INPUT NEEDED]`. Stop pretending to make progress and ask the user to choose between two plain-English options (**Option A** vs. **Option B**).

---

## The 6-Rung Quantum Protocell Ladder

- [x] **Rung 1 — Quarks → Atoms (`COMPLETED 2026-12-22` — [`src/quark_nuclear_ladder.py`](src/quark_nuclear_ladder.py) · [`src/protocell_atoms.py`](src/protocell_atoms.py) · [`src/valence_and_silicon_redteam.py`](src/valence_and_silicon_redteam.py) · [`exp18`](experiments/exp18_rung1_quarks_to_atoms.py) · [Playable 3D Toy](docs/toys/rung1_quarks_to_atoms.html))**
  - **Plain Question:** Why do `up` and `down` quarks build stable protons and neutrons that lock into the core atoms of life (`H, C, N, O, P, S` + metal helpers `Fe, Mg, Ni`), and can our quantum electron solver predict how many bonds each atom forms with zero chemistry lookup tables?
  - **Exit Gate:** ✅ Passed (`20/20` atomic spins & all LEGO bond slots discovered blind, Core-6 lab ionization match `2.7×` sharper than gate, Silicon falsified in water, playable 3D HTML toy live).

- [x] **Rung 2 — Atoms → Liquid Water & Raw Food (`COMPLETED 2026-12-23` — [`src/rung2_feedstock_quantum.py`](src/rung2_feedstock_quantum.py) · [`src/rung2_water_solvation.py`](src/rung2_water_solvation.py) · [`src/rung2_food_thermodynamics.py`](src/rung2_food_thermodynamics.py) · [`exp19`](experiments/exp19_rung2_water_and_food.py) · [Playable 3D Toy](docs/toys/rung2_water_and_food.html))**
  - **Plain Question:** When we drop those atoms into simulated liquid water from scrambled 3D positions, do they automatically snap into real water and raw food molecules (`H2, H2O, CO, CO2, NH3, HCN, H2S, CH2O, HCOOH`)?
  - **Exit Gate:** ✅ Passed (`32/32` valleys verified with `0` imaginary wobbles across air & simulated water, `15/15` multi-seed scramble checks converged identically, blind lab shape/angle/polarity matches `3×–8×` sharper than gate, gold-standard quantum check `0.092 eV` after fixing finite-basis gap, playable 3D HTML lab live).

- [x] **Rung 3 — The Quantum Hill Referee (`COMPLETED 2026-12-24` — [`src/rung3_hill_referee.py`](src/rung3_hill_referee.py) · [`src/rung3_microsolvation_and_cbs.py`](src/rung3_microsolvation_and_cbs.py) · [`src/rung3_water_bridges_and_ccsdt.py`](src/rung3_water_bridges_and_ccsdt.py) · [`src/rung3_relay_scaffolds.py`](src/rung3_relay_scaffolds.py) · [`exp20`](experiments/exp20_rung3_quantum_hill_referee.py) · [Playable 3D Toy](docs/toys/rung3_quantum_hill_referee.html))**
  - **Plain Question:** Can our computer automatically find the exact energy hill between two colliding molecules in water (including quantum proton tunneling) and convert that hill into **real clock time** (seconds vs. thousands of years)?
  - **Exit Gate:** ✅ Passed (`17/18` IRC-verified `1`-imaginary-vibration hilltops across `8` unique reactions, `6/6` blind gas barriers inside pre-locked literature bands, `CCSD(T)` TS MAE `0.65 kcal/mol`, `3` Safdi blind-audit bugs caught & patched, `5/5` gas clusters & `5/5` `pH 7` ions `N_imag = 0`, playable 124 KB 3D HTML lab live).

- [ ] **Rung 4 — Self-Copying Loop: `1 → 2` Without Turning Into Tar (`IN_PROGRESS`)**
  - **Plain Question:** What is the **smallest ring of molecules** in warm water that grabs raw food atoms over short hills and builds a **second copy of itself (`1 → 2`)** faster than side-hills drain it into useless tar?
  - **Exit Gate:** AI Inventor + `PySCF` Hill Referee + Red-Team Tar-Hunter prove a closed self-copying loop where every hill runs without enzymes and net copying beats decay + parasitic tar side-reactions (`gain > 1.0`) + ship playable 3D HTML toy (`docs/toys/rung4_self_copying_loop.html`).

- [ ] **Rung 5 — Bubble Wall + Simple Memory = Minimal Quantum Organism (`LOCKED`)**
  - **Plain Question:** Can that self-copying loop wrap itself in a soap-like bubble wall (so its parts don't float away in the ocean) and hold at least 2 distinct copyable states (`Variant A` vs. `Variant B`) so evolution can start?
  - **Exit Gate:** Quantum-verified bubble self-assembly in water + coupled grow-and-divide simulation supporting `>= 2` heritable variants that copy true faster than they mutate + ship playable 3D HTML toy (`docs/toys/rung5_quantum_protocell.html`).

- [ ] **Rung 6 — Smaller & Tougher Arena (Endless Compounding — Never Drifts Off-Topic) (`LOCKED`)**
  - **Plain Question:** How **small** can a working quantum organism get—can we shave off atoms, find faster metal-atom shortcuts over slow hills, verify every bond with gold-standard wavefunctions, and survive brutal Red-Team tar attacks?
  - **Exit Gate:** Open-ended leaderboard in `state/protocell_state.json`: every cycle must shrink total atom count, speed up the slowest clock-time hill, upgrade quantum precision, or kill a weak link via Red-Team side reactions.

---

## "What Clicked" Progress Log (Mission Spine II)
- **2026-12-22:** Locked Cosmic Engine onto **Mission Spine II: The Quantum Protocell Ladder** with executable anti-jargon and anti-drift enforcement ([`scripts/spine_guard.py`](scripts/spine_guard.py), [`state/protocell_state.json`](state/protocell_state.json)).
- **2026-12-22 — Rung 1 Completed (`Quarks → Atoms` — [`exp18`](experiments/exp18_rung1_quarks_to_atoms.py) · [Playable 3D Toy](docs/toys/rung1_quarks_to_atoms.html) · [Live App](https://rbrossiii-lang.github.io/cosmic-engine/toys/rung1_quarks_to_atoms.html)):**
  - **Hydrogen & water walk a quark razor's edge:** `99%` of every proton's weight comes from trapped glue-field energy, yet if the `down` quark weren't slightly heavier than the `up` quark (at least `69%` of its real gap), every hydrogen atom in the universe would swallow its own orbiting electron and collapse into a dead neutron—leaving zero water.
  - **Electron clouds invent the LEGO rules of chemistry completely blind:** Given *only* nuclear proton counts (`1` through `18`, plus iron and nickel) with zero chemistry lookup tables, our quantum solver rediscovered `20/20` ground states, matched real laboratory atoms `2.7×` sharper than our gate, and showed why popping Carbon open from `2` to `4` bonding slots pays back more than `4×` its energy cost while Neon bounces incoming atoms right off.
  - **Why liquid water kills Silicon life:** Even though Silicon sits right below Carbon with `4` bond slots, dropping Silicon chains into simulated liquid water causes them to self-destruct downhill into hydrogen bubbles and solid quartz rock—whereas Carbon chains stay protected and carbon dioxide swims freely as dissolved food.
- **2026-12-23 — Rung 2 Completed (`Atoms → Liquid Water & Raw Food` — [`exp19`](experiments/exp19_rung2_water_and_food.py) · [Playable 3D Toy](docs/toys/rung2_water_and_food.html) · [Live App](https://rbrossiii-lang.github.io/cosmic-engine/toys/rung2_water_and_food.html)):**
  - **Scrambled atoms snap blindly into real water & food:** Dropped from deliberately bent/twisted starting shapes, all `9` raw food molecules (plus `2` control twins) relaxed into zero-wobble valleys matching lab bond lengths (`0.0037 Å` avg error), angles (`0.38°` avg error, capturing water's wide `105.2°` vs. sulfur's tighter `92.6°`), and electric pulls (`0.080 D` avg error — even getting carbon monoxide's backwards negative-carbon tip right!).
  - **Liquid water boosts polar food magnets & traps methane:** Polar food (`H2O`, `HCN`, `NH3`, `CH2O`) sees its electric pull jump `+16%` to `+34%` inside simulated water while `H2`, `CO`, and `CO2` barely dissolve. Methane sits at a rock-bottom energy sink, hydrogen cyanide drains downhill into formamide/formic acid, carbon monoxide + water runs slightly downhill to formic acid while carbon dioxide + hydrogen runs uphill, and scrambling formaldehyde accidentally uncovered a rare high-energy twin (`:C(H)-OH`).
  - **Honest next-rung handoff (Safdi Blind Audit `PASS_WITH_WARNINGS`):** Explicit 1–2 water bridge clusters, a `>=0.35 Å` aqueous formic-acid re-check, and gold-standard checks on the 3 borderline reactions (`R02`, `R04`, `R10`) lead straight into Rung 3 Sprint #1!
- **2026-12-24 — Rung 3 Completed (`The Quantum Hill Referee` — [`exp20`](experiments/exp20_rung3_quantum_hill_referee.py) · [Playable 3D Toy](docs/toys/rung3_quantum_hill_referee.html) · [Live Report](https://rbrossiii-lang.github.io/cosmic-engine/report/)):**
  - **Water bucket brigades collapse cosmic hills into blinks:** Bare water colliding with formaldehyde faces a `110,000-year` hill (`38.00 kcal/mol`); adding `1` helper water cuts it to `2.19 minutes` (`21.60 kcal/mol`), and `2` helper waters in an 8-membered proton-relay ring drop it to **`145.65 ms`** (`16.95 kcal/mol`, **`2.4×10¹³×` faster!**). Carbon dioxide hydration crashes from **`1.43 trillion years`** (`49.09 kcal/mol`) to **`3.03 days`** (`25.42 kcal/mol`) with `1` helper water (`ΔE‡_sep` drops **`39.72 kcal/mol`** with `2` helper waters!).
  - **Gold-standard verified & uncatalyzed `CO₂ + H₂` wall proven:** `17/18` transition states verify `N_imag = 1` + bidirectional IRC (`6/6` blind gas barriers inside pre-locked literature bands; `CCSD(T)/CBS` TS MAE **`0.65 kcal/mol`**; `5/5` gas clusters & `5/5` `pH 7` ions `N_imag = 0`; blind aqueous `HCOOH` re-checked from `0.442 Å` scramble). Direct `CO₂ + H₂ → HCOOH` stays astronomically blocked (`1.01×10³² yr` conservative Wigner), proving Rung 4 needs metal helpers or `CO` bypasses.
  - **Safdi blind audit proved its worth (`3` real bugs caught & patched):** Fixed `BUG-01` (`42.7×` `cm⁻¹ → au` frequency shrinkage), `BUG-02` (double-counted `RT ln 2`), and `BUG-03` (`TS2` `linear_tol` dropping a bend mode), plus tightened `(H₂O)₂` gas to `maxF = 0.0011 eV/Å`.
- **2026-12-24 — Rung 4 In Progress (`Self-Copying Loop 1 → 2`, [`exp21`](experiments/exp21_rung4_self_copying_loop.py) · [Playable 3D Lab](docs/toys/rung4_self_copying_loop.html) · [Morning Report](https://rbrossiii-lang.github.io/cosmic-engine/report/)):**
  - **Honest Exit Gate (`IN_PROGRESS`, `exit_gate_passed = false`):** Banked `9` upgraded `N_imag = 0` valleys (`SVPD/TZVPD` anions), `2` newly converged `N_imag = 1` DFT saddles awaiting IRC (`TS_R11_strecker_uncat` `13.05 D` zwitterion; `TS_R08_w1` `HCN` hydrolysis **`t½ = 4.47×10¹⁰ yr`** at `25 °C` / `9.62 Myr` at `80 °C`), `TS_F1_enol_w1` step-12 near-saddle, and `3` independent `CCSD(T)/cc-pVDZ` checks (valley `MAE = 2.91 kcal/mol`, `max T₁ = 0.0171`; `TS_R11` gas gap `-7.52`, `T₁ = 0.0246` disclosed).
  - **Three breakthroughs discovered & `9` Safdi bugs patched (`BUG-R4-01..07`, `BUG-S3-01..02`):** (1) `def2-SVP` falsely destabilizes bare `OH⁻` (`~50 kcal/mol`, fake `pKa = -7.05` superacid) while diffuse `def2-SVPD/TZVPD` converges to `+10.22` (`0.11 kcal/mol` spread); (2) strictly `[C,H,O,N]`-conserving `15`-species `Radau` ODE (`drift = 2.84×10⁻¹³ M`) proves Rung 3's `CH₂O` water mask hides **`99.91%`** of food at `25 °C` (`0.093%` free) vs **`0.627%` (`6.74×` boost!)** at `80 °C`, shifting the `11`-day hill ceiling from `20.34` to `25.36 kcal/mol`; (3) ocean dilution faster than **`~8.8 hr`** (`D_crit = 3.16×10⁻⁵ s⁻¹`) extinguishes copying — explaining physically why Rung 5 needs a bubble wall.

---

<details>
<summary><b>Archive: Completed Mission Spine I — Cosmic Origin 6-Stage Big Bang Spine (Dec 14–19, 2026, Stages 1–6 ✅)</b></summary>

- **Stage 1 — Rewinding the Clock (`exp10` ✅):** [`src/clock_rewind.py`](src/clock_rewind.py) · [Toy](docs/toys/stage1_rewinding_clock.html) — Rewound FLRW expansion (`13.751 Gyr`), proving space stretches everywhere with `5.70e80` causal patches inside a `1 cm` early fingertip.
- **Stage 2 — Hitting the Singularity Wall (`exp11` ✅):** [`src/singularity_wall.py`](src/singularity_wall.py) · [Toy](docs/toys/stage2_singularity_wall.html) — 4D Riemann tidal curvature $K$ explodes `5.73e245×` while quantum horizon/uncertainty walls step in near $10^{-43}\text{ s}$.
- **Stage 3 — Theory A: Hawking's No-Boundary (`exp12` ✅):** [`src/no_boundary.py`](src/no_boundary.py) · [Toy](docs/toys/stage3_no_boundary.html) — Smooth Euclidean South Pole cap + Picard–Lefschetz stability audit.
- **Stage 4 — Theory B: The Quantum Bounce (`exp13` ✅):** [`src/quantum_bounce.py`](src/quantum_bounce.py) · [Toy](docs/toys/stage4_quantum_bounce.html) — LQC bounce at `0.409 rho_Pl`, Bianchi-I shear bounce, and pre-bounce black-hole overlap check.
- **Stage 5 — Theory C: Quantum Tunneling & Eternal Inflation (`exp14` ✅):** [`src/tunneling_eternal.py`](src/tunneling_eternal.py) · [Toy](docs/toys/stage5_tunneling_eternal.html) — Closed-$S^3$ zero-net-energy check, Coleman–De Luccia bubbles, and eternal-inflation measure audit.
- **Stage 6 — The Reality Check (`exp15` ✅):** [`src/origin_showdown.py`](src/origin_showdown.py) · [Toy](docs/toys/stage6_reality_check.html) — Exact `CAMB` vs Planck R3 + BK18 showdown across Theories A, B, and C.

</details>
