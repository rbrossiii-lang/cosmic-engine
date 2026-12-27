**Subway Map:** `✅ Rung 1: Quarks -> Atoms` -> `✅ Rung 2: Atoms -> Water & Food` -> `✅ Rung 3: Quantum Hill Referee` -> `📍 [Rung 4: Self-Copying Loop (1 -> 2) (YOU ARE HERE)]` -> `🔒 Rung 5: Bubble Wall + Memory` -> `🔒 Rung 6: Smaller & Tougher Arena`
**Scoreboard:** Eighteen stable valleys and six reaction hilltops verified from quantum math; four paths are fully closed on Rung 4.

**1. The Big Goal**
From basic subatomic particles and zero biology textbooks, we are finding the smallest chemical loop in liquid water that copies itself faster than side reactions turn it into tar.

**2. What We Did Today & Why**
Earlier, neutral water took trillions of years to start sugar-copying, and a competing food-drain jumped unexpectedly when we enlarged our simulation grid. Before running the full race, we scanned a tiny base helper, checked whether the jump was a grid-overlap artifact, and tested a curled second shape of the competing leak.

**3. What We Found**
- The base helper drops sugar-copying's start to a tiny crest, roughly three milliseconds at neutral pH. That preliminary estimate still awaits final hilltop proof and an explicit water shell.
- Correcting electron-cloud overlap erased the drain jump completely.
- A curled version of the competing leak adds only one third to the room-temperature drain rate.

**4. What's Next & Why**
Next we finish the exact hilltop proofs, add explicit water around the base helper, and close the remaining valleys to run the full copying-versus-tar race.

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

Full iPad reader + 2× PNG charts: `docs/report/index.html` (`https://rbrossiii-lang.github.io/cosmic-engine/report/`).

- **Cycle:** `exp24_rung4_self_copying_loop_marathon` (`PARTIAL_PROGRESS_IN_PROGRESS`, `exit_gate_passed: false`; 18 `N_imag=0` valleys, 6 diffuse anions, 6 `N_imag=1` saddles, 4/8 IRC-verified).
- **Base-assisted proton transfer (`TS_F1_enol_OH`):** Relaxed 1D scan (`DF-B3LYP/def2-TZVPD//def2-SVPD`, `IEF-PCM ε=78.4/60.9`, `grid=2, leb=17`) at `r = -0.80, -0.40, 0.00, +0.40, +0.80 Å`: 298 K `(+1.84, +2.59, +4.41, +0.60, -4.84 kcal/mol; products -7.38)`, 353 K `(+1.79, +2.51, +4.30, +0.48, -4.95 kcal/mol; products -7.46)`. Scan-crest pH 7 bound: `2.88 ms` (`~6.07e+22×` faster than neutral `5.54e+12 yr`, `~8.74e+04×` faster than anti Cannizzaro). Bare continuum OH⁻ omits explicit first-shell waters; P-RFO Step 9 `maxF=0.137574 eV/Å`, `ts_verified=false`, `irc_verified=false`.
- **Strecker BSSE resolution (`TS_R11_strecker_w1`):** Gas-phase Boys–Bernardi counterpoise (`DF-B3LYP` at PCM/`def2-SVP` geometries): `def2-SVP` `19.63 -> 28.77 kcal/mol` (`BSSE -9.15`; H₂O alone `-5.96`), `def2-SVPD` `26.06 -> 28.43 kcal/mol` (`BSSE -2.37`), `def2-TZVP` raw `26.85`, `def2-TZVPD` raw `28.33 kcal/mol` (`0.45 kcal/mol` spread across CP-SVP, CP-SVPD, and raw TZVPD). PC verified (`N_imag=0`, `maxF=0.007213 eV/Å`); RC polish at `0.2355 eV/Å`.
- **Cyclic alkaline Cannizzaro (`TS_R09_cannizzaro_OH_syn`):** Step 13 Hessian `N_imag=1` (`-515.97 cm⁻¹`) with coupled PT; Step 14 polished to `maxF=0.000922 eV/Å` (Step 14 Hessian part c + IRC pending). `ΔG‡_298K(qRRHO)=12.21 kcal/mol` (anti `11.66`); `k_syn=9,159.14`, `k_anti=27,520.04`, `k_total=36,679.19 M⁻¹ s⁻¹` (`1.3328×` anti).

| Step at 25 °C (pH 7 scale) | Role | Half-life | Verification status |
| :--- | :--- | ---: | :--- |
| HCN tautomerization relay | Fast downstream sink | 716 ps | Verified hilltop & full path |
| Base-assisted sugar-copying start | Loop start | 2.88 ms | Scan crest (pending proof & water shell) |
| Alkaline Cannizzaro leak, anti + cyclic syn | Competing drain | 3.15 min | Preliminary (+33% vs anti; syn path pending) |
| Alkaline Cannizzaro leak, anti | Competing drain | 4.20 min | Verified hilltop, directional descent |
| Water-assisted Strecker drain (0.1 M) | Competing drain | 69.8 million yr | Product valley verified; RC pending |
| Neutral sugar-copying start (55.5 M water) | Loop start baseline | 5.54 trillion yr | Verified hilltop & full path |
| Uncatalyzed Strecker drain (0.1 M) | Baseline drain | 4.80 quadrillion yr | Verified hilltop & full path |

- **Safdi Blind Audits (`exp24` Sprints 1–3):** `PASS_WITH_WARNINGS`, `PASS_WITH_WARNINGS`, `PASS` (`0` veto bugs).
- **Files:** [scorecard.json](results/rung4_self_copying_loop/scorecard.json), [exp24_s3_ts_f1_enol_oh.json](results/rung4_self_copying_loop/exp24_s3_ts_f1_enol_oh.json), [exp24_s1_r11w1_bsse_ladder.json](results/rung4_self_copying_loop/checkpoints/exp24_s1_r11w1_bsse_ladder.json), [exp24_s1_cannizzaro_syn.json](results/rung4_self_copying_loop/exp24_s1_cannizzaro_syn.json), [report.md](results/rung4_self_copying_loop/visuals/report.md), [exp24_rung4_self_copying_loop.py](experiments/exp24_rung4_self_copying_loop.py).
- **Visuals:** `docs/report/01_proton_transfer_crest_exp24.png`, `docs/report/02_strecker_bsse_resolution_exp24.png`, `docs/report/03_rung4_race_clock_exp24.png`.

</details>
