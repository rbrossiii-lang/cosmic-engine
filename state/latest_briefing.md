**📍 You are here:** ✅ Rung 1 (Quarks → Atoms) → ✅ Rung 2 (Water & Food) → ✅ Rung 3 (Hill Referee) → **📍 Rung 4 (Self-Copying Loop 1 → 2)** → 🔒 Rung 5 (Bubble Wall + Memory) → 🔒 Rung 6 (Tougher Arena)

**Scoreboard:** Rungs 1–3 complete. Rung 4 holds 18 verified stable molecules and 6 reaction hilltops (4 fully traced down both sides).

**1. The Big Goal:** Starting strictly from basic physics rules with zero biology shortcuts, we want to prove the smallest ring of molecules in liquid water that copies itself faster than side reactions turn it into useless tar.

**2. What We Did Today & Why:** We finished full downhill checks on two key hilltops and measured how one helper water molecule changes a competing food-stealing trap. Before building a self-copying ring, we must prove whether neutral sugar-copying can outrun side drains.

**3. What We Found:** Neutral sugar-copying stayed locked behind a multi-billion-year hill even after both downhill sides were checked. Meanwhile, adding one helper water sped up the competing cyanide-plus-formaldehyde drain nearly 69 million times, letting it steal food roughly 80,000 times faster than neutral sugar-copying. Our alkaline food drain also stayed separate during the initial slide, before dropping sharply downstream.

**4. What's Next & Why:** Next we test base and magnesium helpers on sugar-copying to see if real catalysts unlock fast copying that beats both drains.

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

- **Cycle:** `exp23_rung4_self_copying_loop_marathon` (Rung 4 `IN_PROGRESS`, `exit_gate_passed = false`; blind Safdi audit: **`PASS_WITH_WARNINGS`, `0` veto bugs**; `spine_guard check-drift` & `self-test` 7/7 pass; `1` long marathon sprint, `89.5 min` active wall-clock).
- **`TS_F1_enol_w1` (`irc_verified = true`, 4/8 Rung 4 IRC TSs):** `HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O`, `DF-B3LYP/def2-TZVP//def2-SVP` (`IEF-PCM`), RC `maxF = 0.008508 eV/Å` (`N_imag = 0`, `f0 = +19.69 cm^-1`), PC `maxF = 0.006930 eV/Å` (`N_imag = 0`, `f0 = +65.89 cm^-1`), closure `<= 2.66e-15 kcal/mol`. `298.15 K (eps=78.4)`: complex `dG‡_RRHO = 43.29 kcal/mol` (`qRRHO 42.44`, `kappa_E = 9.16`, `t1/2 = 2.08e+10 yr`); separated `55.5 M`: `dG‡ = 46.60 kcal/mol`, `t1/2 = 5.54e+12 yr`. `353.15 K (eps=60.9)`: `1.37e+06 yr` complex / `2.86e+08 yr` separated.
- **`TS_R08_taut` PC polished:** `HCONH2·H2O` `maxF = 0.021318 -> 0.001040 eV/Å`, `N_imag = 0`, `dE = -0.0204 kcal/mol`, `t1/2_fwd = 716.53 ps`, `t1/2_rev = 56.40 s` (`628.98 ms` @ `353.15 K`).
- **`TS_R11_strecker_w1` (`ts_verified = true`, `irc_directional_descent_verified = true`, `irc_verified = false`):** `+1 H2O` 3-body `dE‡_sep = 24.07 kcal/mol` (`+8.00 kcal/mol` `SVP->TZVP` BSSE jump disclosed), `dG‡_bimol(55.5 M) = 37.54 kcal/mol` RRHO (`kappa_E = 1.66`), `t1/2(0.1 M) = 6.98e+07 yr` (`6.88e+07x` speedup vs uncat `4.80e+15 yr`; `7.26e+04 yr` @ `353.15 K`, `eps=60.9`), `7.99e+04x` faster than neutral `TS_F1_enol_w1`.
- **`TS_R09_cannizzaro_OH` (`ts_verified = true`, `irc_directional_descent_verified = true`, `irc_verified = false`, strictly `def2-TZVPD//def2-SVPD`):** Anti branch descends cleanly to `HCOOH·CH3O-` (`-15.75 kcal/mol` vs TS, zero spontaneous PT); downstream `HCOOH + CH3O- -> HCOO- + CH3OH` is `-30.88 kcal/mol`. `dG‡_qRRHO = 11.66 kcal/mol`, `k_eff = 2.75e+04 M^-1 s^-1` (`298 K`).
- **C3/C4 Valleys:** Step-14 resumable BFGS checkpoints for `glyceraldehyde` and `dihydroxyacetone` (`DHA - GA = -5.78 kcal/mol` prelim); `erythrulose`, `C3_enolate_SVPD`, `C3_alkoxide_SVPD` seeds ready.
- **Safdi Audit Warnings Logged:** (1) stale `3-21(++)G` label on gas `RHF/sto-3g` Cannizzaro seed docstring, (2) `TS_F1` O-H chord guard active only when `maxF > 0.04 eV/Å`, (3) `r11w1` compares to `exp22` `F1` (`5.58e+12`) vs `exp23` (`5.54e+12 yr`), (4) syn Cannizzaro conformer to trace unconstrained (never freeze `O1..O3`).
- **Code & Data:** [`experiments/exp23_rung4_self_copying_loop.py`](experiments/exp23_rung4_self_copying_loop.py) · [`src/exp23_s1_ts_f1_irc_and_r08pc.py`](src/exp23_s1_ts_f1_irc_and_r08pc.py) · [`src/exp23_s1_ts_r11w1_irc.py`](src/exp23_s1_ts_r11w1_irc.py) · [`src/exp23_s1_cannizzaro_irc_and_c3c4_valleys.py`](src/exp23_s1_cannizzaro_irc_and_c3c4_valleys.py) · [`scorecard.json`](results/rung4_self_copying_loop/scorecard.json) · [`exp23_s1_safdi_blind_auditor.json`](results/rung4_self_copying_loop/expert_board/exp23_s1_safdi_blind_auditor.json) · [Evening Reader Page](https://rbrossiii-lang.github.io/cosmic-engine/report/) · [3D Rung 4 Lab](https://rbrossiii-lang.github.io/cosmic-engine/toys/rung4_self_copying_loop.html)

</details>
