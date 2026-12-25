**Subway Map:** `✅ Rung 1: Quarks → Atoms` → `✅ Rung 2: Water & Food` → `✅ Rung 3: Hill Stopwatch` → `📍 Rung 4: Self-Copying Loop (YOU ARE HERE)` → `🔒 Rung 5: Bubble + Memory` → `🔒 Rung 6: Smaller Arena`
**Scoreboard:** Rungs 1–3 are complete. Active Rung 4 holds 13 stable molecules, 4 reaction hills, and 5 gold-standard checks.

### 1. The Big Goal
Starting strictly from quarks and electrons with zero biology shortcuts, we want to prove the smallest chemical machine in water that copies itself (1 → 2) faster than side reactions turn it into tar.

### 2. What We Did Today & Why
Before testing alkaline base or mineral helpers, we had to prove whether plain neutral water starts copying on its own. We finished checking four more molecules, two new reaction hills, and our first full round-trip path check.

### 3. What We Found
Plain room-temperature water freezes key origins reactions past the age of the universe. Water cages also erase 93% of the sugar energy payoff, leaving 27.7% yield when crowded and 0.52% when dilute.

| Step in plain neutral water | Clock time | Outcome |
| --- | --- | --- |
| Water-mask snap | 0.15 s | Locks food away |
| Cyanide breakdown | 44.7B yr | Past universe age |
| Sugar loop start | 21.7T yr | Frozen solid |
| Strecker join | 4.67Q yr | Frozen solid |

Charts: [Roadmap](results/rung4_self_copying_loop/visuals/exp22_01_roadmap.png) · [Frozen World](results/rung4_self_copying_loop/visuals/exp22_02_ph7_frozen_world.png) · [Payoff & Check](results/rung4_self_copying_loop/visuals/exp22_03_sugar_payoff_and_gold_check.png) · [Water Cage](results/rung4_self_copying_loop/visuals/exp22_04_editorial_water_mask.png)

### 4. What's Next & Why
Next Rung 4 runs add alkaline base and mineral magnesium to see if they unlock the sugar loop. We will also finish the cyanide round-trip check and test carbon-splitting steps.

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

- **Valleys (`13/13`, `N_imag = 0`):** `results/rung4_self_copying_loop/exp22_s1_valleys.json` — upgraded neutrals (`DF-B3LYP/def2-TZVP//def2-SVP`, IEF-PCM `eps = 78.4` / `60.9`) and anions (`def2-TZVPD//def2-SVPD`); glycolaldehyde `pKa = 9.54` (298.15 K) / `8.97` (353.15 K, `eps = 60.9`, 55.5 M H₂O).
- **Full Round-Trip IRC (`TS_R11_strecker_uncat`):** `results/rung4_self_copying_loop/exp22_s1_irc_r11_r08.json` — `CH2O + HCN -> HOCH2CN`, both endpoints `N_imag = 0`, RMSD `1.069 Å`, `t_half(0.1 M) = 4.67e15 yr` unmasked / `5.03e18 yr` masked (`1,076x`). Disclosure D4: RC endpoint `maxF = 0.0753 eV/Å`.
- **New Reaction Hills (`N_imag = 1`, IRC pending):** `results/rung4_self_copying_loop/exp22_s1_ts_f1_r08taut.json` — `TS_F1_enol_w1` (`-1233.6 cm^-1`, `dG_dag = 46.63 kcal/mol`, `t_half = 2.17e13 yr` [σ=2] / `4.34e13 yr` [σ=1]); `TS_R08_taut` (`-1562.1 cm^-1`, `dG_dag = 8.75 kcal/mol`, `t_half = 86.4 ns` [σ=2] / `173 ns` [σ=1]).
- **Gold-Standard `CCSD(T)/cc-pVDZ` (`5/5`):** `results/rung4_self_copying_loop/exp22_s2_ccsdt_r08taut.json` — residuals (`B3LYP/TZVP - CCSD(T)`, kcal/mol): `TS_R08_taut +1.55` (`T1 = 0.0160`), `R_cannizzaro -1.81`, `R7_R08_taut -2.44`, `R_hcn -4.02`, `TS_R11 -7.52` (`T1 = 0.0246`, 13.05 D zwitterion). All-5 MAE `3.47 kcal/mol` (`<= 4.0`); 3-valley MAE `2.75`; 2-TS MAE `4.54` (outlier disclosed).
- **Kinetics, Sugar Payoff & Safdi Audit:** `results/rung4_self_copying_loop/exp22_s2_kinetics_and_fixes.json`, `results/rung4_self_copying_loop/expert_board/sprint2_safdi_blind_auditor.json` (`PASS`, exit gate `KEEP_IN_PROGRESS`). Zero `RT ln 55.5` double-count: `-8.8479 + 2 * 4.1356 = -0.5767 kcal/mol` (`K_eff = 2.65 M^-1` -> `27.68%` at 0.1 M, `0.52%` at 1 mM). `sigma_ideal = 2` already applied in Sprint #1 (`-0.4107 kcal/mol`, `2x` faster). ODE drift `3.48e-12 M`, detailed balance `1.50e-16`. Bare SVPD exceeds `0.5 kcal/mol` on 3 anion steps (mandating TZVPD SPs); 353 K `R1_hyd` reuses 298 K RRHO barrier and `TS_R08_w1` reuses `eps = 78.4` SP.
- **Full-Width iPad Reader:** `docs/report/index.html` (`https://rbrossiii-lang.github.io/cosmic-engine/report/`).
</details>
