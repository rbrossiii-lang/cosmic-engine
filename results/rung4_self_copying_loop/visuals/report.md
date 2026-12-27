# Morning Progress Brief — Quantum Protocell Ladder (Rung 4)

**Sunday, December 27, 2026 (9:00 AM ET) · `exp24_rung4_self_copying_loop_marathon`**

`✅ Rung 1: Quarks -> Atoms` → `✅ Rung 2: Atoms -> Water & Food` → `✅ Rung 3: Quantum Hill Referee` → **`📍 Rung 4: Self-Copying Loop (1 -> 2) (YOU ARE HERE)`** → `🔒 Rung 5: Bubble Wall + Memory` → `🔒 Rung 6: Smaller & Tougher Arena`

**Scoreboard:** 18 verified valleys (`N_imag = 0`, including 6 diffuse anions) and 6 verified reaction hilltops (`N_imag = 1`, 4/8 full downhill-path verified). Exit gate remains strictly open (`PARTIAL_PROGRESS_IN_PROGRESS`).

## 1. The Big Goal
Starting strictly from basic subatomic particles and zero biology lookup tables, we are proving via real quantum mechanics the smallest chemical machine in liquid water that grabs raw food atoms and copies itself faster than side reactions turn it into tar.

## 2. What We Did Today & Why
Earlier, neutral water took trillions of years to start sugar-copying, and enlarging our simulation grid caused a competing food-drain barrier to jump unexpectedly. Before trusting the full copying-versus-tar race, we scanned a base helper to see whether sugar-copying starts fast enough, ran a counterpoise overlap audit to diagnose the drain jump, and checked a cyclic second shape of the competing alkaline leak.

## 3. What We Found

![A base helper drops sugar-copying's start to a tiny crest, not zero](01_proton_transfer_crest_exp24.png)
*Sources: `results/rung4_self_copying_loop/exp24_s3_ts_f1_enol_oh.json` (`bare_oh_scan.profile_tzvpd_g2`, `monomers_apples_to_apples.separated_reaction_thermo`).*

![Correcting basis overlap erases the Strecker barrier jump](02_strecker_bsse_resolution_exp24.png)
*Sources: `results/rung4_self_copying_loop/checkpoints/exp24_s1_r11w1_bsse_ladder.json` (`b3lyp_basis_ladder`, `cp_bsse_b3lyp`).*

![Base catalysis shifts sugar-copying ahead of competing leaks at pH 7](03_rung4_race_clock_exp24.png)
*Sources: `results/rung4_self_copying_loop/scorecard.json`, `results/rung4_self_copying_loop/exp24_s3_ts_f1_enol_oh.json`, `results/rung4_self_copying_loop/exp24_s1_cannizzaro_syn.json`.*

| Step at 25 °C (pH 7 scale) | Role | Half-life | Verification status |
| :--- | :--- | ---: | :--- |
| HCN tautomerization relay | Fast downstream sink | 716 ps | Verified hilltop & full path |
| Base-assisted sugar-copying start | Loop start (on-pathway) | 2.88 ms | Scan crest (pending exact proof & water shell) |
| Alkaline Cannizzaro leak, anti + cyclic syn | Competing food drain | 3.15 min | Preliminary (+33% vs anti; syn path pending) |
| Alkaline Cannizzaro leak, anti | Competing food drain | 4.20 min | Verified hilltop, directional descent |
| Water-assisted Strecker drain (0.1 M) | Competing food drain | 69.8 million yr | Product valley verified; RC polish pending |
| Neutral sugar-copying start (55.5 M water) | Loop start baseline | 5.54 trillion yr | Verified hilltop & full path |
| Uncatalyzed Strecker drain (0.1 M) | Baseline drain | 4.80 quadrillion yr | Verified hilltop & full path |

## 4. What's Next & Why
Finish the exact hilltop verification and explicit first-shell water test for the base-assisted sugar start, close Step 14 Hessian part c and bidirectional path descent for the cyclic Cannizzaro leak, polish the reactant complex on the water-assisted Strecker drain (#5/8 IRC), and finish the remaining C₃/C₄ sugar valleys before running the full atom-conserving copying-versus-tar ODE.

---

### Independent Safdi Blind Audit Trail (`exp24` Sprints 1–3)
- **Verdicts:** `PASS_WITH_WARNINGS` / `PASS_WITH_WARNINGS` / `PASS` (`0` veto bugs across all 3 audits).
- **Web Reader Mirror:** `docs/report/index.html` → `https://rbrossiii-lang.github.io/cosmic-engine/report/`
