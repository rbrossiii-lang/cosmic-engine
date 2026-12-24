**Subway Map:** `✅ Rung 1: Quarks -> Atoms` → `✅ Rung 2: Atoms -> Water & Food` → `✅ Rung 3: Quantum Hill Referee` → `📍 Rung 4: Self-Copying Loop (1 -> 2) (YOU ARE HERE)` → `🔒 Rung 5: Bubble Wall + Memory` → `🔒 Rung 6: Smaller & Tougher Arena`
**Scoreboard:** Steps 1–3 are complete. Step 4 reached 17 of 21 checks. Four checks flipped green today, backed by fourteen stable molecules and our first full path-checked reaction.

### 1. The Big Goal
We are proving, from basic atoms and quantum rules with no biology shortcuts, the smallest chemical machine in water that copies itself faster than side reactions make tar.

### 2. What We Did Today & Why
To turn our reaction network into proven physics, we traced downhill paths from start to finish, tested whether wider electron clouds fix earlier gaps, and mapped the next competing side-hill.

### 3. What We Found
Our first Step 4 reaction now connects both ends cleanly: formaldehyde and cyanide join downhill, yet take trillions of times longer than a pond lasts without a helper. A follow-up side step snaps into formamide in under a hundred nanoseconds, so cyanide breakdown sets the pace. Checking wider electron clouds matched our gold-standard test tightly across seven checks, and neutral sugar folding proved far too slow—meaning base or metal helpers are needed. All three blind audits passed cleanly, keeping Step 4 open until every copying hill finishes.

### 4. What's Next & Why
Next we finish the remaining path checks and test base- or metal-assisted sugar copying against tar drains.

Open the [3D Self-Copying Lab](docs/toys/rung4_self_copying_loop.html) or the [full-screen Evening report](https://rbrossiii-lang.github.io/cosmic-engine/report/).

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

### Multi-SME Evening Marathon Receipt (`exp22_rung4_self_copying_loop_marathon` · `3` sprints · `86.6 min` · Pre-Locked Rubric `sha256:52665c3286ec`)
- **Status:** **`PARTIAL_PROGRESS_IN_PROGRESS` (`exit_gate_passed = false`, `active_rung = 4`, `17/21` gate checks `TRUE`)**.
- **4 Gate Checks Flipped `FALSE → TRUE`:**
  1. `min_10_verified_valleys_n_imag_0`: **`9 → 14`** (added `glycolaldehyde`, `HCONH₂`, `CH₂(OH)₂` σ=2, `CH₃O⁻_SVPD`, `HOCH₂CN`; `Z_enediol` PCM step 10 held honestly pending Hessian).
  2. `irc_closure_err_le_0p001_kcal_mol`: **`TS_R11_strecker_uncat` = `3.55×10⁻¹⁵ kcal/mol`** (first Rung 4 `irc_verified = true`).
  3. `min_2_ccsdt_ts_cross_checks`: **`1 → 2`** (`TS_R08_w1` `CCSD(T)/cc-pVDZ` + `TS_R11` `CCSD(T)/aug-cc-pVDZ`).
  4. `ccsdt_all_incl_ts_mae_le_4_kcal_mol`: **`4.45 → 2.49 kcal/mol`** (7-pt diffuse-corrected; raw DZ `3.38`, 2-TS diffuse-corrected `1.03`, 5-valley `3.07`).

| Result / Species | Level & Charge | Key Metric / Barrier | Clock / Benchmark | Status |
| :--- | :--- | :--- | :--- | :--- |
| `TS_R11_strecker_uncat` (`CH₂O+HCN ↔ HOCH₂CN`) | `DF-B3LYP/TZVP//SVP` `PCM` (`q=0`) | `ν* = -454.74 cm⁻¹`, `maxF = 0.00381 eV/Å`, closure `3.55×10⁻¹⁵` | `ΔG_rxn(1 M) = -5.97`, `t½ = 4.69×10¹⁵ yr` (`25°C`) / `6.16×10¹⁰ yr` (`80°C`, `ε=60.9`) | **`irc_verified = true`** |
| `TS_R08_taut_w1` (`HN=CHOH+H₂O → HCONH₂+H₂O`) | `DF-B3LYP/TZVP//SVP` `PCM` (`q=0`) | `ν* = -1561.15 cm⁻¹`, `maxF = 0.00895 eV/Å`, `SVP -4.22 → TZVP +4.84` | `BSSE +8.53`, `t½ = 87.4 ns` (`25°C`) / `47.1 ns` (`80°C`); rev `18.2 hr` / `8.7 min` | **`ts_verified = true`**, `irc = false` |
| `TS_R08_w1` (`HCN+2 H₂O → HN=CHOH+H₂O`) | `DF-B3LYP/TZVP//SVP` `PCM` (`q=0`) | `ν* = -1274.61 cm⁻¹`, 3-body CP `BSSE 13.47→2.87` (`81.1%` of jump) | `CCSD(T)/DZ +25.45` vs `B3LYP/TZVP +24.64` (`-0.81`, `T₁=0.0165`) | `ts_verified = true`, `irc = false` (plus st 3) |
| `TS_R11` `aug-cc-pVDZ` check (`nao=119`) | Gas `CCSD(T)/aug-cc-pVDZ` (`q=0`) | `+67.59 (DZ) → +61.12 kcal/mol (aug-DZ)`, `T₁ = 0.0233` | `B3LYP/TZVPD +59.87` (`-1.25 kcal/mol`, composite `+41.86`) | **PASS** (`T₁` disclosed) |
| `TS_F1_enol_w1` (`GA+H₂O → enediol+H₂O`) | `DF-B3LYP/TZVP//SVP` `PCM` (`q=0`) | Step 12 `N_imag=1` (`-1227.36 cm⁻¹`), soft `O2-H2o` rotor `maxF=0.0699` | Raw `dE_el_sep = +43.02 kcal/mol` (`BSSE +9.98`) | Diagnostic (`ts_verified = false`) |
| `CH₃O_minus_SVPD` + `5`-valley `CCSD(T)/DZ` | `def2-SVPD` opt/Hess, `TZVPD` SP | Cannizzaro `2 CH₂O+OH⁻ → HCOOH+CH₃O⁻`: `dG_298 = -15.26` | 5-valley `MAE = 3.07 kcal/mol` (max `T₁ = 0.0171`, `HCN+H₂O→HCONH₂` `-6.46`) | **Verified (`PASS`)** |

### Independent Blind Audits (`[SME-5] safdi_blind_auditor`)
- **Sprint #1:** `PASS` (`0 VETO`) · **Sprint #2:** `PASS` (`0 VETO`, `4 LOW`) · **Sprint #3:** `PASS` (`0 VETO`, `3 LOW`).
- `eps=60.9` vs `78.4` (`353.15 K`): `≤ 0.11 kcal/mol` on neutrals & 13 D zwitterion (`OH⁻` `+0.327 kcal/mol`). `stratmann − original_becke` `≤ 0.0013 kcal/mol`.
- `spine_guard.py check-drift` & `self-test` (`7/7` planted bugs caught, `0` false alarms): `PASS`.

### Code, Scorecards & Visuals
- **Assembler & Solvers:** [`experiments/exp22_rung4_self_copying_loop.py`](experiments/exp22_rung4_self_copying_loop.py) · [`src/rung4_exp22_valleys.py`](src/rung4_exp22_valleys.py) · [`src/rung4_exp22_s2_valleys_ccsdt.py`](src/rung4_exp22_s2_valleys_ccsdt.py) · [`src/rung4_exp22_s3_r11_irc_final.py`](src/rung4_exp22_s3_r11_irc_final.py) · [`src/rung4_exp22_s3_ts_r08taut.py`](src/rung4_exp22_s3_ts_r08taut.py) · [`src/rung4_exp22_s3_ccsdt_ts.py`](src/rung4_exp22_s3_ccsdt_ts.py) · [`src/rung4_exp22_ts_f1_enol_w1.py`](src/rung4_exp22_ts_f1_enol_w1.py)
- **Scorecards & Audits:** [`results/rung4_self_copying_loop/scorecard.json`](results/rung4_self_copying_loop/scorecard.json) · [`exp22_scorecard_summary.json`](results/rung4_self_copying_loop/exp22_scorecard_summary.json) · [`exp22_s1_safdi_blind_auditor.json`](results/rung4_self_copying_loop/expert_board/exp22_s1_safdi_blind_auditor.json) · [`exp22_s2_safdi_blind_auditor.json`](results/rung4_self_copying_loop/expert_board/exp22_s2_safdi_blind_auditor.json) · [`exp22_s3_safdi_blind_auditor.json`](results/rung4_self_copying_loop/expert_board/exp22_s3_safdi_blind_auditor.json)
- **Visuals & Interactive Lab:** [`docs/report/index.html`](docs/report/index.html) · [`docs/toys/rung4_self_copying_loop.html`](docs/toys/rung4_self_copying_loop.html)
</details>
