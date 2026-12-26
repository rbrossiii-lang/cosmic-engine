## 📍 YOU ARE HERE — The Quantum Protocell Ladder
`✅ Rung 1: Atoms` → `✅ Rung 2: Water & Food` → `✅ Rung 3: Reaction Stopwatch` → **`📍 Rung 4: Self-Copying Loop (1 → 2)`** → `🔒 Rung 5: Bubble Wall + Memory` → `🔒 Rung 6: Smaller & Tougher`

**Scoreboard:** Rung 1–3 complete. Active Rung 4 holds 18 stable molecules and 6 verified hills. Three hills now pass full downhill path checks.

### 1. The Big Goal
Using the real Schrödinger equation with zero biology shortcuts, we are finding the smallest chemical loop in water that copies itself faster than tar destroys it, wraps in a bubble wall, and stores simple memory.

### 2. What We Did & Why
Before testing whether a self-copying sugar ring works, we timed how fast food breaks down in plain water, how fast the first copying step runs, and how fast the main alkaline food-drain trap eats food. We also checked our simulator against tougher gold-standard math.

### 3. What We Found
- **Cyanide waits, then snaps:** Plain water takes 10 billion years to crack cyanide, then closes the next step in under one billionth of a second.
- **Helper water lowers hills:** Adding one water molecule sharply cuts the Strecker joining barrier.
- **Plain water stalls copying:** Neutral copying stays frozen, while the alkaline drain destroys food in milliseconds once active.

### 4. What's Next & Why
Next we test whether mild bases or magnesium helpers outrun that food-drain trap. Rung 4 stays open until every loop step passes full path checks.

<details><summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

### `exp22_rung4_self_copying_loop_marathon` — Honest Status: `PARTIAL_PROGRESS_IN_PROGRESS` (`active_rung = 4`, `exit_gate_passed = false`)

| Check / Species | Tier / Status | Key Metric | Plain Reading |
| :--- | :--- | :--- | :--- |
| **Verified `N_imag = 0` Valleys** | `18` unique (`6/6` diffuse `def2-SVPD→TZVPD` anions) | Dual `ε = 78.4 / 60.9` SPs, `symmetry=False` | Doubled from `9` → `18`, incl. `MGX`, `HOCH2CN`, `HCONH2`, `CH2(OH)2`, `GA`, `Z-enediol`, `GA_enolate_SVPD`, `CH3O-`, `CN-`. |
| **`TS_R08_w1`** (`HCN + 2 H₂O → HN=CHOH + H₂O`) | **`IRC ✓`** (`closure = 4.88e-15 kcal/mol`) | `ΔG‡(55.5 M) = 42.99 kcal/mol`, `t½ = 1.02×10¹⁰ yr` (`25 °C`) / `4.43 Myr` (`80 °C`, `ε=60.9`), `KIE = 31.88` | Neutral `HCN` hydrolysis frozen; `BSSE +14.55 kcal/mol` disclosed. |
| **`TS_R08_taut`** (`HN=CHOH + H₂O → HCONH₂ + H₂O`) | **`IRC ✓`** (`closure ≤ 3.55e-15`) | `ΔG‡_fwd = +6.64`, `ΔG_rxn = −14.84 kcal/mol`, `t½ = 716.48 ps` (`321.76 ps` @ `80 °C`) | `4.47×10²²×` faster than `TS_R08_w1`; snaps shut irreversibly. |
| **`TS_R11_strecker_uncat`** (`CH₂O + HCN → HOCH₂CN`) | **`IRC ✓`** (`step0 err ≤ 1.4e-4`) | `ΔE‡_fwd = 42.80`, `ΔE_rxn = −15.40 kcal/mol`, `μ = 13.16 D` (`TZVPD`), `t½(0.1 M) = 4.80×10¹⁵ yr` | Direct polar crossing, no zwitterion well. |
| **`TS_R11_strecker_w1`** (`+1 H₂O` Strecker) | **`TS ✓`** (`N_imag = 1`, `ν* = −685.99 cm⁻¹`, IRC pending) | `ΔE‡_sep = 24.07 kcal/mol` (`−16.60 kcal/mol`, `−4.80 D` vs uncat) | Helper water collapses Strecker hill dramatically. |
| **`TS_F1_enol_w1`** (`HOCH₂CHO + H₂O → Z-enediol + H₂O`) | **`TS ✓`** (`N_imag = 1`, `ν* = −1236.39 cm⁻¹`, both descents done) | `ΔG‡(55.5 M) = 46.60 kcal/mol`, `t½ = 5.58×10¹² yr` (`2.87×10⁸ yr` @ `80 °C`) | Neutral enolization frozen; base / `Mg²⁺` mandatory. |
| **`TS_R09_cannizzaro_OH`** (`CH₂(OH)O⁻ + CH₂O → HCOOH + CH₃O⁻`) | **`TS ✓`** (`def2-TZVPD//SVPD`, `ν* = −662.71 cm⁻¹`, IRC pending) | `ΔE‡_fwd = +3.97`, `ΔG‡_fwd(298 K, 1 M, qRRHO) = +11.66 kcal/mol`, `k_eff = 2.75×10⁴ M⁻¹ s⁻¹` | Fast alkaline food drain (`ΔG_rxn = −12.02 kcal/mol`). |
| **`CCSD(T)` Cross-Checks** | `5` valleys + `2` TSs (`PASS`) | Valley `MAE = 2.13 kcal/mol` (`max T₁ = 0.0171`); 2-TS `MAE = 2.43` (`def2-SVPD`) / `4.15` (`cc-pVDZ`) | `TS_R08_w1` res `−0.77` (`T₁=0.0165`); `TS_R11` `SVPD` res `−4.10` (`T₁=0.0237 ≤ 0.025`). |

- **Safdi Blind Audits (`[SME-5]` x2):** Sprint #1 `PASS_WITH_WARNINGS` (0 veto bugs). Sprint #2 physics/arithmetic `PASS` (`VETO-S2-01`: hardcoded `/home/` path in docstring `src/exp22_s2_mgx_and_cannizzaro.py:21` fixed; `spine_guard.py check-drift` & `self-test` 7/7 pass).
- **Files:** [`experiments/exp22_rung4_self_copying_loop.py`](experiments/exp22_rung4_self_copying_loop.py) · [`results/rung4_self_copying_loop/scorecard.json`](results/rung4_self_copying_loop/scorecard.json) · [`src/quantum_core.py`](src/quantum_core.py) · [`docs/toys/rung4_self_copying_loop.html`](docs/toys/rung4_self_copying_loop.html) · [`docs/report/index.html`](docs/report/index.html)

</details>
