**📍 YOU ARE HERE — The Quantum Protocell Ladder**
`✅ Rung 1: Quarks → Atoms` → `✅ Rung 2: Water & Food` → `✅ Rung 3: Hill Referee` → **`📍 Rung 4: Self-Copying Loop (1 → 2)`** → `🔒 Rung 5: Bubble Wall` → `🔒 Rung 6: Arena`

**Scoreboard:** `20` verified sugar valleys and `8` quantum hills (`5` full downhill paths checked) on Rung 4.

### 1. The Big Goal
Using only quantum physics of atoms in water—zero biology shortcuts—we want the smallest molecule ring that copies itself (`1 → 2`) faster than side-reactions turn it into tar.

### 2. What We Did Today & Why
Because plain neutral water freezes sugar copying for trillions of years, we tested whether mildly alkaline water unlocks the first two copying steps fast enough to beat a competing alkaline food drain. We also finished the full downhill check of a cyanide side-trap and mapped two new three-carbon sugars.

### 3. What We Found
- **Alkaline water unlocks copying:** Hydroxide ions drop the opening sugar step from trillions of years down to `77 milliseconds`.
- **Sugar growth beats the drain:** Snapping onto raw food takes just `1.94 milliseconds`—about **`140×` faster** than the alkaline food drain at room temperature.
- **New sugars & honest caution:** Both three-carbon sugars settled cleanly, and our fifth full path locked in the cyanide trap. Our blind audit found zero physics bugs, but noted bare hydroxide gives a best-case speed until we add explicit water shells.

### 4. What's Next & Why
Next we will add explicit water shells around hydroxide, finish full downhill paths for both new hills, and measure the four-carbon splitting step (`1 → 2`).

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

- **Cycle:** `exp25_rung4_self_copying_loop_marathon` (`146.6 min` active 4-core compute across 3 isolated-context Science SMEs + fresh blind Safdi audit; `exit_gate_passed = false`, honest `PARTIAL_PROGRESS_IN_PROGRESS`).
- **Pre-Locked Safdi Rubric:** `state/locked_rubric.json` (`sha256:d466349af8b9`), `symmetry=False`, zero coordinate freezes, zero fitted rates, mandatory diffuse `def2-SVPD` opt/Hessian + `def2-TZVPD` IEF-PCM single points for 100% of anions (`def2-universal-jkfit`), dual `eps=78.4 (298.15 K, pKw=14.00)` and `eps=60.9 (353.15 K, pKw=12.60)`.
- **New Base-Catalyzed Formose Saddles (`6 -> 8` verified `N_imag = 1` saddles, [`src/exp24_s1_base_formose_ts.py`](src/exp24_s1_base_formose_ts.py)):**
  - `TS_F1_enol_OH` (`HOCH2-CHO + OH- -> [HOCH=CH-O]- + H2O`): `N_imag = 1` (`ν* = -935.40 cm^-1`, `maxF = 0.01216 eV/A`), `ΔG‡(298 K, 1 M, qRRHO) = +6.88 kcal/mol` (`t1/2 = 77.22 ms` at pH 7, `772 us` at pH 9; `353 K`: `+7.94 kcal/mol`, `2.26 ms` at pH 7) — `39.7 kcal/mol` below neutral `TS_F1_enol_w1` (`46.60 kcal/mol`, `5.54e+12 yr`). *Caveat:* bare continuum `OH-` (`ΔG_rxn = -8.44 kcal/mol`) omits explicit `OH-(H2O)1..3` first-shell waters (lower bound).
  - `TS_F2_aldol_enolate_CH2O` (`[HOCH=CH-O]- + CH2O -> C3 alkoxide`): `N_imag = 1` (`ν* = -150.11 cm^-1`, `C2-C3 = 2.2748 A`, `maxF = 0.00614 eV/A`), `ΔG‡(298 K, 1 M, qRRHO) = +8.48 kcal/mol` (`t1/2 = 1.80 us` unmasked, `1.94 ms` at `99.91%` `CH2O` mask; `353 K`: `+10.09 kcal/mol`, `260.38 us` masked) — **`139.86x` faster** than `TS_R09_cannizzaro_OH` (`11.66 kcal/mol`, `271.0 ms` masked) at `25 C` and **`55.49x` faster** at `80 C`. *Safdi disclosure:* `TS_F2` Hessian used `leb=11` vs `leb=17` opt/SP (`+0.50 kcal/mol` quadrature offset; queued for matched `leb=17` re-Hessian + full IRC).
- **5th 100% IRC-Verified Rung 4 TS (`TS_R11_strecker_w1`) + `CCSD(T)`/CP-BSSE Audit ([`src/exp24_s1_strecker_irc_and_ccsdt.py`](src/exp24_s1_strecker_irc_and_ccsdt.py)):**
  - RC (`CH2O...HCN...H2O`, `N_imag = 0`, `f0 = +26.82 cm^-1`, `maxF = 0.00229 eV/A`) and PC (`HOCH2CN...H2O`, `N_imag = 0`, `f0 = +24.20 cm^-1`, `maxF = 0.00261 eV/A`), closure `7.11e-15 kcal/mol`. Complex `t1/2 = 479.7 yr` (`25 C`) / `125.0 d` (`80 C`); separated 3-body `6.98e+07 yr` (`0.1 M`), `79,411x` (`71.5x` masked) faster than neutral `TS_F1_enol_w1`.
  - Boys-Bernardi CP-BSSE (`+9.15 SVP -> +1.74 TZVP`) accounts for `+7.40` of the `+7.23` gas (`+8.00` PCM) jump (`CP SVP 28.77` vs `CP TZVP 28.59`). Raw gas `CCSD(T)/cc-pVDZ = 27.99 kcal/mol` (`T1 = 0.0180`, composite `+ PCM = 25.21` vs `TZVPD PCM 25.30`); Safdi audit notes raw `cc-pVDZ` retains DZ 3-body BSSE (same-basis `B3LYP/cc-pVDZ - CCSD(T) = -8.22`), queuing CP-`CCSD(T)` for `exp25`.
- **New Verified C3 Sugar Valleys (`18 -> 20`, [`src/exp25_s1_c3c4_valleys.py`](src/exp25_s1_c3c4_valleys.py)):**
  - `glyceraldehyde` (`C3H6O3`, `N_imag = 0`, `f0 = +106.55 cm^-1`, `maxF = 0.01484 eV/A`) and `dihydroxyacetone` (`C3H6O3`, `N_imag = 0`, `f0 = +31.49 cm^-1`, `maxF = 0.00571 eV/A`). Balanced `def2-TZVPD` aqueous `ΔG_rxn (298 K, 1 M, qRRHO)`: `GA -> DHA = -8.62 kcal/mol` (`-9.20` RRHO), `glycolaldehyde + CH2O -> GA = +2.57`, `-> DHA = -6.04 kcal/mol`.
- **Blind Safdi Audit (`[SME-5]`):** [`exp24_s1_safdi_blind_auditor.json`](results/rung4_self_copying_loop/expert_board/exp24_s1_safdi_blind_auditor.json) — Verdict `PASS_WITH_WARNINGS` (`0` veto bugs, `7` transparent warnings), `spine_guard.py check-drift` & `self-test` `7/7` PASS.
- **Full Scorecard & Visuals:** [`experiments/exp25_rung4_self_copying_loop.py`](experiments/exp25_rung4_self_copying_loop.py) · [`results/rung4_self_copying_loop/scorecard.json`](results/rung4_self_copying_loop/scorecard.json) · [Full-Screen iPad Report](https://rbrossiii-lang.github.io/cosmic-engine/report/) · [Offline 3D Lab](https://rbrossiii-lang.github.io/cosmic-engine/toys/rung4_self_copying_loop.html).

</details>
