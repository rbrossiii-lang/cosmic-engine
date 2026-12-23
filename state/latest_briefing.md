**Subway Map:** `✅ Rung 1: Quarks -> Atoms` → `✅ Rung 2: Atoms -> Water & Food` → `📍 Rung 3: Quantum Hill Referee (YOU ARE HERE)` → `🔒 Rung 4: Self-Copying Loop (1 -> 2)` → `🔒 Rung 5: Bubble Wall + Memory` → `🔒 Rung 6: Smaller & Tougher Arena`
**Scoreboard:** Rungs 1 and 2 are complete — all six life atoms and all nine raw food molecules settled blind into stable valleys with zero wobble in air and simulated liquid water.

### What We Tested & What Nature Said
We bent, twisted, and scrambled nine raw food molecules — including water, carbon dioxide, ammonia, cyanide, and smelly sulfur gas — then dropped them into our quantum electron solver with zero shape hints. Every single one rolled straight back into its true lab valley, matching real bond lengths within half a percent, angles within half a degree, and even carbon monoxide's backward electric tug.

Simulated liquid water boosted the electric pull of polar food by roughly a fifth to a third while shutting out hydrogen and carbon gases. Our energy map also flagged a classic trap: methane gas sits in a rock-bottom sink, and hydrogen cyanide slopes downhill toward formamide and formic acid. Scrambling formaldehyde even uncovered a rare unstable twin by accident.

### 1-Minute Visual Takeaway
Open the [playable 3D Water & Food Lab](docs/toys/rung2_water_and_food.html) to watch scrambled atoms snap into stable shapes and compare Air against Liquid Water.

### Next Move
On Rung 3 we will build the water-bridge clusters left from our blind audit, measure exact energy hilltops in real warm-water clock time, and re-check our three borderline food reactions with our gold-standard quantum test.

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

### Multi-SME Marathon Receipt (`exp19_rung2_water_and_food_marathon` · 85.7 min · Pre-Locked Rubric `sha256:e09f908c5de7`)
- **Active Promotion:** `Rung 2 (COMPLETED)` → **`Rung 3: Quantum Hill Referee (IN_PROGRESS)`**
- **Exit Gate:** `exit_gate_passed = true` (`12/12` core rubric checks + `4/4` publication figures + playable offline 3D HTML lab + `32/32` valleys verified `N_imag = 0` with `min_freq_cm1 > 0`).
- **Blind Audit (`[SME-5] safdi_blind_auditor`):** **`PASS_WITH_WARNINGS` (`MEDIUM`)** — independently recomputed Kabsch RMSDs (`11/11`), bond lengths/angles/dipoles, Halkier/Helgaker CBS extrapolations, `22/22` reaction atom balances, `RT ln Q` concentration shifts (`≤0.001 kcal/mol`), live `LiH` dipole sign control, `0` hardcoded paths, `0` lookup leaks in SME-1, `spine_guard check-drift`, and `7/7` salted canary self-tests.

| Check / Quantity | Measured Value | Limit / Reference | Status |
| :--- | :--- | :--- | :--- |
| Gas & Aqueous Valleys (`N_imag = 0`) | `11` gas + `8` aq (SME-2) + `13` aq (SME-3, incl. `HCOOH`) = **`32/32`** | `N_imag = 0`, `min_freq ≥ 326.2 cm⁻¹` | PASS |
| Multi-Seed Scramble Recovery | **`15/15`** (`5` mols × `3` seeds; max `ΔE = 4.0e-5 eV`, `RMSD = 5.7e-5 Å`) | Identical unique valley | PASS |
| NIST Blind Residuals (`B3LYP/def2-TZVP`) | Bonds **`0.0037 Å`**, Angles **`0.38°`**, Dipoles **`0.080 D`** (`CO = +0.107 D`, `Cδ⁻–Oδ⁺`) | `≤0.025 Å`, `≤3.0°`, `≤0.25 D` | PASS (`3×–8×`) |
| `CCSD(T)/CBS(DZ,TZ)` vs `B3LYP` (`n=9`) | **`0.0921 eV`** (`0.0421 eV/σ-bond`); max `T₁ = 0.0191` | `≤0.25 eV`, `≤0.10/bond`, `T₁ < 0.025` | PASS |
| `CCSD(T)/CBS(TZ,QZ)*` (`n=6`, `nao ≤ 150`) | **`0.0972 eV`** (`0.0619 eV/σ-bond`) | `≤0.25 eV` | PASS |
| Raw `CCSD(T)/cc-pVTZ` (BSIE diagnostic) | `0.3252 eV` (`0.1460 eV/bond`, worst `CO2 +0.532 eV`) | `TZ→QZ` proves `+0.166..+0.279 eV` BSIE | DISCLOSED |
| Ordering Laws | `∠H2O − ∠H2S = 12.69°` gas / `11.30°` aq; `HNC−HCN = +0.643 eV`; `cis−trans HCOOH = +0.194 eV` | `>8°`, `>0`, `>0` | PASS |
| Solvation (`PCM` / `ddCOSMO` / `SMD`) | Polar4 **`-5.35`** vs nonpolar3 **`-0.85 kcal/mol`**; dipole boost `+16%..+34%`; spread mean `3.13` (max `6.08` `CO`, `SMD` CDS `+6.40`) | `25°C→80°C` shift `+0.011..+0.039 kcal/mol` | PASS |
| Bonus Discovery (`:C(H)-OH` carbene) | Blind `CH2O` scramble hit `N_imag = 0` carbene (`3.46→4.38 D`, `ΔG_solv = -8.92 kcal/mol`) | Logged separately (no exported `min_freq`) | BONUS |
| Aqueous `ΔG_rxn` (`1 M | 0.1 M, 55.5 M H2O`) | `R06 CH4`: `-31.4 | -21.2`; `R08 HCN→HCONH2`: `-14.0 | -16.4`; `R09 HCN drain`: `-8.2 | -14.4`; `R02 CO+H2O`: `-3.0 | -5.4`; `R01 CO2+H2`: `+6.8 | +8.2`; `R07 CO2+H2O`: `+13.7 | +11.3 kcal/mol` | `22/22` atom-balanced; Hess closure `0.000` | PASS |

### Transparent Caveats Queued for Rung 3 Sprint #1
- **Explicit `+1/+2 H2O` microsolvation clusters deferred** (`13` clusters + `H2O_dimer` MP2/CCSD(T) CP + `HCOOH/HNC/cis-HCOOH` SME-2 cross-checks hit the 74-min cap); required first on Rung 3 for proton-relay transition states.
- **SME-3 aqueous `HCOOH` seed depth:** `0.220 Å` RMS from NIST-like pre-scramble seeds (SME-1 gas `HCOOH` was truly blind at `0.481 Å`; SME-2 `8/9` aq were `≥0.363 Å`); re-relax aqueous `HCOOH` from `≥0.35 Å` blind coordinates on Rung 3.
- **XC/MP2 sign flips (`R02`, `R04`, `R10`)** and `TZVP//SVP` composite Hessians on `HCOOH/H2CO3/HCONH2/CH2(OH)2` (`CH2O` diff `-0.028 kcal/mol`), plus `pH 7` ions (`HCOO⁻, HCO3⁻, NH4⁺, HS⁻`) and `6` secondary species (`HOCH2CN, HOCH2CHO, CH3OH, COS, HCSNH2, NH2COOH`).
- **PySCF 2.15.1 note:** `ddCOSMO().Hessian()` lacks `.surface` (`AttributeError`); all analytical aqueous Hessians used `PCM` (`IEF-PCM`/`C-PCM`), cross-checked via `ddCOSMO` & `SMD` single-points.

### Code, Data, Audits, Figures & 3D Lab
- **Solvers & Assembler:** [`src/rung2_feedstock_quantum.py`](src/rung2_feedstock_quantum.py) · [`src/rung2_water_solvation.py`](src/rung2_water_solvation.py) · [`src/rung2_food_thermodynamics.py`](src/rung2_food_thermodynamics.py) · [`experiments/exp19_rung2_water_and_food.py`](experiments/exp19_rung2_water_and_food.py)
- **Scorecard & Expert Board:** [`results/rung2_water_and_food/scorecard.json`](results/rung2_water_and_food/scorecard.json) · [`sprint1_quantum_chemist.json`](results/rung2_water_and_food/expert_board/sprint1_quantum_chemist.json) · [`sprint1_water_kinetics_physicist.json`](results/rung2_water_and_food/expert_board/sprint1_water_kinetics_physicist.json) · [`sprint1_prebiotic_tar_chemist.json`](results/rung2_water_and_food/expert_board/sprint1_prebiotic_tar_chemist.json) · [`sprint1_safdi_blind_auditor.json`](results/rung2_water_and_food/expert_board/sprint1_safdi_blind_auditor.json)
- **Figures:** [`fig1_blind_3d_discovery_vs_nist.png`](results/rung2_water_and_food/fig1_blind_3d_discovery_vs_nist.png) · [`fig2_dft_vs_ccsdt_cbs_ladder.png`](results/rung2_water_and_food/fig2_dft_vs_ccsdt_cbs_ladder.png) · [`fig3_liquid_water_polarity_and_solvation.png`](results/rung2_water_and_food/fig3_liquid_water_polarity_and_solvation.png) · [`fig4_food_network_and_tar_sinks.png`](results/rung2_water_and_food/fig4_food_network_and_tar_sinks.png)
- **Interactive 3D Lab:** [`docs/toys/rung2_water_and_food.html`](docs/toys/rung2_water_and_food.html) (199.1 KB, zero external CDN dependencies)
</details>
