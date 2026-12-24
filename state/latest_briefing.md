**Subway Map:** `✅ Rung 1: Quarks -> Atoms` → `✅ Rung 2: Atoms -> Water & Food` → `✅ Rung 3: Quantum Hill Referee` → `📍 Rung 4: Self-Copying Loop (1 -> 2) (YOU ARE HERE)` → `🔒 Rung 5: Bubble Wall + Memory` → `🔒 Rung 6: Smaller & Tougher Arena`
**Scoreboard:** Steps 1–3 are complete; Step 4 is actively running with two new reaction hilltops, a working water-mask network model, and a new interactive lab live.

### 1. The Big Goal
We are proving, from basic atoms and quantum rules with no biology shortcuts, the smallest chemical machine in water that copies itself faster than side reactions make tar.

### 2. What We Did & Why
To test a sugar-copying loop against drains, we mapped its starting molecules, solved two side-reaction hilltops, audited electron-cloud sizes, and built an atom-conserving network model powered by our stopwatch.

### 3. What We Found
Water locks away almost all dissolved formaldehyde, leaving under one tenth of one percent free at room temperature; warming to eighty degrees frees nearly seven times more food. Plain water breaks down cyanide only over tens of billions of years, far outlasting formaldehyde. Our blind auditor caught nine bugs and forced wider electron clouds for hydroxide, fixing a fake superacid error. Step four stays open honestly until every copying hilltop finishes its path check.

### 4. What's Next & Why
Next we finish downhill path checks on our saved hilltops and solve the remaining sugar-copying and tar hills.

Open the [3D Self-Copying Lab](docs/toys/rung4_self_copying_loop.html) or the [full-screen Morning report](https://rbrossiii-lang.github.io/cosmic-engine/report/).

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

### Multi-SME Marathon Receipt (`exp21_rung4_self_copying_loop_marathon` · `3` sprints · `83.2 min` · Pre-Locked Rubric `sha256:5a2d418dadc4`)
- **Status:** **`PARTIAL_PROGRESS_IN_PROGRESS` (`exit_gate_passed = false`, `active_rung = 4`)** — strictly honest; Rung 4 stays open until `>= 8` IRC-verified DFT TSs and all formose loop barriers (`F1–F6`) + tar side-reactions are verified with net replication gain `G > 1.0`.
- **Verified Valleys (`N_imag = 0`, `symmetry = False`):** `9` upgraded Sprint 2 valleys (`OH⁻` and `HCOO⁻` upgraded to `def2-SVPD` opt/Hess + `def2-TZVPD` SP; neutrals refreshed at `grid=3, leb=17, auxbasis=def2-universal-jkfit`) + `2` Sprint 1 checkpoint valleys (`glycolaldehyde`, `glycolaldehyde_enolate` with `def2-SVP` anion caveat).
- **Major Basis-Set Catch (`OH⁻` `basis_ladder_GA_OH.json`):** `GA + OH⁻ → Z-enolate + H₂O` shifts **`-30.41 → -6.86 kcal/mol`** (`def2-SVP` raw `pKa = -7.05` fake superacid + barrierless collapse → `def2-TZVP +6.07` → `def2-SVPD +10.13` → `aug-cc-pVDZ +10.06` → `def2-TZVPD +10.22`; `SVPD` matches `TZVPD` within `0.11 kcal/mol`).

| Result / Species | Level & Charge | Key Metric / Barrier | Clock / Check | Status |
| :--- | :--- | :--- | :--- | :--- |
| `TS_R11_strecker_uncat` (`CH₂O + HCN → HOCH₂CN`) | `DF-B3LYP/def2-TZVP//SVP` `PCM` (`q=0`) | `ν‡ = -454.73 cm⁻¹`, `μ = 13.05 D`, `dE_PCM = +40.67` | Gas `CCSD(T)/DZ = +67.59` (`T₁=0.0246`), composite `+48.19` | `ts_verified=true`, `irc=false` (`plus` `-46.0 kcal/mol`) |
| `TS_R08_w1` (`HCN + 2 H₂O → HN=CHOH + H₂O`) | `DF-B3LYP/def2-TZVP//SVP` `PCM` (`q=0`) | `ν‡ = -1274.60 cm⁻¹`, `ΔG‡(55.5 M) = 42.99 kcal/mol` | `t½ = 4.47×10¹⁰ yr` (`25°C`), `9.62 Myr` (`80°C`), `BSSE +14.54` | `ts_verified=true`, `irc=false` (`plus` `-36.9 kcal/mol`) |
| `TS_F1_enol_w1` (`GA + H₂O → enediol + H₂O`) | `DF-B3LYP/def2-SVP` `PCM` (`q=0`) | Step 12 `maxF = 0.0698 eV/Å`, `Bofill neg=1`, `ov=1.00` | `HF/3-21G` converged (`-1479.1 cm⁻¹`, `maxF=0.0027`) | Checkpoint (`ts_verified=false`) |
| `R_hcn_hydrolysis_step1` (`CCSD(T)/cc-pVDZ`) | Gas wavefunction vs `B3LYP/def2-TZVP` | `-11.27` vs `-15.28 kcal/mol` (`-4.02`) | `max T₁ = 0.0144 < 0.025` | Verified (`PASS`) |
| `R_cannizzaro_neutral` (`CCSD(T)/cc-pVDZ`) | Gas wavefunction vs `B3LYP/def2-TZVP` | `-31.30` vs `-33.11 kcal/mol` (`-1.81`) | `max T₁ = 0.0171 < 0.025` (`2-valley MAE = 2.91 kcal/mol`) | Verified (`PASS`) |
| `CH₂O` Hydration Mask (`Rung 3 TS8` in ODE) | `15`-sp `11`-rxn `Radau` `[C,H,O,N]` | `0.0929%` free (`25°C`) / `0.6265%` free (`80°C`) | Drift `2.84×10⁻¹³ M`, DB err `1.18×10⁻¹⁶`, `D_crit = 3.16×10⁻⁵ s⁻¹` (`8.8 hr`) | Exploratory (`1/11` IRC-verified) |

### Safdi Blind-Audit Bugs Caught & Patched (`BUG-R4-01..07` + `BUG-S3-01..02`)
- `BUG-R4-01`: `pKw(353.15 K) = 12.60` (`[OH⁻] = 2.51×10⁻³ M` at `pH 10`, not `10⁻⁴ M`), `eps = 78.4` vs `~60.9` disclosed.
- `BUG-R4-02`: `CH₂(OH)₂` `σ = 2` aligned across all solvers.
- `BUG-R4-03` & `BUG-R4-07`: Filter `freq_au > 0` before native `thermo.thermo()` and reshape `2D` Hessians to `4D (N,N,3,3)` (live diff `0.0059 kcal/mol`).
- `BUG-R4-04/05/06`: Explicit `auxbasis="def2-universal-jkfit"`, COM-origin anion dipoles, strict Clebsch-Gordan spin checks, aligned Eckart/Wigner switch.
- `BUG-S3-01`: Interpolated Rung 3 `TS8` `dG_rxn` between `298.15 K (-4.1356)` and `353.15 K (-3.5556 kcal/mol)`, raising `80 °C` free `CH₂O` `2.28×` (`0.275% → 0.627%`).
- `BUG-S3-02`: Added explicit `BSSE +14.54 kcal/mol` warning to `sprint3_ts_r08w1.json`.
- Transparent caveats: `TS_R11` gas `CCSD(T)` vs `B3LYP/TZVP` gap is `-7.52 kcal/mol` (`T₁ = 0.0246`, borderline single-ref; 3-pt MAE incl. TS = `4.45 kcal/mol`); `R_hcn_hydrolysis_step1` `B3LYP/TZVP` gas diff is `-4.02 kcal/mol`; `HF/3-21G` seeds (`TS_Cannizzaro_OH`, `TS_R08_taut`, `TS_R11_strecker_w1`, `TS_F2_aldol_enolate_CH2O`) are saved for the next scheduled run.

### Code, Audits, Visuals & Interactive 3D Lab
- **Solvers & Experiment:** [`src/rung4_formose_valleys.py`](src/rung4_formose_valleys.py) · [`src/rung4_hcn_and_tar_races.py`](src/rung4_hcn_and_tar_races.py) · [`src/rung4_formose_barriers.py`](src/rung4_formose_barriers.py) · [`src/rung4_formose_barriers_s2.py`](src/rung4_formose_barriers_s2.py) · [`src/rung4_ccsdt_and_metal.py`](src/rung4_ccsdt_and_metal.py) · [`src/rung4_replication_kinetics.py`](src/rung4_replication_kinetics.py) · [`experiments/exp21_rung4_self_copying_loop.py`](experiments/exp21_rung4_self_copying_loop.py)
- **Scorecard & Blind Audits:** [`results/rung4_self_copying_loop/scorecard.json`](results/rung4_self_copying_loop/scorecard.json) · [`sprint1_safdi_blind_auditor.json`](results/rung4_self_copying_loop/expert_board/sprint1_safdi_blind_auditor.json) · [`sprint2_safdi_blind_auditor.json`](results/rung4_self_copying_loop/expert_board/sprint2_safdi_blind_auditor.json) · [`sprint3_safdi_blind_auditor.json`](results/rung4_self_copying_loop/expert_board/sprint3_safdi_blind_auditor.json)
- **Visuals & Interactive Lab:** [`docs/report/index.html`](docs/report/index.html) · [`docs/toys/rung4_self_copying_loop.html`](docs/toys/rung4_self_copying_loop.html) (`131 KB`, zero external CDNs, Node-verified Rosenbrock2 ODE vs Python `Radau`)
</details>
