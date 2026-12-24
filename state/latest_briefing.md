**Subway Map:** `✅ Rung 1: Quarks -> Atoms` → `✅ Rung 2: Atoms -> Water & Food` → `✅ Rung 3: Quantum Hill Referee` → `📍 Rung 4: Self-Copying Loop (1 -> 2) (YOU ARE HERE)` → `🔒 Rung 5: Bubble Wall + Memory` → `🔒 Rung 6: Smaller & Tougher Arena`
**Scoreboard:** Rungs 1–3 are complete — six life atoms, nine food molecules, and seventeen verified reaction hilltops are proven from quantum math. Three playable 3D labs are live.

### 1. The Big Goal
We are proving, from basic atoms and quantum rules with no biology shortcuts, the smallest chemical machine in water that copies itself without turning into tar.

### 2. What We Did & Why
Before hunting for a self-copying loop, we needed a reliable stopwatch. We built an automated hilltop finder that checks every reaction path from both sides and turns hill heights into real warm-water clock time.

### 3. What We Found
Water colliding alone with food hits towering hills: over a hundred thousand years for formaldehyde and over a trillion years for carbon dioxide. Add just one or two neighbor water molecules as a proton bucket brigade, and those hills collapse. Formaldehyde drops to two minutes with one helper water and a blink of an eye with two. Direct carbon dioxide plus hydrogen stays blocked past cosmic history without a metal helper. Our blind auditor also caught and forced fixes for three real unit and vibration bugs.

### 4. What's Next & Why
On Rung 4 we race water-bridge food steps against tar side-hills and test metal helpers to build our first self-copying loop.

Open the [3D Quantum Hill Referee](docs/toys/rung3_quantum_hill_referee.html) or the [full-screen report](https://rbrossiii-lang.github.io/cosmic-engine/report/).

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

### Multi-SME Marathon Receipt (`exp20_rung3_quantum_hill_referee_marathon` · `7.37` CPU-hours · Pre-Locked Rubric `sha256:76a9edd1660d`)
- **Active Promotion:** `Rung 3: Quantum Hill Referee (COMPLETED)` → **`Rung 4: Self-Copying Loop (1 -> 2) (IN_PROGRESS)`**
- **Exit Gate:** `exit_gate_passed = true` (`18/18` gate checks PASS; `17/18` bidirectional IRC-verified `N_imag = 1` TS phase runs across `8` unique reactions; zero fitted rate constants; offline 117 KB 3D HTML lab live).
- **Wavefunction & Literature Checks:** All `6/6` blind gas-phase barriers (`TZVP//SVP`) landed inside pre-locked experimental/literature bands. Gold-standard `CCSD(T)/CBS` gas TS barrier cross-checks (`TS1–TS4`): `B3LYP/def2-TZVP` MAE **`0.65 kcal/mol`**, `MP2/cc-pVTZ` `0.71`, `PBE0/def2-TZVP` `2.71`. `TS1/TS3/TS4` single-reference clean (`T₁ ≤ 0.0176 < 0.025`); `TS2` honestly flags `T₁ = 0.0265`.

| Reaction (aq `IEF-PCM ε = 78.4`, `298.15 K`) | Extra `H₂O` Bridge | `ΔG‡` (`kcal/mol`) | `ν‡` (`cm⁻¹`) | `κ` (`Eckart` / `Wigner`) | `H/D KIE` | Half-Life `t½` (`25°C` / `80°C`) | IRC Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CH₂O + H₂O → CH₂(OH)₂` (`TS4`) | `0` | `38.00` | `-1607.0` | `232.2` / `3.51` | `112.8` | `1.10×10⁵ yr` / `175 yr` | Yes (`15` frames) |
| `CH₂O + 2 H₂O → CH₂(OH)₂ + H₂O` (`TS7`) | `+1` | `21.60` | `-1170.5` | `5.77` / `2.33` | `19.4` | `2.19 min` / `2.50 s` | Yes (`15` frames) |
| `CH₂O + 3 H₂O → CH₂(OH)₂ + 2 H₂O` (`TS8`) | `+2` | **`16.95`** | `-800.1` | `2.02` / `1.62` | `4.45` | **`145.65 ms`** (`2.4×10¹³×` faster) | Yes (`15` frames) |
| `CO₂ + H₂O → H₂CO₃` (`TS3`) | `0` | `49.09` | `-1745.1` | `2368.0` / `3.95` | `629.1` | `1.43×10¹² yr` / `4.33×10⁸ yr` | Yes (`15` frames) |
| `CO₂ + 2 H₂O → H₂CO₃ + H₂O` (`TS5`) | `+1` | **`25.42`** | `-747.5` | `1.84` / `1.54` | `5.03` | **`3.03 d`** / `26.4 min` (`1.7×10¹⁴×`) | Yes (`15` frames) |
| `CO₂ + 3 H₂O → H₂CO₃ + 2 H₂O` (`TS6`) | `+2` | `25.45` (`55.5 M sep`) | `-381.5` | `1.14` (`Wigner`) | — | `ΔE‡_sep = 7.39` (`-39.72` drop) | Partial (downhill both sides) |
| `cis-HCOOH → trans-HCOOH` (`TS1`) | `0` | `9.51` | `-662.4` | `1.60` / `1.43` | `2.02` | `656 ns` / `54 ns` | Yes (`15` frames) |
| `HNC → HCN` (`TS2`, patched `BUG-03`) | `0` | `31.73` (`TZVP-full: 31.96`) | `-1120.5` | `5.25` / `2.22` | `7.84` | `122.6 yr` (`TZVP-full: 181.6 yr`) | Yes (`15` frames) |
| `CO₂ + H₂ → HCOOH` (`TS9`, uncat) | `0` | `72.55` | `-2107.6` | `5.31` (`Wigner`*) | — | `1.01×10³² yr` (`Wigner`*) | Yes (`15` frames) |

*\*Transparent caveat: ultra-steep `|ν‡| = 2108 cm⁻¹` triggers 1D parabolic Eckart breakdown (`κ_E = 4.83×10⁸` → `1.11×10²⁴ yr`); primary scorecard reports conservative `Wigner` (`κ_W = 5.31` → `1.01×10³² yr`).*

### Safdi Blind-Audit Bugs Caught & Patched (`SME-5`)
- **`BUG-01 [CRITICAL]`** (`src/rung3_relay_scaffolds.py:329-331`): `cm⁻¹ × H_C_CM_TO_HA` shrunk freqs `42.7×`, wiping `97.7%` ZPE. Fixed to `har["freq_au"]`; `R01: -5.89 → +7.03`, `R04: -11.61 → +0.05`, `R02@55.5 M: -17.14 → -5.00 kcal/mol`.
- **`BUG-02 [HIGH]`** (`src/rung3_relay_scaffolds.py:332-333`): double-counted `RT ln 2` on `H₂/CO₂`. Fixed to native `thermo.thermo()`.
- **`BUG-03 [HIGH]`** (`src/rung3_hill_referee.py:499,525,536`): `linear_tol` `or`/`and` mismatch dropped 1 `HNC` bend mode on `TS2`. Patched to unified `_axis_is_zero(linear_tol=1e-3)`; `TS2` restored to `(4,3,4)` modes, `aq TZVP KIE: 5.33 → 7.35`, `t½: 91.6 → 181.6 yr`.

### Rung 2 Blind-Audit Remediation Completed
- **Blind aqueous `HCOOH` re-check:** `initial_kabsch_rmsd = 0.442 Å ≥ 0.35 Å`, `N_imag = 0`, matched Rung 2 within `0.00062 Å`.
- **`CCSD(T)/CBS(DZ,TZ)` sign-flip audit (`R02/R04/R10`, `max T₁ = 0.0182`):** both DFT functional error and `IEF-PCM` vs `SMD` cavitation flip `1 M` signs; `R02` & `R10` turn downhill in `55.5 M` bulk water under both models.
- **Microsolvation clusters & `pH 7` ions:** `5/5` gas clusters `N_imag = 0` (`(H₂O)₂` tightened `maxF = 0.0011 eV/Å`), `4/5` aq `N_imag = 0` (`CO₂·(H₂O)₂` soft `-32.2 cm⁻¹` verified uphill via 1D scan), and `5/5` `pH 7` ions `N_imag = 0` (`HCO₃⁻, HCOO⁻, NH₄⁺, HS⁻, OH⁻`).

### Code, Audits, Visuals & 3D Lab
- **Solvers & Assembler:** [`src/rung3_hill_referee.py`](src/rung3_hill_referee.py) · [`src/rung3_microsolvation_and_cbs.py`](src/rung3_microsolvation_and_cbs.py) · [`src/rung3_water_bridges_and_ccsdt.py`](src/rung3_water_bridges_and_ccsdt.py) · [`src/rung3_relay_scaffolds.py`](src/rung3_relay_scaffolds.py) · [`experiments/exp20_rung3_quantum_hill_referee.py`](experiments/exp20_rung3_quantum_hill_referee.py)
- **Scorecard & Expert Board:** [`results/rung3_quantum_hill_referee/scorecard.json`](results/rung3_quantum_hill_referee/scorecard.json) · [`sprint1_safdi_blind_auditor.json`](results/rung3_quantum_hill_referee/expert_board/sprint1_safdi_blind_auditor.json) · [`sprint3_safdi_blind_auditor.json`](results/rung3_quantum_hill_referee/expert_board/sprint3_safdi_blind_auditor.json)
- **Visuals & Interactive Lab:** [`docs/report/index.html`](docs/report/index.html) · [`docs/toys/rung3_quantum_hill_referee.html`](docs/toys/rung3_quantum_hill_referee.html)
</details>
