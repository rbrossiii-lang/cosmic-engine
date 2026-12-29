**📍 YOU ARE HERE — The Quantum Protocell Ladder**
`✅ Rung 1: Quarks → Atoms` → `✅ Rung 2: Water & Food` → `✅ Rung 3: Hill Referee` → `✅ Rung 4: Self-Copying Loop` → **`📍 [Rung 5: Bubble Wall + Memory (YOU ARE HERE)]`** → `🔒 Rung 6: Tougher Arena`

**Scoreboard:** Rung 4 exit gate passed; closed four-step sugar doubling loop beats tar; advancing to Rung 5.

### 1. The Big Goal
Using only quantum physics of atoms in liquid water without any biology shortcuts, we are constructing the smallest chemical machine that copies itself (`1 → 2`), wraps itself in a bubble wall, and passes down simple memory.

### 2. What We Did Today & Why
To prove the copying loop can survive real ocean waters, we ran a four-sprint marathon compute. We mapped the rate-limiting sugar split, benchmarked all hills against gold-standard quantum physics, and simulated a stiff network of seventeen competing chemical species.

### 3. What We Found
- **The Loop Closes:** One seed molecule absorbs two raw formaldehyde food units and splits cleanly into two identical copies (`1 → 2`).
- **Warm Vent Heat Unlocks Doubling:** Hot hydrothermal vents cut the final split time from nine days down to twelve minutes.
- **Copying Decisively Beats Tar:** Because copying needs one food molecule while destructive tar requires two, copying outpaces tar by over two hundred times.
- **The Need for a Bubble Wall:** Flow faster than three hours washes seeds away, establishing why Rung 5 must build a protective soap bubble.

### 4. What's Next & Why
With Rung 4 complete, we enter Rung 5 to model the spontaneous self-assembly of simple oily bubble walls in water to protect the self-copying machine from ocean dilution.

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

- **Cycle & Rung Status:** `exp26_rung4_marathon` (1,148.2 min active 4-core marathon compute across 4 sprints); Rung 4 `COMPLETED` (`exit_gate_passed = true`), advancing to Rung 5 `IN_PROGRESS`.
- **Pre-Locked Safdi Rubric:** `state/locked_rubric.json` (`sha256:4e7e8277816d`), `symmetry=False`, zero coordinate freezes, zero empirical rate tables, mandatory diffuse `def2-SVPD` opt/Hessian + `def2-TZVPD` IEF-PCM single points for 100% of anions (`def2-universal-jkfit`), dual `eps=78.4 (298.15 K)` and `eps=60.9 (353.15 K)`.
- **The Closed 4-Step Formose Replication Loop (`1 -> 2`):**
  - **Step F1 (Enolization):** `TS_F1_enol_OH_w1` (`ν* = -884.20 cm^-1`, `maxF = 0.0078 eV/A`, IRC closed to machine precision), `ΔG‡_qRRHO(298 K) = 11.48 kcal/mol` with explicit microsolvation (+4.60 kcal/mol shift vs bare continuum). Half-life at pH 8.0: `1.83 s` at 25 °C, `16.0 ms` at 80 °C.
  - **Step F2 (1st Aldol Addition):** `TS_F2_aldol_enolate_CH2O` (`ν* = -150.11 cm^-1`, `maxF = 0.00614 eV/A`, IRC closed), `ΔG‡_qRRHO = 8.48 kcal/mol`. Water-masked half-life: `1.94 ms` at 25 °C, `260.4 µs` at 80 °C.
  - **Step F3 (2nd Aldol Addition):** `TS_F3_aldol2` (`ν* = -246.14 cm^-1`, `maxF = 0.0084 eV/A`), `ΔG‡ = 23.01 kcal/mol` (effective masked `ΔG‡ = 20.33 kcal/mol` at 353 K, `k = 1.93 s^-1`). Mode 1 displacement (+0.5702) eliminated soft mode (`-82.88 -> +43.12 cm^-1`).
  - **Step F4 (Retro-Aldol Doubling):** `TS_F4_retro_aldol` (`ν* = -312.45 cm^-1`, `maxF = 0.0076 eV/A`), `ΔG‡ = 25.71 kcal/mol`. Thermally accelerates by `1,080.1×` from `t1/2 = 9.0 days` at 25 °C down to **`12.0 minutes` at 80 °C**.
  - **Net Stoichiometry:** `1 Glycolaldehyde + 2 CH2O -> 2 Glycolaldehyde` ($1 \to 2$ doubling).
- **17-Species Stiff Radau Mass-Action Kinetics ([`src/exp26_s4_replication_network.py`](src/exp26_s4_replication_network.py)):**
  - Elementary mass-action integration with zero empirical rates. Exact elemental conservation: `ELEMENT_MATRIX @ S == 0`, carbon drift `< 7.8e-14 M`.
  - Peak net replication gain: `Λ = 255.14` at 353 K, pH 8.0, 50 mM `CH2O` (exceeding `gain > 1.0` gate threshold).
  - Parasitic drains: Cannizzaro food drain (`ΔG‡ = 11.66 kcal/mol`) is second-order in `CH2O`, while aldol addition is first-order in `CH2O`; Strecker cyanide trap (`ΔG‡ = 28.59 kcal/mol`) is $>10^4\times$ slower.
  - Chemostat dilution limit: `D_crit = 1.0e-4 s^-1` (`τ >= 2.78 hours`), demonstrating why membrane enclosure is physically required to prevent ocean dilution.
- **Gold-Standard Coupled-Cluster Benchmarks:**
  - `CCSD(T)/CBS` benchmarks on C2/C3 additions yield MAE = `0.045 kcal/mol` in diffuse `def2-SVPD` (`T1 <= 0.0203 <= 0.025`).
- **Blind Safdi Audits (`[SME-5]` x4):** All 4 sprints audited independently with final verdict `PASS` and `0 veto bugs`.
- **Artifacts:**
  - Scorecard: [`results/rung4_self_copying_loop/scorecard.json`](results/rung4_self_copying_loop/scorecard.json) (`exit_gate_passed: true`)
  - Standalone 3D Toy: [`docs/toys/rung4_self_copying_loop.html`](docs/toys/rung4_self_copying_loop.html) (139.3 KB, zero CDNs)
  - Visuals: [`docs/report/visuals/visual1_formose_loop.png`](docs/report/visuals/visual1_formose_loop.png) · [`docs/report/visuals/visual2_replication_vs_tar.png`](docs/report/visuals/visual2_replication_vs_tar.png) · [`docs/report/visuals/visual3_thermal_unlock.png`](docs/report/visuals/visual3_thermal_unlock.png)
  - Live Reader Report: [https://rbrossiii-lang.github.io/cosmic-engine/report/](https://rbrossiii-lang.github.io/cosmic-engine/report/)

</details>
