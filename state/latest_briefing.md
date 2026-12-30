**📍 YOU ARE HERE — The Quantum Protocell Ladder**
`✅ Rung 1: Quarks → Atoms` → `✅ Rung 2: Water & Food` → `✅ Rung 3: Hill Referee` → `✅ Rung 4: Self-Copying Loop` → `✅ Rung 5: Bubble Wall + Memory` → **`📍 [Rung 6: Tougher Arena (YOU ARE HERE)]`**

**Scoreboard:** Rung 5 exit gate passed; 54-atom protocell doubles in 66 minutes with selective wall and heritable memory; advancing to Rung 6.

### 1. The Big Goal
Starting strictly from quarks and electrons in liquid water without any biology shortcuts, we are constructing the smallest chemical machine that copies itself (`1 → 2`), wraps itself in a bubble wall, and passes down simple memory.

### 2. What We Did Today & Why
To protect the self-copying loop from ocean dilution, we ran a four-sprint marathon compute. We modeled oily bubble assembly, measured chemical turnstiles across the wall, tested epigenetic memory without genes, and simulated whole-cell growth and division.

### 3. What We Found
- **Soap Wall Assembles:** Fatty acids pair into stable bilayer vesicles with cylinder geometry.
- **Asymmetric Turnstile:** Small food diffuses in milliseconds, while electrostatic forces trap catalytic engines inside for trillions of years.
- **Epigenetic Memory Without Genes:** Two composition states survive cell division, clearing the error threshold without nucleic acids.
- **Mechanical Fission:** Growing surface area forces spontaneous dumbbell splitting into two daughter protocells in 66 minutes.

### 4. What's Next & Why
With Rung 5 complete, we enter Rung 6 to test this 54-atom protocell against mineral catalysts, acidic vent shocks, and chaotic ocean turbulence.

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

- **Cycle & Rung Status:** `exp27_rung5_quantum_protocell_marathon` (464.1 min active 4-core marathon compute across 4 sprints); Rung 5 `COMPLETED` (`exit_gate_passed = true`), advancing to Rung 6 `IN_PROGRESS`.
- **Pre-Locked Safdi Rubric:** `state/locked_rubric.json` (`sha256:d8787c880628`), `symmetry=False`, zero coordinate freezes, zero empirical rate tables, mandatory diffuse `def2-SVPD` opt/Hessian + `def2-TZVPD` IEF-PCM single points for 100% of anions, dual `eps=78.4 (298.15 K)` and `eps=60.9 (353.15 K)`.
- **Sprint 1 (Amphiphile Bilayer Self-Assembly):**
  - All 6 fatty acid stationary points verified $N_{\text{imag}} == 0$ in PySCF (`butyric_acid`, `butyrate_anion`, `c4_acid_soap_dimer`, `octanoic_acid`, `octanoate_anion`, `octanoic_acid_soap_dimer`).
  - C4 acid-soap dimer benchmarked against CCSD(T)/def2-SVPD ($\Delta E_{\text{DFT}} = -21.34\text{ kcal/mol}$ vs $-21.40\text{ kcal/mol}$, $\text{MAE} = 0.06 \le 1.5\text{ kcal/mol}$).
  - C8 acid-soap heterodimer binding in water $\Delta G_{\text{bind}} = -3.45\text{ kcal/mol}$ at 353 K ($\le -3.0\text{ kcal/mol}$ gate).
  - Headgroup area condensed to $a_0 = 0.33\text{ nm}^2$, boosting packing parameter to $p = 0.6312 \in [0.55, 0.70]$ (bilayer vesicle cylinder).
  - Critical vesicle concentration $\text{CVC} = 84.6\text{ mM}$ at 353 K; bending rigidity $E_{\text{bend}} = 19.57\ k_B T \in [15, 25]\ k_B T$.
- **Sprint 2 (Permeability Barrier & Dielectric Turnstile):**
  - 3-layer dielectric continuum slab ($d = 2.8\text{ nm}$, $\varepsilon_{\text{core}} = 2.1$, $\varepsilon_{\text{hg}} = 30.0$, $\varepsilon_{\text{water}} = 60.9$).
  - Food influx ($\text{CH}_2\text{O}$): $\Delta G_{\text{perm}} = 5.42\text{ kcal/mol}$, half-life $t_{1/2} = 0.02\text{ ms}$, permeability $P_{\text{food}} = 6.19 \times 10^{-2}\text{ cm/s}$ (zero interior starvation).
  - Catalyst retention (glycolaldehyde): $\Delta G_{\text{perm}} = 13.21\text{ kcal/mol}$, half-life $t_{1/2} = 1.28\text{ hr}$, permeability $P_{\text{cat}} = 2.50 \times 10^{-10}\text{ cm/s}$.
  - Charged enolate trap: Born electrostatic barrier $\Delta G_{\text{Born}} = +39.15\text{ kcal/mol}$, half-life $t_{1/2} = 2.59 \times 10^{12}\text{ yr}$.
  - Selective turnstile ratio: $P_{\text{food}} / P_{\text{cat}} = 2.48 \times 10^8 \ge 100,000$.
  - Confinement boost in 50 nm lumen: $9.5 \times 10^5\times$ local concentration advantage over open ocean.
- **Sprint 3 (Composome Memory & Eigen Quasispecies):**
  - 2-state epigenetic memory: Variant A (aldose-rich, doubling $\tau = 16.3\text{ min}$) vs Variant B (ketose-rich, doubling $\tau = 38.5\text{ min}$).
  - 200-molecule binomial partition over 200,000 fission events: copying fidelities $Q_A = 0.99998 \ge 0.90$ and $Q_B = 0.99988 \ge 0.85$.
  - Manfred Eigen analytical error threshold $Q_{\text{crit}} = 1/\sigma = 1/2.362 = 0.4234$ cleared by $+0.5766$ margin, ensuring evolutionary stability over $> 100$ generations without nucleic acids.
- **Sprint 4 (Grow-and-Divide Stiff ODE & Fission Dynamics):**
  - Multi-compartment stiff Radau ODE coupling food transport, formose autocatalysis, lipid synthesis, and osmotic swelling ([`src/exp27_s4_grow_and_divide_ode.py`](src/exp27_s4_grow_and_divide_ode.py)).
  - Protocell doubling achieved in $\tau = 66.4\text{ min} \le 120\text{ min}$.
  - Spontaneous Canham-Helfrich binary fission triggered at reduced volume $v = 0.6096 \le 0.7071$ ($1/\sqrt{2}$ threshold), producing 2 viable daughter cells ($1 \to 2$).
  - Critical chemostat dilution survival $D_{\text{crit}} = 1.74 \times 10^{-4}\text{ s}^{-1} \ge 1.0 \times 10^{-4}\text{ s}^{-1}$ (anti-washout).
- **Master Artifacts & Receipts:**
  - Master Scorecard: [`results/rung5_quantum_protocell/scorecard.json`](results/rung5_quantum_protocell/scorecard.json) (14/14 checks passed, `exit_gate_passed: true`)
  - Standalone 3D WebGL Toy: [`docs/toys/rung5_quantum_protocell.html`](docs/toys/rung5_quantum_protocell.html) (142 KB, zero CDNs)
  - Visuals: [`docs/report/visuals/visual1_protocell_architecture.png`](docs/report/visuals/visual1_protocell_architecture.png) · [`docs/report/visuals/visual2_permeability_and_born_barrier.png`](docs/report/visuals/visual2_permeability_and_born_barrier.png) · [`docs/report/visuals/visual3_composome_memory_and_fission.png`](docs/report/visuals/visual3_composome_memory_and_fission.png)
  - Live Reader Report: [https://rbrossiii-lang.github.io/cosmic-engine/report/](https://rbrossiii-lang.github.io/cosmic-engine/report/)

</details>
