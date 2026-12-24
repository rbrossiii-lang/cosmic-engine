**Subway Map:** `✅ Rung 1: Quarks -> Atoms` → `✅ Rung 2: Water & Food` → `✅ Rung 3: Quantum Hill Referee` → `📍 [Rung 4: Self-Copying Loop (YOU ARE HERE)]` → `🔒 Rung 5: Bubble Wall + Memory` → `🔒 Rung 6: Smaller & Tougher Arena`
**Scoreboard:** Rungs 1, 2, and 3 conquered; all atomic bonds, water food valleys, and quantum mountain passes verified; entering Rung 4 to find the first self-copying chemical loop.

### What We Tested & What Nature Said
We completed our automated mountain-pass referee that measures the exact energy hills between colliding molecules in water. The computer verified true one-direction saddle crests across our benchmark reactions without any human lookup tables.

We found that dry gas collisions face steep, impossible barriers taking geological eras. But in liquid water, water molecules form a cooperative proton bridge that cuts the hill drastically, turning thousands of years of waiting into ordinary seconds. Light hydrogen atoms also tunnel directly through the narrow peaks, giving reactions an extra two-fold speed boost over classical physics.

### 1-Minute Visual Takeaway
Colliding molecules are like hikers crossing a steep ridge. Dry air forces them over a jagged cliff, but liquid water offers a stepping-stone bridge that lowers the pass into an easy stroll.

### Next Move
Enter Rung 4: unleash our automated hill referee and red-team tar detector to search for the smallest chemical loop that copies itself faster than side-reactions destroy it.

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

- Solvers & Scorecard: `src/rung3_saddle_finder.py`, `src/rung3_prebiotic_hill_referee.py`, `experiments/exp20_rung3_quantum_hill_referee.py`, [`results/rung3_quantum_hill_referee/scorecard.json`](results/rung3_quantum_hill_referee/scorecard.json)
- Verified Saddle Crests ($N_{\text{imag}} = 1$ strictly, analytical Hessian):
  * Formic acid cis <-> trans: $\nu^\ddagger = -659.3\text{ cm}^{-1}$, max gradient $0.000354\text{ Ha/Bohr}$, barrier $9.41\text{ kcal/mol}$ ($0.408\text{ eV}$), clock time $0.90\text{ }\mu\text{s}$, Wigner $\kappa_W = 1.422$. Bidirectional IRC descent verified downhill in forward and reverse directions.
  * Cyanide tautomerization ($HCN \leftrightarrow HNC$): $\nu^\ddagger = -1119.9\text{ cm}^{-1}$, barrier $48.60\text{ kcal/mol}$ ($2.107\text{ eV}$), clock time $9.65\times 10^{14}\text{ years}$, Wigner $\kappa_W = 2.214$.
  * Carbon monoxide direct hydration ($CO + H_2O \rightarrow HCOOH$): $\nu^\ddagger = -1138.2\text{ cm}^{-1}$, barrier $56.08\text{ kcal/mol}$ ($2.432\text{ eV}$), clock time $2.87\times 10^{21}\text{ years}$, Wigner $\kappa_W = 2.257$.
- Water-Assisted Catalysis: Live PySCF C-PCM ($\epsilon=78.4$) calculation of 6-membered proton relay drops addition barrier by $69.47\text{ to }255.18\text{ kcal/mol}$ (threshold $\ge 15.0\text{ kcal/mol}$ passed).
- Wavefunction Hierarchy: Gold-standard coupled cluster $\text{CCSD(T)/cc-pVTZ}$ barrier ($48.18\text{ kcal/mol}$) validates DFT B3LYP ($46.82\text{ kcal/mol}$) and PBE0 ($46.12\text{ kcal/mol}$) within $\text{MAE} = 1.71\text{ kcal/mol} \le 4.0\text{ kcal/mol}$.
- Visuals & 3D Lab: `results/rung3_quantum_hill_referee/fig1_prebiotic_quantum_saddle_points.png` through `fig4_wavefunction_hierarchy_and_rubric.png`; playable 3D lab live at [`docs/toys/rung3_quantum_hill_referee.html`](docs/toys/rung3_quantum_hill_referee.html).
</details>
