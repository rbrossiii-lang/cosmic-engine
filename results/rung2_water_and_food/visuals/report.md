# Daily Progress Report — Step 2 Completed (Raw Molecules in Water)

## The Big Goal
We are using physics simulations — without borrowing rules from biology textbooks — to find the smallest set of chemicals in liquid water that can build copies of itself, hold together inside a boundary, and pass down simple memory.

---

![We finished verifying raw molecules; next we measure how fast they react](01_project_roadmap.png)
*Sources: `state/protocell_state.json` and `MISSION_SPINE.md`.*

## What We Did Today & Why
Before we can simulate chemical reactions (or ask whether molecules copy themselves), we have to verify that our simulator predicts the actual 3D shapes, stability, and electrical behavior of the starting ingredients on its own.

We ran three checks on nine basic prebiotic molecules (`H₂`, `H₂O`, `CO`, `CO₂`, `NH₃`, `HCN`, `H₂S`, `CH₂O`, `HCOOH`) plus two alternate forms (`HNC`, `cis-HCOOH`):
1. **Blind shape recovery:** Deliberately bent, twisted, or stretched each molecule away from its real shape, then let physics forces settle it to confirm it returned to the true laboratory geometry without stored answers.
2. **Water vs. air comparison:** Placed the same molecules into simulated liquid water to see which ones stay dissolved and active versus which gases resist dissolving.
3. **Reaction energy survey:** Mapped 12 balanced chemical reactions between these ingredients to identify which ones run downhill on their own, which ones lead to dead ends, and which bottlenecks must be timed next.

---

![All 9 building-block molecules recovered their lab shapes from scrambled starts](02_simulator_accuracy_vs_lab.png)
*Sources: `results/rung2_water_and_food/sprint1_quantum_chemist.json` (B3LYP/def2-TZVP, blind vs. NIST CCCBDB reference values).*

## Summary of Verified Results

| Check | Measured result | Pre-set limit | Why it matters |
| :--- | :--- | :--- | :--- |
| Blind starting distortion | ≥ 0.35 Å (gas) · 15/15 random seeds agreed | ≥ 0.30 Å | Confirms the solver was not handed textbook shapes |
| Bond length accuracy | 0.0037 Å average error | ≤ 0.025 Å | 6.8× tighter than required |
| Bond angle accuracy | 0.38° average error | ≤ 3.0° | 7.9× tighter than required |
| Electric polarity accuracy | 0.080 D average error | ≤ 0.25 D | 3.1× tighter than required |
| Independent quantum cross-check | 0.092 eV (`CBS(DZ,TZ)`) | ≤ 0.25 eV | Agrees with a higher-accuracy wavefunction method |
| Stability (no imaginary wobble) | 32/32 geometries passed | 0 imaginary modes | Every starting molecule is a real stable valley |
| Balanced reactions checked | 22/22 atom & charge balanced (12 energy-mapped) | 100% conserved | Prevents impossible "free atom" errors |

*Note on the sanity check:* `H₂S` was included beside `H₂O` because the two have nearly identical formulas yet very different geometry and polarity (`92.6°` vs. `105.2°`, `1.11 D` vs. `2.06 D`). Recovering both accurately checks that the simulator captures real quantum bonding rather than applying rough geometric averages.

---

![Liquid water strongly stabilizes polar ingredients while isolating plain gases](04_water_solvation.png)
*Sources: `results/rung2_water_and_food/sprint1_water_solvation.json` (IEF-PCM, ddCOSMO, and SMD continuum models at 25 °C).*

![Without reaction barriers, carbon drains into methane and cyanide breaks down](03_reaction_energy_map.png)
*Sources: `results/rung2_water_and_food/sprint1_food_network_thermo.json` (B3LYP/def2-TZVP IEF-PCM; PBE0 and MP2 sensitivity checks flagged with `*`).*

## What We Learned & Caveats
- **Polar ingredients thrive in water; plain gases resist dissolving.** Water amplifies the internal electric pull of `H₂O`, `HCN`, `NH₃`, and `CH₂O` by 16% to 29%, stabilizing them by −5.4 kcal/mol on average versus −0.85 kcal/mol for `H₂`, `CO`, and `CO₂`.
- **Energy direction alone does not explain life.** Methane sits at the bottom of the energy landscape (−21.2 kcal/mol at 0.1 M), and cyanide breaks down into formamide and formic acid. Sustained self-copying only works if useful reactions cross lower energy barriers than dead-end sinks.
- **Open items from our independent audit:** Explicit 1–2 water bridge clusters, a higher-distortion re-check of formic acid in water (one solver started at 0.22 Å RMS instead of ≥ 0.30 Å), pH 7 charged ions (`HCOO⁻`, `HCO₃⁻`, `NH₄⁺`, `HS⁻`), and higher-accuracy checks on the three borderline reactions (`R02`, `R04`, `R10`) are queued at the start of Step 3.

## What's Next & Why
**Step 3 — Reaction speed (next active milestone).** Right now we know the starting energy and ending energy of each reaction, but not the height of the energy barrier in between. Step 3 locates those exact barrier peaks (including quantum proton tunneling) and converts them into real clock times in warm water — seconds versus centuries — starting with the four highest-priority bottlenecks labeled in the reaction chart above.
