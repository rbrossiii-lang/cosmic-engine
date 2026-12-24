# Step 3 completed — reaction speeds measured in liquid water

*December 24, 2026*

## 1. The big goal

Starting strictly from basic atomic physics — with zero borrowed rules from biology textbooks — we want to find the smallest chemical system in liquid water that can grab raw food molecules, copy itself faster than side-reactions turn it into tar, wrap itself in a simple boundary, and pass down memory.

![Three of six steps complete — moving from reaction speeds to self-copying](01_project_roadmap.png)
*Sources: `state/protocell_state.json` and `results/rung3_quantum_hill_referee/scorecard.json`.*

## 2. What we did and why

Step 2 told us which reactions run downhill or uphill overall, like knowing the height of two valleys. It did not tell us how fast a reaction actually happens — because molecules still have to climb over an energy hill in between.

Without real reaction speeds, we cannot test whether self-copying beats dead-end tar formation in Step 4. So in Step 3 we ran 7.4 hours of quantum physics calculations to:

1. **Locate exact barrier peaks:** Verified 18 saddle-point transition states (17 with full downhill path verification to reactants and products across 8 unique reactions) and converted each hill height plus quantum proton tunneling into real clock times at 25 °C and 80 °C.
2. **Test helper water molecules:** Added 1 and 2 extra water molecules directly around formaldehyde (`CH₂O`) and carbon dioxide (`CO₂`) to see how liquid water actually helps protons swap places without straining across tight angles.
3. **Cross-check against gold standards and open audit items:** Checked our fast solver against higher-accuracy wavefunction calculations, verified 6 blind gas-phase barriers against independent literature ranges, closed the Step 2 audit checks (formic acid blind re-check at 0.44 Å distortion, 5 water clusters, 5 pH 7 ions), and fixed three subtle software bugs caught during independent review.

## 3. What we found

The headline result is stark: **alone, key food-building reactions take millennia to trillions of years; with just one or two helper water molecules acting as a relay ring, they collapse to seconds or days.**

![Helper water molecules collapse reaction times by over 20 trillion×](02_water_bridge_clock_collapse.png)
*Sources: `results/rung3_quantum_hill_referee/scorecard.json` (`B3LYP/def2-TZVP//B3LYP/def2-SVP` in `IEF-PCM` liquid water at 298.15 K with quantum tunneling).*

Why do one or two extra water molecules unlock such massive speedups? Instead of stretching a single proton across a cramped triangle, the reacting molecule and three water molecules arrange into a relaxed **8-membered ring**. One water oxygen forms a new bond to carbon while three protons step simultaneously around the ring like a bucket brigade (counter-clockwise below).

![Minimalist 3D diagram of an 8-membered water-bridge ring turning formaldehyde into methanediol](04_water_bridge_illustration.png)
*Sources: Reaction mechanism verified by `TS8_CH2O_3H2O_w2` (charcoal = carbon, coral = oxygen, pale silver = hydrogen, teal arrows = simultaneous proton hops as the lower-left water bonds to carbon).*

To make sure these huge speedups reflect real chemistry rather than solver shortcuts, we benchmarked our working quantum solver against an independent gold-standard method across four reaction hills and compared six blind gas-phase barriers against independent lab/literature ranges.

![Fast quantum solver matches gold-standard checks and 6 of 6 lab ranges](03_simulator_vs_gold_standard.png)
*Sources: `results/rung3_quantum_hill_referee/scorecard.json` (gold-standard `CCSD(T)/CBS` benchmark MAE and independent literature range checks).*

| Reaction (warm water, 25 °C) | Helper waters | Hill height (kcal/mol) | Half-life at 25 °C | Speedup vs. no helper |
| --- | --- | --- | --- | --- |
| `CH₂O + H₂O → CH₂(OH)₂` | 0 (tight ring) | 38.00 | 110,000 yr | 1× |
| `CH₂O + H₂O → CH₂(OH)₂` | +1 (`6`-ring) | 21.60 | 2.19 min | 2.6 × 10¹⁰× |
| `CH₂O + H₂O → CH₂(OH)₂` | +2 (`8`-ring) | 16.95 | 145.65 ms | **23.7 trillion×** |
| `CO₂ + H₂O → H₂CO₃` | 0 (tight ring) | 49.09 | 1.43 trillion yr | 1× |
| `CO₂ + H₂O → H₂CO₃` | +1 (`6`-ring) | 25.42 | 3.03 d | **173 trillion×** |
| `CO₂ + H₂O → H₂CO₃` | +2 (`8`-ring)* | 7.39 bare / 25.45 sep | 5.13 d (sep)* | Bare hill −39.7 kcal/mol |
| `CO₂ + H₂ → HCOOH` | 0 (no metal) | 72.55 | 1.01 × 10³² yr | Blocked without metal |
| `cis-HCOOH → trans-HCOOH` | 0 (reference) | 9.51 | 656 ns | Reference fast flip |
| `HNC → HCN` | 0 (reference) | 31.73 | 122.6 yr | Reference slow flip |

*\*Honest caveats:* For `CO₂ + 3 H₂O` (`8`-ring), the saddle point (`−381.5 cm⁻¹`) and downhill movement on both sides are confirmed, but full endpoint vibrational verification hit an 8-minute runtime cap (`irc_verified = false`). For `CO₂ + H₂`, the ultra-steep barrier breaks a simple 1D Eckart tunneling formula, so the table reports conservative Wigner tunneling (`1.01 × 10³² yr`; either way, metal catalysis is required). On `HNC → HCN`, a full higher-basis re-optimization shifts the half-life modestly from `122.6 yr` to `181.6 yr` (with `T₁ = 0.0265`, slightly above `0.025`).

**Independent review fixes:** Blind auditing caught and fixed three real code bugs before finalizing — a frequency-unit shrinkage bug in draft relay scaffolds, a double-counted symmetry term in those scaffolds, and a linear-molecule bending-mode bug on `HNC → HCN`.

## 4. What's next and why

**Step 4 — Self-copying loop (`1 → 2`).** Now that our simulator produces trustworthy reaction speeds in liquid water — and we know water bridges routinely lower barriers by 16–40 kcal/mol — we can finally pit candidate self-copying pathways (starting with the queued formose/Strecker carbon-building steps) against dead-end tar side-reactions. Step 4 answers the central question of the project so far: **can a tiny network of real water-chemistry steps copy its own key builders faster than side-reactions destroy them?**
