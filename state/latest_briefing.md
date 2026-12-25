**Subway Map:** `✅ Rung 1: Quarks -> Atoms` → `✅ Rung 2: Atoms -> Water & Food` → `✅ Rung 3: Quantum Hill Referee` → `📍 Rung 4: Self-Copying Loop (YOU ARE HERE)` → `🔒 Rung 5: Bubble Wall + Memory` → `🔒 Rung 6: Smaller & Tougher`
**Scoreboard:** First three rungs complete. Rung 4 is active with 13 stable valleys and 2 strict round-trip paths verified.

### 1. The Big Goal
Starting strictly from quarks, protons, neutrons, and electrons, we are proving the smallest chemical machine in water that copies itself (1 → 2) faster than it turns into tar.

### 2. What We Did Today & Why
Every molecule needs a stable valley and every reaction hill needs a round-trip downhill check before racing the copying loop. On Rung 4, we verified 4 new valleys, completed 2 strict round-trip paths, and closed 3 bugs.

### 3. What We Found
- **Cyanide resists plain water:** Breakdown takes 10.4 billion years at room temperature, or 4.48 million years when warm.
- **Bare pairing is slower:** Joining formaldehyde and cyanide stalls without helper molecules.
- **Warm water frees food:** Fixing a temperature bug revealed 0.63% free formaldehyde at 80 °C, more than twice the old estimate.
- **Roomy electron clouds matter:** Negative-ion checks caught a tight-grid error and an acidity sign bug.

See the illustrated brief at [Safari Report](https://rbrossiii-lang.github.io/cosmic-engine/report/) ([local copy](docs/report/index.html)).

### 4. What's Next & Why
Rung 4 stays open until 8 round-trip hills pass. Next, we upgrade 5 pre-seeded hills—including the tar branch and sugar split—to test whether copying beats tar.

<details>
<summary><b>Technical Receipts & Code Links (Optional Peek Under the Hood)</b></summary>

- **Run & Status:** `exp22_rung4_self_copying_loop_marathon` (`2026-12-25`, Active Rung 4, `PARTIAL_PROGRESS_IN_PROGRESS`, `exit_gate_passed = false`).
- **Safdi Blind Audit Verdict:** `PASS_WITH_WARNINGS` ([`sprint4_safdi_blind_auditor.json`](results/rung4_self_copying_loop/expert_board/sprint4_safdi_blind_auditor.json)).

| Item | Status / Value | Verification Detail |
| :--- | :--- | :--- |
| Rungs 1–3 | Complete | 6 life atoms (`20/20` blind spins), 9 food molecules (`32/32` valleys), 17 IRC hills |
| Rung 4 Valleys | **13 unique (`≥ 10` gate cleared)** | 4 new in `exp22`: `HOCH2CN`, `glycolaldehyde`, `glycolaldehyde_enolate_SVPD`, `glycolaldehyde_enediol` (`N_imag = 0`) |
| `TS_R08_w1` (`HCN + 2 H2O -> HN=CHOH + H2O`) | **IRC verified (`closure = 0.0`)** | `ν‡ = −1274.45 cm⁻¹`; `55.5 M`, Eckart `11.1×`: `t½ = 1.04e+10 yr` (`298 K`) / `4.48e+06 yr` (`353 K`, `ε = 60.9`); `BSSE +14.54 kcal/mol` disclosed |
| `TS_R11_strecker_uncat` (`CH2O + HCN -> HOCH2CN`) | **IRC verified (`closure = 0.0`)** | `ν‡ = −454.55 cm⁻¹`; `0.1 M`, Eckart `1.23×`: `τ = 7.05e+15 yr` (`298 K`) / `9.26e+10 yr` (`353 K`, `ε = 60.9`); `CCSD(T)/DZ T1 = 0.0246` |
| `CH2O` Hydration Mask (`TS8` anchor) | **`0.0929%` (`298 K`) → `0.6265%` (`353 K`)** | `BUG-S3-01` closed: `2.28×` vs frozen `0.2751%` (`6.74×` vs `298 K`); `TS8` unimolecular `t½ = 0.14565 s` (`298 K`) vs bare `TS4 = 1.10e+05 yr` |
| Negative-Ion Diffuse Basis | **`−30.40` / `−5.66 kcal/mol`** | `glycolaldehyde_enolate`: `SVPD − SVP = −30.398`, `TZVPD − TZVP = −5.659`; `OH⁻` reaction ladder: `SVP −23.55`, `TZVP −5.66`, `SVPD −0.11`, `aug-cc-pVDZ −0.22` vs `TZVPD` |
| Pre-Seeded Next Hills | **5 ready (2 converged `HF/3-21G`)** | `TS_Cannizzaro_OH`, `TS_R08_taut_w1`, `TS_F1_enol_w1` (step-12 DFT), `TS_F5_retro_aldol_C4_to_2C2` (erythrose C3-alkoxide), `TS_F2_aldol_enolate_CH2O` |

- **Bugs Closed:**
  - `BUG-S3-01`: `353.15 K` free `CH2O` recomputed from Rung 3 `dG_rxn(353 K) = −3.5556 kcal/mol` (`0.6265%`, `2.28×` fix over frozen `0.2751%`).
  - `BUG-S3-02`: `BSSE` disclosure (`+14.5358 kcal/mol` SVP→TZVP separated barrier jump on `TS_R08_w1`), zero raw energy edits.
  - `BUG-S4-01`: Bare-water glycolaldehyde `pKa` sign error fixed from `6.13` to `9.62` (matches `dG_box(pH 7) = +3.57`, `pH 10 = −0.52 kcal/mol`; omits explicit `OH⁻(H2O)₃` shell vs NIST `13–16`).
- **Open Audit Warnings (`WARN-S4-01..04`):** `WARN-S4-01` (`src/rung4_replication_kinetics.py` must glob `exp22_*.json`), `WARN-S4-02` (`TS_R08_w1` PC `HN=CHOH` conformer `+0.5584 kcal/mol` offset), `WARN-S4-03` (`TS_R11` `irc_minus` hit `max_steps` benignly; BFGS converged cleanly to gauche `HOCH2CN`), `WARN-S4-04` (minor rounding/metadata drift).
- **Files & Visuals:**
  - Scorecard: [`results/rung4_self_copying_loop/scorecard.json`](results/rung4_self_copying_loop/scorecard.json)
  - `exp22` Valleys: [`results/rung4_self_copying_loop/exp22_s1_formose_valleys.json`](results/rung4_self_copying_loop/exp22_s1_formose_valleys.json)
  - `exp22` IRC: [`results/rung4_self_copying_loop/exp22_s1_irc_r11_r08.json`](results/rung4_self_copying_loop/exp22_s1_irc_r11_r08.json)
  - Full-Width Reader Report: [`docs/report/index.html`](docs/report/index.html) (`https://rbrossiii-lang.github.io/cosmic-engine/report/`)
  - Interactive 3D Lab: [`docs/toys/rung4_self_copying_loop.html`](docs/toys/rung4_self_copying_loop.html)
  - Visuals: `results/rung4_self_copying_loop/visuals/01_project_roadmap.png`, `02_irc_reaction_clocks.png`, `03_food_mask_and_basis_checks.png`, `04_loop_vs_tar_editorial.png` (conceptual schematic).

</details>
