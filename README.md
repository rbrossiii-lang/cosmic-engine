# Cosmic Engine 🌌🕳️

**An autonomous, compounding open-data cosmology & black-hole research lab.**

> 📱 **Mobile & iPad Study App:** Watch the full 6-stage video curriculum, check off lessons, save study notes, and follow live telescope discoveries at **[rbrossiii-lang.github.io/cosmic-engine](https://rbrossiii-lang.github.io/cosmic-engine/)** (tap *Share → Add to Home Screen* on iPhone/iPad).

We are using real, public telescope data — **DESI DR2** (3D map of tens of millions of galaxies), **Pantheon+**, **DES-Dovekie / DES-SN5YR**, & **Union3** (thousands of exploding stars), **Planck** (the Big Bang's afterglow), **Cosmic Chronometers** (32 direct galaxy-clock expansion measurements), and **LIGO/Virgo/KAGRA GWTC-2.1–5.0** (273 colliding binary black holes) — to investigate the biggest unsolved mystery in modern physics:

> **What is powering the accelerating expansion of the universe, how did quantum fluctuations in the first fraction of a second create stars, galaxies, and us, and what makes a cosmos capable of life? Is dark energy dying over time, a subtle measurement illusion, or part of a deeper origin law?**

---

## Why This Lab Exists
1. **Compounding Science:** Every run builds on the last — adding datasets, upgrading statistical rigor, inventing/testing new mathematical models, and ruthlessly trying to *disprove* our own best results (null tests, jackknife checks, cross-survey blind tests, synthetic null injections).
2. **Plain-English Learning:** Every technical milestone is translated into intuitive, high-school-physics-friendly explanations in [`CURRICULUM.md`](CURRICULUM.md), [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md), and [`LAB_LOG.md`](LAB_LOG.md).
3. **100% Reproducible:** Every number, chart, and claim comes from real public data and open Python code.

---

## Repository Map
- [`CURRICULUM.md`](CURRICULUM.md) — **100% free, video-first learning curriculum** from high-school physics to frontier cosmic origins & existential questions.
- [`ROADMAP.md`](ROADMAP.md) — Our compounding research plan (Horizon I: dark energy & black holes $\to$ Horizon II: inflation, BBN & counterfactual habitability ✅ $\to$ Horizon III: full-sky `CAMB` $C_\ell$ + GW standard sirens).
- [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) — Plain-English field guide to cosmic expansion, redshift, dark energy, calibration traps, Gaussian Processes, black holes, BBN, and cosmic habitability.
- [`LAB_LOG.md`](LAB_LOG.md) — Running lab notebook updated after every automated research cycle.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — **System Context Graph & Engine Map** tying all public datasets, native `src/` solvers, external engines (`PRyMordial`, `CAMB`, `Colossus`, `pynucastro`, `PySCF`/`ASE`), skills, and `exp01`–`exp08` together.
- [`AUTOMATION_PROMPT.md`](AUTOMATION_PROMPT.md) — The exact 2x/day autonomous orchestrator prompt.
- `scripts/fetch_data.sh` & `scripts/fetch_gwtc_catalogs.py` — Reproducibly download DESI DR2, Pantheon+, DES-Dovekie, Legacy DES-SN5YR, Union3, Cosmic Chronometers, RSD $f\sigma_8(z)$ growth (`data/growth_rsd/`), **Planck/ACT/SPT-3G/BICEP-Keck BK18 inflation chains (`data/inflation/`)**, and LIGO/Virgo/KAGRA GWTC catalogs.
- `src/` — **Unified cross-scale orchestrator (`physics_bridge.py`)**, **5-scale varying-constants bridge (`varying_constants.py`)** & **6-engine counterfactual habitability suite (`habitability.py`)**, core cosmological & early-CMB physics (`cosmology.py`), **primordial inflation ODE / Mukhanov-Sasaki / PGW reheating / 150-law symbolic discovery (`inflation.py`, `inflation_arena.py`)**, **63-net BBN (`bbn.py`)**, coupled CCBH solver (`ccbh.py`), Non-BH interacting dark-sector & extended gravity solver (`dark_sector.py`), `(logA, n_s, alpha_s)`-calibrated perturbation growth (`growth.py`), late-time symbolic discovery (`equation_discovery.py`), GWTC population engine (`gwtc_ccbh.py`), datasets (`datasets.py`), likelihoods (`likelihoods.py`), and Bayesian Evidence engine (`inference.py`).
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`–`exp09`: [`exp09_quantum_to_cosmos_bridge.py`](experiments/exp09_quantum_to_cosmos_bridge.py) launches Horizon III Phase 9!).
- `results/` — Machine-readable JSON scorecards, publication plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 8 — Horizon III Phase 9 Complete: The Quantum-to-Cosmos Fine-Structure Bridge)

We bridged **5 physical scales across 13.8 billion years** — **Quantum Chemistry (`PySCF X2C` + 1D DVR/Mathieu)** $\times$ **Optical Atomic Clocks** $\times$ **MICROSCOPE Gravity** $\times$ **Quasar Spectroscopy (`ESPRESSO/VLT`, `Keck`)** $\times$ **CMB Recombination (Peebles ODE + `CAMB`)** $\times$ **BBN Nuclear Physics (`PRyMordial`)** — with zero hardcoded sensitivity lookup tables.

### 1. Five-Scale Cross-Domain Discovery Table (`results/exp09_quantum_to_cosmos_bridge/`)

| Cross-Domain Bridge | Engines & Real Data Coupled | Key Quantitative Result | Scientific Verdict |
| :--- | :--- | :--- | :--- |
| **Ab Initio Clocks & Tunneling** | `PySCF B3LYP + X2C` (`dzp-dkh`), 1D DVR (`NH3`) & Mathieu (`CH3OH`) | Clock $Z$-ladder `Be -> Hg` (`q = +17 -> +19,682 cm^-1`, `Hg 5d->6s K = -1.616`); `NH3` $K_\mu = -4.100$, `CH3OH` $K_\mu(12.2\text{ GHz}) = +32.38$ | **Novel `X2C` finding:** `NH3` has $K_\alpha^{\rm rel} = -0.0931$ vs `CH3OH` `-0.0020` (**`47×` cleaner!**) |
| **Late-Time Rolling DE Pincer ($z=0\to 4$)** | `DESI2 + Planck + Pantheon+ + CC + Yb+ Clocks + ESPRESSO` (+ `MICROSCOPE`) | Optical clocks pin linear $|\zeta_\alpha| < 1.9\times 10^{-8}$ (`DS_Noon_Linear` `-0.19 lnZ`; `SR1`/`w0wa` `-10.4 lnZ`), while **`DS_Noon_Quadratic`** hits **`+5.40 lnZ` (`221:1`)** | Linear rolling-DE EM couplings crushed; **Damour–Polyakov quadratic attractor** survives clocks & WEP! |
| **CMB Hubble Bridge ($z = 1090$)** | Peebles 3-level ODE (`+0.06%` vs `CAMB`) + `Planck + DESI2 + Pantheon+ + SH0ES` | `Early_FreeAlphaMe` ($\delta\alpha = +4.46\%, \delta m_e = -4.38\%$) pulls $H_0 = 67.05 \to \mathbf{70.96 \pm 0.77}$ (**$\Delta\chi^2 = -25.72, \Delta\ln Z = +8.71$**) | **6,063:1** with SH0ES along zero-Silk-distortion ridge; **null (`-1.87 lnZ`) without SH0ES**! |
| **BBN `EMPRESS` & Li-7 Wall ($z = 10^9$)** | `PRyMordial` + physical $\Delta Q_{\rm EM}$, $\Delta B_d(R, S)$, & Gamow barriers | $\delta\alpha = -2.10\%$ hits `EMPRESS` $Y_p = 0.2375$ (at lower `D/H = 2.25e-5`); best viable Li-7 softens `10.8σ -> 9.56σ` | Neither pure-EM nor GUT breaks the $10.8\sigma$ Lithium wall without breaking `Cooke+18` `D/H` |

### 2. 5-Pronged Adversarial Red-Team Battery & Visual Atlas (`results/exp09_quantum_to_cosmos_bridge/`)
1. **D1 (`MICROSCOPE` WEP Kill-Switch):** Final $\eta(\mathrm{Ti,Pt}) = (-1.5 \pm 2.75)\times 10^{-15}$ caps linear $|\zeta_\alpha| < 2.50\times 10^{-6}$ (`< 0.88 ppm` quasar shift); `Yb+` clocks beat WEP above $1+w_0 > 7.35\times 10^{-6}$.
2. **D2 (Quasar "Australian Dipole" & LOQO Jackknife):** Legacy `Keck/HIRES` (`-5.70 ± 1.10 ppm`) vs `VLT/UVES` (`+2.08 ± 1.24 ppm`) has a **`4.69σ`** split erased by `±4 ppm` distortion marginalization (`-1.85 ± 2.95 ppm`); Modern Dedicated `ESPRESSO/UVES` (11 sightlines) is null at **`-0.29 ± 0.57 ppm`** (`χ² = 11.50/10`, max LOQO `1.63σ`).
3. **D3 (Oklo QCD–EM Blindness Pole):** Flambaum–Wiringa $(k_\alpha, k_q)$ creates a complete blindness pole at $S - R = +0.11$ (`4.08e-8` blows up to `> 1e-4`).
4. **D4 (`200` Synthetic Null-Universe Injections):** Clean $\Lambda$CDM nulls yield median $\Delta\ln Z = -0.12$, `FP(>2.5) = 1.5%`, real modern obs `+0.73` (`p = 0.125`) — whereas unmodeled `±3.5 ppm` legacy distortions explode false positives to **`69.0%`**!
5. **Plots:** [`fig1_quantum_chemistry_to_clocks_and_quasars.png`](results/exp09_quantum_to_cosmos_bridge/fig1_quantum_chemistry_to_clocks_and_quasars.png) · [`fig2_rolling_de_fine_structure_pincer.png`](results/exp09_quantum_to_cosmos_bridge/fig2_rolling_de_fine_structure_pincer.png) · [`fig3_cmb_varying_constants_hubble_bridge.png`](results/exp09_quantum_to_cosmos_bridge/fig3_cmb_varying_constants_hubble_bridge.png) · [`fig4_bbn_empress_and_lithium_pareto.png`](results/exp09_quantum_to_cosmos_bridge/fig4_bbn_empress_and_lithium_pareto.png) · [`fig5_red_team_wep_dipole_oklo_nulls.png`](results/exp09_quantum_to_cosmos_bridge/fig5_red_team_wep_dipole_oklo_nulls.png).

---

<details>
<summary><b>Cycle 7 Archive (Horizon II Finale — Phase 8: Weinberg Bound, 2,025-Universe (Λ, Q) Habitable Island, Self-Regulated Hoyle Stars & Relativistic X2C Water)</b></summary>

- **Weinberg Bound & AdS Big Crunch:** Flat-prior median `15.9× Λ0` places $\Lambda_0$ at the **6.23rd percentile** (`1%` MW collapse limit `114.1×`; AdS crunches `< 4.5 Gyr` below `-72.68×`); `CAMB+Tinker08` neutrino wall cuts MW collapse `4.6×` (`37.0% -> 8.0%` at `6.50 eV`).
- **2,025-Universe $(\Lambda, Q)$ Island & 3,000-Universe 6-Engine Cascade:** Island spans **`41.19%`** ($Q/Q_0 \in [0.208, 48.4]$ at $\Lambda_0$); hydrostatic `pynucastro` cores widen Hoyle C+O `1.5×` (`0.080 -> 0.120 MeV`); `PySCF X2C` reveals `-6.71%` O–H softening at `12× alpha_0`; **`1.47%` (`44/3,000`)** survive all 6 engines; Red-Team D3 2D $Q^3$ ridge reaches `90,375× Λ0` before Tegmark–Rees chaos shreds 1 AU orbits.

[`results/exp08_counterfactual_habitability/`](results/exp08_counterfactual_habitability/)

</details>


<details>
<summary><b>Cycle 6 Archive (Horizon II Phase 7: The First Three Minutes, 63-Reaction BBN, EMPRESS Split & 10.8σ Cosmic Lithium Wall)</b></summary>

We simulated the **First Three Minutes of the universe** ($t = 0.01\text{ s} \to 10^5\text{ s}$) with exact non-instantaneous neutrino decoupling and **63-reaction nuclear networks** (`PRyMordial`: **PRIMAT** vs. **NACRE II**), cross-checked all 12 key reactions against **JINA ReacLib (`pynucastro`)**, chained primordial Helium-4 directly into **exact `CAMB` Boltzmann CMB acoustics** ($r_d = 147.101\text{ Mpc}$, `-0.026%` match), and confronted real quasar deuterium (**Cooke+18** 7 DLAs, **Kislitsyn+24** 11 DLAs), primordial Helium (**Aver+21** vs. **EMPRESS+22**), **Sbordone+10** Lithium-7, **Planck 2018**, **DESI DR2**, and **SH0ES**:
- **SBBN vs. BSM:** Standard `Cooke+18 + Aver+21 + Planck18` decisively favors Standard BBN (`dlnZ = -1.65` vs `dNeff`, `-0.80` vs `xi_nu`); `EMPRESS+22 + Planck18` crushes `dNeff` (`-1.97`) and isolates electron-neutrino asymmetry `xi_nu = +0.0328` (`dlnZ = +2.37`).
- **Hubble-Tension Escape Hatch Crushed:** Joint `CAMB + BBN + Planck18 + DESI2 + SH0ES` stalls at `H0 = 70.10 km/s/Mpc` (`dNeff = +0.20`, `Δχ² = +10.42`).
- **Hydrogen-Life Cliff & 10.8σ Lithium Wall:** Lowering $Q = m_n - m_p$ (`1.293 -> 0.60 MeV` at fixed $G_F$) pushes Helium `24.7% -> 63.9%`; SBBN predicts `5.465e-10` $^7\mathrm{Li}/\mathrm{H}$ vs `Sbordone+10` `(1.58 ± 0.31)e-10` with only `±3.3%` 12-reaction nuclear RSS.

[`results/exp07_bbn_first_three_minutes/`](results/exp07_bbn_first_three_minutes/)

</details>


<details>
<summary><b>Cycle 5 Archive (Horizon II Phase 6: Cosmic Inflation, 150 Symbolic Potentials & Cross-Horizon Synthesis)</b></summary>

- **9 Public CMB/BK18/DESI Archives + Exact Mukhanov-Sasaki (`1.15e-5` match):** Every pure CMB archive keeps Starobinsky $R^2$ competitive ($\Delta\ln Z \le +0.04$), while rigid $\Lambda\text{CDM} + \text{DESI DR2}$ favors 0-parameter symbolic **`SYM0_Arctan2`: $V(\phi)\propto \arctan(\phi)^2$** ($\Delta\ln Z = +3.02$, `p = 0.010` global LEE across 200 nulls).
- **Cross-Horizon Unification:** Replacing $\Lambda$ with Cycle 4's **`SR_Best_1p`** wins **$\Delta\ln Z = +4.43$ (`84:1`)** on 5 probes (`+3.42` PP, `+6.08` Union3) and **rescues Starobinsky $R^2$ (`1.51σ -> 0.49σ`)**; `DS_Noon_Thawing` hits `+2.97 lnZ` at `S8 = 0.779`.

[`results/exp06_inflation_quantum_to_cosmos/`](results/exp06_inflation_quantum_to_cosmos/)

</details>

<details>
<summary><b>Horizon I Archive — Cycle 4 Scoreboard (Phase 5: 341 Symbolic Equations, Non-BH Dark Sector & 7th-Probe RSD Growth)</b></summary>

We unified **7 independent cosmological probes** (`exp05`) — adding **24 RSD $f\sigma_8(z)$ structure-growth measurements** alongside **341 autonomous symbolic expansion laws** and **conserved-baryon DM$\to$DE transfer (`0.0σ` LIGO BBH violation)**:
- **`SR_Best_1p` (`((p0 / x))^x`):** Top cross-survey symbolic law (`mean ΔAIC = -8.47`), predicting all 13 unseen DESI DR2 BAO points blindly from `Pantheon+` at **$\chi^2 = 10.62$** (vs $\Lambda$CDM $37.85$ and $w_0 w_a$CDM $26.04$).
- **`DS_Noon_Thawing`:** Beats $\Lambda$CDM across all 3 SN surveys ($\Delta\ln Z = +1.52$ PP, $+2.23$ Dovekie, $+2.59$ Union3; $+1.48$ with RSD growth at $S_8 = 0.763$). `PEDE` ruled out at $-33.17$.
- **6 $\Lambda$CDM Look-Elsewhere Nulls ($\times 100$ laws):** Noise max $+1.13$ AIC vs real Union3 $+11.46$ AIC ($p = 0/6$). However, freeing Cycle 2's low-$z$ SN offset ($\Delta m = +0.0348\text{ mag}$) erases `SR_Best_0p` on DES-Dovekie (`+1.75` vs $\Lambda$CDM+step).

[`results/exp05_equation_discovery_and_dark_sector/`](results/exp05_equation_discovery_and_dark_sector/)

</details>

*Earlier Cycles:* [Cycle 3 CCBH vs 259 LIGO BBHs](results/exp04_ccbh_and_gwtc_multimessenger/) · [Cycle 2 Calibration & GP Audit](results/exp03_calibration_audit_and_modelfree/) · [Cycle 1 Multi-Probe](results/exp02_multiprobe_arena/)

