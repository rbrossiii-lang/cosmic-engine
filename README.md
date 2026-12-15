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
- `src/` — **Unified cross-scale orchestrator (`physics_bridge.py`)** & **6-engine counterfactual habitability suite (`habitability.py`)**, core cosmological & early-CMB physics (`cosmology.py`), **primordial inflation ODE / Mukhanov-Sasaki / PGW reheating / 150-law symbolic discovery (`inflation.py`, `inflation_arena.py`)**, **63-net BBN (`bbn.py`)**, coupled CCBH solver (`ccbh.py`), Non-BH interacting dark-sector & extended gravity solver (`dark_sector.py`), `(logA, n_s, alpha_s)`-calibrated perturbation growth (`growth.py`), late-time symbolic discovery (`equation_discovery.py`), GWTC population engine (`gwtc_ccbh.py`), datasets (`datasets.py`), likelihoods (`likelihoods.py`), and Bayesian Evidence engine (`inference.py`).
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`–`exp08`: [`exp08_counterfactual_habitability.py`](experiments/exp08_counterfactual_habitability.py) completes Horizon II Phase 8!).
- `results/` — Machine-readable JSON scorecards, publication plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 7 — Horizon II Finale, Phase 8 Complete: Counterfactual Universes & Cosmic Habitability)

We unified **all 6 physics engines** in `cosmic-engine` (`src/inflation.py`, `external/PRyMordial` 63-net BBN, `CAMB`, `Colossus`, `pynucastro`, and `PySCF`+`ASE` relativistic Dirac-Coulomb `X2C`) alongside our Cycles 4–6 empirical dark-energy & inflation winners to map **why our Universe supports galaxies, stars, carbon, liquid water, and observers**.

### 1. Multi-Scale Counterfactual Habitability Summary (`results/exp08_counterfactual_habitability/`)

| Physical Gate / Counterfactual Sweep | Engine(s) Coupled | Key Quantitative Result | Where Our Universe ($\Lambda_0, Q_0, \alpha_0, \ldots$) Sits |
| :--- | :--- | :--- | :--- |
| **Weinberg (1987) Bound ($\Lambda > 0$)** | Exact fixed-density growth + `Colossus`/`CAMB` (`0.704%` max diff) | Median `15.9× Λ0` (`68%`: `[2.9, 57.2]`, `95% < 152.0`); 1% MW limit **`114.1×`** | **6.23rd percentile** (Sheth-Tormen `4.87%`) — no 120-digit fine-tuning! |
| **AdS Big Crunch ($\Lambda < 0$)** | Exact Friedmann turnaround & crunch integration | $t_{\rm crunch} < 9.2\text{ Gyr}$ below **`-16.30× Λ0`**; `< 4.5 Gyr` below **`-72.68×`** (`3.67 Gyr` at `-100×`) | Safe eternal expansion zone (`+1.0×`) |
| **DE Future Eschatology ($a = 0.1 \to 100$)** | Cycles 4–6 telescope winners + Press-Schechter halo growth | `Planck18 +31.3%`, `SR_Best_1p +35.4%`, `w0waCDM +116.3%` (`98%` re-growth), `BigRip +23.1%` (`~57 Gyr`) | `SR_Best_1p` avoids Big Freeze/Rip with a gentle `24%` floor |
| **Neutrino Galaxy-Suppression Wall** | Exact `CAMB` $P(k) \to$ `Colossus Tinker08` (fixed physical $\Lambda$) | Raising $\Sigma m_\nu$ `0.059 -> 6.50 eV` cuts $\sigma_{\rm MW}$ `2.248 -> 0.934` & `Tinker08` collapse `37.0% -> 8.0%` | Cycle 3 `DESI+Planck` (`< 0.086 eV`) clears the wall (`37.0%`) |
| **2D $(\Lambda, Q_{\rm prim})$ Habitable Island** | `45 × 45 = 2,025` universes + Tegmark-Rees disruption + $T_{\rm vir}$ | Island covers **`41.19%`** of log-plane; at $\Lambda_0$, $Q/Q_0 \in [0.208, 48.4]$ (`233×` dynamic range) | Deep inside the island (above freeze-out, $48\times$ below chaos) |
| **Stellar Hoyle Forging & Gamow $\alpha$** | `pynucastro` JINA ReacLib `He4 -> C12 -> O16 -> Ne20` | Hydrostatic self-regulation widens C+O window `1.5×` (`0.080 -> 0.120 MeV`); Gamow requires $\alpha/\alpha_0 \in [0.758, 1.741]$ | $\Delta E = 0, \alpha/\alpha_0 = 1$: simultaneous C+O peak (`0.736 C / 0.259 O`) |
| **Relativistic Quantum Chemistry** | `PySCF B3LYP/cc-pvdz` + Dirac-Coulomb `X2C` | Equilibrium `H2O`: `r=0.9675 A`, $D_0 = 9.512\text{ eV}$ (`9.51` exp), $\mu = 1.92\text{ D}$; `X2C` softens O–H `-0.11%` (`-6.71%` at `12×`); Fe $1s$ collapses at `5.27×` | Polar water solvent well clear of $Z_{\rm Fe}\alpha = 1$ relativistic collapse |
| **Joint 6-Engine Survival Cascade** | **3,000 counterfactual universes** across all 6 axes | Cosmo `46.43%` $\to$ +BBN `42.10%` $\to$ +Stellar `1.47%` $\to$ +Chemistry **`1.47%` (`44/3000`)** | Rare multi-physics oasis (`1.47%` of explored prior volume) |

### 2. 4-Pronged Adversarial Red-Team Skeptic Battery & Visual Atlas (`results/exp08_counterfactual_habitability/`)
1. **D1 (Multiverse Measure & Galaxy Mass):** Changing from a Flat $\Lambda$ prior (`med 15.96×`, `6.41%` at $10^{12} M_\odot$) to a Scale-Invariant `Log_Lambda` prior flips median to `0.04×` (`obs pct 82.44%`), while Barnes+18 cosmic SFR weighting pulls flat-prior median down to `7.54×` (`obs pct 11.86%`).
2. **D2 (Stellar Population Diversity):** Varying He-core density (`10^3 -> 10^5 g cm^-3`) shifts the Hoyle window from `[-0.072, +0.024] MeV` to `[0.000, +0.144] MeV`, showing multi-mass stellar populations partially buffer nuclear shifts.
3. **D3 (2D $Q^3$ Compensation Ridge Defeated):** Co-varying $\rho_\Lambda \propto Q^3$ keeps Milky-Way collapse at `~60%` out to **`90,375× Λ0`** (`792×` past Weinberg's 1D limit!) — until Tegmark-Rees stellar flybys scatter 1 AU planets at $Q > 48.4\times Q_0$.
4. **D4 (Cross-Engine Convergence):** Direct `CAMB` vs. our growth solver agrees within **`0.704%`** max relative error across $f_\Lambda \in [0.01, 100]$, and `PySCF B3LYP/cc-pvdz` matches experimental water dissociation (`9.512 eV` vs `9.51 eV`).
5. **Plots:** [`fig1_weinberg_anthropic_and_eschatology.png`](results/exp08_counterfactual_habitability/fig1_weinberg_anthropic_and_eschatology.png) · [`fig2_habitable_island_lambda_Q.png`](results/exp08_counterfactual_habitability/fig2_habitable_island_lambda_Q.png) · [`fig3_stellar_hoyle_forging_redteam.png`](results/exp08_counterfactual_habitability/fig3_stellar_hoyle_forging_redteam.png) · [`fig4_relativistic_chemistry_alpha_sweep.png`](results/exp08_counterfactual_habitability/fig4_relativistic_chemistry_alpha_sweep.png) · [`fig5_joint_6engine_habitability_and_redteam.png`](results/exp08_counterfactual_habitability/fig5_joint_6engine_habitability_and_redteam.png).

---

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

