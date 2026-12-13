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
- [`ROADMAP.md`](ROADMAP.md) — Our compounding 8-phase research plan (Horizon I: dark energy & black holes $\to$ Horizon II: cosmic inflation, nucleosynthesis & habitable counterfactual universes).
- [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) — Plain-English field guide to cosmic expansion, redshift, dark energy, calibration traps, Gaussian Processes, and black holes.
- [`LAB_LOG.md`](LAB_LOG.md) — Running lab notebook updated after every automated research cycle.
- [`AUTOMATION_PROMPT.md`](AUTOMATION_PROMPT.md) — The exact 2x/day autonomous orchestrator prompt.
- `scripts/fetch_data.sh` & `scripts/fetch_gwtc_catalogs.py` & `scripts/fetch_bbn_data.py` — Reproducibly stage DESI DR2, Pantheon+, DES-Dovekie, Legacy DES-SN5YR, Union3, Cosmic Chronometers, RSD $f\sigma_8(z)$ (`data/growth_rsd/`), **Planck/ACT/SPT-3G/BK18 inflation chains (`data/inflation/`)**, **PRyMordial/LINX PRIMAT+NACRE-II 63-reaction nuclear tables + 12 QSO D/H + LBT26/PDG26/EMPRESS26 (`data/bbn/`)**, and LIGO/Virgo/KAGRA GWTC catalogs.
- `src/` — Compiled C99 BBN microphysics kernel (`_bbn_kernel.c` + `bbn.py`, `bbn_arena.py`), zero-dep publication SVG$\to$PNG plotter (`pub_plot.py`), CLASS/CAMB CMB & late cosmology (`cosmology.py`), primordial inflation ODE / Mukhanov-Sasaki / 150-law symbolic discovery (`inflation.py`, `inflation_arena.py`), coupled CCBH solver (`ccbh.py`), dark-sector & growth engines (`dark_sector.py`, `growth.py`), late-time symbolic discovery (`equation_discovery.py`), GWTC population (`gwtc_ccbh.py`), datasets, likelihoods, and Bayesian Evidence engine (`inference.py`).
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`–`exp07`: [`exp07_bbn_first_three_minutes.py`](experiments/exp07_bbn_first_three_minutes.py) completes Horizon II Phase 7!).
- `results/` — Machine-readable JSON scorecards, publication plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 6 — Horizon II Phase 7 Complete: First Three Minutes, 62-Rxn C99 BBN, 2,177 Counterfactuals & Red-Team)

We built an **ab-initio C99 BBN solver (`src/_bbn_kernel.c`, 40 ms/full 62-rxn solve, baryon err `4.88e-15`, `Neff_std = 3.0398`)** modeling non-instantaneous neutrino decoupling, exact radiative + thermal weak $n\leftrightarrow p$ rates, and PRIMAT & NACRE-II networks; confronted **6 early-universe physics models across 12 observational datasets (`72` MCMC+IS suites + `200`-MC nuclear covariance draws)**; mapped **2,177 counterfactual universes**; derived all **77 logarithmic sensitivities**; and survived a **4-pronged Red-Team battery**.

### 1. Early-Universe Bayesian Evidence Arena ($\Delta\ln Z$ vs `SBBN_Standard`, NACRE-II 200-MC)

| BBN Physics Model | `SPA+DESI2 + LBT26` $\Delta\ln Z$ ($\chi^2$) | `SPA+DESI2 + PDG26` $\Delta\ln Z$ ($\chi^2$) | `SPA+DESI2 + EMPRESS26` $\Delta\ln Z$ ($\chi^2$) | `SPA+ACT+SPT + LBT26` $\Delta\ln Z$ ($\chi^2$) | `SPA+ACT+SPT + EMPRESS26` $\Delta\ln Z$ ($\chi^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SBBN_Standard`** ($\tau_n = 878.4\text{ s}$) | **0.000** (`0.04`) | **0.000** (`0.09`) | **0.000** (`1.95`) | **0.000** (`4.53`) | 0.000 (`6.44`) |
| **`BBN_BeamNeutron`** ($\tau_n = 887.7\text{ s}$) | -0.942 (`1.81`) | -0.347 (`0.77`) | -0.742 (`3.43`) | -0.936 (`6.29`) | -0.755 (`7.92`) |
| **`BBN_Neff`** ($\Delta N_{\mathrm{eff}}$) | -2.382 (`0.03`) | -1.709 (`0.09`) | -1.169 (`1.18`, $\Delta N=-0.19$) | -1.745 (`2.51`, $\Delta N=-0.09$) | **+0.172** (`1.18`, $\Delta N=-0.19$) |
| **`BBN_NonUnitaryNu`** ($\alpha_{22}\ge 0$) | -2.124 (`0.03`) | -1.535 (`0.09`) | -1.926 (`1.95`) | -2.162 (`4.52`) | -1.903 (`6.44`) |
| **`BBN_VaryG`** ($G_{\mathrm{BBN}}/G_0$) | -2.678 (`0.03`) | -2.020 (`0.09`) | -1.545 (`1.27`) | -2.684 (`4.51`) | -1.544 (`5.77`) |
| **`BBN_LeptonAsym`** ($\xi_{\nu_e}$) | -3.105 (`0.03`) | -2.267 (`0.05`) | -1.112 (`0.22`, $\xi=+0.021$) | -3.098 (`4.52`) | -1.128 (`4.72`) |

### 2. Counterfactual Atom-Forging Window (`2,177` Universes) & Top 77-Parameter Sensitivities

| Fundamental Constant / Nuclear Rate | Habitable Survival Interval *(X_H $\ge 0.50$, $Y_p \in [0.05,0.50]$, $\mathrm{D/H}<10^{-3}$)* | $\partial\ln Y_p / \partial\ln\theta$ | $\partial\ln(\mathrm{D/H}) / \partial\ln\theta$ | $\partial\ln({}^7\mathrm{Li/H}) / \partial\ln\theta$ |
| :--- | :---: | :---: | :---: | :---: |
| **`α_EM / α_0` (Gamow + QED $Q$)** | `[0.276, 1.519]` (`46.9%` of slice) | -0.043 *(iso)* | **+4.786** | **-10.019** |
| **`Q = m_n - m_p` ($1.293\text{ MeV}$)** | **`[0.663, 1.375] × Q_0` (`24.7%` razor!)** | **-2.804** | **-3.936** | +2.396 |
| **`B_D` Deuteron Binding ($2.225\text{ MeV}$)** | `[0.460, 2.099] × B_{D,0}` (`71.6%`) | +0.686 | **-3.593** | **+7.386** |
| **`ω_b h^2` / `η_10` ($0.02245$ / $6.14$)** | `[0.106, 50.0] × η_0` (`79.0%`) | +0.039 | **-1.635** | +2.126 |
| **Gravity `G_BBN / G_0` + `τ_n` (`878.4 s`)** | `G/G_0 in [0.068, 18.6]` (`Q×G` grid: `23.0%`) | +0.361 / +0.734 | +0.976 / +0.420 | -0.736 / +0.425 |
| **Leading Nuclear Rates** (`ddHe3n, ddtp, dpHe3g, npdg`) | `NACRE-II` 200-MC `corr(Yp, DH) = -0.977` | +0.005 | **-0.472 / -0.425 / -0.379 / -0.194** | +0.565 / +1.293 *(npdg)* |

### Key Cycle 6 Discoveries & Red-Team Verdicts (`results/exp07_bbn_first_three_minutes/`)
1. **Standard BBN Locks Together 200 s and 380,000 yr:** At Phase 6's `SPA_BK18+DESI2` baryon density ($\omega_b h^2 = 0.02245$), C99 `NACRE-II` predicts `Yp_CMB = 0.24576 ± 0.00009` vs `LBT 2026 = 0.2458 ± 0.0013` and `D/H = 2.489 ± 0.097 × 10^{-5}` vs 12-QSO `PDG 2026 = 2.508 ± 0.029 × 10^{-5}` ($\chi^2 = 0.036$!), while **`PRIMAT`** gives lower `D/H = 2.433 ± 0.027 × 10^{-5}` (`-1.89σ`, `omega_b h^2 = 0.02206 ± 0.00020`). **Only Lithium breaks SBBN:** `5.21 × 10^{-10}` (`4.39σ`, `3.59×` high NACRE-II) and `5.51 × 10^{-10}` (`6.10σ`, `3.80×` high PRIMAT).
2. **Neutron Lifetime, EMPRESS & Cross-Horizon PGW Bridge:** UCN bottle lifetime (`878.4 s`) cleanly beats beam (`887.7 s`) by `+0.94 ln Z`. Even when combining `EMPRESS XV` ($0.2402 \pm 0.0040$) with `ACT+SPT` ($N_{\mathrm{eff}} = 2.845 \pm 0.092$), `BBN_Neff` gains only `+0.172 ln Z`, well inside `200` synthetic `SBBN` nulls (`95% = -0.503`, `99% = +0.260`). Cycle 5 PGW $\Delta N_{\mathrm{eff}} = 0.17\text{–}0.28$ shifts $Y_p$ by `+0.0022–0.0037` (`+1.7σ–2.8σ`), validating Phase 6's PGW-BBN pincer!
3. **4-Pronged Red-Team Verdicts:** (D1) Dropping any QSO sightline keeps D/H inside `[2.490, 2.524] × 10^{-5}` with zero slope vs `[O/H]` ($p=0.17$), $\log N(\mathrm{HI})$ ($p=0.63$), or $z_{\mathrm{abs}}$ ($p=0.61$). (D2) Fixed vs Gaussian-MC vs Exact 200-MC mixture preserves SBBN dominance on both compilations. (D3) Physical cold-neutrino dilution (`T_ν < T_ν^std`) **raises** $Y_p$ (`0.2458 -> 0.2537`), the opposite sign needed to explain EMPRESS! (D4) Zero BSM signal exceeds 99% SBBN null expectation.
4. **Plots:** [`results/exp07_bbn_first_three_minutes/`](results/exp07_bbn_first_three_minutes/) (`fig1_first_three_minutes.png` through `fig5_cosmological_alchemy_summary.png`).

---

<details>
<summary><b>Horizon II — Cycle 5 Scoreboard (Phase 6: 9 CMB+BK18+DESI Archives, 150 Symbolic Inflatons & Dynamical DE Rescue)</b></summary>

We traced quantum vacuum fluctuations from $10^{-35}\text{ s}$ to today's galaxy clusters (`exp06`), verifying Bunch-Davies Mukhanov-Sasaki freeze-out (`1.15e-5` in $n_s$) across 9 archives:
- **Pure CMB Keeps Starobinsky $R^2$ Top; DESI+$\Lambda$CDM Shifts Right:** Under rigid $\Lambda\text{CDM} + \text{DESI2}$, 0p symbolic **`SYM0_Arctan2` ($V\propto\arctan(\phi)^2$)** beats $R^2$ by `+3.02 ln Z` (`20.4:1`, $p_{\mathrm{LEE}}=0.010$ across 200 null mocks).
- **Cross-Horizon Unification:** Cycle 4's `SR_Best_1p` beats $\Lambda\text{CDM}$ across **every SN compilation** (`+3.42` to `+6.08 ln Z`) and pulls $n_s$ back down into **`0.12σ–0.57σ`** agreement with Starobinsky $R^2$, while `DS_Noon_Thawing` reconciles $S_8 = 0.779$ (`+2.97 ln Z`). Escape hatches ($\tau_{\rm reio}$ raising $n_s$ to `2.64σ`; PGW capping $R^2$ at $n_s \le 0.9681$) fail.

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

