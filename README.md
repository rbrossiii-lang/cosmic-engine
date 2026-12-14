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
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — **System Context Graph & Engine Map** tying all public datasets, native `src/` solvers, external engines (`PRyMordial`, `CAMB`, `Colossus`, `pynucastro`, `PySCF`/`ASE`), skills, and `exp01`–`exp08` together.
- [`AUTOMATION_PROMPT.md`](AUTOMATION_PROMPT.md) — The exact 2x/day autonomous orchestrator prompt.
- `scripts/fetch_data.sh` & `scripts/fetch_gwtc_catalogs.py` — Reproducibly download DESI DR2, Pantheon+, DES-Dovekie, Legacy DES-SN5YR, Union3, Cosmic Chronometers, RSD $f\sigma_8(z)$ growth (`data/growth_rsd/`), **Planck/ACT/SPT-3G/BICEP-Keck BK18 inflation chains (`data/inflation/`)**, and LIGO/Virgo/KAGRA GWTC catalogs.
- `src/` — **Unified cross-scale orchestrator (`physics_bridge.py`)**, core cosmological & CLASS/CAMB early-CMB physics (`cosmology.py`), **primordial inflation ODE / Mukhanov-Sasaki / PGW reheating / 150-law symbolic discovery (`inflation.py`, `inflation_arena.py`)**, coupled CCBH solver (`ccbh.py`), Non-BH interacting dark-sector & extended gravity solver (`dark_sector.py`), Poisson `(logA, n_s, alpha_s)`-calibrated Eisenstein-Hu + AP perturbation growth engine (`growth.py`), late-time symbolic discovery (`equation_discovery.py`), GWTC population engine (`gwtc_ccbh.py`), datasets (`datasets.py`), likelihoods (`likelihoods.py`), and Bayesian Evidence engine (`inference.py`).
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`–`exp06`: [`exp06_inflation_quantum_to_cosmos.py`](experiments/exp06_inflation_quantum_to_cosmos.py) launches Horizon II!).
- `results/` — Machine-readable JSON scorecards, publication plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 5 — Horizon II Phase 6 Complete: Cosmic Inflation, Symbolic Potentials & Cross-Horizon Synthesis)

We traced quantum vacuum fluctuations from **$10^{-35}\text{ s}$ to today's galaxy clusters**, ingesting **9 real public CMB / B-mode / BAO inflation archives** (`Planck 2018`, `ACT DR6`, `SPT-3G D1`, `BICEP/Keck BK18`, `DESI DR2` + `alpha_s` running chains), verifying **exact Bunch-Davies Mukhanov-Sasaki quantum freeze-out** (`Δn_s = 1.15e-5` vs KG ODE), screening **150 autonomous symbolic inflaton potentials**, and running **21 joint Early-CMB + Late-Universe MCMC+IS chains**.

### 1. Primordial Inflation Bayesian Arena ($\Delta\ln Z$ vs. Starobinsky $R^2$, 24×18 Gauss-Legendre)

| Inflation Paradigm / Discovered Law | `Planck18+BK18` $\Delta\ln Z$ | `SPA+BK18` *(CMB-only)* $\Delta\ln Z$ | `SPA+BK18+DESI2` $\Delta\ln Z$ | `P-ACT+LB+BK18` $\Delta\ln Z$ | Best-Fit $(n_s, r_{0.05})$ on `SPA+DESI2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Symbolic Winner (`0p`): `atan(phi)^2`** | -1.225 *(lnZ=-1.76)* | **+0.538** *(vs -0.77)* | **+3.016** *(20.4:1)* | — | `(0.97249, 0.01164)` $\chi^2=0.04$ |
| **Symbolic `0p`: `ln(1+phi)^2/(1+ln(1+phi)^2)`** | -1.503 | — | **+2.906** *(18.3:1)* | — | `(0.97250, 0.01049)` $\chi^2=0.07$ |
| **`InverseExp_IExp`** ($e^{-\alpha/\phi}$, 1p) | -1.717 | -1.242 | **+2.576** *(13.1:1)* | **+3.167** *(23.7:1)* | `(0.97254, 0.01333)` $\chi^2=0.01$ |
| **`PolyAlphaAttractor_k2`** (1p) | -0.946 | -0.411 | **+2.446** *(11.5:1)* | **+2.630** *(13.9:1)* | `(0.97222, 0.01503)` $\chi^2=0.04$ |
| **`PolyAlphaAttractor_k1`** (1p) | -2.078 | -1.551 | **+2.401** *(11.0:1)* | **+3.048** *(21.1:1)* | `(0.97256, 0.01361)` $\chi^2=0.01$ |
| **`RadCorr_Plateau`** (Quantum-Tilted, 1p) | -0.263 | **+0.042** | **+2.325** *(10.2:1)* | **+2.553** *(12.8:1)* | `(0.97251, 0.00759)` $\chi^2=0.27$ |
| **`Starobinsky_R2` / Higgs** (0p) | **0.000** *(0.85σ)* | **0.000** *(0.75σ)* | **0.000** *(1.98σ)* | **0.000** *(2.15σ)* | `(0.96771, 0.00301)` $\chi^2=3.94$ |
| **`AlphaAttractor_T`** (1p) | -0.840 | -1.012 | -1.448 | -1.454 | Disfavored at high $n_s$ |
| **`Monomial_Phi2_N55`** ($\phi^2$, 0p) | **Excluded $>10\sigma$** | **Excluded $>10\sigma$** | **Excluded $>10\sigma$** | **Excluded $>10\sigma$** | `(0.964, 0.130)` ruled out |

### 2. The Cross-Horizon Twist: Dynamical Dark Energy Rescues Starobinsky $R^2$!

Why does Starobinsky $R^2$ thrive across **every pure CMB archive** ($\Delta\ln Z \le +0.04$) yet take a $2\sigma$ hit when combined with DESI DR2? Under rigid $\Lambda\text{CDM}$, DESI DR2 forces $\Omega_m = 0.304$, dragging $n_s$ up (`corr = -0.575`) to $0.9722\text{–}0.9749$. Replacing $\Lambda$ with **Cycle 4's best dynamical dark-energy laws** across **5 joint probes (`Early-CMB + DESI DR2 + SNe + 32 CC + 24 RSD`)**:

| Late-Time Cosmology Model | `SPA+DESI2` $\Delta\ln Z$ ($n_s$ / $\sigma_{R^2}$) | `+Dovekie+CC+RSD` $\Delta\ln Z$ ($S_8$ / $\sigma_{R^2}$) | `+Pantheon++CC+RSD` $\Delta\ln Z$ ($\sigma_{R^2}$) | `+Union3+CC+RSD` $\Delta\ln Z$ ($\sigma_{R^2}$) |
| :--- | :---: | :---: | :---: | :---: |
| **`SR_Best_1p`: `(p/(1+z))^(1+z)/p`** | **+3.648** ($0.9690$ / **0.34σ**) | **+4.428** ($0.836$ / **0.49σ**) | **+3.416** (**0.12σ**) | **+6.075** *(435:1)* (**0.57σ**) |
| **`DS_Noon_Thawing`** *(DM$\to$DE)* | +0.081 ($0.9709$ / 0.82σ) | **+2.967** (**$S_8=0.779$** / 0.72σ) | — | — |
| **`w0waCDM`** *(CPL 2p DE)* | **+3.000** ($0.9686$ / **0.16σ**) | +1.915 ($0.831$ / 0.58σ) | +0.060 (0.69σ) | +4.462 (0.62σ) |
| **`LCDM`** *(Rigid Baseline)* | 0.000 ($0.9732$ / 1.70σ) | 0.000 ($0.818$ / 1.51σ) | 0.000 ($0.9729$ / 1.64σ) | 0.000 ($0.9726$ / 1.54σ) |

### Key Cycle 5 Discoveries & Red-Team Verdicts (`results/exp06_inflation_quantum_to_cosmos/`)
1. **Pure CMB Loves $R^2$; DESI+$\Lambda$CDM Forces the Shift:** Across `Planck18`, `ACT DR6`, and `SPA+BK18` CMB-only, Starobinsky $R^2$ leads or ties #1. Under $\Lambda\text{CDM} + \text{DESI2}$, autonomous **`SYM0_Arctan2`: $V(\phi)\propto \arctan(\phi)^2$** wins $\Delta\ln Z = +3.02$ with 0 free parameters, surviving `200` synthetic True-Starobinsky null universes ($p = 0.015$; 133-law global Look-Elsewhere $p = 0.010$).
2. **Escape Hatches Refuted ($\tau_{\mathrm{reio}}$ & Reheating Pincer):** Raising optical depth $\tau \to 0.090$ pushes $n_s$ *up* (`0.9732 -> 0.9755`, **worsening** $R^2$ to `2.64σ` because `corr(n_s, tau) = +0.308`), while BBN ($T_{\rm re} \ge 4\text{ MeV}$) + PGW radiation ($\Delta N_{\mathrm{eff}} < 0.30$) strictly caps Starobinsky at **$n_s \le 0.9681$ ($N_* \le 60.76$)** across the entire $21\times 21$ reheating grid.
3. **Cross-Horizon Unification:** Cycle 4's `SR_Best_1p` beats $\Lambda\text{CDM}$ across **every SN compilation** ($\Delta\ln Z = +3.42$ to $+6.08$) and simultaneously heals Starobinsky $R^2$ down to **`0.12σ–0.57σ`** (`S_8 = 0.836`), while `DS_Noon_Thawing` reconciles `S8 = 0.779` + `+2.97 lnZ`!
4. **Quantum-to-Galaxy Verification:** Exact Mukhanov-Sasaki quantum evolution agrees with 2nd-order KG flow to `1.15e-5` (`Starobinsky_R2`), and Poisson-calibrated macro growth shows higher $n_s$ / positive running $\alpha_s=+0.0063$ boosts small-scale galaxy power by `+2%–5%` ($\Delta S_8 = +0.0026$ to $+0.0043$).
5. **Plots:** [`results/exp06_inflation_quantum_to_cosmos/`](results/exp06_inflation_quantum_to_cosmos/) (`fig1_r_ns_inflation_arena.png` through `fig5_redteam_tau_reheating_and_nulls.png`).

---

<details>
<summary><b>Horizon I Archive — Cycle 4 Scoreboard (Phase 5: 341 Symbolic Equations, Non-BH Dark Sector & 7th-Probe RSD Growth)</b></summary>

We unified **7 independent cosmological probes** (`exp05`) — adding **24 RSD $f\sigma_8(z)$ structure-growth measurements** alongside **341 autonomous symbolic expansion laws** and **conserved-baryon DM$\to$DE transfer (`0.0σ` LIGO BBH violation)**:
- **`SR_Best_1p` (`((p0 / x))^x`):** Top cross-survey symbolic law (`mean ΔAIC = -8.47`), predicting all 13 unseen DESI DR2 BAO points blindly from `Pantheon+` at **$\chi^2 = 10.62$** (vs $\Lambda$CDM $37.85$ and $w_0 w_a$CDM $26.04$).
- **`DS_Noon_Thawing`:** Beats $\Lambda$CDM across all 3 SN surveys ($\Delta\ln Z = +1.52$ PP, $+2.23$ Dovekie, $+2.59$ Union3; $+1.48$ with RSD growth at $S_8 = 0.763$). `PEDE` ruled out at $-33.17$.
- **6 $\Lambda$CDM Look-Elsewhere Nulls ($\times 100$ laws):** Noise max $+1.13$ AIC vs real Union3 $+11.46$ AIC ($p = 0/6$). However, freeing Cycle 2's low-$z$ SN offset ($\Delta m = +0.0348\text{ mag}$) erases `SR_Best_0p` on DES-Dovekie (`+1.75` vs $\Lambda$CDM+step).

[`results/exp05_equation_discovery_and_dark_sector/`](results/exp05_equation_discovery_and_dark_sector/)

</details>

*Earlier Cycles:* [Cycle 3 CCBH vs 259 LIGO BBHs](results/exp04_ccbh_and_gwtc_multimessenger/) · [Cycle 2 Calibration & GP Audit](results/exp03_calibration_audit_and_modelfree/) · [Cycle 1 Multi-Probe](results/exp02_multiprobe_arena/)

