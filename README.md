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
- `scripts/fetch_data.sh` & `scripts/fetch_gwtc_catalogs.py` — Reproducibly download DESI DR2, Pantheon+, DES-Dovekie, Legacy DES-SN5YR, Union3, Cosmic Chronometers, RSD $f\sigma_8(z)$ growth (`data/growth_rsd/`), and LIGO/Virgo/KAGRA GWTC catalogs.
- `src/` — Core cosmological physics (`cosmology.py`), coupled CCBH solver (`ccbh.py`), Non-BH interacting dark-sector & extended gravity solver (`dark_sector.py`), Eisenstein-Hu + AP-corrected perturbation growth engine (`growth.py`), autonomous symbolic equation discovery engine (`equation_discovery.py`), GWTC multi-messenger population engine (`gwtc_ccbh.py`), datasets (`datasets.py`), likelihoods (`likelihoods.py`), and Bayesian Evidence engine (`inference.py`).
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`, `exp02`, `exp03`, `exp04`, `exp05`, ...).
- `results/` — Machine-readable JSON scorecards, publication plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 4 — Phase 5 Complete: Autonomous Equation Discovery, Non-BH Dark Sector & 7th-Probe Structure Growth)

We unified **7 independent cosmological probes** — adding **24 RSD $f\sigma_8(z)$ structure-growth measurements** (with WiggleZ/eBOSS covariance + Alcock-Paczynski corrections) and $S_8$ / $H_0$ tension checks — alongside **341 autonomously generated symbolic expansion laws** and **conserved-baryon, zero-BH DM$\to$DE transfer physics** (`0.0σ` LIGO violation).

### 1. Autonomous Symbolic Equation Discovery Pareto Champions (`341` Equations Screened)

| Tier | Discovered Law $X(z) = f(1+z)/f(1)$ | Union3 $\Delta\mathrm{AIC}$ | Pantheon+ $\Delta\mathrm{AIC}$ | DES-Dovekie $\Delta\mathrm{AIC}$ | Mean $\Delta\mathrm{AIC}$ | Blind `PP -> DESI` $\chi^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0p Pure** | `x^(exp(-x))` ($x=1+z$) | -6.95 | -4.11 | -6.29 | **-5.78** | 22.56 *(vs $\Lambda$CDM 37.85)* |
| **1p Champion** | `((p0 / x))^x` $\equiv p_0^z (1+z)^{-(1+z)}$ | -10.72 | **-6.22** | **-8.46** | **-8.47** | **10.62** *(13 BAO pts!)* |
| **2p Standard** | `CPL_w0wa` ($w_0 w_a$CDM baseline) | -9.33 | -3.41 | -6.54 | -6.43 | 26.04 *(overfits SN!)* |
| **2p Physical** | `BarbozaAlcaniz` | -9.20 | -3.55 | -6.29 | -6.34 | 26.50 |

### 2. Full Bayesian Evidence $\Delta\ln Z$ & 7th-Probe Structure Growth (`DESI + CMB + CC + SNe [+ RSD]`)

| Model | No SNe $\Delta\ln Z$ | Pantheon+ $\Delta\ln Z$ | DES-Dovekie $\Delta\ln Z$ | Union3 $\Delta\ln Z$ | Blind $S_8$ (Dovekie) | Joint +`RSD_24` $\Delta\ln Z$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DS_Noon_Thawing`** *(4p, DM$\to$DE, $0\sigma$ LIGO)* | +0.34 | **+1.52** | **+2.23** *(9.3:1)* | **+2.59** *(13.3:1)* | $0.754$ | **+1.48** |
| **`SR_Best_0p`: `x^(exp(-x))`** *(3p)* | -1.07 | +0.13 | **+1.28** *(3.6:1)* | **+1.66** *(5.2:1)* | **$0.800$** *(DES Y6–KiDS)* | **+0.94** |
| **`LCDM`** *(3p Baseline)* | 0.00 | 0.00 | 0.00 | 0.00 | $0.779$ | 0.00 |
| **`w0waCDM`** *(5p CPL)* | +0.16 | -1.37 | +0.31 | +2.22 | $0.815$ | -0.13 |
| **`SR_Best_1p`: `((p0/x))^x`** *(4p)* | -1.02 | -0.57 | +0.50 | **+1.95** | $0.837$ *(Planck)* | -0.44 |
| **`DS_Pulse_Thawing`** *(5p)* | -0.80 | -0.34 | +0.30 | +0.54 | $0.754$ | -0.36 |
| **`MEDE`** *(5p)* | -1.23 | -1.55 | -0.25 | +1.34 | $0.819$ | — |
| **`Cardassian_MP`** *(5p Mod. Friedmann)* | -3.10 | -2.88 | -1.34 | +0.41 | $0.824$ | -1.51 |
| **`PEDE`** *(3p Emergent DE)* | -7.15 | -27.56 | -33.17 | -19.84 | $0.784$ | — |

### Key Cycle 4 Discoveries (`results/exp05_equation_discovery_and_dark_sector/`)
1. **AI-Discovered 1-Parameter Law `((p0 / x))^x` Generalizes Blind to DESI DR2 at $\chi^2 = 10.62$:** Out of 341 unique equations searched across Union3, Pantheon+, and DES-Dovekie, $X(z) = p_0^{\,z} (1+z)^{-(1+z)}$ ($p_0 \approx 4.04$, beating CPL and Barboza-Alcaniz on cross-survey mean $\Delta\mathrm{AIC} = -8.47$ vs $-6.43$) predicts all 13 DESI DR2 BAO points *blindly* from `CMB+CC+Pantheon+` at **$\chi^2 = 10.62$** (vs $\Lambda$CDM $37.85$ and $w_0 w_a$CDM $26.04$), and achieves the lowest $\chi^2$ of all 16 models on Pantheon+ ($1427.65$). Meanwhile, **0-parameter `x^(exp(-x))`** hits $\Delta\ln Z = +1.28$ (DES-Dovekie) / $+1.66$ (Union3) with $S_8 = 0.800$, while **0-parameter `PEDE` is ruled out at $\Delta\ln Z = -33.2$**.
2. **Conserved-Baryon Dark-Sector Transfer Replaces Falsified Black-Hole Coupling:** `DS_Noon_Thawing` ($\sim 9.0\%$ CDM converted into $w \approx -0.90$ dark energy around cosmic noon; **$100\%$ baryons conserved, $0.0\sigma$ LIGO BH violation**) wins cosmological Bayesian Evidence across **all 3 SN surveys** ($\Delta\ln Z = +1.52$ PP, $+2.23$ DES-Dovekie, $+2.59$ Union3) and survives `Pantheon+` low-$z$ calibration marginalization ($\Delta\chi^2 = -5.15$).
3. **7th-Probe Structure Growth ($f\sigma_8$ + $S_8$) Breaks the Dark Degeneracy:** Background-only probes cannot tell uncoupled DE apart from DM$\to$DE energy exchange. Adding real RSD $f\sigma_8(z)$ ($N=24$) penalizes `DS_Noon_Thawing` ($S_8 = 0.754 \to 0.763$, lowering $\Delta\ln Z$ from $+2.23 \to +1.48$) and crushes `BarbozaAlcaniz` ($\Delta\ln Z = -2.76$) & `w0waCDM` ($\Delta\ln Z = -0.13$), whereas `SR_Best_0p` lands squarely on `DES Y6`–`KiDS` weak lensing ($S_8 = 0.794\text{–}0.800$, Joint $\Delta\ln Z = +0.94$).
4. **Red-Team Look-Elsewhere & Calibration Reality Check:** Across **6 correlated full-covariance $\Lambda$CDM null universes $\times 100$ symbolic laws each**, spurious noise fluctuations reach at most $\Delta\mathrm{AIC} = +1.13$ ($\Delta\chi^2 = 3.81$), vs real Union3 gains of $+11.46$ AIC ($+13.46\ \chi^2$, empirical $p = 0/6$). However, freeing Cycle 2's low-$z$ SN offset ($\Delta m_{z<0.1} = +0.0348\text{ mag}$) erases `SR_Best_0p`'s DES-Dovekie gain ($+1.75$ worse than $\Lambda$CDM+step), proving high-precision cosmology still hinges on SN low-$z$ anchoring — and late-time physics still cannot absorb SH0ES $H_0 = 73.04$ ($\Delta\chi^2_{\mathrm{stress}} = +12.6$ to $+31.5$).
5. **Plots:** [`results/exp05_equation_discovery_and_dark_sector/`](results/exp05_equation_discovery_and_dark_sector/) (`fig1_symbolic_pareto_frontier.png` through `fig5_redteam_look_elsewhere_and_oos.png`).

*Archive:* [Cycle 3 CCBH vs 259 LIGO BBHs](results/exp04_ccbh_and_gwtc_multimessenger/) · [Cycle 2 Calibration & GP Audit](results/exp03_calibration_audit_and_modelfree/) · [Cycle 1 Multi-Probe](results/exp02_multiprobe_arena/)
