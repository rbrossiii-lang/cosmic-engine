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
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`–`exp07`: [`exp07_bbn_first_three_minutes.py`](experiments/exp07_bbn_first_three_minutes.py) completes Horizon II Phase 7!).
- `results/` — Machine-readable JSON scorecards, publication plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 6 — Horizon II Phase 7 Complete: The First Three Minutes, Big Bang Nucleosynthesis & Fundamental Constants)

We simulated the **First Three Minutes of the universe** ($t = 0.01\text{ s} \to 10^5\text{ s}$) with exact non-instantaneous neutrino decoupling and **63-reaction nuclear networks** (`PRyMordial`: **PRIMAT** vs. **NACRE II**), cross-checked all 12 key reactions against **JINA ReacLib (`pynucastro`)**, chained primordial Helium-4 directly into **exact `CAMB` Boltzmann CMB acoustics** ($r_d = 147.101\text{ Mpc}$, `-0.026%` match), and confronted real quasar deuterium (**Cooke+18** 7 DLAs, **Kislitsyn+24** 11 DLAs), primordial Helium (**Aver+21** vs. **EMPRESS+22**), **Sbordone+10** Lithium-7, **Planck 2018**, **DESI DR2**, and **SH0ES**.

### 1. Primordial Light-Element & BSM Bayesian Evidence Arena ($\Delta\ln Z$ vs. Standard BBN)

| Dataset Suite & Nuclear Library | SBBN $\Omega_b h^2$ ($\sigma$ vs. Planck18) | $+\Delta N_{\mathrm{eff}}$ Mean ($\Delta\ln Z$) | +Lepton Asym. $\xi_{\nu_e}$ ($\Delta\ln Z$) | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **`Cooke+18 + Aver+21` (PRIMAT)** | `0.02193 ± 0.00023` (`-1.60σ`) | `-0.076 ± 0.231` (**`-0.99`**) | `+0.0061 ± 0.0139` (**`-1.93`**) | **SBBN wins** |
| **`Cooke+18 + Aver+21` (NACRE II)** | `0.02226 ± 0.00050` (`-0.22σ`) | `-0.082 ± 0.233` (**`-0.95`**) | — | **SBBN wins (zero Planck tension)** |
| **`+ Planck 2018 CMB` (PRIMAT)** | `0.02229 ± 0.00008` | `+0.079 ± 0.097` (**`-1.65`**) | `+0.0037 ± 0.0129` (**`-0.80`**) | **SBBN wins decisively** |
| **`+ Planck 2018 CMB` (NACRE II)** | `0.02233 ± 0.00010` | `-0.044 ± 0.125` (**`-1.65`**) | — | **SBBN wins decisively** |
| **`Cooke+18 + EMPRESS+22` (PRIMAT)** | `0.02191 ± 0.00023` (`χ²=8.16`) | `-0.499 ± 0.147` (`+2.38`) | `+0.0406 ± 0.0143` (`+2.06`) | Low $Y_p=0.2370$ pulls BSM |
| **`EMPRESS+22 + Planck18` (PRIMAT)** | `0.02229 ± 0.00008` (`χ²=11.21`) | `-0.014 ± 0.099` (**`-1.97`**) | `+0.0328 ± 0.0133` (**`+2.37`**) | **CMB kills $\Delta N_{\mathrm{eff}}$; isolates $\xi_{\nu_e}$** |

### 2. Fundamental Constants, Hubble Tension & Cosmic Lithium Problem (`results/exp07_bbn_first_three_minutes/`)
1. **The First Three Minutes & Deuterium Bottleneck:** Weak $n/p$ freeze-out occurs at $t \approx 1\text{ s}$ ($T \approx 0.8\text{ MeV}$); the **Deuterium Bottleneck breaks at $t = 248.4\text{ s}$ ($T = 72.1\text{ keV}$)**, forging $24.69\%$ $^4\mathrm{He}$ (`PRIMAT 63-net`: $\mathrm{D}/\mathrm{H} = 2.445\times 10^{-5}$; `NACRE II 63-net`: $2.502\times 10^{-5}$).
2. **Hubble-Tension Dark-Radiation Escape Hatch Crushed:** Combining exact `CAMB` $r_d(\Omega_c h^2, \Delta N_{\mathrm{eff}}, Y_p)$ + BBN + Planck18 + DESI DR2 + SH0ES (`73.04 ± 1.04`) stalls at **$H_0 = 70.10\text{ km/s/Mpc}$ ($\Delta N_{\mathrm{eff}} = +0.20$)** with **$\Delta\chi^2 = +10.42$** residual tension.
3. **The Hydrogen-Life Cliff ($Q = m_n - m_p$ at fixed $G_F$):** Dropping $Q$ from $1.293 \to 0.60\text{ MeV}$ drives primordial Helium from **`24.7% -> 63.9%`** (cutting hydrogen fuel for water & stars in half, approaching $p+e^- \to n$ collapse at $m_e = 0.511\text{ MeV}$); raising $Q \to 2.20\text{ MeV}$ drives $Y_p \to 0.0000$. Meanwhile Bottle (`877.75 s`) vs. Beam (`887.7 s`) neutron lifetimes differ by only $\Delta Y_p = +0.00204$ ($0.60\sigma$ of `Aver+21`).
4. **The Cosmic Lithium Problem ($10.8\sigma$ Nuclear Wall):** SBBN 63-net predicts $^7\mathrm{Li}/\mathrm{H} = 5.465\times 10^{-10}$ vs. Sbordone+10 $(1.58 \pm 0.31)\times 10^{-10}$ (**$3.46\times$ higher**). Our 12-reaction sensitivity Jacobian yields a combined $1\sigma$ nuclear RSS of only **$\pm 3.3\%$** (top lever: $^3\mathrm{He}(\alpha,\gamma)^7\mathrm{Be}$ at $+2.32\%$), proving nuclear-rate noise cannot solve it.
5. **Red-Team Forensics:** All 7 Cooke+18 quasars pass Leave-One-Quasar-Out jackknife ($\chi^2 = 6.33/6\text{ dof}$); 40-draw Nuclear MC proves the PRIMAT vs. Planck18 `-1.58σ` offset is a nuclear-rate systematic (`PRIMAT` `1.27%` vs `NACRE II` `3.50%`); and `200` synthetic true-SBBN null injections confirm Standard BBN is completely null (`p = 0.775`) while EMPRESS $\xi_{\nu_e} = +2.06$ sits outside `200/200` nulls (`p = 0.000`), isolating the entire anomaly onto `EMPRESS+22`'s $Y_p$ measurement.
6. **Plots:** [`results/exp07_bbn_first_three_minutes/`](results/exp07_bbn_first_three_minutes/) (`fig1_first_three_minutes_timeline.png` through `fig5_redteam_quasar_jackknife_and_nulls.png`).

---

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

