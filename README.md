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
- `src/` — **Singularity-wall & curvature engine (`singularity_wall.py`)**, **Thermal FLRW clock-rewind engine (`clock_rewind.py`)**, Unified cross-scale orchestrator (`physics_bridge.py`), **5-scale varying-constants bridge (`varying_constants.py`)** & **6-engine counterfactual habitability suite (`habitability.py`)**, core cosmological & early-CMB physics (`cosmology.py`), primordial inflation & 150-law symbolic discovery (`inflation.py`, `inflation_arena.py`), **63-net BBN (`bbn.py`)**, coupled CCBH solver (`ccbh.py`), Non-BH dark-sector & extended gravity solver (`dark_sector.py`), `(logA, n_s, alpha_s)` growth (`growth.py`), late-time symbolic discovery (`equation_discovery.py`), GWTC population engine (`gwtc_ccbh.py`), datasets (`datasets.py`), likelihoods (`likelihoods.py`), and Bayesian Evidence engine (`inference.py`).
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`–`exp11`: [`exp11_singularity_wall.py`](experiments/exp11_singularity_wall.py) completes **Stage 2** of `MISSION_SPINE.md`!).
- `docs/` — Mobile-first Cosmic Origins learning PWA + interactive HTML simulators ([Stage 2 Singularity Wall Explorer](docs/toys/stage2_singularity_wall.html) · [Stage 1 Clock Simulator](docs/toys/stage1_rewinding_clock.html) · [Live Pages App](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage2_singularity_wall.html)).
- `results/` — Machine-readable JSON scorecards, publication plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 10 — Cosmic Origin Mission Spine Stage 2: Hitting the Singularity Wall)

We built a SymPy-verified 4D curvature, tidal rupture, Heisenberg–Schwarzschild collision, and real-data ceiling engine ([`src/singularity_wall.py`](src/singularity_wall.py)) + **[Interactive "Where the Math Breaks" Explorer](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage2_singularity_wall.html)** ([repo copy](docs/toys/stage2_singularity_wall.html)) to see exactly what blows up at $t \to 0$ and why quantum mechanics forbids a zero-volume point.

### 1. Curvature Blow-Up, Quantum Limits & Real-Data Corridor (`results/exp11_singularity_wall/`)

| Regime / Test | Solver / Data Coupled | Key Quantitative Result | Core Insight |
| :--- | :--- | :--- | :--- |
| **4D Curvature & Tidal Rupture** | [`singularity_wall.py`](src/singularity_wall.py) (SymPy-verified FLRW) | `K ~ t^-4` hits `l_P^-4` at `5.97e-44 s` (`1.50` at `t_P`); `R_curv = proton` at `3.10e-24 s`; rips 1 m (`0.050 s`), atoms (`1.66e-15 s`), protons (`1.48e-23 s`) | **Ricci-Scalar Trap:** $R \to 0$ in massless radiation while **Kretschmann $K$ diverges relentlessly** |
| **Heisenberg vs. Black Hole** | Compton + Schwarzschild + Causal Horizon | Absolute min distance **`2 l_P = 3.23e-35 m`** at `E_* = 6.10e18 GeV`; **100% Horizon Foam** at `3.81e-44 s`; **`1.95` quanta/Hubble** at `t_P` | Cranking probe energy higher creates a growing black hole that **swallows $r = 0$** |
| **Real Telescope Wall Corridor** | `BK18 + Planck + DESI2` (`r < 0.0352–0.0367`) + Cycle 6 `BBN` + `LHC` | Inflation caps density at **`1.7–1.8e-12 rho_P`** (`V^(1/4) <= 1.4e16 GeV`, `R_curv = 116k l_P`); `BBN` (`> 2.2e10 kg/m^3`) & `LHC` (`8.9e36`) set floors | Inflation stops `10^12x` below $\rho_P$, yet still hits BGV past boundary $\to$ Stages 3–5! |
| **Red-Team (`D1–D4`)** | `Milne` (`K=0`), `Bianchi-I` shear, 6-def Twilight, `MSSM g_*=228.8` | `Milne K=0`; `Shear 10^-26` crashes **earlier** (`R_obs = 69.7 m` at $\rho_P$); `omega/H -> 7.4e-38`; 6 walls span **`38.0x`**; `MSSM` shifts $\rho_P$ **`+0.0006%`** | Lumpiness accelerates collapse, spin dies out, extra particles can't stop GR — **only Stages 3–5 escape!** |

### 2. Visual Atlas (`results/exp11_singularity_wall/`)
[`fig1_curvature_and_tidal_blowup.png`](results/exp11_singularity_wall/fig1_curvature_and_tidal_blowup.png) · [`fig2_heisenberg_blackhole_and_quantum_wall.png`](results/exp11_singularity_wall/fig2_heisenberg_blackhole_and_quantum_wall.png) · [`fig3_real_data_corridor_and_inflation_cap.png`](results/exp11_singularity_wall/fig3_real_data_corridor_and_inflation_cap.png) · [`fig4_redteam_milne_shear_twilight_mssm.png`](results/exp11_singularity_wall/fig4_redteam_milne_shear_twilight_mssm.png)

---

<details>
<summary><b>Cycle 9 Archive (Mission Spine Stage 1: Rewinding the Cosmic Clock & Interactive Simulator)</b></summary>

- **Precision Engine Audit (`clock_rewind.py` + `exp10`):** Matches `CAMB` (`t0 = 13.7972 Gyr`, `+0.0023%`; `chi_obs = 46.162 Gly`, `0.00014%`) and `PRyMordial` BBN `T(t)` (`<= 0.234%`).
- **Real-Data Age & Fingertip Myth:** `DESI2 + Planck + CC + Pantheon+` pins `t0 = 13.751 (+0.016/-0.014) Gyr` (`z_acc = 0.663`), while No-DE dies younger than `13.5 Gyr` MW stars (`EdS = 9.68 Gyr`, `Open = 11.67 Gyr`); shrinking our `46.16 Gly` observable bubble to `1 cm` (`2.01e-38 s`) packs `5.70e80` disconnected causal patches (`Vol >= 4,390x` obs sphere).

[`results/exp10_rewinding_the_clock/`](results/exp10_rewinding_the_clock/) · [`docs/toys/stage1_rewinding_clock.html`](docs/toys/stage1_rewinding_clock.html)

</details>

<details>
<summary><b>Cycle 8 Archive (Horizon III Phase 9: The Quantum-to-Cosmos Fine-Structure Bridge Across 5 Scales)</b></summary>

- **Ab Initio `PySCF X2C` Clocks & Tunneling:** Derived the `Be -> Hg` clock $Z$-ladder (`Hg 5d->6s K = -1.616`), `NH3` DVR (`K_mu = -4.100`), `CH3OH` Mathieu (`K_mu = +32.38`), and novel X2C finding that `CH3OH` (`K_a = -0.0020`) is **`47×` cleaner** against $\alpha$-leakage than `NH3` (`-0.0931`).
- **Late-Time Rolling DE Pincer & CMB Hubble Bridge:** Optical clocks pin linear couplings to `|\zeta_\alpha| < 1.9e-8`, while **Damour–Polyakov `DS_Noon_Quadratic`** hits **`+5.40 ln Z` (`221:1`)**. At recombination (`z = 1090`), `Early_FreeAlphaMe` ($\delta\alpha = +4.46\%, \delta m_e = -4.38\%$) pulls $H_0 = 67.05 \to \mathbf{70.96 \pm 0.77}$ (**`+8.71 ln Z` w/ SH0ES**, null `-1.87` without SH0ES).
- **5-Pronged Red-Team:** `MICROSCOPE` kills linear $|\zeta_\alpha| > 2.50\times 10^{-6}$, `ESPRESSO` (`-0.29 ± 0.57 ppm`) erases `Keck/VLT`'s `4.69σ` dipole, Oklo hits an `S - R = +0.11` blindness pole, and `200` nulls yield `1.5%` Clean FP vs `69.0%` Legacy FP. ([`results/exp09_quantum_to_cosmos_bridge/`](results/exp09_quantum_to_cosmos_bridge/))

</details>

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

