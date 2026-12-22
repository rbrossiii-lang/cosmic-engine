# Cosmic Engine 🧬⚛️

**Active Mission (Locked Dec 22, 2026) — [`MISSION_SPINE.md`](MISSION_SPINE.md): The Quantum Protocell Ladder**

> **Our Single Pointed Problem:** Starting strictly from `up` and `down` quarks, protons, neutrons, and electrons—with **no quantum computer** and **zero biology lookup tables**—what is the **smallest chemical machine in liquid water** that grabs raw food atoms, **copies itself (`1 → 2`)** faster than side-hills turn it into tar, wraps itself in a **bubble wall**, and passes down **simple memory**?
>
> **Protected by Two Executable Guardrails ([`scripts/spine_guard.py`](scripts/spine_guard.py) + [`state/protocell_state.json`](state/protocell_state.json)):**
> 1. **Zero Jargon Soup:** Every 9:00 AM & 5:00 PM summary is mechanically linted to stay in plain everyday English (atoms, electron clouds, energy hills translated into real clock time, `1 → 2` copies, tar, and bubble walls) with heavy math tucked inside a collapsible `<details>` drawer.
> 2. **Zero Unproductive Drift:** Runs are locked strictly onto the active rung (`Rung 1 → Rung 6`), blocking off-topic cosmology drift, repeated dead ends, and silent wheel-spinning (with a 3-strike stall circuit breaker).

> 📱 **Mobile & iPad Study App:** Watch the free video curriculum (now including **Stage 7: Quarks & Electron Clouds to the First Protocell** in [`CURRICULUM.md`](CURRICULUM.md)) and try our interactive 3D simulators at **[rbrossiii-lang.github.io/cosmic-engine](https://rbrossiii-lang.github.io/cosmic-engine/)**.

*(Archived below: Completed Horizon I–III Cosmology & Big Bang Spine campaigns `exp01`–`exp17`.)*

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
- `src/` — **Stage 6 unified origin-showdown & exact `CAMB 2.0.5` CMB engine (`origin_showdown.py`)**, quantum tunneling, zero-net-energy, Coleman–De Luccia & stochastic eternal inflation engine (`tunneling_eternal.py`), LQC holonomy bounce, 3-axis Bianchi-I, Ekpyrotic BKL & Mukhanov–Sasaki bounce engine (`quantum_bounce.py`), Hawking No-Boundary Wick-rotation, Wheeler–DeWitt, complex instanton & Picard–Lefschetz engine (`no_boundary.py`), 4D GR curvature & quantum-wall solver (`singularity_wall.py`), thermal FLRW clock-rewind engine (`clock_rewind.py`), Unified cross-scale orchestrator (`physics_bridge.py`), 5-scale varying-constants bridge (`varying_constants.py`) & 6-engine counterfactual habitability suite (`habitability.py`), core cosmological & early-CMB physics (`cosmology.py`), primordial inflation & 150-law symbolic discovery (`inflation.py`, `inflation_arena.py`), 63-net BBN (`bbn.py`), coupled CCBH solver (`ccbh.py`), Non-BH dark-sector & extended gravity solver (`dark_sector.py`), `(logA, n_s, alpha_s)` growth (`growth.py`), late-time symbolic discovery (`equation_discovery.py`), GWTC population engine (`gwtc_ccbh.py`), datasets (`datasets.py`), likelihoods (`likelihoods.py`), and Bayesian Evidence engine (`inference.py`).
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`–`exp15`: [`exp15_stage6_reality_check.py`](experiments/exp15_stage6_reality_check.py) completes **Stage 6 & the full 6-Stage `MISSION_SPINE.md`!**).
- `docs/` — Mobile-first Cosmic Origins learning PWA + interactive HTML simulators ([Stage 6 Reality Check](docs/toys/stage6_reality_check.html) · [Live Pages App](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage6_reality_check.html) · [Stage 5 Tunneling & Eternal](docs/toys/stage5_tunneling_eternal.html) · [Stage 4 Quantum Bounce](docs/toys/stage4_quantum_bounce.html) · [Stage 3 Hawking No-Boundary](docs/toys/stage3_no_boundary.html) · [Stage 2 Singularity Wall](docs/toys/stage2_singularity_wall.html) · [Stage 1 Rewinding Clock](docs/toys/stage1_rewinding_clock.html)).
- `results/` — Machine-readable JSON scorecards, publication plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 16 — Horizon III Phase 12 COMPLETE: 3-Telescope `CMB-SPA` & `SR_Best_1p` Physics!)

We upgraded Cosmic Engine to **ALL THREE** premier CMB observatories (**`Planck PR4 CamSpec-lite`** `6,413` unbinned multipoles, **`ACT DR6 lite`** Chile, **`SPT-3G D1 lite`** South Pole) + **ALL THREE** CMB lensing maps (**`ACT + Planck + SPT-3G MUSE`**, `1.59%` precision, `63.7σ`!), stress-tested Cycle 15's discoveries **completely blind**, and derived the fundamental physics of **`SR_Best_1p`** (`X(z) = p₀^z (1+z)^{-(1+z)}`) ([`src/cmb_spa.py`](src/cmb_spa.py) · [`src/sr1_physics.py`](src/sr1_physics.py) · [`exp17`](experiments/exp17_cmb_spa_and_sr1_physics.py) · **[Interactive Phase 12 Simulator](https://rbrossiii-lang.github.io/cosmic-engine/toys/phase12_cmb_spa_and_sr1.html)** / [repo copy](docs/toys/phase12_cmb_spa_and_sr1.html)).

### 1. Multi-Telescope `CMB-SPA` & `SR_Best_1p` Physics Arena (`results/exp17_cmb_spa_and_sr1_physics/`)

| Test / Model | Suite / Data | Key Quantitative Result | Core Verdict |
| :--- | :--- | :--- | :--- |
| **Blind Unseen Prediction** | Cycle 15 `PR3` → 4 New | **`SR_Best_1p` `-19.22`** (`CamSpec -3.81`, `ACT -7.51`, `SPT -3.10`, `APS -4.80`) | Sweeps every unseen telescope! **`SR_Best_0p` fails (`+6.24`)** |
| **`CamSpec_PR4L` (6,413 bins)** | PR4 + `PR4L` + `DESI2` + `CC` + `Dov` | **`SR_Best_1p`: `Δχ² = -12.98`, `Δln Z_IS = +3.81 ± 0.22` (`45:1`!)** | Beats `w0waCDM` (`+0.38`) by **`31:1`**; `p₀ = 4.072`, `τ = 0.0499` |
| **`CMB_SPA` (ALL 3 + 3 Lens!)** | `PlanckCut+ACT+SPT+APS` + `Dov` | **`SR_Best_1p`: `Δχ² = -17.89` (`4.23σ`), `Δln Z_Lap = +6.58` (`720:1`!)** | Beats `w0waCDM` by **`-2.14` χ²** (1 fewer p!); IS `+6.46 ± 0.36` |
| **4-Way `CMB-SPA` Sweep** | `No SN` / `PP` / `Dov` / `U3` | **`No SN +5.05` (`156:1`!)**, `PP +5.65`, `Dov +6.58`, **`U3 +7.68` (`2,165:1`!)** | **Even deleting all SNe**, `Δχ² = -13.93` (`3.73σ`)! |
| **`A_L` Evaporates!** | `PR3 → CamSpec → P-ACT → SPA` | **`1.174 → 1.115 → 1.052 → 1.047 ± 0.047` (`+1.00σ`!)** | `A_L` vanishes, yet `SR_Best_1p` grows **46% stronger** (`-16.71` w/ free `A_L`)! |
| **Neutrino Squeeze (`Σm_ν`)** | vs. `0.059 eV` NO floor | `SPA ΛCDM`: `0.0% > NO` (`Δχ²=-6.52` at 0) → **`SR1`: `26.4%` (`<0.078 eV`, `+5.35 ln Z`)** | Rescues NO across **PR3 (`54%`), CamSpec (`47%`, `+2.26`), SPA (`26%`, `+5.35`)**! |
| **Stirling & Physical Cousins** | `CMB_SPA` (all 1p vs `SR1`) | **`β = 1.019 ± 0.226` (`0.08σ` from 1!)**; `Poisson +4.26`, `Gauss +3.57`, `RVM +1.29` | `X(∞) = 1/p₀` de Sitter (**no Big Rip**); `w_true=-0.75` gives **100% `Q>0`** DM→DE |
| **Scalar-Tensor & Red-Team** | `lmax=6505, lp=3` + `LLR/BBN` | `6505 vs 4250`: `ΔΔχ² = 0.0037`; unscreened `G(t)` **fails LLR `4.2×`** | `CMB_SPA +6.46` clears `ln(341)=5.83` (`+0.63`); `n_s → 0.9651` (`R²`!) |

### 2. Visual Atlas (`results/exp17_cmb_spa_and_sr1_physics/`)
[`fig1_blind_and_multitelescope_arena.png`](results/exp17_cmb_spa_and_sr1_physics/fig1_blind_and_multitelescope_arena.png) · [`fig2_AL_and_neutrino_squeeze_across_telescopes.png`](results/exp17_cmb_spa_and_sr1_physics/fig2_AL_and_neutrino_squeeze_across_telescopes.png) · [`fig3_sr1_fundamental_physics_and_cousins.png`](results/exp17_cmb_spa_and_sr1_physics/fig3_sr1_fundamental_physics_and_cousins.png) · [`fig4_cross_survey_ns_inflation_and_desi3_forecast.png`](results/exp17_cmb_spa_and_sr1_physics/fig4_cross_survey_ns_inflation_and_desi3_forecast.png)

---

<details>
<summary><b>Cycle 15 Archive (Horizon III Phase 10: Full-Sky Exact `CAMB` Boltzmann Arena — `PR3 plik_lite` + `PR4` Lensing)</b></summary>

- **Full-Sky `PR3 plik_lite_v22` (`-1.7e-13` vs. Cobaya) + `PR4` Lensing + `ISW`:** **`SR_Best_1p`** hit **`Δln Z_IS = +3.89 ± 0.13` (`49:1` on Dovekie; `No SN +1.92`, `PP +2.64`, `U3 +4.87`)**, rescued `Σm_ν` (`0.0% → 54.2%` > `0.059 eV`, `+3.51 ln Z`), softened `A_L` `1.174 → 1.113`, and beat `ΛCDM` in `TE` (`-5.85`, `A_L = 0.921`); `SR_Best_0p` `+3.05`, `DS_Noon_Thawing` `+1.97`, `w0waCDM` `+1.04`. ([Phase 10 Simulator](https://rbrossiii-lang.github.io/cosmic-engine/toys/phase10_full_sky_cmb.html) · [`results/exp16_full_cmb_boltzmann_arena/`](results/exp16_full_cmb_boltzmann_arena/))

</details>

---

<details>
<summary><b>Cycle 14 Archive (Cosmic Origin Mission Spine Stage 6: The Reality Check — A vs. B vs. C)</b></summary>

- **Exact `CAMB 2.0.5` vs. Planck R3 (`0.123%` median / `0.495%` max):** Falsified `Φ²` (`-42.54 ln Z`), `FLT N++` (`-999.94`), and `1F Ekpyrotic` (`-284,827`); on full modern data `C2 · CDL Open SYM0` led (`+5.98 ln Z`, `397:1`) over `A2 · HH SYM0` (`+3.55`), `B2 · LQC IR-cut SYM0` (`+3.33`), `C1 · CDL Open R²` (`+2.44`), and `B4b · 2F Ekpyrotic` (`+1.66`), while pure CMB flipped back to `R²` and `2,000` random skies gave low-$\ell$ `LEE p = 22.9%`. ([Stage 6 Simulator](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage6_reality_check.html) · [`results/exp15_stage6_reality_check/`](results/exp15_stage6_reality_check/))

</details>

---

<details>
<summary><b>Cycle 13 Archive (Cosmic Origin Mission Spine Stage 5: Theory C — Quantum Tunneling & Eternal Inflation)</b></summary>

- **Zero-Energy Birth & Vilenkin WDW:** Closed $S^3$ keeps `E_net = 0` (`2.84e-14` over 60 e-folds / `10^78×` growth; `3.22e-8` dyn `Starobinsky_R2` reheating); Vilenkin outgoing-wave WDW (`J_err = 1.51e-7`) flips Hawking (`-1.961` vs `+2.041`).
- **CDL Bubbles, Eternal Fractals & Red-Team:** `g = 0→2` drops `B_CDL = 963.5→516.8` (`shoot_res = 1.80e-7`); `Starobinsky_R2` eternal onset sits at `1.82e-13 rho_Pl` (`R_crit = 0.408`, `MC vs FP = 7.3%`); Red-Team flags `10^13.0×` Youngness Paradox, `exp10` open `Ω_k = +0.0030` (`N_in ≥ 63.04`), Vilenkin Planck bias `10^9.18e11×`, & `BGV ≤ 7.391` e-folds. ([Stage 5 Simulator](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage5_tunneling_eternal.html) · [`results/exp14_tunneling_eternal_inflation/`](results/exp14_tunneling_eternal_inflation/))

</details>

---

<details>
<summary><b>Cycle 12 Archive (Cosmic Origin Mission Spine Stage 4: Theory B — The Quantum Bounce)</b></summary>

- **LQC Repulsive Trampoline & 4D Riemann:** `rho_crit = 0.4092 rho_Pl` (`t_B = 9.71e-45 s`), `K_max = 1,269 l_P^-4` (`1.86e142 m^-4`, `2.92e-7` err); gravity flips repulsive above `0.40 rho_c` & super-inflation above `0.50 rho_c`.
- **Bianchi-I LQC vs. Ekpyrotic BKL & Real CMB:** `Sigma=50` bounces w/ finite Weyl$^2$ (`146.7 l_P^-4`, `56.8×` density cap); Ekpyrotic `c=6` crushes shear `1.7e-100`; `N_inf = 67.5–69.0` places `ell_LQC = 7.5–33.6` in Planck's low-$\ell$ window (1-field Ekpyrotic `n_s = 3.11` fail), while Red-Team exposes `24.8×` $\gamma_{\rm BI}$ sensitivity and `8.08 μm` vs `8.86 km` BH overlap (`1.1e9×`). ([Stage 4 Simulator](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage4_quantum_bounce.html) · [`results/exp13_quantum_bounce/`](results/exp13_quantum_bounce/))

</details>

---

<details>
<summary><b>Cycle 11 Archive (Cosmic Origin Mission Spine Stage 3: Hawking's "No-Boundary" & Visual Explorer)</b></summary>

- **Smooth $S^4$ South Pole & Wheeler–DeWitt Tunneling:** `compute_4d_invariants_from_metric` confirms `K = 24 H^4` (`2.54e-6` err) down to $\tau = 0.05$, whereas even a `1%` cone pinch (`0.99`) spikes `94.3×` (`1.76M×` at `0.50`). `DOP853` WDW (`WKB <= 3.81e-16`) gives Hartle–Hawking `10^+10.77` vs Vilenkin `10^-13.53` at $\sigma = 14$.
- **Complex Instantons, Real `SPA+BK18+DESI2` & Picard–Lefschetz War:** Fuzzy instantons classicalize (`Im(b)/|b| <= 4.85e-16`), `Starobinsky_R2` (`S_dS = 2.12e12`, `r=0.0036`) & `SYM0_Arctan2` (`7.00e11`) pass `BK18` requiring $N \ge 63.85$ for `DESI2` flatness (`N -> 0` paradox `+2.70e12 ln P`), and FLT `N_++` gives runaway waves (`+1.00..+11.93`) vs HH `N_+-` Bunch–Davies (`-1.00..-11.93`, Cauchy `1.47e-13`). ([Stage 3 Simulator](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage3_no_boundary.html) · [`results/exp12_hawking_no_boundary/`](results/exp12_hawking_no_boundary/))

</details>

---

<details>
<summary><b>Cycle 10 Archive (Cosmic Origin Mission Spine Stage 2: Hitting the Singularity Wall & Interactive Simulator)</b></summary>

- **4D Riemann Blow-Up & Raychaudhuri Trap:** Kretschmann `K` explodes **`5.726e+245×`** (`tide_proton = 2.425e72 m/s^2`, `9.56e-8` precision), while `Milne` gives `K = 8.31e-15` (`0`) and pure radiation hides `R ~ 0`. Real `DESI2+Planck+CC+PP` flips SEC at `z_SEC = 0.668`, shear `sigma^2 ~ a^-6` accelerates collapse by `-4.04 Gyr` (`0` bounces), and BBN-safe `1e-22` triggers `Weyl^2 = 1.16e139 m^-4`.
- **Chronological 8 Quantum Walls & Real `BK18`/BGV:** Horizon = Wave (`4.624e-43 s`, `8.58 t_P`, `924 bits`) breaks `50×` before `rho = rho_P` (`9.313e-45 s`); `SPA+BK18+DESI2` (`r < 0.0349`) caps plasma at `1.74e-12 rho_P` (`t_re >= 7.06e-39 s`), yet BGV (`<= 7.391` e-folds for Earth) still proves a past boundary. ([Stage 2 Simulator](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage2_singularity_wall.html) · [`results/exp11_singularity_wall/`](results/exp11_singularity_wall/))

</details>

---

<details>
<summary><b>Cycle 9 Archive (Cosmic Origin Mission Spine Stage 1: Rewinding the Clock & Interactive Simulator)</b></summary>

- **Precision Engine Audit (`CAMB 2.0.5` & `PRyMordial`):** `t0 = 13.7972` vs `13.7969 Gyr` (`+0.0023%`), `chi_obs = 46.162 Gly` (`0.00014%`), BBN `T(t) <= 0.234%`, `d ln a/d ln t`: `0.5008 -> 0.6619 -> 0.9505` with turnaround at `z_acc = 0.624`.
- **Real-Data Age & Fingertip Myth:** `DESI2 + Planck + CC + Pantheon+` yields **`13.751 (+0.016/-0.014) Gyr`** (`z_acc = 0.663`), while No-DE kills `13.5 Gyr` stars (`EdS = 9.677 Gyr`, `Open = 11.665 Gyr`, Zero-CMB `chi2 = 1600.6 vs 26.90`). `1 cm` fingertip holds **`5.70e80`** causal patches and closed volume is `>= 4,390×` obs (`95% CL`), while constant-$g_*$ overpredicts `T` by **`3.004×`**. ([Stage 1 Simulator](https://rbrossiii-lang.github.io/cosmic-engine/toys/stage1_rewinding_clock.html) · [`results/exp10_rewinding_the_clock/`](results/exp10_rewinding_the_clock/))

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

