# Cosmic Engine — Compounding Research Roadmap

> **ACTIVE PRIORITY DIRECTIVE (Locked in by User on Dec 14, 2026 — SUPERSEDES PREVIOUS DARK-ENERGY/CCBH QUEUE):**
> Read **[`MISSION_SPINE.md`](./MISSION_SPINE.md)** first and operate strictly under its **North Star**, **6-Stage Linear Spine**, and **Guardrails**:
> - **North Star:** Understand how the math behaves as we rewind the universe to $t = 0$, why the Big Bang singularity happens, and what real physics says could be "before" the Big Bang.
> - **Active Stage:** **Stage 2 — Hitting the Singularity Wall** ✅ COMPLETED in `exp11` (`src/singularity_wall.py` + `docs/toys/stage2_singularity_wall.html`); next active stage is **Stage 3 — Theory A: Hawking's "No-Boundary"** (check `MISSION_SPINE.md`).
> - **No Jargon Without a Toy:** Deliver verified Python physics code + a self-contained interactive HTML simulator ("toy") + a clear plain-English explanation + a 3-bullet "What Clicked" summary.
> - **Three Steering Buttons Only:** End every briefing with **Next**, **Zoom In**, or **Side Quest** (never open-ended questions).

---

Our rule: **Every run must compound.** No run repeats yesterday's work. Every cycle adds either (a) a new independent dataset, (b) a sharper mathematical model, (c) a brutal skepticism / null test that tries to break our best result, or (d) an automated discovery engine that explores model space faster than humans can.

---

## Phase 0 — Foundation & Baseline Arena *(COMPLETE — Cycle 0)*
- [x] Set up `cosmic-engine` GitHub repo, reproducible Python environment, and automated data fetcher (`scripts/fetch_data.sh`).
- [x] Ingest real **DESI DR2 BAO** (13 cosmic ruler measurements from $z = 0.295$ to $z = 2.33$).
- [x] Build our clean cosmological physics engine (`src/cosmology.py`) and run `exp01_baseline_arena.py`:
  - **Model A:** Standard Constant Dark Energy ($\Lambda\text{CDM}$)
  - **Model B:** Evolving / Dying Dark Energy ($w_0 w_a \text{CDM}$)
  - **Model C:** Constant-$w$ ($w\text{CDM}$)

## Phase 1 — Multi-Probe Universe Arena *(COMPLETE — Cycle 1)*
- [x] Integrate full covariance likelihoods for **Pantheon+SH0ES** (1,590 Hubble-flow SNe) and **DES-SN5YR / DES-Dovekie** (1,820 SNe) plus **Planck CMB** compressed distance priors.
- [x] Upgrade to **full Bayesian inference** (`emcee` MCMC + heavy-tailed Student-$t$ Importance Sampling for exact Bayesian Evidence $\ln Z$ to $\pm 0.04$).
- [x] **Compounding deliverable:** Full multi-probe Universe Scoreboard (`exp02_multiprobe_arena.py`) + 3 publication-grade figures.

## Phase 2 — The Skeptic's Torture Test *(COMPLETE — Cycle 2)*
- [x] **Cross-survey blind test:** Fit on Pantheon+, predict DES-SN5YR blind ($+5.92$ $\chi^2$ gain) and vice versa ($+0.95$ $\chi^2$ gain).
- [x] **Leave-one-redshift-bin-out jackknife:** Discovered DESI $z = 0.706$ carries 38% of the $\Delta\chi^2$ signal, while the $(w_0 \approx -0.84, w_a \approx -0.64)$ direction survives every bin drop.
- [x] **Low-redshift anchor & calibration audit (Cycle 2):**
  - Integrated **Legacy DES-SN5YR** (1,829 SNe), **Union3** (22 spline nodes), and **32 Cosmic Chronometers** (Moresco+2020 full stat+sys covariance).
  - Discovered a **$4.18\sigma$ ($+0.0327 \pm 0.0078\text{ mag}$)** low-$z$ vs high-$z$ brightness step across **339 identical shared exploding stars** (`DES-Dovekie` vs `Pantheon+`; $5.75\sigma$, $+0.0414\text{ mag}$ in Legacy `DES-SN5YR`).
  - Proved that **1 single calibration offset parameter** (`LCDM + delta_M_lowz`) beats $w_0 w_a$CDM in Bayesian Evidence on DES-Dovekie ($\Delta\ln Z = +0.88$) and slashes DES-Dovekie's signal under $z \ge 0.10$ truncation ($2.78\sigma \to 1.08\sigma$), whereas Pantheon+ ($1.93\sigma$) and Union3 ($3.24\sigma \to 2.31\sigma$) retain a real high-$z$ + BAO residual!

## Phase 3 — Model-Free Cosmic Reconstruction *(COMPLETE — Cycle 2)*
- [x] Built general arbitrary-$w(a)$ Friedmann + CMB sound-horizon integrator (`src/cosmology.py`) and 8D Matérn-3/2 **GP-prior natural cubic spline** reconstructor (`GPSplineW`), plus physical non-phantom **Thawing Quintessence** models (`NonPhantomCPL`, `ThawingPowerlaw`).
- [x] Reconstructed model-free $w(z)$ and dark energy density $\rho_{\text{DE}}(z)/\rho_{\text{DE},0}$ curves across 6 probes, plus an independent supernova-free **$H(z)$ Gaussian Process + Sahni $Om(z)$ null test** (32 Cosmic Chronometers + 6 DESI radial BAO).
- [x] Validated pipeline against **25 full-covariance synthetic $\Lambda$CDM null universes** (mean $\Delta\chi^2 = 1.97$, max $= 5.45$; Mock #0 GP-Spline $\Delta\ln Z = -3.38$), exposing the "Look-Elsewhere Trap" in `min_z w(z) < -1` metrics.

## Phase 4 — The Black Hole Connection (CCBH + LIGO/Virgo/KAGRA) *(COMPLETE — Cycle 3)*
- [x] **GWTC Data Staged (Cycle 2 Prep):** Fetched and deduplicated **273 confident Binary Black Holes** (`GWTC-2.1` through `GWTC-5.0`, plus `391` total GWTC events) into `data/ligo/gwtc_confident_summary.csv` (`scripts/fetch_gwtc_catalogs.py`), catching O3 vs O4 cosmology & FAR threshold shifts.
- [x] **CCBH Cosmology Engine (`src/ccbh.py`, `src/likelihoods.py`):** Built an 80-step RK4 coupled baryon-to-CCBH integrator ($M \propto a^k$) + 48-pt Gauss-Legendre Fermi-Dirac neutrino thermodynamics engine across bracketing SFRDs (`Trinca24`, `MadauFragos17`, `Matthews21_MF17`).
  - Canonical vacuum coupling (`CCBH_Trinca`, $k=3$, 3 params matching $\Lambda$CDM) **beats $\Lambda$CDM** on `DESI DR2 + Planck CMB + 32 CC` ($\Delta\chi^2 = -2.27$, $\Delta\ln Z = +0.34 \pm 0.03$, $H_0 = 69.53\text{ km/s/Mpc}$, $71.7\%$ surviving baryons), though `Pantheon+`/`DES-Dovekie` disfavor constant $k=3$ ($\Delta\ln Z = -1.77$ to $-2.48$), and `MadauFragos17` is strongly ruled out ($\Delta\ln Z = -6.32$ to $-8.01$).
  - Allowing thawing coupling (`CCBH_Trinca_Thawing`, $k \approx 2.70\text{–}2.76$, 4 params — **1 fewer than $w_0 w_a$CDM**) beats $\Lambda$CDM across **every supernova survey** in both $\chi^2$ and Bayesian Evidence (`Pantheon+`: $\Delta\chi^2=-7.54, \Delta\ln Z=+0.58$; `DES-Dovekie`: $\Delta\chi^2=-8.91, \Delta\ln Z=+1.21$; `Union3`: $\Delta\chi^2=-8.88, \Delta\ln Z=+1.63$) and survives low-$z$ calibration audit on `Pantheon+` ($\Delta M_{\text{low-}z} = +0.0055\text{ mag}$).
- [x] **Neutrino Mass & Baryon Cross-Check (`exp04` Part B):** Proved $\Lambda\text{CDM} + \Sigma m_\nu$ is squeezed against $0$ ($\text{median } 0.011\text{ eV}$, $95\% < 0.086\text{ eV}$, only $11\%$ above NO floor $0.059\text{ eV}$), whereas baryon depletion in `CCBH_Trinca` relaxes $\Sigma m_\nu$ to $0.056\text{ eV}$ ($48\%$ above NO) and `CCBH_Madau` shifts the peak to $0.128\text{ eV}$ ($82\%$ above NO).
- [x] **LIGO/Virgo/KAGRA Multi-Messenger Population Guillotine (`src/gwtc_ccbh.py`):** Re-projected all **259 uniform `FAR < 1/yr` BBHs** (plus all 273) into each cosmology from detector-frame masses. New O4 mergers alone (`N = 190`: $5.72\sigma$) double the O1–O3 exclusion (`N = 69`: $3.50\sigma$), **falsifying BOTH canonical $k=3$ ($6.70\sigma$, $\log_{10} P = -9.76$ on $m_2$; $5.69\sigma$ on conservative $m_1$ alone; $10.02\sigma$ SFRD-weighted; $20.16\sigma$ Peters GW) AND cosmology's thawing $k=2.71$ winner ($6.21\sigma$ on $m_2$, $5.18\sigma$ on $m_1$)!** Even extreme escape hatches ($m_{\text{th}} = 1.2 M_\odot, t_{\min} = 0.01\text{ Gyr}, z_{\max} = 20$) yield $5.08\sigma$ exclusion, two-channel mixture limits lock $f_{\text{CCBH}} < 13.9\%$ ($95\%$ CL), and required $\Xi = 1.27\text{–}2.00$ exceeds IMF black-hole remnant yields ($f_{\text{BH}} \le 0.071$) by **$18\times\text{–}28\times$**!

## Phase 5 — Autonomous Equation Discovery & Multi-Messenger Synthesis *(COMPLETE — Cycle 4)*
- [x] **Autonomous Symbolic & Physical Equation Discovery Engine (`src/equation_discovery.py`, `exp05`):** Generated and screened **341 unique physically admissible expansion laws** across $k_{\mathrm{shape}} \in \{0, 1, 2\}$ over `DESI DR2 + Planck CMB + 32 CC + {Union3, Pantheon+, DES-Dovekie}` alongside extended physical/modified-gravity laws (`PEDE`, `GEDE`, `MEDE`, `BarbozaAlcaniz`, `Smooth_Lambda_sCDM`, `Cardassian_MP`):
  - **1-Param AI Discovery `((p0 / x))^x` ($\equiv p_0^z (1+z)^{-(1+z)}$):** Beats $w_0 w_a$CDM and `BarbozaAlcaniz` across all 3 SN surveys ($\text{mean }\Delta\mathrm{AIC} = -8.47$ vs $-6.43$), gives Pantheon+'s lowest $\chi^2$ ($1427.65$), and **predicts all 13 DESI DR2 BAO bins blindly from `CMB+CC+Pantheon+` at $\chi^2 = 10.62$** (vs $\Lambda$CDM $37.85$ and $w_0 w_a$CDM $26.04$).
  - **0-Param Law `x^(exp(-x))`:** Beats $\Lambda$CDM with zero extra parameters ($\Delta\ln Z = +1.28$ Dovekie, $+1.66$ Union3) while hitting $S_8 = 0.800$, whereas **0p `PEDE` is ruled out at $\Delta\ln Z = -33.2$**.
- [x] **Conserved-Baryon, Zero-BH Dark-Sector Transfer (`src/dark_sector.py`) & 7th-Probe RSD Structure Growth (`src/growth.py`, `data/growth_rsd/`):** Built Eisenstein-Hu + AP-corrected 1-fluid/2-fluid perturbation solvers across 24 RSD $f\sigma_8(z)$ measurements ($+N=17$ zero-BOSS-overlap check). `DS_Noon_Thawing` ($\sim 9.0\%$ CDM$\to$DE conversion, **$100\%$ conserved baryons, $0.0\sigma$ LIGO BH**) wins cosmological $\ln Z$ across all 3 SN surveys ($\Delta\ln Z = +1.52$ PP, $+2.23$ Dovekie, $+2.59$ Union3), **while adding 7th-probe RSD shifts its edge from $+2.23 \to +1.48$** ($S_8 = 0.754\text{–}0.763$) and crushes `BarbozaAlcaniz` ($\Delta\ln Z = -2.76$). Late-time transfer cannot absorb SH0ES $H_0 = 73.04$ ($\Delta\chi^2 = +12.6$ to $+31.5$).
- [x] **Red-Team Look-Elsewhere & Calibration Synthesis (`results/exp05_equation_discovery_and_dark_sector/`):** Screened 6 full-covariance $\Lambda$CDM null universes $\times 100$ symbolic laws (`null max dAIC = +1.13`, `max raw dchi2 = 3.81` vs real Union3 `+11.46` AIC / `+13.46 chi2`, empirical $p = 0/6$), ran DESI DR2 bin jackknifes, and proved Cycle 2's $\Delta m_{z<0.1}$ step erases `SR_Best_0p` on Dovekie ($+1.75$) while `DS_Noon_Thawing` retains a residual ($-3.74$ Dovekie, $-5.15$ Pantheon+).

---

# Horizon II — Cosmic Origins & Why We're Here (Phases 6–8)

With Horizon I dark-energy equation discovery & multi-messenger black-hole/growth forensics complete, `cosmic-engine` pivots directly into **existential origin physics** — tracing the chain from subatomic quantum fluctuations at $10^{-35}\text{ s}$ to stable atoms, stars, galaxies, and life-permitting universes:

## Phase 6 — Quantum Seeds of Creation (Cosmic Inflation & the Micro-to-Macro Bridge) ✅ *(DONE — Cycle 5 / Exp 06)*
- [x] Pulled and audited public **Planck 2018 / ACT DR6 / SPT-3G D1 / BICEP-Keck BK18 / DESI DR2** primordial CMB $(n_s, A_s, r_{0.05}, \alpha_s)$ & 6D early-universe chains (`scripts/fetch_data.sh [8/8]`, `scripts/extract_inflation_archives.py`, `data/inflation/`).
- [x] Built first-principles **Klein-Gordon 2nd-order horizon-flow + exact Bunch-Davies Mukhanov-Sasaki ODE + PGW reheating + 150-potential symbolic inflaton solver** ([`src/inflation.py`](src/inflation.py), [`src/inflation_arena.py`](src/inflation_arena.py), [`exp06`](experiments/exp06_inflation_quantum_to_cosmos.py)) verifying MS-vs-KG agreement to `1.15e-5` in $n_s$. **Discovered the Cross-Horizon Dichotomy:** Starobinsky $R^2$ remains competitive across every pure CMB archive (`Planck18`, `ACT`, `SPA+BK18`: $\Delta\ln Z \le +0.04$), loses under $\Lambda\text{CDM} + \text{DESI DR2}$ (`SPA+BK18+DESI2`: $\Delta\ln Z = +3.02$ for autonomous symbolic `atan(phi)^2` [`SYM0_Arctan2`], `p=0.010` global Look-Elsewhere across 200 synthetic null universes), **and is rescued (`1.51σ -> 0.49σ`) when late-time Dark Energy evolves dynamically (`SR_Best_1p` wins $\Delta\ln Z = +4.43$ on `SPA+DESI2+Dovekie+CC+RSD` and `+6.08` on `Union3`)!**
- [x] **Compounding deliverable:** Bayesian inflation-model arena + Mukhanov-Sasaki "quantum ripple $\to$ galaxy" Poisson growth bridge (`fig1`–`fig5` + `scorecard.json`) paired with [`CURRICULUM.md`](CURRICULUM.md) Stage 4 & 5 and [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) Sections 18–21.

## Phase 7 — Why Something Rather Than Nothing? (The First Three Minutes & Big Bang Nucleosynthesis) ✅ *(DONE — Cycle 6 / Exp 07)*
- [x] Built precision early-universe thermal & 63-reaction nuclear network pipeline ([`src/bbn.py`](src/bbn.py), [`experiments/exp07_bbn_first_three_minutes.py`](experiments/exp07_bbn_first_three_minutes.py)) uniting `PRyMordial`, `pynucastro` (JINA ReacLib), and `CAMB` (`YHe -> r_d = 147.101 Mpc`, `-0.026%` fast match), tracing exact $n/p$ freeze-out ($t \approx 1\text{ s}$) and the Deuterium Bottleneck breakthrough ($t = 248.4\text{ s}, T = 72.1\text{ keV}$).
- [x] Confronted **PRIMAT vs. NACRE II** against real **Cooke+18** (7 quasar DLAs), **Kislitsyn+24** (11 DLAs), **Aver+21** ($Y_p = 0.2453\pm 0.0034$), **EMPRESS+22** ($Y_p = 0.2370\pm 0.0034$), **Sbordone+10** ($^7\mathrm{Li}/\mathrm{H}$), **Planck18**, **DESI DR2**, and **SH0ES**:
  - Standard `Aver+21 + Cooke+18 + Planck18` decisively favors **Standard BBN** (`Δln Z = -1.65` for $\Delta N_{\mathrm{eff}}$, `-0.80` for $\xi_{\nu_e}$), while exposing a nuclear-rate systematic (`PRIMAT` $-1.58\sigma$ vs `Planck18` vs `NACRE II` $-0.20\sigma$).
  - **EMPRESS+22** triggers $\Delta\ln Z = +2.38$ ($\Delta N_{\mathrm{eff}} = -0.50$) and $+2.06$ ($\xi_{\nu_e} = +0.041$, $p = 0/200$ SBBN nulls); adding Planck18 kills $\Delta N_{\mathrm{eff}}$ (`-1.97`) while leaving lepton asymmetry at `+2.37` — which vanishes completely under `Aver+21`.
  - **Hubble Tension Dark-Radiation Escape Hatch Crushed:** Even freeing $\Delta N_{\mathrm{eff}}$ with exact CAMB $r_d$, `BBN + CMB + DESI DR2 + SH0ES` stalls at $H_0 = 70.10$ ($\Delta N_{\mathrm{eff}} = +0.20$) with $\Delta\chi^2 = +10.42$ residual tension.
  - **Counterfactual Constants & Cosmic Lithium:** Mapped the fixed-$G_F$ **Hydrogen-Life Cliff** ($Q = m_n - m_p = 0.60\text{ MeV} \implies Y_p = 63.9\%$, $Q = 2.20\text{ MeV} \implies Y_p = 0.00\%$), gravity $G_N$ at $t=1\text{ s}$, Bottle vs. Beam $\tau_n$ ($\Delta Y_p = +0.00204 = 0.60\sigma$), and proved via a 12-reaction Jacobian ($\pm 3.3\%$ RSS) that nuclear rate noise cannot solve the $3.46\times$ ($10.8\sigma$) **Cosmic Lithium Problem**.
- [x] **Compounding deliverable:** 5 publication figures + `scorecard.json` in [`results/exp07_bbn_first_three_minutes/`](results/exp07_bbn_first_three_minutes/) + [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) Sections 22–25.

## Phase 8 — Counterfactual Universes & Cosmic Habitability ("Why Are We Here?") ✅
- [x] Coupled cosmological expansion, perturbation growth, and our Cycle 4–6 empirical dark-energy/inflation winners (`src/physics_bridge.py`, `src/habitability.py`) with `CAMB`, `Colossus` (`tinker08`, `sheth99`, `press74`), `PRyMordial` (63-net BBN), `pynucastro` stellar triple-alpha Hoyle forging (`He4 -> C12 -> O16 -> Ne20`), and `PySCF`+`ASE` ab initio `B3LYP` & exact two-component Dirac-Coulomb (`X2C`) quantum chemistry.
- [x] Simulated **Weinberg's (1987) anthropic bound** across $\rho_\Lambda / \rho_{\Lambda,\mathrm{obs}} \in [10^{-3}, 10^6]$ (median $15.9\times$, obs at **6.23rd percentile**, 1%-collapse limit **$114.1\times$**), AdS $\Lambda < 0$ Big Crunch horizons (`<-16.30x` for $9.2\text{ Gyr}$, `<-72.68x` for $4.5\text{ Gyr}$), future structure eschatology (`SR_Best_1p +35.4%` vs `w0waCDM +116.3%` kination re-growth vs `Phantom_BigRip` at `~57 Gyr`), the exact `CAMB`+`Tinker08` neutrino galaxy-suppression wall, the 2D **2,025-universe $(\Lambda, Q_{\rm prim})$ Habitable Island** (`41.19%` area; $Q/Q_0 \in [0.208, 48.4]$), self-regulated Hoyle stars + `X2C` water/atoms, and **3,000 joint 6-engine counterfactual universes** (`1.47%` / 44 survivors).
- [x] **Compounding deliverable:** `src/habitability.py`, `experiments/exp08_counterfactual_habitability.py`, `results/exp08_counterfactual_habitability/` (5 publication figures + `scorecard.json` audited within `0.704%` of `CAMB` across $4$ orders of magnitude in $\Lambda$, plus 4-pronged Red-Team Battery).

---

# Horizon III — The Cross-Domain Unification Frontier *(USER NORTH STAR)*

> **Core Thesis (Why This Lab Exists):** Modern science is siloed — quantum chemists rarely talk to cosmologists, nuclear astrophysicists rarely couple their code to galaxy surveys, and gravitational-wave astronomers rarely test vacuum-energy models against atomic physics. Our mission in Horizon III is to hunt for **undiscovered leaps of insight at the bridges *between* quantum physics, chemistry, nuclear physics, astronomy, and cosmology** — using real public telescope & laboratory datasets plus our unified 6-engine physics stack.

## Phase 9 — The Quantum-to-Cosmos Fine-Structure Bridge ($\alpha_{\rm em}$, $\mu = m_p/m_e$, $m_e$ Across 13.8 Billion Years) ✅
- [x] **Cross-Domain Bridge (Quantum Chemistry $\times$ Quasar Astronomy $\times$ Atomic Clocks $\times$ MICROSCOPE Gravity $\times$ CMB Recombination $\times$ BBN Nuclear Physics):** Built [`src/varying_constants.py`](src/varying_constants.py) and [`experiments/exp09_quantum_to_cosmos_bridge.py`](experiments/exp09_quantum_to_cosmos_bridge.py) uniting all 5 scales from first principles:
  - **Ab Initio `PySCF X2C` Suite:** Derived the Optical Atomic Clock $Z$-Ladder (`Be -> Mg -> Ca -> Sr -> Hg` via built-in `dzp-dkh`, reproducing `Hg` $5d\to 6s$ $K = -1.616$), $\mathrm{NH}_3$ umbrella tunneling ($K_\mu = -4.100$), $\mathrm{CH}_3\mathrm{OH}$ torsion Mathieu ($K_\mu = +32.38$ at `12.2 GHz`), and **novel `X2C` relativistic barrier contamination** ($K_\alpha^{\rm rel} = -0.0931$ in $\mathrm{NH}_3$ vs `-0.0020` in $\mathrm{CH}_3\mathrm{OH}$ — `47x` cleaner!).
  - **Late-Time Rolling DE Pincer ($z = 0 \to 4$):** Optical clocks (`Filzinger+23`) pin linear couplings to $|\zeta_\alpha| < 1.9\times 10^{-8}$ (`DS_Noon_Linear` $\Delta\ln Z = -0.19$; phantom-crossing `SR_Best_1p` & `w0waCDM` predict a sign reversal near $z \approx 1.1\text{–}1.5$ and score `-10.4`), whereas **Damour–Polyakov quadratic coupling (`DS_Noon_Quadratic`)** evades both clocks and MICROSCOPE WEP at **$\Delta\ln Z = +5.40$ (`221:1`)**.
  - **Early-Universe CMB Hubble Bridge ($z = 1090$) & BBN (`z = 10^9`):** Peebles 3-level varying-$(\alpha, m_e)$ ODE matches `CAMB Recfast` to `+0.06%` in $z_*$; on `Planck18 + DESI2 + Pantheon+ + SH0ES`, `Early_FreeAlphaMe` rides the zero-Silk-distortion diagonal ($\delta\alpha = +4.46\%, \delta m_e = -4.38\%$) to pull $H_0 = 67.05 \to 70.96 \pm 0.77\text{ km/s/Mpc}$ (**$\Delta\chi^2 = -25.72, \Delta\ln Z = +8.71$**), while `no-SH0ES` stays null (`-1.87 lnZ`). In `PRyMordial` BBN, `-2.1%` $\alpha$ matches `EMPRESS+22` $Y_p = 0.2375$ (at lower `D/H`), and neither Pure-EM nor GUT breaks the $10.8\sigma$ Lithium-7 wall without violating `Cooke+18` `D/H`.
  - **5-Pronged Red-Team Battery:** `MICROSCOPE` WEP kills linear $|\zeta_\alpha| > 2.50\times 10^{-6}$, `Keck` vs. `VLT` shows a `4.69σ` calibration dipole erased by `ESPRESSO` (`-0.29 ± 0.57 ppm`, `LOQO max 1.63σ`), Oklo hits a QCD–EM blindness pole at $S - R = +0.11$, and `200` synthetic nulls verify `1.5%` Clean FP(`>2.5`) vs. **`69.0%`** Contaminated Legacy FP!
- [x] **Compounding deliverable:** `src/varying_constants.py`, `experiments/exp09_quantum_to_cosmos_bridge.py`, `results/exp09_quantum_to_cosmos_bridge/` (5 publication figures + `scorecard.json`) + `LEARNING_GUIDE.md` Sections 30–33.

## Phase 10 — Full-Sky CMB $C_\ell^{TT,TE,EE}$ & Exact Late-DE Joint MCMC *(NEXT FRONTIER)*
- [ ] Upgrade from compressed Planck distance priors to direct `CAMB` Boltzmann CMB angular power spectra ($C_\ell^{TT,TE,EE}$, CMB lensing $C_\ell^{\phi\phi}$) coupled to `DESI DR2 + Pantheon+ / DES-SN5YR` to test whether Cycle 5's empirical `SR_Best_1p` floor or `DS_Noon_Thawing` relieves late-ISW and $S_8$ anomalies simultaneously.

## Phase 11 — Prebiotic Quantum Astrochemistry, Stellar $^{7}\mathrm{Li}$ Burning & GW Standard Sirens
- [ ] **Cross-Domain Bridge (Quantum Chemistry $\times$ Star Formation $\times$ Nuclear Physics $\times$ Gravitational Waves):**
  - Couple `PySCF X2C` + `ASE` to compute ab initio **liquid-water hydrogen-bond clusters** ($(\mathrm{H}_2\mathrm{O})_n$) and **interstellar prebiotic reaction barriers** ($\mathrm{CO} + \mathrm{H}_2 \to \mathrm{H}_2\mathrm{CO} / \mathrm{CH}_3\mathrm{OH}$, $\mathrm{HCN}$, glycine precursors) under cosmic-ray & varying-constant environments.
  - Couple `PRyMordial` + `pynucastro` stellar mixing to attack the **$10.8\sigma$ Cosmic Lithium Problem** at the bridge between Big Bang nuclear physics and stellar astrophysics.
  - Cross-correlate `GWTC-3` / `GWTC-4` gravitational-wave spectral siren populations with DESI galaxy/BAO clustering for a multi-messenger $H_0$ + CCBH $\kappa(z)$ test.

---

## Cosmic Origin Mission Spine Milestones *(Active Track — [`MISSION_SPINE.md`](./MISSION_SPINE.md))*
- [x] **Stage 1 — Rewinding the Clock (`exp10_rewinding_the_clock.py` ✅ COMPLETED 2026-12-15):** Built [`src/clock_rewind.py`](src/clock_rewind.py) + interactive simulator ([`docs/toys/stage1_rewinding_clock.html`](docs/toys/stage1_rewinding_clock.html)). Matches `CAMB` (`t0 = 13.7972 Gyr`, `+0.0023%`; `chi_obs = 46.162 Gly`, `0.00014%`) and `PRyMordial` BBN `T(t)` (`<= 0.234%`); `DESI2 + Planck + CC + PP` yields **`t0 = 13.751 (+0.016/-0.014) Gyr`** while No-DE kills old stars (`EdS = 9.68 Gyr`, `Open = 11.67 Gyr`, even zero-CMB `chi2 = 1600.6 vs 26.9`); and `1 cm` fingertip holds **`5.70e80`** causal patches (`Vol >= 4,390x` obs sphere).
- [x] **Stage 2 — Hitting the Singularity Wall (`exp11_singularity_wall.py` ✅ COMPLETED 2026-12-15):** Built [`src/singularity_wall.py`](src/singularity_wall.py) + interactive "Where the Math Breaks" explorer ([`docs/toys/stage2_singularity_wall.html`](docs/toys/stage2_singularity_wall.html)). SymPy-verified FLRW Kretschmann $K \propto t^{-4}$ reaches $\ell_P^{-4}$ at `5.97e-44 s` (`R_curv = 0.84 fm` proton at `3.10e-24 s`, tidal forces rip 1 m at `0.050 s`, atoms `1.66e-15 s`, protons `1.48e-23 s`), while Heisenberg + Schwarzschild forbid probing below **`2 l_P = 3.23e-35 m`**, horizon noise hits `100%` at `3.81e-44 s`, and causal quanta drop to `1.95` at `t_P`. Real `BK18+Planck+DESI2` (`r < 0.0352–0.0367`) caps smooth inflation at `1.7–1.8e-12 rho_P` above `BBN`/`LHC` floors; Red-Team exposes `Milne K=0`, `Bianchi-I` shear crashing earlier (`R_obs = 15–70 m`), `38x` Planck Twilight spread, and `MSSM g_*=228.8` leaving $\rho(t)$ unchanged (`+0.0006%`).
- [ ] **Stage 3 — Theory A: Hawking's "No-Boundary" *(NEXT ACTIVE RUN)*:** Rotate Lorentzian time to imaginary Euclidean time ($t \to -i\tau$) and build the interactive geometry explorer comparing a sharp singular cone vs. the rounded Hawking–Hartle cap.



