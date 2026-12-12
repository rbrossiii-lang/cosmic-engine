# Cosmic Engine — Compounding Research Roadmap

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

## Phase 5 — Autonomous Equation Discovery & Publishable Synthesis *(NEXT FRONTIER)*
- [ ] Build an automated **Symbolic / Parametric Equation Discovery Engine** that invents, screens, and scores novel dark-energy, thawing-potential, & dark-sector energy-exchange laws $E(z)$ / $w(a)$ / $Q(a)$ (preserving stellar BH mass invariance!) across all cosmic probes using out-of-sample cross-validation and full Bayesian Evidence $\ln Z$.
- [ ] Specifically test whether **non-BH interacting dark-sector coupling** (matter $\to$ dark energy transfer without astrophysical stellar-mass coupling $M \propto a^k$, which reproduced Cycle 3's cosmological wins!) survives both $H_0$ priors, growth/neutrino-mass constraints, and synthetic null-universe & jackknife red-team batteries.
- [ ] Produce a fully reproducible **Synthesis Technical Report** + interactive visual explorer summarizing every verified finding, every falsified theory, and open anomalies.

---

# Horizon II — Cosmic Origins & Why We're Here (Phases 6–8)

Once Phase 5 wraps up dark-energy equation discovery, `cosmic-engine` pivots directly into **existential origin physics** — tracing the chain from subatomic quantum fluctuations at $10^{-35}\text{ s}$ to stable atoms, stars, galaxies, and life-permitting universes:

## Phase 6 — Quantum Seeds of Creation (Cosmic Inflation & the Micro-to-Macro Bridge)
- [ ] Pull public **Planck / ACT / SPT** primordial CMB power-spectrum constraints ($n_s, A_s, r, \alpha_s$) combined with **DESI** large-scale structure measurements.
- [ ] Build a primordial inflation solver testing competing quantum-field creation models (**Starobinsky $R^2$**, hilltop, natural, $\alpha$-attractors) — quantifying how subatomic quantum vacuum jitters in the first $10^{-35}$ seconds stretched into every galaxy in the sky.
- [ ] **Compounding deliverable:** Bayesian inflation-model scorecard + visual "quantum ripple $\to$ galaxy" map paired with [`CURRICULUM.md`](CURRICULUM.md) Stage 4 & 5.

## Phase 7 — Why Something Rather Than Nothing? (The First Three Minutes & Big Bang Nucleosynthesis)
- [ ] Build a quantitative early-universe thermal & nuclear reaction network solver tracking light-element synthesis ($\mathrm{D}/\mathrm{H}$, $^4\mathrm{He}$ yield $Y_p$, effective neutrino species $N_{\mathrm{eff}}$, baryon-to-photon ratio $\eta_{10}$).
- [ ] Confront the solver against real primordial quasar absorption spectra and Planck CMB baryon-density bounds, probing the razor-thin physical window required to forge stable atoms without turning the whole cosmos into dead helium or pure hydrogen.
- [ ] **Compounding deliverable:** Early-universe element-forging scorecard & sensitivity test on fundamental nuclear/cosmic constants.

## Phase 8 — Counterfactual Universes & Cosmic Habitability ("Why Are We Here?")
- [ ] Couple our cosmological expansion, perturbation growth, and dark-energy equation engine with Press–Schechter halo-collapse and cosmic star-formation physics.
- [ ] Simulate thousands of **counterfactual universes** across $(\Lambda, \Omega_m, Q, \Sigma m_\nu, w(z))$ — directly testing **Weinberg's anthropic dark-energy bound** and mapping the exact physical island where galaxies can still collapse, stars can forge carbon and oxygen, and observers can emerge before runaway dark-energy expansion freezes the cosmos empty.
- [ ] **Compounding deliverable:** Interactive "Habitable Universe Map" + existential origin synthesis report connecting real telescope data to why we're here.

