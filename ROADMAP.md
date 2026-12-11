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

## Phase 4 — The Black Hole Connection (CCBH + LIGO/Virgo/KAGRA) *(STAGED FOR CYCLE 3)*
- [x] **GWTC Data Staged (Cycle 2 Prep):** Fetched and deduplicated **273 confident Binary Black Holes** (`GWTC-2.1` through `GWTC-5.0`, plus `391` total GWTC events) into `data/ligo/gwtc_confident_summary.csv` (`scripts/fetch_gwtc_catalogs.py`), catching O3 vs O4 cosmology & FAR threshold shifts.
- [ ] **CCBH Cosmology Engine:** Implement Cosmologically Coupled Black Hole (CCBH, $M \propto a^k$) baryon-consumption expansion physics (`Ahlen et al. / Croker et al. 2025`, Trinca vs Madau star formation rate density $\psi(z)$) and test against DESI DR2 + Planck CMB + SNe + Cosmic Chronometers ($\ln Z$ vs $\Lambda$CDM and $w_0 w_a$CDM!).
- [ ] **LIGO/Virgo/KAGRA Multi-Messenger Population Test:** Reconstruct detector-frame to source-frame masses under alternative cosmologies + test whether observed GWTC-2.1–GWTC-5.0 BH mass-vs-redshift distributions permit or falsify $M \propto a^k$ ($k \approx 3$ vs $k = 0$) coupling!
- [ ] **Pulsar / Neutrino Mass Cross-Check:** Test CCBH predictions for cosmic baryon survival fraction $\omega_b / \omega_b^{\text{proj}}$ and positive neutrino mass bounds $\sum m_\nu$.

## Phase 5 — Autonomous Equation Discovery & Publishable Synthesis
- [ ] Build an automated **Symbolic / Parametric Equation Discovery Engine** that invents, screens, and scores novel dark-energy & modified-gravity expansion laws $E(z)$ / $w(a)$ across all 7 cosmic probes using out-of-sample cross-validation and full Bayesian Evidence $\ln Z$.
- [ ] Automatically run synthetic null-universe & jackknife red-team batteries on any winning discovered law.
- [ ] Produce a fully reproducible **Synthesis Technical Report** + interactive visual explorer summarizing every verified finding, every falsified theory, and open anomalies.
