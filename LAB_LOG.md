# Cosmic Engine — Lab Log

A chronological record of every autonomous research cycle. Each entry records: **Goal**, **What We Built/Ran**, **Hard Numbers**, **Skepticism / Null Check**, **Plain-English Lesson**, and **Next Compounding Step**.

---

## Cycle 0 — 2026-12-10 (Lab Initialization)
- **Goal:** Launch the `cosmic-engine` GitHub repository, verify compute/data access, ingest real DESI DR2 BAO data, and run our first baseline universe model comparison (`exp01_baseline_arena.py`).
- **Setup Verified:** 2 CPU cores, 7.8 GB RAM, 85 GB disk, Python 3.12 scientific stack (`numpy`, `scipy`, `matplotlib`, `pandas`, `emcee`, `dynesty`, `scikit-learn`, `astropy`).
- **Real Public Data Verified:**
  - DESI DR2 BAO (`CobayaSampler/bao_data/desi_bao_dr2`) — 13 cosmic ruler measurements ($z = 0.295$ to $2.33$).
  - Pantheon+SH0ES Supernovae (`PantheonPlusSH0ES/DataRelease`) — accessible.
  - DES-SN5YR / DES-Dovekie Supernovae (`des-science/DES-SN5YR`) — accessible.
- **Exp 01 Baseline Results (`experiments/exp01_baseline_arena.py`, DESI DR2 BAO alone):**
  - `LCDM` (2 params): $\chi^2 = 10.27$, AIC = 14.27, BIC = 15.40, $\Omega_m = 0.297$ (matches official DESI DR2 paper $\Omega_m = 0.2975 \pm 0.0086$!).
  - `wCDM` (3 params): $\chi^2 = 9.04$ ($\Delta\chi^2 = -1.23$), AIC = 15.04, BIC = 16.74, $w_0 = -0.91$.
  - `w0waCDM` (4 params): $\chi^2 = 5.62$ ($\Delta\chi^2 = -4.65$), AIC = 13.62, BIC = 15.88, $\Omega_m = 0.387, w_0 = -0.18, w_a = -2.72$.
- **Skepticism / Sanity Catch:** Our first `L-BFGS-B` pass stopped early at $\Omega_m = 0.315$ because $H_0 r_d \approx 10{,}000$ was $30{,}000\times$ larger than $\Omega_m \approx 0.3$. Rescaling parameters to $O(1)$ and polishing with Nelder-Mead + Powell recovered the exact published DESI DR2 $\Omega_m = 0.297$.
- **Next (Cycle 1):** Phase 1 — wire up Pantheon+SH0ES + DES-SN5YR full covariance likelihoods + Planck CMB distance priors, run full Bayesian MCMC (`emcee`) and Nested Sampling (`dynesty`), and generate our first multi-probe Universe Scoreboard + plots!

---

## Cycle 1 — 2026-12-11 (Multi-Probe Bayesian Arena + Red-Team Torture Tests)
- **Big Leap:** Upgraded `src/cosmology.py` (vectorized SN distances + CAMB-calibrated Planck CMB sound horizon $r_s(z_*), r_d$), built reusable `src/likelihoods.py` covering **4 independent probes** (DESI DR2 BAO + Planck 2018 CMB + 1,590 Pantheon+ SNe + 1,820 DES-SN5YR/Dovekie SNe), and built a 50x faster **ensemble MCMC (`emcee`) + heavy-tailed Student-$t$ Importance Sampling Bayesian Evidence** engine (`experiments/exp02_multiprobe_arena.py`, $\pm 0.04$ precision on $\ln Z$).
- **Hard Numbers (Full Bayesian Arena):**
  - `DESI + CMB`: `w0waCDM` improves $\chi^2$ by $+8.04$ ($2.36\sigma$), $\Delta\ln Z = +0.66$ (Bayes Factor $1.9\times$).
  - `DESI + CMB + Pantheon+`: `w0waCDM` improves $\chi^2$ by $+7.06$ ($2.18\sigma$), **but** $\Delta\ln Z = -1.13$ (Bayes Factor $0.32\times$ — Occam's Razor still favors $\Lambda$CDM 3:1!).
  - `DESI + CMB + DES-SN5YR (Dovekie)`: `w0waCDM` improves $\chi^2$ by $+12.20$ (**$3.05\sigma$**), $\Delta\ln Z = +0.69$ (Bayes Factor $2.0\times$ — mild preference, NOT decisive!).
  - `wCDM` (constant $w \neq -1$) is strongly disfavored by Bayesian Evidence across all three combinations ($\Delta\ln Z \approx -2.1$ to $-2.6$).
- **Red-Team Skeptic Verdicts:**
  1. **DESI Leave-One-Bin-Out Jackknife:** Dropping the single bin $z = 0.706$ cuts DES-SN5YR $\Delta\chi^2$ from $12.20 \to 7.62$ ($3.05\sigma \to 2.29\sigma$, 38% of the signal!) and Pantheon+ from $7.06 \to 4.95$ ($1.73\sigma$). However, the fitted $(w_0 \approx -0.84, w_a \approx -0.64)$ persists no matter which bin is removed.
  2. **Cross-Survey Blind Prediction:** Evolving dark energy generalizes blind BOTH ways — train Pantheon+ $\to$ blind DES-SN5YR gains $+5.92$ $\chi^2$; train DES-SN5YR $\to$ blind Pantheon+ gains $+0.95$ $\chi^2$.
- **Artifacts:** `results/exp02_multiprobe_arena/scorecard.json` + 3 publication-grade figures (`fig1_w0_wa_contours.png`, `fig2_wz_evolution.png`, `fig3_redteam_jackknife_blind.png`).
- **Next 100x Leap (Cycle 2):** Phase 3 + Phase 4 kickoff — (1) **Model-Free Reconstruction** (Bayesian splines / Gaussian Processes) to test whether dark energy *truly* crossed the forbidden phantom divide ($w < -1$) or if the straight-line $w_0 w_a$ formula is faking it; AND (2) **Low-$z$ Supernova Calibration Audit** ($z < 0.1$) to see why DES-SN5YR pulls harder than Pantheon+.

---

## Cycle 2 — 2026-12-11 (6-Probe Calibration Forensics + Model-Free Reconstruction + LIGO Staging)
- **Big Leap:** Completed **Phase 2 & Phase 3** (`experiments/exp03_calibration_audit_and_modelfree.py`), expanded `src/` to **6 independent telescope archives** (adding **32 Cosmic Chronometers** with full Moresco+2020 stat+sys covariance, **Union3** 22-node spline compilation, and **Legacy DES-SN5YR** Vincenzi+24 alongside **DESI DR2**, **Planck CMB**, **Pantheon+**, and **DES-Dovekie**), built a general arbitrary-$w(a)$ integrator + Matérn-3/2 **GP-Spline** model-free reconstructor (`src/cosmology.py`, `src/inference.py`), AND staged **273 deduplicated LIGO/Virgo/KAGRA Binary Black Holes** (`GWTC-2.1` to `GWTC-5.0`) in `data/ligo/` (`scripts/fetch_gwtc_catalogs.py`) for Phase 4.
- **Hard Numbers (6-Probe Bayesian Arena — `DESI + CMB + CC + SN`):**
  - `No SNe (DESI + CMB + CC)`: `w0waCDM` $\Delta\chi^2 = +7.10$ ($2.19\sigma$), $\Delta\ln Z = +0.15$ ($1.16\times$); `GPSplineW` $\Delta\ln Z = -0.32$.
  - `+ Pantheon+` (1,590 SNe): `LCDM` **wins** ($\ln Z = -728.33$); `w0waCDM` $\Delta\chi^2 = +7.28$ ($2.22\sigma$), $\Delta\ln Z = -1.28$ ($0.28\times$); `GPSplineW` $\Delta\ln Z = -0.70$; `ThawingPowerlaw` ($w \ge -1$) $\Delta\ln Z = -0.86$.
  - `+ DES-Dovekie` (1,820 recalibrated SNe): `w0waCDM` $\Delta\chi^2 = +10.42$ ($2.78\sigma$), $\Delta\ln Z = +0.28$ ($1.32\times$); `ThawingPowerlaw` ($w \ge -1$) $\Delta\ln Z = -0.08$ (statistically tied with $\Lambda$CDM and $w_0 w_a$!); `GPSplineW` $\Delta\chi^2 = +13.01$, $\Delta\ln Z = +0.04$.
  - `+ Legacy DES-SN5YR` (1,829 old SNe): `w0waCDM` $\Delta\chi^2 = +17.56$ ($3.78\sigma$), $\Delta\ln Z = +3.89$ ($48.7\times$) — proving Dovekie recalibration erased most of the legacy 2024 evidence!
  - `+ Union3` (22 spline nodes): `w0waCDM` $\Delta\chi^2 = +13.25$ ($3.21\sigma$), $\Delta\ln Z = +2.33$ ($10.3\times$ Bayes Factor vs $\Lambda$CDM; $6.9\times$ over `ThawingPowerlaw`); `GPSplineW` $\Delta\ln Z = +1.77$ ($5.9\times$).
- **Phase 2 Smoking-Gun Forensics (Why DES Pulls Harder Than Pantheon+):**
  1. **339 Identical Shared Stars (`CID`-Matched):** Comparing the exact same supernovae measured in both catalogs reveals a model-free low-$z$ minus high-$z$ brightness step of **`+0.0327 ± 0.0078 mag` ($4.18\sigma$)** in `DES-Dovekie` (`+0.0414 ± 0.0072 mag`, $5.75\sigma$ in `Legacy DES-SN5YR`) relative to `Pantheon+` (concentrated in Foundation `IDSURVEY=150`: $+0.046\text{ mag}$).
  2. **1-Parameter Calibration Step vs Evolving Dark Energy:** Adding one systematic offset $\Delta M_{\text{low-}z}$ to $\Lambda$CDM recovers $+0.0353 \pm 0.0126\text{ mag}$ (`+0.0345 ± 0.0123 mag` for `external_survey`), **beating $w_0 w_a$CDM in Bayesian Evidence on DES-Dovekie by $\Delta\ln Z = +0.68$ to $+0.88$ ($2.0\times$–$2.4\times$)** and dropping residual $w_0 w_a$ significance to **$1.10\sigma$** ($\Delta\chi^2 = 2.61$)!
  3. **Progressive Low-$z$ Truncation Scan:** Cutting $z < 0.10$ collapses `DES-Dovekie` from **$2.78\sigma \to 1.08\sigma$** ($\Delta\chi^2: 10.42 \to 2.55$) and `Legacy DES-SN5YR` from **$3.78\sigma \to 1.37\sigma$**, whereas `Pantheon+` retains **$1.93\sigma$** ($\Delta\chi^2 = 5.86$, $1.79\sigma$ at $z \ge 0.15$) and `Union3` retains **$3.24\sigma \to 2.31\sigma$**!
- **Phase 3 Model-Free Reconstruction & Red-Team Verdicts:**
  - Across ALL probes (including `DESI+CMB+CC` without SNe), the 8D `GPSplineW` curve shows $\rho_{\text{DE}}(z)/\rho_{\text{DE},0}$ peaking slightly above $1.0$ around $z \approx 0.5$ (`1.06–1.16`) and dipping to `0.73–0.80` at $z = 2.0$ (`w(z=1.38) ≈ -1.28 ± 0.15`), matching the qualitative CPL arc without a straight-line assumption — **yet** only Union3 prefers it decisively in $\ln Z$.
  - **Independent $H(z)$ GP + Sahni $Om(z)$ Null Test (Zero SNe):** 32 Cosmic Chronometers + 6 DESI radial BAO give $H_0 = 69.38 \pm 4.2\text{ km/s/Mpc}$ and flat $Om(z) = 0.273$ ($\chi^2 = 5.45/5\text{ dof}, p = 0.363$).
  - **Synthetic $\Lambda$CDM Null Injection (25 Mocks + GP) & Bug Catch:** Across 25 full-covariance $\Lambda$CDM null universes, spurious $\Delta\chi^2$ had mean `1.97`, max `5.45` (`0/25` exceed Pantheon+ or Dovekie). Running `GPSplineW` on Mock #0 yielded $\Delta\ln Z = -3.38$ ($29:1$ against extra wiggles), AND exposed a **"Look-Elsewhere Trap"** (`P(min_z w < -1) = 1.0` even on true $\Lambda$CDM!). Also caught and eliminated a `float32` rounding floor in `chi2_sn` (`src/datasets.py`, `src/likelihoods.py`) and upgraded `optimize_map` to unit-cube `L-BFGS-B` (`src/inference.py`).
- **Artifacts:** `results/exp03_calibration_audit_and_modelfree/scorecard.json` + 4 figures (`fig1_sn_calibration_forensics.png`, `fig2_modelfree_wz_rho_de.png`, `fig3_cc_hz_and_om_null_test.png`, `fig4_redteam_null_injection.png`).
- **Next 100x Leap (Cycle 3):** Phase 4 — **The Black-Hole–Dark-Energy Bridge (`CCBH` + 273 LIGO/Virgo/KAGRA Binary Black Holes)**: implement exact baryon-to-CCBH dark energy conversion ($M \propto a^k$ driven by Trinca vs Madau cosmic star formation rate density $\psi(z)$) and confront it simultaneously against DESI DR2 + Planck CMB + SNe + Cosmic Chronometers AND the real `GWTC-2.1` to `GWTC-5.0` BH merger population!


---

## Cycle 3 — 2026-12-11 (Phase 4 Complete: The Black-Hole–Dark-Energy Bridge vs 259 LIGO BBHs)
- **Big Leap:** Built `src/ccbh.py` (0.84 ms fixed-grid 80-step RK4 coupled baryon-to-CCBH integrator $M \propto a^k$ + exact 48-pt Gauss-Legendre Fermi-Dirac neutrino thermodynamics) and `src/gwtc_ccbh.py` (exact LVK fiducial redshift inversion $\to$ detector-frame masses $m_{\text{det}}$ $\to$ cosmology-consistent multi-messenger inference across `GWTC-2.1` to `GWTC-5.0`), and ran `experiments/exp04_ccbh_and_gwtc_multimessenger.py`.
- **Hard Numbers — Part A (6-Probe Cosmological Bayesian Arena vs $\Lambda$CDM):**
  - `DESI + CMB + CC`: `CCBH_Trinca` ($k=3$, 3 params) beats $\Lambda$CDM ($\Delta\chi^2 = -2.27$, $\Delta\ln Z = +0.34 \pm 0.03$, $H_0 = 69.53\text{ km/s/Mpc}$, $71.7\%$ surviving baryons); `CCBH_Madau` ($\Delta\chi^2 = +2.58, \Delta\ln Z = -1.42$, $44.4\%$ baryons) and `CCBH_Matthews` ($\Delta\ln Z = -1.31$) lag.
  - `+ Pantheon+`: Fixed $k=3$ loses ($\Delta\chi^2 = +1.92, \Delta\ln Z = -1.77$); **thawing `CCBH_Trinca_Thawing`** ($k = 2.713, \Xi = 2.00$, $52.7\%$ baryons, 4 params) beats $\Lambda$CDM ($\Delta\chi^2 = -7.54$, $\Delta\ln Z = +0.58 \pm 0.06$, beating $w_0 w_a$CDM's $-1.30$ by $+1.88$ $\ln Z$!).
  - `+ DES-Dovekie`: `CCBH_Trinca_Thawing` ($k = 2.697, \Xi = 2.05$) gets $\Delta\chi^2 = -8.91$, $\Delta\ln Z = +1.21 \pm 0.04$ (`Madau`: $\Delta\ln Z = -8.01$).
  - `+ Union3`: `CCBH_Trinca_Thawing` ($k = 2.619, \Xi = 2.30$) gets $\Delta\chi^2 = -8.88$, $\Delta\ln Z = +1.63 \pm 0.07$ ($w_0 w_a$: $+2.29$).
- **Hard Numbers — Part B (Neutrino-Mass Relief & Cosmic Baryons):**
  - `DESI + CMB + CC`: `LCDM_mnu` is pushed to zero ($\Sigma m_\nu = 0.011\text{ eV}$, $95\% < 0.086\text{ eV}$, $P(>0.059\text{ NO}) = 11\%$); `CCBH_Trinca_mnu` relaxes to $0.056\text{ eV}$ ($95\% < 0.156\text{ eV}$, $48\%$ NO); `CCBH_Madau_mnu` peaks positively at $0.128\text{ eV}$ ($95\% < 0.249\text{ eV}$, $82\%$ NO). Same pattern holds with Pantheon+ ($0.025 \to 0.073 \to 0.128\text{ eV}$).
- **Hard Numbers — Part C (LIGO/Virgo/KAGRA 259-BBH Guillotine, $m_{\text{th}} = 2.0 M_\odot$):**
  - `O1–O3` ($N=69, m_2, k=3$): $\log_{10} P = -2.663$ ($3.50\sigma$).
  - New `O4` (`GWTC-4.1/5.0`, $N=190, m_2, k=3$): $\log_{10} P = -7.098$ (**$5.72\sigma$**).
  - Combined `259` Uniform `FAR < 1/yr`: $m_2$ log-uniform gives $\log_{10} P = -9.762$ (MC 95% $-9.840$, **$6.70\sigma$**); conservative $m_1$-only gives $-7.022$ (**$5.69\sigma$**); `Trinca24` SFRD$\times 1/t_d$ gives $-21.818$ (**$10.02\sigma$**); CCBH-accelerated Peters (1964) GW decay gives $-88.294$ (**$20.16\sigma$**); all `273` BBHs gives $-10.268$ ($6.88\sigma$).
  - **Cosmology's Thawing Champion ($k=2.71$) Fails LIGO:** $\log_{10} P = -8.365$ (**$6.21\sigma$** on $m_2$, **$5.18\sigma$** on $m_1$!). Multi-messenger compatibility demands $k \lesssim 1.4$ ($w_{\text{phys}} \gtrsim -0.47$, too weak to power acceleration) or $f_{\text{CCBH}} < 13.9\%$ ($95\%$ CL; $< 7.0\%$ SFRD-weighted). Furthermore, $k=3$ smears $29.7\%$ of the $28\text{–}42 M_\odot$ PPISN peak below $20 M_\odot$ at birth.
- **Red-Team Skeptic Verdicts (Part D):**
  1. **Cycle 2 Calibration Check (`delta_m_lowz`):** On `DES-Dovekie`, adding Cycle 2's $z<0.1$ step takes $+0.0282\text{ mag}$, pushes thawing $k$ up to $2.83$, and drops `CCBH_Trinca_Thawing` below $\Lambda\text{CDM+step}$ ($\Delta\ln Z = -1.29$). On `Pantheon+`, `delta_m_lowz = +0.0055 mag` is negligible and `CCBH_Trinca_Thawing` still improves $\chi^2$ by $-5.15$.
  2. **DESI Jackknife:** Dropping every DESI bin from $z=0.295$ to $2.33$ preserves both `CCBH_Trinca` ($\Delta\chi^2 = -1.47$ to $-3.82$) and `CCBH_Trinca_Thawing` ($\Delta\chi^2 = -2.81$ to $-4.44$).
  3. **Extreme Escape-Hatch Corner ($m_{\text{th}} = 1.2 M_\odot, t_{\min} = 0.01\text{ Gyr}, z_{\max} = 20$):** Still gives $5.08\sigma$ rejection on $m_2$ ($4.41\sigma$ on $m_1$).
  4. **Stellar IMF & Spin Audits:** Chabrier metal-poor max BH yield $f_{\text{BH}} = 0.0708$ vs required $\Xi = 1.27\text{–}2.00$ = **$18\times\text{–}28\times$ missing-baryon budget deficit** ($85\times$ for Madau). Meanwhile 250 BBHs show flat spin $\chi_{\text{eff}}(z)$ ($\rho = +0.029, p = 0.65$).
- **Key Physics Conclusion:** *Black holes cannot physically drive cosmic acceleration via $M \propto a^k$, YET cosmological data robustly love the **functional family** ($k < 3$ baryon/matter-to-thawing-dark-energy transfer)! That sharpens Phase 5 directly onto non-BH interacting dark-sector laws.*
- **Artifacts:** `results/exp04_ccbh_and_gwtc_multimessenger/scorecard.json` + 5 publication figures (`fig1`–`fig5`).
- **Next 100x Leap (Cycle 4):** Phase 5 — Build an **Autonomous Symbolic/Parametric Equation Discovery Engine** to invent and Bayesian-score novel non-BH dark-energy & dark-sector exchange laws across all probes (without violating compact-object mass limits!).


---

## Cycle 4 — 2026-12-12 (Phase 5 Complete: Autonomous Symbolic Equation Discovery, Conserved-Baryon Dark Sector & 7th-Probe RSD Structure Growth)
- **Big Leap:** Added **Probe #7: Cosmic Structure Growth $f\sigma_8(z)$** (`data/growth_rsd/` — 24 RSD points from `z=0.02` to `1.944` with WiggleZ $3\times 3$ and eBOSS DR14 QSO $4\times 4$ covariances + conservative `gold_17` subset), built `src/growth.py` (exact Eisenstein & Hu 1998 transfer function, 90-step RK4 1-fluid & 2-fluid perturbation solver, Alcock-Paczynski fiducial corrections), built `src/dark_sector.py` (conserved-baryon DM$\to$DE RK4 ODE solvers + `PEDE`/`GEDE`/`MEDE`/`BarbozaAlcaniz`/`JBP_CDM`/`Smooth_Lambda_sCDM`/`Cardassian_MP`), built `src/equation_discovery.py` (AST symbolic equation generator & fast multi-start direct-$X(z)$ screener), and executed `experiments/exp05_equation_discovery_and_dark_sector.py` across all 7 probes + $S_8$ / $H_0$ tensions.
- **Hard Numbers — Part A (Symbolic Discovery over `341` Equations: `0p=114, 1p=163, 2p=64`):**
  - Cross-Survey Top 1-Param Discovery **`((p0 / x))^x` ($p_0^z (1+z)^{-(1+z)}$)**: `mean dAIC = -8.47` (`Union3: -10.72`, `Pantheon+: -6.22`, `DES-Dovekie: -8.46`), outperforming `CPL_w0wa` (`-6.43`) and `BarbozaAlcaniz` (`-6.34`) across every SN catalog!
  - Top 0-Param Discovery **`x^(exp(-x))`**: `mean dAIC = -5.78` (`Union3: -6.95`, `Pantheon+: -4.11`, `DES-Dovekie: -6.29`) with **zero shape knobs**. Top single-survey Union3 `1p` equation: `((p0 / x))^(lnx)` ($\Delta\mathrm{AIC} = -11.46$, $\Delta\chi^2 = -13.46$).
- **Hard Numbers — Part B (`64` Bayesian MCMC+IS Evaluations Across 4 Suites, $\Delta\ln Z$ vs $\Lambda$CDM):**
  - `No SNe (DESI+CMB+CC)`: `DS_Noon_Vac` (`+0.811 +- 0.045`), `DS_Noon_Thawing` (`+0.335 +- 0.104`), `DS_Linear_Vac` (`+0.174`), `w0waCDM` (`+0.162`).
  - `+ Pantheon+`: **`DS_Noon_Thawing`** (`+1.518 +- 0.083`, $\Delta\chi^2 = -7.54$), `SR_Best_0p` (`+0.130 +- 0.046`, $-3.96$), `DS_Linear_Vac` (`+0.087`); **`SR_Best_1p` (`((p0/x))^x`)** hits lowest $\chi^2 = 1427.65$ ($\Delta\chi^2 = -8.06, \Delta\ln Z = -0.568$), beating `w0waCDM` (`-1.374`).
  - `+ DES-Dovekie`: **`DS_Noon_Thawing`** (**`+2.225 +- 0.073` [`9.3:1` odds]**, $\Delta\chi^2 = -8.91$, $S_8 = 0.754$), **`SR_Best_0p`** (**`+1.278 +- 0.046` [`3.6:1` odds]**, $\Delta\chi^2 = -6.16$, $S_8 = 0.800$), `SR_Best_1p` (`+0.502`, $\Delta\chi^2 = -10.33$), `w0waCDM` (`+0.307`), `DS_Pulse_Thawing` (`+0.303`, $-9.33$). `PEDE` ruled out at **`-33.17`**.
  - `+ Union3`: **`DS_Noon_Thawing`** (**`+2.588 +- 0.080` [`13.3:1`]**), `w0waCDM` (`+2.215`), **`SR_Best_1p`** (**`+1.949 +- 0.049`, $\Delta\chi^2 = -12.67$**), **`SR_Best_0p`** (**`+1.655 +- 0.046`**), `MEDE` (`+1.337`).
- **Hard Numbers — Part C (7th Probe Breaking the Dark Degeneracy & Blind OOS CV):**
  - **Blind OOS Prediction (`CMB+CC+PP -> DESI`):** **`SR_Best_1p` (`((p0/x))^x`) hits `10.62`** on 13 completely unseen DESI DR2 points (vs `DS_Noon_Thawing = 17.09`, `SR_Best_0p = 22.56`, `w0waCDM = 26.04`, `LCDM = 37.85`)! In reverse (`CMB+CC+DESI -> SN`), `w0waCDM` overfits (`1450.91 PP / 1675.17 DES`), while `SR_Best_0p` (`1403.18 / 1630.30`) and `SR_Best_1p` (`1405.70 / 1633.02 / 22.09 U3`) generalize cleanly!
  - **Joint 5-Probe (`DESI + CMB + CC + DES-Dovekie + RSD_24`):** `DS_Noon_Thawing` stays #1 at **`+1.480 +- 0.069`** (down from `+2.225` due to lower $S_8 = 0.763$), `SR_Best_0p` holds **`+0.941 +- 0.049`** ($S_8 = 0.794$, dead-center DES Y6–KiDS), while `w0waCDM` (`-0.131`) and `BarbozaAlcaniz` (`-2.758`) drop below $\Lambda$CDM. Adding SH0ES $H_0 = 73.04 \pm 1.04$ stresses every model by $\Delta\chi^2 = +12.56$ to $+31.51$.
- **Red-Team Skeptic Verdicts (Part D):**
  1. **Look-Elsewhere Null Injection (`6` correlated $\Lambda$CDM Union3 mocks $\times 100$ equations):** Maximum spurious `dAIC` gain under pure $\Lambda$CDM reached only `+1.13` (median `0.12`, raw max $\Delta\chi^2 = 3.81$), far below Real Union3's `+11.46` AIC / `+13.46` $\chi^2$ (`0p = +6.95`; empirical $p = 0/6$).
  2. **Low-$z$ Calibration Step (`delta_m_lowz`):** On `DES-Dovekie`, `LCDM + delta_m_lowz` takes $+0.0348\text{ mag}$ and **completely eliminates `SR_Best_0p`** (`+1.75` worse than `LCDM+step`!), trimming `DS_Noon_Thawing` to `-3.74`; on `Pantheon+`, `DS_Noon_Thawing` retains `-5.15` at $\Delta m = +0.0055\text{ mag}$.
  3. **DESI Jackknife & Multi-Messenger Safety:** Results survive dropping every DESI bin (`DS_Noon_Thawing`: `-6.32` to `-9.06`), and all `DS_*` conserve **100% of cosmic baryons** with **$0.0\sigma$ LIGO 259-BBH violation** ($k_{\mathrm{BH}} = 0$, DM loss $\sim 9.0\%$).
- **Artifacts:** `results/exp05_equation_discovery_and_dark_sector/scorecard.json` + 5 publication charts (`fig1`–`fig5`).
- **Next 100x Leap (Cycle 5 — Horizon II Launch!):** **Phase 6 — Quantum Seeds of Creation (Cosmic Inflation & the Micro-to-Macro Bridge)**: ingest public Planck / ACT / BICEP-Keck $(n_s, r, \alpha_s)$ primordial CMB limits + DESI BAO/growth and run a full Bayesian inflationary model arena (Starobinsky $R^2$, $\alpha$-attractors, chaotic/natural/hilltop) tracing quantum vacuum fluctuations at $10^{-35}\text{ s}$ to today's galaxies!
