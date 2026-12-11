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
