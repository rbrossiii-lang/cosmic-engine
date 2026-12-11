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
