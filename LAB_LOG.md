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
