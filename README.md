# Cosmic Engine 🌌🕳️

**An autonomous, compounding open-data cosmology & black-hole research lab.**

We are using real, public telescope data — **DESI DR2** (3D map of tens of millions of galaxies), **Pantheon+**, **DES-Dovekie / DES-SN5YR**, & **Union3** (thousands of exploding stars), **Planck** (the Big Bang's afterglow), **Cosmic Chronometers** (32 direct galaxy-clock expansion measurements), and **LIGO/Virgo/KAGRA GWTC-2.1–5.0** (273 colliding binary black holes) — to investigate the biggest unsolved mystery in modern physics:

> **What is powering the accelerating expansion of the universe? Is dark energy dying over time, is it a subtle measurement illusion, or could black holes themselves be the engine of dark energy?**

---

## Why This Lab Exists
1. **Compounding Science:** Every run builds on the last — adding datasets, upgrading statistical rigor, inventing/testing new mathematical models, and ruthlessly trying to *disprove* our own best results (null tests, jackknife checks, cross-survey blind tests, synthetic null injections).
2. **Plain-English Learning:** Every technical milestone is translated into intuitive, high-school-physics-friendly explanations in [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) and [`LAB_LOG.md`](LAB_LOG.md).
3. **100% Reproducible:** Every number, chart, and claim comes from real public data and open Python code.

---

## Repository Map
- [`ROADMAP.md`](ROADMAP.md) — Our compounding 6-phase research plan (from baseline universe model to automated equation discovery & black-hole coupling tests).
- [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) — Plain-English field guide to cosmic expansion, redshift, dark energy, calibration traps, Gaussian Processes, and black holes.
- [`LAB_LOG.md`](LAB_LOG.md) — Running lab notebook updated after every automated research cycle.
- [`AUTOMATION_PROMPT.md`](AUTOMATION_PROMPT.md) — The exact 2x/day autonomous orchestrator prompt.
- `scripts/fetch_data.sh` & `scripts/fetch_gwtc_catalogs.py` — Reproducibly download DESI DR2, Pantheon+, DES-Dovekie, Legacy DES-SN5YR, Union3, Cosmic Chronometers, and LIGO/Virgo/KAGRA GWTC catalogs.
- `src/` — Core vectorized cosmological physics engine (`cosmology.py`), multi-probe datasets (`datasets.py`), likelihoods (`likelihoods.py`), and Bayesian Evidence engine (`inference.py`).
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`, `exp02`, `exp03`, ...).
- `results/` — Machine-readable JSON scorecards, publication plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 2 — 6-Probe Forensic Arena: DESI DR2 + Planck CMB + 32 Cosmic Chronometers + 4 Supernova Compilations)

| Dataset (`DESI DR2 + Planck CMB + 32 CC + ...`) | $\Lambda$CDM $\chi^2$ | $w_0 w_a$CDM $\Delta\chi^2$ ($\sigma$) | $w_0 w_a$CDM $\Delta\ln Z$ (Bayes Factor) | Non-Phantom Thawing $\Delta\ln Z$ | Model-Free GP-Spline $\Delta\ln Z$ | $\Lambda$CDM + 1 Low-$z$ Step $\Delta\ln Z$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No SNe (Geometric + Clocks Only)** | 29.89 | +7.10 (2.19$\sigma$) | +0.15 (1.16$\times$) | -1.84 (0.16$\times$) | -0.32 (0.73$\times$) | — |
| **+ Pantheon+** (1,590 SNe) | 1435.70 | +7.28 (2.22$\sigma$) | **-1.28** (0.28$\times$, favors $\Lambda$CDM) | -0.86 (0.42$\times$) | -0.70 (0.50$\times$) | -2.02 (0.13$\times$) |
| **+ DES-Dovekie** (1,820 recalibrated SNe) | 1665.01 | +10.42 (2.78$\sigma$) | **+0.28** (1.32$\times$, coin-flip) | -0.08 (0.92$\times$) | +0.04 (1.04$\times$) | **+0.96** ($z<0.1$) / **+1.16** (ext) |
| **+ Legacy DES-SN5YR** (1,829 old SNe) | 1679.39 | +17.56 (3.78$\sigma$) | +3.89 (48.7$\times$) | +2.78 (16.1$\times$) | +3.45 (31.4$\times$) | +3.89 (48.9$\times$) |
| **+ Union3** (22 spline nodes / 2,087 SNe) | 58.32 | +13.25 (**3.21$\sigma$**) | **+2.33** (**10.3$\times$**) | +0.40 (1.49$\times$) | +1.77 (5.88$\times$) | — |

### Key Cycle 2 Discoveries (`results/exp03_calibration_audit_and_modelfree/`)
1. **The 339-Star Smoking Gun:** Comparing the exact same exploding stars measured by both DES and Pantheon+ reveals a **$+0.0327 \pm 0.0078\text{ mag}$ ($4.18\sigma$)** brightness step at $z < 0.1$ in `DES-Dovekie` ($+0.0414\text{ mag}$, $5.75\sigma$ in Legacy `DES-SN5YR`).
2. **One Calibration Step Beats "Dying Dark Energy" in DES-Dovekie:** Allowing one systematic low-$z$ zero-point offset ($\Delta M_{\text{low-}z} \approx +0.035\text{ mag}$) beats $w_0 w_a$CDM in Bayesian Evidence ($\Delta\ln Z = +0.68$ to $+0.88$) and collapses DES-Dovekie's evolving-DE signal from $2.78\sigma \to \mathbf{1.10\sigma}$ (and $2.78\sigma \to \mathbf{1.08\sigma}$ when excising $z < 0.10$ SNe). Meanwhile, `Pantheon+` ($1.93\sigma$) and `Union3` ($3.24\sigma \to 2.31\sigma$) retain a genuine high-$z$ residual!
3. **Model-Free Reconstruction & Independent Clocks:** The 8D `GPSplineW` curve traces a smooth non-monotonic bump in $\rho_{\text{DE}}(z)/\rho_{\text{DE},0}$ around $z \approx 0.5$ and dips to $\sim 0.75$ at $z = 2$, while 32 Cosmic Chronometers + 6 DESI radial BAO give a supernova-free $H_0 = 69.38 \pm 4.2\text{ km/s/Mpc}$ and flat Sahni $Om(z) = 0.273$ ($p = 0.363$).
4. **25 Synthetic $\Lambda$CDM Null Universes:** Random full-covariance noise reaches at most $\Delta\chi^2 = 5.45$ (mean $1.97$, $0/25$ exceed Pantheon+ or DES-Dovekie), and Mock #0 GP-Spline rejects extra knots by $\Delta\ln Z = -3.38$ ($29:1$).
5. **Plots:** [`results/exp03_calibration_audit_and_modelfree/`](results/exp03_calibration_audit_and_modelfree/) (`fig1_sn_calibration_forensics.png`, `fig2_modelfree_wz_rho_de.png`, `fig3_cc_hz_and_om_null_test.png`, `fig4_redteam_null_injection.png`).
