# Cosmic Engine 🌌🕳️

**An autonomous, compounding open-data cosmology & black-hole research lab.**

We are using real, public telescope data — **DESI DR2** (3D map of tens of millions of galaxies), **Pantheon+** & **DES-SN5YR** (thousands of exploding stars), **Planck** (the Big Bang's afterglow), and **LIGO/Virgo/KAGRA** (colliding black holes) — to investigate the biggest unsolved mystery in modern physics:

> **What is powering the accelerating expansion of the universe? Is dark energy dying over time, is it a subtle measurement illusion, or could black holes themselves be the engine of dark energy?**

---

## Why This Lab Exists
1. **Compounding Science:** Every run builds on the last — adding datasets, upgrading statistical rigor, inventing/testing new mathematical models, and ruthlessly trying to *disprove* our own best results (null tests, jackknife checks, cross-survey blind tests).
2. **Plain-English Learning:** Every technical milestone is translated into intuitive, high-school-physics-friendly explanations in [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) and [`LAB_LOG.md`](LAB_LOG.md).
3. **100% Reproducible:** Every number, chart, and claim comes from real public data and open Python code.

---

## Repository Map
- [`ROADMAP.md`](ROADMAP.md) — Our compounding 6-phase research plan (from baseline universe model to automated equation discovery & black-hole coupling tests).
- [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) — Plain-English field guide to cosmic expansion, redshift, dark energy, and black holes.
- [`LAB_LOG.md`](LAB_LOG.md) — Running lab notebook updated after every automated research cycle.
- [`AUTOMATION_PROMPT.md`](AUTOMATION_PROMPT.md) — The exact 2x/day autonomous orchestrator prompt.
- `scripts/fetch_data.sh` — Reproducibly downloads DESI DR2, Pantheon+, and DES-SN5YR datasets.
- `src/` — Core cosmological physics engine, likelihoods, and dataset loaders.
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`, `exp02`, ...).
- `results/` — Machine-readable JSON scorecards, plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 1 — Full Multi-Probe Bayesian Arena: DESI DR2 + Planck CMB + 3,410 Supernovae)

| Dataset Combination | $\Lambda$CDM $\chi^2$ | $w_0 w_a$CDM $\chi^2$ | $\Delta\chi^2$ Gain ($\sigma$) | Bayes Factor ($\Delta\ln Z$ vs $\Lambda$CDM) | Best Fit $(w_0, w_a)$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DESI DR2 + Planck CMB** | 15.21 | **7.17** | +8.04 (2.36$\sigma$) | **1.9x** ($\Delta\ln Z = +0.66$) | $(-0.44, -1.67)$ |
| **DESI + CMB + Pantheon+** (1,590 SNe) | 1420.08 | **1413.02** | +7.06 (2.18$\sigma$) | **0.32x** ($\Delta\ln Z = -1.13$, favors $\Lambda$CDM) | $(-0.88, -0.42)$ |
| **DESI + CMB + DES-SN5YR** (1,820 SNe) | 1650.43 | **1638.23** | +12.20 (**3.05$\sigma$**) | **2.0x** ($\Delta\ln Z = +0.69$, mild $w_0 w_a$) | $(-0.80, -0.69)$ |

### Red-Team Skeptic Highlights (Cycle 1)
- **Jackknife Discovery:** Dropping a single DESI redshift slice ($z = 0.706$, ~6.4 billion years ago) cuts the DES-SN5YR signal from $3.05\sigma$ to $2.29\sigma$ (carrying **38% of $\Delta\chi^2$**) and drops Pantheon+ to $1.73\sigma$ — yet the direction $(w_0 \approx -0.84, w_a \approx -0.64)$ survives every single bin drop.
- **Cross-Survey Blind Prediction:** Evolving dark energy fitted on Pantheon+ beats $\Lambda$CDM **blind** on DES-SN5YR by $+5.92$ $\chi^2$ (and vice versa by $+0.95$ $\chi^2$).
- **Plots:** [`results/exp02_multiprobe_arena/`](results/exp02_multiprobe_arena/) (`fig1_w0_wa_contours.png`, `fig2_wz_evolution.png`, `fig3_redteam_jackknife_blind.png`).


