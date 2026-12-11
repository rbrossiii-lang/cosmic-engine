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

## Current Scoreboard (Cycle 0 — DESI DR2 BAO Only, 13 Measurements)
| Model | Plain-English Meaning | $\chi^2$ (lower = better fit) | $\Delta\chi^2$ vs $\Lambda$CDM | AIC | BIC | Best Fit |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **$\Lambda$CDM** | Constant Dark Energy | 10.27 | 0.00 | 14.27 | **15.40** | $\Omega_m = 0.297$ |
| **$w$CDM** | Constant-$w$ Dark Energy | 9.04 | -1.23 | 15.04 | 16.74 | $\Omega_m = 0.298,\ w_0 = -0.91$ |
| **$w_0 w_a$CDM** | Evolving / Dying Dark Energy | **5.62** | **-4.65** | **13.62** | 15.88 | $\Omega_m = 0.387,\ w_0 = -0.18,\ w_a = -2.72$ |

*Takeaway: Even on DESI DR2 alone, evolving dark energy slashes $\chi^2$ by 4.65, but BIC says "not so fast — show me more data before adding 2 extra knobs." Next up (Cycle 1): add 3,500+ real supernovae (Pantheon+ & DES-SN5YR) + Big Bang afterglow (Planck CMB) + full Bayesian MCMC!*

