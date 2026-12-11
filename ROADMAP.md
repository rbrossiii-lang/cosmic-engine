# Cosmic Engine — Compounding Research Roadmap

Our rule: **Every run must compound.** No run repeats yesterday's work. Every cycle adds either (a) a new independent dataset, (b) a sharper mathematical model, (c) a brutal skepticism / null test that tries to break our best result, or (d) an automated discovery engine that explores model space faster than humans can.

---

## Phase 0 — Foundation & Baseline Arena *(Complete / Launching)*
- Set up `cosmic-engine` GitHub repo, reproducible Python environment, and automated data fetcher (`scripts/fetch_data.sh`).
- Ingest real **DESI DR2 BAO** (13 cosmic ruler measurements from $z = 0.295$ to $z = 2.33$).
- Build our clean cosmological physics engine (`src/cosmology.py`) and run `exp01_baseline_arena.py`:
  - **Model A:** Standard Constant Dark Energy ($\Lambda\text{CDM}$)
  - **Model B:** Evolving / Dying Dark Energy ($w_0 w_a \text{CDM}$)
  - **Model C:** Curvature-free constant-$w$ ($w\text{CDM}$)

## Phase 1 — Multi-Probe Universe Arena (DESI DR2 + Supernovae + Big Bang Afterglow) *(COMPLETE — Cycle 1)*
- [x] Integrate full covariance likelihoods for **Pantheon+SH0ES** (1,590 Hubble-flow SNe) and **DES-SN5YR / DES-Dovekie** (1,820 SNe) plus **Planck CMB** compressed distance priors.
- [x] Upgrade to **full Bayesian inference** (`emcee` MCMC + heavy-tailed Student-$t$ Importance Sampling for exact Bayesian Evidence $\ln Z$ to $\pm 0.04$).
- [x] **Compounding deliverable:** Full multi-probe Universe Scoreboard (`exp02_multiprobe_arena.py`) + 3 publication-grade figures.

## Phase 2 — The Skeptic's Torture Test (Is "Dying Dark Energy" Real or a Mirage?) *(IN PROGRESS — 2/3 Complete)*
- [x] **Cross-survey blind test:** Fit on Pantheon+, predict DES-SN5YR blind ($+5.92$ $\chi^2$ gain!) and vice versa ($+0.95$ $\chi^2$ gain!).
- [x] **Leave-one-redshift-bin-out jackknife:** Discovered DESI $z = 0.706$ carries 38% of the $\Delta\chi^2$ signal, while the $(w_0 \approx -0.84, w_a \approx -0.64)$ direction survives every bin drop.
- [ ] **Low-redshift anchor audit:** Test whether subtle calibration offsets in nearby supernovae ($z < 0.1$) explain why DES-SN5YR pulls harder than Pantheon+.

## Phase 3 — Model-Free Cosmic Reconstruction (Letting the Universe Draw Its Own Equation)
- Stop forcing textbook straight-line formulas ($w(a) = w_0 + w_a(1-a)$), which can create fake "phantom" crossings.
- Use **Gaussian Processes**, **splines with Bayesian evidence**, and **symbolic/parametric basis expansions** to reconstruct $H(z)$ (expansion speed) and $w(z)$ (dark energy pushiness) directly from the data.
- **Compounding deliverable:** A model-independent curve of how dark energy's strength changed over the last 11 billion years — plus a test of whether dark energy truly crossed the forbidden "phantom divide" ($w < -1$).

## Phase 4 — The Black Hole Connection (Cosmologically Coupled Black Holes + LIGO)
- Implement **Cosmologically Coupled Black Hole (CCBH)** models where matter converts into black holes whose mass scales with cosmic expansion ($M \propto a^k$), turning stellar-collapse black holes into a physical dark-energy-like engine!
- Cross-check against **DESI + Supernovae + CMB** AND pull public **LIGO/Virgo/KAGRA (GWTC-3 / GWTC-4)** black hole merger catalogs to test whether observed black hole mass/redshift distributions allow or kill the black-hole-dark-energy hypothesis.
- **Compounding deliverable:** A unified multi-messenger test linking galaxy maps, exploding stars, and colliding black holes.

## Phase 5 — Autonomous Equation Discovery & Publishable Synthesis
- Build an automated **Hypothesis & Symbolic Model Search Engine** that proposes candidate dark-energy / modified-gravity expansion laws $E(z)$, tests them against all combined datasets with strict out-of-sample cross-validation and Bayesian evidence, and automatically runs null tests on any top contender.
- Produce a clean, fully reproducible **Research Paper / Technical Report** + interactive visual explorer summarizing every verified finding, every falsified theory, and any genuine anomalies worth sharing with professional cosmologists.
