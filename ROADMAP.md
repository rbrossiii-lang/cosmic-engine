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

## Phase 1 — Multi-Probe Universe Arena (DESI DR2 + Supernovae + Big Bang Afterglow)
- Integrate full covariance likelihoods for **Pantheon+SH0ES** (~1,701 supernovae) and **DES-SN5YR / DES-Dovekie** (~1,829 supernovae) plus **Planck CMB** compressed distance priors.
- Upgrade from simple optimization to **full Bayesian inference** (`emcee` MCMC + `dynesty` Nested Sampling for exact Bayesian Evidence $\ln Z$, so models are fairly penalized for extra knobs).
- **Compounding deliverable:** The first full multi-probe "Universe Scoreboard" comparing Constant vs. Evolving Dark Energy with honest error bars.

## Phase 2 — The Skeptic's Torture Test (Is "Dying Dark Energy" Real or a Mirage?)
- **Cross-survey blind test:** Train/fit dark energy evolution on DESI + Pantheon+, then *predict* DES-SN5YR blind (and vice versa). Do the supernova catalogs actually agree?
- **Leave-one-redshift-bin-out jackknife:** Remove each DESI redshift slice one by one — is the entire "dying dark energy" signal secretly driven by a single noisy bin?
- **Low-redshift anchor audit:** Test whether subtle calibration offsets in nearby supernovae ($z < 0.1$) can mimic evolving dark energy.
- **Compounding deliverable:** A rigorous forensic report pinpointing *exactly* which data points drive the crack in $\Lambda\text{CDM}$.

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
