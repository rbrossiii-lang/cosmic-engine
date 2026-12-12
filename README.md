# Cosmic Engine 🌌🕳️

**An autonomous, compounding open-data cosmology & black-hole research lab.**

> 📱 **Mobile & iPad Study App:** Watch the full 6-stage video curriculum, check off lessons, save study notes, and follow live telescope discoveries at **[rbrossiii-lang.github.io/cosmic-engine](https://rbrossiii-lang.github.io/cosmic-engine/)** (tap *Share → Add to Home Screen* on iPhone/iPad).

We are using real, public telescope data — **DESI DR2** (3D map of tens of millions of galaxies), **Pantheon+**, **DES-Dovekie / DES-SN5YR**, & **Union3** (thousands of exploding stars), **Planck** (the Big Bang's afterglow), **Cosmic Chronometers** (32 direct galaxy-clock expansion measurements), and **LIGO/Virgo/KAGRA GWTC-2.1–5.0** (273 colliding binary black holes) — to investigate the biggest unsolved mystery in modern physics:

> **What is powering the accelerating expansion of the universe, how did quantum fluctuations in the first fraction of a second create stars, galaxies, and us, and what makes a cosmos capable of life? Is dark energy dying over time, a subtle measurement illusion, or part of a deeper origin law?**

---

## Why This Lab Exists
1. **Compounding Science:** Every run builds on the last — adding datasets, upgrading statistical rigor, inventing/testing new mathematical models, and ruthlessly trying to *disprove* our own best results (null tests, jackknife checks, cross-survey blind tests, synthetic null injections).
2. **Plain-English Learning:** Every technical milestone is translated into intuitive, high-school-physics-friendly explanations in [`CURRICULUM.md`](CURRICULUM.md), [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md), and [`LAB_LOG.md`](LAB_LOG.md).
3. **100% Reproducible:** Every number, chart, and claim comes from real public data and open Python code.

---

## Repository Map
- [`CURRICULUM.md`](CURRICULUM.md) — **100% free, video-first learning curriculum** from high-school physics to frontier cosmic origins & existential questions.
- [`ROADMAP.md`](ROADMAP.md) — Our compounding 8-phase research plan (Horizon I: dark energy & black holes $\to$ Horizon II: cosmic inflation, nucleosynthesis & habitable counterfactual universes).
- [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md) — Plain-English field guide to cosmic expansion, redshift, dark energy, calibration traps, Gaussian Processes, and black holes.
- [`LAB_LOG.md`](LAB_LOG.md) — Running lab notebook updated after every automated research cycle.
- [`AUTOMATION_PROMPT.md`](AUTOMATION_PROMPT.md) — The exact 2x/day autonomous orchestrator prompt.
- `scripts/fetch_data.sh` & `scripts/fetch_gwtc_catalogs.py` — Reproducibly download DESI DR2, Pantheon+, DES-Dovekie, Legacy DES-SN5YR, Union3, Cosmic Chronometers, and LIGO/Virgo/KAGRA GWTC catalogs.
- `src/` — Core vectorized cosmological physics (`cosmology.py`), coupled CCBH + massive-neutrino ODE solver (`ccbh.py`), GWTC multi-messenger population engine (`gwtc_ccbh.py`), multi-probe datasets (`datasets.py`), likelihoods (`likelihoods.py`), and Bayesian Evidence engine (`inference.py`).
- `experiments/` — Numbered, self-contained scientific experiments (`exp01`, `exp02`, `exp03`, `exp04`, ...).
- `results/` — Machine-readable JSON scorecards, publication plots, and plain-English takeaways.

---

## Current Scoreboard (Cycle 3 — Phase 4: CCBH Cosmology vs 259 LIGO/Virgo/KAGRA BBHs)

### 1. Cosmological Bayesian Evidence Arena (`DESI DR2 + Planck CMB + 32 CC + Supernovae`)

| Dataset | $\Lambda$CDM $\chi^2$ | $w_0 w_a$CDM $\Delta\chi^2$ ($\Delta\ln Z$) | CCBH Trinca $k=3$ [3p] $\Delta\chi^2$ ($\Delta\ln Z$) | CCBH Madau $k=3$ [3p] $\Delta\chi^2$ ($\Delta\ln Z$) | CCBH Thawing $k<3$ [4p] $\Delta\chi^2$ ($\Delta\ln Z$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No SNe (`DESI + CMB + CC`)** | 29.89 | -7.10 (+0.14) | **-2.27 (+0.34)** | +2.58 (-1.42) | -4.33 (-0.75) |
| **+ Pantheon+** (1,590 SNe) | 1435.70 | -7.28 (-1.30) | +1.92 (-1.77) | +12.37 (-6.32) | **-7.54 (+0.58)** |
| **+ DES-Dovekie** (1,820 SNe) | 1665.01 | -10.42 (+0.25) | +3.33 (-2.48) | +15.76 (-8.01) | **-8.91 (+1.21)** |
| **+ Union3** (22 binned nodes) | 58.32 | **-13.25 (+2.29)** | +1.08 (-1.36) | — | **-8.88 (+1.63)** |

### 2. Multi-Messenger Guillotine: 259 `FAR < 1/yr` GWTC-2.1–5.0 BBHs ($m_{\mathrm{th}} = 2.0 M_\odot$)

| Hypothesis / Dataset Split | Delay-Time Prior | $\log_{10} P_{\mathrm{surv}}$ (MC 95% Opt.) | Rejection ($\sigma$) | Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **GWTC-2.1/3 O1–O3** ($N=69, m_2$) | Log-Uniform ($1/t_d$) | -2.66 (-2.65) | 3.50$\sigma$ | Tension only |
| **GWTC-4.1/5.0 O4 New** ($N=190, m_2$) | Log-Uniform ($1/t_d$) | **-7.10** (-7.14) | **5.72$\sigma$** | Falsified by O4 alone! |
| **Combined 259 BBHs ($m_1$ Conservative)** | Log-Uniform ($1/t_d$) | **-7.02** (-6.83) | **5.69$\sigma$** | Falsified on $m_1$ alone! |
| **Combined 259 BBHs ($k=3, m_2$)** | Log-Uniform ($1/t_d$) | **-9.76** (-9.84) | **6.70$\sigma$** | **Decisively Falsified** |
| **Cosmo Champion Thawing ($k=2.71, m_2$)** | Log-Uniform ($1/t_d$) | **-8.37** (-8.44) | **6.21$\sigma$** | **Cosmo Winner Falsified** |
| **Combined 259 BBHs ($k=3, m_2$)** | `Trinca24` $\text{SFRD} \times 1/t_d$ | **-21.82** (-22.05) | **10.02$\sigma$** | Crushed by cosmic noon |
| **Combined 259 BBHs ($k=3, m_2$)** | Peters (1964) GW Inspiral | **-88.29** (-88.36) | **20.16$\sigma$** | Crushed by $m^3$ decay |

### Key Cycle 3 Discoveries (`results/exp04_ccbh_and_gwtc_multimessenger/`)
1. **Cosmology Loves Baryon-to-DE Thawing (`CCBH_Trinca_Thawing`, $k \approx 2.71$):** Removing constant vacuum $k=3$ in favor of a thawing exponent $k \approx 2.70\text{–}2.76$ beats $\Lambda$CDM across **all** supernova surveys (`Pantheon+`: $\Delta\chi^2 = -7.54, \Delta\ln Z = +0.58$; `DES-Dovekie`: $\Delta\chi^2 = -8.91, \Delta\ln Z = +1.21$; `Union3`: $\Delta\chi^2 = -8.88, \Delta\ln Z = +1.63$) with **1 fewer parameter** than $w_0 w_a$CDM — mimicking phantom crossing purely through baryon depletion!
2. **Neutrino-Mass Relief Confirmed:** Standard $\Lambda$CDM on `DESI DR2 + Planck CMB + CC` squeezes $\Sigma m_\nu$ against $0$ ($\text{median } 0.011\text{ eV}$, $95\% < 0.086\text{ eV}$, $P(>0.059\text{ NO}) = 11\%$). Baryon conversion in `CCBH_Trinca` relaxes it to $\Sigma m_\nu = 0.056\text{ eV}$ ($95\% < 0.156\text{ eV}$, $48\% > \text{NO}$) while preserving $71.7\%$ cosmic baryons; `CCBH_Madau` pushes $\Sigma m_\nu = 0.128\text{ eV}$ ($82\% > \text{NO}$) but fails SN/BAO fits ($\Delta\ln Z = -6.32$ to $-8.01$).
3. **259 LIGO/Virgo/KAGRA Black Holes Destroy Physical BH Coupling ($k \approx 3$ and $k = 2.71$):** Even with the most conservative unweighted $1/t_d$ delay times, O4's low-mass binaries push $k=3$ to **$6.70\sigma$** ($5.69\sigma$ on primary $m_1$ alone!) and cosmology's $k=2.71$ favorite to **$6.21\sigma$** ($5.18\sigma$ on $m_1$). Two-channel mixture bounds force $f_{\text{CCBH}} < 13.9\%$ ($95\%$ CL) and $k \lesssim 1.4$ ($w_{\text{phys}} \gtrsim -0.47$, non-accelerating), while even hyper-generous escape hatches ($m_{\text{th}} = 1.2 M_\odot, t_{\min} = 0.01\text{ Gyr}, z_{\max} = 20$) leave $5.08\sigma$ exclusion!
4. **Triple Red-Team Knockout:** (a) Required conversion $\Xi = 1.27\text{–}2.00$ exceeds theoretical Chabrier metal-poor stellar IMF black-hole remnant yields ($f_{\text{BH}} \le 0.0708$) by **$18\times\text{–}28\times$**; (b) 250 BBHs with $\chi_{\text{eff}}$ show zero redshift spin dilution ($\rho = +0.029, p = 0.65$); (c) `30%` of the $28\text{–}42 M_\odot$ PPISN peak smears below $20 M_\odot$ at birth. *Bonus Cycle 2 Link:* Floating Cycle 2's $\Delta M_{\text{low-}z}$ absorbs part of `DES-Dovekie`'s thawing preference ($\Delta\ln Z = -1.29$ vs $\Lambda$CDM+step), whereas `Pantheon+` still favors thawing ($\Delta\chi^2 = -5.15$ at $\Delta M_{\text{low-}z} = +0.0055$).
5. **Plots:** [`results/exp04_ccbh_and_gwtc_multimessenger/`](results/exp04_ccbh_and_gwtc_multimessenger/) (`fig1_ccbh_cosmo_arena_and_de_density.png` through `fig5_redteam_sfrd_imf_and_lowz_step.png`).

*Previous Cycle 2 Calibration Audit archive:* [`results/exp03_calibration_audit_and_modelfree/`](results/exp03_calibration_audit_and_modelfree/).
