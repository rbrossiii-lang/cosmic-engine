---
name: boltzmann-cosmology-lss
description: Use CAMB (exact Einstein-Boltzmann CMB & matter power spectra) and Colossus (dark matter halo mass functions & collapse) to validate Cosmic Engine solvers and run Phase 8 halo-collapse / Weinberg anthropic habitability simulations.
---

# Exact Boltzmann Cosmology & LSS Skill (`camb` + `colossus`)

Use this skill when you need arXiv-grade exact CMB/LSS Boltzmann calculations (`camb`) or dark-matter halo mass functions and collapse statistics (`colossus`).

## Environment Setup

Always run with `/home/antigravity/.venv-cosmo/bin/python`. If missing, run `bash scripts/setup_physics_stack.sh`.

## When to Use `camb` vs `src/cosmology.py`
- **Inside fast MCMC / Importance Sampling loops** (`10^4`–`10^5` calls): Keep using Cosmic Engine's vectorized `src/cosmology.py`, `src/growth.py`, and `src/dark_sector.py`.
- **For exact calibration, red-team cross-checks, full $C_\ell$ spectra, exact $r_d$, $z_*$, $P(k, z)$, and massive-neutrino transfer functions:** Use `camb`.

---

## 1. Exact Boltzmann Cosmology with `camb`

### Verified Invocation Pattern

```python
import camb

pars = camb.set_params(
    H0=67.36,
    ombh2=0.02237,
    omch2=0.1200,
    mnu=0.06,
    omk=0.0,
    tau=0.0544,
    As=2.1e-9,
    ns=0.9649,
    lmax=2000,
)
# Optional dynamical dark energy (PPF handles phantom crossing w = -1 cleanly!)
# pars.set_dark_energy(w=-0.84, wa=-0.64, dark_energy_model='ppf')

pars.set_matter_power(redshifts=[0.0, 0.5, 1.0], kmax=2.0)
results = camb.get_results(pars)
derived = results.get_derived_params()
s8 = results.get_sigma8_0()
# Exact acoustic & growth benchmarks:
# rdrag = 147.103 Mpc, zstar = 1089.91, sigma8 = 0.8112

# Full CMB angular power spectra (muK^2)
powers = results.get_cmb_power_spectra(pars, CMB_unit='muK')
tot_cl = powers['total']  # columns: TT, EE, BB, TE

# Linear matter power spectrum P(k, z)
kh, z, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=1.0, npoints=200)
```

> **Tip:** Always pass `dark_energy_model='ppf'` when testing phantom-crossing dark energy ($w_0 w_a$CDM) in `camb`, otherwise the default fluid model errors when $w(z)$ crosses $-1$.

---

## 2. Dark Matter Halos & Structure Collapse with `colossus`

`colossus` implements 40+ peer-reviewed halo mass function, bias, concentration, and accretion-history models — ideal for **Phase 8 (Counterfactual Universes & Weinberg's Anthropic Bound)**.

### Verified Invocation Pattern

```python
from colossus.cosmology import cosmology as col_cosmo
from colossus.lss import mass_function, peaks

# Use Planck18 or register a custom counterfactual cosmology
cosmo = col_cosmo.setCosmology('planck18')

# Custom counterfactual universe (always pass persistence="" to avoid stale disk caches!):
# params = dict(flat=True, H0=67.36, Om0=0.315, Ob0=0.0493, sigma8=0.811, ns=0.965, de_model='w0wa', w0=-0.84, wa=-0.64)
# cosmo = col_cosmo.setCosmology('counterfactual_run1', params, persistence="")

# Milky-Way scale halo mass (1e12 Msun/h)
M = 1e12
R_L = peaks.lagrangianR(M)                                  # NOTE: lives in colossus.lss.peaks, NOT cosmo!
sigma_M = cosmo.sigma(R_L, z=0.0)                           # RMS linear density fluctuation
dn_dlnM = mass_function.massFunction(
    M, z=0.0, mdef='200m', model='tinker08', q_out='dndlnM'
)
# Also available: model='press74' (Press-Schechter), 'sheth99', 'despali16'
# q_out='f' returns collapse fraction f(sigma)
```

> **Unified Bridge Shortcut (Recommended):** Use `src/physics_bridge.py` (`UniverseState`, `run_cmb_and_background`, `run_halos`) to run fast native + CAMB cross-checks and ephemeral Colossus halo runs cleanly — see `ARCHITECTURE.md`.

### Best Uses in Cosmic Engine
- Validate `src/growth.py` Eisenstein-Hu + AP approximations against exact `camb` $P(k, z)$ and $f\sigma_8(z)$ to sub-percent precision.
- Compute galaxy-halo collapse fractions across $(\Lambda, \Omega_m, Q, \Sigma m_\nu, w(z))$ grids in Phase 8 using `colossus` (`tinker08`, `press74`, `sheth99`) to map Weinberg's anthropic dark-energy bound.
