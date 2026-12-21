# Cosmic Engine — System Context Graph & Architecture

**A single-glance flight map connecting Cosmic Engine's public datasets, fast native solvers (`src/`), external precision physics & chemistry engines, workspace skills, and experiments across the full cosmic timeline.**

> **Execution environment:** `/home/antigravity/.venv-cosmo/bin/python` · Setup script: `scripts/setup_physics_stack.sh` · Verification suite: `scripts/verify_physics_bridge.py`

---

## 1. Cosmic-Timeline Context Graph

```mermaid
flowchart TD
    subgraph DATA["Public Telescope & Nuclear Archives"]
        D_INF["data/inflation/ (Planck18, ACT DR6, SPT-3G, BK18)"]
        D_CMB["Planck18 Compressed + Growth RSD (data/growth_rsd/)"]
        D_BG["DESI DR2 + SNe (Pantheon+, Dovekie, Union3) + 32 CC"]
        D_GW["data/ligo/ (273 GWTC BBH Mergers)"]
        D_NUC["PRyMrates + JINA ReacLib + Cooke+18 D/H & Aver+21 Yp"]
    end

    subgraph NATIVE["Fast Native Solvers (< 1 ms, MCMC-ready)"]
        S_INF["src/inflation.py + src/inflation_arena.py"]
        S_COS["src/cosmology.py + src/growth.py"]
        S_DE["src/dark_sector.py + src/equation_discovery.py"]
        S_BH["src/ccbh.py + src/gwtc_ccbh.py"]
        S_LIKE["src/datasets.py + src/likelihoods.py + src/inference.py"]
    end

    subgraph EXT["External Precision Engines (0.5 - 25 s)"]
        E_PRYM["external/PRyMordial (BBN 12/63-net & weak rates)"]
        E_CAMB["camb (Exact Boltzmann CMB & P(k,z))"]
        E_COL["colossus (Tinker08 & Press-Schechter Halos)"]
        E_PYNA["pynucastro (3-alpha Hoyle & C12/O16 rates)"]
        E_CHEM["pyscf + ase (RHF/DFT/X2C Quantum Chemistry)"]
    end

    BRIDGE["src/physics_bridge.py (UniverseState + evaluate_universe)"]

    subgraph EXP["Experiments & Knowledge Outputs"]
        EXP_H1["Horizon I: exp01 - exp05 (Dark Energy, CCBH, Symbolic Laws)"]
        EXP_P6["Phase 6: exp06_inflation_quantum_to_cosmos.py (Inflation)"]
        EXP_P7["Phase 7: exp07 (First 3 Minutes & BBN)"]
        EXP_P8["Phase 8: exp08 (Counterfactual Habitability Map)"]
        OUT["results/ + LAB_LOG.md + LEARNING_GUIDE.md + docs/ (Mobile App)"]
    end

    D_INF --> S_INF
    D_BG --> S_LIKE
    D_CMB --> S_LIKE
    D_GW --> S_BH
    S_COS --> S_LIKE
    S_DE --> S_LIKE
    S_BH --> S_LIKE
    S_INF --> EXP_P6
    S_LIKE --> EXP_H1
    S_LIKE --> EXP_P6

    S_INF --> BRIDGE
    S_COS --> BRIDGE
    D_NUC --> E_PRYM
    D_NUC --> E_PYNA
    E_PRYM --> BRIDGE
    E_CAMB --> BRIDGE
    E_COL --> BRIDGE
    E_PYNA --> BRIDGE
    E_CHEM --> BRIDGE

    BRIDGE --> EXP_P7
    BRIDGE --> EXP_P8
    EXP_H1 --> OUT
    EXP_P6 --> OUT
    EXP_P7 --> OUT
    EXP_P8 --> OUT
```

---

## 2. Engine & Module Ownership Matrix

| Layer / Module | Role & Physics Owned | Key Public Symbols | Speed Class | When to Use |
| :--- | :--- | :--- | :--- | :--- |
| **`src/physics_bridge.py`** | Unified cross-epoch orchestrator (`UniverseState` $\to$ 6 engines) | `UniverseState`, `evaluate_universe`, `run_inflation`, `run_bbn`, `run_cmb_and_background`, `run_halos`, `run_stellar_nuclear`, `run_chemistry` | `~1-5s` cached | End-to-end Phase 7/8 pipelines, cross-engine chaining, counterfactual tests |
| **`src/full_cmb.py`** | Phase 10 full-sky exact `CAMB 2.0.5` CMB (`plik_lite_v22` 613 bins, `low-ℓ` `TT+EE`, `PR4` lensing & ISW) + parallel GN/IS Bayesian engine | `PlanckPlikLite2018`, `PlanckLowPy2018`, `PlanckPR4Lensing`, `PlanckPR4ISWLensing`, `FullSkyJointLikelihood`, `run_full_cmb_inference` | `~0.8s/call` (4 workers) | Exact `TT/TE/EE/φφ/Tφ`, `A_L`, `Σm_ν` & DE Boltzmann inference |
| `src/quantum_bounce.py` | Mission Spine Stage 4 LQC holonomy bounce, 3-axis Bianchi-I LQC, Ekpyrotic BKL erasure, Mukhanov–Sasaki bounce modes & `SPA+BK18+DESI2` bridge | `lqc_parameters`, `solve_lqc_background_and_riemann`, `solve_bianchi1_lqc_bounce`, `solve_ekpyrotic_anisotropic`, `solve_bounce_perturbations`, `solve_lqc_inflaton_dynamics`, `confront_bounces_with_real_cmb`, `export_stage4_toy_payload` | `< 20 ms`–`4 s` | LQC / Ekpyrotic bounce trajectories, shear BKL tests & bounce CMB ripples |
| `src/no_boundary.py` | Mission Spine Stage 3 Wick-rotated 4D $S^4$ geometry, `DOP853` Wheeler–DeWitt tunneling, complex HH instantons, `SPA+BK18+DESI2` amplitude check & Picard–Lefschetz stability | `verify_south_pole_geometry`, `solve_wdw_tunneling`, `solve_complex_no_boundary_instanton`, `confront_no_boundary_with_real_cmb`, `analyze_picard_lefschetz_stability`, `export_stage3_toy_payload` | `< 10 ms`–`2 s` | Imaginary-time South Pole geometry, WDW tunneling & quantum stability |
| `src/singularity_wall.py` | Mission Spine Stage 2 4D Christoffel-Riemann curvature, Raychaudhuri focusing+shear, 8 quantum breakdown walls & BK18/BGV ceiling | `SingularityProfile`, `verify_4d_riemann_numerical`, `analyze_singularity_wall`, `integrate_raychaudhuri_with_shear`, `evaluate_inflation_singularity_bound`, `export_stage2_toy_payload` | `< 15 ms` | Curvature invariants (`K, R, Weyl^2`), Kasner shear & Planck breakdown sims |
| `src/clock_rewind.py` | Mission Spine Stage 1 thermal SM FLRW clock rewind (`a=1 -> 1e-32`), real-data likelihood & JSON toy export | `CosmicRecipe`, `RewindTrajectory`, `rewind_universe`, `evaluate_recipe_against_real_data`, `export_toy_payload` | `< 5 ms` | Rewinding `t(a)`, `R_p(t)`, `g_*(T)`, age-crisis & singularity-wall sims |
| `src/cosmology.py` | Flat FLRW expansion `E(z)`, BAO distances, CMB shift priors, GP spline `w(a)` | `E_flat_w0wa`, `E_flat_general`, `cmb_early_observables_exact`, `bao_predictions`, `hubble_predictions` | `< 0.5 ms` | Inside MCMC / Importance Sampling likelihoods |
| `src/growth.py` | Eisenstein-Hu `T(k)` + 90-step RK4 linear growth + AP RSD `f*sigma8` | `eisenstein_hu_sigma_unnorm`, `compute_uncoupled_growth`, `compute_coupled_growth`, `chi2_growth_rsd` | `< 1 ms` | RSD growth likelihoods & Poisson inflation-to-galaxy bridge |
| `src/inflation.py` | Klein-Gordon inflation ODE, Mukhanov-Sasaki quantum modes, reheating, symbolic `V(phi)` | `solve_inflation_observables`, `solve_mukhanov_sasaki_mode`, `solve_reheating_from_w_tre`, `build_symbolic_inflaton_library` | `1-50 ms` | Primordial `(n_s, r, alpha_s)` & quantum-to-classical evolution |
| `src/inflation_arena.py` | Public CMB/BK18/DESI 2D chain grids + joint Early-CMB + Late-Universe chains | `InflationArchive`, `EarlyCMBJointLikelihood`, `precompute_inflation_surface`, `run_early_cmb_bayesian` | `1-5 ms` | Inflation Bayesian Evidence (`ln Z`) & cross-horizon tests |
| `src/bbn.py` | Phase 7 BBN observational archives, First-3-Min trajectory, 2D `PRyMordial` emulators & `pynucastro` audit | `run_bbn_extended`, `run_bbn_ombh2_sweep`, `trace_first_three_minutes`, `BBN2DEmulator`, `compare_prym_vs_pynucastro_rates`, `weighted_mean_quasars` | `<0.02 ms` emu | Phase 7 `Y_p`, `D/H`, `Li7/H`, `DeltaNeff`, `xi_nu` & constant sweeps |
| `src/habitability.py` | Phase 8 counterfactual growth, Weinberg bounds, DE eschatology, `pynucastro` stellar ODE & `PySCF X2C` chemistry | `CosmicGrowthOutcome`, `evaluate_lambda_counterfactual`, `evaluate_dark_energy_eschatology`, `evaluate_lambda_q_grid`, `simulate_stellar_helium_burning`, `run_relativistic_x2c_alpha_sweep` | `<1 ms–3s` | Phase 8 `(Lambda, Q_prim)` habitable island, Hoyle & `X2C` sweeps |
| `src/varying_constants.py` | Phase 9 cross-domain bridge: `PySCF X2C` clocks & `NH3`/`CH3OH` tunneling, scalar $\Delta\phi(z)$, Peebles+`CAMB` recombination, `PRyMordial` varying-constants & 5-scale likelihood | `VaryingConstantsConstraint`, `ScalarFieldTrajectory`, `CMBRecombinationEmulator`, `CrossScaleVaryingConstantsLikelihood`, `compute_clock_z_ladder_x2c`, `compute_nh3_inversion_sensitivity`, `compute_ch3oh_torsion_sensitivity`, `bbn_varying_constants` | `<1 ms` emu | Horizon III Phase 9 varying-$(\alpha, \mu, m_e)$ across 5 scales |
| `src/dark_sector.py` | Non-BH interacting DM $\to$ DE solver & extended gravity / expansion laws | `DarkSectorHistory`, `solve_dark_sector_transfer`, `x_pede`, `x_barboza_alcaniz`, `E_cardassian_mp` | `< 1 ms` | Conserved-baryon dark-sector transfer & extended DE models |
| `src/ccbh.py` | Cosmologically Coupled Black Hole (`M ~ a^k`) + Fermi-Dirac massive neutrinos | `CCBHHistory`, `solve_ccbh_history`, `solve_lcdm_mnu`, `sfrd_psi`, `rho_nu_h2` | `< 1 ms` | CCBH background & baryon-depletion neutrino mass tests |
| `src/gwtc_ccbh.py` | Re-project LIGO/Virgo/KAGRA BBH catalogs & compute CCBH merger survival | `load_gwtc_bbh_catalog`, `reproject_catalog_to_cosmology`, `evaluate_ccbh_survival_suite`, `evaluate_mixture_fraction_limit` | `10-200 ms` | Multi-messenger gravitational-wave population tests |
| `src/equation_discovery.py` | Symbolic expansion law generator & rapid AIC/BIC screening | `SymbolicCandidate`, `generate_symbolic_library`, `fast_chi2_direct_x`, `optimize_symbolic_candidate` | `< 0.5 ms` | Autonomous symbolic discovery of `E(z)` / `rho_DE(z)` |
| `src/datasets.py` | Loaders & projected SN covariance matrices for public survey archives | `load_desi_dr2_bao`, `load_pantheon_plus`, `load_des_sn5yr`, `load_union3`, `load_cosmic_chronometers`, `load_growth_rsd`, `load_planck2018_cmb_prior` | Load once | Loading any Horizon I/II background or RSD archive |
| `src/likelihoods.py` | Unified joint multi-probe cosmological log-likelihood & priors | `MultiProbeLikelihood`, `chi2_sn` | `< 1 ms` | Multi-probe parameter estimation & model comparison |
| `src/inference.py` | MAP optimizer, `emcee` MCMC, & Student-$t$ Importance Sampling (`ln Z`) | `optimize_map`, `run_bayesian_inference`, `delta_chi2_to_sigma` | `1-30 s` | Exact Bayesian Evidence `ln Z` & posterior estimation |
| **`external/PRyMordial`** | Precision BBN (`aTid` neutrino decoupling, QED weak rates, 12/63-net) | `PRyM.PRyM_init`, `PRyM.PRyM_main.PRyMclass` (wrap via `run_bbn`) | `~1-24 s` | Phase 7 `N_eff`, `Y_p`, `D/H`, `He3/H`, `Li7/H` & BSM BBN |
| **`camb` (2.0.5)** | Exact Einstein-Boltzmann CMB spectra `C_l`, `r_drag`, `z_*`, `P(k,z)` | `camb.set_params`, `camb.get_results` (wrap via `run_cmb_and_background`) | `~2-5 s` | Exact CMB/LSS calibration & red-team solver cross-checks |
| **`colossus` (1.4.1)** | Dark-matter halo mass functions, variance `sigma(M)`, & collapse | `colossus.cosmology.cosmology.setCosmology`, `colossus.lss.mass_function`, `colossus.lss.peaks` | `~0.1-0.7 s` | Phase 8 galaxy halo abundance & Weinberg anthropic bound |
| **`pynucastro` (3.2.0)** | JINA ReacLib / StarLib nuclear rates, binding energies, ODE networks | `ReacLibLibrary`, `Nucleus`, `PythonNetwork` (wrap via `run_stellar_nuclear`) | `15s` cold / `<1 ms` cached | Stellar `3-alpha` Hoyle & `C12(a,g)O16` yields; BBN rate audits |
| **`pyscf` + `ase`** | Ab initio electronic Schrödinger equation (RHF, B3LYP, X2C) | `ase.build.molecule`, `pyscf.gto`, `pyscf.scf`, `pyscf.dft` (wrap via `run_chemistry`) | `< 1 s` | Molecular stability (`H2O` atomization, dipole, bond length) |

### Workspace Skills (`.agents/skills/`)
- `.agents/skills/bbn-nuclear-physics/SKILL.md` — `PRyMordial` + `pynucastro` workflows, working-dir/cache rules, & observational BBN anchors.
- `.agents/skills/boltzmann-cosmology-lss/SKILL.md` — `camb` + `colossus` workflows, PPF dark energy, & `sigma8` calibration checks.
- `.agents/skills/quantum-chemistry-habitability/SKILL.md` — `pyscf` + `ase` molecular calculations & fundamental-constant scaling.

---

## 3. Parameter & Unit Handoff Contract

`UniverseState` in `src/physics_bridge.py` acts as the single source of truth and converts automatically into each engine's native convention:

| Quantity | `UniverseState` Field | `src/cosmology.py` & `src/growth.py` | `CAMB` | `Colossus` | `PRyMordial` | `PySCF` / `pynucastro` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Hubble rate | `H0` `[km/s/Mpc]` | `h = H0 / 100` | `H0` `[km/s/Mpc]` | `H0` `[km/s/Mpc]` | Not used (`rad`-dom.) | — |
| Baryon density | `ombh2` ($\Omega_b h^2$) | `omega_b_h2` | `ombh2` | `Ob0 = ombh2 / h^2` | `Omegabh2` **AND** `eta0b = Omegabh2_to_eta0b * Omegabh2` | — |
| Total matter | `ombh2`, `omch2`, `sum_mnu_ev` | `omega_m = (ombh2 + omch2 + mnu/93.14)/h^2` | `ombh2`, `omch2`, `mnu` `[eV]` | `Om0 = omega_m` | `DeltaNeff = n_eff - 3.0444` | — |
| Primordial scalar | `logA`, `n_s`, `alpha_s` | `logA`, `n_s`, `alpha_s` | `As = 1e-10 * exp(logA)`, `ns`, `nrun` | `sigma8` (from CAMB/growth), `ns` | — | — |
| Dark energy | `w0`, `wa` | `w0`, `wa` | `set_dark_energy(w0, wa, 'ppf')` | `de_model='w0wa', w0, wa` | — | — |
| Helium mass frac. | Output `bbn.yp_cmb` | Implicit in `r_d` fit | `YHe = bbn.yp_cmb` | — | `YPCMB()`, `YPBBN()` | — |
| Microphysics | `alpha_em`, `m_e_mev`, `m_n_mev`, `m_p_mev`, `tau_n_s`, `hoyle_energy_shift_mev` | — | — | — | `alphaem`, `sW2`, `me`, `mn`, `mp`, `tau_n`, `GN` | `PySCF`: Hartree / Bohr / Debye scaled via `alpha_em`, `m_e_mev`; `pynucastro`: CGS & MeV |

> [!WARNING]
> **Critical Engine Gotchas (handled automatically inside `src/physics_bridge.py`):**
> 1. **`PRyMordial` `cwd` & `working_dir`:** `PRyM_init.py` captures `os.getcwd()` on first import to load `PRyMrates/`. Always `os.chdir(external/PRyMordial)` before importing `PRyM`, and restore `cwd` afterward.
> 2. **`PRyMordial` `Omegabh2` vs `eta0b`:** `PRyM_main.py` reads `PRyMini.eta0b`, **not** `PRyMini.Omegabh2`! Changing `Omegabh2`, `T0CMB`, or `GN` without recomputing `s0CMB`, `n0CMB`, `rhocOverh2`, `Omegabh2_to_eta0b`, and `eta0b` silently ignores your parameter change.
> 3. **`PRyMordial` Numba `@njit` constant capture:** `PRyM_thermo.py` compiles `rho_e_int`, `drho_e_dT_int`, `p_e_int` with `@njit`, baking `PRyMini.me` in at import time. Counterfactual `m_e` sweeps must disable `numba_flag` and reload `PRyM.PRyM_thermo`.
> 4. **`PRyMordial` weak-rate cache protection:** Non-SM runs (`alpha_em`, `m_e`, `m_n`, `m_p`, `g_newton_ratio` changed) must set `compute_nTOp_flag=True` and `save_nTOp_flag=False` so counterfactual weak rates never overwrite `PRyMrates/nTOp/*.txt`.
> 5. **`CAMB` phantom crossing:** Passing `w0 + wa < -1` or `w0 < -1` without `dark_energy_model='ppf'` triggers a CAMB fluid instability error. Always use `ppf` whenever `(w0, wa) != (-1, 0)`.
> 6. **`Colossus` namespace & cache:** `lagrangianR(M)` lives in `colossus.lss.peaks`, **not** on `Cosmology`. Always pass `persistence=""` (and unique/cleaned names) so counterfactual sweeps neither collide on cached interpolation tables nor write to `~/.colossus/`.
> 7. **`PySCF` open-shell spin:** Atoms like `H` (`spin=1`) and `O` (`spin=2`) require `spin = 2*S` and `UHF`/`UKS`.

### Honest Scope & Model Approximations in `src/physics_bridge.py`
- **`run_bbn` (`PRyMordial`):** Computes early-universe thermal decoupling, weak $n \leftrightarrow p$ freeze-out, and nuclear yields from first principles for `(ombh2, delta_neff, tau_n_s, alpha_em, m_e_mev, m_n_mev, m_p_mev, g_newton_ratio, t_cmb_k)`. *Caveat:* `PRyMordial`'s tabulated 12/63 nuclear reaction rates (`key_primat_rates/`) are experimental SM rates unless nuclear shift flags (`NP_nuclear_flag`, `NP_delta_*`) are explicitly varied.
- **`run_stellar_nuclear` (`pynucastro`):** Evaluates exact JINA ReacLib rates at `temp_k` and models `hoyle_energy_shift_mev` via the leading resonant Boltzmann factor $\exp(-\Delta E_R / k_B T)$ (fast analytical bridge; full stellar evolution tracks require solving a coupled 1D hydrostatic stellar model).
- **`run_chemistry` (`PySCF` + `ASE`):** Solves the ab initio electronic Schrödinger equation in atomic units once per `(method, basis, use_x2c)` and applies exact non-relativistic scaling laws ($E_h \propto \alpha^2 m_e$, $a_0 \propto (\alpha m_e)^{-1}$, $\mu \propto \alpha^{-1/2} m_e^{-1}$) for instantaneous counterfactual sweeps; pass `use_x2c=True` for relativistic two-component Dirac-Coulomb baselines.

---

## 4. Public Data Inventory & Provenance Map

| Dataset Directory | Observational Content | Fetcher Script | Loader Symbol | Consuming Experiments |
| :--- | :--- | :--- | :--- | :--- |
| `data/desi_dr2/` | 13 DESI DR2 BAO measurements (`z = 0.295–2.33`) + cov | `scripts/fetch_data.sh` | `src.datasets.load_desi_dr2_bao` | `exp01`–`exp06` |
| `data/pantheon_plus/` | 1,590 Pantheon+SH0ES Type Ia SNe + stat+sys cov | `scripts/fetch_data.sh` | `src.datasets.load_pantheon_plus` | `exp02`–`exp06` |
| `data/des_sn5yr/` | DES-Dovekie 5YR SNe (`DES-Dovekie_HD.csv`, `STAT+SYS.npz`) | `scripts/fetch_data.sh` | `src.datasets.load_des_sn5yr` | `exp02`–`exp06` |
| `data/des_sn5yr_legacy/` | Legacy Vincenzi+24 DES-SN5YR SNe (1,829 SNe) | `scripts/fetch_data.sh` | `src.datasets.load_des_sn5yr_legacy` | `exp03` |
| `data/union3/` | Union3 SNe (22 spline nodes + cov) | `scripts/fetch_data.sh` | `src.datasets.load_union3` | `exp03`–`exp06` |
| `data/cosmic_chronometers/` | 32 Cosmic Chronometer `H(z)` measurements + Moresco+20 cov | `scripts/fetch_data.sh` | `src.datasets.load_cosmic_chronometers` | `exp03`–`exp06` |
| `data/growth_rsd/` | 24 RSD `f*sigma8(z)` measurements (`primary_24`, `gold_17`) | `scripts/fetch_data.sh` | `src.datasets.load_growth_rsd` | `exp05`, `exp06` |
| `data/ligo/` | 273 deduplicated GWTC-2.1–5.0 BBH mergers (`391` total) | `scripts/fetch_gwtc_catalogs.py` | `src.gwtc_ccbh.load_gwtc_bbh_catalog` | `exp04` |
| `data/inflation/` | Planck18 / ACT DR6 / SPT-3G D1 / BK18 / DESI2 chains & 2D grids | `scripts/fetch_data.sh` + `scripts/extract_inflation_archives.py` | `src.inflation_arena.InflationArchive` | `exp06` |
| `data/planck_r3/` | Planck 2018 R3 full/binned `TT/TE/EE` + minimum-theory spectra | `scripts/fetch_data.sh [9/9]` | `src.origin_showdown` | `exp15`, `exp16` |
| `data/planck_full/` & `data/cmb_lensing/planck_pr4/` | Planck 2018 `plik_lite_v22` (613 bins, full cov), `low-ℓ` `TT+EE`, `PR4 NPIPE` lensing & ISW-lensing | `scripts/fetch_data.sh [10/10]` | `src.full_cmb` | `exp16` |

---

## 5. Experiment Lineage & Horizon II/III Plug-In Map (`exp01`–`exp16`)

| Experiment | Phase & Status | Core Modules / Engines Wired | Results Directory |
| :--- | :--- | :--- | :--- |
| `experiments/exp01_baseline_arena.py` | Phase 0 ✅ | `cosmology.py`, `datasets.py` (DESI DR2) | `results/exp01_baseline_arena/` |
| `experiments/exp02_multiprobe_arena.py` | Phase 1 ✅ | `cosmology.py`, `likelihoods.py`, `inference.py` | `results/exp02_multiprobe_arena/` |
| `experiments/exp03_calibration_audit_and_modelfree.py` | Phase 2–3 ✅ | `cosmology.py`, `likelihoods.py`, `inference.py` (GP spline + low-$z$ audit) | `results/exp03_calibration_audit_and_modelfree/` |
| `experiments/exp04_ccbh_and_gwtc_multimessenger.py` | Phase 4 ✅ | `ccbh.py`, `gwtc_ccbh.py`, `likelihoods.py`, `inference.py` | `results/exp04_ccbh_and_gwtc_multimessenger/` |
| `experiments/exp05_equation_discovery_and_dark_sector.py` | Phase 5 ✅ | `equation_discovery.py`, `dark_sector.py`, `growth.py`, `likelihoods.py` | `results/exp05_equation_discovery_and_dark_sector/` |
| `experiments/exp06_inflation_quantum_to_cosmos.py` | Phase 6 ✅ | `inflation.py`, `inflation_arena.py`, `growth.py`, `equation_discovery.py` | `results/exp06_inflation_quantum_to_cosmos/` |
| `experiments/exp07_bbn_first_three_minutes.py` | Phase 7 ✅ | `bbn.py`, `physics_bridge.py`, `external/PRyMordial`, `pynucastro`, `camb`, `datasets.py` | `results/exp07_bbn_first_three_minutes/` |
| `experiments/exp08_counterfactual_habitability.py` | Phase 8 ✅ | `habitability.py`, `physics_bridge.py`, `camb`, `colossus`, `pynucastro`, `pyscf`, `growth.py` | `results/exp08_counterfactual_habitability/` |
| `experiments/exp09_quantum_to_cosmos_bridge.py` | Phase 9 ✅ | `varying_constants.py`, `physics_bridge.py`, `bbn.py`, `dark_sector.py`, `inference.py`, `camb`, `pyscf` | `results/exp09_quantum_to_cosmos_bridge/` |
| `experiments/exp10_rewinding_the_clock.py` | **Spine Stage 1** ✅ | `clock_rewind.py`, `cosmology.py`, `datasets.py`, `likelihoods.py`, `inference.py`, `camb`, `external/PRyMordial` | `results/exp10_rewinding_the_clock/` |
| `experiments/exp11_singularity_wall.py` | **Spine Stage 2** ✅ | `singularity_wall.py`, `clock_rewind.py`, `datasets.py`, `likelihoods.py`, `inference.py`, `inflation_arena.py` | `results/exp11_singularity_wall/` |
| `experiments/exp12_hawking_no_boundary.py` | **Spine Stage 3** ✅ | `no_boundary.py`, `singularity_wall.py`, `inflation.py`, `inflation_arena.py` | `results/exp12_hawking_no_boundary/` |
| `experiments/exp13_quantum_bounce.py` | **Spine Stage 4** ✅ | `quantum_bounce.py`, `singularity_wall.py`, `clock_rewind.py`, `inflation.py`, `inflation_arena.py` | `results/exp13_quantum_bounce/` |
| `experiments/exp14_tunneling_eternal_inflation.py` | **Spine Stage 5** ✅ | `tunneling_eternal.py`, `no_boundary.py`, `inflation.py`, `inflation_arena.py` | `results/exp14_tunneling_eternal_inflation/` |
| `experiments/exp15_stage6_reality_check.py` | **Spine Stage 6** ✅ | `origin_showdown.py`, `camb`, `no_boundary.py`, `quantum_bounce.py`, `tunneling_eternal.py` | `results/exp15_stage6_reality_check/` |
| `experiments/exp16_full_cmb_boltzmann_arena.py` | **Phase 10** ✅ | `full_cmb.py`, `dark_sector.py`, `growth.py`, `datasets.py`, `camb` (`plik_lite` + `PR4` lensing & ISW) | `results/exp16_full_cmb_boltzmann_arena/` |

**Knowledge & Curriculum Outputs:** Every cycle updates `LAB_LOG.md`, `README.md`, `ROADMAP.md`, `LEARNING_GUIDE.md`, `CURRICULUM.md`, `MISSION_SPINE.md`, and the self-contained mobile study web app under `docs/` (`docs/index.html`, `docs/data.js`, `docs/app.js`, plus interactive HTML simulators in `docs/toys/` including `phase10_full_sky_cmb.html`).

---

## 6. 5-Second Decision Tree for Autonomous Runs

1. **Running a 10,000-sample MCMC or symbolic search?** Use native vectorized `src/` modules (`cosmology.py`, `growth.py`, `dark_sector.py`, `inflation.py`) — never put `CAMB` or `PRyMordial` inside a raw MCMC inner loop without caching or grid interpolation.
2. **Need an exact CMB / BBN / Halo / Chemistry benchmark or red-team check?** Call `src/physics_bridge.py` (`UniverseState`, `evaluate_universe`, or individual `run_*` adapters).
3. **Writing Phase 7 (`exp07`)?** Use `run_bbn(state, smallnet=False, nuclear_rates="primat"|"nacreii")` for PRIMAT vs NACRE II systematic checks (`Y_p`, `D/H`, `Li7/H`, `N_eff`), cross-check nuclear rates with `pynucastro`, and pass `yp_cmb` to `run_cmb_and_background` for Planck consistency (`r_drag_camb` tracks `N_eff`, while `r_drag_fast` assumes SM `N_eff = 3.044`).
4. **Writing Phase 8 (`exp08`)?** Sweep counterfactual universes via `UniverseState.counterfactual(...)` + `evaluate_universe(...)` to map Weinberg's halo-collapse bound (`colossus`), triple-alpha C/O synthesis (`pynucastro`), and water/carbon quantum stability (`pyscf`) on one common grid; for non-CPL `E(z)` or interacting dark-sector counterfactuals, combine `src/dark_sector.py` + `src/growth.py` (`compute_coupled_growth`) or `colossus` `wz_function`.

```python
from src.physics_bridge import UniverseState, evaluate_universe, run_bbn

# Phase 7: Compare PRIMAT vs NACRE II nuclear systematics at Planck18
s_sm = UniverseState.planck18()
bbn_primat = run_bbn(s_sm, smallnet=False, nuclear_rates="primat")
bbn_nacre  = run_bbn(s_sm, smallnet=False, nuclear_rates="nacreii")

# Phase 8: End-to-end counterfactual habitability check across all 6 engines
s_cf = UniverseState.counterfactual("HighLambda_ShiftHoyle", H0=72.0, hoyle_energy_shift_mev=0.05)
report = evaluate_universe(s_cf)
print(report.summary_table())
```
