---
name: bbn-nuclear-physics
description: Run precision Big Bang Nucleosynthesis (PRyMordial) and nuclear astrophysics reaction networks (pynucastro) for Cosmic Engine Phase 7 (First Three Minutes) and Phase 8 (stellar carbon/oxygen forging and varying-constant counterfactuals).
---

# BBN & Nuclear Astrophysics Skill (`PRyMordial` + `pynucastro`)

Use this skill whenever working on Big Bang Nucleosynthesis (BBN), primordial light-element abundances ($Y_p$, $\mathrm{D}/\mathrm{H}$, $^3\mathrm{He}/\mathrm{H}$, $^7\mathrm{Li}/\mathrm{H}$, $N_{\mathrm{eff}}$), nuclear reaction networks, or stellar element forging (pp-chain, CNO cycle, triple-alpha Hoyle state $^{12}\mathrm{C}$/$^{16}\mathrm{O}$).

## Environment Setup

Always run with `/home/antigravity/.venv-cosmo/bin/python`. If `external/PRyMordial` or `pynucastro` is missing, run:

```bash
bash scripts/setup_physics_stack.sh
```

---

## 1. Precision Big Bang Nucleosynthesis with `PRyMordial`

`external/PRyMordial` (Burns, Tait & Valli, EPJC 2024; `vallima/PRyMordial`) solves early-universe thermodynamics with non-instantaneous neutrino decoupling, beyond-Born weak $n \leftrightarrow p$ freeze-out (QED + finite-mass + thermal corrections), and stiff 12-reaction or 63-reaction nuclear networks.

### Critical Working-Directory Gotcha

`PRyM_init.py` sets `working_dir = os.getcwd()` at import time to load `PRyMrates/`. Always `os.chdir(prym_root)` **before** importing `PRyM.PRyM_init` or `PRyM.PRyM_main` (and restore `cwd` in a `finally` block).

### Verified Standard-Model Invocation Pattern

```python
import os, sys
from pathlib import Path

prym_root = Path("/home/antigravity/rbrossiii-lang/cosmic-engine/external/PRyMordial")
sys.path.insert(0, str(prym_root))
orig_cwd = os.getcwd()
os.chdir(prym_root)
try:
    import PRyM.PRyM_init as PRyMini
    PRyMini.aTid_flag = True            # non-instantaneous neutrino decoupling
    PRyMini.compute_bckg_flag = True    # solve thermal background ODE
    PRyMini.compute_nTOp_flag = True    # set False only after saving weak-rate tables once
    PRyMini.save_nTOp_flag = True       # caches PRyMrates/nTOp/*.txt for faster repeat runs
    PRyMini.smallnet_flag = True        # True = 12 key reactions (fast); False = full 63 reactions

    # Optional parameter overrides (Standard Model or Counterfactual / BSM):
    # CRITICAL: PRyM_main reads PRyMini.eta0b, NOT Omegabh2 directly!
    # Always recompute eta0b whenever Omegabh2, T0CMB, or GN changes:
    # PRyMini.Omegabh2 = 0.02237
    # PRyMini.eta0b = PRyMini.Omegabh2_to_eta0b * PRyMini.Omegabh2
    # PRyMini.tau_n = 878.4             # neutron lifetime [s]
    # PRyMini.NP_nTOp_flag = True; PRyMini.NP_delta_nTOp = 0.05  # shift weak rates
    # WARNING: If changing PRyMini.me, set PRyMini.numba_flag = False & reload PRyM_thermo (Numba @njit bakes me in!).

    import PRyM.PRyM_main as PRyMmain
    run = PRyMmain.PRyMclass()
    print(
        f"Neff={run.Neff():.4f}, Yp_CMB={run.YPCMB():.5f}, Yp_BBN={run.YPBBN():.5f}, "
        f"D/H={run.DoH():.4e}, He3/H={run.He3oH():.4e}, Li7/H={run.Li7oH():.4e}"
    )
finally:
    os.chdir(orig_cwd)
```

> **Unified Bridge Shortcut (Recommended):** Instead of managing `os.chdir`, `eta0b` sync, Numba reloads, and weak-rate cache protection manually, use `src/physics_bridge.py` (`UniverseState`, `run_bbn`, `run_stellar_nuclear`) — see `ARCHITECTURE.md`.

> **Return tuple note:** Prefer the named methods (`.Neff()`, `.YPCMB()`, `.YPBBN()`, `.DoH()`, `.He3oH()`, `.Li7oH()`) over raw indexing of `run.PRyMresults()`, which returns `[Neff, Omeganurel, OneOverOmeganunr, YPCMB, YPBBN, DoHx1e5, He3oHx1e5, Li7oHx1e10]`.

### Verified Standard Model Benchmark (12-reaction PRIMAT network, Planck18 $\Omega_b h^2 = 0.02237$)
- $N_{\mathrm{eff}} = 3.0444$
- $Y_p^{\mathrm{CMB}} = 0.2455$, $Y_p^{\mathrm{BBN}} = 0.24691$
- $\mathrm{D}/\mathrm{H} = 2.4453 \times 10^{-5}$
- $^3\mathrm{He}/\mathrm{H} \approx 1.04 \times 10^{-5}$
- $^7\mathrm{Li}/\mathrm{H} = 5.525 \times 10^{-10}$ (illustrating the Cosmic Lithium Problem!)

### Real Observational Anchors for Likelihoods
- **Primordial Deuterium (Cooke+2018 quasar absorption):** $\mathrm{D}/\mathrm{H} = (2.527 \pm 0.030) \times 10^{-5}$
- **Primordial Helium-4 (Aver+2021 / PDG):** $Y_p = 0.245 \pm 0.003$
- **Planck 2018 CMB baryon density:** $\Omega_b h^2 = 0.02237 \pm 0.00015$ ($\eta_{10} \approx 6.12$)
- **Cosmic Lithium Problem (Sbordone+2010 Spite plateau):** $^7\mathrm{Li}/\mathrm{H} \approx (1.58 \pm 0.31) \times 10^{-10}$ (factor $\sim 3\times$ lower than SBBN prediction — classic red-team & nuclear-physics puzzle!)

---

## 2. Nuclear Astrophysics & Stellar Element Forging with `pynucastro`

`pynucastro` provides JINA ReacLib and StarLib experimental nuclear reaction rates, nuclear masses, binding energies, and automated ODE network generation.

### Verified Invocation Pattern

```python
import pynucastro as pyna

rl = pyna.ReacLibLibrary()
# Example: BBN + triple-alpha + oxygen forging nuclei
nuc_list = ["p", "n", "d", "he3", "he4", "c12", "o16"]
sub_lib = rl.linking_nuclei(nuc_list)
rates = sub_lib.get_rates()

# Inspect nuclear binding energies (MeV/nucleon)
for name in nuc_list:
    nuc = pyna.Nucleus(name)
    print(f"{name:4s}: A={nuc.A:2d}, Z={nuc.Z:2d}, B/A={nuc.nucbind:.3f} MeV")

# Build an executable Python ODE network for stellar burning or custom BBN tests
net = pyna.PythonNetwork(libraries=[sub_lib])
# Evaluate rates at stellar core temperature T = 1.5e8 K (triple-alpha regime)
for r in rates[:5]:
    print(r, f"rate(1.5e8 K) = {r.eval(1.5e8):.3e}")
```

### Best Uses in Cosmic Engine
- **Phase 7:** Cross-check `PRyMordial` nuclear rates against JINA ReacLib / StarLib uncertainties and map the deuterium bottleneck & baryon-to-photon ($\eta_{10}$) habitability window.
- **Phase 8:** Model the triple-alpha Hoyle resonance ($3\,^4\mathrm{He} \to {}^{12}\mathrm{C}$) and $^{12}\mathrm{C}(\alpha,\gamma)^{16}\mathrm{O}$ ratio under counterfactual nuclear binding energies to test why stars can forge both carbon and oxygen.
