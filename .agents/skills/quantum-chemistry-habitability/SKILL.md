---
name: quantum-chemistry-habitability
description: Use PySCF and ASE for first-principles quantum chemistry (Hartree-Fock, DFT, bond dissociation energies, water polarity, carbon bonding) to connect Cosmic Engine Phase 8 counterfactual universes to molecular stability and habitability.
---

# Ab Initio Quantum Chemistry & Habitability Skill (`pyscf` + `ase`)

Use this skill when connecting nuclear/cosmological physics to real atomic and molecular chemistry — computing binding energies, bond lengths, dipole moments, ionization potentials, and chemical stability directly from the quantum-mechanical Schrödinger equation.

## Environment Setup

Always run with `/home/antigravity/.venv-cosmo/bin/python`. If missing, run `bash scripts/setup_physics_stack.sh`.

---

## 1. Molecular Electronic Structure with `ASE` + `PySCF`

`ase.build.molecule` provides verified 3D geometries for dozens of astrophysically and biologically critical molecules (`H2`, `H2O`, `CO`, `CO2`, `CH4`, `NH3`, `HCN`, `CH3OH`, `H2CO`, etc.), and `pyscf` solves their quantum electronic structure in `< 1s` on CPU.

### Verified Invocation Pattern

```python
import numpy as np
from ase.build import molecule
from pyscf import gto, scf, dft

def ase_to_pyscf_atoms(name: str) -> str:
    atoms = molecule(name)
    return "; ".join(
        f"{sym} {x:.6f} {y:.6f} {z:.6f}"
        for sym, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.get_positions())
    )

# 1. Hartree-Fock (fast baseline)
mol = gto.M(atom=ase_to_pyscf_atoms("H2O"), basis="6-31g", verbose=0)
mf = scf.RHF(mol).run()
dip_debye = float(np.linalg.norm(mf.dip_moment(verbose=0)))
# Verified benchmark: E_tot = -75.983417 Ha, dipole = 2.643 Debye (0.67s)

# 2. Density Functional Theory (B3LYP for accurate bond energies & astrochemistry)
mf_dft = dft.RKS(mol)
mf_dft.xc = "b3lyp"
e_h2o = mf_dft.kernel()
```

### Computing Bond Dissociation & Atomization Energies

For open-shell atoms (e.g., `H`, `C`, `O`), set `spin = 2*S` (number of unpaired electrons: `H=1`, `C=2`, `O=2`) and use unrestricted `scf.UHF` or `dft.UKS`:

```python
e_H = dft.UKS(gto.M(atom="H 0 0 0", basis="6-31g", spin=1, verbose=0), xc="b3lyp").run().e_tot
e_O = dft.UKS(gto.M(atom="O 0 0 0", basis="6-31g", spin=2, verbose=0), xc="b3lyp").run().e_tot
HA_TO_EV = 27.211386245988
atomization_eV = (2 * e_H + e_O - e_h2o) * HA_TO_EV
```

---

## 2. Counterfactual Constants & Habitability Bridge (Phase 8)

In atomic units ($\hbar = m_e = e = 4\pi\epsilon_0 = 1$), non-relativistic electronic energies scale with the Hartree energy $E_h = \alpha^2 m_e c^2$ and lengths with the Bohr radius $a_0 = \hbar / (\alpha m_e c)$, while vibrational zero-point energies scale as $(m_e / m_p)^{1/2} E_h$ and relativistic spin-orbit / fine-structure shifts scale as $\alpha^2 E_h$.

Using `pyscf`:
- Compute exact non-relativistic potential energy curves $E(R)$ for key cosmic/life molecules ($\mathrm{H}_2$ primordial cooling, $\mathrm{H}_2\mathrm{O}$ polar solvent, $\mathrm{CO}$ vs $\mathrm{CH}_4$ carbon chemistry).
- Include relativistic effects via `mf.x2c()` (exact two-component Dirac-Coulomb Hamiltonian) when testing how larger fine-structure constant $\alpha$ destabilizes heavy atoms or alters chemical bonding.
- Couple `pynucastro` C/O stellar yields with `pyscf` molecular stability to map the full **Quantum $\to$ Nuclear $\to$ Chemical $\to$ Galactic** habitability island!

> **Unified Bridge Shortcut (Recommended):** Use `src/physics_bridge.py` (`UniverseState`, `run_chemistry`, `evaluate_universe`) for cached `PySCF` baselines + instantaneous counterfactual $(\alpha_{\mathrm{em}}, m_e, m_p)$ sweeps — see `ARCHITECTURE.md`.
