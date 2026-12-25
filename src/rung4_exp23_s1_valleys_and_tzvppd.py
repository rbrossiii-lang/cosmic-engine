#!/usr/bin/env python3
"""Rung 4 Sprint 1 (exp23) — [SME-1] Valley Library Expansion (13 -> 17+) & def2-TZVPPD Spot-Check.

Executes two audit-driven quantum chemistry deliverables strictly importing `src/quantum_core.py`:
  1. `def2-TZVPPD` Basis Convergence Spot-Check (`IEF-PCM, eps=78.4, grid=3, leb=17`) on the
     9 exact verified geometries from `exp22_s1_valleys.json`:
     `OH_minus`, `H2O`, `CH2O`, `HCOO_minus`, `HCOOH`, `CH3O_minus`, `CH3OH`,
     `glycolaldehyde_enolate`, `glycolaldehyde`.
     Reports `SVPD -> TZVPD -> TZVPPD` ladder convergence for `R9_cannizzaro_alkaline`,
     `R9_formic_deprot`, `R2_deprot_GA` (`pKa(GA)` converged to `def2-TZVPPD`), and
     `R9_methoxide_protonation`.
  2. Expand Rung 4 verified `N_imag = 0` valleys from 13 -> 17+ (`CH2_OH_2`, `HOCH2CN`,
     `Z_enediol`, `MGX`, `DHA`, and `glyceraldehyde` if within wall budget):
     - `HF/3-21G(IEF-PCM, eps=78.4)` pre-optimization on de-novo perturbed (`>= 0.15 A`) seeds;
       `HOCH2CN` seeded directly from `exp22_s1_irc_r11_r08.json` PC endpoint.
     - Tight `DF-B3LYP/def2-SVP` (`IEF-PCM, eps=78.4`, `def2-universal-jkfit`, `symmetry=False`)
       optimization + analytical Hessian (`N_imag = 0`, COM dipole, exact `CM1_PER_FREQ_AU`,
       cross-checked against `native_pyscf_thermo_summary`).
     - `def2-TZVP` SP at `eps=78.4` & `60.9` (plus `def2-SVPD` & `def2-TZVPD` SPs for neutral
       partners participating in anion reactions).
  3. Compute newly unlocked atom/charge/spin-balanced `dG_rxn_1M` (`298.15 K` & `353.15 K`,
     `eps=78.4` & `60.9`) using `quantum_core.verify_reaction_spin_balance`, comparing `R1_hyd`
     directly against Rung 3 `TS8` (`-4.14 kcal/mol`).

Strict single-core budget (`OMP/OPENBLAS/MKL=1`, `mol.max_memory=3000`).
Zero empirical force fields, zero biology lookup tables, zero hardcoded machine paths.
"""

from __future__ import annotations

import os

# Must precede numpy/pyscf imports to enforce strict 1-core, 3 GB memory cap.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYSCF_MAX_MEMORY"] = "3000"

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.data import atomic_masses, atomic_numbers, covalent_radii
from ase.optimize import BFGS
from pyscf import gto, lib, scf
from pyscf.data import nist
from pyscf.hessian import thermo as pyscf_thermo

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quantum_core import (  # noqa: E402
    build_df_solvent_mf,
    choose_basis_for_charge,
    com_dipole_debye,
    filter_positive_real_freqs_au,
    hess_2d_to_4d,
    native_pyscf_thermo_summary,
    verify_reaction_spin_balance,
    water_dielectric_ref,
    water_pkw,
)

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
BOARD_DIR = RESULTS_DIR / "expert_board"
EXP22_VALLEYS_JSON = RESULTS_DIR / "exp22_s1_valleys.json"
EXP22_IRC_JSON = RESULTS_DIR / "exp22_s1_irc_r11_r08.json"
OUT_JSON = RESULTS_DIR / "exp23_s1_valleys_and_tzvppd.json"
BOARD_JSON = BOARD_DIR / "exp23_s1_quantum_chemist.json"

# Exact NIST physical constants from PySCF
HA_TO_KCAL_MOL = float(nist.HARTREE2J * nist.AVOGADRO / 4184.0)
HA_PER_BOHR_TO_EV_PER_ANG = float(nist.HARTREE2EV / nist.BOHR)
R_KCAL_MOL_K = float(nist.BOLTZMANN * nist.AVOGADRO / 4184.0)
R_L_ATM_MOL_K = float(nist.BOLTZMANN * nist.AVOGADRO / 101.325)
AU2HZ = (nist.HARTREE2J / (nist.ATOMIC_MASS * nist.BOHR_SI ** 2)) ** 0.5 / (2.0 * math.pi)
CM1_PER_FREQ_AU = float(AU2HZ / nist.LIGHT_SPEED_SI * 1e-2)

EPS_298 = water_dielectric_ref(298.15)  # 78.40
EPS_353 = water_dielectric_ref(353.15)  # 60.90
PKW_298 = water_pkw(298.15)  # 14.00
PKW_353 = water_pkw(353.15)  # 12.60
BULK_WATER_M = 55.5
P_STD_ATM = 1.0
P_STD_PA = 101325.0
DF_AUX = "def2-universal-jkfit"
MAX_MEM_MB = 3000
RUNG3_TS8_REF_DG_KCAL_MOL = -4.14

TZVPPD_SPECIES = [
    "OH_minus",
    "H2O",
    "CH2O",
    "HCOO_minus",
    "HCOOH",
    "CH3O_minus",
    "CH3OH",
    "glycolaldehyde_enolate",
    "glycolaldehyde",
]

# Neutral molecules that also act as partners in anion reactions (receive SVPD + TZVPD SPs).
ANION_PARTNER_NEUTRALS = {
    "CH2_OH_2",
    "Z_enediol",
    "DHA",
    "glyceraldehyde",
}

TZVPPD_LADDER_REACTIONS: List[Dict[str, Any]] = [
    {
        "id": "R9_cannizzaro_alkaline",
        "label": "2 CH2O + OH- -> HCOO- + CH3OH",
        "stoich": {"CH2O": -2, "OH_minus": -1, "HCOO_minus": 1, "CH3OH": 1},
    },
    {
        "id": "R9_formic_deprot",
        "label": "HCOOH + OH- -> HCOO- + H2O",
        "stoich": {"HCOOH": -1, "OH_minus": -1, "HCOO_minus": 1, "H2O": 1},
    },
    {
        "id": "R2_deprot_GA",
        "label": "glycolaldehyde + OH- -> glycolaldehyde_enolate + H2O",
        "stoich": {"glycolaldehyde": -1, "OH_minus": -1, "glycolaldehyde_enolate": 1, "H2O": 1},
    },
    {
        "id": "R9_methoxide_protonation",
        "label": "CH3O- + H2O -> CH3OH + OH-",
        "stoich": {"CH3O_minus": -1, "H2O": -1, "CH3OH": 1, "OH_minus": 1},
    },
]

NEW_UNLOCKED_REACTIONS: List[Dict[str, Any]] = [
    {"id": "R1_hyd", "label": "CH2O + H2O -> CH2(OH)2", "stoich": {"CH2O": -1, "H2O": -1, "CH2_OH_2": 1}},
    {"id": "R9_methanediol_deprot", "label": "CH2(OH)2 + OH- -> CH2(OH)O- + H2O", "stoich": {"CH2_OH_2": -1, "OH_minus": -1, "CH2_OH_O_minus": 1, "H2O": 1}},
    {"id": "R2_enol_neutral", "label": "glycolaldehyde -> Z_enediol", "stoich": {"glycolaldehyde": -1, "Z_enediol": 1}},
    {"id": "R2_enolate_to_Z_enediol", "label": "glycolaldehyde_enolate + H2O -> Z_enediol + OH-", "stoich": {"glycolaldehyde_enolate": -1, "H2O": -1, "Z_enediol": 1, "OH_minus": 1}},
    {"id": "R8_R11_strecker", "label": "CH2O + HCN -> HOCH2CN", "stoich": {"CH2O": -1, "HCN": -1, "HOCH2CN": 1}},
    {"id": "R_mgx_from_CH2O_GA", "label": "glycolaldehyde + CH2O -> MGX + H2O", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "MGX": 1, "H2O": 1}},
    {"id": "R2b_enol_to_DHA", "label": "Z_enediol + CH2O -> DHA", "stoich": {"Z_enediol": -1, "CH2O": -1, "DHA": 1}},
    {"id": "R3_aldol1_DHA", "label": "glycolaldehyde + CH2O -> DHA", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "DHA": 1}},
    {"id": "R10_mgx_tar_from_DHA", "label": "DHA -> MGX + H2O", "stoich": {"DHA": -1, "MGX": 1, "H2O": 1}},
    {"id": "R2b_enol_to_GA", "label": "Z_enediol + CH2O -> glyceraldehyde", "stoich": {"Z_enediol": -1, "CH2O": -1, "glyceraldehyde": 1}},
    {"id": "R3_aldol1_GA", "label": "glycolaldehyde + CH2O -> glyceraldehyde", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "glyceraldehyde": 1}},
    {"id": "R3_isom_DHA_to_GA", "label": "DHA -> glyceraldehyde", "stoich": {"DHA": -1, "glyceraldehyde": 1}},
    {"id": "R10_mgx_tar_from_GA", "label": "glyceraldehyde -> MGX + H2O", "stoich": {"glyceraldehyde": -1, "MGX": 1, "H2O": 1}},
]


# ---------------------------------------------------------------------------
# Internal-coordinate 3D builders (VSEPR initial guesses; perturbed >=0.15 A)
# ---------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Zero-length direction vector.")
    return v / n


def _place_atom(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, angle_deg: float, dihedral_deg: float
) -> np.ndarray:
    bc = _unit(c - b)
    ab = _unit(b - a)
    n1 = np.cross(ab, bc)
    if np.linalg.norm(n1) < 1e-8:
        trial = np.array([1.0, 0.0, 0.0]) if abs(bc[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        n1 = np.cross(trial, bc)
    n1 = _unit(n1)
    n2 = np.cross(n1, bc)
    th = math.radians(180.0 - angle_deg)
    ph = math.radians(dihedral_deg)
    d_dir = bc * math.cos(th) + (n2 * math.cos(ph) + n1 * math.sin(ph)) * math.sin(th)
    return c + bond_len * _unit(d_dir)


def _trigonal_h(center: np.ndarray, b1: np.ndarray, b2: np.ndarray, bond_len: float) -> np.ndarray:
    return center + bond_len * _unit(-(_unit(b1 - center) + _unit(b2 - center)))


def _tetrahedral_pair(
    center: np.ndarray, b1: np.ndarray, b2: np.ndarray, bond_len: float, half_angle_deg: float = 54.5
) -> Tuple[np.ndarray, np.ndarray]:
    u1 = _unit(b1 - center)
    u2 = _unit(b2 - center)
    bis = _unit(-(u1 + u2))
    perp = _unit(np.cross(u1, u2))
    th = math.radians(half_angle_deg)
    return (
        center + bond_len * (bis * math.cos(th) + perp * math.sin(th)),
        center + bond_len * (bis * math.cos(th) - perp * math.sin(th)),
    )


def _make_ch2_oh_2() -> Tuple[List[str], np.ndarray]:
    # Gauche-gauche C2 conformer (anomeric stabilization in water)
    c = np.array([0.0, 0.0, 0.0])
    o1 = np.array([1.41, 0.0, 0.0])
    a = math.radians(111.0)
    o2 = c + 1.41 * np.array([math.cos(a), math.sin(a), 0.0])
    h1, h2 = _tetrahedral_pair(c, o1, o2, 1.09, 54.5)
    ho1 = _place_atom(o2, c, o1, 0.96, 108.0, 65.0)
    ho2 = _place_atom(o1, c, o2, 0.96, 108.0, 65.0)
    return ["C", "O", "O", "H", "H", "H", "H"], np.array([c, o1, o2, h1, h2, ho1, ho2])


def _make_z_enediol() -> Tuple[List[str], np.ndarray]:
    # Cis-enediol with intramolecular O-H...O hydrogen bond
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([1.34, 0.0, 0.0])
    a = math.radians(123.0)
    o1 = c1 + 1.36 * np.array([math.cos(a), math.sin(a), 0.0])
    o2 = _place_atom(o1, c1, c2, 1.36, 123.0, 0.0)
    h1 = _trigonal_h(c1, c2, o1, 1.09)
    h2 = _trigonal_h(c2, c1, o2, 1.09)
    ho1 = _place_atom(c2, c1, o1, 0.97, 108.0, 180.0)
    ho2 = _place_atom(c1, c2, o2, 0.97, 107.0, 0.0)
    return ["C", "C", "O", "O", "H", "H", "H", "H"], np.array([c1, c2, o1, o2, h1, h2, ho1, ho2])


def _make_mgx() -> Tuple[List[str], np.ndarray]:
    # s-trans methylglyoxal (CH3-CO-CHO)
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([1.52, 0.0, 0.0])
    a = math.radians(121.0)
    o1 = c1 + 1.21 * np.array([math.cos(a), math.sin(a), 0.0])
    o2 = _place_atom(o1, c1, c2, 1.21, 118.0, 180.0)
    c3 = _place_atom(o1, c1, c2, 1.50, 118.0, 0.0)
    h1 = _trigonal_h(c1, c2, o1, 1.10)
    h3a = _place_atom(o2, c2, c3, 1.09, 109.5, 0.0)
    h3b = _place_atom(o2, c2, c3, 1.09, 109.5, 120.0)
    h3c = _place_atom(o2, c2, c3, 1.09, 109.5, 240.0)
    return ["C", "C", "C", "O", "O", "H", "H", "H", "H"], np.array(
        [c1, c2, c3, o1, o2, h1, h3a, h3b, h3c]
    )


def _make_dha() -> Tuple[List[str], np.ndarray]:
    # Dihydroxyacetone (HOCH2-CO-CH2OH) with dual intramolecular H-bonds to C=O
    c2 = np.array([0.0, 0.0, 0.0])
    o2 = np.array([1.22, 0.0, 0.0])
    a = math.radians(121.0)
    c1 = c2 + 1.52 * np.array([math.cos(a), math.sin(a), 0.0])
    c3 = c2 + 1.52 * np.array([math.cos(a), -math.sin(a), 0.0])
    o1 = _place_atom(o2, c2, c1, 1.42, 111.0, 0.0)
    o3 = _place_atom(o2, c2, c3, 1.42, 111.0, 0.0)
    h1a, h1b = _tetrahedral_pair(c1, c2, o1, 1.09, 54.0)
    h3a, h3b = _tetrahedral_pair(c3, c2, o3, 1.09, 54.0)
    ho1 = _place_atom(c2, c1, o1, 0.97, 107.0, 0.0)
    ho3 = _place_atom(c2, c3, o3, 0.97, 107.0, 0.0)
    return ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"], np.array(
        [c1, c2, c3, o1, o2, o3, h1a, h1b, h3a, h3b, ho1, ho3]
    )


def _make_glyceraldehyde() -> Tuple[List[str], np.ndarray]:
    # D/L-glyceraldehyde (HOCH2-CH(OH)-CHO)
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([1.51, 0.0, 0.0])
    a = math.radians(122.0)
    o1 = c1 + 1.21 * np.array([math.cos(a), math.sin(a), 0.0])
    c3 = _place_atom(o1, c1, c2, 1.52, 111.0, 130.0)
    o2 = _place_atom(o1, c1, c2, 1.42, 110.0, 10.0)
    o3 = _place_atom(c1, c2, c3, 1.42, 111.0, -65.0)
    h1 = _trigonal_h(c1, c2, o1, 1.10)
    h2 = c2 + 1.10 * _unit(-(_unit(c1 - c2) + _unit(c3 - c2) + _unit(o2 - c2)))
    h3a, h3b = _tetrahedral_pair(c3, c2, o3, 1.09, 54.0)
    ho2 = _place_atom(c1, c2, o2, 0.97, 107.0, 0.0)
    ho3 = _place_atom(c2, c3, o3, 0.97, 107.0, -60.0)
    return ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"], np.array(
        [c1, c2, c3, o1, o2, o3, h1, h2, h3a, h3b, ho2, ho3]
    )


def perturb_3d(coords: np.ndarray, seed: int, r_min: float = 0.15, r_max: float = 0.22) -> np.ndarray:
    """Deterministic >=0.15 A spherical 3D perturbation to break all symmetry."""
    rng = np.random.default_rng(seed)
    out = np.asarray(coords, dtype=float).copy()
    for i in range(len(out)):
        vec = rng.normal(size=3)
        vec /= max(float(np.linalg.norm(vec)), 1e-12)
        out[i] += vec * float(rng.uniform(r_min, r_max))
    return out


def bond_signature(symbols: Sequence[str], coords: np.ndarray, scale: float = 1.28) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    n = len(symbols)
    for i in range(n):
        ri = covalent_radii[atomic_numbers[symbols[i]]]
        for j in range(i + 1, n):
            rj = covalent_radii[atomic_numbers[symbols[j]]]
            if float(np.linalg.norm(coords[i] - coords[j])) <= scale * (ri + rj):
                pairs.append((i, j))
    return pairs


def formula_counts(symbols: Sequence[str]) -> Dict[str, int]:
    c = Counter(symbols)
    return {el: int(c[el]) for el in sorted(c)}


def std_1atm_to_1M_kcal(T_K: float) -> float:
    return float(R_KCAL_MOL_K * T_K * math.log(R_L_ATM_MOL_K * T_K))


def _center_com(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    masses = np.array([atomic_masses[atomic_numbers[s]] for s in symbols], dtype=float)
    arr = np.asarray(coords_ang, dtype=float)
    return arr - np.average(arr, axis=0, weights=masses)


def _set_mem(mf: Any, max_mem_mb: int = MAX_MEM_MB) -> Any:
    mf.mol.max_memory = int(max_mem_mb)
    return mf


def _detect_c2_symmetry(symbols: Sequence[str], coords_ang: np.ndarray, tol_ang: float = 0.08) -> bool:
    """Lightweight diagnostic check for near-C2 symmetry about principal inertia axes."""
    centered = _center_com(symbols, coords_ang)
    masses = np.array([atomic_masses[atomic_numbers[s]] for s in symbols], dtype=float)
    inertia = np.zeros((3, 3), dtype=float)
    for m, r in zip(masses, centered):
        inertia += m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    _, vecs = np.linalg.eigh(inertia)
    for k in range(3):
        axis = vecs[:, k]
        # 180-deg rotation: r' = 2*(r.a)*a - r
        rot = 2.0 * np.outer(centered @ axis, axis) - centered
        matched = True
        used = set()
        for i, (si, ri) in enumerate(zip(symbols, rot)):
            best_j, best_d = -1, 1e9
            for j, (sj, rj) in enumerate(zip(symbols, centered)):
                if j in used or sj != si:
                    continue
                d = float(np.linalg.norm(ri - rj))
                if d < best_d:
                    best_d, best_j = d, j
            if best_j < 0 or best_d > tol_ang:
                matched = False
                break
            used.add(best_j)
        if matched:
            return True
    return False


# ---------------------------------------------------------------------------
# Calculators: HF/3-21G(IEF-PCM) pre-opt & DF-B3LYP(IEF-PCM) tight opt
# ---------------------------------------------------------------------------
def _hf_321g_pcm_preopt(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int,
    spin: int,
    eps: float = EPS_298,
    steps: int = 45,
) -> Tuple[np.ndarray, int, float]:
    """Fast HF/3-21G(IEF-PCM) pre-optimization from symmetry-broken coordinates."""

    class _HFPcmCalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self._dm: Optional[np.ndarray] = None

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            mol = gto.M(
                atom=[
                    (s, tuple(float(x) for x in xyz))
                    for s, xyz in zip(atoms.get_chemical_symbols(), atoms.get_positions())
                ],
                basis="3-21g",
                charge=int(charge),
                spin=int(spin),
                unit="Angstrom",
                symmetry=False,
                max_memory=MAX_MEM_MB,
                verbose=0,
            )
            mf = scf.RHF(mol) if int(spin) == 0 else scf.UHF(mol)
            mf = mf.PCM()
            mf.with_solvent.method = "IEF-PCM"
            mf.with_solvent.eps = float(eps)
            mf.with_solvent.lebedev_order = 11
            mf.with_solvent.verbose = 0
            mf.max_cycle = 120
            mf.conv_tol = 1e-7
            mf.verbose = 0
            if self._dm is not None:
                mf.kernel(dm0=self._dm)
            else:
                mf.kernel()
            if not mf.converged:
                mf.kernel()
            if not mf.converged:
                raise RuntimeError(f"HF/3-21G(IEF-PCM) failed to converge (q={charge})")
            self._dm = mf.make_rdm1()
            self.results["energy"] = float(mf.e_tot) * float(nist.HARTREE2EV)
            if "forces" in properties:
                gobj = mf.nuc_grad_method()
                gobj.verbose = 0
                grad = np.asarray(gobj.kernel(), dtype=float)
                self.results["forces"] = -grad * HA_PER_BOHR_TO_EV_PER_ANG

    at = Atoms(symbols=list(symbols), positions=np.asarray(coords_ang, dtype=float))
    at.calc = _HFPcmCalc()
    opt = BFGS(at, logfile=None, maxstep=0.18)
    opt.run(fmax=0.05, steps=steps)
    forces = at.get_forces()
    max_f = float(np.max(np.linalg.norm(forces, axis=1)))
    return _center_com(symbols, at.get_positions()), int(opt.nsteps), max_f


def _make_df_pcm_calc(
    basis: str, charge: int, spin: int, eps: float, grid_level: int, lebedev_order: int, conv_tol: float
) -> Calculator:
    class _DfPcmCalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self._dm: Optional[np.ndarray] = None

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            syms = atoms.get_chemical_symbols()
            pos = atoms.get_positions()
            mf = build_df_solvent_mf(
                syms,
                pos,
                basis=basis,
                charge=charge,
                spin=spin,
                solvent_model="IEF-PCM",
                eps=eps,
                conv_tol=conv_tol,
                grid_level=grid_level,
                lebedev_order=lebedev_order,
                auxbasis=DF_AUX,
                dm0=self._dm,
            )
            _set_mem(mf)
            if not mf.converged:
                mf = build_df_solvent_mf(
                    syms,
                    pos,
                    basis=basis,
                    charge=charge,
                    spin=spin,
                    solvent_model="IEF-PCM",
                    eps=eps,
                    conv_tol=conv_tol,
                    grid_level=grid_level,
                    lebedev_order=lebedev_order,
                    auxbasis=DF_AUX,
                    dm0=None,
                )
                _set_mem(mf)
            if not mf.converged:
                raise RuntimeError(f"DF-B3LYP SCF failed during BFGS (basis={basis}, q={charge})")
            self._dm = mf.make_rdm1()
            self.results["energy"] = float(mf.e_tot) * float(nist.HARTREE2EV)
            if "forces" in properties:
                gobj = mf.nuc_grad_method()
                gobj.verbose = 0
                grad = np.asarray(gobj.kernel(), dtype=float)
                self.results["forces"] = -grad * HA_PER_BOHR_TO_EV_PER_ANG

    return _DfPcmCalc()


def _sp_with_dipole(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    spin: int,
    eps: float,
    grid_level: int = 3,
    lebedev_order: int = 17,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, Any], np.ndarray, float]:
    t0 = time.time()
    mf = build_df_solvent_mf(
        symbols,
        coords_ang,
        basis=basis,
        charge=charge,
        spin=spin,
        solvent_model="IEF-PCM",
        eps=eps,
        conv_tol=1e-9,
        grid_level=grid_level,
        lebedev_order=lebedev_order,
        auxbasis=DF_AUX,
        dm0=dm0,
    )
    _set_mem(mf)
    if not mf.converged:
        raise RuntimeError(f"SCF failed to converge for basis={basis}, charge={charge}, eps={eps}")
    d_norm, d_vec = com_dipole_debye(mf, symbols, coords_ang)
    dip = {"norm_debye": round(d_norm, 4), "vec_debye": d_vec, "origin": "center_of_mass"}
    return float(mf.e_tot), dip, mf.make_rdm1(), float(time.time() - t0)


def _extract_modes_exact(mol: gto.Mole, hess_2d: np.ndarray) -> Tuple[List[float], List[float], int, List[float], float]:
    """Compute exact vibrational frequencies using CM1_PER_FREQ_AU and cross-check vs harmonic_analysis."""
    h4 = hess_2d_to_4d(hess_2d, mol.natm)
    har = pyscf_thermo.harmonic_analysis(mol, h4)
    freq_au_raw = np.asarray(har["freq_au"])
    freq_cm_pyscf = np.asarray(har["freq_wavenumber"])

    freqs_cm1: List[float] = []
    imag_cm1: List[float] = []
    max_conv_diff = 0.0
    for f_au, f_cm_ref in zip(freq_au_raw, freq_cm_pyscf):
        if abs(float(np.imag(f_au))) > 1e-12:
            val_exact = -abs(float(np.imag(f_au))) * CM1_PER_FREQ_AU
            val_ref = -abs(float(np.imag(f_cm_ref)))
            freqs_cm1.append(round(val_exact, 2))
            if val_exact < -1.0:
                imag_cm1.append(round(val_exact, 2))
        else:
            val_exact = float(np.real(f_au)) * CM1_PER_FREQ_AU
            val_ref = float(np.real(f_cm_ref))
            freqs_cm1.append(round(val_exact, 2))
            if val_exact < -1.0:
                imag_cm1.append(round(val_exact, 2))
        max_conv_diff = max(max_conv_diff, abs(val_exact - val_ref))

    freq_au_pos, _ = filter_positive_real_freqs_au(freq_au_raw)
    return freqs_cm1, imag_cm1, len(imag_cm1), [float(x) for x in freq_au_pos], float(max_conv_diff)


def _thermo_from_freq_au(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    energy_ha: float,
    freq_au_pos: Sequence[float],
    basis: str,
    charge: int,
    spin: int,
    T_K: float,
    sigma_ideal: int,
    E_tzvp_ha: Optional[float] = None,
    E_tzvpd_ha: Optional[float] = None,
    E_tzvp_eps60p9_ha: Optional[float] = None,
    E_tzvpd_eps60p9_ha: Optional[float] = None,
    E_svpd_ha: Optional[float] = None,
    E_svpd_eps60p9_ha: Optional[float] = None,
) -> Dict[str, Any]:
    mol = gto.M(
        atom=[(str(s), tuple(float(x) for x in xyz)) for s, xyz in zip(symbols, coords_ang)],
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
        symmetry=False,
        max_memory=MAX_MEM_MB,
        verbose=0,
    )

    class _MockMF:
        def __init__(self, m: gto.Mole, e: float) -> None:
            self.mol = m
            self.e_tot = float(e)
            self.spin = m.spin

    freqs = np.asarray(freq_au_pos, dtype=float)
    th = pyscf_thermo.thermo(_MockMF(mol, energy_ha), freqs, float(T_K), P_STD_PA)
    sigma_pyscf = int(th["sym_number"][0]) if "sym_number" in th else 1
    g_1atm = float(th["G_tot"][0])
    h_1atm = float(th["H_tot"][0])
    zpe_ha = float(th["ZPE"][0])
    s_tot_ha_K = float(th["S_tot"][0])
    g_corr_ha = g_1atm - float(energy_ha)
    shift_1M_kcal = std_1atm_to_1M_kcal(T_K)
    shift_1M_ha = shift_1M_kcal / HA_TO_KCAL_MOL
    sigma_corr_kcal = float(R_KCAL_MOL_K * T_K * math.log(max(sigma_ideal, 1) / max(sigma_pyscf, 1)))
    sigma_corr_ha = sigma_corr_kcal / HA_TO_KCAL_MOL

    def _g_val(e_sp: Optional[float], add_sigma: bool = True) -> Optional[float]:
        if e_sp is None:
            return None
        return float(e_sp + g_corr_ha + shift_1M_ha + (sigma_corr_ha if add_sigma else 0.0))

    return {
        "T_K": float(T_K),
        "P_atm": P_STD_ATM,
        "ZPE_ha": zpe_ha,
        "ZPE_kcal_mol": float(zpe_ha * HA_TO_KCAL_MOL),
        "S_tot_cal_mol_K": float(s_tot_ha_K * HA_TO_KCAL_MOL * 1000.0),
        "G_corr_1atm_ha": float(g_corr_ha),
        "std_1atm_to_1M_kcal_mol": shift_1M_kcal,
        "sigma_pyscf": sigma_pyscf,
        "sigma_ideal": int(sigma_ideal),
        "sigma_corr_to_ideal_kcal_mol": sigma_corr_kcal,
        "H_1atm_ha": h_1atm,
        "G_1atm_raw_ha": g_1atm,
        "G_opt_1M_raw_ha": float(g_1atm + shift_1M_ha),
        "G_opt_1M_sigma_ideal_ha": float(g_1atm + shift_1M_ha + sigma_corr_ha),
        "G_svpd_1M_sigma_ideal_ha": _g_val(E_svpd_ha, True),
        "G_svpd_eps60p9_1M_sigma_ideal_ha": _g_val(E_svpd_eps60p9_ha, True),
        "G_tzvp_1M_raw_ha": _g_val(E_tzvp_ha, False),
        "G_tzvp_1M_sigma_ideal_ha": _g_val(E_tzvp_ha, True),
        "G_tzvp_eps60p9_1M_sigma_ideal_ha": _g_val(E_tzvp_eps60p9_ha, True),
        "G_tzvpd_1M_raw_ha": _g_val(E_tzvpd_ha, False),
        "G_tzvpd_1M_sigma_ideal_ha": _g_val(E_tzvpd_ha, True),
        "G_tzvpd_eps60p9_1M_sigma_ideal_ha": _g_val(E_tzvpd_eps60p9_ha, True),
    }


# ---------------------------------------------------------------------------
# Part A: def2-TZVPPD Basis Convergence Spot-Check
# ---------------------------------------------------------------------------
def run_tzvppd_spot_check(
    exp22_valleys: Dict[str, Any],
    existing_sp: Dict[str, Any],
    save_cb,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    sp_data: Dict[str, Any] = dict(existing_sp)
    for name in TZVPPD_SPECIES:
        if name in sp_data and sp_data[name].get("E_tzvppd_ha") is not None:
            continue
        v = exp22_valleys[name]
        syms = list(v["symbols"])
        coords = np.asarray(v["coords_ang"], dtype=float)
        charge = int(v["charge"])
        spin = int(v["spin"])
        e_tzvppd, dip, _, wall_s = _sp_with_dipole(
            syms, coords, "def2-TZVPPD", charge, spin, EPS_298, grid_level=3, lebedev_order=17
        )
        e_svpd = float(v["E_svpd_ha"])
        e_tzvpd = float(v["E_tzvpd_ha"])
        mol_tmp = gto.M(
            atom=[(s, tuple(float(x) for x in xyz)) for s, xyz in zip(syms, coords)],
            basis="def2-TZVPPD", charge=charge, spin=spin, unit="Angstrom", symmetry=False, verbose=0
        )
        th298 = v["thermo_298K"]
        g_corr_1M_sig = (
            float(th298["G_corr_1atm_ha"])
            + (float(th298["std_1atm_to_1M_kcal_mol"]) + float(th298["sigma_corr_to_ideal_kcal_mol"])) / HA_TO_KCAL_MOL
        )
        sp_data[name] = {
            "charge": charge,
            "spin": spin,
            "nao_tzvppd": int(mol_tmp.nao),
            "E_svpd_ha": e_svpd,
            "E_tzvpd_ha": e_tzvpd,
            "E_tzvppd_ha": e_tzvppd,
            "G_svpd_1M_298K_ha": float(e_svpd + g_corr_1M_sig),
            "G_tzvpd_1M_298K_ha": float(e_tzvpd + g_corr_1M_sig),
            "G_tzvppd_1M_298K_ha": float(e_tzvppd + g_corr_1M_sig),
            "diff_tzvppd_minus_tzvpd_kcal_mol": round((e_tzvppd - e_tzvpd) * HA_TO_KCAL_MOL, 4),
            "dipole_tzvppd": dip,
            "wall_s": round(wall_s, 2),
        }
        print(
            f"[TZVPPD] {name:22s} nao={mol_tmp.nao:3d} E={e_tzvppd:.8f} "
            f"(dE_TZVPPD-TZVPD={sp_data[name]['diff_tzvppd_minus_tzvpd_kcal_mol']:+.4f} kcal/mol) wall={wall_s:.1f}s",
            flush=True,
        )
        save_cb(sp_data)

    # Evaluate SVPD -> TZVPD -> TZVPPD ladder on target anion reactions
    rxn_results: List[Dict[str, Any]] = []
    pka_ga_ladder: Dict[str, Any] = {}
    ln10_rt_298 = R_KCAL_MOL_K * 298.15 * math.log(10.0)
    log_w = math.log10(BULK_WATER_M)

    for rxn in TZVPPD_LADDER_REACTIONS:
        st = rxn["stoich"]
        if not all(sp in sp_data for sp in st):
            continue
        atom_bal: Counter = Counter()
        q_bal = 0
        r_spins: List[int] = []
        p_spins: List[int] = []
        for sp, nu in st.items():
            vv = exp22_valleys[sp]
            for el, cnt in vv["formula_counts"].items():
                atom_bal[el] += nu * cnt
            q_bal += nu * int(vv["charge"])
            if nu < 0:
                r_spins.extend([int(vv["spin"])] * (-nu))
            elif nu > 0:
                p_spins.extend([int(vv["spin"])] * nu)
        atoms_ok = all(c == 0 for c in atom_bal.values())
        charge_ok = (q_bal == 0)
        spin_ok = bool(verify_reaction_spin_balance(r_spins, 0, p_spins)["spin_ok"])

        def _d(key: str) -> float:
            return round(sum(nu * float(sp_data[sp][key]) for sp, nu in st.items()) * HA_TO_KCAL_MOL, 4)

        de_svpd, de_tzvpd, de_tzvppd = _d("E_svpd_ha"), _d("E_tzvpd_ha"), _d("E_tzvppd_ha")
        dg_svpd, dg_tzvpd, dg_tzvppd = _d("G_svpd_1M_298K_ha"), _d("G_tzvpd_1M_298K_ha"), _d("G_tzvppd_1M_298K_ha")
        row = {
            "id": rxn["id"],
            "label": rxn["label"],
            "stoich": st,
            "atoms_ok": atoms_ok,
            "charge_ok": charge_ok,
            "spin_ok": spin_ok,
            "dE_SVPD_kcal_mol": de_svpd,
            "dE_TZVPD_kcal_mol": de_tzvpd,
            "dE_TZVPPD_kcal_mol": de_tzvppd,
            "shift_TZVPD_minus_SVPD_kcal_mol": round(de_tzvpd - de_svpd, 4),
            "shift_TZVPPD_minus_TZVPD_kcal_mol": round(de_tzvppd - de_tzvpd, 4),
            "shift_TZVPPD_minus_SVPD_kcal_mol": round(de_tzvppd - de_svpd, 4),
            "dG_1M_298K_SVPD_kcal_mol": dg_svpd,
            "dG_1M_298K_TZVPD_kcal_mol": dg_tzvpd,
            "dG_1M_298K_TZVPPD_kcal_mol": dg_tzvppd,
        }
        rxn_results.append(row)
        if rxn["id"] == "R2_deprot_GA":
            pka_ga_ladder = {
                "reaction": rxn["label"],
                "dG_1M_298K_SVPD_kcal_mol": dg_svpd,
                "dG_1M_298K_TZVPD_kcal_mol": dg_tzvpd,
                "dG_1M_298K_TZVPPD_kcal_mol": dg_tzvppd,
                "pKa_298K_55p5M_H2O_SVPD": round(PKW_298 + dg_svpd / ln10_rt_298 + log_w, 2),
                "pKa_298K_55p5M_H2O_TZVPD": round(PKW_298 + dg_tzvpd / ln10_rt_298 + log_w, 2),
                "pKa_298K_55p5M_H2O_TZVPPD": round(PKW_298 + dg_tzvppd / ln10_rt_298 + log_w, 2),
                "pKa_298K_1M_H2O_TZVPPD": round(PKW_298 + dg_tzvppd / ln10_rt_298, 2),
                "shift_pKa_TZVPPD_minus_TZVPD": round((dg_tzvppd - dg_tzvpd) / ln10_rt_298, 3),
                "pKw_298K": PKW_298,
            }

    return sp_data, {
        "method": f"DF-B3LYP/def2-TZVPPD SP ({DF_AUX}, IEF-PCM eps={EPS_298}, grid=3, leb=17, conv_tol=1e-9)",
        "geometry_source": str(EXP22_VALLEYS_JSON.relative_to(REPO_ROOT)),
        "species_sp": sp_data,
        "ladder_reactions": rxn_results,
        "glycolaldehyde_pka_ladder": pka_ga_ladder,
    }


# ---------------------------------------------------------------------------
# Part B: Optimize & Verify New N_imag = 0 Valleys
# ---------------------------------------------------------------------------
NEW_SPECIES_SPECS: List[Dict[str, Any]] = [
    {"name": "CH2_OH_2", "group": "hydration_mask", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_ch2_oh_2, "seed": 2301, "preopt_hf_pcm": True},
    {"name": "HOCH2CN", "group": "strecker_sink", "charge": 0, "spin": 0, "sigma_ideal": 1, "irc_seed_key": "HOCH2CN", "seed": 2302, "preopt_hf_pcm": False},
    {"name": "Z_enediol", "group": "formose_C2_intermediate", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_z_enediol, "seed": 2303, "preopt_hf_pcm": True},
    {"name": "MGX", "group": "tar_mgx_sink", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_mgx, "seed": 2304, "preopt_hf_pcm": True},
    {"name": "DHA", "group": "formose_C3_ketose", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_dha, "seed": 2305, "preopt_hf_pcm": True},
    {"name": "glyceraldehyde", "group": "formose_C3_aldose", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_glyceraldehyde, "seed": 2306, "preopt_hf_pcm": True},
]


def optimize_verify_species(spec: Dict[str, Any], irc_monomers: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    name = str(spec["name"])
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    sigma_ideal_cfg = int(spec.get("sigma_ideal", 1))
    opt_basis, sp_basis = choose_basis_for_charge(charge)

    if spec.get("irc_seed_key"):
        entry = irc_monomers[spec["irc_seed_key"]]["stationary"]
        syms = list(entry["symbols"])
        base_coords = np.asarray(entry["coords_ang"], dtype=float)
        cur_coords = _center_com(syms, base_coords)
        src_note = f"seeded_from_{EXP22_IRC_JSON.name}:monomers_matched.{spec['irc_seed_key']}"
    else:
        syms, base_coords = spec["builder"]()
        cur_coords = perturb_3d(base_coords, seed=int(spec["seed"]), r_min=0.15, r_max=0.22)
        src_note = "vsepr_builder_perturbed_0.15-0.22A"

    expected_bonds = bond_signature(syms, base_coords)
    opt_leb = 17 if len(syms) <= 7 else 11
    grid_opt = 2

    hf_steps = 0
    hf_max_f = None
    hf_wall_s = 0.0
    opt_ckpt = CKPT_DIR / f"exp23_opt_{name}.json"

    if opt_ckpt.exists():
        ck_o = json.load(open(opt_ckpt))
        cur_coords = np.asarray(ck_o["coords_ang"], dtype=float)
        n_steps = int(ck_o.get("opt_steps", 0))
        hf_steps = int(ck_o.get("hf_preopt_steps", 0))
        max_f = float(ck_o.get("max_force_eV_A", 0.0))
        opt_leb = int(ck_o.get("opt_leb", opt_leb))
        skip_first_opt = True
        print(f"  [{name}] resumed opt coords from {opt_ckpt.name} (opt_leb={opt_leb})", flush=True)
    else:
        skip_first_opt = False
        n_steps = 0
        max_f = 99.0
        if spec.get("preopt_hf_pcm", False):
            t_hf = time.time()
            cur_coords, hf_steps, hf_max_f = _hf_321g_pcm_preopt(syms, cur_coords, charge, spin, eps=EPS_298, steps=45)
            hf_wall_s = float(time.time() - t_hf)
            src_note += "+HF_321G_IEFPCM_preopt"
            print(f"  [{name}] HF/3-21G(IEF-PCM) preopt steps={hf_steps} maxF={hf_max_f:.4f} wall={hf_wall_s:.1f}s", flush=True)
            # Fast loose DF-B3LYP bridge before exact grid=2 tight optimization
            at0 = Atoms(symbols=syms, positions=cur_coords)
            at0.calc = _make_df_pcm_calc(opt_basis, charge, spin, EPS_298, grid_level=1, lebedev_order=11, conv_tol=1e-7)
            opt0 = BFGS(at0, logfile=None, maxstep=0.16)
            opt0.run(fmax=0.035, steps=25)
            cur_coords = _center_com(syms, at0.get_positions())
            n_steps += int(opt0.nsteps)
            print(f"  [{name}] grid=1 bridge steps={opt0.nsteps}", flush=True)

    retries = 0
    hess_2d = None
    mf = None
    n_imag = 99
    freqs_cm1: List[float] = []
    imag_cm1: List[float] = []
    freq_au_pos: List[float] = []
    max_freq_conv_diff = 0.0

    for attempt in range(3):
        calc1 = _make_df_pcm_calc(
            opt_basis,
            charge,
            spin,
            EPS_298,
            grid_level=grid_opt,
            lebedev_order=opt_leb,
            conv_tol=1e-8 if attempt == 0 else 1e-9,
        )
        at = Atoms(symbols=syms, positions=cur_coords)
        at.calc = calc1

        if not (skip_first_opt and attempt == 0):
            fmax_use = 0.008 if attempt == 0 else 0.004
            opt1 = BFGS(at, logfile=None, maxstep=0.14 if attempt == 0 else 0.08)
            opt1.run(fmax=fmax_use, steps=40 if attempt == 0 else 30)
            n_steps += int(opt1.nsteps)
            forces = at.get_forces()
            max_f = float(np.max(np.linalg.norm(forces, axis=1)))
            cur_coords = _center_com(syms, at.get_positions())
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            with open(opt_ckpt, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "name": name,
                        "coords_ang": cur_coords.tolist(),
                        "opt_steps": n_steps,
                        "hf_preopt_steps": hf_steps,
                        "max_force_eV_A": max_f,
                        "opt_basis": opt_basis,
                        "opt_leb": opt_leb,
                    },
                    fh,
                    indent=2,
                )

        mf = build_df_solvent_mf(
            syms,
            cur_coords,
            basis=opt_basis,
            charge=charge,
            spin=spin,
            solvent_model="IEF-PCM",
            eps=EPS_298,
            conv_tol=1e-9,
            grid_level=grid_opt,
            lebedev_order=opt_leb,
            auxbasis=DF_AUX,
            dm0=calc1._dm,
        )
        _set_mem(mf)
        t_h = time.time()
        hobj = mf.Hessian()
        hobj.verbose = 0
        hess_raw = hobj.kernel()
        hess_2d = (
            hess_raw.transpose(0, 2, 1, 3).reshape(3 * len(syms), 3 * len(syms))
            if hess_raw.ndim == 4
            else np.asarray(hess_raw)
        )
        freqs_cm1, imag_cm1, n_imag, freq_au_pos, max_freq_conv_diff = _extract_modes_exact(mf.mol, hess_2d)
        print(
            f"  [{name}] attempt={attempt} steps={n_steps} maxF={max_f:.4f} hess_s={time.time()-t_h:.1f}s "
            f"n_imag={n_imag} imag={imag_cm1} min_real={min((f for f in freqs_cm1 if f > 0), default=0.0):.1f}",
            flush=True,
        )
        if n_imag == 0:
            break

        retries += 1
        skip_first_opt = False
        h4 = hess_2d_to_4d(hess_2d, mf.mol.natm)
        har = pyscf_thermo.harmonic_analysis(mf.mol, h4)
        idx = int(np.argmin([np.real(f) - abs(np.imag(f)) for f in har["freq_wavenumber"]]))
        mode = np.real(np.asarray(har["norm_mode"][idx], dtype=float)).reshape(len(syms), 3)
        mode /= max(float(np.max(np.linalg.norm(mode, axis=1))), 1e-12)
        cur_coords = cur_coords + 0.16 * mode

    assert mf is not None and hess_2d is not None
    e_opt = float(mf.e_tot)
    d_norm, d_vec = com_dipole_debye(mf, syms, cur_coords)
    dip_opt = {"norm_debye": round(d_norm, 4), "vec_debye": d_vec, "origin": "center_of_mass"}
    final_bonds = bond_signature(syms, cur_coords)
    bonds_match = (final_bonds == expected_bonds)
    has_c2 = _detect_c2_symmetry(syms, cur_coords, tol_ang=0.08)
    sigma_ideal = 2 if (name in ("CH2_OH_2", "DHA") and has_c2) else sigma_ideal_cfg
    if name == "CH2_OH_2" and not has_c2:
        sigma_ideal = 1

    # Single-point upgrades (grid=3, leb=17, jkfit)
    e_tzvp_78, dip_sp, dm_tz, _ = _sp_with_dipole(syms, cur_coords, "def2-TZVP", charge, spin, EPS_298)
    e_tzvp_60, _, _, _ = _sp_with_dipole(syms, cur_coords, "def2-TZVP", charge, spin, EPS_353, dm0=dm_tz)
    e_svpd_78 = e_svpd_60 = e_tzvpd_78 = e_tzvpd_60 = None
    if name in ANION_PARTNER_NEUTRALS:
        e_svpd_78, _, dm_sd, _ = _sp_with_dipole(syms, cur_coords, "def2-SVPD", charge, spin, EPS_298, grid_level=2, lebedev_order=17)
        e_svpd_60, _, _, _ = _sp_with_dipole(syms, cur_coords, "def2-SVPD", charge, spin, EPS_353, grid_level=2, lebedev_order=17, dm0=dm_sd)
        e_tzvpd_78, _, dm_tzd, _ = _sp_with_dipole(syms, cur_coords, "def2-TZVPD", charge, spin, EPS_298)
        e_tzvpd_60, _, _, _ = _sp_with_dipole(syms, cur_coords, "def2-TZVPD", charge, spin, EPS_353, dm0=dm_tzd)

    th_native_298 = native_pyscf_thermo_summary(
        syms, cur_coords, e_opt, hess_2d, basis=opt_basis, charge=charge, spin=spin, T_K=298.15, P_atm=P_STD_ATM
    )
    th_298 = _thermo_from_freq_au(
        syms, cur_coords, e_opt, freq_au_pos, opt_basis, charge, spin, 298.15, sigma_ideal,
        E_tzvp_ha=e_tzvp_78, E_tzvpd_ha=e_tzvpd_78, E_svpd_ha=e_svpd_78,
    )
    th_353 = _thermo_from_freq_au(
        syms, cur_coords, e_opt, freq_au_pos, opt_basis, charge, spin, 353.15, sigma_ideal,
        E_tzvp_ha=e_tzvp_78, E_tzvpd_ha=e_tzvpd_78,
        E_tzvp_eps60p9_ha=e_tzvp_60, E_tzvpd_eps60p9_ha=e_tzvpd_60,
        E_svpd_ha=e_svpd_78, E_svpd_eps60p9_ha=e_svpd_60,
    )
    native_diff_kcal = abs(th_298["G_1atm_raw_ha"] - th_native_298["G_tot_ha"]) * HA_TO_KCAL_MOL
    spread_ha = (float(e_tzvpd_78) - float(e_svpd_78)) if (e_tzvpd_78 is not None and e_svpd_78 is not None) else None

    print(
        f"[DONE] {name:16s} E_opt={e_opt:.7f} E_tzvp={e_tzvp_78:.7f} n_imag={n_imag} "
        f"bonds_ok={bonds_match} c2={has_c2} sig={sigma_ideal} dG_nat={native_diff_kcal:.5f} wall={time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "name": name,
        "role": "valley",
        "group": spec["group"],
        "formula_counts": formula_counts(syms),
        "n_atoms": len(syms),
        "n_electrons": int(sum(atomic_numbers[s] for s in syms) - charge),
        "charge": charge,
        "spin": spin,
        "symbols": syms,
        "coords_ang": [[round(float(x), 7) for x in row] for row in cur_coords],
        "opt_basis": opt_basis,
        "sp_basis": sp_basis,
        "grid_level_opt": grid_opt,
        "lebedev_order_opt": opt_leb,
        "symmetry_flag": False,
        "hf_preopt_steps": hf_steps,
        "hf_preopt_max_force_eV_A": round(hf_max_f, 5) if hf_max_f is not None else None,
        "hf_preopt_wall_s": round(hf_wall_s, 2),
        "opt_steps": n_steps,
        "hess_retries": retries,
        "max_force_eV_A": round(max_f, 6),
        "bonds_match_template": bonds_match,
        "near_c2_detected": has_c2,
        "E_opt_ha": e_opt,
        "E_svpd_ha": e_svpd_78,
        "E_svpd_eps60p9_ha": e_svpd_60,
        "E_tzvp_ha": e_tzvp_78,
        "E_tzvp_eps60p9_ha": e_tzvp_60,
        "E_tzvpd_ha": e_tzvpd_78,
        "E_tzvpd_eps60p9_ha": e_tzvpd_60,
        "svpd_tzvpd_spread_ha": spread_ha,
        "svpd_tzvpd_spread_kcal_mol": round(spread_ha * HA_TO_KCAL_MOL, 4) if spread_ha is not None else None,
        "freqs_cm1": freqs_cm1,
        "freq_au_real": freq_au_pos,
        "max_cm1_conversion_diff": round(max_freq_conv_diff, 5),
        "n_imag": n_imag,
        "n_real_modes": len(freq_au_pos),
        "dipole": dip_sp,
        "dipole_opt": dip_opt,
        "sigma_pyscf": th_298["sigma_pyscf"],
        "sigma_ideal": sigma_ideal,
        "native_thermo_check_G_1atm_ha": th_native_298["G_tot_ha"],
        "native_thermo_diff_kcal_mol": round(native_diff_kcal, 6),
        "thermo_298K": th_298,
        "thermo_353K": th_353,
        "source": src_note,
        "wall_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Part C: Evaluate Newly Unlocked Balanced Reactions
# ---------------------------------------------------------------------------
def evaluate_unlocked_reactions(all_valleys: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int]:
    rows: List[Dict[str, Any]] = []
    n_bal_err = 0
    for rxn in NEW_UNLOCKED_REACTIONS:
        st = rxn["stoich"]
        if not all(sp in all_valleys for sp in st):
            continue
        atom_bal: Counter = Counter()
        q_bal = 0
        r_spins: List[int] = []
        p_spins: List[int] = []
        has_anion = False
        all_n0 = True
        for sp, nu in st.items():
            v = all_valleys[sp]
            for el, cnt in v["formula_counts"].items():
                atom_bal[el] += nu * cnt
            q_bal += nu * int(v["charge"])
            if int(v["charge"]) < 0:
                has_anion = True
            if int(v["n_imag"]) != 0:
                all_n0 = False
            if nu < 0:
                r_spins.extend([int(v["spin"])] * (-nu))
            elif nu > 0:
                p_spins.extend([int(v["spin"])] * nu)
        atoms_ok = all(cnt == 0 for cnt in atom_bal.values())
        charge_ok = (q_bal == 0)
        spin_info = verify_reaction_spin_balance(r_spins, 0, p_spins)
        spin_ok = bool(spin_info["spin_ok"])
        if not (atoms_ok and charge_ok and spin_ok):
            n_bal_err += 1

        def _sum(fn) -> Optional[float]:
            vals = []
            for sp, nu in st.items():
                x = fn(all_valleys[sp])
                if x is None:
                    return None
                vals.append(nu * float(x))
            return round(sum(vals) * HA_TO_KCAL_MOL, 4)

        sp_key = "G_tzvpd_1M_sigma_ideal_ha" if has_anion else "G_tzvp_1M_sigma_ideal_ha"
        sp_key_60 = "G_tzvpd_eps60p9_1M_sigma_ideal_ha" if has_anion else "G_tzvp_eps60p9_1M_sigma_ideal_ha"
        dG_298 = _sum(lambda v: v["thermo_298K"][sp_key])
        dG_353_78 = _sum(lambda v: v["thermo_353K"][sp_key])
        dG_353_60 = _sum(lambda v: v["thermo_353K"][sp_key_60])
        dE_svpd = _sum(lambda v: v.get("E_svpd_ha"))
        dE_tzvp = _sum(lambda v: v.get("E_tzvp_ha")) if not has_anion else None
        dE_tzvpd = _sum(lambda v: v.get("E_tzvpd_ha"))
        spread = round(dE_tzvpd - dE_svpd, 4) if (has_anion and dE_tzvpd is not None and dE_svpd is not None) else None

        row: Dict[str, Any] = {
            "id": rxn["id"],
            "label": rxn["label"],
            "stoich": st,
            "has_anion": has_anion,
            "basis_balanced_sp": "def2-TZVPD" if has_anion else "def2-TZVP",
            "atoms_ok": atoms_ok,
            "charge_ok": charge_ok,
            "spin_ok": spin_ok,
            "all_endpoints_n_imag_0": all_n0,
            "dE_TZVP_kcal_mol": dE_tzvp,
            "dE_SVPD_kcal_mol": dE_svpd,
            "dE_TZVPD_kcal_mol": dE_tzvpd,
            "svpd_vs_tzvpd_spread_kcal_mol": spread,
            "dG_rxn_1M_298K_eps78p4_kcal_mol": dG_298,
            "dG_rxn_1M_353K_eps78p4_kcal_mol": dG_353_78,
            "dG_rxn_1M_353K_eps60p9_kcal_mol": dG_353_60,
            "eps_shift_353K_60p9_minus_78p4_kcal_mol": (
                round(dG_353_60 - dG_353_78, 4) if (dG_353_60 is not None and dG_353_78 is not None) else None
            ),
        }
        if rxn["id"] == "R1_hyd" and dG_298 is not None:
            row["rung3_TS8_ref_dG_kcal_mol"] = RUNG3_TS8_REF_DG_KCAL_MOL
            row["diff_vs_rung3_TS8_kcal_mol"] = round(dG_298 - RUNG3_TS8_REF_DG_KCAL_MOL, 4)
        rows.append(row)
    return rows, n_bal_err


def _save_state(
    exp22_valleys: Dict[str, Any],
    new_valleys: Dict[str, Any],
    tzvppd_block: Dict[str, Any],
    tzvppd_sp_cache: Dict[str, Any],
    pending: List[str],
    t_start: float,
) -> Tuple[List[Dict[str, Any]], int]:
    merged = dict(exp22_valleys)
    merged.update(new_valleys)
    rxn_rows, n_bal_err = evaluate_unlocked_reactions(merged)
    n_new_n0 = sum(1 for v in new_valleys.values() if int(v["n_imag"]) == 0)
    n_tot_n0 = sum(1 for v in merged.values() if int(v["n_imag"]) == 0)

    payload = {
        "schema_version": "1.0",
        "cycle_id": "exp23_rung4_alkaline_race_and_irc_s1",
        "sprint": 1,
        "rung": 4,
        "expert_id": "quantum_chemist",
        "method_neutrals": f"HF/3-21G(IEF-PCM) preopt -> DF-B3LYP/def2-SVP opt+Hess + def2-TZVP SP ({DF_AUX}, IEF-PCM eps=78.4 & 60.9)",
        "method_tzvppd_spotcheck": f"DF-B3LYP/def2-TZVPPD SP ({DF_AUX}, IEF-PCM eps=78.4, grid=3, leb=17)",
        "cm1_per_freq_au_exact": CM1_PER_FREQ_AU,
        "symmetry_flag": False,
        "eps_298K": EPS_298,
        "eps_353K": EPS_353,
        "pKw_298K": PKW_298,
        "pKw_353K": PKW_353,
        "n_exp22_valleys_inherited": len(exp22_valleys),
        "n_new_valleys_added": len(new_valleys),
        "n_new_valleys_n_imag_0": n_new_n0,
        "n_combined_valleys_total": len(merged),
        "n_combined_valleys_verified_n_imag_0": n_tot_n0,
        "n_unlocked_reactions_evaluated": len(rxn_rows),
        "n_balance_errors": n_bal_err,
        "pending_species": pending,
        "total_wall_s": round(time.time() - t_start, 2),
        "tzvppd_basis_convergence": tzvppd_block if tzvppd_block else {"species_sp": tzvppd_sp_cache},
        "new_valleys": new_valleys,
        "newly_unlocked_reactions": rxn_rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(OUT_JSON)
    return rxn_rows, n_bal_err


def _write_board_brief(
    exp22_valleys: Dict[str, Any],
    new_valleys: Dict[str, Any],
    tzvppd_block: Dict[str, Any],
    rxn_rows: List[Dict[str, Any]],
    n_bal_err: int,
    pending: List[str],
    total_wall_s: float,
) -> None:
    merged = dict(exp22_valleys)
    merged.update(new_valleys)
    n_tot_n0 = sum(1 for v in merged.values() if int(v["n_imag"]) == 0)
    non_zero = [k for k, v in new_valleys.items() if int(v["n_imag"]) != 0]
    verdict = "PASS" if (n_tot_n0 >= 17 and n_bal_err == 0 and not non_zero) else "PARTIAL_PASS"
    max_nat_diff = max((float(v.get("native_thermo_diff_kcal_mol", 0.0)) for v in new_valleys.values()), default=0.0)
    key_dg = {r["id"]: r["dG_rxn_1M_298K_eps78p4_kcal_mol"] for r in rxn_rows}
    ladder = tzvppd_block.get("ladder_reactions", [])
    ladder_brief = {
        r["id"]: {
            "dE_SVPD": r["dE_SVPD_kcal_mol"],
            "dE_TZVPD": r["dE_TZVPD_kcal_mol"],
            "dE_TZVPPD": r["dE_TZVPPD_kcal_mol"],
            "TZVPPD_minus_TZVPD": r["shift_TZVPPD_minus_TZVPD_kcal_mol"],
        }
        for r in ladder
    }
    pka_lad = tzvppd_block.get("glycolaldehyde_pka_ladder", {})

    brief = {
        "sprint": 1,
        "rung": 4,
        "expert_id": "quantum_chemist",
        "verdict": verdict,
        "key_findings": [
            f"Expanded verified N_imag=0 valleys from {len(exp22_valleys)} -> {n_tot_n0} (new: {list(new_valleys.keys())}; non-zero imag: {non_zero}).",
            f"Completed def2-TZVPPD basis convergence spot-check on {len(tzvppd_block.get('species_sp', {}))} verified geometries; GA pKa(298K, 55.5M H2O): SVPD={pka_lad.get('pKa_298K_55p5M_H2O_SVPD')} -> TZVPD={pka_lad.get('pKa_298K_55p5M_H2O_TZVPD')} -> TZVPPD={pka_lad.get('pKa_298K_55p5M_H2O_TZVPPD')}.",
            f"Evaluated {len(rxn_rows)} newly unlocked balanced reactions (balance errors = {n_bal_err}); max native PySCF thermo diff = {max_nat_diff:.6f} kcal/mol.",
            f"Pending species (wall-budget): {pending}." if pending else "All 6 targeted new species completed.",
        ],
        "quantitative_receipts": {
            "combined_valleys_n_imag_0": n_tot_n0,
            "new_valleys_n_imag": {k: int(v["n_imag"]) for k, v in new_valleys.items()},
            "new_valleys_min_freq_cm1": {k: min(v["freqs_cm1"]) for k, v in new_valleys.items()},
            "new_valleys_max_force_eV_A": {k: v["max_force_eV_A"] for k, v in new_valleys.items()},
            "max_native_thermo_diff_kcal_mol": round(max_nat_diff, 6),
            "tzvppd_ladder_kcal_mol": ladder_brief,
            "glycolaldehyde_pka_ladder": pka_lad,
            "newly_unlocked_dG_1M_298K_eps78p4_kcal_mol": key_dg,
            "r1_hyd_vs_rung3_TS8": next((r for r in rxn_rows if r["id"] == "R1_hyd"), None),
            "balance_errors": n_bal_err,
            "pending_species": pending,
            "total_wall_s": round(total_wall_s, 2),
            "artifact_json": str(OUT_JSON.relative_to(REPO_ROOT)),
        },
        "declared_assumptions": [
            f"Strict 1-core PySCF (OMP/OPENBLAS/MKL=1, max_memory={MAX_MEM_MB} MB), symmetry=False, def2-universal-jkfit, COM dipoles.",
            "De-novo neutral geometries perturbed >=0.15 A, pre-optimized with HF/3-21G(IEF-PCM, eps=78.4), then tight DF-B3LYP/def2-SVP opt + analytical Hessian + def2-TZVP SP (eps=78.4 & 60.9).",
            "HOCH2CN seeded from exp22_s1_irc_r11_r08.json PC endpoint and re-verified with DF-B3LYP/def2-SVP tight opt + analytical Hessian.",
            "def2-TZVPPD SPs evaluated on fixed exp22 verified geometries (IEF-PCM eps=78.4, grid=3, leb=17); continuum solvation omits explicit first-shell H-bonds.",
        ],
        "risks_or_tar_warnings": [
            "Conformational sampling across C3 sugar rotamers (DHA, glyceraldehyde) uses a single intramolecularly H-bonded valley; lower rotamers could shift dG by ~1-2 kcal/mol.",
            "Continuum IEF-PCM pKa retains ~2-4 unit systematic uncertainty versus explicit water-cluster thermodynamics.",
        ],
        "next_sprint_handoff": "Plug exp23_s1_valleys_and_tzvppd.json new valleys (CH2(OH)2, HOCH2CN, Z-enediol, MGX, DHA/GA) and TZVPPD-checked Cannizzaro/GA pKa into Rung 4 ODEs and TS searches.",
    }
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    with open(BOARD_JSON, "w", encoding="utf-8") as fh:
        json.dump(brief, fh, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-s", type=float, default=650.0, help="Soft wall-clock budget (s) before starting a new species.")
    ap.add_argument("--resume", action="store_true", help="Resume from existing exp23_s1_valleys_and_tzvppd.json.")
    ap.add_argument("--skip-tzvppd", action="store_true", help="Skip def2-TZVPPD spot-check (if already done).")
    ap.add_argument("--only", type=str, default="", help="Comma-separated subset of species names to run.")
    args = ap.parse_args()

    t_start = time.time()
    exp22 = json.load(open(EXP22_VALLEYS_JSON))
    exp22_valleys = dict(exp22["valleys"])
    irc_monomers = dict(json.load(open(EXP22_IRC_JSON))["monomers_matched"])

    new_valleys: Dict[str, Any] = {}
    tzvppd_sp_cache: Dict[str, Any] = {}
    tzvppd_block: Dict[str, Any] = {}
    if args.resume and OUT_JSON.exists():
        old = json.load(open(OUT_JSON))
        new_valleys = dict(old.get("new_valleys", {}))
        tzvppd_block = dict(old.get("tzvppd_basis_convergence", {}))
        tzvppd_sp_cache = dict(tzvppd_block.get("species_sp", {}))
        print(f"[RESUME] Loaded {len(new_valleys)} new valleys and {len(tzvppd_sp_cache)} TZVPPD SPs.", flush=True)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    all_names = [s["name"] for s in NEW_SPECIES_SPECS]
    pending = [n for n in all_names if n not in new_valleys]

    if not args.skip_tzvppd:
        def _save_sp(cur_sp: Dict[str, Any]) -> None:
            _save_state(exp22_valleys, new_valleys, tzvppd_block, cur_sp, pending, t_start)

        tzvppd_sp_cache, tzvppd_block = run_tzvppd_spot_check(exp22_valleys, tzvppd_sp_cache, _save_sp)
        _save_state(exp22_valleys, new_valleys, tzvppd_block, tzvppd_sp_cache, pending, t_start)

    for spec in NEW_SPECIES_SPECS:
        name = str(spec["name"])
        if only_set and name not in only_set:
            continue
        if name in new_valleys:
            continue
        elapsed = time.time() - t_start
        if not only_set:
            n_combined = len(exp22_valleys) + len(new_valleys)
            if elapsed >= args.budget_s and n_combined >= 17:
                print(f"[BUDGET] elapsed={elapsed:.1f}s >= {args.budget_s:.1f}s (combined={n_combined}); deferring {name}+", flush=True)
                break
            if elapsed >= args.budget_s + 180.0:
                print(f"[HARD_BUDGET] elapsed={elapsed:.1f}s; deferring {name}+", flush=True)
                break
        new_valleys[name] = optimize_verify_species(spec, irc_monomers)
        pending = [n for n in all_names if n not in new_valleys]
        _save_state(exp22_valleys, new_valleys, tzvppd_block, tzvppd_sp_cache, pending, t_start)

    pending = [n for n in all_names if n not in new_valleys]
    rxn_rows, n_bal_err = _save_state(exp22_valleys, new_valleys, tzvppd_block, tzvppd_sp_cache, pending, t_start)
    wall = time.time() - t_start
    _write_board_brief(exp22_valleys, new_valleys, tzvppd_block, rxn_rows, n_bal_err, pending, wall)

    print(
        f"[SUMMARY] combined_n_imag0={len(exp22_valleys)+sum(1 for v in new_valleys.values() if v['n_imag']==0)} "
        f"new={len(new_valleys)} rxns={len(rxn_rows)} bal_err={n_bal_err} pending={pending} wall={wall:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
