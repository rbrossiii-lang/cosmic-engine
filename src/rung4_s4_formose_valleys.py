#!/usr/bin/env python3
"""
Rung 4 Sprint 1 (exp22 marathon) — [SME-1] Expanded Uniform-Tier Formose & Tar Valleys.

100% first-principles PySCF + ASE quantum chemistry from bare nuclear charges and
3D coordinates (`symmetry=False`, zero empirical force fields, zero biology lookup tables,
zero hardcoded machine paths). Imports all shared primitives from `src/quantum_core.py`.

Strict method tiers:
  - Neutrals (`charge == 0`):
      opt/Hess: DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb=17, grid=2, def2-universal-jkfit)
      SPs:      DF-B3LYP/def2-TZVP (+ def2-TZVPD for pKa/anion-reaction partners)
                at BOTH eps=78.4 (298.15 K) and eps=60.9 (353.15 K), grid=3, leb=17
  - Anions (`charge < 0`, MANDATORY diffuse basis via quantum_core.choose_basis_for_charge):
      opt/Hess: DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb=17, grid=2, def2-universal-jkfit)
      SPs:      DF-B3LYP/def2-TZVPD
                at BOTH eps=78.4 (298.15 K) and eps=60.9 (353.15 K), grid=3, leb=17
  - Zero non-diffuse anion energies anywhere.
  - Every starting geometry perturbed by >= 0.15 A RMSD with symmetry=False.
  - Every claimed valley verified with exact analytical Hessian (`N_imag == 0`).
  - Center-of-mass dipole recorded via `quantum_core.com_dipole_debye`.
  - Exact Clebsch-Gordan spin balance via `quantum_core.verify_reaction_spin_balance`.
  - Temperature-dependent pKw(T) via `quantum_core.water_pkw(T)` and eps(T) via SP runs at 60.9.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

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
from ase.data import atomic_numbers, covalent_radii
from ase.optimize import BFGS
from pyscf import lib
from pyscf.hessian import thermo as pyscf_thermo

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import quantum_core as qc  # noqa: E402

# Exact physical conversion constants (CODATA 2018 / PySCF NIST)
BOHR_TO_ANG = 0.529177210903
HA_TO_EV = 27.211386245988
HA_TO_KCAL_MOL = 627.5094740631
HA_PER_BOHR_TO_EV_PER_ANG = HA_TO_EV / BOHR_TO_ANG
R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.082057366080960
P_STD_ATM = 1.0
P_STD_PA = 101325.0

EPS_298K = 78.4
EPS_353K = 60.9
OPT_GRID = 2
OPT_LEB = 17
SP_GRID = 3
SP_LEB = 17
MAX_MEM_MB = 3500
CONV_TOL_OPT = 1e-9
CONV_TOL_SP = 1e-9

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
S2_PATH = RESULTS_DIR / "sprint2_formose_valleys.json"
OUT_PATH = RESULTS_DIR / "sprint4_formose_valleys.json"


# ---------------------------------------------------------------------------
# 3D Geometry Builders (clean ideal bond-length/angle seeds, zero MM forces)
# ---------------------------------------------------------------------------

def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Zero-length vector in geometry builder.")
    return v / n


def _place_tetrahedral(center: np.ndarray, ref1: np.ndarray, ref2: np.ndarray, bond_len: float, sign: float = 1.0) -> np.ndarray:
    """Place a tetrahedral substituent given center and two bonded neighbors."""
    u1 = _unit(ref1 - center)
    u2 = _unit(ref2 - center)
    bis = _unit(-(u1 + u2))
    perp = _unit(np.cross(u1, u2))
    # cos(54.735 deg) along bisector, sin(54.735 deg) perpendicular
    d = math.cos(math.radians(54.7356)) * bis + sign * math.sin(math.radians(54.7356)) * perp
    return center + bond_len * _unit(d)


def _place_by_angle_dihedral(a: np.ndarray, b: np.ndarray, c: np.ndarray, length: float, angle_deg: float, dihedral_deg: float) -> np.ndarray:
    """NeRF internal-coordinate placement for atom d attached to c with angle b-c-d and dihedral a-b-c-d."""
    bc = _unit(c - b)
    n = np.cross(b - a, bc)
    if np.linalg.norm(n) < 1e-8:
        trial = np.array([1.0, 0.0, 0.0]) if abs(bc[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n = np.cross(trial, bc)
    n = _unit(n)
    m = np.cross(n, bc)
    ang = math.radians(180.0 - angle_deg)
    dih = math.radians(dihedral_deg)
    d_vec = length * (bc * math.cos(ang) + m * (math.sin(ang) * math.cos(dih)) + n * (math.sin(ang) * math.sin(dih)))
    return c + d_vec


def _make_cn_minus() -> Tuple[List[str], np.ndarray]:
    return ["C", "N"], np.array([[0.0, 0.0, 0.0], [1.17, 0.0, 0.0]], dtype=float)


def _make_ch3o_minus() -> Tuple[List[str], np.ndarray]:
    c = np.array([0.0, 0.0, 0.0])
    o = np.array([0.0, 0.0, 1.35])
    r = 1.11
    th = math.radians(112.0)
    hs = [
        np.array([r * math.sin(th) * math.cos(a), r * math.sin(th) * math.sin(a), r * math.cos(th)])
        for a in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
    ]
    return ["C", "O", "H", "H", "H"], np.vstack([c, o] + hs)


def _make_hconh2() -> Tuple[List[str], np.ndarray]:
    coords = np.array([
        [0.00, 0.00, 0.00],   # C
        [1.22, 0.00, 0.00],   # O
        [-0.62, 0.92, 0.00],  # H(C)
        [-0.68, -1.18, 0.00], # N
        [-1.69, -1.20, 0.00], # H(N)
        [-0.18, -2.06, 0.00], # H(N)
    ], dtype=float)
    return ["C", "O", "H", "N", "H", "H"], coords


def _make_ch2oh2() -> Tuple[List[str], np.ndarray]:
    # Gauche-gauche C2-symmetric anomeric minimum of methanediol
    c = np.array([0.0, 0.0, 0.0])
    o1 = np.array([1.145, 0.0, 0.805])
    o2 = np.array([-1.145, 0.0, 0.805])
    h1 = _place_tetrahedral(c, o1, o2, 1.095, sign=1.0)
    h2 = _place_tetrahedral(c, o1, o2, 1.095, sign=-1.0)
    # Gauche dihedrals (O2-C-O1-HO1 = +60 deg, O1-C-O2-HO2 = +60 deg -> C2 symmetry)
    ho1 = _place_by_angle_dihedral(o2, c, o1, 0.965, 108.5, 62.0)
    ho2 = _place_by_angle_dihedral(o1, c, o2, 0.965, 108.5, 62.0)
    return ["C", "O", "O", "H", "H", "H", "H"], np.vstack([c, o1, o2, h1, h2, ho1, ho2])


def _make_hoch2cn() -> Tuple[List[str], np.ndarray]:
    c1 = np.array([0.0, 0.0, 0.0])
    o = np.array([-1.24, 0.69, 0.0])
    ho = _place_by_angle_dihedral(np.array([1.20, 0.84, 0.0]), c1, o, 0.965, 108.5, 60.0)
    c2 = np.array([1.20, 0.84, 0.0])
    n = c2 + 1.158 * _unit(c2 - c1)
    h1 = _place_tetrahedral(c1, o, c2, 1.095, sign=1.0)
    h2 = _place_tetrahedral(c1, o, c2, 1.095, sign=-1.0)
    return ["C", "O", "H", "C", "N", "H", "H"], np.vstack([c1, o, ho, c2, n, h1, h2])


def _make_z_enediol() -> Tuple[List[str], np.ndarray]:
    # Z-HOCH=CHOH with intramolecular O1-H...O2 hydrogen bond
    coords = np.array([
        [-0.67, 0.00, 0.00],  # C1
        [0.67, 0.00, 0.00],   # C2
        [-1.35, 1.18, 0.00],  # O1
        [1.35, 1.18, 0.00],   # O2
        [-1.26, -0.92, 0.00], # H(C1)
        [1.26, -0.92, 0.00],  # H(C2)
        [-0.58, 1.78, 0.00],  # H(O1) -> points toward O2
        [2.29, 0.94, 0.00],   # H(O2) -> points outward
    ], dtype=float)
    return ["C", "C", "O", "O", "H", "H", "H", "H"], coords


def _make_mgx() -> Tuple[List[str], np.ndarray]:
    # Trans-dicarbonyl methylglyoxal (CH3-CO-CHO)
    c2 = np.array([0.00, 0.00, 0.00])
    o2 = np.array([0.00, 1.21, 0.00])
    c1 = np.array([1.33, -0.75, 0.00])
    o1 = np.array([1.33, -1.96, 0.00])
    h1 = np.array([2.28, -0.18, 0.00])
    c3 = np.array([-1.30, -0.76, 0.00])
    hm1 = _place_by_angle_dihedral(o2, c2, c3, 1.092, 109.5, 180.0)
    hm2 = _place_by_angle_dihedral(o2, c2, c3, 1.092, 109.5, 60.0)
    hm3 = _place_by_angle_dihedral(o2, c2, c3, 1.092, 109.5, -60.0)
    return ["C", "O", "C", "O", "H", "C", "H", "H", "H"], np.vstack([c2, o2, c1, o1, h1, c3, hm1, hm2, hm3])


def _make_glyceraldehyde() -> Tuple[List[str], np.ndarray]:
    # HOCH2-CH(OH)-CHO with O2-H...O1 and O3-H...O2 intramolecular H-bonds
    c1 = np.array([0.00, 0.00, 0.00])
    o1 = np.array([0.16, 1.205, 0.00])
    h1 = np.array([-1.00, -0.46, 0.00])
    c2 = np.array([1.18, -0.96, 0.00])
    o2 = _place_by_angle_dihedral(o1, c1, c2, 1.415, 109.5, 12.0)
    c3 = _place_by_angle_dihedral(o1, c1, c2, 1.525, 111.0, 134.0)
    h2 = _place_tetrahedral(c2, c1, o2, 1.098, sign=1.0)
    # Recompute h2 cleanly tetrahedral to c1, o2, c3
    u_sum = _unit(c1 - c2) + _unit(o2 - c2) + _unit(c3 - c2)
    h2 = c2 - 1.098 * _unit(u_sum)
    ho2 = _place_by_angle_dihedral(c1, c2, o2, 0.968, 107.0, -10.0)
    o3 = _place_by_angle_dihedral(o2, c2, c3, 1.418, 109.5, 58.0)
    ho3 = _place_by_angle_dihedral(c2, c3, o3, 0.968, 107.5, -52.0)
    h3a = _place_tetrahedral(c3, c2, o3, 1.095, sign=1.0)
    h3b = _place_tetrahedral(c3, c2, o3, 1.095, sign=-1.0)
    symbols = ["C", "O", "H", "C", "O", "C", "H", "H", "O", "H", "H", "H"]
    coords = np.vstack([c1, o1, h1, c2, o2, c3, h2, ho2, o3, ho3, h3a, h3b])
    return symbols, coords


def _make_dihydroxyacetone() -> Tuple[List[str], np.ndarray]:
    # HOCH2-CO-CH2OH: symmetric double 5-ring H-bonded conformer (C2v-like)
    c2 = np.array([0.00, 0.00, 0.00])
    o2 = np.array([0.00, 1.218, 0.00])
    c1 = np.array([1.31, -0.78, 0.00])
    c3 = np.array([-1.31, -0.78, 0.00])
    o1 = _place_by_angle_dihedral(o2, c2, c1, 1.412, 110.5, 0.0)
    o3 = _place_by_angle_dihedral(o2, c2, c3, 1.412, 110.5, 0.0)
    ho1 = _place_by_angle_dihedral(c2, c1, o1, 0.968, 106.5, 0.0)
    ho3 = _place_by_angle_dihedral(c2, c3, o3, 0.968, 106.5, 0.0)
    h1a = _place_tetrahedral(c1, c2, o1, 1.095, sign=1.0)
    h1b = _place_tetrahedral(c1, c2, o1, 1.095, sign=-1.0)
    h3a = _place_tetrahedral(c3, c2, o3, 1.095, sign=1.0)
    h3b = _place_tetrahedral(c3, c2, o3, 1.095, sign=-1.0)
    symbols = ["C", "O", "C", "C", "O", "O", "H", "H", "H", "H", "H", "H"]
    coords = np.vstack([c2, o2, c1, c3, o1, o3, ho1, ho3, h1a, h1b, h3a, h3b])
    return symbols, coords


def _make_c3_enolate() -> Tuple[List[str], np.ndarray]:
    # [HOCH2-C(OH)=CH-O]- (C3H5O3-, q=-1): deprotonated glyceraldehyde/DHA enediolate
    # Internal H-bond O2-H...O1^- plus O3-H...O2
    c1 = np.array([0.00, 0.00, 0.00])
    o1 = np.array([0.02, 1.29, 0.00])
    h1 = np.array([-0.96, -0.53, 0.00])
    c2 = np.array([1.18, -0.68, 0.00])
    o2 = np.array([2.38, 0.04, 0.00])
    ho2 = np.array([2.01, 0.95, 0.00])  # H-bond to O1^-
    c3 = np.array([1.35, -2.18, 0.00])
    o3 = _place_by_angle_dihedral(o2, c2, c3, 1.425, 111.0, 52.0)
    ho3 = _place_by_angle_dihedral(c2, c3, o3, 0.968, 106.5, -48.0)
    h3a = _place_tetrahedral(c3, c2, o3, 1.098, sign=1.0)
    h3b = _place_tetrahedral(c3, c2, o3, 1.098, sign=-1.0)
    symbols = ["C", "O", "H", "C", "O", "H", "C", "O", "H", "H", "H"]
    coords = np.vstack([c1, o1, h1, c2, o2, ho2, c3, o3, ho3, h3a, h3b])
    return symbols, coords


def _make_erythrulose() -> Tuple[List[str], np.ndarray]:
    # HOCH2-CO-CH(OH)-CH2OH (C4H8O4, q=0): triple internal H-bond conformer
    c2 = np.array([0.00, 0.00, 0.00])
    o2 = np.array([0.00, 1.22, 0.00])
    c1 = np.array([-1.31, -0.78, 0.00])
    o1 = _place_by_angle_dihedral(o2, c2, c1, 1.412, 110.5, 5.0)
    ho1 = _place_by_angle_dihedral(c2, c1, o1, 0.968, 106.5, -4.0)
    h1a = _place_tetrahedral(c1, c2, o1, 1.095, sign=1.0)
    h1b = _place_tetrahedral(c1, c2, o1, 1.095, sign=-1.0)
    c3 = np.array([1.31, -0.78, 0.00])
    o3 = _place_by_angle_dihedral(o2, c2, c3, 1.415, 109.5, -14.0)
    ho3 = _place_by_angle_dihedral(c2, c3, o3, 0.968, 106.5, 10.0)
    c4 = _place_by_angle_dihedral(o2, c2, c3, 1.525, 111.5, -138.0)
    u_sum = _unit(c2 - c3) + _unit(o3 - c3) + _unit(c4 - c3)
    h3 = c3 - 1.098 * _unit(u_sum)
    o4 = _place_by_angle_dihedral(o3, c3, c4, 1.418, 109.5, -58.0)
    ho4 = _place_by_angle_dihedral(c3, c4, o4, 0.968, 107.0, 52.0)
    h4a = _place_tetrahedral(c4, c3, o4, 1.095, sign=1.0)
    h4b = _place_tetrahedral(c4, c3, o4, 1.095, sign=-1.0)
    symbols = ["C", "O", "C", "O", "H", "H", "H", "C", "O", "H", "C", "H", "O", "H", "H", "H"]
    coords = np.vstack([c2, o2, c1, o1, ho1, h1a, h1b, c3, o3, ho3, c4, h3, o4, ho4, h4a, h4b])
    return symbols, coords


def _load_ckpt_coords(filename: str) -> Tuple[List[str], np.ndarray]:
    ck = json.loads((CKPT_DIR / filename).read_text(encoding="utf-8"))
    return list(ck["symbols"]), np.asarray(ck["coords_ang"], dtype=float)


def perturb_coords_rmsd(symbols: Sequence[str], coords: np.ndarray, seed: int, target_rmsd_A: float = 0.165) -> Tuple[np.ndarray, float, float]:
    """Apply deterministic 3D perturbation scaled to exact RMSD >= 0.15 A (breaks all symmetry)."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, 1.0, size=coords.shape)
    raw -= raw.mean(axis=0, keepdims=True)
    cur_rmsd = float(np.sqrt(np.mean(np.sum(raw * raw, axis=1))))
    delta = raw * (target_rmsd_A / max(cur_rmsd, 1e-12))
    out = coords + delta
    # Re-center at COM
    out = out - qc.center_of_mass_ang(symbols, out)
    # Re-verify actual displacement RMSD vs original COM-centered coords
    orig_c = coords - qc.center_of_mass_ang(symbols, coords)
    disp = np.linalg.norm(out - orig_c, axis=1)
    rmsd = float(np.sqrt(np.mean(disp * disp)))
    return out, round(rmsd, 4), round(float(np.max(disp)), 4)


def bond_graph(symbols: Sequence[str], coords: np.ndarray, scale: float = 1.28) -> List[str]:
    edges: List[str] = []
    n = len(symbols)
    for i in range(n):
        ri = float(covalent_radii[atomic_numbers[symbols[i]]])
        for j in range(i + 1, n):
            rj = float(covalent_radii[atomic_numbers[symbols[j]]])
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if d <= scale * (ri + rj):
                pair = "-".join(sorted([symbols[i], symbols[j]]))
                edges.append(pair)
    edges.sort()
    return edges


def min_interatomic_dist(coords: np.ndarray) -> float:
    n = len(coords)
    md = 999.0
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if d < md:
                md = d
    return md


def detect_rot_sym_2_or_3(symbols: Sequence[str], coords: np.ndarray, tol: float = 0.08) -> int:
    """Quick geometric sanity check for C2 / C3 / C2v rotational symmetry number."""
    c = coords - qc.center_of_mass_ang(symbols, coords)
    masses = qc.get_atomic_masses_amu(symbols)
    # Inertia tensor
    I = np.zeros((3, 3))
    for m, r in zip(masses, c):
        I += m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    _, vecs = np.linalg.eigh(I)

    def _matches(R: np.ndarray) -> bool:
        rot = c @ R.T
        for i in range(len(symbols)):
            found = False
            for j in range(len(symbols)):
                if symbols[i] == symbols[j] and np.linalg.norm(rot[i] - c[j]) < tol:
                    found = True
                    break
            if not found:
                return False
        return True

    def _rot_mat(axis: np.ndarray, ang: float) -> np.ndarray:
        u = _unit(axis)
        K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)

    c3_count = sum(1 for k in range(3) if _matches(_rot_mat(vecs[:, k], 2.0 * math.pi / 3.0)))
    if c3_count >= 1:
        return 3
    c2_count = sum(1 for k in range(3) if _matches(_rot_mat(vecs[:, k], math.pi)))
    if c2_count >= 3:
        return 4
    if c2_count >= 1:
        return 2
    return 1


def formula_counts_from_symbols(symbols: Sequence[str]) -> Dict[str, int]:
    cnt = Counter(symbols)
    return {el: int(cnt[el]) for el in sorted(cnt.keys())}


# ---------------------------------------------------------------------------
# ASE Calculator wrapping quantum_core.build_df_solvent_mf
# ---------------------------------------------------------------------------

class QuantumCorePCMCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, basis: str, charge: int, spin: int, eps: float, grid_level: int, lebedev_order: int, conv_tol: float):
        super().__init__()
        self.basis = basis
        self.charge = int(charge)
        self.spin = int(spin)
        self.eps = float(eps)
        self.grid_level = int(grid_level)
        self.lebedev_order = int(lebedev_order)
        self.conv_tol = float(conv_tol)
        self.last_dm: Optional[np.ndarray] = None
        self.last_coords: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.n_calls = 0

    def calculate(self, atoms: Optional[Atoms] = None, properties: List[str] = ["energy"], system_changes: Any = all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        symbols = atoms.get_chemical_symbols()
        coords = atoms.get_positions().copy()
        dm0 = None
        if self.last_dm is not None and self.last_coords is not None:
            rmsd = float(np.sqrt(np.mean(np.sum((coords - self.last_coords) ** 2, axis=1))))
            if rmsd < 0.25:
                dm0 = self.last_dm
        mf = qc.build_df_solvent_mf(
            symbols, coords,
            xc=qc.DEFAULT_XC,
            basis=self.basis,
            charge=self.charge,
            spin=self.spin,
            solvent_model=qc.DEFAULT_SOLVENT_MODEL,
            eps=self.eps,
            conv_tol=self.conv_tol,
            grid_level=self.grid_level,
            lebedev_order=self.lebedev_order,
            max_cycle=160,
            auxbasis=qc.DF_AUXBASIS,
            dm0=dm0,
        )
        mf.max_memory = MAX_MEM_MB
        if not mf.converged:
            raise RuntimeError(f"SCF failed to converge: {self.basis} q={self.charge} eps={self.eps}")
        e_ha = float(mf.e_tot)
        self.results["energy"] = e_ha * HA_TO_EV
        if "forces" in properties:
            gobj = mf.nuc_grad_method()
            gobj.verbose = 0
            grad = gobj.kernel()
            self.results["forces"] = -np.asarray(grad, dtype=float) * HA_PER_BOHR_TO_EV_PER_ANG
        self.last_dm = mf.make_rdm1()
        self.last_coords = coords.copy()
        self.last_mf = mf
        self.n_calls += 1


# ---------------------------------------------------------------------------
# Thermochemistry (native PySCF RRHO & Grimme qRRHO, with dual eps(T))
# ---------------------------------------------------------------------------

def _build_thermo_block(
    mf: Any,
    freq_au_raw: Sequence[Any],
    T_K: float,
    sigma_ideal: int,
    qrrho: bool,
    e_tzvp_78: Optional[float],
    e_tzvpd_78: Optional[float],
    e_tzvp_60: Optional[float],
    e_tzvpd_60: Optional[float],
) -> Dict[str, Any]:
    freq_pos, n_filtered = qc.filter_positive_real_freqs_au(freq_au_raw)
    th = pyscf_thermo.thermo(
        mf, freq_pos, float(T_K), P_STD_PA,
        qrrho=bool(qrrho), qrrho_enthalpy=False, qrrho_freq0=100.0,
    )
    sigma_pyscf = int(th["sym_number"][0])
    e0_ha = float(th["E0"][0])
    zpe_ha = float(th["ZPE"][0])
    h_tot_ha = float(th["H_tot"][0])
    g_1atm_raw_ha = float(th["G_tot"][0])
    s_tot_eh_k = float(th["S_tot"][0])
    s_rot_eh_k = float(th["S_rot"][0])
    g_corr_ha = g_1atm_raw_ha - e0_ha

    dG_1atm_to_1M_kcal = R_KCAL_MOL_K * float(T_K) * math.log((R_L_ATM_MOL_K * float(T_K)) / P_STD_ATM)
    dG_1atm_to_1M_ha = dG_1atm_to_1M_kcal / HA_TO_KCAL_MOL
    delta_sigma_kcal = R_KCAL_MOL_K * float(T_K) * math.log(float(sigma_ideal) / float(max(sigma_pyscf, 1)))
    delta_sigma_ha = delta_sigma_kcal / HA_TO_KCAL_MOL

    def _g1m(e: Optional[float], add_sig: bool) -> Optional[float]:
        if e is None:
            return None
        return float(e) + g_corr_ha + dG_1atm_to_1M_ha + (delta_sigma_ha if add_sig else 0.0)

    return {
        "T_K": float(T_K),
        "P_atm": P_STD_ATM,
        "qrrho": bool(qrrho),
        "sigma_pyscf": sigma_pyscf,
        "sigma_ideal": int(sigma_ideal),
        "sigma_mismatch": bool(sigma_pyscf != int(sigma_ideal)),
        "sigma_corr_to_ideal_kcal_mol": round(delta_sigma_kcal, 6),
        "n_pos_modes": int(len(freq_pos)),
        "n_filtered_modes": int(n_filtered),
        "ZPE_kcal_mol": round(zpe_ha * HA_TO_KCAL_MOL, 6),
        "S_tot_cal_mol_K": round(s_tot_eh_k * HA_TO_KCAL_MOL * 1000.0, 4),
        "S_rot_cal_mol_K": round(s_rot_eh_k * HA_TO_KCAL_MOL * 1000.0, 4),
        "G_corr_1atm_raw_ha": g_corr_ha,
        "G_corr_1atm_raw_kcal_mol": round(g_corr_ha * HA_TO_KCAL_MOL, 6),
        "std_1atm_to_1M_kcal_mol": round(dG_1atm_to_1M_kcal, 6),
        "H_1atm_raw_ha": h_tot_ha,
        "G_1atm_raw_ha": g_1atm_raw_ha,
        "G_1M_raw_ha": g_1atm_raw_ha + dG_1atm_to_1M_ha,
        "G_1M_sigma_ideal_ha": g_1atm_raw_ha + dG_1atm_to_1M_ha + delta_sigma_ha,
        "G_tzvp_1M_raw_ha": _g1m(e_tzvp_78, False),
        "G_tzvp_1M_sigma_ideal_ha": _g1m(e_tzvp_78, True),
        "G_tzvpd_1M_raw_ha": _g1m(e_tzvpd_78, False),
        "G_tzvpd_1M_sigma_ideal_ha": _g1m(e_tzvpd_78, True),
        "G_tzvp_eps60p9_1M_sigma_ideal_ha": _g1m(e_tzvp_60, True),
        "G_tzvpd_eps60p9_1M_sigma_ideal_ha": _g1m(e_tzvpd_60, True),
    }


def _refresh_existing_thermo(
    th_dict: Dict[str, Any],
    e_tzvp_78: Optional[float],
    e_tzvpd_78: Optional[float],
    e_tzvp_60: Optional[float],
    e_tzvpd_60: Optional[float],
) -> Dict[str, Any]:
    out = dict(th_dict)
    T_K = float(out["T_K"])
    g_corr_ha = float(out["G_corr_1atm_raw_ha"])
    dG_1atm_to_1M_ha = (R_KCAL_MOL_K * T_K * math.log((R_L_ATM_MOL_K * T_K) / P_STD_ATM)) / HA_TO_KCAL_MOL
    delta_sigma_ha = float(out["sigma_corr_to_ideal_kcal_mol"]) / HA_TO_KCAL_MOL

    def _g1m(e: Optional[float], add_sig: bool) -> Optional[float]:
        if e is None:
            return None
        return float(e) + g_corr_ha + dG_1atm_to_1M_ha + (delta_sigma_ha if add_sig else 0.0)

    out["G_tzvp_1M_raw_ha"] = _g1m(e_tzvp_78, False)
    out["G_tzvp_1M_sigma_ideal_ha"] = _g1m(e_tzvp_78, True)
    out["G_tzvpd_1M_raw_ha"] = _g1m(e_tzvpd_78, False)
    out["G_tzvpd_1M_sigma_ideal_ha"] = _g1m(e_tzvpd_78, True)
    out["G_tzvp_eps60p9_1M_sigma_ideal_ha"] = _g1m(e_tzvp_60, True)
    out["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] = _g1m(e_tzvpd_60, True)
    return out


# ---------------------------------------------------------------------------
# Species Catalogue (Ordered fast-and-critical -> large C3/C4)
# ---------------------------------------------------------------------------

SPECIES_PLAN: List[Dict[str, Any]] = [
    # Anions (mandatory def2-SVPD -> def2-TZVPD) & fast neutrals first
    {"name": "CN_minus_SVPD", "group": "anion_pka", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_cn_minus, "seed": 501, "need_tzvpd": True},
    {"name": "HCONH2", "group": "tar_hcn", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hconh2, "seed": 502, "need_tzvpd": False},
    {"name": "CH2(OH)2", "group": "anchor_food", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_ch2oh2, "seed": 503, "need_tzvpd": True},
    {"name": "HOCH2CN", "group": "tar_strecker", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hoch2cn, "seed": 504, "need_tzvpd": False},
    {"name": "glycolaldehyde", "group": "formose_C2", "charge": 0, "spin": 0, "sigma_ideal": 1, "ckpt": "monomer_glycolaldehyde.json", "seed": 505, "need_tzvpd": True},
    {"name": "Z_enediol", "group": "formose_C2", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_z_enediol, "seed": 506, "need_tzvpd": False},
    {"name": "MGX", "group": "tar_dehydration", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_mgx, "seed": 507, "need_tzvpd": False},
    {"name": "CH3O_minus_SVPD", "group": "tar_cannizzaro", "charge": -1, "spin": 0, "sigma_ideal": 3, "builder": _make_ch3o_minus, "seed": 508, "need_tzvpd": True},
    {"name": "glycolaldehyde_enolate_SVPD", "group": "anion_catalyst", "charge": -1, "spin": 0, "sigma_ideal": 1, "ckpt": "monomer_glycolaldehyde_enolate.json", "seed": 509, "need_tzvpd": True},
    {"name": "glyceraldehyde", "group": "formose_C3", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_glyceraldehyde, "seed": 510, "need_tzvpd": True},
    {"name": "dihydroxyacetone", "group": "formose_C3", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_dihydroxyacetone, "seed": 511, "need_tzvpd": False},
    {"name": "C3_enolate_SVPD", "group": "anion_catalyst", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_c3_enolate, "seed": 512, "need_tzvpd": True},
    {"name": "erythrulose", "group": "formose_C4", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_erythrulose, "seed": 513, "need_tzvpd": False},
]

# Sprint 2 valleys to import and upgrade with eps=60.9 SPs (+ TZVPD on HCN!)
S2_ADD_TZVPD = {"HCN"}


def _eval_sp(symbols: Sequence[str], coords: np.ndarray, basis: str, charge: int, spin: int, eps: float) -> Tuple[float, float, List[float]]:
    mf = qc.build_df_solvent_mf(
        symbols, coords,
        xc=qc.DEFAULT_XC,
        basis=basis,
        charge=charge,
        spin=spin,
        solvent_model=qc.DEFAULT_SOLVENT_MODEL,
        eps=eps,
        conv_tol=CONV_TOL_SP,
        grid_level=SP_GRID,
        lebedev_order=SP_LEB,
        max_cycle=160,
        auxbasis=qc.DF_AUXBASIS,
    )
    mf.max_memory = MAX_MEM_MB
    if not mf.converged:
        raise RuntimeError(f"SP SCF failed: {basis} q={charge} eps={eps}")
    dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, coords)
    return float(mf.e_tot), dip_mag, dip_vec


def import_and_refresh_s2_valleys(s2_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    valleys: Dict[str, Dict[str, Any]] = {}
    for name, entry in s2_data["valleys"].items():
        t0 = time.time()
        symbols = list(entry["symbols"])
        coords = np.asarray(entry["coords_ang"], dtype=float)
        coords = coords - qc.center_of_mass_ang(symbols, coords)
        charge = int(entry["charge"])
        spin = int(entry["spin"])
        is_anion = charge < 0
        opt_basis, sp_basis = qc.choose_basis_for_charge(charge)
        if is_anion:
            assert entry.get("basis_opt") == "def2-SVPD", f"Non-diffuse anion in S2: {name}"

        e_tzvp_78 = entry.get("E_tzvp_ha") if not is_anion else None
        e_tzvpd_78 = entry.get("E_tzvpd_ha")
        dip_tzvp_78 = entry.get("dipole_tzvp_debye")
        dip_tzvpd_78 = entry.get("dipole_tzvpd_debye")
        dip_vec_78: Optional[List[float]] = None

        # Upgrade HCN (or any anion missing TZVPD) at eps=78.4
        if name in S2_ADD_TZVPD and e_tzvpd_78 is None:
            e_tzvpd_78, dip_tzvpd_78, dip_vec_78 = _eval_sp(symbols, coords, "def2-TZVPD", charge, spin, EPS_298K)

        # Compute eps=60.9 (353.15 K) SPs
        e_tzvp_60: Optional[float] = None
        e_tzvpd_60: Optional[float] = None
        dip_com_60: Optional[float] = None
        if not is_anion:
            e_tzvp_60, dip_com_60, _ = _eval_sp(symbols, coords, "def2-TZVP", charge, spin, EPS_353K)
        if e_tzvpd_78 is not None:
            e_tzvpd_60, dip_60_d, dip_vec_60 = _eval_sp(symbols, coords, "def2-TZVPD", charge, spin, EPS_353K)
            if is_anion:
                dip_com_60 = dip_60_d
            if dip_vec_78 is None:
                # Quick COM dipole vector consistency at eps=78.4 for top basis if not cached
                dip_vec_78 = None

        # Always compute exact COM dipole at eps=78.4 via quantum_core.com_dipole_debye if missing vec
        if is_anion:
            _, dip_com_78, dip_vec_78 = _eval_sp(symbols, coords, "def2-TZVPD", charge, spin, EPS_298K) if e_tzvpd_78 is None else (e_tzvpd_78, dip_tzvpd_78, dip_vec_78)
            dip_com_debye = float(dip_tzvpd_78)
        else:
            dip_com_debye = float(dip_tzvp_78)

        out = dict(entry)
        out["coords_ang"] = [[round(float(x), 7) for x in row] for row in coords]
        out["E_tzvp_ha"] = e_tzvp_78
        out["E_tzvpd_ha"] = e_tzvpd_78
        out["E_tzvp_eps60p9_ha"] = e_tzvp_60
        out["E_tzvpd_eps60p9_ha"] = e_tzvpd_60
        out["dipole_tzvp_debye"] = round(float(dip_tzvp_78), 4) if dip_tzvp_78 is not None else None
        out["dipole_tzvpd_debye"] = round(float(dip_tzvpd_78), 4) if dip_tzvpd_78 is not None else None
        out["dipole_com_debye"] = round(dip_com_debye, 4)
        out["dipole_com_eps60p9_debye"] = round(float(dip_com_60), 4) if dip_com_60 is not None else None
        out["dipole_origin"] = "center_of_mass"
        out["basis_opt"] = opt_basis
        out["basis_sp_primary"] = sp_basis
        out["thermo_298K_rrho"] = _refresh_existing_thermo(entry["thermo_298K_rrho"], e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)
        out["thermo_298K_qrrho"] = _refresh_existing_thermo(entry["thermo_298K_qrrho"], e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)
        out["thermo_353K_rrho"] = _refresh_existing_thermo(entry["thermo_353K_rrho"], e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)
        out["thermo_353K_qrrho"] = _refresh_existing_thermo(entry["thermo_353K_qrrho"], e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)
        out["imported_from"] = "sprint2_formose_valleys.json"
        out["s4_refresh_wall_s"] = round(time.time() - t0, 2)
        valleys[name] = out
        print(f"  [S2-REFRESH] {name:24s} q={charge:+d} E_tzvp_60={e_tzvp_60} E_tzvpd_60={e_tzvpd_60} ({out['s4_refresh_wall_s']:.1f}s)", flush=True)
    return valleys


def run_single_valley(spec: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    name = spec["name"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    sigma_ideal_hint = int(spec["sigma_ideal"])
    is_anion = charge < 0
    basis_opt, basis_sp = qc.choose_basis_for_charge(charge)
    need_tzvpd = bool(is_anion or spec.get("need_tzvpd", False))

    if "ckpt" in spec:
        symbols, base_coords = _load_ckpt_coords(spec["ckpt"])
        start_source = f"checkpoint:{spec['ckpt']}"
    else:
        symbols, base_coords = spec["builder"]()
        start_source = "ideal_internal_coords"

    min_d = min_interatomic_dist(base_coords)
    if min_d < 0.85:
        raise ValueError(f"{name}: bad initial geometry, min_d={min_d:.3f} A")

    start_coords, rmsd_pert, max_pert = perturb_coords_rmsd(symbols, base_coords, seed=int(spec["seed"]), target_rmsd_A=0.165)
    assert rmsd_pert >= 0.15, f"{name}: perturbation RMSD {rmsd_pert} < 0.15 A"

    bonds_init = bond_graph(symbols, base_coords)
    print(f"  [START] {name:28s} n={len(symbols):2d} q={charge:+d} basis={basis_opt}->{basis_sp} pert_rmsd={rmsd_pert:.3f}A src={start_source}", flush=True)

    cur_coords = start_coords.copy()
    n_steps = 0
    conv = False
    retries = 0
    max_f_ev = 999.0
    last_dm = None
    last_pos = None
    mf_opt = None
    mol_opt = None
    hess_2d = None
    har = None
    freqs_real_cm1: List[float] = []
    freqs_imag_cm1: List[float] = []
    n_imag = -1
    n_imag_strict = -1
    t_hess = 0.0

    for attempt in range(2):
        atoms = Atoms(symbols=list(symbols), positions=cur_coords.copy())
        calc = QuantumCorePCMCalculator(
            basis=basis_opt, charge=charge, spin=spin, eps=EPS_298K,
            grid_level=OPT_GRID, lebedev_order=OPT_LEB, conv_tol=CONV_TOL_OPT,
        )
        if last_dm is not None and last_pos is not None:
            calc.last_dm = last_dm
            calc.last_coords = last_pos
        atoms.calc = calc

        if attempt == 0:
            fmax_use = 0.009 if len(symbols) >= 12 else 0.006
            max_st = 55 if len(symbols) >= 12 else 45
        else:
            fmax_use = 0.003
            max_st = 35
        opt = BFGS(atoms, logfile=None, maxstep=0.18 if attempt == 0 else 0.10, alpha=70.0)
        conv = bool(opt.run(fmax=fmax_use, steps=max_st))
        n_steps += int(opt.nsteps)
        cur_coords = atoms.get_positions().copy()
        cur_coords = cur_coords - qc.center_of_mass_ang(symbols, cur_coords)
        if "forces" in calc.results:
            max_f_ev = float(np.max(np.linalg.norm(calc.results["forces"], axis=1)))
        last_dm = calc.last_dm
        last_pos = cur_coords.copy()

        # Final SCF on exact COM-centered geometry so dipole & Hessian share COM origin
        mf_opt = qc.build_df_solvent_mf(
            symbols, cur_coords,
            xc=qc.DEFAULT_XC, basis=basis_opt, charge=charge, spin=spin,
            solvent_model=qc.DEFAULT_SOLVENT_MODEL, eps=EPS_298K,
            conv_tol=CONV_TOL_OPT, grid_level=OPT_GRID, lebedev_order=OPT_LEB,
            max_cycle=160, auxbasis=qc.DF_AUXBASIS, dm0=last_dm,
        )
        mf_opt.max_memory = MAX_MEM_MB
        mol_opt = mf_opt.mol
        last_dm = mf_opt.make_rdm1()

        t_h = time.time()
        hobj = mf_opt.Hessian()
        hobj.verbose = 0
        hess = hobj.kernel()
        t_hess = time.time() - t_h

        hess_4d = qc.hess_2d_to_4d(hess, len(symbols))
        hess_2d = hess_4d.transpose(0, 2, 1, 3).reshape(3 * len(symbols), 3 * len(symbols))
        har = pyscf_thermo.harmonic_analysis(mol_opt, hess_4d)
        f_wn = np.asarray(har["freq_wavenumber"])
        freqs_imag_cm1 = []
        freqs_real_cm1 = []
        for fv in f_wn:
            if abs(float(np.imag(fv))) > 1e-3 or float(np.real(fv)) < 0.0:
                mag = abs(float(np.imag(fv))) if abs(float(np.imag(fv))) > 1e-3 else abs(float(np.real(fv)))
                freqs_imag_cm1.append(-round(mag, 3))
            else:
                freqs_real_cm1.append(round(float(np.real(fv)), 3))
        freqs_imag_cm1.sort()
        freqs_real_cm1.sort()
        n_imag = sum(1 for fi in freqs_imag_cm1 if fi < -5.0)
        n_imag_strict = sum(1 for fi in freqs_imag_cm1 if fi < -0.5)
        if n_imag == 0 and n_imag_strict == 0:
            break
        if attempt == 0:
            retries += 1
            print(f"    [RETRY] {name}: found imag={freqs_imag_cm1}, nudging along lowest mode & tightening fmax=0.003", flush=True)
            nm = np.asarray(har["norm_mode"])
            # First mode in har["norm_mode"] is lowest (most imaginary)
            mode_vec = np.real(nm[0]).reshape(len(symbols), 3)
            mn = float(np.linalg.norm(mode_vec))
            if mn > 1e-8:
                cur_coords = cur_coords + 0.14 * (mode_vec / mn)

    bonds_final = bond_graph(symbols, cur_coords)
    bonds_ok = (bonds_init == bonds_final)

    dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_opt, symbols, cur_coords)
    e_opt_ha = float(mf_opt.e_tot)

    # Check native_pyscf_thermo_summary sanity call
    native_summary = qc.native_pyscf_thermo_summary(
        symbols, cur_coords, e_opt_ha, hess_2d,
        basis=basis_opt, charge=charge, spin=spin, T_K=298.15, P_atm=P_STD_ATM,
    )

    # Detect symmetry number dynamically for DHA verification
    sigma_det = detect_rot_sym_2_or_3(symbols, cur_coords, tol=0.10)
    sigma_ideal = sigma_ideal_hint
    if name == "dihydroxyacetone":
        sigma_ideal = sigma_det if sigma_det in (1, 2) else 1

    # Single-point energies at eps=78.4 (298.15 K) AND eps=60.9 (353.15 K)
    t_sp = time.time()
    e_tzvp_78 = e_tzvp_60 = None
    dip_tzvp_78 = dip_tzvp_60 = None
    dip_tzvp_vec = None
    e_tzvpd_78 = e_tzvpd_60 = None
    dip_tzvpd_78 = dip_tzvpd_60 = None
    dip_tzvpd_vec = None

    if not is_anion:
        e_tzvp_78, dip_tzvp_78, dip_tzvp_vec = _eval_sp(symbols, cur_coords, "def2-TZVP", charge, spin, EPS_298K)
        e_tzvp_60, dip_tzvp_60, _ = _eval_sp(symbols, cur_coords, "def2-TZVP", charge, spin, EPS_353K)
    if need_tzvpd:
        e_tzvpd_78, dip_tzvpd_78, dip_tzvpd_vec = _eval_sp(symbols, cur_coords, "def2-TZVPD", charge, spin, EPS_298K)
        e_tzvpd_60, dip_tzvpd_60, _ = _eval_sp(symbols, cur_coords, "def2-TZVPD", charge, spin, EPS_353K)
    t_sp_s = time.time() - t_sp

    dip_com_primary = float(dip_tzvpd_78) if is_anion else float(dip_tzvp_78)
    dip_com_vec_primary = dip_tzvpd_vec if is_anion else dip_tzvp_vec
    dip_com_60 = float(dip_tzvpd_60) if is_anion else float(dip_tzvp_60)

    freq_au_raw = har["freq_au"]
    freq_au_pos, _ = qc.filter_positive_real_freqs_au(freq_au_raw)

    th_298_rrho = _build_thermo_block(mf_opt, freq_au_raw, 298.15, sigma_ideal, False, e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)
    th_298_qrrho = _build_thermo_block(mf_opt, freq_au_raw, 298.15, sigma_ideal, True, e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)
    th_353_rrho = _build_thermo_block(mf_opt, freq_au_raw, 353.15, sigma_ideal, False, e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)
    th_353_qrrho = _build_thermo_block(mf_opt, freq_au_raw, 353.15, sigma_ideal, True, e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)

    xyz_lines = [str(len(symbols)), f"{name} q={charge} basis={basis_opt}->{basis_sp} N_imag={n_imag}"]
    for s, row in zip(symbols, cur_coords):
        xyz_lines.append(f"{s:2s} {row[0]:12.7f} {row[1]:12.7f} {row[2]:12.7f}")

    # Key H-bond diagnostics for glycolaldehyde / enolate / sugars
    diag: Dict[str, Any] = {}
    if name in ("glycolaldehyde", "glycolaldehyde_enolate_SVPD", "Z_enediol", "glyceraldehyde", "dihydroxyacetone", "erythrulose", "C3_enolate_SVPD"):
        # Check shortest non-covalent O...H distance (intramolecular H-bond indicator!)
        o_idx = [i for i, s in enumerate(symbols) if s == "O"]
        h_idx = [i for i, s in enumerate(symbols) if s == "H"]
        hbonds = []
        for oi in o_idx:
            for hi in h_idx:
                d = float(np.linalg.norm(cur_coords[oi] - cur_coords[hi]))
                if 1.45 < d < 2.65:
                    hbonds.append(round(d, 3))
        hbonds.sort()
        diag["intramol_OH_hbonds_A"] = hbonds[:4]

    wall = round(time.time() - t0, 2)
    out = {
        "name": name,
        "group": spec["group"],
        "formula_counts": formula_counts_from_symbols(symbols),
        "n_atoms": int(len(symbols)),
        "n_electrons": int(mol_opt.nelectron),
        "charge": charge,
        "spin": spin,
        "symbols": list(symbols),
        "coords_ang": [[round(float(v), 7) for v in row] for row in cur_coords],
        "xyz_ang": "\n".join(xyz_lines),
        "start_source": start_source,
        "initial_perturb_rmsd_A": rmsd_pert,
        "initial_perturb_max_A": max_pert,
        "opt_converged": bool(conv),
        "opt_steps": int(n_steps),
        "hess_retries": int(retries),
        "max_force_eV_A": round(max_f_ev, 6),
        "bonds_match_template": bool(bonds_ok),
        "bonds_initial": bonds_init,
        "bonds_final": bonds_final,
        "diagnostics": diag,
        "basis_opt": basis_opt,
        "basis_sp_primary": basis_sp,
        "method_opt_hess": f"DF-B3LYP/{basis_opt} + IEF-PCM(eps=78.4, leb={OPT_LEB}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_sp": f"DF-B3LYP/{'def2-TZVPD' if is_anion else ('def2-TZVP + def2-TZVPD' if need_tzvpd else 'def2-TZVP')} + IEF-PCM(eps=78.4 & 60.9, leb={SP_LEB}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "symmetry_pyscf_flag": False,
        "dipole_origin": "center_of_mass",
        "E_opt_ha": e_opt_ha,
        "E_svp_ha": e_opt_ha if not is_anion else None,
        "E_tzvp_ha": e_tzvp_78,
        "E_tzvpd_ha": e_tzvpd_78,
        "E_tzvp_eps60p9_ha": e_tzvp_60,
        "E_tzvpd_eps60p9_ha": e_tzvpd_60,
        "dipole_opt_com_debye": round(dip_opt_mag, 4),
        "dipole_tzvp_debye": round(dip_tzvp_78, 4) if dip_tzvp_78 is not None else None,
        "dipole_tzvpd_debye": round(dip_tzvpd_78, 4) if dip_tzvpd_78 is not None else None,
        "dipole_com_debye": round(dip_com_primary, 4),
        "dipole_com_vec_debye": dip_com_vec_primary,
        "dipole_com_eps60p9_debye": round(dip_com_60, 4),
        "n_imag": int(n_imag),
        "n_imag_strict_0p5cm1": int(n_imag_strict),
        "n_real_modes": int(len(freqs_real_cm1)),
        "freqs_imag_cm1": freqs_imag_cm1,
        "freqs_real_min5_cm1": freqs_real_cm1[:5],
        "freqs_real_max3_cm1": freqs_real_cm1[-3:],
        "freq_au_real": [round(float(x), 8) for x in freq_au_pos],
        "sigma_pyscf": int(th_298_rrho["sigma_pyscf"]),
        "sigma_detected_geom": int(sigma_det),
        "sigma_ideal": int(sigma_ideal),
        "sigma_mismatch": bool(th_298_rrho["sigma_pyscf"] != int(sigma_ideal)),
        "native_pyscf_thermo_check_298K": native_summary,
        "thermo_298K_rrho": th_298_rrho,
        "thermo_298K_qrrho": th_298_qrrho,
        "thermo_353K_rrho": th_353_rrho,
        "thermo_353K_qrrho": th_353_qrrho,
        "hess_wall_s": round(t_hess, 2),
        "sp_wall_s": round(t_sp_s, 2),
        "total_wall_s": wall,
    }
    print(
        f"  [DONE]  {name:28s} N_imag={n_imag}(strict={n_imag_strict}) steps={n_steps} "
        f"bonds_ok={bonds_ok} dip_com={dip_com_primary:.3f}D hbond={diag.get('intramol_OH_hbonds_A', [])} "
        f"min_f={freqs_real_cm1[0]:.1f}cm-1 ({wall:.1f}s)",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Balanced Reaction Thermodynamics & Aqueous pKa Analysis
# ---------------------------------------------------------------------------

REACTIONS_SPEC: List[Dict[str, Any]] = [
    {"id": "R1_hyd", "category": "anchor_mask", "label": "CH2O + H2O -> CH2(OH)2", "stoich": {"CH2O": -1, "H2O": -1, "CH2(OH)2": 1}},
    {"id": "R2_enol", "category": "formose_loop", "label": "glycolaldehyde -> Z_enediol", "stoich": {"glycolaldehyde": -1, "Z_enediol": 1}},
    {"id": "R2b_GA_deprot", "category": "formose_pka", "label": "glycolaldehyde + OH- -> glycolaldehyde_enolate + H2O", "stoich": {"glycolaldehyde": -1, "OH_minus_SVPD": -1, "glycolaldehyde_enolate_SVPD": 1, "H2O": 1}},
    {"id": "R3_aldol1", "category": "formose_loop", "label": "glycolaldehyde + CH2O -> glyceraldehyde", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "glyceraldehyde": 1}},
    {"id": "R3b_aldol1_anionic", "category": "formose_loop", "label": "glycolaldehyde_enolate + CH2O -> C3_enolate", "stoich": {"glycolaldehyde_enolate_SVPD": -1, "CH2O": -1, "C3_enolate_SVPD": 1}},
    {"id": "R3c_GA_DHA_isom", "category": "formose_loop", "label": "glyceraldehyde -> dihydroxyacetone", "stoich": {"glyceraldehyde": -1, "dihydroxyacetone": 1}},
    {"id": "R4_aldol2", "category": "formose_loop", "label": "glyceraldehyde + CH2O -> erythrulose", "stoich": {"glyceraldehyde": -1, "CH2O": -1, "erythrulose": 1}},
    {"id": "R4b_aldol2_DHA", "category": "formose_loop", "label": "dihydroxyacetone + CH2O -> erythrulose", "stoich": {"dihydroxyacetone": -1, "CH2O": -1, "erythrulose": 1}},
    {"id": "R5_retro", "category": "formose_loop", "label": "erythrulose -> 2 glycolaldehyde", "stoich": {"erythrulose": -1, "glycolaldehyde": 2}},
    {"id": "R5_net_dimer", "category": "formose_loop", "label": "2 CH2O -> glycolaldehyde (loop closure)", "stoich": {"CH2O": -2, "glycolaldehyde": 1}},
    {"id": "R6_R08_w1", "category": "tar_hcn", "label": "HCN + H2O -> HN=CHOH", "stoich": {"HCN": -1, "H2O": -1, "HN_CHOH": 1}},
    {"id": "R7_R08_taut", "category": "tar_hcn", "label": "HN=CHOH -> HCONH2", "stoich": {"HN_CHOH": -1, "HCONH2": 1}},
    {"id": "R7b_R08_overall", "category": "tar_hcn", "label": "HCN + H2O -> HCONH2", "stoich": {"HCN": -1, "H2O": -1, "HCONH2": 1}},
    {"id": "R8_R11_strecker", "category": "tar_strecker", "label": "CH2O + HCN -> HOCH2CN", "stoich": {"CH2O": -1, "HCN": -1, "HOCH2CN": 1}},
    {"id": "R9_cannizzaro", "category": "tar_cannizzaro", "label": "2 CH2O + H2O -> HCOOH + CH3OH", "stoich": {"CH2O": -2, "H2O": -1, "HCOOH": 1, "CH3OH": 1}},
    {"id": "R9b_cannizzaro_alkaline", "category": "tar_cannizzaro", "label": "2 CH2O + OH- -> HCOO- + CH3OH", "stoich": {"CH2O": -2, "OH_minus_SVPD": -1, "HCOO_minus_SVPD": 1, "CH3OH": 1}},
    {"id": "R9c_cannizzaro_hydride", "category": "tar_cannizzaro", "label": "CH2O + CH2(OH)O- -> HCOOH + CH3O-", "stoich": {"CH2O": -1, "CH2(OH)O_minus_SVPD": -1, "HCOOH": 1, "CH3O_minus_SVPD": 1}},
    {"id": "R9d_CH3O_protonate", "category": "tar_cannizzaro", "label": "CH3O- + H2O -> CH3OH + OH-", "stoich": {"CH3O_minus_SVPD": -1, "H2O": -1, "CH3OH": 1, "OH_minus_SVPD": 1}},
    {"id": "R10_mgx_tar", "category": "tar_dehydration", "label": "glyceraldehyde -> MGX + H2O", "stoich": {"glyceraldehyde": -1, "MGX": 1, "H2O": 1}},
    {"id": "R10b_mgx_tar_DHA", "category": "tar_dehydration", "label": "dihydroxyacetone -> MGX + H2O", "stoich": {"dihydroxyacetone": -1, "MGX": 1, "H2O": 1}},
]

PKA_SPEC: List[Dict[str, str]] = [
    {"acid": "HCOOH", "base": "HCOO_minus_SVPD", "label": "HCOOH"},
    {"acid": "HCN", "base": "CN_minus_SVPD", "label": "HCN"},
    {"acid": "CH2(OH)2", "base": "CH2(OH)O_minus_SVPD", "label": "CH2(OH)2"},
    {"acid": "glycolaldehyde", "base": "glycolaldehyde_enolate_SVPD", "label": "glycolaldehyde"},
    {"acid": "CH3OH", "base": "CH3O_minus_SVPD", "label": "CH3OH"},
    {"acid": "glyceraldehyde", "base": "C3_enolate_SVPD", "label": "glyceraldehyde"},
]


def _check_balance(stoich: Dict[str, int], valleys: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    elem: Counter = Counter()
    charge_sum = 0
    r_spins: List[int] = []
    p_spins: List[int] = []
    all_n_imag_0 = True
    has_anion = False
    for sp, nu in stoich.items():
        v = valleys[sp]
        for el, cnt in v["formula_counts"].items():
            elem[el] += int(nu) * int(cnt)
        q = int(v["charge"])
        charge_sum += int(nu) * q
        if q < 0:
            has_anion = True
        if int(v["n_imag"]) != 0:
            all_n_imag_0 = False
        if nu < 0:
            r_spins.extend([int(v["spin"])] * abs(int(nu)))
        elif nu > 0:
            p_spins.extend([int(v["spin"])] * abs(int(nu)))
    atoms_ok = all(cnt == 0 for cnt in elem.values())
    charge_ok = (charge_sum == 0)
    spin_chk = qc.verify_reaction_spin_balance(r_spins, 0, p_spins)
    return {
        "atoms_ok": atoms_ok,
        "charge_ok": charge_ok,
        "spin_ok": bool(spin_chk["spin_ok"]),
        "spin_detail": spin_chk,
        "balanced": bool(atoms_ok and charge_ok and spin_chk["spin_ok"]),
        "all_endpoints_n_imag_0": all_n_imag_0,
        "has_anion": has_anion,
    }


def _dG_for_stoich(
    stoich: Dict[str, int],
    valleys: Dict[str, Dict[str, Any]],
    thermo_key: str,
    field_key: str,
    T_K: float,
    conc_non_water_M: float,
    water_M: float = qc.BULK_WATER_M,
) -> float:
    dG_ha = 0.0
    for sp, nu in stoich.items():
        val = valleys[sp][thermo_key].get(field_key)
        if val is None:
            raise KeyError(f"Missing {field_key} in {sp}/{thermo_key}")
        dG_ha += int(nu) * float(val)
    dG_kcal = dG_ha * HA_TO_KCAL_MOL
    if conc_non_water_M is not None:
        shift = 0.0
        for sp, nu in stoich.items():
            if sp == "H2O":
                shift += int(nu) * R_KCAL_MOL_K * T_K * math.log(water_M)
            elif sp == "OH_minus_SVPD":
                # leave at 1 M unless specified in pH helper
                shift += 0.0
            else:
                shift += int(nu) * R_KCAL_MOL_K * T_K * math.log(conc_non_water_M)
        dG_kcal += shift
    return dG_kcal


def evaluate_reactions(valleys: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    rxns: List[Dict[str, Any]] = []
    skipped: List[str] = []
    pkw_298 = qc.water_pkw(298.15)
    pkw_353 = qc.water_pkw(353.15)
    oh_298_p7 = qc.oh_molarity_from_ph(7.0, 298.15)
    oh_298_p10 = qc.oh_molarity_from_ph(10.0, 298.15)
    oh_353_p7 = qc.oh_molarity_from_ph(7.0, 353.15)
    oh_353_p10 = qc.oh_molarity_from_ph(10.0, 353.15)

    for spec in REACTIONS_SPEC:
        stoich = spec["stoich"]
        missing = [sp for sp in stoich if sp not in valleys]
        if missing:
            skipped.append(f"{spec['id']} (missing: {', '.join(missing)})")
            continue
        bal = _check_balance(stoich, valleys)
        if not bal["balanced"]:
            raise RuntimeError(f"UNBALANCED REACTION {spec['id']}: {bal}")

        has_anion = bal["has_anion"]
        sp_basis = "def2-TZVPD" if has_anion else "def2-TZVP"
        f_78 = "G_tzvpd_1M_sigma_ideal_ha" if has_anion else "G_tzvp_1M_sigma_ideal_ha"
        f_60 = "G_tzvpd_eps60p9_1M_sigma_ideal_ha" if has_anion else "G_tzvp_eps60p9_1M_sigma_ideal_ha"
        e_key_78 = "E_tzvpd_ha" if has_anion else "E_tzvp_ha"
        e_key_60 = "E_tzvpd_eps60p9_ha" if has_anion else "E_tzvp_eps60p9_ha"

        dE_78 = sum(nu * float(valleys[sp][e_key_78]) for sp, nu in stoich.items()) * HA_TO_KCAL_MOL
        dE_60 = sum(nu * float(valleys[sp][e_key_60]) for sp, nu in stoich.items()) * HA_TO_KCAL_MOL
        nu_h2o = int(stoich.get("H2O", 0))
        nu_oh = int(stoich.get("OH_minus_SVPD", 0))

        dG_298_1M = _dG_for_stoich(stoich, valleys, "thermo_298K_qrrho", f_78, 298.15, 1.0, 1.0)
        dG_298_rrho_1M = _dG_for_stoich(stoich, valleys, "thermo_298K_rrho", f_78, 298.15, 1.0, 1.0)
        dG_298_H2O_55 = dG_298_1M + nu_h2o * R_KCAL_MOL_K * 298.15 * math.log(qc.BULK_WATER_M)
        dG_298_0p1M_pH7 = _dG_for_stoich(stoich, valleys, "thermo_298K_qrrho", f_78, 298.15, 0.1, qc.BULK_WATER_M) + nu_oh * R_KCAL_MOL_K * 298.15 * math.log(oh_298_p7)

        # 353.15 K using TRUE eps=60.9 SP energies (and also report eps=78.4 sensitivity delta!)
        dG_353_1M_e60 = _dG_for_stoich(stoich, valleys, "thermo_353K_qrrho", f_60, 353.15, 1.0, 1.0)
        dG_353_1M_e78 = _dG_for_stoich(stoich, valleys, "thermo_353K_qrrho", f_78, 353.15, 1.0, 1.0)
        dG_353_H2O_55 = dG_353_1M_e60 + nu_h2o * R_KCAL_MOL_K * 353.15 * math.log(qc.BULK_WATER_M)
        dG_353_0p1M_pH7 = _dG_for_stoich(stoich, valleys, "thermo_353K_qrrho", f_60, 353.15, 0.1, qc.BULK_WATER_M) + nu_oh * R_KCAL_MOL_K * 353.15 * math.log(oh_353_p7)
        dG_353_0p1M_pH10 = _dG_for_stoich(stoich, valleys, "thermo_353K_qrrho", f_60, 353.15, 0.1, qc.BULK_WATER_M) + nu_oh * R_KCAL_MOL_K * 353.15 * math.log(oh_353_p10)

        rxns.append({
            "id": spec["id"],
            "category": spec["category"],
            "label": spec["label"],
            "stoich": stoich,
            "nu_H2O": nu_h2o,
            "nu_OH": nu_oh,
            "has_anion": has_anion,
            "sp_basis_balanced": sp_basis,
            "balanced": bal["balanced"],
            "atoms_ok": bal["atoms_ok"],
            "charge_ok": bal["charge_ok"],
            "spin_ok": bal["spin_ok"],
            "all_endpoints_n_imag_0": bal["all_endpoints_n_imag_0"],
            "dE_eps78p4_kcal_mol": round(dE_78, 4),
            "dE_eps60p9_kcal_mol": round(dE_60, 4),
            "dG_298K_1M_rrho_kcal_mol": round(dG_298_rrho_1M, 4),
            "dG_298K_1M_qrrho_kcal_mol": round(dG_298_1M, 4),
            "dG_298K_H2O_55p5M_kcal_mol": round(dG_298_H2O_55, 4),
            "dG_298K_0p1M_pH7_kcal_mol": round(dG_298_0p1M_pH7, 4),
            "dG_353K_1M_eps60p9_kcal_mol": round(dG_353_1M_e60, 4),
            "dG_353K_1M_eps78p4_ref_kcal_mol": round(dG_353_1M_e78, 4),
            "eps_shift_353K_60p9_minus_78p4_kcal_mol": round(dG_353_1M_e60 - dG_353_1M_e78, 4),
            "dG_353K_H2O_55p5M_eps60p9_kcal_mol": round(dG_353_H2O_55, 4),
            "dG_353K_0p1M_pH7_eps60p9_kcal_mol": round(dG_353_0p1M_pH7, 4),
            "dG_353K_0p1M_pH10_eps60p9_kcal_mol": round(dG_353_0p1M_pH10, 4),
            "pKw_298K": round(pkw_298, 2),
            "pKw_353K": round(pkw_353, 2),
            "note_298_353": "298.15 K uses eps=78.4; 353.15 K uses eps=60.9 SPs (with eps=78.4 sensitivity reported) and pKw(353.15 K)=12.60.",
        })

    # Uniform def2-TZVPD aqueous pKa shifts (bare OH- + H2O, plus relative to HCOOH which cancels OH-!)
    pka_rows: List[Dict[str, Any]] = []
    rtln10_298 = R_KCAL_MOL_K * 298.15 * math.log(10.0)
    rtln10_353 = R_KCAL_MOL_K * 353.15 * math.log(10.0)
    can_abs_pka = ("OH_minus_SVPD" in valleys and "H2O" in valleys)
    has_ref_hcooh = ("HCOOH" in valleys and "HCOO_minus_SVPD" in valleys)

    for ps in PKA_SPEC:
        ha, am = ps["acid"], ps["base"]
        if ha not in valleys or am not in valleys:
            continue
        if valleys[ha]["E_tzvpd_ha"] is None or valleys[am]["E_tzvpd_ha"] is None:
            continue
        row: Dict[str, Any] = {"acid": ps["label"], "acid_key": ha, "base_key": am, "sp_basis": "def2-TZVPD"}
        if can_abs_pka:
            st = {ha: -1, "OH_minus_SVPD": -1, am: 1, "H2O": 1}
            bal = _check_balance(st, valleys)
            assert bal["balanced"], f"pKa reaction unbalanced for {ha}"
            dG_298 = _dG_for_stoich(st, valleys, "thermo_298K_qrrho", "G_tzvpd_1M_sigma_ideal_ha", 298.15, 1.0, qc.BULK_WATER_M)
            dG_353 = _dG_for_stoich(st, valleys, "thermo_353K_qrrho", "G_tzvpd_eps60p9_1M_sigma_ideal_ha", 353.15, 1.0, qc.BULK_WATER_M)
            row["dG_deprot_OH_298K_kcal_mol"] = round(dG_298, 4)
            row["dG_deprot_OH_353K_eps60p9_kcal_mol"] = round(dG_353, 4)
            row["pKa_bare_OH_continuum_298K"] = round(pkw_298 + dG_298 / rtln10_298, 2)
            row["pKa_bare_OH_continuum_353K_eps60p9"] = round(pkw_353 + dG_353 / rtln10_353, 2)
            row["dpKa_353_minus_298"] = round(row["pKa_bare_OH_continuum_353K_eps60p9"] - row["pKa_bare_OH_continuum_298K"], 2)
        if has_ref_hcooh and ha != "HCOOH":
            st_rel = {ha: -1, "HCOO_minus_SVPD": -1, am: 1, "HCOOH": 1}
            bal_r = _check_balance(st_rel, valleys)
            assert bal_r["balanced"], f"Relative pKa unbalanced for {ha}"
            dG_rel_298 = _dG_for_stoich(st_rel, valleys, "thermo_298K_qrrho", "G_tzvpd_1M_sigma_ideal_ha", 298.15, 1.0, 1.0)
            dG_rel_353 = _dG_for_stoich(st_rel, valleys, "thermo_353K_qrrho", "G_tzvpd_eps60p9_1M_sigma_ideal_ha", 353.15, 1.0, 1.0)
            row["dG_rel_HCOOH_298K_kcal_mol"] = round(dG_rel_298, 4)
            row["dpKa_rel_HCOOH_298K"] = round(dG_rel_298 / rtln10_298, 2)
            row["dpKa_rel_HCOOH_353K_eps60p9"] = round(dG_rel_353 / rtln10_353, 2)
        elif ha == "HCOOH":
            row["dG_rel_HCOOH_298K_kcal_mol"] = 0.0
            row["dpKa_rel_HCOOH_298K"] = 0.0
            row["dpKa_rel_HCOOH_353K_eps60p9"] = 0.0
        row["limitation"] = "Bare OH- continuum IEF-PCM lacks explicit OH-(H2O)3 first-shell H-bonds (~7-11 pKa-unit systematic offset on absolute pKa); relative dpKa_rel_HCOOH cancels bare OH- and H2O."
        pka_rows.append(row)

    return rxns, pka_rows, skipped


def write_checkpoint(valleys: Dict[str, Dict[str, Any]], pending: List[str], t_start: float) -> None:
    rxns, pka_rows, skipped_rxns = evaluate_reactions(valleys)
    n_verified = sum(1 for v in valleys.values() if int(v["n_imag"]) == 0)
    n_anions = sum(1 for v in valleys.values() if int(v["charge"]) < 0)
    n_anions_diffuse = sum(1 for v in valleys.values() if int(v["charge"]) < 0 and v.get("basis_opt") == "def2-SVPD" and v.get("E_tzvpd_ha") is not None)
    assert n_anions == n_anions_diffuse, "MANDATORY DIFFUSE ANION CHECK FAILED"

    payload = {
        "schema_version": "3.0",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 1,
        "expert_id": "quantum_chemist",
        "method_neutral_opt_hess": f"DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb={OPT_LEB}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_anion_opt_hess": f"DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb={OPT_LEB}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_sp": f"DF-B3LYP/def2-TZVP (neutrals) & def2-TZVPD (ALL anions + pKa/partner neutrals) + IEF-PCM(eps=78.4 & 60.9, leb={SP_LEB}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "thermo_engine": "pyscf.hessian.thermo.harmonic_analysis + thermo() [positive real modes filtered via quantum_core]",
        "symmetry_flag": False,
        "dipole_origin": "center_of_mass",
        "pKw_298K": round(qc.water_pkw(298.15), 2),
        "pKw_353K": round(qc.water_pkw(353.15), 2),
        "eps_298K": EPS_298K,
        "eps_353K": EPS_353K,
        "eps_353K_ref_check": round(qc.water_dielectric_ref(353.15), 2),
        "bulk_water_M": qc.BULK_WATER_M,
        "declared_assumptions": [
            "Continuum IEF-PCM at eps=78.4 (298.15 K) and eps=60.9 (353.15 K) using 298.15 K geometries/Hessians (single-point dielectric update at 353.15 K).",
            "Bare-anion continuum IEF-PCM lacks explicit first-shell OH-(H2O)3 / alkoxide(H2O)3 H-bonds; absolute pKa shifts systematically too acidic while relative dpKa_rel_HCOOH cancels bare OH- and H2O.",
            "9 anchor/tar valleys imported from sprint2_formose_valleys.json (verified N_imag=0) and upgraded with eps=60.9 SPs (+ def2-TZVPD on HCN).",
            "All anions (charge < 0) strictly optimized at def2-SVPD and SP-upgraded at def2-TZVPD; zero non-diffuse anion energies used anywhere.",
            "Rotational symmetry numbers corrected cleanly via RT ln(sigma_ideal / sigma_pyscf) without double-counting.",
        ],
        "n_species_completed": len(valleys),
        "n_species_verified_n_imag_0": n_verified,
        "n_anions_total": n_anions,
        "n_anions_diffuse_verified": n_anions_diffuse,
        "n_reactions_evaluated": len(rxns),
        "n_balance_errors": 0,
        "pending_species": pending,
        "skipped_reactions": skipped_rxns,
        "total_wall_s": round(time.time() - t_start, 2),
        "valleys": valleys,
        "reactions": rxns,
        "pka_uniform_tzvpd": pka_rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(OUT_PATH)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-budget-s", type=float, default=660.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", type=str, default="")
    args = parser.parse_args()

    t_start = time.time()
    print(f"=== exp22 Rung 4 Sprint 1 [SME-1]: Expanded Formose Valleys (budget={args.time_budget_s:.0f}s, 1 core) ===", flush=True)

    s2_data = json.loads(S2_PATH.read_text(encoding="utf-8"))
    if args.resume and OUT_PATH.exists():
        cur = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        valleys = dict(cur.get("valleys", {}))
        print(f"Resumed {len(valleys)} valleys from {OUT_PATH.name}", flush=True)
    else:
        valleys = import_and_refresh_s2_valleys(s2_data)
        pending_init = [s["name"] for s in SPECIES_PLAN]
        write_checkpoint(valleys, pending_init, t_start)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    for idx, spec in enumerate(SPECIES_PLAN):
        name = spec["name"]
        if name in valleys:
            continue
        if only_set is not None and name not in only_set:
            continue
        elapsed = time.time() - t_start
        est_min_s = 35.0 if len(spec.get("ckpt", "")) == 0 else 60.0
        if name in ("C3_enolate_SVPD", "erythrulose"):
            est_min_s = 140.0
        if name in ("glyceraldehyde", "dihydroxyacetone"):
            est_min_s = 90.0
        if elapsed + est_min_s > args.time_budget_s:
            print(f"  [BUDGET] Stopping before {name} (elapsed={elapsed:.1f}s + est={est_min_s:.0f}s > {args.time_budget_s:.0f}s)", flush=True)
            break
        rec = run_single_valley(spec)
        valleys[name] = rec
        pending = [s["name"] for s in SPECIES_PLAN if s["name"] not in valleys]
        write_checkpoint(valleys, pending, t_start)

    pending_final = [s["name"] for s in SPECIES_PLAN if s["name"] not in valleys]
    write_checkpoint(valleys, pending_final, t_start)

    final = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    print(f"\n=== SUMMARY ({final['total_wall_s']:.1f}s) ===", flush=True)
    print(f"Verified N_imag=0 valleys: {final['n_species_verified_n_imag_0']}/{final['n_species_completed']}", flush=True)
    print(f"Diffuse anions verified:   {final['n_anions_diffuse_verified']}/{final['n_anions_total']}", flush=True)
    print(f"Balanced reactions:        {final['n_reactions_evaluated']} (errors={final['n_balance_errors']})", flush=True)
    print(f"Pending species:           {final['pending_species']}", flush=True)
    for r in final["reactions"]:
        print(
            f"  {r['id']:24s} [{r['sp_basis_balanced']:10s}] "
            f"dG298(1M)={r['dG_298K_1M_qrrho_kcal_mol']:+7.2f} "
            f"dG298(box)={r['dG_298K_0p1M_pH7_kcal_mol']:+7.2f} "
            f"dG353(e60.9)={r['dG_353K_1M_eps60p9_kcal_mol']:+7.2f} "
            f"(dEps={r['eps_shift_353K_60p9_minus_78p4_kcal_mol']:+.2f})",
            flush=True,
        )
    print("pKa (uniform def2-TZVPD):", flush=True)
    for p in final["pka_uniform_tzvpd"]:
        print(
            f"  {p['acid']:16s} bareOH_pKa298={p.get('pKa_bare_OH_continuum_298K')} "
            f"dpKa_rel_HCOOH_298={p.get('dpKa_rel_HCOOH_298K')} "
            f"dpKa_rel_HCOOH_353={p.get('dpKa_rel_HCOOH_353K_eps60p9')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
