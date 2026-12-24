#!/usr/bin/env python3
"""
Rung 4 Sprint 1 — [SME-1] Minimal Formose Self-Copying Loop (1 -> 2) & Tar Valleys.

100% first-principles PySCF + ASE quantum chemistry from bare nuclear charges and
3D coordinates (symmetry=False, zero empirical force fields, zero biology lookup tables,
zero hardcoded machine paths).

Method:
  - Optimization & exact analytical Hessian:
      DF-B3LYP / def2-SVP + IEF-PCM (eps=78.4, lebedev_order=11, grid_level=3)
    (Two-stage ASE BFGS: grid_level=2 pre-relax from 0.16-0.20 A 3D-scrambled coords,
     followed by grid_level=3 tight polish and exact grid_level=3 analytical Hessian.)
  - Single-point electronic upgrade:
      DF-B3LYP / def2-TZVP + IEF-PCM (eps=78.4, lebedev_order=11, grid_level=3)
  - Thermochemistry:
      Native pyscf.hessian.thermo.harmonic_analysis(mol, hess) using har["freq_au"]
      directly, passed into native pyscf.hessian.thermo.thermo() (RRHO and Grimme
      quasi-RRHO with omega_0=100 cm^-1) at 298.15 K and 353.15 K, 1 atm.
      Raw PySCF rotational symmetry number (sigma_pyscf) is recorded explicitly and
      compared against sigma_ideal without ever double-counting RT ln(sigma).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Strictly single-threaded inside each worker so sibling SMEs share the 4-CPU VM cleanly.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.optimize import BFGS
from pyscf import dft, gto, lib
from pyscf.hessian import thermo

lib.num_threads(1)

# Repository-relative paths (zero hardcoded machine paths)
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rung3_hill_referee import (  # noqa: E402
    HA_PER_BOHR_TO_EV_PER_ANG,
    HA_TO_EV,
    HA_TO_KCAL_MOL,
    R_KCAL_MOL_K,
    R_L_ATM_MOL_K,
    covalent_bond_signature,
    dihedral_deg,
)

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
BOARD_DIR = RESULTS_DIR / "expert_board"
OUTPUT_JSON = RESULTS_DIR / "sprint1_formose_valleys.json"
BOARD_JSON = BOARD_DIR / "sprint1_quantum_chemist.json"

EPS_WATER_298 = 78.4
P_STD_PA = 101325.0
P_STD_ATM = 1.0
BULK_WATER_M = 55.5


# ---------------------------------------------------------------------------
# Internal-coordinate 3D builders (zero lookup tables; basic VSEPR vectors)
# ---------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Zero-length direction vector.")
    return v / n


def _place_atom(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    bond_len: float,
    angle_deg: float,
    dihedral_angle_deg: float,
) -> np.ndarray:
    """Place atom D at distance bond_len from C, angle B-C-D, dihedral A-B-C-D."""
    bc = _unit(c - b)
    ab = _unit(b - a)
    n1 = np.cross(ab, bc)
    if np.linalg.norm(n1) < 1e-8:
        trial = np.array([1.0, 0.0, 0.0]) if abs(bc[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        n1 = np.cross(trial, bc)
    n1 = _unit(n1)
    n2 = np.cross(n1, bc)
    th = math.radians(180.0 - angle_deg)
    ph = math.radians(dihedral_angle_deg)
    d_dir = bc * math.cos(th) + (n2 * math.cos(ph) + n1 * math.sin(ph)) * math.sin(th)
    return c + bond_len * _unit(d_dir)


def _trigonal_h(center: np.ndarray, b1: np.ndarray, b2: np.ndarray, bond_len: float) -> np.ndarray:
    return center + bond_len * _unit(-(_unit(b1 - center) + _unit(b2 - center)))


def _tetrahedral_pair(
    center: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    bond_len: float,
    half_angle_deg: float = 54.735,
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


def _build_from_chain(specs: List[Tuple[str, np.ndarray]]) -> Tuple[List[str], np.ndarray]:
    return [s for s, _ in specs], np.array([p for _, p in specs], dtype=float)


def _make_h2o() -> Tuple[List[str], np.ndarray]:
    ang = math.radians(104.5 / 2.0)
    r = 0.96
    return ["O", "H", "H"], np.array([
        [0.0, 0.0, 0.0],
        [r * math.sin(ang), r * math.cos(ang), 0.0],
        [-r * math.sin(ang), r * math.cos(ang), 0.0],
    ])


def _make_oh_minus() -> Tuple[List[str], np.ndarray]:
    return ["O", "H"], np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]])


def _make_hcn() -> Tuple[List[str], np.ndarray]:
    return ["H", "C", "N"], np.array([[-1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]])


def _make_ch2o() -> Tuple[List[str], np.ndarray]:
    c = np.array([0.0, 0.0, 0.0])
    o = np.array([1.21, 0.0, 0.0])
    a = math.radians(121.5)
    h1 = c + 1.10 * np.array([math.cos(a), math.sin(a), 0.0])
    h2 = c + 1.10 * np.array([math.cos(a), -math.sin(a), 0.0])
    return ["C", "O", "H", "H"], np.array([c, o, h1, h2])


def _make_hcoo_minus() -> Tuple[List[str], np.ndarray]:
    c = np.array([0.0, 0.0, 0.0])
    a = math.radians(129.0 / 2.0)
    o1 = c + 1.26 * np.array([math.cos(a), math.sin(a), 0.0])
    o2 = c + 1.26 * np.array([math.cos(a), -math.sin(a), 0.0])
    h = np.array([-1.11, 0.0, 0.0])
    return ["C", "O", "O", "H"], np.array([c, o1, o2, h])


def _make_hcooh_trans() -> Tuple[List[str], np.ndarray]:
    # IUPAC trans-HCOOH: H(C) and H(O) are trans (H-C-O-H ~ 180 deg; O=C-O-H ~ 0 deg, global min)
    c = np.array([0.0, 0.0, 0.0])
    o1 = np.array([1.21, 0.0, 0.0])  # C=O
    a = math.radians(124.5)
    o2 = c + 1.35 * np.array([math.cos(a), math.sin(a), 0.0])  # C-OH
    hc = _trigonal_h(c, o1, o2, 1.10)
    ho = _place_atom(o1, c, o2, 0.97, 108.0, 0.0)
    return ["C", "O", "O", "H", "H"], np.array([c, o1, o2, hc, ho])


def _make_hn_choh() -> Tuple[List[str], np.ndarray]:
    # Formimidic acid H-N=CH-OH (CH3NO, 6 atoms), E-syn low-energy conformer
    c = np.array([0.0, 0.0, 0.0])
    n = np.array([1.27, 0.0, 0.0])
    a = math.radians(124.0)
    o = c + 1.35 * np.array([math.cos(a), math.sin(a), 0.0])
    hc = _trigonal_h(c, n, o, 1.09)
    hn = _place_atom(o, c, n, 1.02, 110.0, 180.0)
    ho = _place_atom(n, c, o, 0.97, 108.0, 0.0)
    return ["C", "N", "O", "H", "H", "H"], np.array([c, n, o, hc, hn, ho])


def _make_ch3oh() -> Tuple[List[str], np.ndarray]:
    c = np.array([0.0, 0.0, 0.0])
    o = np.array([1.43, 0.0, 0.0])
    # Staggered methyl + hydroxyl
    r_ch = 1.09
    ang = math.radians(109.5)
    # Clean explicit tetrahedral coordinates
    pts_h = []
    for k in range(3):
        ph = math.radians(120.0 * k)
        pts_h.append(c + r_ch * np.array([math.cos(ang), math.sin(ang) * math.cos(ph), math.sin(ang) * math.sin(ph)]))
    ho = _place_atom(pts_h[0], c, o, 0.96, 108.5, 180.0)
    return ["C", "O", "H", "H", "H", "H"], np.array([c, o, pts_h[0], pts_h[1], pts_h[2], ho])


def _make_hconh2() -> Tuple[List[str], np.ndarray]:
    c = np.array([0.0, 0.0, 0.0])
    o = np.array([1.22, 0.0, 0.0])
    a = math.radians(124.5)
    n = c + 1.36 * np.array([math.cos(a), math.sin(a), 0.0])
    hc = _trigonal_h(c, o, n, 1.10)
    hn1 = _place_atom(o, c, n, 1.01, 120.0, 0.0)
    hn2 = _place_atom(o, c, n, 1.01, 120.0, 180.0)
    return ["C", "O", "N", "H", "H", "H"], np.array([c, o, n, hc, hn1, hn2])


def _make_methanediol_monoanion() -> Tuple[List[str], np.ndarray]:
    # CH2(OH)O- (6 atoms, charge=-1)
    c = np.array([0.0, 0.0, 0.0])
    o1 = np.array([1.34, 0.0, 0.0])  # O-
    a = math.radians(114.0)
    o2 = c + 1.48 * np.array([math.cos(a), math.sin(a), 0.0])  # OH
    h1, h2 = _tetrahedral_pair(c, o1, o2, 1.11, 53.5)
    ho = _place_atom(o1, c, o2, 0.97, 104.0, 180.0)
    return ["C", "O", "O", "H", "H", "H"], np.array([c, o1, o2, h1, h2, ho])


def _make_methanediol() -> Tuple[List[str], np.ndarray]:
    # CH2(OH)2 (7 atoms), gauche-gauche C2 conformer
    c = np.array([0.0, 0.0, 0.0])
    o1 = np.array([1.41, 0.0, 0.0])
    a = math.radians(111.0)
    o2 = c + 1.41 * np.array([math.cos(a), math.sin(a), 0.0])
    h1, h2 = _tetrahedral_pair(c, o1, o2, 1.09, 54.5)
    ho1 = _place_atom(o2, c, o1, 0.96, 108.0, 65.0)
    ho2 = _place_atom(o1, c, o2, 0.96, 108.0, 65.0)
    return ["C", "O", "O", "H", "H", "H", "H"], np.array([c, o1, o2, h1, h2, ho1, ho2])


def _make_hoch2cn() -> Tuple[List[str], np.ndarray]:
    # HO-CH2-C#N (7 atoms)
    c1 = np.array([0.0, 0.0, 0.0])   # CH2
    c2 = np.array([1.47, 0.0, 0.0])  # C(N)
    n = np.array([2.63, 0.0, 0.0])   # N
    a = math.radians(111.0)
    o = c1 + 1.42 * np.array([math.cos(a), math.sin(a), 0.0])
    h1, h2 = _tetrahedral_pair(c1, c2, o, 1.09, 54.5)
    ho = _place_atom(c2, c1, o, 0.96, 108.5, 180.0)
    return ["C", "C", "N", "O", "H", "H", "H"], np.array([c1, c2, n, o, h1, h2, ho])


def _make_glycolaldehyde_enolate() -> Tuple[List[str], np.ndarray]:
    # Z-enediolate [O(-)-CH=CH-OH] (C2H3O2-, 7 atoms, charge=-1)
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([1.37, 0.0, 0.0])
    a = math.radians(125.0)
    o1 = c1 + 1.28 * np.array([math.cos(a), math.sin(a), 0.0])
    o2 = _place_atom(o1, c1, c2, 1.38, 122.0, 0.0)
    h1 = _trigonal_h(c1, c2, o1, 1.10)
    h2 = _trigonal_h(c2, c1, o2, 1.09)
    ho2 = _place_atom(c1, c2, o2, 0.99, 103.0, 0.0)  # intramolecular H-bond to O1-
    return ["C", "C", "O", "O", "H", "H", "H"], np.array([c1, c2, o1, o2, h1, h2, ho2])


def _make_glycolaldehyde() -> Tuple[List[str], np.ndarray]:
    # HOCH2-CHO (C2H4O2, 8 atoms), syn H-bonded global minimum
    c1 = np.array([0.0, 0.0, 0.0])  # CHO
    c2 = np.array([1.51, 0.0, 0.0]) # CH2
    a = math.radians(122.0)
    o1 = c1 + 1.21 * np.array([math.cos(a), math.sin(a), 0.0])
    o2 = _place_atom(o1, c1, c2, 1.41, 111.0, 0.0)
    h1 = _trigonal_h(c1, c2, o1, 1.10)
    h2a, h2b = _tetrahedral_pair(c2, c1, o2, 1.10, 54.0)
    ho2 = _place_atom(c1, c2, o2, 0.97, 106.5, 0.0)
    return ["C", "C", "O", "O", "H", "H", "H", "H"], np.array([c1, c2, o1, o2, h1, h2a, h2b, ho2])


def _make_ethenediol_z() -> Tuple[List[str], np.ndarray]:
    # cis-HO-CH=CH-OH (C2H4O2, 8 atoms)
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


def _make_ethenediol_e() -> Tuple[List[str], np.ndarray]:
    # trans-HO-CH=CH-OH (C2H4O2, 8 atoms), C2h-like anti OH
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([1.34, 0.0, 0.0])
    a = math.radians(122.0)
    o1 = c1 + 1.36 * np.array([math.cos(a), math.sin(a), 0.0])
    o2 = _place_atom(o1, c1, c2, 1.36, 122.0, 180.0)
    h1 = _trigonal_h(c1, c2, o1, 1.09)
    h2 = _trigonal_h(c2, c1, o2, 1.09)
    ho1 = _place_atom(c2, c1, o1, 0.96, 108.5, 0.0)
    ho2 = _place_atom(c1, c2, o2, 0.96, 108.5, 0.0)
    return ["C", "C", "O", "O", "H", "H", "H", "H"], np.array([c1, c2, o1, o2, h1, h2, ho1, ho2])


def _make_methylglyoxal() -> Tuple[List[str], np.ndarray]:
    # CH3-CO-CHO (C3H4O2, 9 atoms), s-trans dicarbonyl
    c1 = np.array([0.0, 0.0, 0.0])  # CHO
    c2 = np.array([1.52, 0.0, 0.0]) # CO
    a = math.radians(121.0)
    o1 = c1 + 1.21 * np.array([math.cos(a), math.sin(a), 0.0])
    o2 = _place_atom(o1, c1, c2, 1.21, 118.0, 180.0)
    c3 = _place_atom(o1, c1, c2, 1.50, 118.0, 0.0)
    h1 = _trigonal_h(c1, c2, o1, 1.10)
    h3a = _place_atom(o2, c2, c3, 1.09, 109.5, 0.0)
    h3b = _place_atom(o2, c2, c3, 1.09, 109.5, 120.0)
    h3c = _place_atom(o2, c2, c3, 1.09, 109.5, 240.0)
    return ["C", "C", "C", "O", "O", "H", "H", "H", "H"], np.array([c1, c2, c3, o1, o2, h1, h3a, h3b, h3c])


def _make_glyceraldehyde_alkoxide() -> Tuple[List[str], np.ndarray]:
    # O=CH-CH(OH)-CH2-O- (C3H5O3-, 11 atoms, charge=-1)
    c1 = np.array([0.0, 0.0, 0.0])  # CHO
    c2 = np.array([1.52, 0.0, 0.0]) # CH(OH)
    a = math.radians(122.0)
    o1 = c1 + 1.22 * np.array([math.cos(a), math.sin(a), 0.0])
    c3 = _place_atom(o1, c1, c2, 1.54, 111.0, 165.0)
    o2 = _place_atom(o1, c1, c2, 1.41, 109.5, 45.0)
    o3 = _place_atom(c1, c2, c3, 1.35, 112.0, 180.0)  # C3-O- away from C2-OH
    h1 = _trigonal_h(c1, c2, o1, 1.10)
    # H on C2 opposite o2/c3/c1
    u = _unit(c1 - c2) + _unit(c3 - c2) + _unit(o2 - c2)
    h2 = c2 + 1.10 * _unit(-u)
    h3a, h3b = _tetrahedral_pair(c3, c2, o3, 1.11, 53.5)
    ho2 = _place_atom(c1, c2, o2, 0.97, 106.5, -20.0)
    return (
        ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H"],
        np.array([c1, c2, c3, o1, o2, o3, h1, h2, h3a, h3b, ho2]),
    )


def _make_glyceraldehyde() -> Tuple[List[str], np.ndarray]:
    # HOCH2-CH(OH)-CHO (C3H6O3, 12 atoms)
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
    return (
        ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"],
        np.array([c1, c2, c3, o1, o2, o3, h1, h2, h3a, h3b, ho2, ho3]),
    )


def _make_dihydroxyacetone() -> Tuple[List[str], np.ndarray]:
    # HOCH2-CO-CH2OH (C3H6O3, 12 atoms)
    c2 = np.array([0.0, 0.0, 0.0])  # CO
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
    return (
        ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"],
        np.array([c1, c2, c3, o1, o2, o3, h1a, h1b, h3a, h3b, ho1, ho3]),
    )


def _make_c3_enetriol() -> Tuple[List[str], np.ndarray]:
    # HOCH2-C(OH)=CHOH (C3H6O3, 12 atoms), Z-enediol core
    c1 = np.array([0.0, 0.0, 0.0])  # =CHOH
    c2 = np.array([1.34, 0.0, 0.0]) # =C(OH)-
    a = math.radians(122.0)
    o1 = c1 + 1.36 * np.array([math.cos(a), math.sin(a), 0.0])
    o2 = _place_atom(o1, c1, c2, 1.36, 121.0, 0.0)
    c3 = _place_atom(o1, c1, c2, 1.50, 121.0, 180.0)
    o3 = _place_atom(c1, c2, c3, 1.42, 111.0, -60.0)
    h1 = _trigonal_h(c1, c2, o1, 1.09)
    h3a, h3b = _tetrahedral_pair(c3, c2, o3, 1.09, 54.0)
    ho1 = _place_atom(c2, c1, o1, 0.97, 108.0, 180.0)
    ho2 = _place_atom(c1, c2, o2, 0.97, 107.0, 0.0)
    ho3 = _place_atom(c2, c3, o3, 0.97, 108.0, 180.0)
    return (
        ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"],
        np.array([c1, c2, c3, o1, o2, o3, h1, h3a, h3b, ho1, ho2, ho3]),
    )


def _make_erythrose_c3_alkoxide() -> Tuple[List[str], np.ndarray]:
    # O=CH(1)-CH(OH)(2)-CH(O-)(3)-CH2OH(4) (C4H7O4-, 15 atoms, charge=-1)
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([1.52, 0.0, 0.0])
    a = math.radians(122.0)
    o1 = c1 + 1.22 * np.array([math.cos(a), math.sin(a), 0.0])
    c3 = _place_atom(o1, c1, c2, 1.54, 111.0, 175.0)
    o2 = _place_atom(o1, c1, c2, 1.42, 110.0, 55.0)
    c4 = _place_atom(c1, c2, c3, 1.53, 111.0, 175.0)
    o3 = _place_atom(c1, c2, c3, 1.36, 112.0, -60.0)  # O-
    o4 = _place_atom(c2, c3, c4, 1.42, 111.0, 175.0)
    h1 = _trigonal_h(c1, c2, o1, 1.10)
    h2 = c2 + 1.10 * _unit(-(_unit(c1 - c2) + _unit(c3 - c2) + _unit(o2 - c2)))
    h3 = c3 + 1.11 * _unit(-(_unit(c2 - c3) + _unit(c4 - c3) + _unit(o3 - c3)))
    h4a, h4b = _tetrahedral_pair(c4, c3, o4, 1.09, 54.0)
    ho2 = _place_atom(c1, c2, o2, 0.97, 106.0, 180.0)
    ho4 = _place_atom(c3, c4, o4, 0.97, 106.0, 180.0)
    return (
        ["C", "C", "C", "C", "O", "O", "O", "O", "H", "H", "H", "H", "H", "H", "H"],
        np.array([c1, c2, c3, c4, o1, o2, o3, o4, h1, h2, h3, h4a, h4b, ho2, ho4]),
    )


def _make_erythrulose() -> Tuple[List[str], np.ndarray]:
    # HOCH2(1)-CO(2)-CH(OH)(3)-CH2OH(4) (C4H8O4, 16 atoms)
    c2 = np.array([0.0, 0.0, 0.0])
    o2 = np.array([1.22, 0.0, 0.0])
    a = math.radians(121.0)
    c1 = c2 + 1.52 * np.array([math.cos(a), math.sin(a), 0.0])
    c3 = c2 + 1.52 * np.array([math.cos(a), -math.sin(a), 0.0])
    o1 = _place_atom(o2, c2, c1, 1.42, 111.0, 0.0)
    o3 = _place_atom(o2, c2, c3, 1.42, 110.0, 15.0)
    c4 = _place_atom(o2, c2, c3, 1.53, 111.0, 135.0)
    o4 = _place_atom(c2, c3, c4, 1.42, 111.0, -65.0)
    h1a, h1b = _tetrahedral_pair(c1, c2, o1, 1.09, 54.0)
    h3 = c3 + 1.10 * _unit(-(_unit(c2 - c3) + _unit(c4 - c3) + _unit(o3 - c3)))
    h4a, h4b = _tetrahedral_pair(c4, c3, o4, 1.09, 54.0)
    ho1 = _place_atom(c2, c1, o1, 0.97, 107.0, 0.0)
    ho3 = _place_atom(c2, c3, o3, 0.97, 107.0, 0.0)
    ho4 = _place_atom(c3, c4, o4, 0.97, 107.0, -60.0)
    return (
        ["C", "C", "C", "C", "O", "O", "O", "O", "H", "H", "H", "H", "H", "H", "H", "H"],
        np.array([c1, c2, c3, c4, o1, o2, o3, o4, h1a, h1b, h3, h4a, h4b, ho1, ho3, ho4]),
    )


def _make_erythrose() -> Tuple[List[str], np.ndarray]:
    # HOCH2(4)-CH(OH)(3)-CH(OH)(2)-CHO(1) (C4H8O4, 16 atoms)
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([1.51, 0.0, 0.0])
    a = math.radians(122.0)
    o1 = c1 + 1.21 * np.array([math.cos(a), math.sin(a), 0.0])
    c3 = _place_atom(o1, c1, c2, 1.53, 111.0, 150.0)
    o2 = _place_atom(o1, c1, c2, 1.42, 110.0, 30.0)
    c4 = _place_atom(c1, c2, c3, 1.53, 111.0, 175.0)
    o3 = _place_atom(c1, c2, c3, 1.42, 110.0, -65.0)
    o4 = _place_atom(c2, c3, c4, 1.42, 111.0, 65.0)
    h1 = _trigonal_h(c1, c2, o1, 1.10)
    h2 = c2 + 1.10 * _unit(-(_unit(c1 - c2) + _unit(c3 - c2) + _unit(o2 - c2)))
    h3 = c3 + 1.10 * _unit(-(_unit(c2 - c3) + _unit(c4 - c3) + _unit(o3 - c3)))
    h4a, h4b = _tetrahedral_pair(c4, c3, o4, 1.09, 54.0)
    ho2 = _place_atom(c1, c2, o2, 0.97, 107.0, 0.0)
    ho3 = _place_atom(c2, c3, o3, 0.97, 107.0, 180.0)
    ho4 = _place_atom(c3, c4, o4, 0.97, 107.0, 60.0)
    return (
        ["C", "C", "C", "C", "O", "O", "O", "O", "H", "H", "H", "H", "H", "H", "H", "H"],
        np.array([c1, c2, c3, c4, o1, o2, o3, o4, h1, h2, h3, h4a, h4b, ho2, ho3, ho4]),
    )


def perturb_coords_3d(
    symbols: Sequence[str],
    coords: np.ndarray,
    seed: int,
    min_amp_A: float = 0.16,
    max_amp_A: float = 0.21,
) -> Tuple[np.ndarray, float, float]:
    """Apply deterministic random 3D displacement (>=0.15 A/atom) breaking symmetry."""
    rng = np.random.default_rng(seed)
    n = len(symbols)
    for _ in range(200):
        dirs = rng.normal(size=(n, 3))
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        amps = rng.uniform(min_amp_A, max_amp_A, size=(n, 1))
        disp = (dirs / norms) * amps
        cand = coords + disp
        ok = True
        for i in range(n):
            ri = float(covalent_radii[atomic_numbers[symbols[i]]])
            for j in range(i + 1, n):
                rj = float(covalent_radii[atomic_numbers[symbols[j]]])
                d = float(np.linalg.norm(cand[i] - cand[j]))
                if d < 0.78 * (ri + rj):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            mags = np.linalg.norm(disp, axis=1)
            return cand, float(np.min(mags)), float(np.max(mags))
    # Fallback gentler amplitude if tightly packed
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    disp = dirs * 0.155
    mags = np.linalg.norm(disp, axis=1)
    return coords + disp, float(np.min(mags)), float(np.max(mags))


# Ordered priority queue: Tier 1 (anchor + food + tar + HCN + C2), Tier 2 (C3), Tier 3 (C4)
SPECIES_SPECS: List[Dict[str, Any]] = [
    {"name": "OH_minus", "group": "anion_catalyst", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_oh_minus, "seed": 401},
    {"name": "H2O", "group": "anchor_food", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_h2o, "seed": 402},
    {"name": "HCN", "group": "tar_hcn", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hcn, "seed": 403},
    {"name": "CH2O", "group": "anchor_food", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_ch2o, "seed": 404},
    {"name": "HCOO_minus", "group": "tar_cannizzaro", "charge": -1, "spin": 0, "sigma_ideal": 2, "builder": _make_hcoo_minus, "seed": 405},
    {"name": "HCOOH", "group": "tar_cannizzaro", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hcooh_trans, "seed": 406},
    {"name": "HN_CHOH", "group": "tar_hcn", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hn_choh, "seed": 407},
    {"name": "CH3OH", "group": "tar_cannizzaro", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_ch3oh, "seed": 408},
    {"name": "HCONH2", "group": "tar_hcn", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hconh2, "seed": 409},
    {"name": "methanediol_monoanion", "group": "anion_catalyst", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_methanediol_monoanion, "seed": 410},
    {"name": "CH2(OH)2", "group": "anchor_food", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_methanediol, "seed": 411},
    {"name": "HOCH2CN", "group": "tar_strecker", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hoch2cn, "seed": 412},
    {"name": "glycolaldehyde_enolate", "group": "anion_catalyst", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_glycolaldehyde_enolate, "seed": 413},
    {"name": "glycolaldehyde", "group": "formose_C2", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_glycolaldehyde, "seed": 414},
    {"name": "ethenediol_Z", "group": "formose_C2", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_ethenediol_z, "seed": 415},
    {"name": "ethenediol_E", "group": "formose_C2", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_ethenediol_e, "seed": 416},
    {"name": "methylglyoxal", "group": "tar_dehydration", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_methylglyoxal, "seed": 417},
    {"name": "glyceraldehyde_alkoxide", "group": "anion_adduct", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_glyceraldehyde_alkoxide, "seed": 418},
    {"name": "glyceraldehyde", "group": "formose_C3", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_glyceraldehyde, "seed": 419},
    {"name": "dihydroxyacetone", "group": "formose_C3", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_dihydroxyacetone, "seed": 420},
    {"name": "c3_enetriol", "group": "formose_C3", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_c3_enetriol, "seed": 421},
    {"name": "erythrose_C3_alkoxide", "group": "anion_adduct", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_erythrose_c3_alkoxide, "seed": 422},
    {"name": "erythrulose", "group": "formose_C4", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_erythrulose, "seed": 423},
    {"name": "erythrose", "group": "formose_C4", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_erythrose, "seed": 424},
]

# Balanced reactions: {name: {category, stoich: {species: nu}}}
REACTIONS: List[Dict[str, Any]] = [
    {"id": "R_hydr_CH2O", "category": "food_mask", "label": "CH2O + H2O -> CH2(OH)2", "stoich": {"CH2O": -1, "H2O": -1, "CH2(OH)2": 1}},
    {"id": "R_deprot_CH2(OH)2", "category": "alkaline_activation", "label": "CH2(OH)2 + OH- -> CH2(OH)O- + H2O", "stoich": {"CH2(OH)2": -1, "OH_minus": -1, "methanediol_monoanion": 1, "H2O": 1}},
    {"id": "F_net_C2_plus_2CH2O", "category": "formose_cycle", "label": "glycolaldehyde + 2 CH2O -> 2 glycolaldehyde", "stoich": {"glycolaldehyde": 1, "CH2O": -2}},
    {"id": "F_net_hydrated_CH2(OH)2", "category": "formose_cycle", "label": "glycolaldehyde + 2 CH2(OH)2 -> 2 glycolaldehyde + 2 H2O", "stoich": {"glycolaldehyde": 1, "CH2(OH)2": -2, "H2O": 2}},
    {"id": "R_enol_C2_Z", "category": "formose_cycle", "label": "glycolaldehyde -> ethenediol_Z", "stoich": {"glycolaldehyde": -1, "ethenediol_Z": 1}},
    {"id": "R_enol_C2_E", "category": "formose_cycle", "label": "glycolaldehyde -> ethenediol_E", "stoich": {"glycolaldehyde": -1, "ethenediol_E": 1}},
    {"id": "R_deprot_C2", "category": "alkaline_activation", "label": "glycolaldehyde + OH- -> C2H3O2- + H2O", "stoich": {"glycolaldehyde": -1, "OH_minus": -1, "glycolaldehyde_enolate": 1, "H2O": 1}},
    {"id": "R_aldol_C2_CH2O", "category": "formose_cycle", "label": "glycolaldehyde + CH2O -> glyceraldehyde", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "glyceraldehyde": 1}},
    {"id": "R_isom_C3_gly_dha", "category": "formose_cycle", "label": "glyceraldehyde -> dihydroxyacetone", "stoich": {"glyceraldehyde": -1, "dihydroxyacetone": 1}},
    {"id": "R_enol_C3", "category": "formose_cycle", "label": "glyceraldehyde -> c3_enetriol", "stoich": {"glyceraldehyde": -1, "c3_enetriol": 1}},
    {"id": "R_aldol_C3_erythrulose", "category": "formose_cycle", "label": "dihydroxyacetone + CH2O -> erythrulose", "stoich": {"dihydroxyacetone": -1, "CH2O": -1, "erythrulose": 1}},
    {"id": "R_aldol_C3_erythrose", "category": "formose_cycle", "label": "glyceraldehyde + CH2O -> erythrose", "stoich": {"glyceraldehyde": -1, "CH2O": -1, "erythrose": 1}},
    {"id": "R_retro_aldol_erythrose", "category": "formose_cycle", "label": "erythrose -> 2 glycolaldehyde", "stoich": {"erythrose": -1, "glycolaldehyde": 2}},
    {"id": "R_retro_aldol_erythrulose", "category": "formose_cycle", "label": "erythrulose -> 2 glycolaldehyde", "stoich": {"erythrulose": -1, "glycolaldehyde": 2}},
    {"id": "R_aldol_anion_C2m_CH2O", "category": "formose_anion", "label": "C2H3O2- + CH2O -> C3H5O3-", "stoich": {"glycolaldehyde_enolate": -1, "CH2O": -1, "glyceraldehyde_alkoxide": 1}},
    {"id": "R_retro_aldol_anion_C4m", "category": "formose_anion", "label": "C4H7O4- -> C2H3O2- + glycolaldehyde", "stoich": {"erythrose_C3_alkoxide": -1, "glycolaldehyde_enolate": 1, "glycolaldehyde": 1}},
    {"id": "R_cannizzaro_neutral", "category": "tar_cannizzaro", "label": "2 CH2O + H2O -> HCOOH + CH3OH", "stoich": {"CH2O": -2, "H2O": -1, "HCOOH": 1, "CH3OH": 1}},
    {"id": "R_cannizzaro_alkaline", "category": "tar_cannizzaro", "label": "2 CH2O + OH- -> HCOO- + CH3OH", "stoich": {"CH2O": -2, "OH_minus": -1, "HCOO_minus": 1, "CH3OH": 1}},
    {"id": "R_cannizzaro_from_monoanion", "category": "tar_cannizzaro", "label": "CH2O + CH2(OH)O- -> HCOO- + CH3OH", "stoich": {"CH2O": -1, "methanediol_monoanion": -1, "HCOO_minus": 1, "CH3OH": 1}},
    {"id": "R_formic_deprot", "category": "tar_cannizzaro", "label": "HCOOH + OH- -> HCOO- + H2O", "stoich": {"HCOOH": -1, "OH_minus": -1, "HCOO_minus": 1, "H2O": 1}},
    {"id": "R_hcn_hydrolysis_step1", "category": "tar_hcn", "label": "HCN + H2O -> HN=CHOH", "stoich": {"HCN": -1, "H2O": -1, "HN_CHOH": 1}},
    {"id": "R_hcn_hydrolysis_step2", "category": "tar_hcn", "label": "HN=CHOH -> HCONH2", "stoich": {"HN_CHOH": -1, "HCONH2": 1}},
    {"id": "R_hcn_hydrolysis_net", "category": "tar_hcn", "label": "HCN + H2O -> HCONH2", "stoich": {"HCN": -1, "H2O": -1, "HCONH2": 1}},
    {"id": "R_strecker_cyanohydrin", "category": "tar_strecker", "label": "CH2O + HCN -> HOCH2CN", "stoich": {"CH2O": -1, "HCN": -1, "HOCH2CN": 1}},
    {"id": "R_dehydr_gly_methylglyoxal", "category": "tar_dehydration", "label": "glyceraldehyde -> methylglyoxal + H2O", "stoich": {"glyceraldehyde": -1, "methylglyoxal": 1, "H2O": 1}},
    {"id": "R_dehydr_dha_methylglyoxal", "category": "tar_dehydration", "label": "dihydroxyacetone -> methylglyoxal + H2O", "stoich": {"dihydroxyacetone": -1, "methylglyoxal": 1, "H2O": 1}},
]


# ---------------------------------------------------------------------------
# PySCF DF-B3LYP + IEF-PCM Calculator & Native Thermo Wrappers
# ---------------------------------------------------------------------------
def build_df_pcm_mf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = "def2-SVP",
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_WATER_298,
    lebedev_order: int = 11,
    grid_level: int = 3,
    conv_tol: float = 1e-9,
    max_cycle: int = 150,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[gto.Mole, Any]:
    mol = gto.Mole()
    mol.atom = [(str(s), tuple(float(x) for x in xyz)) for s, xyz in zip(symbols, coords_ang)]
    mol.unit = "Angstrom"
    mol.basis = basis
    mol.charge = int(charge)
    mol.spin = int(spin)
    mol.symmetry = False  # Constitutional requirement
    mol.verbose = 0
    mol.build()

    mf = (dft.RKS(mol) if spin == 0 else dft.UKS(mol)).density_fit()
    mf.xc = "B3LYP"
    mf.grids.level = int(grid_level)
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = int(max_cycle)
    mf.verbose = 0

    mf = mf.PCM()
    mf.with_solvent.method = "IEF-PCM"
    mf.with_solvent.eps = float(eps)
    mf.with_solvent.lebedev_order = int(lebedev_order)
    mf.with_solvent.verbose = 0

    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()

    if not mf.converged:
        mf.level_shift = 0.25
        mf.damp = 0.35
        mf.max_cycle = max(max_cycle, 220)
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"SCF failed to converge ({basis}, q={charge}, spin={spin}, g={grid_level})")
    return mol, mf


class DFPCMCalculator:
    """Minimal ASE Calculator wrapping DF-B3LYP + IEF-PCM with dm0 caching."""

    def __init__(self, basis: str, charge: int, spin: int, eps: float, lebedev_order: int, grid_level: int, conv_tol: float):
        self.basis = basis
        self.charge = charge
        self.spin = spin
        self.eps = eps
        self.lebedev_order = lebedev_order
        self.grid_level = grid_level
        self.conv_tol = conv_tol
        self.last_dm: Optional[np.ndarray] = None
        self.last_coords: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.last_mol: Optional[gto.Mole] = None
        self.results: Dict[str, Any] = {}

    def attach(self, atoms: Atoms) -> None:
        from ase.calculators.calculator import Calculator, all_changes

        parent = self

        class _ASEWrap(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                syms = self.atoms.get_chemical_symbols()
                pos = self.atoms.get_positions().copy()
                dm0 = None
                if (
                    parent.last_dm is not None
                    and parent.last_coords is not None
                    and parent.last_coords.shape == pos.shape
                    and float(np.max(np.linalg.norm(pos - parent.last_coords, axis=1))) < 0.35
                ):
                    dm0 = parent.last_dm
                mol, mf = build_df_pcm_mf(
                    syms, pos, basis=parent.basis, charge=parent.charge, spin=parent.spin,
                    eps=parent.eps, lebedev_order=parent.lebedev_order,
                    grid_level=parent.grid_level, conv_tol=parent.conv_tol, dm0=dm0,
                )
                gobj = mf.nuc_grad_method()
                if hasattr(gobj, "grid_response"):
                    gobj.grid_response = True
                grad = np.asarray(gobj.kernel(), dtype=float)
                parent.last_dm = mf.make_rdm1()
                parent.last_coords = pos
                parent.last_mf = mf
                parent.last_mol = mol
                self.results["energy"] = float(mf.e_tot) * HA_TO_EV
                self.results["forces"] = -grad * HA_PER_BOHR_TO_EV_PER_ANG

        atoms.calc = _ASEWrap()


def extract_native_thermo(
    mf: Any,
    freq_au: np.ndarray,
    e_elec_ha: float,
    T_K: float,
    sigma_ideal: int,
    qrrho: bool,
) -> Dict[str, Any]:
    """Call native pyscf.hessian.thermo.thermo() directly on har['freq_au']."""
    th = thermo.thermo(
        mf, freq_au, float(T_K), P_STD_PA,
        qrrho=bool(qrrho), qrrho_enthalpy=False, qrrho_freq0=100.0,
    )
    sigma_pyscf = int(th["sym_number"][0])
    e0_ha = float(th["E0"][0])
    zpe_ha = float(th["ZPE"][0])
    h_tot_ha = float(th["H_tot"][0])
    g_1atm_raw_ha = float(th["G_tot"][0])
    s_tot_eh_k = float(th["S_tot"][0])
    s_rot_eh_k = float(th["S_rot"][0])
    g_corr_1atm_raw_ha = g_1atm_raw_ha - e0_ha

    # Standard-state conversion: 1 atm ideal gas -> 1 M solution
    dG_1atm_to_1M_kcal = R_KCAL_MOL_K * float(T_K) * math.log((R_L_ATM_MOL_K * float(T_K)) / P_STD_ATM)
    dG_1atm_to_1M_ha = dG_1atm_to_1M_kcal / HA_TO_KCAL_MOL

    # Symmetry-number discrepancy adjustment (ONLY applied separately, never double-counted!)
    delta_sigma_kcal = R_KCAL_MOL_K * float(T_K) * math.log(float(sigma_ideal) / float(max(sigma_pyscf, 1)))
    delta_sigma_ha = delta_sigma_kcal / HA_TO_KCAL_MOL

    return {
        "T_K": float(T_K),
        "P_atm": P_STD_ATM,
        "qrrho": bool(qrrho),
        "sigma_pyscf": sigma_pyscf,
        "sigma_ideal": int(sigma_ideal),
        "sigma_mismatch": bool(sigma_pyscf != int(sigma_ideal)),
        "sigma_corr_to_ideal_kcal_mol": round(delta_sigma_kcal, 6),
        "ZPE_kcal_mol": round(zpe_ha * HA_TO_KCAL_MOL, 6),
        "S_tot_cal_mol_K": round(s_tot_eh_k * HA_TO_KCAL_MOL * 1000.0, 4),
        "S_rot_cal_mol_K": round(s_rot_eh_k * HA_TO_KCAL_MOL * 1000.0, 4),
        "G_corr_1atm_raw_ha": g_corr_1atm_raw_ha,
        "G_corr_1atm_raw_kcal_mol": round(g_corr_1atm_raw_ha * HA_TO_KCAL_MOL, 6),
        "std_1atm_to_1M_kcal_mol": round(dG_1atm_to_1M_kcal, 6),
        "H_1atm_raw_ha": h_tot_ha,
        "G_1atm_raw_ha": g_1atm_raw_ha,
        "G_1M_raw_ha": g_1atm_raw_ha + dG_1atm_to_1M_ha,
        "G_1M_sigma_ideal_ha": g_1atm_raw_ha + dG_1atm_to_1M_ha + delta_sigma_ha,
        "G_tzvp_1M_raw_ha": float(e_elec_ha) + g_corr_1atm_raw_ha + dG_1atm_to_1M_ha,
        "G_tzvp_1M_sigma_ideal_ha": float(e_elec_ha) + g_corr_1atm_raw_ha + dG_1atm_to_1M_ha + delta_sigma_ha,
    }


def optimize_and_verify_species(spec: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    name = spec["name"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    sigma_ideal = int(spec["sigma_ideal"])
    symbols, ideal_coords = spec["builder"]()
    start_coords, min_disp, max_disp = perturb_coords_3d(symbols, ideal_coords, seed=int(spec["seed"]))

    # Stage 1: fast grid_level=2 pre-relaxation from scrambled 3D coordinates
    atoms = Atoms(symbols=list(symbols), positions=start_coords.copy())
    c1 = DFPCMCalculator("def2-SVP", charge, spin, EPS_WATER_298, lebedev_order=11, grid_level=2, conv_tol=1e-8)
    c1.attach(atoms)
    opt1 = BFGS(atoms, logfile=None, maxstep=0.18)
    conv1 = bool(opt1.run(fmax=0.04, steps=60))
    n_steps_1 = int(opt1.nsteps)
    coords_s1 = atoms.get_positions().copy()

    # Stage 2: strict grid_level=3, lebedev_order=11 polish + analytical Hessian
    cur_coords = coords_s1
    n_steps_2 = 0
    conv2 = False
    n_retries = 0
    mol = None
    mf = None
    har = None
    n_imag = -1
    freqs_real_cm1: List[float] = []
    freqs_imag_cm1: List[float] = []
    max_f_ev = 999.0

    for attempt in range(2):
        atoms2 = Atoms(symbols=list(symbols), positions=cur_coords.copy())
        c2 = DFPCMCalculator("def2-SVP", charge, spin, EPS_WATER_298, lebedev_order=11, grid_level=3, conv_tol=1e-9)
        c2.last_dm = c1.last_dm if attempt == 0 else None
        c2.last_coords = coords_s1 if attempt == 0 else None
        c2.attach(atoms2)
        fmax_use = 0.005 if attempt == 0 else 0.0025
        opt2 = BFGS(atoms2, logfile=None, maxstep=0.12)
        conv2 = bool(opt2.run(fmax=fmax_use, steps=45))
        n_steps_2 += int(opt2.nsteps)
        cur_coords = atoms2.get_positions().copy()
        forces_ev = atoms2.get_forces()
        max_f_ev = float(np.max(np.linalg.norm(forces_ev, axis=1)))
        mol = c2.last_mol
        mf = c2.last_mf

        # Exact analytical Hessian at DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb=11, grid=3)
        t_h = time.time()
        hobj = mf.Hessian()
        hobj.verbose = 0
        hess = hobj.kernel()
        t_hess = time.time() - t_h

        har = thermo.harmonic_analysis(mol, hess)
        # Inspect complex frequency array directly from PySCF harmonic_analysis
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
        n_imag_strict = sum(1 for fi in freqs_imag_cm1 if fi < -1.0)
        if n_imag == 0:
            break
        if attempt == 0:
            n_retries += 1
            # Nudge gently off lowest imaginary mode and re-optimize
            nm = np.asarray(har["norm_mode"])
            mode0 = np.real(nm[0]).reshape(len(symbols), 3)
            md = float(np.max(np.linalg.norm(mode0, axis=1)))
            cur_coords = cur_coords + mode0 * (0.09 / max(md, 1e-8))
            c1.last_dm = None

    e_svp_ha = float(mf.e_tot)
    dip_svp = float(np.linalg.norm(mf.dip_moment(verbose=0)))

    # DF-B3LYP/def2-TZVP + IEF-PCM single-point upgrade
    t_sp = time.time()
    _, mf_tzvp = build_df_pcm_mf(
        symbols, cur_coords, basis="def2-TZVP", charge=charge, spin=spin,
        eps=EPS_WATER_298, lebedev_order=11, grid_level=3, conv_tol=1e-9,
    )
    e_tzvp_ha = float(mf_tzvp.e_tot)
    dip_tzvp = float(np.linalg.norm(mf_tzvp.dip_moment(verbose=0)))
    t_sp_s = time.time() - t_sp

    # Native PySCF thermochemistry using har["freq_au"] directly
    freq_au = har["freq_au"]
    th_298_rrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, 298.15, sigma_ideal, qrrho=False)
    th_298_qrrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, 298.15, sigma_ideal, qrrho=True)
    th_353_rrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, 353.15, sigma_ideal, qrrho=False)
    th_353_qrrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, 353.15, sigma_ideal, qrrho=True)

    # Check bond graph preservation (initial ideal vs relaxed)
    bonds_init = covalent_bond_signature(symbols, ideal_coords)
    bonds_final = covalent_bond_signature(symbols, cur_coords)

    # Record notable stereochemistry / H-bond diagnostic
    dihedral_info: Dict[str, float] = {}
    if name == "HCOOH":
        dihedral_info["O1_C_O2_HO_deg"] = round(dihedral_deg(cur_coords, 1, 0, 2, 4), 2)
        dihedral_info["HC_C_O2_HO_deg"] = round(dihedral_deg(cur_coords, 3, 0, 2, 4), 2)
    elif name in ("ethenediol_Z", "ethenediol_E", "glycolaldehyde_enolate"):
        dihedral_info["O1_C1_C2_O2_deg"] = round(dihedral_deg(cur_coords, 2, 0, 1, 3), 2)
    elif name == "glycolaldehyde":
        dihedral_info["O1_C1_C2_O2_deg"] = round(dihedral_deg(cur_coords, 2, 0, 1, 3), 2)

    xyz_lines = [str(len(symbols)), f"{name} q={charge} E_SVP={e_svp_ha:.8f} E_TZVP={e_tzvp_ha:.8f} N_imag={n_imag}"]
    for s, row in zip(symbols, cur_coords):
        xyz_lines.append(f"{s:2s} {row[0]:12.7f} {row[1]:12.7f} {row[2]:12.7f}")

    return {
        "name": name,
        "group": spec["group"],
        "formula_counts": dict(sorted(Counter(symbols).items())),
        "n_atoms": len(symbols),
        "n_electrons": int(sum(atomic_numbers[s] for s in symbols) - charge),
        "charge": charge,
        "spin": spin,
        "symbols": list(symbols),
        "coords_ang": [[round(float(v), 7) for v in row] for row in cur_coords],
        "xyz_ang": "\n".join(xyz_lines),
        "initial_perturb_range_A": [round(min_disp, 4), round(max_disp, 4)],
        "opt_converged_stage1": conv1,
        "opt_converged_stage2": conv2,
        "opt_steps": [n_steps_1, n_steps_2],
        "hess_retries": n_retries,
        "max_force_eV_A": round(max_f_ev, 6),
        "bonds_match_template": bool(bonds_init == bonds_final),
        "bonds_initial": [f"{a}-{b}" for a, b in bonds_init],
        "bonds_final": [f"{a}-{b}" for a, b in bonds_final],
        "dihedrals_deg": dihedral_info,
        "method_opt_hess": "DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, lebedev_order=11, grid_level=3)",
        "method_sp": "DF-B3LYP/def2-TZVP + IEF-PCM(eps=78.4, lebedev_order=11, grid_level=3)",
        "symmetry_pyscf_flag": False,
        "E_svp_ha": e_svp_ha,
        "E_tzvp_ha": e_tzvp_ha,
        "dipole_svp_debye": round(dip_svp, 4),
        "dipole_tzvp_debye": round(dip_tzvp, 4),
        "n_imag": int(n_imag),
        "n_imag_strict_1cm1": int(n_imag_strict),
        "n_real_modes": len(freqs_real_cm1),
        "freqs_imag_cm1": freqs_imag_cm1,
        "freqs_real_min5_cm1": freqs_real_cm1[:5],
        "freqs_real_max3_cm1": freqs_real_cm1[-3:],
        "freq_au_real": [round(float(np.real(f)), 8) for f in freq_au if abs(float(np.imag(f))) <= 1e-3 and float(np.real(f)) >= 0.0],
        "sigma_pyscf": int(th_298_rrho["sigma_pyscf"]),
        "sigma_ideal": sigma_ideal,
        "sigma_mismatch": bool(th_298_rrho["sigma_mismatch"]),
        "thermo_298K_rrho": th_298_rrho,
        "thermo_298K_qrrho": th_298_qrrho,
        "thermo_353K_rrho": th_353_rrho,
        "thermo_353K_qrrho": th_353_qrrho,
        "hess_wall_s": round(t_hess, 2),
        "sp_wall_s": round(t_sp_s, 2),
        "total_wall_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Reaction balance checker & thermochemistry evaluator
# ---------------------------------------------------------------------------
def evaluate_reactions(valleys: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    results: List[Dict[str, Any]] = []
    balance_errors = 0

    def _conc_shift_kcal(stoich: Dict[str, int], T_K: float, h2o_M: float, solute_M: float, oh_M: float) -> float:
        total = 0.0
        for sp, nu in stoich.items():
            if sp == "H2O":
                c = h2o_M
            elif sp == "OH_minus":
                c = oh_M
            else:
                c = solute_M
            total += float(nu) * R_KCAL_MOL_K * T_K * math.log(c)
        return total

    for rxn in REACTIONS:
        stoich = rxn["stoich"]
        if any(sp not in valleys for sp in stoich):
            continue
        elem_sum: Counter = Counter()
        q_sum = 0
        spin_sum = 0
        all_n_imag_0 = True
        for sp, nu in stoich.items():
            v = valleys[sp]
            for el, cnt in v["formula_counts"].items():
                elem_sum[el] += nu * cnt
            q_sum += nu * int(v["charge"])
            spin_sum += nu * int(v["spin"])
            if v["n_imag"] != 0:
                all_n_imag_0 = False
        atoms_ok = all(val == 0 for val in elem_sum.values())
        charge_ok = (q_sum == 0)
        spin_ok = (spin_sum % 2 == 0)
        balanced = bool(atoms_ok and charge_ok and spin_ok)
        if not balanced:
            balance_errors += 1

        def _dG(field_top: str, field_key: str) -> float:
            return sum(float(nu) * float(valleys[sp][field_top][field_key]) for sp, nu in stoich.items()) * HA_TO_KCAL_MOL

        dE_svp = sum(float(nu) * float(valleys[sp]["E_svp_ha"]) for sp, nu in stoich.items()) * HA_TO_KCAL_MOL
        dE_tzvp = sum(float(nu) * float(valleys[sp]["E_tzvp_ha"]) for sp, nu in stoich.items()) * HA_TO_KCAL_MOL

        dG_1M_svp_rrho = _dG("thermo_298K_rrho", "G_1M_raw_ha")
        dG_1M_tzvp_rrho = _dG("thermo_298K_rrho", "G_tzvp_1M_raw_ha")
        dG_1M_tzvp_rrho_sig = _dG("thermo_298K_rrho", "G_tzvp_1M_sigma_ideal_ha")
        dG_1M_tzvp_qrrho = _dG("thermo_298K_qrrho", "G_tzvp_1M_raw_ha")
        dG_1M_tzvp_qrrho_sig = _dG("thermo_298K_qrrho", "G_tzvp_1M_sigma_ideal_ha")
        dG_1M_353_tzvp_qrrho_sig = _dG("thermo_353K_qrrho", "G_tzvp_1M_sigma_ideal_ha")

        # Box shifts (H2O = 55.5 M -> +nu_H2O * RT ln(55.5) = +2.3796 per product H2O, -2.3796 per reactant H2O)
        nu_h2o = stoich.get("H2O", 0)
        shift_h2o_only_298 = _conc_shift_kcal(stoich, 298.15, BULK_WATER_M, 1.0, 1.0)
        shift_box_0p1M_pH7_298 = _conc_shift_kcal(stoich, 298.15, BULK_WATER_M, 0.1, 1e-7)
        shift_box_0p1M_pH10_298 = _conc_shift_kcal(stoich, 298.15, BULK_WATER_M, 0.1, 1e-4)
        shift_box_0p1M_pH10_353 = _conc_shift_kcal(stoich, 353.15, BULK_WATER_M, 0.1, 1e-4)

        results.append({
            "id": rxn["id"],
            "category": rxn["category"],
            "label": rxn["label"],
            "stoich": stoich,
            "nu_H2O": nu_h2o,
            "balanced": balanced,
            "atoms_ok": atoms_ok,
            "charge_ok": charge_ok,
            "all_endpoints_n_imag_0": all_n_imag_0,
            "dE_svp_kcal_mol": round(dE_svp, 4),
            "dE_tzvp_kcal_mol": round(dE_tzvp, 4),
            "dG_1M_svp_rrho_298K_kcal_mol": round(dG_1M_svp_rrho, 4),
            "dG_1M_tzvp_rrho_298K_kcal_mol": round(dG_1M_tzvp_rrho, 4),
            "dG_1M_tzvp_rrho_sigma_ideal_298K_kcal_mol": round(dG_1M_tzvp_rrho_sig, 4),
            "dG_1M_tzvp_qrrho_298K_kcal_mol": round(dG_1M_tzvp_qrrho, 4),
            "dG_1M_tzvp_qrrho_sigma_ideal_298K_kcal_mol": round(dG_1M_tzvp_qrrho_sig, 4),
            "dG_box_H2O_55p5M_tzvp_rrho_298K_kcal_mol": round(dG_1M_tzvp_rrho_sig + shift_h2o_only_298, 4),
            "dG_box_H2O_55p5M_tzvp_qrrho_298K_kcal_mol": round(dG_1M_tzvp_qrrho_sig + shift_h2o_only_298, 4),
            "dG_box_0p1M_pH7_tzvp_qrrho_298K_kcal_mol": round(dG_1M_tzvp_qrrho_sig + shift_box_0p1M_pH7_298, 4),
            "dG_box_0p1M_pH10_tzvp_qrrho_298K_kcal_mol": round(dG_1M_tzvp_qrrho_sig + shift_box_0p1M_pH10_298, 4),
            "dG_box_0p1M_pH10_tzvp_qrrho_353K_kcal_mol": round(dG_1M_353_tzvp_qrrho_sig + shift_box_0p1M_pH10_353, 4),
            "shift_H2O_55p5M_kcal_mol": round(shift_h2o_only_298, 4),
        })
    return results, balance_errors


def save_checkpoint(valleys: Dict[str, Dict[str, Any]], pending: List[str], wall_start: float) -> Tuple[List[Dict[str, Any]], int]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rxns, bal_err = evaluate_reactions(valleys)
    n_verified = sum(1 for v in valleys.values() if v["n_imag"] == 0)
    sigma_mismatches = [
        {"name": k, "sigma_pyscf": v["sigma_pyscf"], "sigma_ideal": v["sigma_ideal"]}
        for k, v in valleys.items() if v["sigma_mismatch"]
    ]
    payload = {
        "schema_version": "1.0",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "sprint": 1,
        "expert_id": "quantum_chemist",
        "method_opt_hess": "DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, lebedev_order=11, grid_level=3)",
        "method_sp": "DF-B3LYP/def2-TZVP + IEF-PCM(eps=78.4, lebedev_order=11, grid_level=3)",
        "thermo_engine": "pyscf.hessian.thermo.harmonic_analysis(freq_au) + pyscf.hessian.thermo.thermo()",
        "symmetry_flag": False,
        "water_55p5M_RTln_kcal_mol_298K": round(R_KCAL_MOL_K * 298.15 * math.log(BULK_WATER_M), 4),
        "n_species_completed": len(valleys),
        "n_species_verified_n_imag_0": n_verified,
        "n_reactions_evaluated": len(rxns),
        "n_balance_errors": bal_err,
        "sigma_disclosures": sigma_mismatches,
        "pending_species": pending,
        "total_wall_s": round(time.time() - wall_start, 2),
        "valleys": valleys,
        "reactions": rxns,
    }
    tmp = OUTPUT_JSON.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(OUTPUT_JSON)
    return rxns, bal_err


def write_board_brief(
    valleys: Dict[str, Dict[str, Any]],
    rxns: List[Dict[str, Any]],
    bal_err: int,
    pending: List[str],
) -> None:
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    n_tot = len(valleys)
    n_ok = sum(1 for v in valleys.values() if v["n_imag"] == 0)
    non_zero = [f"{k}(N_imag={v['n_imag']}, {v['freqs_imag_cm1']})" for k, v in valleys.items() if v["n_imag"] != 0]
    sigma_disc = [f"{k}: pyscf={v['sigma_pyscf']} vs ideal={v['sigma_ideal']}" for k, v in valleys.items() if v["sigma_mismatch"]]
    rxn_map = {r["id"]: r for r in rxns}

    key_findings = [
        f"Completed {n_tot} species ({n_ok}/{n_tot} verified N_imag=0 true quantum valleys) at DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb=11, grid=3) with symmetry=False and DF-B3LYP/def2-TZVP PCM single-point upgrades.",
        f"Verified {len(rxns)} balanced formose/tar/HCN/Strecker reactions with {bal_err} atom/charge/spin conservation errors.",
    ]
    if "F_net_C2_plus_2CH2O" in rxn_map:
        r = rxn_map["F_net_C2_plus_2CH2O"]
        key_findings.append(f"Formose net doubling (C2 + 2 CH2O -> 2 C2): dG_1M(TZVP//SVP, qRRHO) = {r['dG_1M_tzvp_qrrho_sigma_ideal_298K_kcal_mol']} kcal/mol; dG_box(0.1M) = {r['dG_box_0p1M_pH7_tzvp_qrrho_298K_kcal_mol']} kcal/mol.")
    if "R_cannizzaro_alkaline" in rxn_map:
        r = rxn_map["R_cannizzaro_alkaline"]
        key_findings.append(f"Alkaline Cannizzaro drain (2 CH2O + OH- -> HCOO- + CH3OH): dG_1M = {r['dG_1M_tzvp_qrrho_sigma_ideal_298K_kcal_mol']} kcal/mol; dG_box(pH 7) = {r['dG_box_0p1M_pH7_tzvp_qrrho_298K_kcal_mol']} kcal/mol.")
    if "R_hydr_CH2O" in rxn_map:
        r = rxn_map["R_hydr_CH2O"]
        key_findings.append(f"CH2O hydration mask (CH2O + H2O -> CH2(OH)2): dG_1M = {r['dG_1M_tzvp_qrrho_sigma_ideal_298K_kcal_mol']} kcal/mol; dG_box(55.5 M H2O) = {r['dG_box_H2O_55p5M_tzvp_qrrho_298K_kcal_mol']} kcal/mol.")
    if non_zero:
        key_findings.append(f"Non-zero imaginary modes flagged (needs follow-up): {', '.join(non_zero)}.")
    if pending:
        key_findings.append(f"Deferred to Sprint 2 due to 1-CPU 13-min budget: {', '.join(pending)}.")

    brief = {
        "sprint": 1,
        "rung": 4,
        "expert_id": "quantum_chemist",
        "verdict": "PASS" if (n_ok >= 10 and bal_err == 0 and not non_zero) else ("PARTIAL_PASS" if n_ok >= 10 and bal_err == 0 else "WARN"),
        "key_findings": key_findings,
        "quantitative_receipts": {
            "species_completed": n_tot,
            "valleys_verified_n_imag_0": n_ok,
            "non_zero_imag_species": non_zero,
            "reactions_evaluated": len(rxns),
            "balance_errors": bal_err,
            "sigma_disclosures": sigma_disc,
            "water_55p5M_shift_kcal_mol_298K": round(R_KCAL_MOL_K * 298.15 * math.log(BULK_WATER_M), 4),
            "pending_species": pending,
            "key_dG_box_H2O_55p5M_kcal_mol": {
                r["id"]: r["dG_box_H2O_55p5M_tzvp_qrrho_298K_kcal_mol"] for r in rxns
            },
            "artifact_json": "results/rung4_self_copying_loop/sprint1_formose_valleys.json",
        },
        "declared_assumptions": [
            "Single-threaded PySCF 2.15.1 (OMP/MKL/OPENBLAS=1, lib.num_threads(1)) with symmetry=False",
            "Initial coordinates perturbed 0.16-0.21 A in 3D from VSEPR templates",
            "DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, lebedev_order=11, grid_level=3) optimizations & analytical Hessians",
            "DF-B3LYP/def2-TZVP + IEF-PCM(eps=78.4, lebedev_order=11, grid_level=3) single-point electronic energies",
            "Native pyscf.hessian.thermo.thermo(mf, har['freq_au'], T, 101325.0) — zero double-counting of RT ln(sigma); sigma_ideal adjustment reported separately",
            "No diffusion/basis-set diffuse functions on anions yet (def2-TZVP lacks diffuse functions; Sprint 2/3 should cross-check def2-TZVPD or CCSD(T) on anions/TS)",
            "Did NOT read stale nested fields from Rung 3 sprint1_relay_scaffolds.json",
        ],
        "risks_or_tar_warnings": [
            "Anions (OH-, HCOO-, C2H3O2-, CH2(OH)O-) lack diffuse basis functions at def2-SVP/def2-TZVP; add def2-TZVPD + explicit H2O checks in Sprint 2.",
            "Formose thermodynamic gain competes against strongly downhill Cannizzaro (2 CH2O -> HCOOH + CH3OH), HCN hydrolysis, and Strecker cyanohydrin traps.",
            "Continuum IEF-PCM alone omits explicit H-bond stabilization of OH- and alkoxides; barrier heights require explicit microsolvated H2O bridges in Sprint 2.",
        ],
        "next_sprint_handoff": (
            f"Relaxed XYZ coords for {n_ok} verified N_imag=0 valleys saved in results/rung4_self_copying_loop/sprint1_formose_valleys.json. "
            + (f"Finish pending C3/C4 species ({', '.join(pending)}) first, then locate transition states." if pending else "Proceed directly to Sprint 2 TS saddle searches and CCSD(T) cross-checks.")
        ),
    }
    with open(BOARD_JSON, "w", encoding="utf-8") as f:
        json.dump(brief, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-budget-s", type=float, default=560.0, help="Soft wall-clock budget in seconds before stopping cleanly.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing sprint1_formose_valleys.json checkpoint.")
    parser.add_argument("--only", nargs="*", default=None, help="Run only named species.")
    args = parser.parse_args()

    wall_start = time.time()
    valleys: Dict[str, Dict[str, Any]] = {}
    if args.resume and OUTPUT_JSON.exists():
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            prev = json.load(f)
        valleys = dict(prev.get("valleys", {}))
        print(f"[RESUME] Loaded {len(valleys)} species from {OUTPUT_JSON}", flush=True)

    specs = SPECIES_SPECS
    if args.only:
        allow = set(args.only)
        specs = [s for s in SPECIES_SPECS if s["name"] in allow]

    pending: List[str] = [s["name"] for s in specs if s["name"] not in valleys]
    for spec in specs:
        name = spec["name"]
        if name in valleys:
            continue
        elapsed = time.time() - wall_start
        # Rough stop guard: don't start heavy C3/C4 if budget is nearly spent
        n_est = spec["builder"]()[1].shape[0]
        min_needed = 180.0 if n_est >= 12 else (90.0 if n_est >= 8 else 25.0)
        if elapsed > 0 and (args.time_budget_s - elapsed) < min_needed:
            print(f"[BUDGET] Stopping before {name} (n={n_est}, elapsed={elapsed:.1f}s, budget={args.time_budget_s:.1f}s)", flush=True)
            break
        print(f"[RUN] {name} (n={n_est}, q={spec['charge']}, elapsed={elapsed:.1f}s)", flush=True)
        res = optimize_and_verify_species(spec)
        valleys[name] = res
        pending = [s["name"] for s in SPECIES_SPECS if s["name"] not in valleys]
        rxns, bal_err = save_checkpoint(valleys, pending, wall_start)
        print(
            f"[DONE] {name}: N_imag={res['n_imag']} (strict={res['n_imag_strict_1cm1']}) "
            f"min_f={res['freqs_real_min5_cm1'][0] if res['freqs_real_min5_cm1'] else None} cm-1 "
            f"sigma={res['sigma_pyscf']}/{res['sigma_ideal']} "
            f"bonds_ok={res['bonds_match_template']} "
            f"E_SVP={res['E_svp_ha']:.6f} E_TZVP={res['E_tzvp_ha']:.6f} "
            f"wall={res['total_wall_s']:.1f}s (hess={res['hess_wall_s']:.1f}s)",
            flush=True,
        )

    rxns, bal_err = save_checkpoint(valleys, pending, wall_start)
    write_board_brief(valleys, rxns, bal_err, pending)
    print(f"[SUMMARY] completed={len(valleys)} verified_N0={sum(1 for v in valleys.values() if v['n_imag']==0)} rxns={len(rxns)} bal_err={bal_err} total_wall={time.time()-wall_start:.1f}s", flush=True)
    for r in rxns:
        print(
            f"  RXN {r['id']:28s} bal={r['balanced']} "
            f"dG_1M={r['dG_1M_tzvp_qrrho_sigma_ideal_298K_kcal_mol']:+8.2f} "
            f"dG_55M={r['dG_box_H2O_55p5M_tzvp_qrrho_298K_kcal_mol']:+8.2f} "
            f"dG_pH7={r['dG_box_0p1M_pH7_tzvp_qrrho_298K_kcal_mol']:+8.2f} "
            f"dG_pH10={r['dG_box_0p1M_pH10_tzvp_qrrho_298K_kcal_mol']:+8.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
