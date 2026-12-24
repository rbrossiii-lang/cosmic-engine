#!/usr/bin/env python3
"""
Rung 4 Sprint 2 — [SME-1] Minimal Formose Self-Copying Loop (1 -> 2) & Tar Valleys.

100% first-principles PySCF + ASE quantum chemistry from bare nuclear charges and
3D coordinates (symmetry=False, zero empirical force fields, zero biology lookup tables,
zero hardcoded machine paths).

Fixes applied per Safdi Blind Audit (BUG-R4-01, BUG-R4-04, BUG-R4-05, BUG-R4-06):
  - BUG-R4-01: At 353.15 K, compute [OH-] = 10**(pH - 12.60) (Marshall & Franck pKw=12.60);
    explicitly disclose eps=78.4 (298.15 K water) reuse vs eps(353.15 K) ~ 60.9.
  - BUG-R4-04: Explicit auxbasis="def2-universal-jkfit"; opt/Hess at grid_level=2,
    lebedev_order=17 (faster & denser PCM matching Rung 3); SPs at grid_level=3,
    lebedev_order=17; COM-center coordinates before recording dipoles (especially anions).
  - BUG-R4-05: Strict spin conservation (Clebsch-Gordan reachable 2S coupling check).
  - Mandatory anion basis gate: ALL anions use def2-SVPD opt/Hess + def2-TZVPD SP.
    Neutral molecules use def2-SVP opt/Hess + def2-TZVP SP, PLUS balanced def2-TZVPD SP
    on neutral partners so every reaction involving anions is strictly basis-balanced!

Thermochemistry:
  - Native pyscf.hessian.thermo.harmonic_analysis(mol, hess) using har["freq_au"]
    directly, passed into native pyscf.hessian.thermo.thermo() (RRHO and Grimme
    quasi-RRHO with omega_0=100 cm^-1) at 298.15 K and 353.15 K, 1 atm.
  - Raw PySCF rotational symmetry number (sigma_pyscf) is recorded explicitly and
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Strictly single-threaded PySCF process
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
CKPT_DIR = RESULTS_DIR / "checkpoints"
BOARD_DIR = RESULTS_DIR / "expert_board"
SPRINT1_JSON = RESULTS_DIR / "sprint1_formose_valleys.json"
OUTPUT_JSON = RESULTS_DIR / "sprint2_formose_valleys.json"
BOARD_JSON = BOARD_DIR / "sprint2_quantum_chemist.json"

DF_AUXBASIS = "def2-universal-jkfit"
OPT_GRID_LEVEL = 2
OPT_LEBEDEV_ORDER = 17
SP_GRID_LEVEL = 3
SP_LEBEDEV_ORDER = 17
EPS_WATER_298 = 78.4
EPS_WATER_353_NOTE = 60.9
PKW_298 = 14.00
PKW_353 = 12.60  # Marshall & Franck ion product of water at 353.15 K (80 C)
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


# Prioritized Sprint 2 queue:
#   - Tier 0: verified Sprint 1 neutral valleys reused for opt/Hess, refreshed at TZVP+TZVPD (g=3, leb=17, jkfit)
#   - Tier 1: mandatory def2-SVPD opt/Hess + def2-TZVPD SP anions
#   - Tier 2: core C1-C2 neutrals
#   - Tier 3: core C3 neutrals
#   - Tier 4: core C4 neutrals
#   - Tier 5: optional C4 alkoxide anion (if wall budget permits)
SPECIES_SPECS: List[Dict[str, Any]] = [
    # Tier 0 — Sprint 1 reused neutral valleys
    {"name": "H2O", "group": "anchor_food", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_h2o, "seed": 402, "reuse_s1": "H2O", "need_tzvpd": True},
    {"name": "HCN", "group": "tar_hcn", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hcn, "seed": 403, "reuse_s1": "HCN", "need_tzvpd": False},
    {"name": "CH2O", "group": "anchor_food", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_ch2o, "seed": 404, "reuse_s1": "CH2O", "need_tzvpd": True},
    {"name": "HCOOH", "group": "tar_cannizzaro", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hcooh_trans, "seed": 406, "reuse_s1": "HCOOH", "need_tzvpd": True},
    {"name": "HN_CHOH", "group": "tar_hcn", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hn_choh, "seed": 407, "reuse_s1": "HN_CHOH", "need_tzvpd": False},
    {"name": "CH3OH", "group": "tar_cannizzaro", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_ch3oh, "seed": 408, "reuse_s1": "CH3OH", "need_tzvpd": True},
    # Tier 1 — Mandatory def2-SVPD/TZVPD anions
    {"name": "OH_minus_SVPD", "group": "anion_catalyst", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_oh_minus, "seed": 401, "basis_opt": "def2-SVPD", "warm_s1": "OH_minus", "need_tzvpd": True},
    {"name": "HCOO_minus_SVPD", "group": "tar_cannizzaro", "charge": -1, "spin": 0, "sigma_ideal": 2, "builder": _make_hcoo_minus, "seed": 405, "basis_opt": "def2-SVPD", "warm_s1": "HCOO_minus", "need_tzvpd": True},
    {"name": "CH2(OH)O_minus_SVPD", "group": "anion_catalyst", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_methanediol_monoanion, "seed": 410, "basis_opt": "def2-SVPD", "need_tzvpd": True},
    {"name": "glycolaldehyde_enolate_SVPD", "group": "anion_catalyst", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_glycolaldehyde_enolate, "seed": 413, "basis_opt": "def2-SVPD", "warm_ckpt": "monomer_glycolaldehyde_enolate.json", "need_tzvpd": True},
    # Tier 2 — Core C1-C2 neutrals
    {"name": "HCONH2", "group": "tar_hcn", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hconh2, "seed": 409, "need_tzvpd": False},
    {"name": "CH2(OH)2", "group": "anchor_food", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_methanediol, "seed": 411, "need_tzvpd": True},
    {"name": "HOCH2CN", "group": "tar_strecker", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hoch2cn, "seed": 412, "need_tzvpd": False},
    {"name": "glycolaldehyde", "group": "formose_C2", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_glycolaldehyde, "seed": 414, "warm_ckpt": "monomer_glycolaldehyde.json", "need_tzvpd": True},
    {"name": "ethenediol_Z", "group": "formose_C2", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_ethenediol_z, "seed": 415, "need_tzvpd": False},
    # Tier 3 — Core C3 neutrals
    {"name": "methylglyoxal", "group": "tar_dehydration", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_methylglyoxal, "seed": 417, "need_tzvpd": False},
    {"name": "glyceraldehyde", "group": "formose_C3", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_glyceraldehyde, "seed": 419, "need_tzvpd": False},
    {"name": "dihydroxyacetone", "group": "formose_C3", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_dihydroxyacetone, "seed": 420, "need_tzvpd": False},
    # Tier 4 — Core C4 neutrals
    {"name": "erythrulose", "group": "formose_C4", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_erythrulose, "seed": 423, "need_tzvpd": False},
    {"name": "erythrose", "group": "formose_C4", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_erythrose, "seed": 424, "need_tzvpd": True},
    # Tier 5 — Optional C4 alkoxide anion (run only if ample budget remains)
    {"name": "erythrose_C3_alkoxide_SVPD", "group": "anion_adduct", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_erythrose_c3_alkoxide, "seed": 422, "basis_opt": "def2-SVPD", "need_tzvpd": True},
]

# Balanced reactions using gated *_SVPD anions (automatically balanced at def2-TZVPD when any anion appears)
REACTIONS: List[Dict[str, Any]] = [
    {"id": "R_hydr_CH2O", "category": "food_mask", "label": "CH2O + H2O -> CH2(OH)2", "stoich": {"CH2O": -1, "H2O": -1, "CH2(OH)2": 1}},
    {"id": "R_deprot_CH2(OH)2", "category": "alkaline_activation", "label": "CH2(OH)2 + OH- -> CH2(OH)O- + H2O", "stoich": {"CH2(OH)2": -1, "OH_minus_SVPD": -1, "CH2(OH)O_minus_SVPD": 1, "H2O": 1}},
    {"id": "F_net_C2_plus_2CH2O", "category": "formose_cycle", "label": "glycolaldehyde + 2 CH2O -> 2 glycolaldehyde (net 2 CH2O -> C2)", "stoich": {"glycolaldehyde": 1, "CH2O": -2}},
    {"id": "F_net_hydrated_CH2(OH)2", "category": "formose_cycle", "label": "2 CH2(OH)2 -> glycolaldehyde + 2 H2O", "stoich": {"glycolaldehyde": 1, "CH2(OH)2": -2, "H2O": 2}},
    {"id": "R_enol_C2_Z", "category": "formose_cycle", "label": "glycolaldehyde -> ethenediol_Z", "stoich": {"glycolaldehyde": -1, "ethenediol_Z": 1}},
    {"id": "R_deprot_C2", "category": "alkaline_activation", "label": "glycolaldehyde + OH- -> C2H3O2- + H2O", "stoich": {"glycolaldehyde": -1, "OH_minus_SVPD": -1, "glycolaldehyde_enolate_SVPD": 1, "H2O": 1}},
    {"id": "R_aldol_C2_CH2O", "category": "formose_cycle", "label": "glycolaldehyde + CH2O -> glyceraldehyde", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "glyceraldehyde": 1}},
    {"id": "R_isom_C3_gly_dha", "category": "formose_cycle", "label": "glyceraldehyde -> dihydroxyacetone", "stoich": {"glyceraldehyde": -1, "dihydroxyacetone": 1}},
    {"id": "R_aldol_C3_erythrulose", "category": "formose_cycle", "label": "dihydroxyacetone + CH2O -> erythrulose", "stoich": {"dihydroxyacetone": -1, "CH2O": -1, "erythrulose": 1}},
    {"id": "R_aldol_C3_erythrose", "category": "formose_cycle", "label": "glyceraldehyde + CH2O -> erythrose", "stoich": {"glyceraldehyde": -1, "CH2O": -1, "erythrose": 1}},
    {"id": "R_retro_aldol_erythrose", "category": "formose_cycle", "label": "erythrose -> 2 glycolaldehyde", "stoich": {"erythrose": -1, "glycolaldehyde": 2}},
    {"id": "R_retro_aldol_erythrulose", "category": "formose_cycle", "label": "erythrulose -> 2 glycolaldehyde", "stoich": {"erythrulose": -1, "glycolaldehyde": 2}},
    {"id": "R_deprot_erythrose_C3", "category": "alkaline_activation", "label": "erythrose + OH- -> C4H7O4- + H2O", "stoich": {"erythrose": -1, "OH_minus_SVPD": -1, "erythrose_C3_alkoxide_SVPD": 1, "H2O": 1}},
    {"id": "R_retro_aldol_anion_C4m", "category": "formose_anion", "label": "C4H7O4- -> C2H3O2- + glycolaldehyde", "stoich": {"erythrose_C3_alkoxide_SVPD": -1, "glycolaldehyde_enolate_SVPD": 1, "glycolaldehyde": 1}},
    {"id": "R_cannizzaro_neutral", "category": "tar_cannizzaro", "label": "2 CH2O + H2O -> HCOOH + CH3OH", "stoich": {"CH2O": -2, "H2O": -1, "HCOOH": 1, "CH3OH": 1}},
    {"id": "R_cannizzaro_alkaline", "category": "tar_cannizzaro", "label": "2 CH2O + OH- -> HCOO- + CH3OH", "stoich": {"CH2O": -2, "OH_minus_SVPD": -1, "HCOO_minus_SVPD": 1, "CH3OH": 1}},
    {"id": "R_cannizzaro_from_monoanion", "category": "tar_cannizzaro", "label": "CH2O + CH2(OH)O- -> HCOO- + CH3OH", "stoich": {"CH2O": -1, "CH2(OH)O_minus_SVPD": -1, "HCOO_minus_SVPD": 1, "CH3OH": 1}},
    {"id": "R_formic_deprot", "category": "tar_cannizzaro", "label": "HCOOH + OH- -> HCOO- + H2O", "stoich": {"HCOOH": -1, "OH_minus_SVPD": -1, "HCOO_minus_SVPD": 1, "H2O": 1}},
    {"id": "R_hcn_hydrolysis_step1", "category": "tar_hcn", "label": "HCN + H2O -> HN=CHOH", "stoich": {"HCN": -1, "H2O": -1, "HN_CHOH": 1}},
    {"id": "R_hcn_hydrolysis_step2", "category": "tar_hcn", "label": "HN=CHOH -> HCONH2", "stoich": {"HN_CHOH": -1, "HCONH2": 1}},
    {"id": "R_hcn_hydrolysis_net", "category": "tar_hcn", "label": "HCN + H2O -> HCONH2", "stoich": {"HCN": -1, "H2O": -1, "HCONH2": 1}},
    {"id": "R_strecker_cyanohydrin", "category": "tar_strecker", "label": "CH2O + HCN -> HOCH2CN", "stoich": {"CH2O": -1, "HCN": -1, "HOCH2CN": 1}},
    {"id": "R_dehydr_gly_methylglyoxal", "category": "tar_dehydration", "label": "glyceraldehyde -> methylglyoxal + H2O", "stoich": {"glyceraldehyde": -1, "methylglyoxal": 1, "H2O": 1}},
    {"id": "R_dehydr_dha_methylglyoxal", "category": "tar_dehydration", "label": "dihydroxyacetone -> methylglyoxal + H2O", "stoich": {"dihydroxyacetone": -1, "methylglyoxal": 1, "H2O": 1}},
]


# ---------------------------------------------------------------------------
# Geometry & Spin Helpers
# ---------------------------------------------------------------------------
def center_at_com(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    """Shift coordinates so the center of mass sits exactly at the origin (BUG-R4-04)."""
    from ase.data import atomic_masses
    masses = np.asarray([atomic_masses[atomic_numbers[str(s)]] for s in symbols], dtype=float)
    com = np.average(coords_ang, axis=0, weights=masses)
    return np.asarray(coords_ang, dtype=float) - com


def _reachable_2S_set(spins_2s: Sequence[int]) -> Set[int]:
    """Exact Clebsch-Gordan set of reachable total 2S values for coupled fragments."""
    cur: Set[int] = {0}
    for s in spins_2s:
        s_int = int(abs(s))
        nxt: Set[int] = set()
        for c in cur:
            for val in range(abs(c - s_int), c + s_int + 1, 2):
                nxt.add(val)
        cur = nxt
    return cur


def check_spin_conservation(stoich: Dict[str, int], valleys: Dict[str, Dict[str, Any]]) -> bool:
    """Strict spin conservation check (BUG-R4-05): reactants & products share a reachable 2S."""
    r_spins: List[int] = []
    p_spins: List[int] = []
    for sp, nu in stoich.items():
        sv = int(valleys[sp]["spin"])
        if nu < 0:
            r_spins.extend([sv] * (-int(nu)))
        elif nu > 0:
            p_spins.extend([sv] * int(nu))
    return bool(_reachable_2S_set(r_spins) & _reachable_2S_set(p_spins))


def oh_conc_M(pH: float, T_K: float) -> float:
    """Compute [OH-] = 10**(pH - pKw(T)) using Marshall & Franck pKw=12.60 at 353.15 K (BUG-R4-01)."""
    pkw = PKW_353 if abs(float(T_K) - 353.15) < 1.0 else PKW_298
    return 10.0 ** (float(pH) - pkw)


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
    lebedev_order: int = OPT_LEBEDEV_ORDER,
    grid_level: int = OPT_GRID_LEVEL,
    conv_tol: float = 1e-9,
    max_cycle: int = 160,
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

    mf = (dft.RKS(mol) if spin == 0 else dft.UKS(mol)).density_fit(auxbasis=DF_AUXBASIS)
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
        raise RuntimeError(f"SCF failed to converge ({basis}, q={charge}, spin={spin}, g={grid_level}, leb={lebedev_order})")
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
    e_tzvp_ha: Optional[float],
    e_tzvpd_ha: Optional[float],
    T_K: float,
    sigma_ideal: int,
    qrrho: bool,
) -> Dict[str, Any]:
    """Call native pyscf.hessian.thermo.thermo() directly on positive real har['freq_au']."""
    freq_pos = np.asarray([f for f in freq_au if abs(float(np.imag(f))) < 1e-12 and float(np.real(f)) > 0.0])
    th = thermo.thermo(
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
    g_corr_1atm_raw_ha = g_1atm_raw_ha - e0_ha

    dG_1atm_to_1M_kcal = R_KCAL_MOL_K * float(T_K) * math.log((R_L_ATM_MOL_K * float(T_K)) / P_STD_ATM)
    dG_1atm_to_1M_ha = dG_1atm_to_1M_kcal / HA_TO_KCAL_MOL

    delta_sigma_kcal = R_KCAL_MOL_K * float(T_K) * math.log(float(sigma_ideal) / float(max(sigma_pyscf, 1)))
    delta_sigma_ha = delta_sigma_kcal / HA_TO_KCAL_MOL

    out = {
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
        "G_tzvp_1M_raw_ha": (float(e_tzvp_ha) + g_corr_1atm_raw_ha + dG_1atm_to_1M_ha) if e_tzvp_ha is not None else None,
        "G_tzvp_1M_sigma_ideal_ha": (float(e_tzvp_ha) + g_corr_1atm_raw_ha + dG_1atm_to_1M_ha + delta_sigma_ha) if e_tzvp_ha is not None else None,
        "G_tzvpd_1M_raw_ha": (float(e_tzvpd_ha) + g_corr_1atm_raw_ha + dG_1atm_to_1M_ha) if e_tzvpd_ha is not None else None,
        "G_tzvpd_1M_sigma_ideal_ha": (float(e_tzvpd_ha) + g_corr_1atm_raw_ha + dG_1atm_to_1M_ha + delta_sigma_ha) if e_tzvpd_ha is not None else None,
    }
    return out


def _refresh_thermo_with_sp(th_dict: Dict[str, Any], e_tzvp_ha: Optional[float], e_tzvpd_ha: Optional[float]) -> Dict[str, Any]:
    """Update electronic SP energy fields on a reused Sprint 1 thermo dictionary cleanly."""
    out = dict(th_dict)
    T_K = float(out["T_K"])
    g_corr_ha = float(out["G_corr_1atm_raw_ha"])
    dG_1atm_to_1M_ha = (R_KCAL_MOL_K * T_K * math.log((R_L_ATM_MOL_K * T_K) / P_STD_ATM)) / HA_TO_KCAL_MOL
    delta_sigma_ha = float(out["sigma_corr_to_ideal_kcal_mol"]) / HA_TO_KCAL_MOL
    out["G_tzvp_1M_raw_ha"] = (float(e_tzvp_ha) + g_corr_ha + dG_1atm_to_1M_ha) if e_tzvp_ha is not None else None
    out["G_tzvp_1M_sigma_ideal_ha"] = (float(e_tzvp_ha) + g_corr_ha + dG_1atm_to_1M_ha + delta_sigma_ha) if e_tzvp_ha is not None else None
    out["G_tzvpd_1M_raw_ha"] = (float(e_tzvpd_ha) + g_corr_ha + dG_1atm_to_1M_ha) if e_tzvpd_ha is not None else None
    out["G_tzvpd_1M_sigma_ideal_ha"] = (float(e_tzvpd_ha) + g_corr_ha + dG_1atm_to_1M_ha + delta_sigma_ha) if e_tzvpd_ha is not None else None
    return out


def reuse_s1_neutral_valley(spec: Dict[str, Any], s1_valleys: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Reuse verified N_imag=0 Sprint 1 neutral geometry/Hessian, COM-center, and refresh TZVP+TZVPD SPs."""
    t0 = time.time()
    name = spec["name"]
    s1 = dict(s1_valleys[spec["reuse_s1"]])
    symbols = list(s1["symbols"])
    charge = int(s1["charge"])
    spin = int(s1["spin"])
    coords = center_at_com(symbols, np.asarray(s1["coords_ang"], dtype=float))

    t_sp = time.time()
    _, mf_tzvp = build_df_pcm_mf(
        symbols, coords, basis="def2-TZVP", charge=charge, spin=spin,
        eps=EPS_WATER_298, lebedev_order=SP_LEBEDEV_ORDER, grid_level=SP_GRID_LEVEL, conv_tol=1e-9,
    )
    e_tzvp_ha = float(mf_tzvp.e_tot)
    dip_tzvp = float(np.linalg.norm(mf_tzvp.dip_moment(verbose=0)))

    e_tzvpd_ha: Optional[float] = None
    dip_tzvpd: Optional[float] = None
    if spec.get("need_tzvpd", False):
        _, mf_tzvpd = build_df_pcm_mf(
            symbols, coords, basis="def2-TZVPD", charge=charge, spin=spin,
            eps=EPS_WATER_298, lebedev_order=SP_LEBEDEV_ORDER, grid_level=SP_GRID_LEVEL, conv_tol=1e-9,
        )
        e_tzvpd_ha = float(mf_tzvpd.e_tot)
        dip_tzvpd = round(float(np.linalg.norm(mf_tzvpd.dip_moment(verbose=0))), 4)
    t_sp_s = time.time() - t_sp

    xyz_lines = [str(len(symbols)), f"{name} q={charge} E_TZVP={e_tzvp_ha:.8f} E_TZVPD={e_tzvpd_ha if e_tzvpd_ha else 0.0:.8f} N_imag={s1['n_imag']}"]
    for s, row in zip(symbols, coords):
        xyz_lines.append(f"{s:2s} {row[0]:12.7f} {row[1]:12.7f} {row[2]:12.7f}")

    out = dict(s1)
    out["name"] = name
    out["coords_ang"] = [[round(float(v), 7) for v in row] for row in coords]
    out["xyz_ang"] = "\n".join(xyz_lines)
    out["dipole_origin"] = "center_of_mass"
    out["basis_opt"] = "def2-SVP"
    out["method_opt_hess"] = "REUSED from sprint1_formose_valleys.json: DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb=11, grid=3)"
    out["method_sp"] = (
        f"DF-B3LYP/def2-TZVP (+ def2-TZVPD) + IEF-PCM(eps=78.4, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, jkfit)"
        if e_tzvpd_ha is not None
        else f"DF-B3LYP/def2-TZVP + IEF-PCM(eps=78.4, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, jkfit)"
    )
    out["E_opt_ha"] = float(s1["E_svp_ha"])
    out["E_tzvp_ha"] = e_tzvp_ha
    out["E_tzvpd_ha"] = e_tzvpd_ha
    out["dipole_tzvp_debye"] = round(dip_tzvp, 4)
    out["dipole_tzvpd_debye"] = dip_tzvpd
    out["thermo_298K_rrho"] = _refresh_thermo_with_sp(s1["thermo_298K_rrho"], e_tzvp_ha, e_tzvpd_ha)
    out["thermo_298K_qrrho"] = _refresh_thermo_with_sp(s1["thermo_298K_qrrho"], e_tzvp_ha, e_tzvpd_ha)
    out["thermo_353K_rrho"] = _refresh_thermo_with_sp(s1["thermo_353K_rrho"], e_tzvp_ha, e_tzvpd_ha)
    out["thermo_353K_qrrho"] = _refresh_thermo_with_sp(s1["thermo_353K_qrrho"], e_tzvp_ha, e_tzvpd_ha)
    out["reused_opt_hess_from"] = "sprint1_formose_valleys.json"
    out["sp_wall_s"] = round(t_sp_s, 2)
    out["total_wall_s"] = round(time.time() - t0, 2)
    return out


def optimize_and_verify_species(spec: Dict[str, Any], s1_valleys: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.time()
    name = spec["name"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    sigma_ideal = int(spec["sigma_ideal"])
    basis_opt = spec.get("basis_opt", "def2-SVPD" if charge != 0 else "def2-SVP")
    is_anion = (charge != 0)
    need_tzvpd = bool(is_anion or spec.get("need_tzvpd", False))

    symbols, ideal_coords = spec["builder"]()
    warm_source = None
    if spec.get("warm_s1") and spec["warm_s1"] in s1_valleys:
        s1_entry = s1_valleys[spec["warm_s1"]]
        if list(s1_entry["symbols"]) == list(symbols):
            start_coords = center_at_com(symbols, np.asarray(s1_entry["coords_ang"], dtype=float))
            min_disp, max_disp = 0.0, 0.0
            warm_source = f"sprint1:{spec['warm_s1']}"
        else:
            start_coords, min_disp, max_disp = perturb_coords_3d(symbols, ideal_coords, seed=int(spec["seed"]))
    elif spec.get("warm_ckpt") and (CKPT_DIR / spec["warm_ckpt"]).exists():
        ck = json.loads((CKPT_DIR / spec["warm_ckpt"]).read_text(encoding="utf-8"))
        if list(ck["symbols"]) == list(symbols):
            start_coords = center_at_com(symbols, np.asarray(ck["coords_ang"], dtype=float))
            min_disp, max_disp = 0.0, 0.0
            warm_source = f"checkpoint:{spec['warm_ckpt']}"
        else:
            start_coords, min_disp, max_disp = perturb_coords_3d(symbols, ideal_coords, seed=int(spec["seed"]))
    else:
        start_coords, min_disp, max_disp = perturb_coords_3d(symbols, ideal_coords, seed=int(spec["seed"]))

    # Single-stage BFGS at grid_level=2, lebedev_order=17, jkfit (saves stage-1 overhead cleanly)
    cur_coords = start_coords.copy()
    n_steps = 0
    conv = False
    n_retries = 0
    mol = None
    mf = None
    har = None
    n_imag = -1
    n_imag_strict = -1
    freqs_real_cm1: List[float] = []
    freqs_imag_cm1: List[float] = []
    max_f_ev = 999.0
    t_hess = 0.0
    last_dm = None
    last_pos = None

    for attempt in range(2):
        atoms = Atoms(symbols=list(symbols), positions=cur_coords.copy())
        calc = DFPCMCalculator(basis_opt, charge, spin, EPS_WATER_298, lebedev_order=OPT_LEBEDEV_ORDER, grid_level=OPT_GRID_LEVEL, conv_tol=1e-9)
        if last_dm is not None and last_pos is not None:
            calc.last_dm = last_dm
            calc.last_coords = last_pos
        calc.attach(atoms)
        fmax_use = 0.008 if (attempt == 0 and len(symbols) >= 12) else (0.006 if attempt == 0 else 0.003)
        max_st = 65 if warm_source is None else 35
        if attempt == 1:
            max_st = 45
        opt = BFGS(atoms, logfile=None, maxstep=0.16 if attempt == 0 else 0.10)
        conv = bool(opt.run(fmax=fmax_use, steps=max_st))
        n_steps += int(opt.nsteps)
        cur_coords = center_at_com(symbols, atoms.get_positions().copy())
        # Refresh SCF/mol/mf cleanly on COM-centered geometry so dipole & Hessian share exact COM origin
        mol, mf = build_df_pcm_mf(
            symbols, cur_coords, basis=basis_opt, charge=charge, spin=spin,
            eps=EPS_WATER_298, lebedev_order=OPT_LEBEDEV_ORDER, grid_level=OPT_GRID_LEVEL,
            conv_tol=1e-9, dm0=calc.last_dm,
        )
        # Estimate final force norm from last BFGS evaluation
        max_f_ev = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
        last_dm = mf.make_rdm1()
        last_pos = cur_coords.copy()

        t_h = time.time()
        hobj = mf.Hessian()
        hobj.verbose = 0
        hess = hobj.kernel()
        t_hess = time.time() - t_h

        har = thermo.harmonic_analysis(mol, hess)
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
            nm = np.asarray(har["norm_mode"])
            mode0 = np.real(nm[0]).reshape(len(symbols), 3)
            md = float(np.max(np.linalg.norm(mode0, axis=1)))
            cur_coords = cur_coords + mode0 * (0.09 / max(md, 1e-8))
            last_dm = None

    e_opt_ha = float(mf.e_tot)
    dip_opt = float(np.linalg.norm(mf.dip_moment(verbose=0)))

    # Single-point upgrades at grid_level=3, lebedev_order=17, jkfit
    t_sp = time.time()
    e_tzvp_ha: Optional[float] = None
    dip_tzvp: Optional[float] = None
    if not is_anion:
        _, mf_tzvp = build_df_pcm_mf(
            symbols, cur_coords, basis="def2-TZVP", charge=charge, spin=spin,
            eps=EPS_WATER_298, lebedev_order=SP_LEBEDEV_ORDER, grid_level=SP_GRID_LEVEL, conv_tol=1e-9,
        )
        e_tzvp_ha = float(mf_tzvp.e_tot)
        dip_tzvp = round(float(np.linalg.norm(mf_tzvp.dip_moment(verbose=0))), 4)

    e_tzvpd_ha: Optional[float] = None
    dip_tzvpd: Optional[float] = None
    if need_tzvpd:
        _, mf_tzvpd = build_df_pcm_mf(
            symbols, cur_coords, basis="def2-TZVPD", charge=charge, spin=spin,
            eps=EPS_WATER_298, lebedev_order=SP_LEBEDEV_ORDER, grid_level=SP_GRID_LEVEL, conv_tol=1e-9,
        )
        e_tzvpd_ha = float(mf_tzvpd.e_tot)
        dip_tzvpd = round(float(np.linalg.norm(mf_tzvpd.dip_moment(verbose=0))), 4)
    t_sp_s = time.time() - t_sp

    # Native PySCF thermochemistry using positive real har["freq_au"]
    freq_au = har["freq_au"]
    th_298_rrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, e_tzvpd_ha, 298.15, sigma_ideal, qrrho=False)
    th_298_qrrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, e_tzvpd_ha, 298.15, sigma_ideal, qrrho=True)
    th_353_rrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, e_tzvpd_ha, 353.15, sigma_ideal, qrrho=False)
    th_353_qrrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, e_tzvpd_ha, 353.15, sigma_ideal, qrrho=True)

    bonds_init = covalent_bond_signature(symbols, ideal_coords)
    bonds_final = covalent_bond_signature(symbols, cur_coords)

    dihedral_info: Dict[str, float] = {}
    if name == "HCOOH":
        dihedral_info["O1_C_O2_HO_deg"] = round(dihedral_deg(cur_coords, 1, 0, 2, 4), 2)
    elif name in ("ethenediol_Z", "glycolaldehyde_enolate_SVPD", "glycolaldehyde"):
        dihedral_info["O1_C1_C2_O2_deg"] = round(dihedral_deg(cur_coords, 2, 0, 1, 3), 2)

    xyz_lines = [
        str(len(symbols)),
        f"{name} q={charge} basis={basis_opt} E_opt={e_opt_ha:.8f} E_TZVPD={e_tzvpd_ha if e_tzvpd_ha else 0.0:.8f} N_imag={n_imag}",
    ]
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
        "dipole_origin": "center_of_mass",
        "warm_start_source": warm_source,
        "initial_perturb_range_A": [round(min_disp, 4), round(max_disp, 4)],
        "opt_converged_stage2": conv,
        "opt_steps": [0, n_steps],
        "hess_retries": n_retries,
        "max_force_eV_A": round(max_f_ev, 6),
        "bonds_match_template": bool(bonds_init == bonds_final),
        "bonds_initial": [f"{a}-{b}" for a, b in bonds_init],
        "bonds_final": [f"{a}-{b}" for a, b in bonds_final],
        "dihedrals_deg": dihedral_info,
        "basis_opt": basis_opt,
        "method_opt_hess": f"DF-B3LYP/{basis_opt} + IEF-PCM(eps={EPS_WATER_298}, leb={OPT_LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, {DF_AUXBASIS})",
        "method_sp": (
            f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps={EPS_WATER_298}, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, {DF_AUXBASIS})"
            if is_anion
            else (
                f"DF-B3LYP/def2-TZVP (+ def2-TZVPD) + IEF-PCM(eps={EPS_WATER_298}, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, {DF_AUXBASIS})"
                if need_tzvpd
                else f"DF-B3LYP/def2-TZVP + IEF-PCM(eps={EPS_WATER_298}, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, {DF_AUXBASIS})"
            )
        ),
        "symmetry_pyscf_flag": False,
        "E_opt_ha": e_opt_ha,
        "E_svp_ha": e_opt_ha if basis_opt == "def2-SVP" else None,
        "E_svpd_ha": e_opt_ha if basis_opt == "def2-SVPD" else None,
        "E_tzvp_ha": e_tzvp_ha,
        "E_tzvpd_ha": e_tzvpd_ha,
        "dipole_opt_debye": round(dip_opt, 4),
        "dipole_tzvp_debye": dip_tzvp,
        "dipole_tzvpd_debye": dip_tzvpd,
        "n_imag": int(n_imag),
        "n_imag_strict_1cm1": int(n_imag_strict),
        "n_real_modes": len(freqs_real_cm1),
        "freqs_imag_cm1": freqs_imag_cm1,
        "freqs_real_min5_cm1": freqs_real_cm1[:5],
        "freqs_real_max3_cm1": freqs_real_cm1[-3:],
        "freq_au_real": [round(float(np.real(f)), 8) for f in freq_au if abs(float(np.imag(f))) <= 1e-12 and float(np.real(f)) > 0.0],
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

    def _conc_shift_kcal(stoich: Dict[str, int], T_K: float, h2o_M: float, solute_M: float, pH: float) -> float:
        oh_m = oh_conc_M(pH, T_K)
        total = 0.0
        for sp, nu in stoich.items():
            if sp == "H2O":
                c = h2o_M
            elif sp in ("OH_minus", "OH_minus_SVPD"):
                c = oh_m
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
        all_n_imag_0 = True
        has_anion = False
        for sp, nu in stoich.items():
            v = valleys[sp]
            for el, cnt in v["formula_counts"].items():
                elem_sum[el] += nu * cnt
            q_sum += nu * int(v["charge"])
            if v["charge"] != 0 or v.get("basis_opt") == "def2-SVPD":
                has_anion = True
            if v["n_imag"] != 0:
                all_n_imag_0 = False
        atoms_ok = all(val == 0 for val in elem_sum.values())
        charge_ok = (q_sum == 0)
        spin_ok = check_spin_conservation(stoich, valleys)
        balanced = bool(atoms_ok and charge_ok and spin_ok)
        if not balanced:
            balance_errors += 1

        # Strictly basis-balanced SP level selection: TZVPD for all anion reactions (and whenever all species have TZVPD)
        all_have_tzvpd = all(valleys[sp].get("E_tzvpd_ha") is not None for sp in stoich)
        all_have_tzvp = all(valleys[sp].get("E_tzvp_ha") is not None for sp in stoich)
        if has_anion:
            if not all_have_tzvpd:
                raise RuntimeError(f"Unbalanced anion basis in {rxn['id']}: missing def2-TZVPD SP on a reaction partner!")
            sp_level = "def2-TZVPD"
            g_key = "G_tzvpd_1M_sigma_ideal_ha"
            g_raw_key = "G_tzvpd_1M_raw_ha"
            e_key = "E_tzvpd_ha"
        elif all_have_tzvp:
            sp_level = "def2-TZVP"
            g_key = "G_tzvp_1M_sigma_ideal_ha"
            g_raw_key = "G_tzvp_1M_raw_ha"
            e_key = "E_tzvp_ha"
        else:
            raise RuntimeError(f"Missing SP energies in {rxn['id']}")

        def _dG(field_top: str, field_key: str) -> float:
            return sum(float(nu) * float(valleys[sp][field_top][field_key]) for sp, nu in stoich.items()) * HA_TO_KCAL_MOL

        dE_sp = sum(float(nu) * float(valleys[sp][e_key]) for sp, nu in stoich.items()) * HA_TO_KCAL_MOL
        dE_tzvpd = (
            sum(float(nu) * float(valleys[sp]["E_tzvpd_ha"]) for sp, nu in stoich.items()) * HA_TO_KCAL_MOL
            if all_have_tzvpd
            else None
        )

        dG_1M_rrho_raw = _dG("thermo_298K_rrho", g_raw_key)
        dG_1M_rrho_sig = _dG("thermo_298K_rrho", g_key)
        dG_1M_qrrho_raw = _dG("thermo_298K_qrrho", g_raw_key)
        dG_1M_qrrho_sig = _dG("thermo_298K_qrrho", g_key)
        dG_1M_353_qrrho_sig = _dG("thermo_353K_qrrho", g_key)

        nu_h2o = stoich.get("H2O", 0)
        shift_h2o_298 = float(nu_h2o) * R_KCAL_MOL_K * 298.15 * math.log(BULK_WATER_M)
        shift_pH7_298 = _conc_shift_kcal(stoich, 298.15, BULK_WATER_M, 0.1, 7.0)
        shift_pH10_298 = _conc_shift_kcal(stoich, 298.15, BULK_WATER_M, 0.1, 10.0)
        shift_pH7_353 = _conc_shift_kcal(stoich, 353.15, BULK_WATER_M, 0.1, 7.0)
        shift_pH10_353 = _conc_shift_kcal(stoich, 353.15, BULK_WATER_M, 0.1, 10.0)

        results.append({
            "id": rxn["id"],
            "category": rxn["category"],
            "label": rxn["label"],
            "stoich": stoich,
            "nu_H2O": nu_h2o,
            "has_anion": has_anion,
            "sp_basis_balanced": sp_level,
            "balanced": balanced,
            "atoms_ok": atoms_ok,
            "charge_ok": charge_ok,
            "spin_ok": spin_ok,
            "all_endpoints_n_imag_0": all_n_imag_0,
            "dE_sp_kcal_mol": round(dE_sp, 4),
            "dE_tzvpd_kcal_mol": round(dE_tzvpd, 4) if dE_tzvpd is not None else None,
            "dG_1M_rrho_298K_kcal_mol": round(dG_1M_rrho_raw, 4),
            "dG_1M_rrho_sigma_ideal_298K_kcal_mol": round(dG_1M_rrho_sig, 4),
            "dG_1M_qrrho_298K_kcal_mol": round(dG_1M_qrrho_raw, 4),
            "dG_1M_qrrho_sigma_ideal_298K_kcal_mol": round(dG_1M_qrrho_sig, 4),
            "dG_box_H2O_55p5M_qrrho_298K_kcal_mol": round(dG_1M_qrrho_sig + shift_h2o_298, 4),
            "dG_box_0p1M_pH7_qrrho_298K_kcal_mol": round(dG_1M_qrrho_sig + shift_pH7_298, 4),
            "dG_box_0p1M_pH10_qrrho_298K_kcal_mol": round(dG_1M_qrrho_sig + shift_pH10_298, 4),
            "dG_1M_qrrho_sigma_ideal_353K_kcal_mol": round(dG_1M_353_qrrho_sig, 4),
            "dG_box_0p1M_pH7_qrrho_353K_kcal_mol": round(dG_1M_353_qrrho_sig + shift_pH7_353, 4),
            "dG_box_0p1M_pH10_qrrho_353K_kcal_mol": round(dG_1M_353_qrrho_sig + shift_pH10_353, 4),
            "oh_M_353K_pH10_used": round(oh_conc_M(10.0, 353.15), 8),
            "shift_H2O_55p5M_kcal_mol": round(shift_h2o_298, 4),
            "note_353K_eps": f"Reuses eps={EPS_WATER_298} PCM energy at 353.15 K (actual water eps(353K)~{EPS_WATER_353_NOTE}); pKw(353.15K)={PKW_353}.",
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
        "schema_version": "2.0",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "sprint": 2,
        "expert_id": "quantum_chemist",
        "safdi_fixes_applied": ["BUG-R4-01", "BUG-R4-04", "BUG-R4-05", "BUG-R4-06"],
        "method_neutral_opt_hess": f"DF-B3LYP/def2-SVP + IEF-PCM(eps={EPS_WATER_298}, leb={OPT_LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, {DF_AUXBASIS})",
        "method_anion_opt_hess": f"DF-B3LYP/def2-SVPD + IEF-PCM(eps={EPS_WATER_298}, leb={OPT_LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, {DF_AUXBASIS})",
        "method_sp": f"DF-B3LYP/def2-TZVP (neutrals) & def2-TZVPD (ALL anions + neutral partners) + IEF-PCM(eps={EPS_WATER_298}, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, {DF_AUXBASIS})",
        "thermo_engine": "pyscf.hessian.thermo.harmonic_analysis(freq_au) + pyscf.hessian.thermo.thermo() [positive real freqs filtered]",
        "symmetry_flag": False,
        "dipole_origin": "center_of_mass",
        "pKw_298K": PKW_298,
        "pKw_353K": PKW_353,
        "oh_M_pH10_353K": round(oh_conc_M(10.0, 353.15), 8),
        "declared_assumptions": [
            f"IEF-PCM eps={EPS_WATER_298} (298.15 K water) is reused at 353.15 K; actual liquid water dielectric at 353.15 K is ~{EPS_WATER_353_NOTE} (BUG-R4-01 disclosed).",
            f"353.15 K alkaline box uses Marshall & Franck pKw(353.15 K)={PKW_353}: [OH-](pH 10)=2.5119e-3 M, [OH-](pH 7)=2.5119e-6 M (pure neutral pH=6.30).",
            "Bare-anion continuum IEF-PCM lacks explicit first-shell OH-(H2O)3 H-bonds; do NOT treat bare-OH- continuum pKa directly as experimental pKa.",
            "Reused 6 verified Sprint 1 neutral valleys (H2O, HCN, CH2O, HCOOH, HN_CHOH, CH3OH) for opt/Hess, COM-centered, and refreshed all SPs at grid_level=3, lebedev_order=17, auxbasis=def2-universal-jkfit.",
        ],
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
    rxn_map = {r["id"]: r for r in rxns}

    key_findings = [
        f"Patched BUG-R4-01 (pKw=12.60 at 353.15 K + eps=78.4 vs ~60.9 disclosure), BUG-R4-04 (auxbasis=def2-universal-jkfit, grid=2/leb=17 opt/Hess, grid=3/leb=17 SP, COM dipoles), BUG-R4-05 (Clebsch-Gordan spin check), and BUG-R4-06 (basis-shift labels).",
        f"Completed {n_tot} species ({n_ok}/{n_tot} verified N_imag=0) with mandatory def2-SVPD/TZVPD anion basis gate and balanced def2-TZVPD SPs on neutral partners.",
        f"Evaluated {len(rxns)} balanced reactions with {bal_err} atom/charge/spin balance errors.",
    ]
    for rid in ("F_net_C2_plus_2CH2O", "R_cannizzaro_alkaline", "R_formic_deprot", "R_deprot_C2", "R_aldol_C2_CH2O", "R_retro_aldol_erythrose", "R_strecker_cyanohydrin", "R_hcn_hydrolysis_net", "R_dehydr_gly_methylglyoxal"):
        if rid in rxn_map:
            r = rxn_map[rid]
            key_findings.append(
                f"{rid} [{r['sp_basis_balanced']}]: dG_1M(298K)={r['dG_1M_qrrho_sigma_ideal_298K_kcal_mol']:+.2f}, "
                f"dG_box(pH10,298K)={r['dG_box_0p1M_pH10_qrrho_298K_kcal_mol']:+.2f}, "
                f"dG_box(pH10,353K,pKw12.6)={r['dG_box_0p1M_pH10_qrrho_353K_kcal_mol']:+.2f} kcal/mol."
            )
    if non_zero:
        key_findings.append(f"Non-zero imag species flagged: {', '.join(non_zero)}.")
    if pending:
        key_findings.append(f"Pending species deferred due to wall-clock budget: {', '.join(pending)}.")

    brief = {
        "sprint": 2,
        "rung": 4,
        "expert_id": "quantum_chemist",
        "verdict": "PASS" if (bal_err == 0 and not non_zero and n_ok >= 14) else ("PARTIAL_PASS" if bal_err == 0 else "WARN"),
        "key_findings": key_findings,
        "quantitative_receipts": {
            "species_completed": n_tot,
            "valleys_verified_n_imag_0": n_ok,
            "non_zero_imag_species": non_zero,
            "reactions_evaluated": len(rxns),
            "balance_errors": bal_err,
            "pending_species": pending,
            "pKw_353K_used": PKW_353,
            "oh_M_pH10_353K": round(oh_conc_M(10.0, 353.15), 8),
            "key_dG_1M_298K_kcal_mol": {r["id"]: r["dG_1M_qrrho_sigma_ideal_298K_kcal_mol"] for r in rxns},
            "artifact_json": "results/rung4_self_copying_loop/sprint2_formose_valleys.json",
        },
        "declared_assumptions": [
            "Strictly single-threaded PySCF (OMP/MKL/OPENBLAS=1, lib.num_threads(1)) with symmetry=False",
            f"Anions: DF-B3LYP/def2-SVPD opt/Hess (g={OPT_GRID_LEVEL}, leb={OPT_LEBEDEV_ORDER}, {DF_AUXBASIS}) + def2-TZVPD SP (g={SP_GRID_LEVEL}, leb={SP_LEBEDEV_ORDER})",
            f"Neutrals: DF-B3LYP/def2-SVP opt/Hess (g={OPT_GRID_LEVEL}, leb={OPT_LEBEDEV_ORDER}, {DF_AUXBASIS}) + def2-TZVP SP (+ def2-TZVPD SP on anion partners)",
            f"IEF-PCM eps={EPS_WATER_298} reused at 353.15 K vs actual ~{EPS_WATER_353_NOTE}; pKw(353.15 K)={PKW_353}",
            "COM-centered coordinates for all dipoles; strict Clebsch-Gordan spin conservation",
        ],
        "risks_or_tar_warnings": [
            "Bare-anion continuum IEF-PCM still omits explicit first-shell OH-(H2O)3 H-bonds; use explicit microsolvation for kinetic pKa/barriers.",
            "Strongly downhill Cannizzaro, Strecker, HCN hydrolysis, and dehydration sinks compete against net 2 CH2O -> glycolaldehyde.",
        ],
        "next_sprint_handoff": "Feed Sprint 2 verified valleys + Sprint 2 CCSD(T) benchmarks into Sprint 3 ODE and TS/IRC microsolvated barrier completions.",
    }
    with open(BOARD_JSON, "w", encoding="utf-8") as f:
        json.dump(brief, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-budget-s", type=float, default=520.0, help="Soft wall-clock budget in seconds.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing sprint2_formose_valleys.json.")
    parser.add_argument("--only", nargs="*", default=None, help="Run only named species.")
    parser.add_argument("--skip-existing-valleys", action="store_true", help="Skip species already present.")
    args = parser.parse_args()

    wall_start = time.time()
    s1_valleys: Dict[str, Dict[str, Any]] = {}
    if SPRINT1_JSON.exists():
        s1_valleys = json.loads(SPRINT1_JSON.read_text(encoding="utf-8")).get("valleys", {})

    valleys: Dict[str, Dict[str, Any]] = {}
    if args.resume and OUTPUT_JSON.exists():
        valleys = dict(json.loads(OUTPUT_JSON.read_text(encoding="utf-8")).get("valleys", {}))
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
        n_est = spec["builder"]()[1].shape[0]
        is_reuse = bool(spec.get("reuse_s1") and spec["reuse_s1"] in s1_valleys)
        if is_reuse:
            min_needed = 10.0
        elif spec.get("basis_opt") == "def2-SVPD" and n_est >= 12:
            min_needed = 240.0
        elif n_est >= 15:
            min_needed = 160.0
        elif n_est >= 12:
            min_needed = 100.0
        elif spec.get("basis_opt") == "def2-SVPD":
            min_needed = 60.0
        else:
            min_needed = 35.0
        if elapsed > 0 and (args.time_budget_s - elapsed) < min_needed:
            print(f"[BUDGET] Stopping before {name} (n={n_est}, elapsed={elapsed:.1f}s, budget={args.time_budget_s:.1f}s)", flush=True)
            break

        print(f"[RUN] {name} (n={n_est}, q={spec['charge']}, basis={spec.get('basis_opt', 'def2-SVP')}, reuse={is_reuse}, elapsed={elapsed:.1f}s)", flush=True)
        if is_reuse:
            res = reuse_s1_neutral_valley(spec, s1_valleys)
        else:
            res = optimize_and_verify_species(spec, s1_valleys)
        valleys[name] = res
        pending = [s["name"] for s in SPECIES_SPECS if s["name"] not in valleys]
        rxns, bal_err = save_checkpoint(valleys, pending, wall_start)
        print(
            f"[DONE] {name}: N_imag={res['n_imag']} (strict={res['n_imag_strict_1cm1']}) "
            f"min_f={res['freqs_real_min5_cm1'][0] if res['freqs_real_min5_cm1'] else None} "
            f"sig={res['sigma_pyscf']}/{res['sigma_ideal']} dip_opt={res.get('dipole_opt_debye')} "
            f"E_TZVP={res['E_tzvp_ha']} E_TZVPD={res['E_tzvpd_ha']} "
            f"wall={res['total_wall_s']:.1f}s (hess={res.get('hess_wall_s', 0.0):.1f}s)",
            flush=True,
        )

    rxns, bal_err = save_checkpoint(valleys, pending, wall_start)
    write_board_brief(valleys, rxns, bal_err, pending)
    print(f"[SUMMARY] completed={len(valleys)} verified_N0={sum(1 for v in valleys.values() if v['n_imag']==0)} rxns={len(rxns)} bal_err={bal_err} pending={pending} total_wall={time.time()-wall_start:.1f}s", flush=True)
    for r in rxns:
        print(
            f"  RXN {r['id']:28s} [{r['sp_basis_balanced']:10s}] bal={r['balanced']} "
            f"dG_1M={r['dG_1M_qrrho_sigma_ideal_298K_kcal_mol']:+8.2f} "
            f"pH7_298={r['dG_box_0p1M_pH7_qrrho_298K_kcal_mol']:+8.2f} "
            f"pH10_298={r['dG_box_0p1M_pH10_qrrho_298K_kcal_mol']:+8.2f} "
            f"pH10_353={r['dG_box_0p1M_pH10_qrrho_353K_kcal_mol']:+8.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

