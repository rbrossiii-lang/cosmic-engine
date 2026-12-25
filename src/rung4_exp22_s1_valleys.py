#!/usr/bin/env python3
"""Rung 4 Sprint 1 (exp22) — [SME-1] Uniform N_imag=0 Quantum Valley Library.

Builds the complete, uniform, DF-B3LYP + IEF-PCM quantum valley library for Rung 4's
11-reaction formose (1 -> 2) vs. HCN hydrolysis vs. Strecker vs. Cannizzaro vs.
methylglyoxal-tar network, strictly importing shared primitives from `src/quantum_core.py`:
  - Neutrals: def2-SVP opt + analytical Hessian (N_imag = 0), def2-TZVP SP at eps=78.4 & 60.9
    (plus balanced def2-SVPD & def2-TZVPD SPs for neutral partners in anion reactions).
  - Anions (charge < 0): mandatory diffuse def2-SVPD opt + analytical Hessian (N_imag = 0),
    def2-TZVPD SP at eps=78.4 & 60.9 (plus def2-SVPD eps=60.9 SP for spread disclosure).
  - Zero empirical force fields, zero biology lookup tables, zero hardcoded machine paths.
  - Strict single-core budget (`OMP/OPENBLAS/MKL=1`, `mol.max_memory=3000`).
"""

from __future__ import annotations

import os

# Must precede numpy/pyscf imports to enforce 1-core, 3 GB memory cap.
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
from ase.data import atomic_numbers, covalent_radii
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
SPRINT2_VALLEYS_JSON = RESULTS_DIR / "sprint2_formose_valleys.json"
GA_CKPT_JSON = CKPT_DIR / "monomer_glycolaldehyde.json"
GA_ENOLATE_CKPT_JSON = CKPT_DIR / "monomer_glycolaldehyde_enolate.json"
OUT_JSON = RESULTS_DIR / "exp22_s1_valleys.json"
BOARD_JSON = BOARD_DIR / "sprint1_quantum_chemist.json"

# Physical constants from PySCF NIST module
HA_TO_KCAL_MOL = float(nist.HARTREE2J * nist.AVOGADRO / 4184.0)
HA_PER_BOHR_TO_EV_PER_ANG = float(nist.HARTREE2EV / nist.BOHR)
R_KCAL_MOL_K = float(nist.BOLTZMANN * nist.AVOGADRO / 4184.0)
R_L_ATM_MOL_K = float(nist.BOLTZMANN * nist.AVOGADRO / 101.325)
AU2HZ = (nist.HARTREE2J / (nist.ATOMIC_MASS * nist.BOHR_SI ** 2)) ** 0.5 / (2.0 * math.pi)
CM1_PER_FREQ_AU = float(AU2HZ / nist.LIGHT_SPEED_SI * 1e-2)  # ~5140.487143 cm^-1 per PySCF freq_au

EPS_298 = water_dielectric_ref(298.15)  # 78.40
EPS_353 = water_dielectric_ref(353.15)  # 60.90
PKW_298 = water_pkw(298.15)  # 14.00
PKW_353 = water_pkw(353.15)  # 12.60
BULK_WATER_M = 55.5
P_STD_ATM = 1.0
P_STD_PA = 101325.0
DF_AUX = "def2-universal-jkfit"
MAX_MEM_MB = 3000

# Neutral molecules that also participate in anion reactions (require SVPD + TZVPD SPs).
ANION_PARTNER_NEUTRALS = {
    "H2O",
    "CH2O",
    "HCOOH",
    "CH3OH",
    "CH2_OH_2",
    "glycolaldehyde",
    "Z_enediol",
    "DHA",
    "glyceraldehyde",
    "erythrulose",
}


# ---------------------------------------------------------------------------
# Internal-coordinate 3D builders (basic VSEPR geometry; scrambled >= 0.15 A)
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
    dihedral_deg: float,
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


def _make_ch3o_minus() -> Tuple[List[str], np.ndarray]:
    c = np.array([0.0, 0.0, 0.0])
    o = np.array([1.36, 0.0, 0.0])
    ang = math.radians(111.0)
    hs = [
        c + 1.11 * np.array([math.cos(ang), math.sin(ang) * math.cos(math.radians(120 * k)),
                             math.sin(ang) * math.sin(math.radians(120 * k))])
        for k in range(3)
    ]
    return ["C", "O", "H", "H", "H"], np.array([c, o, hs[0], hs[1], hs[2]])


def _make_hconh2() -> Tuple[List[str], np.ndarray]:
    c = np.array([0.0, 0.0, 0.0])
    o = np.array([1.22, 0.0, 0.0])
    a = math.radians(124.5)
    n = c + 1.36 * np.array([math.cos(a), math.sin(a), 0.0])
    hc = _trigonal_h(c, o, n, 1.10)
    hn1 = _place_atom(o, c, n, 1.01, 120.0, 0.0)
    hn2 = _place_atom(o, c, n, 1.01, 120.0, 180.0)
    return ["C", "O", "N", "H", "H", "H"], np.array([c, o, n, hc, hn1, hn2])


def _make_ch2_oh_2() -> Tuple[List[str], np.ndarray]:
    c = np.array([0.0, 0.0, 0.0])
    o1 = np.array([1.41, 0.0, 0.0])
    a = math.radians(111.0)
    o2 = c + 1.41 * np.array([math.cos(a), math.sin(a), 0.0])
    h1, h2 = _tetrahedral_pair(c, o1, o2, 1.09, 54.5)
    ho1 = _place_atom(o2, c, o1, 0.96, 108.0, 65.0)
    ho2 = _place_atom(o1, c, o2, 0.96, 108.0, 65.0)
    return ["C", "O", "O", "H", "H", "H", "H"], np.array([c, o1, o2, h1, h2, ho1, ho2])


def _make_hoch2cn() -> Tuple[List[str], np.ndarray]:
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([1.47, 0.0, 0.0])
    n = np.array([2.63, 0.0, 0.0])
    a = math.radians(111.0)
    o = c1 + 1.42 * np.array([math.cos(a), math.sin(a), 0.0])
    h1, h2 = _tetrahedral_pair(c1, c2, o, 1.09, 54.5)
    ho = _place_atom(c2, c1, o, 0.96, 108.5, 180.0)
    return ["C", "C", "N", "O", "H", "H", "H"], np.array([c1, c2, n, o, h1, h2, ho])


def _make_glycolaldehyde_enolate() -> Tuple[List[str], np.ndarray]:
    c1 = np.array([0.0, 0.0, 0.0])
    c2 = np.array([1.37, 0.0, 0.0])
    a = math.radians(125.0)
    o1 = c1 + 1.28 * np.array([math.cos(a), math.sin(a), 0.0])
    o2 = _place_atom(o1, c1, c2, 1.38, 122.0, 0.0)
    h1 = _trigonal_h(c1, c2, o1, 1.10)
    h2 = _trigonal_h(c2, c1, o2, 1.09)
    ho2 = _place_atom(c1, c2, o2, 0.99, 103.0, 0.0)
    return ["C", "C", "O", "O", "H", "H", "H"], np.array([c1, c2, o1, o2, h1, h2, ho2])


def _make_z_enediol() -> Tuple[List[str], np.ndarray]:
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


def _make_erythrulose() -> Tuple[List[str], np.ndarray]:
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


def _make_c3_enolate() -> Tuple[List[str], np.ndarray]:
    # [HOCH=C(O-)-CH2OH] (C3H5O3-, 11 atoms, charge=-1)
    c1 = np.array([0.0, 0.0, 0.0])  # =CHOH
    c2 = np.array([1.37, 0.0, 0.0])  # =C(O-)-
    a = math.radians(123.0)
    o1 = c1 + 1.38 * np.array([math.cos(a), math.sin(a), 0.0])
    o2 = _place_atom(o1, c1, c2, 1.28, 123.0, 0.0)
    c3 = _place_atom(o1, c1, c2, 1.51, 119.0, 180.0)
    o3 = _place_atom(c1, c2, c3, 1.43, 111.0, -60.0)
    h1 = _trigonal_h(c1, c2, o1, 1.09)
    h3a, h3b = _tetrahedral_pair(c3, c2, o3, 1.10, 54.0)
    ho1 = _place_atom(c2, c1, o1, 0.99, 103.0, 0.0)  # H-bond to O2-
    ho3 = _place_atom(c2, c3, o3, 0.97, 107.0, 180.0)
    return ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H"], np.array(
        [c1, c2, c3, o1, o2, o3, h1, h3a, h3b, ho1, ho3]
    )


def perturb_3d(coords: np.ndarray, seed: int, r_min: float = 0.15, r_max: float = 0.22) -> np.ndarray:
    """Apply deterministic >=0.15 A random 3D spherical perturbation to break all symmetry."""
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


def _set_mem(mf: Any, max_mem_mb: int = MAX_MEM_MB) -> Any:
    mf.mol.max_memory = int(max_mem_mb)
    return mf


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
) -> Tuple[float, Dict[str, Any], Optional[np.ndarray]]:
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
    return float(mf.e_tot), dip, mf.make_rdm1()


# ---------------------------------------------------------------------------
# ASE Calculator wrapper using quantum_core.build_df_solvent_mf with dm0 cache
# ---------------------------------------------------------------------------
def _make_df_pcm_calc(
    basis: str, charge: int, spin: int, eps: float, grid_level: int, lebedev_order: int, conv_tol: float
):
    from ase.calculators.calculator import Calculator, all_changes

    class _Calc(Calculator):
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
                raise RuntimeError(f"SCF failed during BFGS for basis={basis}, q={charge}")
            self._dm = mf.make_rdm1()
            self.results["energy"] = float(mf.e_tot) * float(nist.HARTREE2EV)
            if "forces" in properties:
                gobj = mf.nuc_grad_method()
                gobj.verbose = 0
                grad = np.asarray(gobj.kernel(), dtype=float)
                self.results["forces"] = -grad * HA_PER_BOHR_TO_EV_PER_ANG

    return _Calc()


def _hf_321g_preopt(symbols: Sequence[str], coords_ang: np.ndarray, charge: int, spin: int, steps: int = 35) -> np.ndarray:
    """Fast HF/3-21G gas pre-relaxation for large neutral skeletons (>=8 atoms) from scrambled coords."""
    from ase.calculators.calculator import Calculator, all_changes

    class _HFCalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self._dm = None

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            mol = gto.M(
                atom=[(s, tuple(float(x) for x in xyz)) for s, xyz in zip(atoms.get_chemical_symbols(), atoms.get_positions())],
                basis="3-21g",
                charge=charge,
                spin=spin,
                unit="Angstrom",
                symmetry=False,
                max_memory=MAX_MEM_MB,
                verbose=0,
            )
            mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
            mf.max_cycle = 100
            mf.conv_tol = 1e-7
            mf.verbose = 0
            mf.kernel(dm0=self._dm)
            if not mf.converged:
                mf.kernel()
            self._dm = mf.make_rdm1()
            self.results["energy"] = float(mf.e_tot) * float(nist.HARTREE2EV)
            if "forces" in properties:
                g = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
                self.results["forces"] = -g * HA_PER_BOHR_TO_EV_PER_ANG

    at = Atoms(symbols=list(symbols), positions=np.asarray(coords_ang, dtype=float))
    at.calc = _HFCalc()
    opt = BFGS(at, logfile=None, maxstep=0.18)
    opt.run(fmax=0.05, steps=steps)
    return at.get_positions()


def _extract_modes(mol: gto.Mole, hess_2d: np.ndarray) -> Tuple[List[float], List[float], int, List[float]]:
    h4 = hess_2d_to_4d(hess_2d, mol.natm)
    har = pyscf_thermo.harmonic_analysis(mol, h4)
    freq_au_pos, _ = filter_positive_real_freqs_au(har["freq_au"])
    raw_cm = har["freq_wavenumber"]
    freqs_cm1: List[float] = []
    imag_cm1: List[float] = []
    for f in raw_cm:
        if abs(float(np.imag(f))) > 1e-6:
            val = -abs(float(np.imag(f)))
            freqs_cm1.append(round(val, 2))
            if val < -1.0:
                imag_cm1.append(round(val, 2))
        else:
            val = float(np.real(f))
            freqs_cm1.append(round(val, 2))
            if val < -1.0:
                imag_cm1.append(round(val, 2))
    return freqs_cm1, imag_cm1, len(imag_cm1), [float(x) for x in freq_au_pos]


def _center_com(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    from ase.data import atomic_masses
    masses = np.array([atomic_masses[atomic_numbers[s]] for s in symbols], dtype=float)
    return np.asarray(coords_ang, dtype=float) - np.average(coords_ang, axis=0, weights=masses)


# ---------------------------------------------------------------------------
# Tier 0: Reuse verified Sprint 2 & GA checkpoint geometries, add eps=60.9 & SVPD SPs
# ---------------------------------------------------------------------------
def build_tier0_species(name: str, s2_valleys: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    key_map = {
        "H2O": "H2O",
        "CH2O": "CH2O",
        "HCN": "HCN",
        "HCOOH": "HCOOH",
        "CH3OH": "CH3OH",
        "HN_CHOH": "HN_CHOH",
        "OH_minus": "OH_minus_SVPD",
        "HCOO_minus": "HCOO_minus_SVPD",
        "CH2_OH_O_minus": "CH2(OH)O_minus_SVPD",
    }
    if name == "glycolaldehyde":
        ck = json.load(open(GA_CKPT_JSON))
        syms = ck["symbols"]
        coords = _center_com(syms, np.asarray(ck["coords_ang"], dtype=float))
        charge = int(ck["charge"])
        spin = int(ck["spin"])
        opt_basis, sp_basis = choose_basis_for_charge(charge)
        assert opt_basis == ck["basis"]
        e_opt = float(ck["energy_ha_svp"])
        freqs_cm1 = [float(x) for x in ck["freqs_cm1"]]
        freq_au_pos = [f / CM1_PER_FREQ_AU for f in freqs_cm1 if f > 0.0]
        n_imag = int(ck["n_imag"])
        sigma_ideal = 1
        source = "promoted_from_checkpoints/monomer_glycolaldehyde.json"
        e_tzvp_78, dip_sp, dm_tzvp = _sp_with_dipole(syms, coords, "def2-TZVP", charge, spin, EPS_298)
        e_tzvp_60, _, _ = _sp_with_dipole(syms, coords, "def2-TZVP", charge, spin, EPS_353, dm0=dm_tzvp)
        e_svpd_78, _, dm_svpd = _sp_with_dipole(syms, coords, "def2-SVPD", charge, spin, EPS_298)
        e_svpd_60, _, _ = _sp_with_dipole(syms, coords, "def2-SVPD", charge, spin, EPS_353, dm0=dm_svpd)
        e_tzvpd_78, _, dm_tzvpd = _sp_with_dipole(syms, coords, "def2-TZVPD", charge, spin, EPS_298)
        e_tzvpd_60, _, _ = _sp_with_dipole(syms, coords, "def2-TZVPD", charge, spin, EPS_353, dm0=dm_tzvpd)
        max_f = float(ck.get("max_force_eV_A", 0.0))
        leb_opt = int(ck.get("lebedev_order", 11))
        grid_opt = int(ck.get("grid_level", 3))
        group = "formose_C2_seed"
    else:
        s2 = s2_valleys[key_map[name]]
        syms = s2["symbols"]
        coords = _center_com(syms, np.asarray(s2["coords_ang"], dtype=float))
        charge = int(s2["charge"])
        spin = int(s2["spin"])
        opt_basis, sp_basis = choose_basis_for_charge(charge)
        e_opt = float(s2["E_opt_ha"])
        freq_au_pos = [float(x) for x in s2["freq_au_real"]]
        freqs_cm1 = [round(f * CM1_PER_FREQ_AU, 2) for f in freq_au_pos]
        n_imag = int(s2["n_imag"])
        sigma_ideal = int(s2.get("sigma_ideal", 1))
        source = f"reused_opt_hess_from_sprint2_formose_valleys.json[{key_map[name]}]"
        max_f = float(s2.get("max_force_eV_A", 0.0))
        leb_opt = 17 if charge < 0 else 11
        grid_opt = 2 if charge < 0 else 3
        group = str(s2.get("group", "anchor"))

        e_tzvp_78 = s2.get("E_tzvp_ha") if charge == 0 else None
        e_tzvpd_78 = s2.get("E_tzvpd_ha")
        e_svpd_78 = e_opt if charge < 0 else None
        e_svpd_60 = None
        e_tzvp_60 = None
        e_tzvpd_60 = None
        dip_sp = None

        if charge < 0:
            # Verify COM dipole + eps=60.9 at both SVPD and TZVPD
            e_svpd_78_chk, dip_sp, dm_svpd = _sp_with_dipole(syms, coords, "def2-SVPD", charge, spin, EPS_298, grid_level=2, lebedev_order=17)
            e_svpd_60, _, _ = _sp_with_dipole(syms, coords, "def2-SVPD", charge, spin, EPS_353, grid_level=2, lebedev_order=17, dm0=dm_svpd)
            # Keep E_opt consistent with sprint2 opt_hess while recording SP check
            e_svpd_78 = float(e_opt)
            e_tzvpd_78, dip_tz, dm_tz = _sp_with_dipole(syms, coords, "def2-TZVPD", charge, spin, EPS_298)
            e_tzvpd_60, _, _ = _sp_with_dipole(syms, coords, "def2-TZVPD", charge, spin, EPS_353, dm0=dm_tz)
            dip_sp = dip_tz
        else:
            e_tzvp_78, dip_sp, dm_tz = _sp_with_dipole(syms, coords, "def2-TZVP", charge, spin, EPS_298)
            e_tzvp_60, _, _ = _sp_with_dipole(syms, coords, "def2-TZVP", charge, spin, EPS_353, dm0=dm_tz)
            if name in ANION_PARTNER_NEUTRALS:
                e_svpd_78, _, dm_svpd = _sp_with_dipole(syms, coords, "def2-SVPD", charge, spin, EPS_298, grid_level=2, lebedev_order=17)
                e_svpd_60, _, _ = _sp_with_dipole(syms, coords, "def2-SVPD", charge, spin, EPS_353, grid_level=2, lebedev_order=17, dm0=dm_svpd)
                e_tzvpd_78, _, dm_tzd = _sp_with_dipole(syms, coords, "def2-TZVPD", charge, spin, EPS_298)
                e_tzvpd_60, _, _ = _sp_with_dipole(syms, coords, "def2-TZVPD", charge, spin, EPS_353, dm0=dm_tzd)

    th_298 = _thermo_from_freq_au(
        syms, coords, e_opt, freq_au_pos, opt_basis, charge, spin, 298.15, sigma_ideal,
        E_tzvp_ha=e_tzvp_78, E_tzvpd_ha=e_tzvpd_78, E_svpd_ha=e_svpd_78,
    )
    th_353 = _thermo_from_freq_au(
        syms, coords, e_opt, freq_au_pos, opt_basis, charge, spin, 353.15, sigma_ideal,
        E_tzvp_ha=e_tzvp_78, E_tzvpd_ha=e_tzvpd_78,
        E_tzvp_eps60p9_ha=e_tzvp_60, E_tzvpd_eps60p9_ha=e_tzvpd_60,
        E_svpd_ha=e_svpd_78, E_svpd_eps60p9_ha=e_svpd_60,
    )
    spread_ha = (float(e_tzvpd_78) - float(e_svpd_78)) if (e_tzvpd_78 is not None and e_svpd_78 is not None) else None
    print(f"[TIER0] {name:22s} q={charge:+d} basis={opt_basis}/{sp_basis} n_imag={n_imag} wall={time.time()-t0:.1f}s", flush=True)
    return {
        "name": name,
        "role": "valley",
        "group": group,
        "formula_counts": formula_counts(syms),
        "n_atoms": len(syms),
        "n_electrons": sum(atomic_numbers[s] for s in syms) - charge,
        "charge": charge,
        "spin": spin,
        "symbols": syms,
        "coords_ang": [[round(float(x), 7) for x in row] for row in coords],
        "opt_basis": opt_basis,
        "sp_basis": sp_basis,
        "grid_level_opt": grid_opt,
        "lebedev_order_opt": leb_opt,
        "symmetry_flag": False,
        "max_force_eV_A": round(max_f, 6),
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
        "n_imag": n_imag,
        "n_real_modes": len(freq_au_pos),
        "dipole": dip_sp,
        "sigma_pyscf": th_298["sigma_pyscf"],
        "sigma_ideal": sigma_ideal,
        "thermo_298K": th_298,
        "thermo_353K": th_353,
        "source": source,
        "wall_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Newly optimized & analytically Hessian-verified valleys
# ---------------------------------------------------------------------------
def optimize_verify_species(spec: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    name = spec["name"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    sigma_ideal = int(spec.get("sigma_ideal", 1))
    opt_basis, sp_basis = choose_basis_for_charge(charge)

    if spec.get("warm_ckpt") and Path(spec["warm_ckpt"]).exists():
        ck = json.load(open(spec["warm_ckpt"]))
        syms = list(ck["symbols"])
        base_coords = np.asarray(ck["coords_ang"], dtype=float)
        src_note = f"perturbed_0.15A_from_{Path(spec['warm_ckpt']).name}"
    else:
        syms, base_coords = spec["builder"]()
        src_note = "vsepr_builder_perturbed_0.15-0.22A"

    expected_bonds = bond_signature(syms, base_coords)
    cur_coords = perturb_3d(base_coords, seed=int(spec["seed"]), r_min=0.15, r_max=0.22)

    opt_leb = 17 if len(syms) <= 6 else 11
    grid_opt = 2

    if charge == 0 and len(syms) >= 8:
        cur_coords = _hf_321g_preopt(syms, cur_coords, charge, spin, steps=40)

    opt_ckpt = CKPT_DIR / f"exp22_opt_{name}.json"
    if opt_ckpt.exists():
        ck_o = json.load(open(opt_ckpt))
        cur_coords = np.asarray(ck_o["coords_ang"], dtype=float)
        n_steps = int(ck_o.get("opt_steps", 0))
        skip_opt0 = True
        print(f"  [{name}] resumed opt coords from {opt_ckpt.name}", flush=True)
    else:
        skip_opt0 = False
        # Fast stage-0 loose DF-B3LYP relaxation to get close before exact grid=2 opt
        at = Atoms(symbols=syms, positions=cur_coords)
        at.calc = _make_df_pcm_calc(opt_basis, charge, spin, EPS_298, grid_level=1, lebedev_order=11, conv_tol=1e-7)
        opt0 = BFGS(at, logfile=None, maxstep=0.16)
        opt0.run(fmax=0.05, steps=20)
        cur_coords = at.get_positions()
        n_steps = int(opt0.nsteps)

    retries = 0
    hess_2d = None
    mf = None
    n_imag = 99
    freqs_cm1: List[float] = []
    freq_au_pos: List[float] = []
    max_f = 99.0

    for attempt in range(3):
        at = Atoms(symbols=syms, positions=cur_coords)
        calc1 = _make_df_pcm_calc(
            opt_basis, charge, spin, EPS_298, grid_level=grid_opt, lebedev_order=opt_leb, conv_tol=1e-8 if attempt == 0 else 1e-9
        )
        at.calc = calc1
        if not (skip_opt0 and attempt == 0):
            fmax_use = 0.008 if attempt == 0 else 0.003
            opt1 = BFGS(at, logfile=None, maxstep=0.12 if attempt == 0 else 0.08)
            opt1.run(fmax=fmax_use, steps=35 if attempt == 0 else 30)
            n_steps += int(opt1.nsteps)
            forces = at.get_forces()
            max_f = float(np.max(np.linalg.norm(forces, axis=1)))
            cur_coords = _center_com(syms, at.get_positions())
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            with open(opt_ckpt, "w", encoding="utf-8") as fh:
                json.dump({"name": name, "coords_ang": cur_coords.tolist(), "opt_steps": n_steps, "max_force_eV_A": max_f, "opt_basis": opt_basis, "opt_leb": opt_leb}, fh, indent=2)
            print(f"  [{name}] opt done steps={n_steps} maxF={max_f:.4f} (ckpt saved)", flush=True)
        else:
            max_f = float(json.load(open(opt_ckpt)).get("max_force_eV_A", 0.0))

        mf = build_df_solvent_mf(
            syms, cur_coords, basis=opt_basis, charge=charge, spin=spin,
            solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9,
            grid_level=grid_opt, lebedev_order=opt_leb, auxbasis=DF_AUX,
            dm0=calc1._dm,
        )
        _set_mem(mf)
        t_h = time.time()
        hobj = mf.Hessian()
        hobj.verbose = 0
        hess_raw = hobj.kernel()
        hess_2d = hess_raw.transpose(0, 2, 1, 3).reshape(3 * len(syms), 3 * len(syms)) if hess_raw.ndim == 4 else np.asarray(hess_raw)
        freqs_cm1, imag_cm1, n_imag, freq_au_pos = _extract_modes(mf.mol, hess_2d)
        print(f"  [{name}] attempt={attempt} steps={n_steps} maxF={max_f:.4f} hess_s={time.time()-t_h:.1f}s n_imag={n_imag} imag={imag_cm1}", flush=True)
        if n_imag == 0:
            break
        retries += 1
        skip_opt0 = False
        # Nudge along imaginary normal mode to roll off symmetry ridge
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

    # Single-point upgrades (grid=3, leb=17, jkfit)
    e_svpd_78 = e_opt if charge < 0 else None
    e_svpd_60 = None
    e_tzvp_78 = None
    e_tzvp_60 = None
    e_tzvpd_78 = None
    e_tzvpd_60 = None
    dip_sp = dip_opt

    if charge < 0:
        e_svpd_60, _, _ = _sp_with_dipole(syms, cur_coords, "def2-SVPD", charge, spin, EPS_353, grid_level=grid_opt, lebedev_order=opt_leb, dm0=mf.make_rdm1())
        e_tzvpd_78, dip_sp, dm_tzd = _sp_with_dipole(syms, cur_coords, "def2-TZVPD", charge, spin, EPS_298)
        e_tzvpd_60, _, _ = _sp_with_dipole(syms, cur_coords, "def2-TZVPD", charge, spin, EPS_353, dm0=dm_tzd)
    else:
        e_tzvp_78, dip_sp, dm_tz = _sp_with_dipole(syms, cur_coords, "def2-TZVP", charge, spin, EPS_298)
        e_tzvp_60, _, _ = _sp_with_dipole(syms, cur_coords, "def2-TZVP", charge, spin, EPS_353, dm0=dm_tz)
        if name in ANION_PARTNER_NEUTRALS:
            e_svpd_78, _, dm_svpd = _sp_with_dipole(syms, cur_coords, "def2-SVPD", charge, spin, EPS_298, grid_level=2, lebedev_order=17)
            e_svpd_60, _, _ = _sp_with_dipole(syms, cur_coords, "def2-SVPD", charge, spin, EPS_353, grid_level=2, lebedev_order=17, dm0=dm_svpd)
            e_tzvpd_78, _, dm_tzd = _sp_with_dipole(syms, cur_coords, "def2-TZVPD", charge, spin, EPS_298)
            e_tzvpd_60, _, _ = _sp_with_dipole(syms, cur_coords, "def2-TZVPD", charge, spin, EPS_353, dm0=dm_tzd)

    # Cross-check native_pyscf_thermo_summary directly against helper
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
    spread_ha = (float(e_tzvpd_78) - float(e_svpd_78)) if (e_tzvpd_78 is not None and e_svpd_78 is not None) else None
    print(
        f"[DONE] {name:22s} q={charge:+d} {opt_basis}/{sp_basis} E_opt={e_opt:.7f} n_imag={n_imag} "
        f"bonds_ok={bonds_match} wall={time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "name": name,
        "role": "valley",
        "group": spec["group"],
        "formula_counts": formula_counts(syms),
        "n_atoms": len(syms),
        "n_electrons": sum(atomic_numbers[s] for s in syms) - charge,
        "charge": charge,
        "spin": spin,
        "symbols": syms,
        "coords_ang": [[round(float(x), 7) for x in row] for row in cur_coords],
        "opt_basis": opt_basis,
        "sp_basis": sp_basis,
        "grid_level_opt": grid_opt,
        "lebedev_order_opt": opt_leb,
        "symmetry_flag": False,
        "opt_steps": n_steps,
        "hess_retries": retries,
        "max_force_eV_A": round(max_f, 6),
        "bonds_match_template": bonds_match,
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
        "n_imag": n_imag,
        "n_real_modes": len(freq_au_pos),
        "dipole": dip_sp,
        "dipole_opt": dip_opt,
        "sigma_pyscf": th_298["sigma_pyscf"],
        "sigma_ideal": sigma_ideal,
        "native_thermo_check_G_1atm_ha": th_native_298["G_tot_ha"],
        "thermo_298K": th_298,
        "thermo_353K": th_353,
        "source": src_note,
        "wall_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Reaction Table & pKa Evaluation
# ---------------------------------------------------------------------------
REACTIONS: List[Dict[str, Any]] = [
    {"id": "R1_hyd", "label": "CH2O + H2O -> CH2(OH)2", "stoich": {"CH2O": -1, "H2O": -1, "CH2_OH_2": 1}},
    {"id": "R2_enol", "label": "glycolaldehyde -> Z_enediol", "stoich": {"glycolaldehyde": -1, "Z_enediol": 1}},
    {"id": "R2_deprot_GA", "label": "glycolaldehyde + OH- -> glycolaldehyde_enolate + H2O", "stoich": {"glycolaldehyde": -1, "OH_minus": -1, "glycolaldehyde_enolate": 1, "H2O": 1}},
    {"id": "R2_enolate_to_Z_enediol", "label": "glycolaldehyde_enolate + H2O -> Z_enediol + OH-", "stoich": {"glycolaldehyde_enolate": -1, "H2O": -1, "Z_enediol": 1, "OH_minus": 1}},
    {"id": "R2b_enol_to_GA", "label": "Z_enediol + CH2O -> glyceraldehyde", "stoich": {"Z_enediol": -1, "CH2O": -1, "glyceraldehyde": 1}},
    {"id": "R2b_enol_to_DHA", "label": "Z_enediol + CH2O -> DHA", "stoich": {"Z_enediol": -1, "CH2O": -1, "DHA": 1}},
    {"id": "R3_aldol1_GA", "label": "glycolaldehyde + CH2O -> glyceraldehyde", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "glyceraldehyde": 1}},
    {"id": "R3_aldol1_DHA", "label": "glycolaldehyde + CH2O -> DHA", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "DHA": 1}},
    {"id": "R3_aldol1_GA_via_enolate", "label": "glycolaldehyde_enolate + CH2O + H2O -> glyceraldehyde + OH-", "stoich": {"glycolaldehyde_enolate": -1, "CH2O": -1, "H2O": -1, "glyceraldehyde": 1, "OH_minus": 1}},
    {"id": "R3_isom_DHA_to_GA", "label": "DHA -> glyceraldehyde", "stoich": {"DHA": -1, "glyceraldehyde": 1}},
    {"id": "R4_aldol2_from_GA", "label": "glyceraldehyde + CH2O -> erythrulose", "stoich": {"glyceraldehyde": -1, "CH2O": -1, "erythrulose": 1}},
    {"id": "R4_aldol2_from_DHA", "label": "DHA + CH2O -> erythrulose", "stoich": {"DHA": -1, "CH2O": -1, "erythrulose": 1}},
    {"id": "R5_retro", "label": "erythrulose -> 2 glycolaldehyde", "stoich": {"erythrulose": -1, "glycolaldehyde": 2}},
    {"id": "R_net_formose", "label": "2 CH2O -> glycolaldehyde", "stoich": {"CH2O": -2, "glycolaldehyde": 1}},
    {"id": "R6_R08_w1", "label": "HCN + H2O -> HN=CHOH", "stoich": {"HCN": -1, "H2O": -1, "HN_CHOH": 1}},
    {"id": "R7_R08_taut", "label": "HN=CHOH -> HCONH2", "stoich": {"HN_CHOH": -1, "HCONH2": 1}},
    {"id": "R7b_hcn_to_formamide", "label": "HCN + H2O -> HCONH2", "stoich": {"HCN": -1, "H2O": -1, "HCONH2": 1}},
    {"id": "R8_R11_strecker", "label": "CH2O + HCN -> HOCH2CN", "stoich": {"CH2O": -1, "HCN": -1, "HOCH2CN": 1}},
    {"id": "R9_cannizzaro_neutral", "label": "2 CH2O + H2O -> HCOOH + CH3OH", "stoich": {"CH2O": -2, "H2O": -1, "HCOOH": 1, "CH3OH": 1}},
    {"id": "R9_cannizzaro_alkaline", "label": "2 CH2O + OH- -> HCOO- + CH3OH", "stoich": {"CH2O": -2, "OH_minus": -1, "HCOO_minus": 1, "CH3OH": 1}},
    {"id": "R9_cannizzaro_from_monoanion", "label": "CH2O + CH2(OH)O- -> HCOO- + CH3OH", "stoich": {"CH2O": -1, "CH2_OH_O_minus": -1, "HCOO_minus": 1, "CH3OH": 1}},
    {"id": "R9_cannizzaro_methoxide_step", "label": "CH2O + CH2(OH)O- -> HCOOH + CH3O-", "stoich": {"CH2O": -1, "CH2_OH_O_minus": -1, "HCOOH": 1, "CH3O_minus": 1}},
    {"id": "R9_methoxide_protonation", "label": "CH3O- + H2O -> CH3OH + OH-", "stoich": {"CH3O_minus": -1, "H2O": -1, "CH3OH": 1, "OH_minus": 1}},
    {"id": "R9_formic_deprot", "label": "HCOOH + OH- -> HCOO- + H2O", "stoich": {"HCOOH": -1, "OH_minus": -1, "HCOO_minus": 1, "H2O": 1}},
    {"id": "R9_methanediol_deprot", "label": "CH2(OH)2 + OH- -> CH2(OH)O- + H2O", "stoich": {"CH2_OH_2": -1, "OH_minus": -1, "CH2_OH_O_minus": 1, "H2O": 1}},
    {"id": "R10_mgx_tar_from_GA", "label": "glyceraldehyde -> MGX + H2O", "stoich": {"glyceraldehyde": -1, "MGX": 1, "H2O": 1}},
    {"id": "R10_mgx_tar_from_DHA", "label": "DHA -> MGX + H2O", "stoich": {"DHA": -1, "MGX": 1, "H2O": 1}},
    {"id": "R_C3_deprot_GA", "label": "glyceraldehyde + OH- -> C3_enolate + H2O", "stoich": {"glyceraldehyde": -1, "OH_minus": -1, "C3_enolate": 1, "H2O": 1}},
    {"id": "R_C3_deprot_DHA", "label": "DHA + OH- -> C3_enolate + H2O", "stoich": {"DHA": -1, "OH_minus": -1, "C3_enolate": 1, "H2O": 1}},
    {"id": "R_C3_aldol2", "label": "C3_enolate + CH2O + H2O -> erythrulose + OH-", "stoich": {"C3_enolate": -1, "CH2O": -1, "H2O": -1, "erythrulose": 1, "OH_minus": 1}},
]


def evaluate_reactions(valleys: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int, Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n_bal_err = 0
    for rxn in REACTIONS:
        st = rxn["stoich"]
        if not all(sp in valleys for sp in st):
            continue
        atom_bal: Counter = Counter()
        q_bal = 0
        r_spins: List[int] = []
        p_spins: List[int] = []
        has_anion = False
        all_n0 = True
        for sp, nu in st.items():
            v = valleys[sp]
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
                x = fn(valleys[sp])
                if x is None:
                    return None
                vals.append(nu * float(x))
            return round(sum(vals) * HA_TO_KCAL_MOL, 4)

        dE_svp = _sum(lambda v: v["E_opt_ha"]) if not has_anion else None
        dE_svpd = _sum(lambda v: v["E_svpd_ha"])
        dE_tzvp = _sum(lambda v: v["E_tzvp_ha"]) if not has_anion else None
        dE_tzvpd = _sum(lambda v: v["E_tzvpd_ha"])
        dE_tzvp_60 = _sum(lambda v: v["E_tzvp_eps60p9_ha"]) if not has_anion else None
        dE_tzvpd_60 = _sum(lambda v: v["E_tzvpd_eps60p9_ha"])
        sp_key_298 = "G_tzvpd_1M_sigma_ideal_ha" if has_anion else "G_tzvp_1M_sigma_ideal_ha"
        sp_key_353_78 = sp_key_298
        sp_key_353_60 = "G_tzvpd_eps60p9_1M_sigma_ideal_ha" if has_anion else "G_tzvp_eps60p9_1M_sigma_ideal_ha"
        dG_298 = _sum(lambda v: v["thermo_298K"][sp_key_298])
        dG_353_eps78 = _sum(lambda v: v["thermo_353K"][sp_key_353_78])
        dG_353_eps60 = _sum(lambda v: v["thermo_353K"][sp_key_353_60])
        spread = round(dE_tzvpd - dE_svpd, 4) if (has_anion and dE_tzvpd is not None and dE_svpd is not None) else None
        eps_shift_353 = round(dG_353_eps60 - dG_353_eps78, 4) if (dG_353_eps60 is not None and dG_353_eps78 is not None) else None

        rows.append({
            "id": rxn["id"],
            "label": rxn["label"],
            "stoich": st,
            "has_anion": has_anion,
            "basis_balanced_sp": "def2-TZVPD" if has_anion else "def2-TZVP",
            "atoms_ok": atoms_ok,
            "charge_ok": charge_ok,
            "spin_ok": spin_ok,
            "all_endpoints_n_imag_0": all_n0,
            "dE_SVP_kcal_mol": dE_svp,
            "dE_SVPD_kcal_mol": dE_svpd,
            "dE_TZVP_kcal_mol": dE_tzvp,
            "dE_TZVPD_kcal_mol": dE_tzvpd,
            "dE_TZVP_eps60p9_kcal_mol": dE_tzvp_60,
            "dE_TZVPD_eps60p9_kcal_mol": dE_tzvpd_60,
            "svpd_vs_tzvpd_spread_kcal_mol": spread,
            "dG_rxn_1M_298K_eps78p4_kcal_mol": dG_298,
            "dG_rxn_1M_353K_eps78p4_kcal_mol": dG_353_eps78,
            "dG_rxn_1M_353K_eps60p9_kcal_mol": dG_353_eps60,
            "eps_shift_353K_60p9_minus_78p4_kcal_mol": eps_shift_353,
        })

    # Glycolaldehyde pKa summary from newly optimized SVPD enolate vs TZVPD SP
    pka_summary: Dict[str, Any] = {}
    r_deprot = next((r for r in rows if r["id"] == "R2_deprot_GA"), None)
    if r_deprot is not None and r_deprot["dG_rxn_1M_298K_eps78p4_kcal_mol"] is not None:
        dg298 = r_deprot["dG_rxn_1M_298K_eps78p4_kcal_mol"]
        dg353_78 = r_deprot["dG_rxn_1M_353K_eps78p4_kcal_mol"]
        dg353_60 = r_deprot["dG_rxn_1M_353K_eps60p9_kcal_mol"]
        ln10_rt_298 = R_KCAL_MOL_K * 298.15 * math.log(10.0)
        ln10_rt_353 = R_KCAL_MOL_K * 353.15 * math.log(10.0)
        # HA + OH- -> A- + H2O: K = [A-][H2O]/([HA][OH-]); Ka = K*Kw/[H2O] -> pKa = pKw + dG_1M/(RTln10) + log10(55.5)
        log_w = math.log10(BULK_WATER_M)
        pka_summary = {
            "reaction": r_deprot["label"],
            "dE_SVPD_kcal_mol": r_deprot["dE_SVPD_kcal_mol"],
            "dE_TZVPD_kcal_mol": r_deprot["dE_TZVPD_kcal_mol"],
            "svpd_vs_tzvpd_spread_kcal_mol": r_deprot["svpd_vs_tzvpd_spread_kcal_mol"],
            "dG_1M_298K_eps78p4_kcal_mol": dg298,
            "pKa_298K_with_55p5M_H2O": round(PKW_298 + dg298 / ln10_rt_298 + log_w, 2),
            "pKa_298K_1M_H2O_ref": round(PKW_298 + dg298 / ln10_rt_298, 2),
            "dG_1M_353K_eps78p4_kcal_mol": dg353_78,
            "dG_1M_353K_eps60p9_kcal_mol": dg353_60,
            "pKa_353K_eps60p9_with_55p5M_H2O": round(PKW_353 + dg353_60 / ln10_rt_353 + log_w, 2) if dg353_60 is not None else None,
            "pKw_298K": PKW_298,
            "pKw_353K": PKW_353,
            "note": "Replaces exp21 bare-SVP glycolaldehyde_enolate artifact (-30.4 kcal/mol) with diffuse SVPD-opt + TZVPD-SP.",
        }
    return rows, n_bal_err, pka_summary


# ---------------------------------------------------------------------------
# Species Execution Queue & Incremental Checkpointing
# ---------------------------------------------------------------------------
TIER0_ORDER = [
    "H2O",
    "OH_minus",
    "HCN",
    "CH2O",
    "HCOO_minus",
    "HCOOH",
    "HN_CHOH",
    "CH3OH",
    "CH2_OH_O_minus",
    "glycolaldehyde",
]

NEW_SPECIES_SPECS: List[Dict[str, Any]] = [
    {"name": "CH3O_minus", "group": "tar_cannizzaro_anion", "charge": -1, "spin": 0, "sigma_ideal": 3, "builder": _make_ch3o_minus, "seed": 2201},
    {"name": "glycolaldehyde_enolate", "group": "formose_anion_catalyst", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_glycolaldehyde_enolate, "warm_ckpt": str(GA_ENOLATE_CKPT_JSON), "seed": 2202},
    {"name": "HCONH2", "group": "hcn_hydrolysis_sink", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hconh2, "seed": 2203},
    {"name": "HOCH2CN", "group": "strecker_sink", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hoch2cn, "seed": 2204},
    {"name": "CH2_OH_2", "group": "hydration_mask", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_ch2_oh_2, "seed": 2205},
    {"name": "Z_enediol", "group": "formose_C2_intermediate", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_z_enediol, "seed": 2206},
    {"name": "MGX", "group": "tar_mgx_sink", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_mgx, "seed": 2207},
    {"name": "DHA", "group": "formose_C3_ketose", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_dha, "seed": 2208},
    {"name": "glyceraldehyde", "group": "formose_C3_aldose", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_glyceraldehyde, "seed": 2209},
    {"name": "erythrulose", "group": "formose_C4_retro_precursor", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_erythrulose, "seed": 2210},
    {"name": "C3_enolate", "group": "formose_C3_anion", "charge": -1, "spin": 0, "sigma_ideal": 1, "builder": _make_c3_enolate, "seed": 2211},
]


def _save_state(valleys: Dict[str, Any], pending: List[str], t_start: float) -> Tuple[List[Dict[str, Any]], int, Dict[str, Any]]:
    rows, n_bal_err, pka = evaluate_reactions(valleys)
    n_n0 = sum(1 for v in valleys.values() if int(v["n_imag"]) == 0)
    payload = {
        "schema_version": "1.0",
        "cycle_id": "exp22_rung4_formose_ts_and_irc_marathon",
        "sprint": 1,
        "rung": 4,
        "expert_id": "quantum_chemist",
        "method_neutrals": f"DF-B3LYP/def2-SVP opt+Hess + def2-TZVP SP ({DF_AUX}, IEF-PCM eps=78.4 & 60.9)",
        "method_anions": f"DF-B3LYP/def2-SVPD opt+Hess + def2-TZVPD SP ({DF_AUX}, IEF-PCM eps=78.4 & 60.9)",
        "symmetry_flag": False,
        "eps_298K": EPS_298,
        "eps_353K": EPS_353,
        "pKw_298K": PKW_298,
        "pKw_353K": PKW_353,
        "n_valleys_total": len(valleys),
        "n_valleys_verified_n_imag_0": n_n0,
        "n_reactions_evaluated": len(rows),
        "n_balance_errors": n_bal_err,
        "pending_species": pending,
        "total_wall_s": round(time.time() - t_start, 2),
        "glycolaldehyde_pka": pka,
        "valleys": valleys,
        "reactions": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(OUT_JSON)
    return rows, n_bal_err, pka


def _write_board_brief(
    valleys: Dict[str, Any], rows: List[Dict[str, Any]], n_bal_err: int, pka: Dict[str, Any], pending: List[str]
) -> None:
    n_n0 = sum(1 for v in valleys.values() if int(v["n_imag"]) == 0)
    non_zero = [k for k, v in valleys.items() if int(v["n_imag"]) != 0]
    spreads = {r["id"]: r["svpd_vs_tzvpd_spread_kcal_mol"] for r in rows if r["svpd_vs_tzvpd_spread_kcal_mol"] is not None}
    key_dg = {r["id"]: r["dG_rxn_1M_298K_eps78p4_kcal_mol"] for r in rows}
    eps_shifts = {r["id"]: r["eps_shift_353K_60p9_minus_78p4_kcal_mol"] for r in rows if r["eps_shift_353K_60p9_minus_78p4_kcal_mol"] is not None}
    max_spread = max((abs(x) for x in spreads.values()), default=0.0)
    verdict = "PASS" if (n_n0 >= 16 and n_bal_err == 0 and not non_zero) else "PARTIAL_PASS"
    brief = {
        "sprint": 1,
        "rung": 4,
        "expert_id": "quantum_chemist",
        "verdict": verdict,
        "key_findings": [
            f"Verified {n_n0}/{len(valleys)} valleys with analytical N_imag=0 (non-zero: {non_zero}) using uniform DF-B3LYP + {DF_AUX} + IEF-PCM(eps=78.4 & 60.9).",
            f"Upgraded glycolaldehyde_enolate to mandatory diffuse def2-SVPD opt + def2-TZVPD SP; GA deprotonation spread SVPD-vs-TZVPD = {pka.get('svpd_vs_tzvpd_spread_kcal_mol')} kcal/mol, pKa(298K, 55.5M H2O) = {pka.get('pKa_298K_with_55p5M_H2O')}.",
            f"Evaluated {len(rows)} atom/charge/spin-balanced reactions (balance errors = {n_bal_err}); max |SVPD - TZVPD| anion reaction spread = {max_spread:.4f} kcal/mol.",
            f"Pending species (wall-budget): {pending}." if pending else "All 21 targeted species completed.",
        ],
        "quantitative_receipts": {
            "valleys_total": len(valleys),
            "valleys_verified_n_imag_0": n_n0,
            "non_zero_imag_species": non_zero,
            "reactions_evaluated": len(rows),
            "balance_errors": n_bal_err,
            "max_abs_svpd_tzvpd_spread_kcal_mol": round(max_spread, 4),
            "anion_reaction_spreads_kcal_mol": spreads,
            "glycolaldehyde_pka": pka,
            "key_dG_1M_298K_eps78p4_kcal_mol": key_dg,
            "eps_shifts_353K_60p9_minus_78p4_kcal_mol": eps_shifts,
            "pending_species": pending,
            "artifact_json": str(OUT_JSON.relative_to(REPO_ROOT)),
        },
        "declared_assumptions": [
            f"Single-core PySCF (OMP/OPENBLAS/MKL=1, max_memory={MAX_MEM_MB} MB), symmetry=False, COM dipoles.",
            f"Neutrals: def2-SVP opt/Hess + def2-TZVP SP (grid=3, leb=17); anion-partner neutrals also receive def2-SVPD & def2-TZVPD SPs.",
            "Anions (q<0): mandatory def2-SVPD opt/Hess (grid=2, leb=17) + def2-TZVPD SP (grid=3, leb=17) via quantum_core.choose_basis_for_charge.",
            f"Both eps(298.15K)={EPS_298} and eps(353.15K)={EPS_353} computed; pKw(298K)={PKW_298}, pKw(353K)={PKW_353}.",
            "Continuum IEF-PCM omits explicit first-shell H-bonds; ideal rotational symmetry number corrections disclosed without double-counting.",
        ],
        "risks_or_tar_warnings": [
            "Pending larger C3/C4 species (if any) need resume pass before full R4/R5 barrier/ODE closure.",
            "Bare-anion continuum IEF-PCM pKa carries typical ~2-4 unit solvation error relative to explicit water-cluster thermodynamics.",
        ],
        "next_sprint_handoff": "Plug exp22_s1_valleys.json directly into Rung 4 IRC/TS energetics and [C,H,O,N]-conserving mass-action ODE; run --resume if any pending C3/C4 species remain.",
    }
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    with open(BOARD_JSON, "w", encoding="utf-8") as fh:
        json.dump(brief, fh, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-s", type=float, default=650.0, help="Soft wall-clock budget (s) before starting a new species.")
    ap.add_argument("--resume", action="store_true", help="Resume from existing exp22_s1_valleys.json.")
    ap.add_argument("--only", type=str, default="", help="Comma-separated subset of species names to run.")
    args = ap.parse_args()

    t_start = time.time()
    s2 = json.load(open(SPRINT2_VALLEYS_JSON))
    s2_valleys = s2["valleys"]
    valleys: Dict[str, Any] = {}
    if args.resume and OUT_JSON.exists():
        old = json.load(open(OUT_JSON))
        valleys = dict(old.get("valleys", {}))
        print(f"[RESUME] Loaded {len(valleys)} valleys from {OUT_JSON.name}", flush=True)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    all_names = TIER0_ORDER + [s["name"] for s in NEW_SPECIES_SPECS]
    pending: List[str] = [n for n in all_names if n not in valleys]

    # Run Tier 0
    for name in TIER0_ORDER:
        if only_set and name not in only_set:
            continue
        if name in valleys:
            continue
        valleys[name] = build_tier0_species(name, s2_valleys)
        pending = [n for n in all_names if n not in valleys]
        _save_state(valleys, pending, t_start)

    # Run newly optimized species with budget check
    for spec in NEW_SPECIES_SPECS:
        name = spec["name"]
        if only_set and name not in only_set:
            continue
        if name in valleys:
            continue
        elapsed = time.time() - t_start
        if elapsed >= args.budget_s and not only_set:
            print(f"[BUDGET] elapsed={elapsed:.1f}s >= budget={args.budget_s:.1f}s; deferring {name} and remaining.", flush=True)
            break
        valleys[name] = optimize_verify_species(spec)
        pending = [n for n in all_names if n not in valleys]
        _save_state(valleys, pending, t_start)

    pending = [n for n in all_names if n not in valleys]
    rows, n_bal_err, pka = _save_state(valleys, pending, t_start)
    _write_board_brief(valleys, rows, n_bal_err, pka, pending)
    print(
        f"[SUMMARY] valleys={len(valleys)} n_imag0={sum(1 for v in valleys.values() if v['n_imag']==0)} "
        f"rxns={len(rows)} bal_err={n_bal_err} pending={pending} wall={time.time()-t_start:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
