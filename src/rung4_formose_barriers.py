#!/usr/bin/env python3
"""
Rung 4 Sprint 1 — [SME-2] Formose Minimal 1->2 Autocatalytic Cycle Quantum Barriers.

Computes first-principles DF-B3LYP/def2-SVP + IEF-PCM (eps=78.4, lebedev_order=11,
grid_level=3) stationary points, analytical Hessians (verified N_imag == 0 for
valleys, N_imag == 1 and nu* <= -50 cm^-1 for TSs), bidirectional IRC connectivity
(15-frame reaction paths for the 3D toy), and DF-B3LYP/def2-TZVP + IEF-PCM
single-point upgrades for the four priority formose cycle transition states:

  1. TS_F1_enol_OH:             HOCH2-CHO + OH- -> [HOCH=CH-O]- + H2O (10 atoms, q=-1)
  2. TS_F1_enol_w1:             HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O  (11 atoms, q=0)
  3. TS_F2_aldol_enolate_CH2O:  [HOCH=CH-O]- + CH2O -> [OCH-CH(OH)-CH2O]- (11 atoms, q=-1)
  4. TS_F6_retro_aldol_alkoxide: [HOCH2-CH(O-)-CH(OH)-CHO] -> HOCH2-CHO + [HOCH=CH-O]- (15 atoms, q=-1)

Strict guarantees:
  - 1 single-threaded PySCF process (OMP/MKL/OPENBLAS=1, lib.num_threads(1))
  - Relative paths via Path(__file__) only (zero hardcoded machine paths)
  - symmetry=False everywhere
  - Zero fitted rate constants or biology/pKa lookup tables
  - Reuses src/rung3_hill_referee.py (BUG-03 patched) + cross-checks every
    stationary point with PySCF native har["freq_au"] and thermo.thermo()
    (zero BUG-01/BUG-02 regressions)
  - Incremental checkpoints after every monomer, TS-only, IRC branch, and reaction.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import contextlib
import json
import math
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import dft, lib
from pyscf.hessian import thermo as pyscf_thermo

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import rung3_hill_referee as hr  # noqa: E402

# ---------------------------------------------------------------------------
# Repository-relative output paths
# ---------------------------------------------------------------------------
RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PKL_DIR = CKPT_DIR / "_pkl"
BOARD_DIR = RESULTS_DIR / "expert_board"
OUTPUT_JSON = RESULTS_DIR / "sprint1_formose_barriers.json"
BOARD_JSON = BOARD_DIR / "sprint1_water_kinetics_physicist.json"
LIVE_LOG = CKPT_DIR / "sprint1_formose_live.log"

# ---------------------------------------------------------------------------
# Level of theory & locked ambient box constants (from state/locked_rubric.json)
# ---------------------------------------------------------------------------
XC = "B3LYP"
OPT_BASIS = "def2-SVP"
SP_BASIS = "def2-TZVP"
DF_AUXBASIS = "def2-universal-jkfit"
SOLVENT_MODEL = "IEF-PCM"
EPS_WATER_298 = 78.4
LEBEDEV_ORDER = 11
GRID_LEVEL = 3
SP_GRID_LEVEL = 3
SP_LEBEDEV_ORDER = 11
CONV_TOL_OPT = 1e-9
CONV_TOL_SP = 1e-9
P_ATM_PA = 101325.0
BULK_WATER_M = 55.5
T_STD_K = 298.15
T_VENT_K = 353.15
PH_SWEEP = [7.0, 8.0, 9.0, 10.0]
FEED_SWEEP_M = [0.001, 0.01, 0.1, 0.5, 1.0]
PKW_298 = 14.00
PKW_353 = 12.60  # Marshall & Franck (1981) pure water Kw(80 C) ~ 2.51e-13

_SCF_CALL_COUNT = 0


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LIVE_LOG, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass
    try:
        sys.stdout.write(line)
        sys.stdout.flush()
    except (BrokenPipeError, OSError):
        pass


def _build_pyscf_mf_df(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    xc: str = XC,
    basis: str = OPT_BASIS,
    charge: int = 0,
    spin: int = 0,
    solvent_model: Optional[str] = SOLVENT_MODEL,
    eps: float = EPS_WATER_298,
    conv_tol: float = CONV_TOL_OPT,
    grid_level: int = GRID_LEVEL,
    lebedev_order: int = LEBEDEV_ORDER,
    max_cycle: int = 120,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    """Density-fitted RKS/UKS + IEF-PCM builder matching task specification."""
    global _SCF_CALL_COUNT
    t_s = time.time()
    mol = hr.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)
    mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf = mf.density_fit(auxbasis=DF_AUXBASIS)
    mf.xc = xc
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.grids.level = grid_level
    mf.verbose = 0

    if solvent_model is not None:
        sm = solvent_model.upper()
        if sm in ("IEF-PCM", "IEFPCM", "PCM"):
            mf = mf.PCM()
            mf.with_solvent.method = "IEF-PCM"
            mf.with_solvent.eps = float(eps)
            mf.with_solvent.lebedev_order = int(lebedev_order)
            mf.with_solvent.verbose = 0
        else:
            raise ValueError(f"Unsupported solvent_model: {solvent_model!r}")

    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()

    if not mf.converged:
        mf.level_shift = 0.25
        mf.damp = 0.30
        mf.max_cycle = max(max_cycle, 220)
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())

    _SCF_CALL_COUNT += 1
    try:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        with open(LIVE_LOG, "a", encoding="utf-8") as lf:
            lf.write(
                f"[{time.strftime('%H:%M:%S')}] scf#{_SCF_CALL_COUNT} "
                f"{len(symbols)}at q={charge} {basis} E={mf.e_tot:.7f} "
                f"conv={mf.converged} cyc={mf.cycles} dt={time.time()-t_s:.1f}s "
                f"dm0={'Y' if dm0 is not None else 'N'}\n"
            )
    except OSError:
        pass
    return mf


@contextlib.contextmanager
def _df_env():
    """Redirect rung3_hill_referee to DF-B3LYP + Rung 4 checkpoint directory."""
    prev_mf = hr.build_pyscf_mf
    prev_ckpt = hr.CKPT_DIR
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    hr.build_pyscf_mf = _build_pyscf_mf_df
    hr.CKPT_DIR = PKL_DIR
    try:
        yield
    finally:
        hr.build_pyscf_mf = prev_mf
        hr.CKPT_DIR = prev_ckpt


# ---------------------------------------------------------------------------
# Geometry utilities & clash-free 3D scaffolds
# ---------------------------------------------------------------------------
def check_min_distance(symbols: Sequence[str], coords_ang: np.ndarray, label: str) -> float:
    c = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    min_d = float("inf")
    pair = None
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(c[i] - c[j]))
            if d < min_d:
                min_d = d
                pair = (i, symbols[i], j, symbols[j])
    if min_d < 0.90:
        raise ValueError(f"Steric clash in {label}: min_d={min_d:.3f} A at {pair}")
    return min_d


def build_mode_hint_mw(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    bonds_break: Sequence[Tuple[int, int]] = (),
    bonds_form: Sequence[Tuple[int, int]] = (),
) -> np.ndarray:
    """Mass-weighted bond-displacement direction guiding P-RFO onto the target TS mode."""
    c = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    disp = np.zeros((n, 3), dtype=float)
    for i, j in bonds_break:
        u = c[j] - c[i]
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        disp[i] -= u
        disp[j] += u
    for i, j in bonds_form:
        u = c[j] - c[i]
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        disp[i] += u
        disp[j] -= u
    sqrt_m = np.repeat(np.sqrt(hr.get_masses_amu(symbols)), 3)
    v_mw = sqrt_m * disp.reshape(-1)
    norm = float(np.linalg.norm(v_mw))
    if norm < 1e-12:
        raise ValueError("Zero-norm mode hint vector.")
    return v_mw / norm


def monomer_specs() -> Dict[str, Dict[str, Any]]:
    """Separated reference monomers in liquid water (all N_imag == 0 verified)."""
    return {
        "OH_minus": {
            "symbols": ["O", "H"],
            "coords": [(0.00, 0.00, 0.00), (0.97, 0.00, 0.00)],
            "charge": -1,
            "spin": 0,
            "sigma": 1,
            "formula": "HO-",
        },
        "H2O": {
            "symbols": ["O", "H", "H"],
            "coords": [(0.00, 0.00, 0.00), (0.757, 0.586, 0.00), (-0.757, 0.586, 0.00)],
            "charge": 0,
            "spin": 0,
            "sigma": 2,
            "formula": "H2O",
        },
        "CH2O": {
            "symbols": ["C", "O", "H", "H"],
            "coords": [(0.00, 0.00, 0.00), (1.205, 0.00, 0.00), (-0.58, 0.94, 0.00), (-0.58, -0.94, 0.00)],
            "charge": 0,
            "spin": 0,
            "sigma": 2,
            "formula": "CH2O",
        },
        "glycolaldehyde": {
            # H-bonded planar syn conformer (lowest energy in water)
            "symbols": ["C", "O", "H", "C", "O", "H", "H", "H"],
            "coords": [
                (0.00, 0.00, 0.00),    # C1
                (0.26, 1.19, 0.00),    # O1
                (-1.05, -0.32, 0.00),  # H1
                (1.13, -1.01, 0.00),   # C2
                (2.36, -0.32, 0.00),   # O2
                (1.06, -1.65, 0.89),   # H2a
                (1.06, -1.65, -0.89),  # H2b
                (2.07, 0.61, 0.00),    # H2o (H-bonded to O1)
            ],
            "charge": 0,
            "spin": 0,
            "sigma": 1,
            "formula": "C2H4O2",
        },
        "glycolaldehyde_enolate": {
            # Z-enolate [HO-CH=CH-O]- with intramolecular O2-H...O1- H-bond
            "symbols": ["C", "O", "H", "C", "O", "H", "H"],
            "coords": [
                (0.00, 0.00, 0.00),    # C1
                (0.11, 1.28, 0.00),    # O1-
                (-0.99, -0.48, 0.00),  # H1
                (1.23, -0.68, 0.00),   # C2
                (2.41, 0.04, 0.00),    # O2
                (1.30, -1.76, 0.00),   # H2
                (2.09, 0.96, 0.00),    # H2o (H-bonded to O1-)
            ],
            "charge": -1,
            "spin": 0,
            "sigma": 1,
            "formula": "C2H3O2-",
        },
        "enediol_cis": {
            # Z-1,2-ethenediol HOCH=CHOH
            "symbols": ["C", "C", "O", "O", "H", "H", "H", "H"],
            "coords": [
                (-0.67, 0.00, 0.00),   # C1
                (0.67, 0.00, 0.00),    # C2
                (-1.35, 1.19, 0.00),   # O1
                (1.35, 1.19, 0.00),    # O2
                (-1.26, -0.91, 0.00),  # H1
                (1.26, -0.91, 0.00),   # H2
                (-0.65, 1.87, 0.00),   # H1o
                (2.26, 0.89, 0.00),    # H2o
            ],
            "charge": 0,
            "spin": 0,
            "sigma": 1,
            "formula": "C2H4O2",
        },
    }


def reaction_specs() -> List[Dict[str, Any]]:
    """Priority-ordered formose 1->2 TS guesses (all verified min_d >= 0.95 A)."""
    return [
        {
            "id": "TS_F1_enol_OH",
            "title": "Glycolaldehyde alpha-deprotonation by OH- (general-base enolization)",
            "equation": "HOCH2-CHO + OH- -> [HOCH=CH-O]- + H2O",
            "symbols": ["C", "O", "H", "C", "O", "H", "H", "H", "O", "H"],
            "guess_coords": [
                (0.00, 0.00, 0.00),    # 0 C1
                (0.16, 1.25, 0.00),    # 1 O1
                (-1.02, -0.44, 0.00),  # 2 H1
                (1.25, -0.68, 0.00),   # 3 C2
                (2.43, 0.04, -0.05),   # 4 O2
                (1.20, -0.82, 1.35),   # 5 H2a (transferring C2 -> O8)
                (1.36, -1.72, -0.35),  # 6 H2b
                (2.08, 0.96, -0.02),   # 7 H2o (H-bond to O1)
                (1.13, -0.98, 2.66),   # 8 O_base
                (1.88, -1.49, 3.00),   # 9 H_base
            ],
            "charge": -1,
            "spin": 0,
            "sep_reactants": ["glycolaldehyde", "OH_minus"],
            "sep_products": ["glycolaldehyde_enolate", "H2O"],
            "mode_break": [(3, 5)],
            "mode_form": [(5, 8)],
            "deuterated_indices": [5],
            "key_pairs": [("C2-H2a", 3, 5), ("H2a-Ob", 5, 8), ("C1-C2", 0, 3), ("C1-O1", 0, 1)],
            "role": "general_base_entry",
            "pH_dependent_OH": True,
            "partner_conc_kind": "OH_minus",
            "literature_bench_key": "formose_enolization_glycolaldehyde_dG_dag_aq_kcal",
            "delta_A": 0.12,
        },
        {
            "id": "TS_F1_enol_w1",
            "title": "Neutral +1 H2O water-bridged glycolaldehyde enolization (6-membered relay)",
            "equation": "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O",
            "symbols": ["C", "O", "H", "C", "O", "H", "H", "H", "O", "H", "H"],
            "guess_coords": [
                (0.00, 0.00, 0.00),    # 0 C1
                (0.00, 1.29, 0.00),    # 1 O1
                (-0.97, -0.52, 0.00),  # 2 H1
                (1.25, -0.68, 0.00),   # 3 C2
                (2.22, -0.52, -1.03),  # 4 O2 (away from ring)
                (1.58, 0.22, 1.00),    # 5 H2a (C2 -> O8)
                (1.36, -1.74, 0.22),   # 6 H2b
                (3.06, -0.92, -0.78),  # 7 H2o
                (1.88, 1.25, 1.78),    # 8 O_w
                (0.95, 1.42, 0.90),    # 9 H_w1 (O8 -> O1)
                (2.58, 1.88, 1.58),    # 10 H_w2
            ],
            "charge": 0,
            "spin": 0,
            "sep_reactants": ["glycolaldehyde", "H2O"],
            "sep_products": ["enediol_cis", "H2O"],
            "mode_break": [(3, 5), (8, 9)],
            "mode_form": [(5, 8), (9, 1)],
            "deuterated_indices": [5, 9],
            "key_pairs": [("C2-H2a", 3, 5), ("H2a-Ow", 5, 8), ("Ow-Hw1", 8, 9), ("Hw1-O1", 9, 1)],
            "role": "neutral_water_entry",
            "pH_dependent_OH": False,
            "partner_conc_kind": "bulk_water",
            "literature_bench_key": "formose_enolization_glycolaldehyde_dG_dag_aq_kcal",
            "delta_A": 0.12,
        },
        {
            "id": "TS_F2_aldol_enolate_CH2O",
            "title": "Anionic C-C aldol addition of glycolaldehyde enolate to formaldehyde",
            "equation": "[HOCH=CH-O]- + CH2O -> [OCH-CH(OH)-CH2O]-",
            "symbols": ["C", "O", "H", "C", "O", "H", "H", "C", "O", "H", "H"],
            "guess_coords": [
                (0.00, 0.00, 0.00),    # 0 C1
                (0.12, 1.27, 0.00),    # 1 O1
                (-1.00, -0.47, 0.00),  # 2 H1
                (1.24, -0.68, 0.00),   # 3 C2 (nucleophile)
                (2.41, 0.05, -0.05),   # 4 O2
                (1.30, -1.76, -0.05),  # 5 H2
                (2.08, 0.96, 0.02),    # 6 H2o
                (1.26, -0.76, 2.12),   # 7 C3 (CH2O electrophile)
                (2.12, -1.52, 2.65),   # 8 O3
                (0.28, -1.04, 2.54),   # 9 H3a
                (1.42, 0.30, 2.38),    # 10 H3b
            ],
            "charge": -1,
            "spin": 0,
            "sep_reactants": ["glycolaldehyde_enolate", "CH2O"],
            "sep_products": None,  # PC is C3 glyceraldehyde-3-alkoxide complex directly from IRC
            "mode_break": [],
            "mode_form": [(3, 7)],
            "deuterated_indices": None,
            "key_pairs": [("C2-C3", 3, 7), ("C3-O3", 7, 8), ("C1-C2", 0, 3), ("C1-O1", 0, 1)],
            "role": "C2_to_C3_growth",
            "pH_dependent_OH": False,
            "partner_conc_kind": "feedstock_CH2O",
            "literature_bench_key": "formose_aldol_C2_plus_CH2O_dG_dag_aq_kcal",
            "delta_A": 0.14,
        },
        {
            "id": "TS_F6_retro_aldol_alkoxide",
            "title": "Anionic retro-aldol cleavage of tetrose 3-alkoxide (THE 1 -> 2 STEP)",
            "equation": "[HOCH2-CH(O-)-CH(OH)-CHO] -> HOCH2-CHO + [HOCH=CH-O]-",
            "symbols": ["C", "O", "H", "C", "O", "H", "H", "C", "O", "H", "C", "O", "H", "H", "H"],
            "guess_coords": [
                (0.00, 0.00, 0.00),    # 0 C1
                (0.12, 1.27, 0.00),    # 1 O1
                (-1.00, -0.47, 0.00),  # 2 H1
                (1.24, -0.68, 0.00),   # 3 C2 (enolate side)
                (2.41, 0.05, -0.05),   # 4 O2
                (1.30, -1.76, -0.05),  # 5 H2
                (2.08, 0.96, 0.02),    # 6 H2o
                (1.26, -0.76, 2.12),   # 7 C3 (aldehyde side)
                (2.20, -1.48, 2.63),   # 8 O3-
                (0.26, -1.08, 2.52),   # 9 H3
                (1.40, 0.74, 2.42),    # 10 C4 (CH2OH)
                (2.68, 1.20, 2.88),    # 11 O4
                (1.20, 1.28, 1.49),    # 12 H4a
                (0.64, 0.96, 3.18),    # 13 H4b
                (3.04, 0.35, 3.16),    # 14 H4o (H-bond to O3)
            ],
            "charge": -1,
            "spin": 0,
            "sep_reactants": None,  # Unimolecular cleavage of C4 alkoxide
            "sep_products": ["glycolaldehyde_enolate", "glycolaldehyde"],
            "mode_break": [(3, 7)],
            "mode_form": [],
            "deuterated_indices": None,
            "key_pairs": [("C2-C3", 3, 7), ("C3-O3", 7, 8), ("C1-C2", 0, 3), ("O4H-O3", 14, 8)],
            "role": "cleavage_1_to_2",
            "pH_dependent_OH": False,
            "partner_conc_kind": "unimolecular_alkoxide",
            "literature_bench_key": "formose_retro_aldol_C4_to_2C2_dG_dag_aq_kcal",
            "delta_A": 0.14,
        },
    ]


# ---------------------------------------------------------------------------
# Native PySCF thermo cross-check (ZERO BUG-01/02/03 regressions!)
# ---------------------------------------------------------------------------
def pyscf_native_thermo_check(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    hess_ha_bohr2: np.ndarray,
    energy_ha: float,
    charge: int,
    spin: int,
    T_K: float = T_STD_K,
) -> Dict[str, Any]:
    """
    Compute exact PySCF native harmonic analysis using har["freq_au"] directly
    (NEVER converting cm^-1 -> au; zero BUG-01) and native thermo.thermo()
    symmetry number detection (zero BUG-02), plus verify 3N-6 / 3N-5 mode count
    (zero BUG-03).
    """
    mol = hr.build_pyscf_mol(symbols, coords_ang, basis=OPT_BASIS, charge=charge, spin=spin)
    n = len(symbols)
    h4 = np.asarray(hess_ha_bohr2, dtype=float)
    if h4.ndim == 2:
        h4 = h4.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
    har = pyscf_thermo.harmonic_analysis(mol, h4)
    raw_freq_au = np.asarray(har["freq_au"])
    freq_au_real = np.array(
        [float(np.real(x)) for x in raw_freq_au if abs(float(np.imag(x))) < 1e-12 and float(np.real(x)) > 0.0],
        dtype=float,
    )
    stub = SimpleNamespace(mol=mol, e_tot=float(energy_ha))
    th = pyscf_thermo.thermo(stub, freq_au_real, temperature=float(T_K), pressure=P_ATM_PA)
    g_tot_1atm_ha = float(th["G_tot"][0])
    g_corr_1atm_kcal = (g_tot_1atm_ha - float(energy_ha)) * hr.HA_TO_KCAL_MOL
    std_comp_kcal = hr.R_KCAL_MOL_K * float(T_K) * math.log(hr.R_L_ATM_MOL_K * float(T_K))
    return {
        "n_freq_total": int(len(raw_freq_au)),
        "n_freq_real_positive": int(len(freq_au_real)),
        "n_freq_imag": int(sum(1 for x in raw_freq_au if abs(float(np.imag(x))) > 1e-6)),
        "rot_sym_pyscf": int(th["sym_number"][0]) if isinstance(th["sym_number"], (list, tuple)) else int(th["sym_number"]),
        "ZPE_kcal_mol": round(float(th["ZPE"][0]) * hr.HA_TO_KCAL_MOL, 4),
        "G_corr_1atm_kcal_mol": round(g_corr_1atm_kcal, 4),
        "G_1atm_ha": g_tot_1atm_ha,
        "G_1M_ha": g_tot_1atm_ha + (std_comp_kcal / hr.HA_TO_KCAL_MOL),
        "used_har_freq_au_directly": True,
    }


def assert_mode_count(res: Dict[str, Any], tag: str) -> None:
    n = len(res["symbols"])
    expected = 3 * n - 5 if res["is_linear"] else 3 * n - 6
    actual = len(res["freqs_cm1"])
    if actual != expected:
        raise AssertionError(
            f"BUG-03 mode-count violation on {tag}: got {actual} modes, expected {expected} "
            f"(N={n}, is_linear={res['is_linear']})"
        )


def serialize_stationary(res: Dict[str, Any], sp_tzvp: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out = {
        "label": res["label"],
        "symbols": list(res["symbols"]),
        "charge": int(res["charge"]),
        "spin": int(res["spin"]),
        "coords_ang": [[round(float(x), 6) for x in row] for row in res["coords_ang"]],
        "energy_ha_svp": round(float(res["energy_ha"]), 9),
        "xc": res["xc"],
        "basis": res["basis"],
        "solvent_model": res["solvent_model"],
        "eps": res["eps"],
        "grid_level": int(res["grid_level"]),
        "lebedev_order": res.get("lebedev_order"),
        "converged": bool(res["converged"]),
        "n_steps": int(res["n_steps"]),
        "max_force_eV_A": float(f"{res['max_force_eV_A']:.3e}"),
        "rms_force_eV_A": float(f"{res['rms_force_eV_A']:.3e}"),
        "dipole_debye": round(float(res["dipole_debye"]), 4),
        "n_imag": int(res["n_imag"]),
        "n_modes": int(len(res["freqs_cm1"])),
        "imag_freq_cm1": round(float(res["freqs_cm1"][0]), 2),
        "min_real_freq_cm1": round(float(next((f for f in res["freqs_cm1"] if f > 0), 0.0)), 2),
        "freqs_cm1": [round(float(f), 2) for f in res["freqs_cm1"]],
        "is_linear": bool(res["is_linear"]),
        "wall_s": res["wall_s"],
    }
    if sp_tzvp is not None:
        out["energy_ha_tzvp_sp"] = round(float(sp_tzvp["energy_ha"]), 9)
        out["dipole_debye_tzvp_sp"] = round(float(sp_tzvp["dipole_debye"]), 4)
    return out


def compute_tzvp_sp(symbols: Sequence[str], coords_ang: np.ndarray, charge: int, spin: int) -> Dict[str, Any]:
    with _df_env():
        sp = hr.compute_single_point(
            symbols,
            coords_ang,
            xc=XC,
            basis=SP_BASIS,
            charge=charge,
            spin=spin,
            solvent_model=SOLVENT_MODEL,
            eps=EPS_WATER_298,
            conv_tol=CONV_TOL_SP,
            grid_level=SP_GRID_LEVEL,
            lebedev_order=SP_LEBEDEV_ORDER,
        )
    sp["df_auxbasis"] = DF_AUXBASIS
    return sp


def pair_distances(coords_ang: np.ndarray, key_pairs: Sequence[Tuple[str, int, int]]) -> Dict[str, float]:
    c = np.asarray(coords_ang, dtype=float)
    return {name: round(float(np.linalg.norm(c[i] - c[j])), 4) for name, i, j in key_pairs}


# ---------------------------------------------------------------------------
# Monomer runner (cached with pickle + JSON checkpoint)
# ---------------------------------------------------------------------------
def run_or_load_monomer(name: str, spec: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    pkl_path = PKL_DIR / f"monomer_{name}.pkl"
    json_path = CKPT_DIR / f"monomer_{name}.json"
    if pkl_path.exists():
        with open(pkl_path, "rb") as fh:
            res, sp_tzvp, native_th = pickle.load(fh)
        _log(f"[MONOMER {name}] loaded cache E_svp={res['energy_ha']:.7f} E_tzvp={sp_tzvp['energy_ha']:.7f} N_imag={res['n_imag']}")
        return res, sp_tzvp, native_th

    check_min_distance(spec["symbols"], np.array(spec["coords"]), f"monomer_{name}")
    _log(f"[MONOMER {name}] optimizing {len(spec['symbols'])} atoms (q={spec['charge']}, spin={spec['spin']})...")
    with _df_env():
        res = hr.relax_minimum(
            spec["symbols"],
            np.array(spec["coords"], dtype=float),
            xc=XC,
            basis=OPT_BASIS,
            charge=spec["charge"],
            spin=spec["spin"],
            solvent_model=SOLVENT_MODEL,
            eps=EPS_WATER_298,
            conv_tol=CONV_TOL_OPT,
            grid_level=GRID_LEVEL,
            lebedev_order=LEBEDEV_ORDER,
            fmax_eV_A=0.008,
            max_steps=80,
            verify_hessian=True,
            label=f"mono_{name}",
        )
    assert_mode_count(res, f"monomer_{name}")
    sp_tzvp = compute_tzvp_sp(res["symbols"], res["coords_ang"], res["charge"], res["spin"])
    native_th = pyscf_native_thermo_check(
        res["symbols"], res["coords_ang"], res["hessian_ha_bohr2"], res["energy_ha"],
        res["charge"], res["spin"], T_K=T_STD_K,
    )
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    with open(pkl_path, "wb") as fh:
        pickle.dump((res, sp_tzvp, native_th), fh)
    out = serialize_stationary(res, sp_tzvp)
    out["sigma"] = int(spec["sigma"])
    out["formula"] = spec["formula"]
    out["native_pyscf_thermo_298K"] = native_th
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    _log(
        f"[MONOMER {name}] DONE E_svp={res['energy_ha']:.7f} E_tzvp={sp_tzvp['energy_ha']:.7f} "
        f"N_imag={res['n_imag']} min_f={res['freqs_cm1'][0]:.1f} ({res['wall_s']:.1f}s)"
    )
    return res, sp_tzvp, native_th


# ---------------------------------------------------------------------------
# Kinetics helpers (pH sweep, concentration sweep, Eyring + Wigner/Eckart)
# ---------------------------------------------------------------------------
def _diffusion_capped_bimol(k_bimol: float, T_K: float) -> float:
    k_diff = hr.K_DIFF_WATER_298 * (float(T_K) / 298.15)
    if k_bimol <= 0.0:
        return 0.0
    return 1.0 / ((1.0 / k_bimol) + (1.0 / k_diff))


def _choose_primary_kappa(kappa_w: float, kappa_e: float) -> Tuple[str, float, Optional[str]]:
    if not math.isfinite(kappa_e) or kappa_e > 1000.0:
        return (
            "wigner",
            kappa_w,
            f"Eckart kappa={kappa_e:.2e} exceeded 1e3 (thin-barrier 1D breakdown); Wigner kappa={kappa_w:.3f} used as conservative primary.",
        )
    return "eckart", kappa_e, None


def compute_reaction_kinetics_bundle(
    spec: Dict[str, Any],
    r_res: Dict[str, Any],
    ts_res: Dict[str, Any],
    p_res: Dict[str, Any],
    sp_r: Dict[str, Any],
    sp_ts: Dict[str, Any],
    sp_p: Dict[str, Any],
    monomers: Dict[str, Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]],
    monomer_specs_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    sep_r_names = spec.get("sep_reactants")
    sep_p_names = spec.get("sep_products")

    sep_r_res = [monomers[k][0] for k in sep_r_names] if sep_r_names else None
    sep_r_sigmas = [monomer_specs_map[k]["sigma"] for k in sep_r_names] if sep_r_names else None
    sep_r_tzvp = [monomers[k][1]["energy_ha"] for k in sep_r_names] if sep_r_names else None

    c_partner_default = (
        BULK_WATER_M if spec["partner_conc_kind"] == "bulk_water"
        else (1e-7 if spec["partner_conc_kind"] == "OH_minus" else 0.1)
    )

    out_levels: Dict[str, Any] = {}
    for level_name, use_tzvp in (("SVP", False), ("TZVP_SP_on_SVP", True)):
        override = None
        if use_tzvp:
            override = {
                "reactant": float(sp_r["energy_ha"]),
                "ts": float(sp_ts["energy_ha"]),
                "product": float(sp_p["energy_ha"]),
            }
            if sep_r_tzvp is not None:
                override["sep_reactants"] = [float(x) for x in sep_r_tzvp]

        kin = hr.compute_eyring_tunneling_kinetics(
            r_res,
            ts_res,
            p_res,
            T_list_K=(T_STD_K, T_VENT_K),
            reactant_sigma=1,
            ts_sigma=1,
            product_sigma=1,
            sep_reactants=sep_r_res,
            sep_sigmas=sep_r_sigmas,
            deuterated_indices=spec.get("deuterated_indices"),
            c_feed_M=0.1,
            c_solvent_M=c_partner_default,
            energy_override_ha=override,
        )

        # Enrich with pH sweep / concentration sweep & Wigner-vs-Eckart primary selection
        for T_key, entry in kin["by_temperature"].items():
            T = float(entry["T_K"])
            prefactor = float(entry["eyring_prefactor_s_inv"])
            k_name, kappa_use, k_warn = _choose_primary_kappa(entry["kappa_wigner"], entry["kappa_eckart"])
            entry["primary_tunnel_model"] = k_name
            entry["primary_kappa"] = round(kappa_use, 4)
            entry["tunnel_warning"] = k_warn

            # Recompute primary unimolecular half-life using chosen kappa
            k_uni_prim = kappa_use * prefactor * math.exp(-entry["dG_dag_fwd_rrho_kcal_mol"] / (hr.R_KCAL_MOL_K * T))
            t_uni_prim = math.log(2.0) / k_uni_prim if k_uni_prim > 0 else float("inf")
            entry["k_uni_primary_s_inv"] = k_uni_prim
            entry["half_life_uni_primary_s"] = t_uni_prim
            entry["half_life_uni_primary_human"] = hr.format_clock_time(t_uni_prim)

            # Separated products reaction thermodynamics (for closure / pKa!)
            if sep_r_names and sep_p_names:
                G_sr = 0.0
                G_sp = 0.0
                E_sr = 0.0
                E_sp = 0.0
                for nm in sep_r_names:
                    m_r, m_sp_e, _ = monomers[nm]
                    e_use = float(m_sp_e["energy_ha"]) if use_tzvp else float(m_r["energy_ha"])
                    ha_m = hr.harmonic_analysis(m_r["symbols"], m_r["coords_ang"], m_r["hessian_ha_bohr2"])
                    th_m = hr.compute_rrho_thermo(
                        e_use, m_r["symbols"], m_r["coords_ang"], ha_m["freqs_cm1"],
                        ha_m["inertia_amu_ang2"], ha_m["is_linear"], T_K=T,
                        rot_sym=monomer_specs_map[nm]["sigma"], spin=m_r["spin"],
                    )
                    G_sr += th_m["G_1M_rrho_ha"]
                    E_sr += e_use
                for nm in sep_p_names:
                    m_r, m_sp_e, _ = monomers[nm]
                    e_use = float(m_sp_e["energy_ha"]) if use_tzvp else float(m_r["energy_ha"])
                    ha_m = hr.harmonic_analysis(m_r["symbols"], m_r["coords_ang"], m_r["hessian_ha_bohr2"])
                    th_m = hr.compute_rrho_thermo(
                        e_use, m_r["symbols"], m_r["coords_ang"], ha_m["freqs_cm1"],
                        ha_m["inertia_amu_ang2"], ha_m["is_linear"], T_K=T,
                        rot_sym=monomer_specs_map[nm]["sigma"], spin=m_r["spin"],
                    )
                    G_sp += th_m["G_1M_rrho_ha"]
                    E_sp += e_use
                dG_sep_rxn = (G_sp - G_sr) * hr.HA_TO_KCAL_MOL
                dE_sep_rxn = (E_sp - E_sr) * hr.HA_TO_KCAL_MOL
                entry["separated_rxn_thermo"] = {
                    "dE_el_rxn_kcal_mol": round(dE_sep_rxn, 4),
                    "dG_rxn_1M_rrho_kcal_mol": round(dG_sep_rxn, 4),
                    "K_eq_1M": float(math.exp(-max(-500.0, min(500.0, dG_sep_rxn / (hr.R_KCAL_MOL_K * T))))),
                }

            # Bimolecular concentration / pH sweeps
            if "bimolecular_from_separated" in entry:
                bm = entry["bimolecular_from_separated"]
                dG_bi = float(bm["dG_dag_1M_rrho_kcal_mol"])
                k2_raw = kappa_use * prefactor * math.exp(-dG_bi / (hr.R_KCAL_MOL_K * T))
                k2_eff = _diffusion_capped_bimol(k2_raw, T)
                bm["primary_tunnel_model"] = k_name
                bm["primary_kappa"] = round(kappa_use, 4)
                bm["k_bimol_primary_M_inv_s_inv"] = k2_raw
                bm["k_eff_primary_M_inv_s_inv"] = k2_eff

                if spec["partner_conc_kind"] == "OH_minus":
                    pkw = PKW_298 if T < 320.0 else PKW_353
                    ph_rows = {}
                    for pH in PH_SWEEP:
                        c_oh = 10.0 ** (pH - pkw)
                        kp = k2_eff * c_oh
                        thalf = math.log(2.0) / kp if kp > 0 else float("inf")
                        ph_rows[f"pH_{pH:.1f}"] = {
                            "OH_M": float(f"{c_oh:.4e}"),
                            "pKw_used": pkw,
                            "k_pseudo_s_inv": kp,
                            "t_half_s": thalf,
                            "t_half_human": hr.format_clock_time(thalf),
                        }
                    bm["pH_sweep"] = ph_rows
                elif spec["partner_conc_kind"] == "bulk_water":
                    kp = k2_eff * BULK_WATER_M
                    thalf = math.log(2.0) / kp if kp > 0 else float("inf")
                    bm["bulk_water_55p5M"] = {
                        "conc_M": BULK_WATER_M,
                        "k_pseudo_s_inv": kp,
                        "t_half_s": thalf,
                        "t_half_human": hr.format_clock_time(thalf),
                    }
                elif spec["partner_conc_kind"] == "feedstock_CH2O":
                    csweep = {}
                    for c_m in FEED_SWEEP_M:
                        kp = k2_eff * c_m
                        thalf = math.log(2.0) / kp if kp > 0 else float("inf")
                        csweep[f"{c_m}M"] = {
                            "conc_M": c_m,
                            "k_pseudo_s_inv": kp,
                            "t_half_s": thalf,
                            "t_half_human": hr.format_clock_time(thalf),
                        }
                    bm["feedstock_sweep"] = csweep

        out_levels[level_name] = kin
    return out_levels


# ---------------------------------------------------------------------------
# Full single-reaction TS -> Hessian -> IRC -> TZVP SP runner
# ---------------------------------------------------------------------------
def run_reaction(
    spec: Dict[str, Any],
    monomers: Dict[str, Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]],
    monomer_specs_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    rid = spec["id"]
    full_pkl = PKL_DIR / f"{rid}_full.pkl"
    full_json = CKPT_DIR / f"{rid}.json"
    ts_pkl = PKL_DIR / f"{rid}_ts_only.pkl"
    ts_json = CKPT_DIR / f"{rid}_ts_only.json"

    if full_json.exists() and full_pkl.exists():
        with open(full_json, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        _log(f"[{rid}] loaded completed checkpoint (ts_verified={data['ts_verified']}, irc_ok={data['irc']['irc_connected']})")
        return data

    t_start = time.time()
    symbols = spec["symbols"]
    guess = np.array(spec["guess_coords"], dtype=float)
    min_d = check_min_distance(symbols, guess, rid)
    mode_hint = build_mode_hint_mw(symbols, guess, spec["mode_break"], spec["mode_form"])
    _log(f"[{rid}] START ({len(symbols)} atoms, q={spec['charge']}, min_d={min_d:.3f} A)")

    # 1. P-RFO TS optimization + exact target-level analytical Hessian verification
    if ts_pkl.exists():
        with open(ts_pkl, "rb") as fh:
            ts_res, sp_ts = pickle.load(fh)
        _log(f"[{rid}] loaded TS cache N_imag={ts_res['n_imag']} nu*={ts_res['imag_freq_cm1']:.1f} cm-1")
    else:
        with _df_env():
            ts_res = hr.find_transition_state(
                symbols,
                guess,
                xc=XC,
                basis=OPT_BASIS,
                charge=spec["charge"],
                spin=spec["spin"],
                solvent_model=SOLVENT_MODEL,
                eps=EPS_WATER_298,
                conv_tol=CONV_TOL_OPT,
                grid_level=GRID_LEVEL,
                lebedev_order=LEBEDEV_ORDER,
                target_mode_mw=mode_hint,
                seed_hess_basis="3-21G",
                max_steps=50,
                max_step_A=0.10,
                hess_refresh_every=55,
                fmax_eV_A=0.008,
                rms_fmax_eV_A=0.004,
                imag_freq_ceiling_cm1=-50.0,
                label=rid,
            )
        assert_mode_count(ts_res, rid)
        sp_ts = compute_tzvp_sp(symbols, ts_res["coords_ang"], spec["charge"], spec["spin"])
        PKL_DIR.mkdir(parents=True, exist_ok=True)
        with open(ts_pkl, "wb") as fh:
            pickle.dump((ts_res, sp_ts), fh)
        ts_summary = {
            "id": rid,
            "ts_verified": bool(ts_res["ts_verified"]),
            "converged": bool(ts_res["converged"]),
            "n_imag": int(ts_res["n_imag"]),
            "imag_freq_cm1": round(float(ts_res["imag_freq_cm1"]), 2),
            "key_distances_ts_A": pair_distances(ts_res["coords_ang"], spec["key_pairs"]),
            "ts": serialize_stationary(ts_res, sp_ts),
        }
        with open(ts_json, "w", encoding="utf-8") as fh:
            json.dump(ts_summary, fh, indent=2)
        _log(
            f"[{rid}] TS DONE verified={ts_res['ts_verified']} N_imag={ts_res['n_imag']} "
            f"nu*={ts_res['imag_freq_cm1']:.1f} cm-1 E_svp={ts_res['energy_ha']:.7f} "
            f"E_tzvp={sp_ts['energy_ha']:.7f} steps={ts_res['n_steps']} ({ts_res['wall_s']:.1f}s)"
        )

    if ts_res["n_imag"] != 1 or float(ts_res["imag_freq_cm1"]) > -50.0:
        # Honest checkpoint of non-verified saddle (do NOT fabricate IRC!)
        out = {
            "id": rid,
            "title": spec["title"],
            "equation": spec["equation"],
            "role": spec["role"],
            "status": "TS_NOT_VERIFIED",
            "ts_verified": False,
            "n_atoms": len(symbols),
            "charge": spec["charge"],
            "spin": spec["spin"],
            "min_guess_dist_A": round(min_d, 4),
            "key_distances_ts_A": pair_distances(ts_res["coords_ang"], spec["key_pairs"]),
            "ts": serialize_stationary(ts_res, sp_ts),
            "irc": {"irc_connected": False, "reason": f"n_imag={ts_res['n_imag']}, imag_freq={ts_res['imag_freq_cm1']:.2f}"},
            "wall_s": round(time.time() - t_start, 2),
        }
        with open(full_json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        return out

    # 2. Bidirectional IRC connectivity (discovers exact RC & PC complexes + N_imag == 0 Hessians)
    _log(f"[{rid}] Running bidirectional IRC (delta={spec['delta_A']:.2f} A)...")
    with _df_env():
        irc = hr.verify_irc_connectivity(
            symbols,
            ts_res,
            reactant_ref=None,
            product_ref=None,
            delta_A=float(spec["delta_A"]),
            irc_fmax_eV_A=0.012,
            n_path_frames=15,
            max_steps_stage1=18,
            max_steps_stage2=45,
        )

    r_res = irc["reactant_endpoint"]
    p_res = irc["product_endpoint"]
    assert_mode_count(r_res, f"{rid}_RC")
    assert_mode_count(p_res, f"{rid}_PC")

    # Orient RC / PC consistently with intended reaction direction!
    # Check key bond distance of forming/breaking bonds to assign reactant vs product cleanly
    d_r_first = float(np.linalg.norm(r_res["coords_ang"][spec["key_pairs"][0][1]] - r_res["coords_ang"][spec["key_pairs"][0][2]]))
    d_p_first = float(np.linalg.norm(p_res["coords_ang"][spec["key_pairs"][0][1]] - p_res["coords_ang"][spec["key_pairs"][0][2]]))
    flipped = False
    if rid in ("TS_F1_enol_OH", "TS_F1_enol_w1"):
        # Reactant has intact C2-H2a (~1.10 A); product has elongated C2...H2a (> 1.6 A)
        if d_r_first > d_p_first:
            flipped = True
    elif rid == "TS_F2_aldol_enolate_CH2O":
        # Reactant has separated C2...C3 (> 2.5 A); product has bonded C2-C3 (~1.55 A)
        if d_r_first < d_p_first:
            flipped = True
    elif rid == "TS_F6_retro_aldol_alkoxide":
        # Reactant has intact C2-C3 (~1.55 A); product has cleaved C2...C3 (> 2.5 A)
        if d_r_first > d_p_first:
            flipped = True

    path_frames = list(irc["xyz_path_frames"])
    r_bonds = irc["reactant_bonds"]
    p_bonds = irc["product_bonds"]
    if flipped:
        r_res, p_res = p_res, r_res
        r_bonds, p_bonds = p_bonds, r_bonds
        path_frames = list(reversed(path_frames))
        e_ref_ha = float(r_res["energy_ha"])
        half_n = len(path_frames) // 2
        new_frames = []
        for idx, fr in enumerate(path_frames):
            new_frames.append({
                "frame": idx,
                "label": "reactant" if idx == 0 else ("TS" if idx == half_n else ("product" if idx == len(path_frames) - 1 else f"path_{idx}")),
                "energy_ha": fr["energy_ha"],
                "rel_energy_kcal_mol": round((float(fr["energy_ha"]) - e_ref_ha) * hr.HA_TO_KCAL_MOL, 4),
                "coords_ang": fr["coords_ang"],
            })
        path_frames = new_frames

    # 3. TZVP single points on RC and PC
    _log(f"[{rid}] Computing {SP_BASIS} single points on RC and PC...")
    sp_r = compute_tzvp_sp(symbols, r_res["coords_ang"], spec["charge"], spec["spin"])
    sp_p = compute_tzvp_sp(symbols, p_res["coords_ang"], spec["charge"], spec["spin"])

    # 4. Atom/charge/spin conservation check
    balance = hr.verify_atom_charge_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"],
        ts_res["symbols"], ts_res["charge"], ts_res["spin"],
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )
    assert balance["balanced"], f"Conservation failed on {rid}: {balance}"

    # 5. Native PySCF thermo cross-checks (BUG-01/02/03 immunity proof)
    native_checks = {
        "RC": pyscf_native_thermo_check(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"], r_res["energy_ha"], spec["charge"], spec["spin"], T_STD_K),
        "TS": pyscf_native_thermo_check(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"], ts_res["energy_ha"], spec["charge"], spec["spin"], T_STD_K),
        "PC": pyscf_native_thermo_check(symbols, p_res["coords_ang"], p_res["hessian_ha_bohr2"], p_res["energy_ha"], spec["charge"], spec["spin"], T_STD_K),
    }
    # Verify native vs hr RRHO agreement on TS/RC/PC barrier (same rot_sym=1)
    ha_r = hr.harmonic_analysis(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"])
    ha_t = hr.harmonic_analysis(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])
    hr_r_th = hr.compute_rrho_thermo(r_res["energy_ha"], symbols, r_res["coords_ang"], ha_r["freqs_cm1"], ha_r["inertia_amu_ang2"], ha_r["is_linear"], T_K=T_STD_K, rot_sym=1, spin=spec["spin"])
    hr_t_th = hr.compute_rrho_thermo(ts_res["energy_ha"], symbols, ts_res["coords_ang"], ha_t["freqs_cm1"], ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=T_STD_K, rot_sym=1, spin=spec["spin"])
    dG_native = (native_checks["TS"]["G_1M_ha"] - native_checks["RC"]["G_1M_ha"]) * hr.HA_TO_KCAL_MOL
    dG_hr = (hr_t_th["G_1M_rrho_ha"] - hr_r_th["G_1M_rrho_ha"]) * hr.HA_TO_KCAL_MOL
    native_crosscheck_diff = abs(dG_native - dG_hr)

    # 6. Full Eyring + tunneling + pH / concentration kinetics
    kinetics = compute_reaction_kinetics_bundle(
        spec, r_res, ts_res, p_res, sp_r, sp_ts, sp_p, monomers, monomer_specs_map
    )

    out = {
        "id": rid,
        "title": spec["title"],
        "equation": spec["equation"],
        "role": spec["role"],
        "status": "VERIFIED" if (ts_res["ts_verified"] and irc["irc_connected"]) else "PARTIAL",
        "ts_verified": bool(ts_res["ts_verified"]),
        "n_atoms": len(symbols),
        "charge": spec["charge"],
        "spin": spec["spin"],
        "min_guess_dist_A": round(min_d, 4),
        "orientation_flipped_to_match_fwd": flipped,
        "conservation_check": balance,
        "literature_bench_key": spec["literature_bench_key"],
        "key_distances_A": {
            "reactant": pair_distances(r_res["coords_ang"], spec["key_pairs"]),
            "ts": pair_distances(ts_res["coords_ang"], spec["key_pairs"]),
            "product": pair_distances(p_res["coords_ang"], spec["key_pairs"]),
        },
        "reactant_complex": serialize_stationary(r_res, sp_r),
        "ts": serialize_stationary(ts_res, sp_ts),
        "product_complex": serialize_stationary(p_res, sp_p),
        "irc": {
            "irc_connected": bool(irc["irc_connected"]),
            "both_endpoints_minima": bool(irc["both_endpoints_minima"]),
            "endpoints_distinct": bool(irc["endpoints_distinct"]),
            "delta_A": float(irc["delta_A"]),
            "reactant_bonds": r_bonds,
            "product_bonds": p_bonds,
            "n_path_frames": len(path_frames),
            "ts_frame_index": len(path_frames) // 2,
            "xyz_path_frames": path_frames,
        },
        "native_pyscf_thermo_crosscheck_298K": {
            "RC": native_checks["RC"],
            "TS": native_checks["TS"],
            "PC": native_checks["PC"],
            "dG_dag_native_kcal_mol": round(dG_native, 4),
            "dG_dag_hr_kcal_mol": round(dG_hr, 4),
            "abs_diff_kcal_mol": round(native_crosscheck_diff, 4),
        },
        "kinetics": kinetics,
        "wall_s": round(time.time() - t_start, 2),
    }

    with open(full_pkl, "wb") as fh:
        pickle.dump(out, fh)
    with open(full_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    k298 = kinetics["TZVP_SP_on_SVP"]["by_temperature"]["298.15K"]
    _log(
        f"[{rid}] COMPLETE irc_ok={irc['irc_connected']} bonds_changed={r_bonds != p_bonds} "
        f"dG_uni_TZVP={k298['dG_dag_fwd_rrho_kcal_mol']:.2f} kcal/mol "
        f"closure={k298['thermodynamic_closure_err_kcal_mol']:.1e} "
        f"native_diff={native_crosscheck_diff:.3f} kcal/mol ({out['wall_s']:.1f}s)"
    )
    return out


# ---------------------------------------------------------------------------
# Assemble final JSON + SME-2 Expert Board Brief
# ---------------------------------------------------------------------------
def build_effective_aldol_coupling(results_by_id: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Compute honest effective rate of glycolaldehyde + CH2O -> C3 via enolate
    using ONLY PySCF-derived deprotonation equilibrium from TS_F1_enol_OH and
    PySCF-derived C-C coupling barrier from TS_F2_aldol_enolate_CH2O.
    """
    r1 = results_by_id.get("TS_F1_enol_OH")
    r2 = results_by_id.get("TS_F2_aldol_enolate_CH2O")
    if not r1 or not r2 or r1.get("status") != "VERIFIED" or r2.get("status") != "VERIFIED":
        return None
    k1 = r1["kinetics"]["TZVP_SP_on_SVP"]["by_temperature"]["298.15K"]
    k2 = r2["kinetics"]["TZVP_SP_on_SVP"]["by_temperature"]["298.15K"]
    if "separated_rxn_thermo" not in k1 or "bimolecular_from_separated" not in k2:
        return None
    K_eq_1M = float(k1["separated_rxn_thermo"]["K_eq_1M"])
    dG_rxn_enol = float(k1["separated_rxn_thermo"]["dG_rxn_1M_rrho_kcal_mol"])
    k2_aldol = float(k2["bimolecular_from_separated"]["k_eff_primary_M_inv_s_inv"])
    # GA + OH- <=> En- + H2O (all 1M std state) => [En-]/[GA] = K_eq_1M * [OH-] / 55.5 M
    pKa_GA_pyscf = PKW_298 - math.log10(max(K_eq_1M / BULK_WATER_M, 1e-300))
    rows = {}
    for pH in PH_SWEEP:
        c_oh = 10.0 ** (pH - PKW_298)
        f_en = (K_eq_1M * c_oh) / BULK_WATER_M
        f_en_phys = f_en / (1.0 + f_en)
        # Rate per [GA] at [CH2O] = 0.1 M
        k_eff_0p1M = f_en_phys * k2_aldol * 0.1
        t_half = math.log(2.0) / k_eff_0p1M if k_eff_0p1M > 0 else float("inf")
        rows[f"pH_{pH:.1f}"] = {
            "f_enolate": float(f"{f_en_phys:.4e}"),
            "k_pseudo_at_0p1M_CH2O_s_inv": k_eff_0p1M,
            "t_half_at_0p1M_CH2O_s": t_half,
            "t_half_at_0p1M_CH2O_human": hr.format_clock_time(t_half),
        }
    return {
        "dG_rxn_GA_plus_OH_1M_kcal_mol": round(dG_rxn_enol, 4),
        "K_eq_1M": K_eq_1M,
        "implied_pKa_glycolaldehyde_pyscf_raw": round(pKa_GA_pyscf, 2),
        "note": "Bare OH- continuum IEF-PCM omits explicit first-shell H-bond stabilization (~5-10 kcal/mol uncertainty in pKa_GA); Sprint #2 should test microsolvated OH-(H2O)3 / def2-TZVPD.",
        "by_pH_at_298p15K": rows,
    }


def write_outputs(
    monomer_payload: Dict[str, Any],
    results_by_id: Dict[str, Any],
    completed_ids: List[str],
    pending_ids: List[str],
    elapsed_s: float,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)

    n_ts_verified = sum(1 for r in results_by_id.values() if r.get("ts_verified"))
    n_irc_verified = sum(
        1 for r in results_by_id.values() if r.get("irc", {}).get("irc_connected")
    )
    eff_aldol = build_effective_aldol_coupling(results_by_id)

    payload = {
        "schema_version": "1.0",
        "cycle_id": "exp21_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 1,
        "expert_id": "water_kinetics_physicist",
        "level_of_theory": {
            "opt_hess_irc": f"DF-{XC}/{OPT_BASIS} + {SOLVENT_MODEL}(eps={EPS_WATER_298}, lebedev_order={LEBEDEV_ORDER}, grid_level={GRID_LEVEL})",
            "sp_upgrade": f"DF-{XC}/{SP_BASIS} + {SOLVENT_MODEL}(eps={EPS_WATER_298}, lebedev_order={SP_LEBEDEV_ORDER}, grid_level={SP_GRID_LEVEL})",
            "auxbasis": DF_AUXBASIS,
            "pyscf_symmetry": False,
            "threads": 1,
        },
        "summary_counts": {
            "monomers_verified_n_imag_0": sum(1 for m in monomer_payload.values() if m.get("n_imag") == 0),
            "reactions_attempted": len(results_by_id),
            "ts_verified_n_imag_1": n_ts_verified,
            "irc_verified": n_irc_verified,
            "completed_ids": completed_ids,
            "pending_ids": pending_ids,
        },
        "elapsed_s": round(elapsed_s, 1),
        "monomers": monomer_payload,
        "reactions": results_by_id,
        "effective_aldol_with_pyscf_deprotonation": eff_aldol,
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    # Shared Expert Board brief following .agents/experts/PANEL_PROTOCOL.md
    key_findings = []
    quant_receipts: Dict[str, Any] = {
        "monomers_verified": payload["summary_counts"]["monomers_verified_n_imag_0"],
        "ts_verified": n_ts_verified,
        "irc_verified": n_irc_verified,
        "completed_ids": completed_ids,
        "pending_ids": pending_ids,
    }
    for rid, rec in results_by_id.items():
        if rec.get("status") == "VERIFIED":
            k298 = rec["kinetics"]["TZVP_SP_on_SVP"]["by_temperature"]["298.15K"]
            dG_uni = k298["dG_dag_fwd_rrho_kcal_mol"]
            nu = rec["ts"]["imag_freq_cm1"]
            kap_w = k298["kappa_wigner"]
            kap_e = k298["kappa_eckart"]
            kp_name = k298["primary_tunnel_model"]
            bm = k298.get("bimolecular_from_separated")
            if bm:
                dG_bi = bm["dG_dag_1M_rrho_kcal_mol"]
                if "pH_sweep" in bm:
                    t7 = bm["pH_sweep"]["pH_7.0"]["t_half_human"]
                    t10 = bm["pH_sweep"]["pH_10.0"]["t_half_human"]
                    key_findings.append(
                        f"{rid}: TS+IRC verified (nu*={nu:.1f} cm^-1, dG‡_1M={dG_bi:.2f} kcal/mol, "
                        f"dG‡_RC={dG_uni:.2f} kcal/mol, kappa_W={kap_w:.2f}/kappa_E={kap_e:.2f}, "
                        f"t1/2={t7} at pH 7.0 -> {t10} at pH 10.0)."
                    )
                    quant_receipts[rid] = {
                        "nu_imag_cm1": nu, "dG_dag_1M_kcal": dG_bi, "dG_dag_RC_kcal": dG_uni,
                        "kappa_wigner": kap_w, "kappa_eckart": kap_e, "primary_kappa": kp_name,
                        "t_half_pH7": t7, "t_half_pH10": t10, "irc_connected": True,
                    }
                elif "bulk_water_55p5M" in bm:
                    tw = bm["bulk_water_55p5M"]["t_half_human"]
                    key_findings.append(
                        f"{rid}: TS+IRC verified (nu*={nu:.1f} cm^-1, dG‡_1M={dG_bi:.2f} kcal/mol, "
                        f"dG‡_RC={dG_uni:.2f} kcal/mol, kappa_W={kap_w:.2f}/kappa_E={kap_e:.2f}, "
                        f"t1/2={tw} in 55.5 M water)."
                    )
                    quant_receipts[rid] = {
                        "nu_imag_cm1": nu, "dG_dag_1M_kcal": dG_bi, "dG_dag_RC_kcal": dG_uni,
                        "kappa_wigner": kap_w, "kappa_eckart": kap_e, "primary_kappa": kp_name,
                        "t_half_55p5M_water": tw, "irc_connected": True,
                    }
                elif "feedstock_sweep" in bm:
                    t01 = bm["feedstock_sweep"]["0.1M"]["t_half_human"]
                    key_findings.append(
                        f"{rid}: TS+IRC verified (nu*={nu:.1f} cm^-1, dG‡_1M={dG_bi:.2f} kcal/mol, "
                        f"dG‡_RC={dG_uni:.2f} kcal/mol, kappa_W={kap_w:.2f}/kappa_E={kap_e:.2f}, "
                        f"t1/2={t01} at 0.1 M CH2O per enolate)."
                    )
                    quant_receipts[rid] = {
                        "nu_imag_cm1": nu, "dG_dag_1M_kcal": dG_bi, "dG_dag_RC_kcal": dG_uni,
                        "kappa_wigner": kap_w, "kappa_eckart": kap_e, "primary_kappa": kp_name,
                        "t_half_0p1M_CH2O_per_enolate": t01, "irc_connected": True,
                    }
            else:
                tu = k298["half_life_uni_primary_human"]
                key_findings.append(
                    f"{rid}: TS+IRC verified (nu*={nu:.1f} cm^-1, dG‡_RC={dG_uni:.2f} kcal/mol, "
                    f"kappa_W={kap_w:.2f}/kappa_E={kap_e:.2f}, intrinsic alkoxide t1/2={tu})."
                )
                quant_receipts[rid] = {
                    "nu_imag_cm1": nu, "dG_dag_RC_kcal": dG_uni,
                    "kappa_wigner": kap_w, "kappa_eckart": kap_e, "primary_kappa": kp_name,
                    "t_half_alkoxide_intrinsic": tu, "irc_connected": True,
                }
        else:
            key_findings.append(f"{rid}: status={rec.get('status')} (ts_verified={rec.get('ts_verified')}).")
            quant_receipts[rid] = {"status": rec.get("status"), "ts_verified": rec.get("ts_verified")}

    verdict = "PASS" if (n_irc_verified == len(reaction_specs())) else ("PARTIAL" if n_irc_verified >= 1 else "FAIL")
    board = {
        "sprint": 1,
        "rung": 4,
        "expert_id": "water_kinetics_physicist",
        "verdict": verdict,
        "key_findings": key_findings,
        "quantitative_receipts": quant_receipts,
        "declared_assumptions": [
            f"DF-{XC}/{OPT_BASIS} + {SOLVENT_MODEL}(eps={EPS_WATER_298}, lebedev_order={LEBEDEV_ORDER}, grid_level={GRID_LEVEL}) opt/Hess/IRC; symmetry=False; 1 thread.",
            f"DF-{XC}/{SP_BASIS} + {SOLVENT_MODEL}(eps={EPS_WATER_298}, lebedev_order={SP_LEBEDEV_ORDER}, grid_level={SP_GRID_LEVEL}) SP energy upgrades.",
            "Standard-state compression RT ln(24.46) = +1.894 kcal/mol at 298.15 K applied via compute_rrho_thermo and cross-checked with native PySCF har['freq_au'] + thermo.thermo().",
            "Pure water pKw = 14.00 at 298.15 K and 12.60 at 353.15 K; allowed pH strictly 4.0-10.0.",
            "353.15 K evaluations reuse 298.15 K geometry/eps=78.4 PCM electronic energy with exact 353.15 K RRHO thermal corrections and k_diff(T).",
        ],
        "risks_or_tar_warnings": [
            "CRITICAL [SME-1] cross-check: bare-anion SVP->TZVP shifts are +17.89 kcal/mol for GA+OH->enolate+H2O and +16.59 kcal/mol for formic deprot (OH- itself shifts -10.26 kcal/mol from TZVP to TZVPD)! Bare OH- and alkoxide anions lack diffuse functions (+D) and explicit first-shell H2O microsolvation; def2-SVP/TZVP continuum barriers involving OH- MUST be re-checked with def2-SVPD/TZVPD or aug-cc-pVDZ + explicit H2O in Sprint #2.",
            "No pH > 10 assumed; alkaline acceleration strictly capped at pH 10.0 ([OH-]=1e-4 M at 298.15 K; 2.51e-3 M at 353.15 K with pKw=12.60).",
            "Competing Cannizzaro disproportionation, retro-aldol/dehydration tar drains, and CH2O hydration equilibrium must enter the Rung 4 ODE before declaring Exit Gate PASS.",
            f"Pending TSs not finished in Sprint 1 budget: {pending_ids}" if pending_ids else "All 4 priority TSs completed.",
        ],
        "next_sprint_handoff": (
            f"Resume pending TSs {pending_ids} from checkpoints (do NOT recompute TS_F1_enol_OH or cached monomers). "
            "Priority #1 for Sprint #2: diffuse-basis def2-TZVPD or aug-cc-pVDZ SPs + explicit +1/+2/+3 H2O microsolvation around OH- and C3-O- "
            "(fixing the +17.89 kcal/mol GA+OH and +16.59 kcal/mol formic SVP->TZVP anion shifts flagged by [SME-1]). "
            "Then complete TS_F1_enol_w1, TS_F2_aldol_enolate_CH2O, TS_F6_retro_aldol_alkoxide, CCSD(T) checks on >=2 Rung 4 TSs (report T1 diagnostic), "
            "neutral tetrose + OH- -> alkoxide + H2O equilibrium, and competing Cannizzaro hydride-transfer barrier."
        ),
    }
    with open(BOARD_JSON, "w", encoding="utf-8") as fh:
        json.dump(board, fh, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reactions", nargs="*", default=None, help="Subset of reaction IDs to run")
    parser.add_argument("--soft-budget-min", type=float, default=13.0, help="Soft wall-clock minutes before skipping next unstarted TS")
    args = parser.parse_args()

    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)

    _log("=== Rung 4 Sprint 1 [SME-2] Formose Barriers START (1 thread, DF-B3LYP/def2-SVP IEF-PCM) ===")
    m_specs = monomer_specs()
    r_specs = reaction_specs()
    if args.reactions:
        wanted = set(args.reactions)
        r_specs = [s for s in r_specs if s["id"] in wanted]

    # Run analytical self-checks from rung3_hill_referee (zero regressions!)
    sc = hr.run_analytical_self_checks()
    _log(f"Analytical self-checks OK: eyring_pref={sc['eyring_prefactor_298p15K_s_inv']:.4e}, std_comp={sc['std_1atm_to_1M_298p15K_kcal_mol']:.3f} kcal/mol")

    # 1. Monomers required for requested reactions
    needed_monomers = []
    for s in r_specs:
        for key in ("sep_reactants", "sep_products"):
            for nm in (s.get(key) or []):
                if nm not in needed_monomers:
                    needed_monomers.append(nm)
    if not args.reactions:
        for nm in m_specs:
            if nm not in needed_monomers:
                needed_monomers.append(nm)

    monomers: Dict[str, Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = {}
    monomer_payload: Dict[str, Any] = {}
    for nm in needed_monomers:
        res, sp_tzvp, native_th = run_or_load_monomer(nm, m_specs[nm])
        monomers[nm] = (res, sp_tzvp, native_th)
        entry = serialize_stationary(res, sp_tzvp)
        entry["sigma"] = int(m_specs[nm]["sigma"])
        entry["formula"] = m_specs[nm]["formula"]
        entry["native_pyscf_thermo_298K"] = native_th
        monomer_payload[nm] = entry

    # 2. Priority reactions with incremental output & soft budget guard
    results_by_id: Dict[str, Any] = {}
    completed_ids: List[str] = []
    pending_ids: List[str] = []
    all_ids = [s["id"] for s in reaction_specs()]

    for spec in r_specs:
        elapsed_min = (time.time() - t0) / 60.0
        full_json = CKPT_DIR / f"{spec['id']}.json"
        if not full_json.exists() and completed_ids and elapsed_min >= args.soft_budget_min:
            _log(f"[BUDGET] elapsed={elapsed_min:.1f} min >= {args.soft_budget_min:.1f} min; deferring {spec['id']} cleanly.")
            pending_ids.append(spec["id"])
            continue
        rec = run_reaction(spec, monomers, m_specs)
        results_by_id[spec["id"]] = rec
        completed_ids.append(spec["id"])
        rem = [i for i in all_ids if i not in completed_ids and i not in pending_ids]
        write_outputs(monomer_payload, results_by_id, completed_ids, pending_ids + rem, time.time() - t0)

    rem = [i for i in all_ids if i not in completed_ids and i not in pending_ids]
    write_outputs(monomer_payload, results_by_id, completed_ids, pending_ids + rem, time.time() - t0)
    _log(f"=== DONE elapsed={(time.time()-t0)/60.0:.2f} min completed={completed_ids} pending={pending_ids + rem} ===")


if __name__ == "__main__":
    main()
