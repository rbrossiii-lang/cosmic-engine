#!/usr/bin/env python3
"""
Rung 4 Sprint 2 — [SME-2] Formose Minimal 1->2 Autocatalytic Cycle Quantum Barriers.

Implements the Sprint #2 speed + diffuse-basis strategy addressing Safdi audit
lessons BUG-R4-01..06:
  - Strictly 1 single-threaded PySCF process (OMP/MKL/OPENBLAS=1, lib.num_threads(1))
  - Relative paths via Path(__file__) only (zero hardcoded machine paths)
  - symmetry=False everywhere; explicit auxbasis="def2-universal-jkfit" everywhere
  - grid_level=2, lebedev_order=17 for opt/Hess/IRC; grid_level=3 for SP upgrades
  - Phase A: Ultra-fast HF/3-21G (gas, falling back to IEF-PCM if needed) P-RFO
    pre-location + analytical Hessian verification (N_imag == 1 on target mode)
  - Phase B: Direct DFT P-RFO polish (max_step_A=0.06) seeded from HF/3-21G TS
    geometry + Hessian:
      * Neutrals: DF-B3LYP/def2-SVP + IEF-PCM (def2-TZVP g3 SP)
      * Anions:   DF-B3LYP/def2-SVPD + IEF-PCM (def2-TZVPD g3 SP)
    Followed by exact analytical Hessian verification (N_imag == 1, nu* <= -50 cm^-1)
    and bidirectional IRC connectivity (verify_irc_connectivity).
  - BUG-R4-01: pKw = 12.60 at 353.15 K ([OH-] = 10**(pH - 12.60)), explicit
    disclosure of eps=78.4 reuse vs real eps(353.15 K) ~ 60.9 and viscosity drop.
  - BUG-R4-03: Filter har["freq_au"] to positive real modes before native
    pyscf_thermo.thermo() on TSs and minima.
  - BUG-R4-04: Center coordinates at center of mass (COM) before recording dipoles
    so charged-ion dipoles are strictly origin-invariant.
  - BUG-R4-05: Strict spin conservation check (exact multiplicity match).
  - BUG-R4-06: Standardized Eckart->Wigner switch (|nu*| > 1800 cm^-1 or
    kappa_eckart > 1000 -> Wigner primary with Eckart disclosed).

Checkpoints EVERY completed HF seed, monomer, TS-only, IRC branch, and reaction
under results/rung4_self_copying_loop/checkpoints/s2_formose_*.json.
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
from pyscf import dft, lib, scf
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
PKL_DIR = CKPT_DIR / "_pkl_s2"
BOARD_DIR = RESULTS_DIR / "expert_board"
S1_CKPT_DIR = CKPT_DIR
S1_PKL_DIR = CKPT_DIR / "_pkl"
OUTPUT_JSON = RESULTS_DIR / "sprint2_formose_barriers.json"
BOARD_JSON = BOARD_DIR / "sprint2_water_kinetics_physicist.json"
LIVE_LOG = CKPT_DIR / "s2_formose_live.log"

# ---------------------------------------------------------------------------
# Theory levels & locked thermodynamic constants
# ---------------------------------------------------------------------------
XC = "B3LYP"
NEUTRAL_OPT_BASIS = "def2-SVP"
NEUTRAL_SP_BASIS = "def2-TZVP"
ANION_OPT_BASIS = "def2-SVPD"
ANION_SP_BASIS = "def2-TZVPD"
DF_AUXBASIS = "def2-universal-jkfit"
SOLVENT_MODEL = "IEF-PCM"
EPS_WATER_298 = 78.4
EPS_WATER_353_ACTUAL = 60.9  # Disclosed reference (energy reused at eps=78.4)
LEBEDEV_ORDER = 17
OPT_GRID_LEVEL = 2
SP_GRID_LEVEL = 3
CONV_TOL = 1e-9
P_ATM_PA = 101325.0
BULK_WATER_M = 55.5
T_STD_K = 298.15
T_VENT_K = 353.15
PH_SWEEP = [7.0, 8.0, 9.0, 10.0]
FEED_SWEEP_M = [0.001, 0.01, 0.1, 0.5, 1.0]
PKW_298 = 14.00
PKW_353 = 12.60  # Marshall & Franck (1981) Kw(80 C) ~ 2.51e-13
E_ANG_TO_DEBYE = 4.8032042512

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


def center_of_mass_ang(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    c = np.asarray(coords_ang, dtype=float)
    m = hr.get_masses_amu(symbols)
    return np.sum(c * m[:, None], axis=0) / np.sum(m)


def shift_to_com(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    c = np.asarray(coords_ang, dtype=float)
    return c - center_of_mass_ang(symbols, c)


def com_dipole_debye(mf: Any, symbols: Sequence[str], coords_ang: np.ndarray, charge: int) -> float:
    """Origin-invariant COM-centered dipole magnitude in Debye (BUG-R4-04)."""
    dip_orig = np.asarray(mf.dip_moment(unit="Debye", verbose=0), dtype=float)
    com = center_of_mass_ang(symbols, coords_ang)
    # mu(COM) = mu(0) - q * R_COM
    dip_com = dip_orig - float(charge) * com * E_ANG_TO_DEBYE
    return float(np.linalg.norm(dip_com))


def _build_pyscf_mf_s2(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    xc: str = XC,
    basis: str = NEUTRAL_OPT_BASIS,
    charge: int = 0,
    spin: int = 0,
    solvent_model: Optional[str] = SOLVENT_MODEL,
    eps: float = EPS_WATER_298,
    conv_tol: float = CONV_TOL,
    grid_level: int = OPT_GRID_LEVEL,
    lebedev_order: int = LEBEDEV_ORDER,
    max_cycle: int = 120,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    """Density-fitted RKS/UKS + IEF-PCM builder (symmetry=False, explicit jkfit)."""
    global _SCF_CALL_COUNT
    t_s = time.time()
    c_com = shift_to_com(symbols, coords_ang)
    mol = hr.build_pyscf_mol(symbols, c_com, basis=basis, charge=charge, spin=spin)
    if xc.upper() in ("HF", "RHF", "UHF"):
        mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    else:
        mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
        mf = mf.density_fit(auxbasis=DF_AUXBASIS)
        mf.xc = xc
        mf.grids.level = int(grid_level)
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.verbose = 0

    if solvent_model is not None:
        sm = solvent_model.upper()
        if sm in ("IEF-PCM", "IEFPCM", "PCM"):
            mf = mf.PCM()
            mf.with_solvent.method = "IEF-PCM"
            mf.with_solvent.eps = float(eps)
            mf.with_solvent.lebedev_order = int(lebedev_order)
            mf.with_solvent.verbose = 0
        elif sm == "DDCOSMO":
            mf = mf.ddCOSMO()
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
    _log(
        f"scf#{_SCF_CALL_COUNT} {xc}/{basis}({solvent_model or 'gas'}) "
        f"{len(symbols)}at q={charge} E={mf.e_tot:.7f} conv={mf.converged} "
        f"cyc={mf.cycles} dt={time.time()-t_s:.1f}s dm0={'Y' if dm0 is not None else 'N'}"
    )
    return mf


@contextlib.contextmanager
def _s2_env():
    prev_mf = hr.build_pyscf_mf
    prev_ckpt = hr.CKPT_DIR
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    hr.build_pyscf_mf = _build_pyscf_mf_s2
    hr.CKPT_DIR = PKL_DIR
    try:
        yield
    finally:
        hr.build_pyscf_mf = prev_mf
        hr.CKPT_DIR = prev_ckpt


# ---------------------------------------------------------------------------
# Strict hygiene & safety checks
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
    if min_d < 0.85:
        raise ValueError(f"Steric clash in {label}: min_d={min_d:.3f} A at {pair}")
    return min_d


def verify_strict_spin_and_balance(
    r_syms: Sequence[str], r_q: int, r_spin: int,
    t_syms: Sequence[str], t_q: int, t_spin: int,
    p_syms: Sequence[str], p_q: int, p_spin: int,
) -> Dict[str, Any]:
    """Strict atom/charge/spin check (BUG-R4-05: exact spin compatibility)."""
    bal = hr.verify_atom_charge_balance(r_syms, r_q, r_spin, t_syms, t_q, t_spin, p_syms, p_q, p_spin)
    exact_spin = (int(r_spin) == int(t_spin) == int(p_spin))
    bal["exact_spin_match"] = exact_spin
    bal["balanced"] = bool(bal["balanced"] and exact_spin)
    return bal


def assert_mode_count(res: Dict[str, Any], tag: str) -> None:
    n = len(res["symbols"])
    expected = 3 * n - 5 if res["is_linear"] else 3 * n - 6
    actual = len(res["freqs_cm1"])
    if actual != expected:
        raise AssertionError(
            f"BUG-03 mode-count violation on {tag}: got {actual}, expected {expected}"
        )


def build_mode_hint_mw(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    bonds_break: Sequence[Tuple[int, int]] = (),
    bonds_form: Sequence[Tuple[int, int]] = (),
) -> np.ndarray:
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
    return v_mw / max(float(np.linalg.norm(v_mw)), 1e-12)


def pair_distances(coords_ang: np.ndarray, key_pairs: Sequence[Tuple[str, int, int]]) -> Dict[str, float]:
    c = np.asarray(coords_ang, dtype=float)
    return {name: round(float(np.linalg.norm(c[i] - c[j])), 4) for name, i, j in key_pairs}


def pyscf_native_thermo_check(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    hess_ha_bohr2: np.ndarray,
    energy_ha: float,
    charge: int,
    spin: int,
    basis: str,
    T_K: float = T_STD_K,
) -> Dict[str, Any]:
    """
    Native PySCF harmonic_analysis + thermo.thermo cross-check.
    BUG-R4-03 fix: filters har["freq_au"] strictly to positive real modes
    before calling pyscf_thermo.thermo() on both minima and TSs!
    """
    c_com = shift_to_com(symbols, coords_ang)
    mol = hr.build_pyscf_mol(symbols, c_com, basis=basis, charge=charge, spin=spin)
    n = len(symbols)
    h4 = np.asarray(hess_ha_bohr2, dtype=float)
    if h4.ndim == 2:
        h4 = h4.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
    har = pyscf_thermo.harmonic_analysis(mol, h4)
    raw_freq_au = np.asarray(har["freq_au"])
    freq_au_real = np.array(
        [
            float(np.real(x))
            for x in raw_freq_au
            if abs(float(np.imag(x))) < 1e-12 and float(np.real(x)) > 0.0
        ],
        dtype=float,
    )
    stub = SimpleNamespace(mol=mol, e_tot=float(energy_ha))
    th = pyscf_thermo.thermo(stub, freq_au_real, temperature=float(T_K), pressure=P_ATM_PA)
    g_tot_1atm_ha = float(th["G_tot"][0])
    g_corr_1atm_kcal = (g_tot_1atm_ha - float(energy_ha)) * hr.HA_TO_KCAL_MOL
    std_comp_kcal = hr.R_KCAL_MOL_K * float(T_K) * math.log(hr.R_L_ATM_MOL_K * float(T_K))
    sym_num = int(th["sym_number"][0]) if isinstance(th["sym_number"], (list, tuple)) else int(th["sym_number"])
    return {
        "n_freq_total": int(len(raw_freq_au)),
        "n_freq_real_positive": int(len(freq_au_real)),
        "n_freq_imag": int(sum(1 for x in raw_freq_au if abs(float(np.imag(x))) > 1e-6)),
        "rot_sym_pyscf": sym_num,
        "ZPE_kcal_mol": round(float(th["ZPE"][0]) * hr.HA_TO_KCAL_MOL, 4),
        "G_corr_1atm_kcal_mol": round(g_corr_1atm_kcal, 4),
        "G_1atm_ha": g_tot_1atm_ha,
        "G_1M_ha": g_tot_1atm_ha + (std_comp_kcal / hr.HA_TO_KCAL_MOL),
        "filtered_positive_real_freq_au": True,
        "used_har_freq_au_directly": True,
    }


def _choose_primary_kappa(nu_imag_cm1: float, kappa_w: float, kappa_e: float) -> Tuple[str, float, Optional[str]]:
    """Standardized BUG-R4-06 switch: |nu*| > 1800 cm^-1 or kappa_e > 1000 -> Wigner primary."""
    if abs(float(nu_imag_cm1)) > 1800.0 or not math.isfinite(kappa_e) or kappa_e > 1000.0:
        return (
            "wigner",
            float(kappa_w),
            (
                f"Eckart 1D tunneling switched to Wigner primary "
                f"(|nu*|={abs(float(nu_imag_cm1)):.1f} cm^-1, kappa_E={kappa_e:.2e}, kappa_W={kappa_w:.3f})."
            ),
        )
    return "eckart", float(kappa_e), None


def _diffusion_capped_bimol(k_bimol: float, T_K: float) -> float:
    k_diff = hr.K_DIFF_WATER_298 * (float(T_K) / 298.15)
    if k_bimol <= 0.0:
        return 0.0
    return 1.0 / ((1.0 / k_bimol) + (1.0 / k_diff))


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


# ---------------------------------------------------------------------------
# Species & Reaction Definitions
# ---------------------------------------------------------------------------
def monomer_specs() -> Dict[str, Dict[str, Any]]:
    """Reference monomers in water (COM-centered upon build)."""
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
            "coords": [
                (0.1297955, -0.0071803, -0.0106568),
                (1.3335621, 0.0429365, 0.0349223),
                (-0.5056033, 0.9107786, -0.0646561),
                (-0.4296478, -0.9746747, -0.0015796),
            ],
            "charge": 0,
            "spin": 0,
            "sigma": 2,
            "formula": "CH2O",
        },
        "glycolaldehyde": {
            "symbols": ["C", "O", "H", "C", "O", "H", "H", "H"],
            "coords": [
                (0.000849, 0.009789, 0.0),
                (0.199909, 1.206175, 0.0),
                (-1.029001, -0.417636, 0.0),
                (1.140334, -0.973123, 0.0),
                (2.382483, -0.333633, 0.0),
                (1.005302, -1.631442, 0.884301),
                (1.005302, -1.631442, -0.884301),
                (2.184822, 0.621311, 0.0),
            ],
            "charge": 0,
            "spin": 0,
            "sigma": 1,
            "formula": "C2H4O2",
        },
        "glycolaldehyde_enolate": {
            "symbols": ["C", "O", "H", "C", "O", "H", "H"],
            "coords": [
                (0.0512, 0.050996, 0.0),
                (0.042226, 1.347365, 0.0),
                (-0.913956, -0.519376, 0.0),
                (1.199432, -0.691295, 0.0),
                (2.414861, 0.016691, 0.0),
                (1.287081, -1.779586, 0.0),
                (2.069157, 0.935206, 0.0),
            ],
            "charge": -1,
            "spin": 0,
            "sigma": 1,
            "formula": "C2H3O2-",
        },
        "enediol_cis": {
            "symbols": ["C", "C", "O", "O", "H", "H", "H", "H"],
            "coords": [
                (-0.67, 0.00, 0.00),
                (0.67, 0.00, 0.00),
                (-1.35, 1.19, 0.00),
                (1.35, 1.19, 0.00),
                (-1.26, -0.91, 0.00),
                (1.26, -0.91, 0.00),
                (-0.65, 1.87, 0.00),
                (2.26, 0.89, 0.00),
            ],
            "charge": 0,
            "spin": 0,
            "sigma": 1,
            "formula": "C2H4O2",
        },
    }


def reaction_specs() -> List[Dict[str, Any]]:
    """Priority formose 1->2 TS targets (neutrals: SVP/TZVP, anions: SVPD/TZVPD)."""
    return [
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
                (2.22, -0.52, -1.03),  # 4 O2
                (1.58, 0.22, 1.00),    # 5 H2a (C2 -> O8)
                (1.36, -1.74, 0.22),   # 6 H2b
                (3.06, -0.92, -0.78),  # 7 H2o
                (1.88, 1.25, 1.78),    # 8 O_w
                (0.95, 1.42, 0.90),    # 9 H_w1 (O8 -> O1)
                (2.58, 1.88, 1.58),    # 10 H_w2
            ],
            "charge": 0,
            "spin": 0,
            "opt_basis": NEUTRAL_OPT_BASIS,
            "sp_basis": NEUTRAL_SP_BASIS,
            "sep_reactants": ["glycolaldehyde", "H2O"],
            "sep_products": ["enediol_cis", "H2O"],
            "mode_break": [(3, 5), (8, 9)],
            "mode_form": [(5, 8), (9, 1)],
            "deuterated_indices": [5, 9],
            "key_pairs": [("C2-H2a", 3, 5), ("H2a-Ow", 5, 8), ("Ow-Hw1", 8, 9), ("Hw1-O1", 9, 1)],
            "role": "neutral_water_entry",
            "partner_conc_kind": "bulk_water",
            "delta_A": 0.12,
            "direction_rule": "r_lt_p",
            "hf_seed_solvent": None,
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
                (1.24, -0.68, 0.00),   # 3 C2
                (2.41, 0.05, -0.05),   # 4 O2
                (1.30, -1.76, -0.05),  # 5 H2
                (2.08, 0.96, 0.02),    # 6 H2o
                (1.26, -0.76, 2.12),   # 7 C3 (CH2O)
                (2.12, -1.52, 2.65),   # 8 O3
                (0.28, -1.04, 2.54),   # 9 H3a
                (1.42, 0.30, 2.38),    # 10 H3b
            ],
            "charge": -1,
            "spin": 0,
            "opt_basis": ANION_OPT_BASIS,
            "sp_basis": ANION_SP_BASIS,
            "sep_reactants": ["glycolaldehyde_enolate", "CH2O"],
            "sep_products": None,
            "mode_break": [],
            "mode_form": [(3, 7)],
            "deuterated_indices": None,
            "key_pairs": [("C2-C3", 3, 7), ("C3-O3", 7, 8), ("C1-C2", 0, 3), ("C1-O1", 0, 1)],
            "role": "C2_to_C3_growth",
            "partner_conc_kind": "feedstock_CH2O",
            "delta_A": 0.14,
            "direction_rule": "r_gt_p",
            "hf_seed_solvent": None,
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
                (1.24, -0.68, 0.00),   # 3 C2
                (2.41, 0.05, -0.05),   # 4 O2
                (1.30, -1.76, -0.05),  # 5 H2
                (2.08, 0.96, 0.02),    # 6 H2o
                (1.26, -0.76, 2.12),   # 7 C3
                (2.20, -1.48, 2.63),   # 8 O3-
                (0.26, -1.08, 2.52),   # 9 H3
                (1.40, 0.74, 2.42),    # 10 C4
                (2.68, 1.20, 2.88),    # 11 O4
                (1.20, 1.28, 1.49),    # 12 H4a
                (0.64, 0.96, 3.18),    # 13 H4b
                (3.04, 0.35, 3.16),    # 14 H4o
            ],
            "charge": -1,
            "spin": 0,
            "opt_basis": ANION_OPT_BASIS,
            "sp_basis": ANION_SP_BASIS,
            "sep_reactants": None,
            "sep_products": ["glycolaldehyde_enolate", "glycolaldehyde"],
            "mode_break": [(3, 7)],
            "mode_form": [],
            "deuterated_indices": None,
            "key_pairs": [("C2-C3", 3, 7), ("C3-O3", 7, 8), ("C1-C2", 0, 3), ("O4H-O3", 14, 8)],
            "role": "cleavage_1_to_2",
            "partner_conc_kind": "unimolecular_alkoxide",
            "delta_A": 0.14,
            "direction_rule": "r_lt_p",
            "hf_seed_solvent": None,
        },
        {
            "id": "TS_F1_enol_OH_w2",
            "title": "Microsolvated OH-(H2O)2 alpha-deprotonation of glycolaldehyde",
            "equation": "HOCH2-CHO + OH-(H2O)2 -> [HOCH=CH-O]- + 3 H2O",
            "symbols": [
                "C", "O", "H", "C", "O", "H", "H", "H",
                "O", "H",
                "O", "H", "H",
                "O", "H", "H",
            ],
            "guess_coords": [
                (0.00, 0.00, 0.00),    # 0 C1
                (0.16, 1.25, 0.00),    # 1 O1
                (-1.02, -0.44, 0.00),  # 2 H1
                (1.25, -0.68, 0.00),   # 3 C2
                (2.43, 0.04, -0.05),   # 4 O2
                (1.20, -0.82, 1.35),   # 5 H2a (C2 -> O8)
                (1.36, -1.72, -0.35),  # 6 H2b
                (2.08, 0.96, -0.02),   # 7 H2o
                (1.13, -0.98, 2.66),   # 8 O_base (OH-)
                (1.88, -1.49, 3.00),   # 9 H_base
                (-1.10, -2.05, 3.35),  # 10 O_w1 (donates H to O8)
                (-0.27, -1.60, 3.07),  # 11 H_w1a
                (-1.79, -1.55, 2.91),  # 12 H_w1b
                (1.55, 1.20, 3.85),    # 13 O_w2 (donates H to O8)
                (1.40, 0.34, 3.38),    # 14 H_w2a
                (2.46, 1.38, 3.60),    # 15 H_w2b
            ],
            "charge": -1,
            "spin": 0,
            "opt_basis": ANION_OPT_BASIS,
            "sp_basis": ANION_SP_BASIS,
            "sep_reactants": None,
            "sep_products": None,
            "mode_break": [(3, 5)],
            "mode_form": [(5, 8)],
            "deuterated_indices": [5],
            "key_pairs": [("C2-H2a", 3, 5), ("H2a-Ob", 5, 8), ("Ow1-Ob", 10, 8), ("Ow2-Ob", 13, 8)],
            "role": "general_base_entry_microsolvated",
            "partner_conc_kind": "OH_minus",
            "delta_A": 0.12,
            "direction_rule": "r_lt_p",
            "hf_seed_solvent": None,
        },
    ]


# ---------------------------------------------------------------------------
# Helpers for serialization & fast HF/3-21G pre-optimization
# ---------------------------------------------------------------------------
def serialize_stationary(
    res: Dict[str, Any],
    sp_res: Optional[Dict[str, Any]] = None,
    sp_label: str = "sp",
    com_dipole: Optional[float] = None,
) -> Dict[str, Any]:
    out = {
        "label": res["label"],
        "symbols": list(res["symbols"]),
        "charge": int(res["charge"]),
        "spin": int(res["spin"]),
        "coords_ang": [[round(float(x), 6) for x in row] for row in shift_to_com(res["symbols"], res["coords_ang"])],
        "energy_ha_opt": round(float(res["energy_ha"]), 9),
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
        "dipole_com_debye": round(float(com_dipole if com_dipole is not None else res["dipole_debye"]), 4),
        "n_imag": int(res["n_imag"]),
        "n_modes": int(len(res["freqs_cm1"])),
        "imag_freq_cm1": round(float(res["freqs_cm1"][0]), 2),
        "min_real_freq_cm1": round(float(next((f for f in res["freqs_cm1"] if f > 0), 0.0)), 2),
        "freqs_cm1": [round(float(f), 2) for f in res["freqs_cm1"]],
        "is_linear": bool(res["is_linear"]),
        "wall_s": res["wall_s"],
    }
    if sp_res is not None:
        out[f"energy_ha_{sp_label}"] = round(float(sp_res["energy_ha"]), 9)
        out[f"basis_{sp_label}"] = sp_res["basis"]
        out[f"dipole_com_debye_{sp_label}"] = round(float(sp_res["dipole_com_debye"]), 4)
    return out


def compute_sp_com(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    spin: int,
    grid_level: int = SP_GRID_LEVEL,
    lebedev_order: int = LEBEDEV_ORDER,
    solvent_model: Optional[str] = SOLVENT_MODEL,
) -> Dict[str, Any]:
    t0 = time.time()
    c_com = shift_to_com(symbols, coords_ang)
    mf = _build_pyscf_mf_s2(
        symbols, c_com, xc=XC, basis=basis, charge=charge, spin=spin,
        solvent_model=solvent_model, eps=EPS_WATER_298, conv_tol=CONV_TOL,
        grid_level=grid_level, lebedev_order=lebedev_order,
    )
    if not mf.converged:
        raise RuntimeError(f"SP {XC}/{basis} failed to converge.")
    dip_com = com_dipole_debye(mf, symbols, c_com, charge)
    return {
        "energy_ha": float(mf.e_tot),
        "basis": basis,
        "xc": XC,
        "grid_level": int(grid_level),
        "lebedev_order": int(lebedev_order),
        "solvent_model": solvent_model or "gas",
        "eps": EPS_WATER_298 if solvent_model else None,
        "dipole_com_debye": dip_com,
        "df_auxbasis": DF_AUXBASIS,
        "wall_s": round(time.time() - t0, 2),
    }


def _hf_energy_grad_hess(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int,
    spin: int,
    solvent_model: Optional[str] = None,
    do_hess: bool = False,
    dm0: Optional[np.ndarray] = None,
    lebedev_order: int = LEBEDEV_ORDER,
) -> Tuple[float, np.ndarray, Optional[np.ndarray], Any]:
    c_com = shift_to_com(symbols, coords_ang)
    mol = hr.build_pyscf_mol(symbols, c_com, basis="3-21G", charge=charge, spin=spin)
    mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    mf.conv_tol = 1e-9
    mf.max_cycle = 120
    mf.verbose = 0
    if solvent_model is not None:
        mf = mf.PCM()
        mf.with_solvent.method = "IEF-PCM"
        mf.with_solvent.eps = EPS_WATER_298
        mf.with_solvent.lebedev_order = int(lebedev_order)
        mf.with_solvent.verbose = 0
    mf.kernel(dm0=dm0) if dm0 is not None else mf.kernel()
    if not mf.converged:
        mf.level_shift = 0.25
        mf.damp = 0.3
        mf.max_cycle = 220
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError("HF/3-21G SCF failed to converge.")
    gobj = mf.Gradients()
    gobj.verbose = 0
    grad = np.asarray(gobj.kernel(), dtype=float)
    hess = None
    if do_hess:
        hobj = mf.Hessian()
        hobj.verbose = 0
        hess = np.asarray(hobj.kernel(), dtype=float)
    return float(mf.e_tot), grad, hess, mf


def find_hf321g_ts_seed(
    spec: Dict[str, Any],
    solvent_model: Optional[str] = None,
    max_steps: int = 30,
    max_step_A: float = 0.06,
    resume_from_pkl: Optional[Path] = None,
    hess_refresh_every: int = 8,
    save_suffix: str = "",
) -> Dict[str, Any]:
    """Ultra-fast HF/3-21G P-RFO saddle pre-location + exact HF analytical Hessian."""
    rid = spec["id"]
    tag = ("pcm" if solvent_model else "gas") + save_suffix
    ckpt_json = CKPT_DIR / f"s2_formose_hf321g_{rid}_{tag}.json"
    ckpt_pkl = PKL_DIR / f"s2_formose_hf321g_{rid}_{tag}.pkl"
    if ckpt_json.exists() and ckpt_pkl.exists() and resume_from_pkl is None:
        with open(ckpt_pkl, "rb") as fh:
            out = pickle.load(fh)
        _log(f"[HF SEED {rid}/{tag}] loaded cache N_imag={out['n_imag']} nu*={out['imag_freq_cm1']:.1f} maxF={out['max_force_eV_A']:.3e}")
        return out

    t0 = time.time()
    symbols = spec["symbols"]
    if resume_from_pkl is not None and resume_from_pkl.exists():
        with open(resume_from_pkl, "rb") as fh:
            prev = pickle.load(fh)
        cur = shift_to_com(symbols, np.asarray(prev["coords_np"], dtype=float))
        prev_mode = np.asarray(prev["imag_mode_mw"], dtype=float)
        _log(f"[HF SEED {rid}/{tag}] resuming from {resume_from_pkl.name} (prev maxF={prev['max_force_eV_A']:.3e})")
    else:
        cur = shift_to_com(symbols, np.array(spec["guess_coords"], dtype=float))
        prev_mode = build_mode_hint_mw(symbols, cur, spec["mode_break"], spec["mode_form"])
    check_min_distance(symbols, cur, f"hf_seed_{rid}")
    masses = hr.get_masses_amu(symbols)

    e_ha, grad, hess, mf = _hf_energy_grad_hess(symbols, cur, spec["charge"], spec["spin"], solvent_model=solvent_model, do_hess=True)
    H_2d = hr.hess_4d_to_2d(hess)
    hess_exact = True
    dm0 = mf.make_rdm1()
    trust_A = float(max_step_A)
    converged = False
    n_exact = 1
    steps_since = 0
    step = -1

    for step in range(max_steps):
        forces_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
        max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
        rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))
        if max_f <= 0.015 and rms_f <= 0.008:
            if not hess_exact:
                e_ha, grad, hess, mf = _hf_energy_grad_hess(
                    symbols, cur, spec["charge"], spec["spin"],
                    solvent_model=solvent_model, do_hess=True, dm0=dm0,
                )
                H_2d = hr.hess_4d_to_2d(hess)
                hess_exact = True
                n_exact += 1
                steps_since = 0
            ha_chk = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
            if ha_chk["n_imag"] == 1 and float(ha_chk["freqs_cm1"][0]) <= -50.0:
                converged = True
                break
        dx_ang, chosen_mode, _, overlap, _ = hr.prfo_step(
            symbols, cur, grad, H_2d, masses, prev_mode_mw=prev_mode, max_step_A=trust_A
        )
        disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
        if disp < 1e-6:
            break
        cand = cur + dx_ang
        try:
            check_min_distance(symbols, cand, f"hf_step_{rid}_{step}")
            e_new, grad_new, _, mf_new = _hf_energy_grad_hess(
                symbols, cand, spec["charge"], spec["spin"],
                solvent_model=solvent_model, do_hess=False, dm0=dm0 if disp < 0.25 else None,
            )
        except (RuntimeError, ValueError):
            trust_A = max(0.015, trust_A * 0.5)
            continue
        new_max_f = float(np.max(np.linalg.norm(-grad_new * hr.HA_PER_BOHR_TO_EV_PER_ANG, axis=1)))
        if (abs(e_new - e_ha) > 0.08 or new_max_f > max(max_f * 2.5, 3.0)) and trust_A > 0.02:
            trust_A = max(0.015, trust_A * 0.5)
            continue
        dx_bohr = (cand - cur).reshape(-1) * hr.ANG_TO_BOHR
        dg = (grad_new - grad).reshape(-1)
        cur, e_ha, grad, mf = shift_to_com(symbols, cand), e_new, grad_new, mf_new
        dm0 = mf.make_rdm1()
        prev_mode = chosen_mode
        hess_exact = False
        steps_since += 1
        if steps_since >= hess_refresh_every or (overlap < 0.45 and new_max_f > 0.04):
            _, _, hess, mf = _hf_energy_grad_hess(
                symbols, cur, spec["charge"], spec["spin"],
                solvent_model=solvent_model, do_hess=True, dm0=dm0,
            )
            H_2d = hr.hess_4d_to_2d(hess)
            hess_exact = True
            n_exact += 1
            steps_since = 0
        else:
            H_2d = hr.bofill_hessian_update(H_2d, dx_bohr, dg)
        if new_max_f < max_f:
            trust_A = min(max_step_A, trust_A * 1.15)
        else:
            trust_A = max(0.02, trust_A * 0.75)

    if not hess_exact:
        e_ha, grad, hess, mf = _hf_energy_grad_hess(
            symbols, cur, spec["charge"], spec["spin"],
            solvent_model=solvent_model, do_hess=True, dm0=dm0,
        )
        H_2d = hr.hess_4d_to_2d(hess)
        n_exact += 1

    ha = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
    forces_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
    max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
    rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))
    hint0 = build_mode_hint_mw(symbols, cur, spec["mode_break"], spec["mode_form"])
    mode_ov = abs(float(np.dot(ha["modes_mw"][:, 0], hint0)))
    imag_freq = float(ha["freqs_cm1"][0])
    out = {
        "id": rid,
        "level": f"HF/3-21G ({solvent_model or 'gas'})",
        "solvent_model": solvent_model or "gas",
        "symbols": list(symbols),
        "charge": int(spec["charge"]),
        "spin": int(spec["spin"]),
        "coords_ang": [[round(float(x), 6) for x in row] for row in cur],
        "coords_np": cur,
        "hessian_ha_bohr2": H_2d,
        "imag_mode_mw": ha["modes_mw"][:, 0],
        "energy_ha": float(e_ha),
        "converged": bool(converged),
        "ts_seed_verified": bool(converged and ha["n_imag"] == 1 and imag_freq <= -50.0),
        "n_imag": int(ha["n_imag"]),
        "imag_freq_cm1": round(imag_freq, 2),
        "mode_hint_overlap": round(mode_ov, 4),
        "key_distances_A": pair_distances(cur, spec["key_pairs"]),
        "n_steps": step + 1,
        "n_exact_hess": int(n_exact),
        "max_force_eV_A": float(f"{max_f:.3e}"),
        "rms_force_eV_A": float(f"{rms_f:.3e}"),
        "dipole_com_debye": round(com_dipole_debye(mf, symbols, cur, spec["charge"]), 4),
        "freqs_cm1": [round(float(f), 2) for f in ha["freqs_cm1"]],
        "wall_s": round(time.time() - t0, 2),
    }
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    with open(ckpt_pkl, "wb") as fh:
        pickle.dump(out, fh)
    json_out = {k: v for k, v in out.items() if k not in ("coords_np", "hessian_ha_bohr2", "imag_mode_mw")}
    _save_json(ckpt_json, json_out)
    _log(
        f"[HF SEED {rid}/{tag}] verified={out['ts_seed_verified']} N_imag={out['n_imag']} "
        f"nu*={imag_freq:.1f} cm-1 ov={mode_ov:.3f} maxF={max_f:.3e} d={out['key_distances_A']} "
        f"E={e_ha:.6f} steps={out['n_steps']} ({out['wall_s']:.1f}s)"
    )
    return out


# ---------------------------------------------------------------------------
# Monomer runner (reuses Sprint 1 exact valleys where available + upgrades SPs)
# ---------------------------------------------------------------------------
def run_or_load_monomer(name: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    s2_pkl = PKL_DIR / f"s2_mono_{name}.pkl"
    s2_json = CKPT_DIR / f"s2_formose_mono_{name}.json"
    if s2_pkl.exists() and s2_json.exists():
        with open(s2_pkl, "rb") as fh:
            return pickle.load(fh)

    basis_opt = ANION_OPT_BASIS if spec["charge"] < 0 else NEUTRAL_OPT_BASIS
    basis_sp = ANION_SP_BASIS if spec["charge"] < 0 else NEUTRAL_SP_BASIS

    # Fast reuse of Sprint 1 verified neutral monomers (def2-SVP) or optimize fresh
    s1_pkl = S1_PKL_DIR / f"monomer_{name}.pkl"
    if spec["charge"] == 0 and s1_pkl.exists():
        with open(s1_pkl, "rb") as fh:
            res, _, _ = pickle.load(fh)
        res["coords_ang"] = shift_to_com(res["symbols"], res["coords_ang"])
        sp_res = compute_sp_com(res["symbols"], res["coords_ang"], basis_sp, spec["charge"], spec["spin"], grid_level=SP_GRID_LEVEL)
        sp_com_res = compute_sp_com(res["symbols"], res["coords_ang"], NEUTRAL_OPT_BASIS, spec["charge"], spec["spin"], grid_level=OPT_GRID_LEVEL)
        res["dipole_com_debye"] = sp_com_res["dipole_com_debye"]
        native_th = pyscf_native_thermo_check(
            res["symbols"], res["coords_ang"], res["hessian_ha_bohr2"],
            res["energy_ha"], spec["charge"], spec["spin"], basis=NEUTRAL_OPT_BASIS, T_K=T_STD_K,
        )
        bundle = {"res": res, "sp": sp_res, "native_298K": native_th, "sigma": int(spec["sigma"]), "formula": spec["formula"], "source": "s1_cached_svp_g3_l11_plus_s2_sp_g3_l17"}
    else:
        _log(f"[MONOMER {name}] optimizing {len(spec['symbols'])}at q={spec['charge']} {basis_opt} (g2,l17)...")
        with _s2_env():
            res = hr.relax_minimum(
                spec["symbols"], shift_to_com(spec["symbols"], np.array(spec["coords"], dtype=float)),
                xc=XC, basis=basis_opt, charge=spec["charge"], spin=spec["spin"],
                solvent_model=SOLVENT_MODEL, eps=EPS_WATER_298, conv_tol=CONV_TOL,
                grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
                fmax_eV_A=0.008, max_steps=60, verify_hessian=True, label=f"s2_mono_{name}",
            )
        assert_mode_count(res, f"s2_mono_{name}")
        res["coords_ang"] = shift_to_com(res["symbols"], res["coords_ang"])
        sp_res = compute_sp_com(res["symbols"], res["coords_ang"], basis_sp, spec["charge"], spec["spin"], grid_level=SP_GRID_LEVEL)
        opt_sp = compute_sp_com(res["symbols"], res["coords_ang"], basis_opt, spec["charge"], spec["spin"], grid_level=OPT_GRID_LEVEL)
        res["dipole_com_debye"] = opt_sp["dipole_com_debye"]
        native_th = pyscf_native_thermo_check(
            res["symbols"], res["coords_ang"], res["hessian_ha_bohr2"],
            res["energy_ha"], spec["charge"], spec["spin"], basis=basis_opt, T_K=T_STD_K,
        )
        bundle = {"res": res, "sp": sp_res, "native_298K": native_th, "sigma": int(spec["sigma"]), "formula": spec["formula"], "source": f"s2_fresh_{basis_opt}_g2_l17"}

    PKL_DIR.mkdir(parents=True, exist_ok=True)
    with open(s2_pkl, "wb") as fh:
        pickle.dump(bundle, fh)
    out = serialize_stationary(res, sp_res, sp_label="sp", com_dipole=res["dipole_com_debye"])
    out["sigma"] = bundle["sigma"]
    out["formula"] = bundle["formula"]
    out["source"] = bundle["source"]
    out["native_pyscf_thermo_298K"] = native_th
    _save_json(s2_json, out)
    _log(f"[MONOMER {name}] DONE E_opt={res['energy_ha']:.7f} ({basis_opt}) E_sp={sp_res['energy_ha']:.7f} ({basis_sp}) N_imag={res['n_imag']} dip_COM={res['dipole_com_debye']:.3f}D")
    return bundle


# ---------------------------------------------------------------------------
# Bare OH- def2-SVPD + def2-TZVPD test (Task #4)
# ---------------------------------------------------------------------------
def run_bare_oh_svpd_test() -> Dict[str, Any]:
    """
    Re-test HOCH2-CHO + OH- -> [HOCH=CH-O]- + H2O using def2-SVPD + def2-TZVPD SP
    (1D constrained scan along r(C2-H) with r(C2-H)+r(H-O)=2.65 A matching Sprint 1,
    plus exact dG_rxn / implied pKa_GA from Sprint 1 basis_ladder_GA_OH.json!).
    """
    ckpt = CKPT_DIR / "s2_formose_TS_F1_enol_OH_SVPD.json"
    if ckpt.exists():
        with open(ckpt, "r", encoding="utf-8") as fh:
            return json.load(fh)

    t0 = time.time()
    _log("[OH_SVPD_TEST] Running bare OH- + GA 1D scan at DF-B3LYP/def2-SVPD + def2-TZVPD SP...")
    # Load Sprint 1 basis ladder + monomer thermo (verified by Safdi!)
    ladder_path = S1_CKPT_DIR / "basis_ladder_GA_OH.json"
    with open(ladder_path, "r", encoding="utf-8") as fh:
        ladder = json.load(fh)
    # Build exact 10-atom geometry matching Sprint 1 TS_F1_enol_OH
    syms = ["C", "O", "H", "C", "O", "H", "H", "H", "O", "H"]
    base = np.array([
        (0.00, 0.00, 0.00),    # 0 C1
        (0.16, 1.25, 0.00),    # 1 O1
        (-1.02, -0.44, 0.00),  # 2 H1
        (1.25, -0.68, 0.00),   # 3 C2
        (2.43, 0.04, -0.05),   # 4 O2
        (1.20, -0.82, 1.35),   # 5 H2a
        (1.36, -1.72, -0.35),  # 6 H2b
        (2.08, 0.96, -0.02),   # 7 H2o
        (1.13, -0.98, 2.66),   # 8 O_base
        (1.88, -1.49, 3.00),   # 9 H_base
    ], dtype=float)
    u_ch = base[5] - base[3]
    u_ch = u_ch / np.linalg.norm(u_ch)
    oh_rel = base[9] - base[8]
    partial_ckpt = CKPT_DIR / "s2_formose_TS_F1_enol_OH_SVPD_scan_partial.json"
    scan_rows = json.loads(partial_ckpt.read_text(encoding="utf-8")) if partial_ckpt.exists() else []
    done_r = {round(r["r_CH_A"], 2) for r in scan_rows}
    for r_ch in [1.10, 1.30, 1.50, 1.68]:
        if round(r_ch, 2) in done_r:
            continue
        r_ho = 2.65 - r_ch
        c = base.copy()
        c[5] = c[3] + r_ch * u_ch
        c[8] = c[5] + r_ho * u_ch
        c[9] = c[8] + oh_rel
        sp_svpd = compute_sp_com(syms, c, ANION_OPT_BASIS, -1, 0, grid_level=OPT_GRID_LEVEL)
        sp_tzvpd = compute_sp_com(syms, c, ANION_SP_BASIS, -1, 0, grid_level=SP_GRID_LEVEL)
        scan_rows.append({
            "r_CH_A": round(r_ch, 2),
            "r_HO_A": round(r_ho, 2),
            "E_SVPD_ha": round(sp_svpd["energy_ha"], 9),
            "E_TZVPD_ha": round(sp_tzvpd["energy_ha"], 9),
            "dipole_com_SVPD_D": round(sp_svpd["dipole_com_debye"], 4),
            "dipole_com_TZVPD_D": round(sp_tzvpd["dipole_com_debye"], 4),
        })
        _save_json(partial_ckpt, scan_rows)
    scan_rows.sort(key=lambda r: r["r_CH_A"])
    e0_svpd = scan_rows[0]["E_SVPD_ha"]
    e0_tzvpd = scan_rows[0]["E_TZVPD_ha"]
    for row in scan_rows:
        row["rel_SVPD_kcal_mol"] = round((row["E_SVPD_ha"] - e0_svpd) * hr.HA_TO_KCAL_MOL, 4)
        row["rel_TZVPD_kcal_mol"] = round((row["E_TZVPD_ha"] - e0_tzvpd) * hr.HA_TO_KCAL_MOL, 4)

    rels_s = [r["rel_SVPD_kcal_mol"] for r in scan_rows]
    rels_t = [r["rel_TZVPD_kcal_mol"] for r in scan_rows]
    monotone_down_svpd = all(rels_s[i + 1] <= rels_s[i] for i in range(len(rels_s) - 1))
    monotone_down_tzvpd = all(rels_t[i + 1] <= rels_t[i] for i in range(len(rels_t) - 1))

    # Separated reaction dE / dG from Sprint 1 verified basis ladder + Sprint 1 verified RRHO thermo
    e_svpd = ladder["energies_ha"]["def2-SVPD"]
    e_tzvpd = ladder["energies_ha"]["def2-TZVPD"]
    dE_svpd = (e_svpd["glycolaldehyde_enolate"] + e_svpd["H2O"] - e_svpd["glycolaldehyde"] - e_svpd["OH_minus"]) * hr.HA_TO_KCAL_MOL
    dE_tzvpd = (e_tzvpd["glycolaldehyde_enolate"] + e_tzvpd["H2O"] - e_tzvpd["glycolaldehyde"] - e_tzvpd["OH_minus"]) * hr.HA_TO_KCAL_MOL

    # Recompute exact dG_corr from Sprint 1 pickled Hessians (298.15 K and 353.15 K)
    mono_names = [("glycolaldehyde", 1), ("OH_minus", 1), ("glycolaldehyde_enolate", 1), ("H2O", 2)]
    dG_by_T = {}
    for T_K, pkw in ((T_STD_K, PKW_298), (T_VENT_K, PKW_353)):
        g_corr = {}
        for nm, sig in mono_names:
            with open(S1_PKL_DIR / f"monomer_{nm}.pkl", "rb") as fh:
                mr, _, _ = pickle.load(fh)
            ha = hr.harmonic_analysis(mr["symbols"], mr["coords_ang"], mr["hessian_ha_bohr2"])
            th = hr.compute_rrho_thermo(0.0, mr["symbols"], mr["coords_ang"], ha["freqs_cm1"], ha["inertia_amu_ang2"], ha["is_linear"], T_K=T_K, rot_sym=sig, spin=mr["spin"])
            g_corr[nm] = th["G_1M_rrho_ha"] * hr.HA_TO_KCAL_MOL
        dg_corr_rxn = g_corr["glycolaldehyde_enolate"] + g_corr["H2O"] - g_corr["glycolaldehyde"] - g_corr["OH_minus"]
        dg_svpd = dE_svpd + dg_corr_rxn
        dg_tzvpd = dE_tzvpd + dg_corr_rxn
        K_eq = math.exp(-dg_tzvpd / (hr.R_KCAL_MOL_K * T_K))
        pka_raw = pkw - math.log10(max(K_eq / BULK_WATER_M, 1e-300))
        dG_by_T[f"{T_K:.2f}K"] = {
            "T_K": T_K,
            "pKw_used": pkw,
            "eps_pcm_used": EPS_WATER_298,
            "eps_actual_water_ref": EPS_WATER_298 if T_K < 320.0 else EPS_WATER_353_ACTUAL,
            "dG_corr_1M_kcal_mol": round(dg_corr_rxn, 4),
            "dG_rxn_1M_SVPD_kcal_mol": round(dg_svpd, 4),
            "dG_rxn_1M_TZVPD_kcal_mol": round(dg_tzvpd, 4),
            "K_eq_1M_TZVPD": float(f"{K_eq:.4e}"),
            "implied_pKa_GA_bare_PCM_raw": round(pka_raw, 2),
        }

    out = {
        "id": "TS_F1_enol_OH_SVPD",
        "equation": "HOCH2-CHO + OH- -> [HOCH=CH-O]- + H2O",
        "status": (
            "BARRIERLESS_EVEN_WITH_DIFFUSE_BASIS_IN_BARE_OH_PCM"
            if (monotone_down_svpd and monotone_down_tzvpd)
            else "MAXIMUM_DETECTED_IN_1D_SCAN_NEEDS_FULL_TS_OPT"
        ),
        "ts_verified": False,
        "monotone_downhill_SVPD": monotone_down_svpd,
        "monotone_downhill_TZVPD": monotone_down_tzvpd,
        "dE_rxn_SVPD_kcal_mol": round(dE_svpd, 4),
        "dE_rxn_TZVPD_kcal_mol": round(dE_tzvpd, 4),
        "separated_dG_rxn_by_T": dG_by_T,
        "scan_1d_rCH_plus_rHO_2p65A": scan_rows,
        "diffusion_limit_note": (
            "Bare OH- in IEF-PCM omits explicit OH-(H2O)3 first-shell H-bonds. "
            "At 353.15 K, pKw=12.60 ([OH-]=10**(pH-12.60)) and eps=78.4 energy is reused "
            "(vs actual eps(353.15K)~60.9); linear k_diff(T) ignores ~2.5x water viscosity drop (conservative floor)."
        ),
        "wall_s": round(time.time() - t0, 2),
    }
    _save_json(ckpt, out)
    _log(
        f"[OH_SVPD_TEST] status={out['status']} rel_TZVPD={rels_t} "
        f"dG_298_TZVPD={dG_by_T['298.15K']['dG_rxn_1M_TZVPD_kcal_mol']:.2f} kcal/mol "
        f"pKa_raw={dG_by_T['298.15K']['implied_pKa_GA_bare_PCM_raw']} ({out['wall_s']:.1f}s)"
    )
    return out


# ---------------------------------------------------------------------------
# Kinetics bundle (BUG-R4-01, BUG-R4-06 compliant)
# ---------------------------------------------------------------------------
def compute_kinetics_bundle(
    spec: Dict[str, Any],
    r_res: Dict[str, Any],
    ts_res: Dict[str, Any],
    p_res: Dict[str, Any],
    sp_r: Dict[str, Any],
    sp_ts: Dict[str, Any],
    sp_p: Dict[str, Any],
    monomers: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    sep_r_names = spec.get("sep_reactants")
    sep_p_names = spec.get("sep_products")
    sep_r_res = [monomers[k]["res"] for k in sep_r_names] if sep_r_names else None
    sep_r_sig = [monomers[k]["sigma"] for k in sep_r_names] if sep_r_names else None
    sep_r_sp_e = [float(monomers[k]["sp"]["energy_ha"]) for k in sep_r_names] if sep_r_names else None

    opt_label = spec["opt_basis"].replace("-", "_")
    sp_label = f"{spec['sp_basis'].replace('-', '_')}_SP_on_{opt_label}"

    c_partner = (
        BULK_WATER_M if spec["partner_conc_kind"] == "bulk_water"
        else (1e-7 if spec["partner_conc_kind"] == "OH_minus" else 0.1)
    )
    out_levels: Dict[str, Any] = {}
    for lvl_name, use_sp in ((opt_label, False), (sp_label, True)):
        override = None
        if use_sp:
            override = {
                "reactant": float(sp_r["energy_ha"]),
                "ts": float(sp_ts["energy_ha"]),
                "product": float(sp_p["energy_ha"]),
            }
            if sep_r_sp_e is not None:
                override["sep_reactants"] = sep_r_sp_e

        kin = hr.compute_eyring_tunneling_kinetics(
            r_res, ts_res, p_res,
            T_list_K=(T_STD_K, T_VENT_K),
            reactant_sigma=1, ts_sigma=1, product_sigma=1,
            sep_reactants=sep_r_res, sep_sigmas=sep_r_sig,
            deuterated_indices=spec.get("deuterated_indices"),
            c_feed_M=0.1, c_solvent_M=c_partner,
            energy_override_ha=override,
        )
        nu_H = float(ts_res["freqs_cm1"][0])
        for T_key, entry in kin["by_temperature"].items():
            T = float(entry["T_K"])
            pkw = PKW_298 if T < 320.0 else PKW_353
            entry["pKw_used"] = pkw
            entry["eps_pcm_used"] = EPS_WATER_298
            entry["eps_actual_water_ref"] = EPS_WATER_298 if T < 320.0 else EPS_WATER_353_ACTUAL
            if T > 320.0:
                entry["T_353K_disclosure"] = (
                    "Reuses 298.15 K geometries and eps=78.4 PCM electronic energies "
                    "(vs real eps(353.15 K)~60.9); linear k_diff(T)=7e9*(T/298.15) ignores "
                    "~2.5x water viscosity drop at 353 K (conservative diffusion ceiling)."
                )
            pref = float(entry["eyring_prefactor_s_inv"])
            k_name, kappa_use, k_warn = _choose_primary_kappa(nu_H, entry["kappa_wigner"], entry["kappa_eckart"])
            entry["primary_tunnel_model"] = k_name
            entry["primary_kappa"] = round(kappa_use, 4)
            entry["tunnel_warning"] = k_warn
            k_uni_prim = kappa_use * pref * math.exp(-entry["dG_dag_fwd_rrho_kcal_mol"] / (hr.R_KCAL_MOL_K * T))
            t_uni_prim = math.log(2.0) / k_uni_prim if k_uni_prim > 0 else float("inf")
            entry["k_uni_primary_s_inv"] = k_uni_prim
            entry["half_life_uni_primary_s"] = t_uni_prim
            entry["half_life_uni_primary_human"] = hr.format_clock_time(t_uni_prim)

            # Separated product thermodynamics
            if sep_r_names and sep_p_names and all(k in monomers for k in sep_p_names):
                G_sr = 0.0
                G_sp = 0.0
                for nm in sep_r_names:
                    m = monomers[nm]
                    e_u = float(m["sp"]["energy_ha"]) if use_sp else float(m["res"]["energy_ha"])
                    ha_m = hr.harmonic_analysis(m["res"]["symbols"], m["res"]["coords_ang"], m["res"]["hessian_ha_bohr2"])
                    th_m = hr.compute_rrho_thermo(e_u, m["res"]["symbols"], m["res"]["coords_ang"], ha_m["freqs_cm1"], ha_m["inertia_amu_ang2"], ha_m["is_linear"], T_K=T, rot_sym=m["sigma"], spin=m["res"]["spin"])
                    G_sr += th_m["G_1M_rrho_ha"]
                for nm in sep_p_names:
                    m = monomers[nm]
                    e_u = float(m["sp"]["energy_ha"]) if use_sp else float(m["res"]["energy_ha"])
                    ha_m = hr.harmonic_analysis(m["res"]["symbols"], m["res"]["coords_ang"], m["res"]["hessian_ha_bohr2"])
                    th_m = hr.compute_rrho_thermo(e_u, m["res"]["symbols"], m["res"]["coords_ang"], ha_m["freqs_cm1"], ha_m["inertia_amu_ang2"], ha_m["is_linear"], T_K=T, rot_sym=m["sigma"], spin=m["res"]["spin"])
                    G_sp += th_m["G_1M_rrho_ha"]
                dg_sep = (G_sp - G_sr) * hr.HA_TO_KCAL_MOL
                entry["separated_rxn_thermo"] = {
                    "dG_rxn_1M_rrho_kcal_mol": round(dg_sep, 4),
                    "K_eq_1M": float(f"{math.exp(-max(-500.0, min(500.0, dg_sep / (hr.R_KCAL_MOL_K * T)))):.4e}"),
                }

            # Bimolecular pH / concentration sweeps (always computed from unrounded [OH-] = 10**(pH-pKw))
            if "bimolecular_from_separated" in entry:
                bm = entry["bimolecular_from_separated"]
                dG_bi = float(bm["dG_dag_1M_rrho_kcal_mol"])
                k2_raw = kappa_use * pref * math.exp(-dG_bi / (hr.R_KCAL_MOL_K * T))
                k2_eff = _diffusion_capped_bimol(k2_raw, T)
                bm["primary_tunnel_model"] = k_name
                bm["primary_kappa"] = round(kappa_use, 4)
                bm["k_bimol_primary_M_inv_s_inv"] = k2_raw
                bm["k_eff_primary_M_inv_s_inv"] = k2_eff
                if spec["partner_conc_kind"] == "OH_minus":
                    ph_rows = {}
                    for pH in PH_SWEEP:
                        c_oh = 10.0 ** (pH - pkw)
                        kp = k2_eff * c_oh
                        th = math.log(2.0) / kp if kp > 0 else float("inf")
                        ph_rows[f"pH_{pH:.1f}"] = {"OH_M": float(f"{c_oh:.6e}"), "pKw_used": pkw, "k_pseudo_s_inv": kp, "t_half_s": th, "t_half_human": hr.format_clock_time(th)}
                    bm["pH_sweep"] = ph_rows
                elif spec["partner_conc_kind"] == "bulk_water":
                    kp = k2_eff * BULK_WATER_M
                    th = math.log(2.0) / kp if kp > 0 else float("inf")
                    bm["bulk_water_55p5M"] = {"conc_M": BULK_WATER_M, "k_pseudo_s_inv": kp, "t_half_s": th, "t_half_human": hr.format_clock_time(th)}
                elif spec["partner_conc_kind"] == "feedstock_CH2O":
                    csweep = {}
                    for c_m in FEED_SWEEP_M:
                        kp = k2_eff * c_m
                        th = math.log(2.0) / kp if kp > 0 else float("inf")
                        csweep[f"{c_m}M"] = {"conc_M": c_m, "k_pseudo_s_inv": kp, "t_half_s": th, "t_half_human": hr.format_clock_time(th)}
                    bm["feedstock_sweep"] = csweep

        out_levels[lvl_name] = kin
    return out_levels


# ---------------------------------------------------------------------------
# DFT TS Polish + Hessian + Bidirectional IRC + SP upgrades
# ---------------------------------------------------------------------------
def run_dft_reaction(
    spec: Dict[str, Any],
    hf_seed: Dict[str, Any],
    monomers: Dict[str, Dict[str, Any]],
    t_global_start: float,
    soft_budget_min: float,
    skip_irc: bool = False,
) -> Dict[str, Any]:
    rid = spec["id"]
    full_pkl = PKL_DIR / f"s2_{rid}_full.pkl"
    full_json = CKPT_DIR / f"s2_formose_{rid}.json"
    ts_pkl = PKL_DIR / f"s2_{rid}_ts_only.pkl"
    ts_json = CKPT_DIR / f"s2_formose_{rid}_ts_only.json"

    if full_json.exists() and full_pkl.exists():
        with open(full_json, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        _log(f"[DFT {rid}] loaded full checkpoint status={data.get('status')}")
        return data

    t_start = time.time()
    symbols = spec["symbols"]
    opt_basis = spec["opt_basis"]
    sp_basis = spec["sp_basis"]
    start_coords = shift_to_com(symbols, hf_seed["coords_np"])
    mode_hint = hf_seed["imag_mode_mw"]

    # 1. P-RFO polish from HF/3-21G saddle + analytical Hessian verification
    if ts_pkl.exists():
        with open(ts_pkl, "rb") as fh:
            ts_res, sp_ts = pickle.load(fh)
        _log(f"[DFT {rid}] loaded TS cache N_imag={ts_res['n_imag']} nu*={ts_res['imag_freq_cm1']:.1f}")
    else:
        _log(f"[DFT {rid}] Polishing TS at DF-{XC}/{opt_basis} IEF-PCM(g2,l17) from HF/3-21G seed (max_step=0.06 A)...")
        with _s2_env():
            ts_res = hr.find_transition_state(
                symbols, start_coords,
                xc=XC, basis=opt_basis, charge=spec["charge"], spin=spec["spin"],
                solvent_model=SOLVENT_MODEL, eps=EPS_WATER_298, conv_tol=CONV_TOL,
                grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
                target_mode_mw=mode_hint,
                init_hess_ha_bohr2=hf_seed["hessian_ha_bohr2"],
                seed_hess_basis=None,
                max_steps=28, max_step_A=0.06, hess_refresh_every=40,
                fmax_eV_A=0.010, rms_fmax_eV_A=0.005,
                imag_freq_ceiling_cm1=-50.0,
                label=f"s2_{rid}",
            )
        assert_mode_count(ts_res, f"s2_{rid}")
        ts_res["coords_ang"] = shift_to_com(symbols, ts_res["coords_ang"])
        sp_ts = compute_sp_com(symbols, ts_res["coords_ang"], sp_basis, spec["charge"], spec["spin"], grid_level=SP_GRID_LEVEL)
        sp_opt_ts = compute_sp_com(symbols, ts_res["coords_ang"], opt_basis, spec["charge"], spec["spin"], grid_level=OPT_GRID_LEVEL)
        ts_res["dipole_com_debye"] = sp_opt_ts["dipole_com_debye"]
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
            "ts": serialize_stationary(ts_res, sp_ts, sp_label="sp", com_dipole=ts_res["dipole_com_debye"]),
            "native_pyscf_thermo_TS_298K": pyscf_native_thermo_check(
                symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"],
                ts_res["energy_ha"], spec["charge"], spec["spin"], basis=opt_basis, T_K=T_STD_K,
            ),
        }
        _save_json(ts_json, ts_summary)
        _log(
            f"[DFT {rid}] TS DONE verified={ts_res['ts_verified']} N_imag={ts_res['n_imag']} "
            f"nu*={ts_res['imag_freq_cm1']:.1f} E_opt={ts_res['energy_ha']:.7f} "
            f"E_sp={sp_ts['energy_ha']:.7f} steps={ts_res['n_steps']} ({ts_res['wall_s']:.1f}s)"
        )

    if ts_res["n_imag"] != 1 or float(ts_res["imag_freq_cm1"]) > -50.0:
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
            "opt_basis": opt_basis,
            "sp_basis": sp_basis,
            "key_distances_ts_A": pair_distances(ts_res["coords_ang"], spec["key_pairs"]),
            "ts": serialize_stationary(ts_res, sp_ts, sp_label="sp", com_dipole=ts_res.get("dipole_com_debye", ts_res["dipole_debye"])),
            "irc": {"irc_connected": False, "reason": f"n_imag={ts_res['n_imag']}, imag_freq={ts_res['imag_freq_cm1']:.2f}"},
            "wall_s": round(time.time() - t_start, 2),
        }
        _save_json(full_json, out)
        return out

    elapsed_min = (time.time() - t_global_start) / 60.0
    if skip_irc or elapsed_min >= soft_budget_min - 1.5:
        _log(f"[DFT {rid}] Deferring IRC (elapsed={elapsed_min:.2f} min >= {soft_budget_min-1.5:.2f} min); TS-only checkpoint saved.")
        out = {
            "id": rid,
            "title": spec["title"],
            "equation": spec["equation"],
            "role": spec["role"],
            "status": "TS_VERIFIED_IRC_PENDING",
            "ts_verified": True,
            "n_atoms": len(symbols),
            "charge": spec["charge"],
            "spin": spec["spin"],
            "opt_basis": opt_basis,
            "sp_basis": sp_basis,
            "key_distances_ts_A": pair_distances(ts_res["coords_ang"], spec["key_pairs"]),
            "ts": serialize_stationary(ts_res, sp_ts, sp_label="sp", com_dipole=ts_res.get("dipole_com_debye", ts_res["dipole_debye"])),
            "native_pyscf_thermo_TS_298K": pyscf_native_thermo_check(
                symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"],
                ts_res["energy_ha"], spec["charge"], spec["spin"], basis=opt_basis, T_K=T_STD_K,
            ),
            "irc": {"irc_connected": False, "reason": "IRC deferred at soft wall-clock budget; TS verified N_imag==1."},
            "wall_s": round(time.time() - t_start, 2),
        }
        _save_json(full_json, out)
        return out

    # 2. Bidirectional IRC connectivity (delta_A, N_imag==0 verified endpoints)
    _log(f"[DFT {rid}] Running bidirectional IRC (delta={spec['delta_A']:.2f} A, g2, l17)...")
    with _s2_env():
        irc = hr.verify_irc_connectivity(
            symbols, ts_res, reactant_ref=None, product_ref=None,
            delta_A=float(spec["delta_A"]), irc_fmax_eV_A=0.015,
            n_path_frames=15, max_steps_stage1=14, max_steps_stage2=35,
        )
    r_res = irc["reactant_endpoint"]
    p_res = irc["product_endpoint"]
    assert_mode_count(r_res, f"{rid}_RC")
    assert_mode_count(p_res, f"{rid}_PC")

    d_r = float(np.linalg.norm(r_res["coords_ang"][spec["key_pairs"][0][1]] - r_res["coords_ang"][spec["key_pairs"][0][2]]))
    d_p = float(np.linalg.norm(p_res["coords_ang"][spec["key_pairs"][0][1]] - p_res["coords_ang"][spec["key_pairs"][0][2]]))
    flipped = (d_r > d_p) if spec["direction_rule"] == "r_lt_p" else (d_r < d_p)
    path_frames = list(irc["xyz_path_frames"])
    r_bonds, p_bonds = irc["reactant_bonds"], irc["product_bonds"]
    if flipped:
        r_res, p_res = p_res, r_res
        r_bonds, p_bonds = p_bonds, r_bonds
        path_frames = list(reversed(path_frames))
        e_ref = float(r_res["energy_ha"])
        half_n = len(path_frames) // 2
        path_frames = [
            {
                "frame": i,
                "label": "reactant" if i == 0 else ("TS" if i == half_n else ("product" if i == len(path_frames) - 1 else f"path_{i}")),
                "energy_ha": fr["energy_ha"],
                "rel_energy_kcal_mol": round((float(fr["energy_ha"]) - e_ref) * hr.HA_TO_KCAL_MOL, 4),
                "coords_ang": fr["coords_ang"],
            }
            for i, fr in enumerate(path_frames)
        ]

    r_res["coords_ang"] = shift_to_com(symbols, r_res["coords_ang"])
    p_res["coords_ang"] = shift_to_com(symbols, p_res["coords_ang"])
    sp_r = compute_sp_com(symbols, r_res["coords_ang"], sp_basis, spec["charge"], spec["spin"], grid_level=SP_GRID_LEVEL)
    sp_p = compute_sp_com(symbols, p_res["coords_ang"], sp_basis, spec["charge"], spec["spin"], grid_level=SP_GRID_LEVEL)
    r_res["dipole_com_debye"] = compute_sp_com(symbols, r_res["coords_ang"], opt_basis, spec["charge"], spec["spin"], grid_level=OPT_GRID_LEVEL)["dipole_com_debye"]
    p_res["dipole_com_debye"] = compute_sp_com(symbols, p_res["coords_ang"], opt_basis, spec["charge"], spec["spin"], grid_level=OPT_GRID_LEVEL)["dipole_com_debye"]

    balance = verify_strict_spin_and_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"],
        ts_res["symbols"], ts_res["charge"], ts_res["spin"],
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )
    assert balance["balanced"], f"Conservation failed on {rid}: {balance}"

    native_checks = {
        "RC": pyscf_native_thermo_check(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"], r_res["energy_ha"], spec["charge"], spec["spin"], basis=opt_basis, T_K=T_STD_K),
        "TS": pyscf_native_thermo_check(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"], ts_res["energy_ha"], spec["charge"], spec["spin"], basis=opt_basis, T_K=T_STD_K),
        "PC": pyscf_native_thermo_check(symbols, p_res["coords_ang"], p_res["hessian_ha_bohr2"], p_res["energy_ha"], spec["charge"], spec["spin"], basis=opt_basis, T_K=T_STD_K),
    }
    ha_r = hr.harmonic_analysis(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"])
    ha_t = hr.harmonic_analysis(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])
    hr_r = hr.compute_rrho_thermo(r_res["energy_ha"], symbols, r_res["coords_ang"], ha_r["freqs_cm1"], ha_r["inertia_amu_ang2"], ha_r["is_linear"], T_K=T_STD_K, rot_sym=1, spin=spec["spin"])
    hr_t = hr.compute_rrho_thermo(ts_res["energy_ha"], symbols, ts_res["coords_ang"], ha_t["freqs_cm1"], ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=T_STD_K, rot_sym=1, spin=spec["spin"])
    dG_nat = (native_checks["TS"]["G_1M_ha"] - native_checks["RC"]["G_1M_ha"]) * hr.HA_TO_KCAL_MOL
    dG_hr = (hr_t["G_1M_rrho_ha"] - hr_r["G_1M_rrho_ha"]) * hr.HA_TO_KCAL_MOL

    kinetics = None
    if all(k in monomers for k in (spec.get("sep_reactants") or [])):
        kinetics = compute_kinetics_bundle(spec, r_res, ts_res, p_res, sp_r, sp_ts, sp_p, monomers)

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
        "opt_basis": opt_basis,
        "sp_basis": sp_basis,
        "orientation_flipped_to_match_fwd": flipped,
        "conservation_check": balance,
        "key_distances_A": {
            "reactant": pair_distances(r_res["coords_ang"], spec["key_pairs"]),
            "ts": pair_distances(ts_res["coords_ang"], spec["key_pairs"]),
            "product": pair_distances(p_res["coords_ang"], spec["key_pairs"]),
        },
        "reactant_complex": serialize_stationary(r_res, sp_r, sp_label="sp", com_dipole=r_res["dipole_com_debye"]),
        "ts": serialize_stationary(ts_res, sp_ts, sp_label="sp", com_dipole=ts_res.get("dipole_com_debye", ts_res["dipole_debye"])),
        "product_complex": serialize_stationary(p_res, sp_p, sp_label="sp", com_dipole=p_res["dipole_com_debye"]),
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
            "dG_dag_native_kcal_mol": round(dG_nat, 4),
            "dG_dag_hr_kcal_mol": round(dG_hr, 4),
            "abs_diff_kcal_mol": round(abs(dG_nat - dG_hr), 4),
        },
        "kinetics": kinetics,
        "wall_s": round(time.time() - t_start, 2),
    }
    with open(full_pkl, "wb") as fh:
        pickle.dump(out, fh)
    _save_json(full_json, out)
    _log(f"[DFT {rid}] COMPLETE status={out['status']} irc_ok={irc['irc_connected']} native_diff={abs(dG_nat-dG_hr):.4f} ({out['wall_s']:.1f}s)")
    return out


# ---------------------------------------------------------------------------
# Write sprint2 JSON + Shared Expert Board deliverable
# ---------------------------------------------------------------------------
def write_outputs(
    hf_seeds: Dict[str, Any],
    monomer_json: Dict[str, Any],
    oh_test: Dict[str, Any],
    dft_reactions: Dict[str, Any],
    elapsed_s: float,
) -> None:
    n_hf_ok = sum(1 for s in hf_seeds.values() if s.get("ts_seed_verified"))
    n_dft_ts = sum(1 for r in dft_reactions.values() if r.get("ts_verified"))
    n_irc = sum(1 for r in dft_reactions.values() if r.get("irc", {}).get("irc_connected"))

    hf_clean = {
        rid: {k: v for k, v in s.items() if k not in ("coords_np", "hessian_ha_bohr2", "imag_mode_mw")}
        for rid, s in hf_seeds.items()
    }
    payload = {
        "schema_version": "2.0",
        "cycle_id": "exp21_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 2,
        "expert_id": "water_kinetics_physicist",
        "level_of_theory": {
            "hf_preopt_seed": "HF/3-21G (gas, fallback IEF-PCM lebedev_order=17)",
            "neutral_opt_hess_irc": f"DF-{XC}/{NEUTRAL_OPT_BASIS} + {SOLVENT_MODEL}(eps={EPS_WATER_298}, lebedev_order={LEBEDEV_ORDER}, grid_level={OPT_GRID_LEVEL})",
            "neutral_sp": f"DF-{XC}/{NEUTRAL_SP_BASIS} + {SOLVENT_MODEL}(eps={EPS_WATER_298}, lebedev_order={LEBEDEV_ORDER}, grid_level={SP_GRID_LEVEL})",
            "anion_opt_hess_irc": f"DF-{XC}/{ANION_OPT_BASIS} + {SOLVENT_MODEL}(eps={EPS_WATER_298}, lebedev_order={LEBEDEV_ORDER}, grid_level={OPT_GRID_LEVEL})",
            "anion_sp": f"DF-{XC}/{ANION_SP_BASIS} + {SOLVENT_MODEL}(eps={EPS_WATER_298}, lebedev_order={LEBEDEV_ORDER}, grid_level={SP_GRID_LEVEL})",
            "auxbasis": DF_AUXBASIS,
            "pyscf_symmetry": False,
            "threads": 1,
        },
        "bug_fixes_applied": [
            "BUG-R4-01: pKw=12.60 at 353.15 K; eps=78.4 reuse vs actual eps(353.15 K)~60.9 disclosed.",
            "BUG-R4-03: Positive real freq_au filter before native pyscf_thermo.thermo() on TSs and minima.",
            "BUG-R4-04: Explicit auxbasis='def2-universal-jkfit' and COM-centered origin-invariant dipoles.",
            "BUG-R4-05: Strict exact spin multiplicity match in conservation check.",
            "BUG-R4-06: Standardized |nu*|>1800 cm^-1 or kappa_eckart>1000 -> Wigner primary switch; viscosity conservatism disclosed.",
        ],
        "summary_counts": {
            "hf321g_seeds_attempted": len(hf_clean),
            "hf321g_seeds_verified_n_imag_1": n_hf_ok,
            "monomers_ready": len(monomer_json),
            "dft_ts_verified_n_imag_1": n_dft_ts,
            "dft_irc_verified": n_irc,
        },
        "elapsed_s": round(elapsed_s, 1),
        "hf321g_ts_seeds": hf_clean,
        "monomers": monomer_json,
        "bare_OH_SVPD_TZVPD_test": oh_test,
        "reactions": dft_reactions,
    }
    _save_json(OUTPUT_JSON, payload)

    findings = [
        f"HF/3-21G pre-opt TS seeds: {n_hf_ok}/{len(hf_clean)} verified N_imag==1 (all atom/charge balanced and checkpointed).",
        f"DFT verified TSs: {n_dft_ts}/{len(dft_reactions)}; IRC-connected: {n_irc}/{len(dft_reactions)}.",
    ]
    if oh_test:
        findings.append(
            f"Bare OH- def2-SVPD/TZVPD re-test: status={oh_test.get('status')}, "
            f"dG_rxn(298K,1M,TZVPD)={oh_test.get('separated_dG_rxn_by_T', {}).get('298.15K', {}).get('dG_rxn_1M_TZVPD_kcal_mol')} kcal/mol "
            f"(implied raw pKa_GA={oh_test.get('separated_dG_rxn_by_T', {}).get('298.15K', {}).get('implied_pKa_GA_bare_PCM_raw')})."
        )
    receipts: Dict[str, Any] = {
        "hf321g_seeds_verified": n_hf_ok,
        "dft_ts_verified": n_dft_ts,
        "dft_irc_verified": n_irc,
        "elapsed_s": round(elapsed_s, 1),
    }
    for rid, rec in dft_reactions.items():
        receipts[rid] = {
            "status": rec.get("status"),
            "ts_verified": rec.get("ts_verified"),
            "opt_basis": rec.get("opt_basis"),
            "sp_basis": rec.get("sp_basis"),
            "nu_imag_cm1": rec.get("ts", {}).get("imag_freq_cm1"),
            "irc_connected": rec.get("irc", {}).get("irc_connected"),
        }
        if rec.get("kinetics"):
            sp_key = next(k for k in rec["kinetics"] if "SP_on" in k)
            k298 = rec["kinetics"][sp_key]["by_temperature"]["298.15K"]
            k353 = rec["kinetics"][sp_key]["by_temperature"]["353.15K"]
            receipts[rid].update({
                "dG_dag_RC_298K_kcal": k298["dG_dag_fwd_rrho_kcal_mol"],
                "dG_dag_RC_353K_kcal": k353["dG_dag_fwd_rrho_kcal_mol"],
                "kappa_wigner_298K": k298["kappa_wigner"],
                "kappa_eckart_298K": k298["kappa_eckart"],
                "primary_tunnel": k298["primary_tunnel_model"],
                "t_half_uni_298K": k298["half_life_uni_primary_human"],
                "t_half_uni_353K": k353["half_life_uni_primary_human"],
                "closure_err_298K": k298["thermodynamic_closure_err_kcal_mol"],
            })
            bm298 = k298.get("bimolecular_from_separated")
            if bm298:
                receipts[rid]["dG_dag_1M_298K_kcal"] = bm298["dG_dag_1M_rrho_kcal_mol"]
                if "bulk_water_55p5M" in bm298:
                    findings.append(
                        f"{rid}: dG‡_1M={bm298['dG_dag_1M_rrho_kcal_mol']:.2f} kcal/mol, "
                        f"t1/2={bm298['bulk_water_55p5M']['t_half_human']} (298K, 55.5 M H2O)."
                    )
                elif "feedstock_sweep" in bm298:
                    findings.append(
                        f"{rid}: dG‡_1M={bm298['dG_dag_1M_rrho_kcal_mol']:.2f} kcal/mol, "
                        f"t1/2={bm298['feedstock_sweep']['0.1M']['t_half_human']} (298K, 0.1 M CH2O/enolate)."
                    )

    verdict = "PASS" if n_irc >= 3 else ("PARTIAL" if (n_dft_ts >= 1 or n_hf_ok >= 3) else "FAIL")
    board = {
        "sprint": 2,
        "rung": 4,
        "expert_id": "water_kinetics_physicist",
        "verdict": verdict,
        "key_findings": findings,
        "quantitative_receipts": receipts,
        "declared_assumptions": [
            "HF/3-21G pre-opt TS seeds polished with DF-B3LYP/def2-SVP (neutrals) or def2-SVPD (anions) + IEF-PCM(eps=78.4, lebedev_order=17, grid_level=2); g3 SP upgrades.",
            "pKw=14.00 at 298.15 K and pKw=12.60 at 353.15 K ([OH-]=10**(pH-12.60)).",
            "353.15 K reuses 298.15 K geometry and eps=78.4 PCM electronic energy (vs real eps(353.15 K)~60.9); linear k_diff(T) ignores ~2.5x viscosity drop (conservative).",
            "Eckart->Wigner switch standardized at |nu*|>1800 cm^-1 or kappa_eckart>1000.",
            "symmetry=False, auxbasis='def2-universal-jkfit', COM-centered dipoles, filtered positive real freq_au for native thermo.thermo().",
        ],
        "risks_or_tar_warnings": [
            "PySCF 2.15.1 PCMHessian Krylov fallback slows 11-15 atom DF-B3LYP/def2-SVPD(g2,l17) analytical Hessians substantially on 1 thread.",
            "Bare OH- continuum IEF-PCM omits explicit OH-(H2O)3 first-shell stabilization; microsolvated OH-(H2O)2/3 required for quantitative pKa_GA and general-base barrier.",
            "Remaining pending IRC/TS steps should resume directly from s2_formose_hf321g_*.json and s2_formose_*_ts_only.json checkpoints.",
        ],
        "next_sprint_handoff": (
            "Resume any pending DFT TS polishes or IRCs from results/rung4_self_copying_loop/checkpoints/s2_formose_*.json "
            "without recomputing verified HF/3-21G seeds or completed TS-only checkpoints; then add CCSD(T) checks (with T1 diagnostic) "
            "and feed verified barriers into the Rung 4 ODE."
        ),
    }
    _save_json(BOARD_JSON, board)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--soft-budget-min", type=float, default=12.5)
    parser.add_argument("--dft-targets", nargs="*", default=["TS_F1_enol_w1", "TS_F2_aldol_enolate_CH2O", "TS_F6_retro_aldol_alkoxide"])
    parser.add_argument("--skip-irc", action="store_true")
    parser.add_argument("--hf-only", action="store_true")
    parser.add_argument("--skip-oh-test", action="store_true")
    parser.add_argument("--allow-pcm-seed", action="store_true")
    parser.add_argument("--refine-hf", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)

    _log("=== Rung 4 Sprint 2 [SME-2] Formose Barriers START (1 thread) ===")
    sc = hr.run_analytical_self_checks()
    _log(f"Analytical self-checks OK: eyring_pref={sc['eyring_prefactor_298p15K_s_inv']:.4e}, std_comp={sc['std_1atm_to_1M_298p15K_kcal_mol']:.3f}")

    # Phase A: HF/3-21G (gas) pre-optimization of ALL target TS saddles (ultra-fast!)
    r_specs = reaction_specs()
    hf_seeds: Dict[str, Any] = {}
    for spec in r_specs:
        rid = spec["id"]
        prev_pkl = PKL_DIR / f"s2_formose_hf321g_{rid}_gas.pkl"
        if args.refine_hf and prev_pkl.exists():
            with open(prev_pkl, "rb") as fh:
                prev_d = pickle.load(fh)
            if not prev_d.get("ts_seed_verified"):
                seed = find_hf321g_ts_seed(
                    spec, solvent_model=None, max_steps=30, max_step_A=0.05,
                    resume_from_pkl=prev_pkl, hess_refresh_every=6, save_suffix="",
                )
            else:
                seed = prev_d
        else:
            seed = find_hf321g_ts_seed(
                spec, solvent_model=spec.get("hf_seed_solvent"),
                max_steps=30, max_step_A=0.05, hess_refresh_every=8,
            )
        if args.allow_pcm_seed and not seed["ts_seed_verified"] and spec.get("hf_seed_solvent") is None and ((time.time() - t0) / 60.0 < args.soft_budget_min - 4.0):
            _log(f"[HF SEED {rid}] trying HF/3-21G IEF-PCM(17)...")
            seed_pcm = find_hf321g_ts_seed(spec, solvent_model=SOLVENT_MODEL, max_steps=20, max_step_A=0.06, hess_refresh_every=12)
            if seed_pcm["ts_seed_verified"] or (seed_pcm["n_imag"] == 1 and seed["n_imag"] != 1):
                seed = seed_pcm
        hf_seeds[rid] = seed

    oh_test: Dict[str, Any] = {}
    monomer_bundles: Dict[str, Dict[str, Any]] = {}
    monomer_json: Dict[str, Any] = {}
    dft_reactions: Dict[str, Any] = {}
    write_outputs(hf_seeds, monomer_json, oh_test, dft_reactions, time.time() - t0)

    if args.hf_only:
        _log(f"=== HF-ONLY DONE elapsed={(time.time()-t0)/60.0:.2f} min ===")
        return

    # Phase A2: Bare OH- def2-SVPD/TZVPD 1D scan & exact dG_rxn/pKa
    if not args.skip_oh_test and (time.time() - t0) / 60.0 < args.soft_budget_min - 2.0:
        oh_test = run_bare_oh_svpd_test()
        write_outputs(hf_seeds, monomer_json, oh_test, dft_reactions, time.time() - t0)

    # Phase B: Minimal monomers needed for targeted DFT reactions (prioritize neutral first!)
    m_specs = monomer_specs()
    spec_map = {s["id"]: s for s in r_specs}
    needed = []
    for rid in args.dft_targets:
        if rid in spec_map:
            for nm in (spec_map[rid].get("sep_reactants") or []) + (spec_map[rid].get("sep_products") or []):
                if nm not in needed:
                    needed.append(nm)
    for nm in needed:
        if (time.time() - t0) / 60.0 >= args.soft_budget_min - 2.0:
            _log(f"[BUDGET] deferring monomer {nm}")
            continue
        b = run_or_load_monomer(nm, m_specs[nm])
        monomer_bundles[nm] = b
        entry = serialize_stationary(b["res"], b["sp"], sp_label="sp", com_dipole=b["res"].get("dipole_com_debye"))
        entry["sigma"] = b["sigma"]
        entry["formula"] = b["formula"]
        entry["source"] = b["source"]
        entry["native_pyscf_thermo_298K"] = b["native_298K"]
        monomer_json[nm] = entry
    write_outputs(hf_seeds, monomer_json, oh_test, dft_reactions, time.time() - t0)

    # Phase C: DFT P-RFO polish + exact Hessian + bidirectional IRC (budget-guarded)
    for rid in args.dft_targets:
        if rid not in spec_map:
            continue
        elapsed_min = (time.time() - t0) / 60.0
        if elapsed_min >= args.soft_budget_min - 1.5:
            _log(f"[BUDGET] elapsed={elapsed_min:.2f} min; deferring DFT polish of {rid} cleanly.")
            break
        spec = spec_map[rid]
        dft_reactions[rid] = run_dft_reaction(
            spec, hf_seeds[rid], monomer_bundles, t0, args.soft_budget_min, skip_irc=args.skip_irc
        )
        write_outputs(hf_seeds, monomer_json, oh_test, dft_reactions, time.time() - t0)

    write_outputs(hf_seeds, monomer_json, oh_test, dft_reactions, time.time() - t0)
    _log(f"=== SPRINT 2 DONE elapsed={(time.time()-t0)/60.0:.2f} min ===")


if __name__ == "__main__":
    main()
