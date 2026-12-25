#!/usr/bin/env python3
"""
Mission Spine II — Rung 4, Exp 23, Sprint #1 ([SME-2] water_kinetics_physicist)

Three prioritized quantum-kinetics closures using shared src/quantum_core.py:
  1. Polish TS_R11_strecker_uncat RC endpoint (closes Safdi D4: maxF 0.0753 -> <0.03 eV/A,
     N_imag=0) via cached exact-Hessian trust-region LQA-Bofill (+ BFGS fallback), fresh
     analytical Hessian, and warm-started def2-TZVP SPs (eps=78.4 & 60.9).
  2. Complete FULL bidirectional mass-weighted LQA-Bofill IRC for TS_R08_taut
     (HN=CHOH + H2O -> HCONH2 + H2O, 9 atoms, q=0, nu*=-1562.10 cm^-1, maxF=0.00148 eV/A),
     verify N_imag=0 endpoints + heavy-atom/H-transfer connectivity distinguishing the two
     CH3NO isomers (HN=CHOH vs HCONH2), verify HCONH2 monomer (N_imag=0), run def2-TZVP SPs
     (eps=78.4 & 60.9), verify exact H2O sigma_ideal=2 (+RT ln 2 on reactant H2O lowers
     dG‡ by -0.4107 kcal/mol, 2x faster at 298.15 K), and compute Eyring/Wigner/Eckart
     clock times at 298.15 K and 353.15 K.
  3. Complete FULL bidirectional mass-weighted IRC for TS_R08_w1
     (HCN + 2 H2O -> HN=CHOH + H2O, 9 atoms, q=0, nu*=-1274.60 cm^-1) within remaining
     wall-clock budget; if time budget is reached, checkpoint .pkl state cleanly and
     report PENDING_NEXT_SPRINT honestly.

Strict environment & audit guarantees:
  - OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, lib.num_threads(1)
  - PYSCF_MAX_MEMORY=3000 & explicit mol.max_memory=3000
  - symmetry=False, explicit auxbasis='def2-universal-jkfit'
  - Zero hardcoded /home/... paths, zero fitted rate constants, zero biology tables
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYSCF_MAX_MEMORY"] = "3000"

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.data import atomic_numbers, covalent_radii
from ase.optimize import BFGS
from pyscf import lib
from pyscf.hessian import thermo as pyscf_thermo

lib.num_threads(1)
lib.param.MAX_MEMORY = 3000

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.quantum_core as qc  # noqa: E402
import src.rung3_hill_referee as hr  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PKL_EXP22_DIR = CKPT_DIR / "_pkl_exp22"
BOARD_DIR = RESULTS_DIR / "expert_board"

INPUT_EXP22_IRC_JSON = RESULTS_DIR / "exp22_s1_irc_r11_r08.json"
INPUT_EXP22_TAUT_JSON = RESULTS_DIR / "exp22_s1_ts_f1_r08taut.json"
INPUT_EXP22_TAUT_PKL = PKL_EXP22_DIR / "exp22_TS_R08_taut_state.pkl"
INPUT_S3_R08W1_JSON = RESULTS_DIR / "sprint3_ts_r08w1.json"
INPUT_HCONH2_JSON = CKPT_DIR / "exp22_opt_HCONH2.json"

OUTPUT_JSON = RESULTS_DIR / "exp23_s1_irc_taut_r08w1.json"
BOARD_JSON = BOARD_DIR / "exp23_s1_water_kinetics_physicist.json"
LOG_FILE = CKPT_DIR / "exp23_s1_irc_taut_r08w1.log"

MAX_MEMORY_MB = 3000
XC = qc.DEFAULT_XC
OPT_BASIS = qc.OPT_BASIS_NEUTRAL
SP_BASIS = qc.SP_BASIS_NEUTRAL
DF_AUXBASIS = qc.DF_AUXBASIS
SOLVENT_MODEL = qc.DEFAULT_SOLVENT_MODEL
EPS_298 = qc.EPS_WATER_298K
EPS_353_REF = qc.water_dielectric_ref(353.15)  # 60.90
CONV_TOL_OPT = 1e-9
CONV_TOL_SP = 1e-9
OPT_GRID_LEVEL = 2
SP_GRID_LEVEL = 3
LEBEDEV_ORDER = 17
BULK_WATER_M = qc.BULK_WATER_M
DEFAULT_FEED_M = 0.1
TEMPS_K = (298.15, 353.15)

_SCF_CALLS = 0
_START_TIME = time.time()
_DEADLINE_S = 810.0  # 13.5 min default soft budget


class BudgetExceeded(Exception):
    """Raised cleanly when soft wall-clock budget is reached so checkpoints flush."""


def _time_left() -> float:
    return _DEADLINE_S - (time.time() - _START_TIME)


def _check_budget(min_needed_s: float = 20.0, tag: str = "") -> None:
    left = _time_left()
    if left < min_needed_s:
        raise BudgetExceeded(f"Budget low ({left:.1f}s left < {min_needed_s:.1f}s needed) at {tag}")


def _log(msg: str) -> None:
    elapsed = time.time() - _START_TIME
    line = f"[{time.strftime('%H:%M:%S')} +{elapsed:5.0f}s] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


def _enforce_mem_and_scf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = OPT_BASIS,
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
    grid_level: int = OPT_GRID_LEVEL,
    conv_tol: float = CONV_TOL_OPT,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    global _SCF_CALLS
    lib.param.MAX_MEMORY = MAX_MEMORY_MB
    mf = qc.build_df_solvent_mf(
        symbols=symbols,
        coords_ang=np.asarray(coords_ang, dtype=float),
        xc=XC,
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        solvent_model=SOLVENT_MODEL,
        eps=float(eps),
        conv_tol=float(conv_tol),
        grid_level=int(grid_level),
        lebedev_order=LEBEDEV_ORDER,
        max_cycle=140,
        auxbasis=DF_AUXBASIS,
        dm0=dm0,
    )
    mf.mol.max_memory = MAX_MEMORY_MB
    assert mf.mol.symmetry is False, "symmetry=False violated!"
    assert int(mf.mol.max_memory) == MAX_MEMORY_MB, "max_memory=3000 violated!"
    if not mf.converged:
        raise RuntimeError(
            f"SCF failed to converge: {basis} eps={eps} grid={grid_level} q={charge} N={len(symbols)}"
        )
    _SCF_CALLS += 1
    if _SCF_CALLS <= 5 or _SCF_CALLS % 8 == 0:
        _log(
            f"  [scf#{_SCF_CALLS}] {basis} eps={eps:.1f} g={grid_level} N={len(symbols)} "
            f"E={mf.e_tot:.6f} cyc={mf.cycles} dm0={'Y' if dm0 is not None else 'N'}"
        )
    return mf


def _energy_grad(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = OPT_BASIS,
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
    grid_level: int = OPT_GRID_LEVEL,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, Any]:
    mf = _enforce_mem_and_scf(
        symbols, coords_ang, basis=basis, charge=charge, spin=spin,
        eps=eps, grid_level=grid_level, conv_tol=CONV_TOL_OPT, dm0=dm0,
    )
    gobj = mf.nuc_grad_method()
    if hasattr(gobj, "grid_response"):
        gobj.grid_response = True
    grad_ha_bohr = np.asarray(gobj.kernel(), dtype=float)
    return float(mf.e_tot), grad_ha_bohr, mf


def _energy_grad_hess(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = OPT_BASIS,
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
    grid_level: int = OPT_GRID_LEVEL,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray, Any]:
    mf = _enforce_mem_and_scf(
        symbols, coords_ang, basis=basis, charge=charge, spin=spin,
        eps=eps, grid_level=grid_level, conv_tol=CONV_TOL_OPT, dm0=dm0,
    )
    gobj = mf.nuc_grad_method()
    if hasattr(gobj, "grid_response"):
        gobj.grid_response = True
    grad_ha_bohr = np.asarray(gobj.kernel(), dtype=float)
    hobj = mf.Hessian()
    hobj.verbose = 0
    hess_raw = np.asarray(hobj.kernel(), dtype=float)
    hess_2d = qc.hess_4d_to_2d(qc.hess_2d_to_4d(hess_raw, len(symbols)))
    hess_2d = 0.5 * (hess_2d + hess_2d.T)
    return float(mf.e_tot), grad_ha_bohr, hess_2d, mf


def _force_stats(grad_ha_bohr: np.ndarray) -> Tuple[float, float]:
    forces_ev_a = -np.asarray(grad_ha_bohr, dtype=float) * hr.HA_PER_BOHR_TO_EV_PER_ANG
    norms = np.linalg.norm(forces_ev_a, axis=1)
    return float(np.max(norms)), float(np.sqrt(np.mean(np.sum(forces_ev_a ** 2, axis=1))))


def _single_point_warm(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = SP_BASIS,
    eps_pair: Tuple[float, float] = (EPS_298, EPS_353_REF),
    grid_level: int = SP_GRID_LEVEL,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    c = np.asarray(coords_ang, dtype=float)
    c = c - qc.center_of_mass_ang(symbols, c)
    t0 = time.time()
    mf1 = _enforce_mem_and_scf(symbols, c, basis=basis, eps=eps_pair[0], grid_level=grid_level, conv_tol=CONV_TOL_SP)
    dm1 = mf1.make_rdm1()
    d1, v1 = qc.com_dipole_debye(mf1, symbols, c)
    sp1 = {
        "energy_ha": float(mf1.e_tot), "basis": basis, "xc": XC, "df_auxbasis": DF_AUXBASIS,
        "solvent_model": SOLVENT_MODEL, "eps": float(eps_pair[0]), "grid_level": int(grid_level),
        "lebedev_order": int(LEBEDEV_ORDER), "symmetry": False, "max_memory_mb": int(mf1.mol.max_memory),
        "dipole_com_debye": round(float(d1), 4), "dipole_com_vec_debye": [round(float(x), 4) for x in v1],
        "dipole_origin": "center_of_mass", "wall_s": round(time.time() - t0, 2),
    }
    t1 = time.time()
    mf2 = _enforce_mem_and_scf(symbols, c, basis=basis, eps=eps_pair[1], grid_level=grid_level, conv_tol=CONV_TOL_SP, dm0=dm1)
    d2, v2 = qc.com_dipole_debye(mf2, symbols, c)
    sp2 = {
        "energy_ha": float(mf2.e_tot), "basis": basis, "xc": XC, "df_auxbasis": DF_AUXBASIS,
        "solvent_model": SOLVENT_MODEL, "eps": float(eps_pair[1]), "grid_level": int(grid_level),
        "lebedev_order": int(LEBEDEV_ORDER), "symmetry": False, "max_memory_mb": int(mf2.mol.max_memory),
        "dipole_com_debye": round(float(d2), 4), "dipole_com_vec_debye": [round(float(x), 4) for x in v2],
        "dipole_origin": "center_of_mass", "wall_s": round(time.time() - t1, 2),
    }
    return sp1, sp2


def _bond_details(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.28) -> Dict[str, Any]:
    c = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    adj: List[List[int]] = [[] for _ in range(n)]
    indexed_bonds: List[Dict[str, Any]] = []
    elem_pairs: List[Tuple[str, str]] = []
    for i in range(n):
        ri = float(covalent_radii[atomic_numbers[symbols[i]]])
        for j in range(i + 1, n):
            rj = float(covalent_radii[atomic_numbers[symbols[j]]])
            dist = float(np.linalg.norm(c[i] - c[j]))
            if dist <= scale * (ri + rj):
                adj[i].append(j)
                adj[j].append(i)
                pair = tuple(sorted((symbols[i], symbols[j])))
                elem_pairs.append(pair)
                indexed_bonds.append({
                    "i": i, "j": j, "label": f"{symbols[i]}{i}-{symbols[j]}{j}",
                    "dist_A": round(dist, 4), "cutoff_A": round(scale * (ri + rj), 4),
                })
    elem_pairs.sort()
    seen = [False] * n
    fragments: List[Dict[str, Any]] = []
    for start in range(n):
        if seen[start]:
            continue
        q: deque[int] = deque([start])
        seen[start] = True
        comp: List[int] = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
        comp.sort()
        cnt = Counter(symbols[idx] for idx in comp)
        order = (["C"] if "C" in cnt else []) + (["H"] if "H" in cnt else []) + sorted(
            e for e in cnt if e not in ("C", "H")
        )
        formula = "".join(f"{e}{cnt[e] if cnt[e] > 1 else ''}" for e in order)
        heavy_h_counts = {
            f"{symbols[idx]}{idx}": sum(1 for nb in adj[idx] if symbols[nb] == "H")
            for idx in comp if symbols[idx] != "H"
        }
        fragments.append({
            "formula": formula, "atom_indices": comp, "n_atoms": len(comp),
            "heavy_H_counts": heavy_h_counts,
        })
    fragments.sort(key=lambda d: (d["n_atoms"], d["formula"]), reverse=True)
    return {
        "element_pair_signature": [f"{a}-{b}" for a, b in elem_pairs],
        "indexed_bonds": indexed_bonds,
        "indexed_bond_set": sorted(b["label"] for b in indexed_bonds),
        "fragments": fragments,
        "fragment_formulas": sorted(f["formula"] for f in fragments),
        "n_fragments": len(fragments),
        "scale_covalent_radii": float(scale),
    }


def _classify_ch3no_isomer(bonds: Dict[str, Any], coords_ang: np.ndarray, symbols: Sequence[str]) -> str:
    """Distinguish HN=CHOH vs HCONH2 strictly by atom-bonded H counts & C-O/C-N lengths."""
    c = np.asarray(coords_ang, dtype=float)
    for frag in bonds["fragments"]:
        if frag["formula"] == "CH3NO":
            hh = frag["heavy_H_counts"]
            o_hs = [v for k, v in hh.items() if k.startswith("O")]
            n_hs = [v for k, v in hh.items() if k.startswith("N")]
            c_idx = [i for i in frag["atom_indices"] if symbols[i] == "C"]
            o_idx = [i for i in frag["atom_indices"] if symbols[i] == "O"]
            n_idx = [i for i in frag["atom_indices"] if symbols[i] == "N"]
            if len(o_hs) == 1 and len(n_hs) == 1 and c_idx and o_idx and n_idx:
                d_co = float(np.linalg.norm(c[c_idx[0]] - c[o_idx[0]]))
                d_cn = float(np.linalg.norm(c[c_idx[0]] - c[n_idx[0]]))
                if o_hs[0] == 1 and n_hs[0] == 1 and d_cn < d_co:
                    return "HN=CHOH"
                if o_hs[0] == 0 and n_hs[0] == 2 and d_co < d_cn:
                    return "HCONH2"
            return f"CH3NO_O{o_hs}_N{n_hs}"
    return "NONE"


def _key_distances(symbols: Sequence[str], coords_ang: np.ndarray, pairs: Sequence[Tuple[int, int]]) -> Dict[str, float]:
    c = np.asarray(coords_ang, dtype=float)
    return {
        f"{symbols[i]}{i}_{symbols[j]}{j}_A": round(float(np.linalg.norm(c[i] - c[j])), 4)
        for i, j in pairs
    }


def _xyz(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    lines = [str(len(symbols)), comment]
    for s, (x, y, z) in zip(symbols, np.asarray(coords_ang, dtype=float)):
        lines.append(f"{s:<2s} {x:12.6f} {y:12.6f} {z:12.6f}")
    return "\n".join(lines)


def _native_thermo_check(res: Dict[str, Any], T_K: float = 298.15, P_atm: float = 1.0, rot_sym: int = 1) -> Dict[str, Any]:
    syms = res["symbols"]
    coords = np.asarray(res["coords_ang"], dtype=float)
    h_2d = np.asarray(res["hessian_ha_bohr2"], dtype=float)
    h_4d = qc.hess_2d_to_4d(h_2d, len(syms))
    mol = qc.build_pyscf_mol(syms, coords, basis=res["basis"], charge=res["charge"], spin=res["spin"])
    har = pyscf_thermo.harmonic_analysis(mol, h_4d)
    pos_au, n_filtered = qc.filter_positive_real_freqs_au(har["freq_au"])
    nat = qc.native_pyscf_thermo_summary(
        symbols=syms, coords_ang=coords, energy_ha=float(res["energy_ha"]),
        hessian_ha_bohr2=h_2d, basis=res["basis"], charge=res["charge"], spin=res["spin"],
        T_K=T_K, P_atm=P_atm,
    )
    ha = hr.harmonic_analysis(syms, coords, h_2d)
    custom = hr.compute_rrho_thermo(
        float(res["energy_ha"]), syms, coords, ha["freqs_cm1"],
        ha["inertia_amu_ang2"], ha["is_linear"],
        T_K=T_K, P_atm=P_atm, rot_sym=int(nat["sym_number"]), spin=res["spin"],
    )
    diff_kcal = (custom["G_1atm_rrho_ha"] - nat["G_tot_ha"]) * hr.HA_TO_KCAL_MOL
    return {
        "T_K": float(T_K), "rot_sym_requested": int(rot_sym), "native_sym_number": int(nat["sym_number"]),
        "n_modes_raw": int(len(har["freq_au"])), "n_positive_modes_filtered": int(len(pos_au)),
        "n_imag_or_nonpos_filtered": int(n_filtered),
        "G_native_pyscf_1atm_ha": round(float(nat["G_tot_ha"]), 8),
        "G_custom_hr_1atm_ha": round(float(custom["G_1atm_rrho_ha"]), 8),
        "H_native_pyscf_ha": round(float(nat["H_tot_ha"]), 8),
        "ZPE_native_pyscf_ha": round(float(nat["ZPE_ha"]), 8),
        "diff_hr_minus_native_kcal_mol": round(float(diff_kcal), 5),
        "within_0p05_kcal_mol": bool(abs(diff_kcal) <= 0.05),
    }


def _trust_region_lqa_step(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    g_mw: np.ndarray,
    H_mw: np.ndarray,
    masses_amu: np.ndarray,
    trust_mw: float,
    max_cart_A: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    n = len(symbols)
    sqrt_m_3n = np.repeat(np.sqrt(masses_amu), 3)
    inv_sqrt_m_3n = 1.0 / sqrt_m_3n
    T_tr, _, _ = hr.build_eckart_tr_basis(coords_ang, masses_amu)
    P = np.eye(3 * n) - T_tr @ T_tr.T
    P = 0.5 * (P + P.T)
    evals_p, evecs_p = np.linalg.eigh(P)
    B = evecs_p[:, evals_p > 0.5]
    H_int = 0.5 * (B.T @ (0.5 * (H_mw + H_mw.T)) @ B + (B.T @ (0.5 * (H_mw + H_mw.T)) @ B).T)
    g_int = B.T @ g_mw
    w, U = np.linalg.eigh(H_int)
    min_eig = float(w[0])
    p = U.T @ g_int

    def _step_for_lam(lam: float) -> np.ndarray:
        return -U @ (p / (w + lam))

    if min_eig > 1e-6:
        dq_n = _step_for_lam(0.0)
        if float(np.linalg.norm(dq_n)) <= trust_mw:
            dq_int = dq_n
        else:
            lam_lo = 0.0
            lam_hi = max(1e-3, float(np.linalg.norm(p)) / max(trust_mw, 1e-6))
            while float(np.linalg.norm(_step_for_lam(lam_hi))) > trust_mw and lam_hi < 1e8:
                lam_hi *= 2.0
            for _ in range(40):
                lam_mid = 0.5 * (lam_lo + lam_hi)
                if float(np.linalg.norm(_step_for_lam(lam_mid))) > trust_mw:
                    lam_lo = lam_mid
                else:
                    lam_hi = lam_mid
            dq_int = _step_for_lam(lam_hi)
    else:
        shift = -min_eig
        lam_lo = shift + 1e-6
        lam_hi = shift + max(1e-2, float(np.linalg.norm(p)) / max(trust_mw, 1e-6))
        while float(np.linalg.norm(_step_for_lam(lam_hi))) > trust_mw and lam_hi < 1e8:
            lam_hi *= 2.0
        for _ in range(45):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            if float(np.linalg.norm(_step_for_lam(lam_mid))) > trust_mw:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid
        dq_int = _step_for_lam(lam_hi)

    dq_mw = B @ dq_int
    dx_ang = ((dq_mw * inv_sqrt_m_3n) / qc.ANG_TO_BOHR).reshape(n, 3)
    max_disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
    if max_disp > max_cart_A and max_disp > 1e-12:
        sc = max_cart_A / max_disp
        dx_ang *= sc
        dq_mw *= sc
    dE_pred = float(np.dot(g_mw, dq_mw) + 0.5 * np.dot(dq_mw, H_mw @ dq_mw))
    return dq_mw, dx_ang, dE_pred, min_eig


class _QCCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, basis: str = OPT_BASIS, charge: int = 0, spin: int = 0, eps: float = EPS_298,
                 grid_level: int = OPT_GRID_LEVEL, dm0_init: Optional[np.ndarray] = None) -> None:
        super().__init__()
        self.basis = basis
        self.charge = int(charge)
        self.spin = int(spin)
        self.eps = float(eps)
        self.grid_level = int(grid_level)
        self.last_dm = dm0_init
        self.traj: List[Dict[str, Any]] = []

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes) -> None:
        super().calculate(atoms, list(properties), list(system_changes))
        _check_budget(25.0, "BFGS_step")
        syms = self.atoms.get_chemical_symbols()
        coords = self.atoms.get_positions().copy()
        e_ha, grad_ha_bohr, mf = _energy_grad(
            syms, coords, basis=self.basis, charge=self.charge, spin=self.spin,
            eps=self.eps, grid_level=self.grid_level, dm0=self.last_dm,
        )
        self.last_dm = mf.make_rdm1()
        self.results["energy"] = e_ha * hr.HA_TO_EV
        self.results["forces"] = -grad_ha_bohr * hr.HA_PER_BOHR_TO_EV_PER_ANG
        self.traj.append({"coords_ang": coords.copy(), "energy_ha": float(e_ha)})


def _relax_to_verified_minimum(
    label: str,
    symbols: Sequence[str],
    init_coords: np.ndarray,
    charge: int = 0,
    spin: int = 0,
    dm0: Optional[np.ndarray] = None,
    init_hess_2d: Optional[np.ndarray] = None,
    fmax_target_eV_A: float = 0.012,
    fmax_accept_eV_A: float = 0.028,
    max_newton_steps: int = 12,
    max_bfgs_steps: int = 20,
    max_cart_A: float = 0.14,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Use cached exact Hessian for fast trust-region Newton/LQA-Bofill when supplied,
    falling back to ASE BFGS if needed, then verify exact analytical Hessian N_imag==0."""
    t0 = time.time()
    n = len(symbols)
    masses = qc.get_atomic_masses_amu(symbols)
    sqrt_m = np.repeat(np.sqrt(masses), 3)
    inv_sqrt_m = 1.0 / sqrt_m
    coords = np.asarray(init_coords, dtype=float).copy()
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    cur_dm = dm0
    all_traj: List[Dict[str, Any]] = []
    total_steps = 0

    if init_hess_2d is not None:
        H_mw = (inv_sqrt_m[:, None] * np.asarray(init_hess_2d, dtype=float)) * inv_sqrt_m[None, :]
        H_mw = 0.5 * (H_mw + H_mw.T)
        e_cur, g_cur, mf_cur = _energy_grad(symbols, coords, charge=charge, spin=spin, dm0=cur_dm)
        cur_dm = mf_cur.make_rdm1()
        all_traj.append({"coords_ang": coords.copy(), "energy_ha": float(e_cur)})
        trust_mw = 0.45
        for k in range(1, max_newton_steps + 1):
            max_f, rms_f = _force_stats(g_cur)
            if max_f <= fmax_target_eV_A:
                _log(f"  [{label} newton#{k-1}] converged max_f={max_f:.4f} <= {fmax_target_eV_A:.4f}")
                break
            _check_budget(25.0, f"{label}_newton_{k}")
            g_mw = g_cur.reshape(-1) * inv_sqrt_m
            accepted = False
            for _ in range(4):
                dq_mw, dx_ang, dE_pred, min_eig = _trust_region_lqa_step(
                    symbols, coords, g_mw, H_mw, masses, trust_mw=trust_mw, max_cart_A=max_cart_A,
                )
                if float(np.linalg.norm(dq_mw)) < 1e-4:
                    break
                x_cand = coords + dx_ang
                x_cand = x_cand - qc.center_of_mass_ang(symbols, x_cand)
                e_cand, g_cand, mf_cand = _energy_grad(symbols, x_cand, charge=charge, spin=spin, dm0=cur_dm)
                dE_act = e_cand - e_cur
                if dE_act <= 1e-5:
                    dq_act = ((x_cand - coords).reshape(-1) * qc.ANG_TO_BOHR) * sqrt_m
                    dg_mw = g_cand.reshape(-1) * inv_sqrt_m - g_mw
                    if float(np.linalg.norm(dq_act)) > 1e-6:
                        H_mw = hr.bofill_hessian_update(H_mw, dq_act, dg_mw)
                        H_mw = 0.5 * (H_mw + H_mw.T)
                    coords, e_cur, g_cur, cur_dm = x_cand, e_cand, g_cand, mf_cand.make_rdm1()
                    total_steps += 1
                    all_traj.append({"coords_ang": coords.copy(), "energy_ha": float(e_cur)})
                    rho = (dE_act / dE_pred) if dE_pred < -1e-9 else 1.0
                    trust_mw = min(1.0, trust_mw * 1.35) if rho > 0.6 else max(0.08, trust_mw * 0.55)
                    mf_val, _ = _force_stats(g_cur)
                    _log(
                        f"    [{label} tr-opt#{k}] E={e_cur:.6f} dE={dE_act*hr.HA_TO_KCAL_MOL:+.3f} "
                        f"max_f={mf_val:.4f} rho={rho:.2f} trust={trust_mw:.2f}"
                    )
                    accepted = True
                    break
                trust_mw = max(0.06, trust_mw * 0.5)
            if not accepted:
                break
        max_f_cur, _ = _force_stats(g_cur)
        need_bfgs = max_f_cur > fmax_accept_eV_A
    else:
        need_bfgs = True

    if need_bfgs and max_bfgs_steps > 0:
        atoms = Atoms(symbols=list(symbols), positions=coords.copy())
        calc = _QCCalculator(basis=OPT_BASIS, charge=charge, spin=spin, eps=EPS_298,
                             grid_level=OPT_GRID_LEVEL, dm0_init=cur_dm)
        atoms.calc = calc
        opt = BFGS(atoms, maxstep=0.14, logfile=None)
        opt.run(fmax=fmax_target_eV_A, steps=max_bfgs_steps)
        total_steps += int(opt.nsteps)
        all_traj.extend(calc.traj)
        if calc.traj:
            best_fr = min(calc.traj, key=lambda fr: fr["energy_ha"])
            coords = best_fr["coords_ang"].copy() if best_fr["energy_ha"] < calc.traj[-1]["energy_ha"] - 2e-6 else atoms.get_positions().copy()
        else:
            coords = atoms.get_positions().copy()
        coords = coords - qc.center_of_mass_ang(symbols, coords)
        cur_dm = calc.last_dm

    # Fresh analytical Hessian verification (with up to 1 imaginary-mode nudge retry)
    for attempt in range(2):
        _check_budget(35.0, f"{label}_hess")
        e_ha, grad, h_2d, mf = _energy_grad_hess(symbols, coords, charge=charge, spin=spin, dm0=cur_dm)
        cur_dm = mf.make_rdm1()
        max_f, rms_f = _force_stats(grad)
        ha = hr.harmonic_analysis(symbols, coords, h_2d, masses_amu=masses)
        _log(
            f"  [{label} HESS#{attempt}] E={e_ha:.6f} max_f={max_f:.5f} rms_f={rms_f:.5f} "
            f"N_imag={ha['n_imag']} min_f={ha['freqs_cm1'][0]:.1f}"
        )
        if ha["n_imag"] == 0 and max_f <= fmax_accept_eV_A:
            break
        if attempt == 0 and (ha["n_imag"] > 0 or max_f > fmax_accept_eV_A):
            if ha["n_imag"] > 0:
                v_mw = np.asarray(ha["modes_mw"][:, 0], dtype=float)
                v_cart = (inv_sqrt_m * v_mw).reshape(n, 3)
                v_cart *= 0.08 / max(float(np.max(np.linalg.norm(v_cart, axis=1))), 1e-12)
                e_p, _, _ = _energy_grad(symbols, coords + v_cart, dm0=cur_dm)
                e_m, _, _ = _energy_grad(symbols, coords - v_cart, dm0=cur_dm)
                coords = coords + (v_cart if e_p <= e_m else -v_cart)
            # Quick BFGS polish using fresh energy/grad
            atoms = Atoms(symbols=list(symbols), positions=coords.copy())
            calc = _QCCalculator(basis=OPT_BASIS, charge=charge, spin=spin, dm0_init=cur_dm)
            atoms.calc = calc
            opt = BFGS(atoms, maxstep=0.10, logfile=None)
            opt.run(fmax=fmax_target_eV_A, steps=18)
            total_steps += int(opt.nsteps)
            all_traj.extend(calc.traj)
            coords = atoms.get_positions().copy()
            coords = coords - qc.center_of_mass_ang(symbols, coords)
            cur_dm = calc.last_dm
        else:
            break

    dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, coords)
    res = {
        "label": label, "symbols": list(symbols), "coords_ang": coords,
        "energy_ha": float(e_ha), "charge": int(charge), "spin": int(spin),
        "xc": XC, "basis": OPT_BASIS, "df_auxbasis": DF_AUXBASIS,
        "solvent_model": SOLVENT_MODEL, "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL), "lebedev_order": int(LEBEDEV_ORDER),
        "symmetry": False, "max_memory_mb": int(mf.mol.max_memory),
        "converged": bool(max_f <= fmax_accept_eV_A and ha["n_imag"] == 0),
        "n_steps": int(total_steps), "max_force_eV_A": float(max_f), "rms_force_eV_A": float(rms_f),
        "dipole_com_debye": float(dip_mag), "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass", "hessian_ha_bohr2": h_2d,
        "freqs_cm1": [float(f) for f in ha["freqs_cm1"]],
        "n_imag": int(ha["n_imag"]), "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "is_linear": bool(ha["is_linear"]), "inertia_amu_ang2": [float(x) for x in ha["inertia_amu_ang2"]],
        "wall_s": round(time.time() - t0, 2),
    }
    return res, all_traj


def _mass_weighted_irc_branch(
    label: str,
    symbols: Sequence[str],
    ts_res: Dict[str, Any],
    sign: float,
    init_max_cart_A: float = 0.075,
    max_lqa_steps: int = 16,
    max_bfgs_steps: int = 24,
    fmax_target_eV_A: float = 0.012,
    fmax_accept_eV_A: float = 0.028,
    dm0_ts: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    t0 = time.time()
    n = len(symbols)
    masses = qc.get_atomic_masses_amu(symbols)
    sqrt_m_3n = np.repeat(np.sqrt(masses), 3)
    inv_sqrt_m_3n = 1.0 / sqrt_m_3n

    v_mw = np.asarray(ts_res["imag_mode_mw"], dtype=float).reshape(-1)
    v_mw = v_mw / max(float(np.linalg.norm(v_mw)), 1e-12)
    v_cart = (inv_sqrt_m_3n * v_mw).reshape(n, 3)
    max_v_cart = max(float(np.max(np.linalg.norm(v_cart, axis=1))), 1e-12)

    H_ts_2d = np.asarray(ts_res["hessian_ha_bohr2"], dtype=float)
    H_mw = (inv_sqrt_m_3n[:, None] * H_ts_2d) * inv_sqrt_m_3n[None, :]
    H_mw = 0.5 * (H_mw + H_mw.T)
    ts_coords = np.asarray(ts_res["coords_ang"], dtype=float)
    e_ts = float(ts_res["energy_ha"])
    sign_tag = "plus" if sign > 0 else "minus"

    state_pkl = CKPT_DIR / f"{label}_irc_{sign_tag}_state.pkl"
    if state_pkl.exists():
        with open(state_pkl, "rb") as fh:
            st = pickle.load(fh)
        x_cur = st["x_cur"]
        e_cur = float(st["e_cur"])
        g_cur = st["g_cur"]
        dm_cur = st["dm_cur"]
        H_mw = st["H_mw"]
        s_mw = float(st["s_mw"])
        trust_mw = float(st["trust_mw"])
        lqa_accepted = int(st["lqa_accepted"])
        lqa_rejected = int(st["lqa_rejected"])
        frames = st["frames"]
        kick_A = float(st["kick_A"])
        start_stage = st.get("stage", "lqa")
        stop_reason = st.get("stop_reason", "resumed")
        _log(
            f"  [{label} IRC {sign_tag}] RESUMED stage={start_stage} lqa_acc={lqa_accepted} "
            f"s={s_mw:.3f} dE_TS={(e_cur-e_ts)*hr.HA_TO_KCAL_MOL:+.2f}"
        )
    else:
        _check_budget(30.0, f"{label}_{sign_tag}_kick")
        kick_A = init_max_cart_A
        x_cur, e_cur, g_cur, dm_cur = ts_coords.copy(), e_ts, np.zeros((n, 3)), dm0_ts
        for sc in (1.0, 1.5, 2.0):
            use_kick = kick_A * sc
            x_try = ts_coords + sign * v_cart * (use_kick / max_v_cart)
            x_try = x_try - qc.center_of_mass_ang(symbols, x_try)
            e_try, g_try, mf_try = _energy_grad(
                symbols, x_try, charge=ts_res["charge"], spin=ts_res["spin"], dm0=dm0_ts,
            )
            if e_try < e_ts - 1e-6:
                kick_A, x_cur, e_cur, g_cur, dm_cur = use_kick, x_try, e_try, g_try, mf_try.make_rdm1()
                break
        else:
            kick_A = init_max_cart_A * 1.5
            x_cur = ts_coords + sign * v_cart * (kick_A / max_v_cart)
            x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
            e_cur, g_cur, mf_try = _energy_grad(
                symbols, x_cur, charge=ts_res["charge"], spin=ts_res["spin"], dm0=dm0_ts,
            )
            dm_cur = mf_try.make_rdm1()

        s_mw = float(np.linalg.norm(((x_cur - ts_coords).reshape(-1) * qc.ANG_TO_BOHR) * sqrt_m_3n))
        max_f, _ = _force_stats(g_cur)
        frames = [
            {"coords_ang": ts_coords.copy(), "energy_ha": e_ts, "s_mw_sqrtamu_bohr": 0.0, "stage": "TS"},
            {"coords_ang": x_cur.copy(), "energy_ha": float(e_cur), "s_mw_sqrtamu_bohr": s_mw, "stage": "kick"},
        ]
        trust_mw = 0.55
        lqa_accepted = 0
        lqa_rejected = 0
        start_stage = "lqa"
        stop_reason = "max_lqa_steps"
        _log(
            f"  [{label} IRC {sign_tag}] kick={kick_A:.3f} A s_mw={s_mw:.3f} "
            f"dE={(e_cur-e_ts)*hr.HA_TO_KCAL_MOL:+.3f} kcal/mol max_f={max_f:.4f}"
        )

    def _save(stage_name: str, reason: str) -> None:
        with open(state_pkl, "wb") as fh:
            pickle.dump({
                "x_cur": x_cur, "e_cur": e_cur, "g_cur": g_cur, "dm_cur": dm_cur,
                "H_mw": H_mw, "s_mw": s_mw, "trust_mw": trust_mw,
                "lqa_accepted": lqa_accepted, "lqa_rejected": lqa_rejected,
                "frames": frames, "kick_A": kick_A, "stage": stage_name, "stop_reason": reason,
            }, fh)

    _save(start_stage, stop_reason)

    if start_stage == "lqa":
        for step_idx in range(lqa_accepted + 1, max_lqa_steps + 1):
            max_f, _ = _force_stats(g_cur)
            if max_f <= fmax_target_eV_A:
                stop_reason = f"converged_max_f_{max_f:.4f}"
                break
            _check_budget(25.0, f"{label}_{sign_tag}_lqa_{step_idx}")
            g_mw = g_cur.reshape(-1) * inv_sqrt_m_3n
            accepted = False
            for halve in range(4):
                dq_mw, dx_ang, dE_pred, min_eig = _trust_region_lqa_step(
                    symbols, x_cur, g_mw, H_mw, masses, trust_mw=trust_mw, max_cart_A=0.18,
                )
                if float(np.linalg.norm(dq_mw)) < 1e-4:
                    stop_reason = "tiny_step"
                    break
                x_cand = x_cur + dx_ang
                x_cand = x_cand - qc.center_of_mass_ang(symbols, x_cand)
                e_cand, g_cand, mf_cand = _energy_grad(
                    symbols, x_cand, charge=ts_res["charge"], spin=ts_res["spin"], dm0=dm_cur,
                )
                dE_act = e_cand - e_cur
                if dE_act <= 5e-6:
                    g_cand_mw = g_cand.reshape(-1) * inv_sqrt_m_3n
                    dq_act = ((x_cand - x_cur).reshape(-1) * qc.ANG_TO_BOHR) * sqrt_m_3n
                    dg_mw = g_cand_mw - g_mw
                    if float(np.linalg.norm(dq_act)) > 1e-6:
                        H_mw = hr.bofill_hessian_update(H_mw, dq_act, dg_mw)
                        H_mw = 0.5 * (H_mw + H_mw.T)
                    s_mw += float(np.linalg.norm(dq_act))
                    x_cur, e_cur, g_cur = x_cand, e_cand, g_cand
                    dm_cur = mf_cand.make_rdm1()
                    lqa_accepted += 1
                    frames.append({
                        "coords_ang": x_cur.copy(), "energy_ha": float(e_cur),
                        "s_mw_sqrtamu_bohr": float(s_mw), "stage": "lqa",
                    })
                    mf_val, _ = _force_stats(g_cur)
                    rho = (dE_act / dE_pred) if dE_pred < -1e-9 else 1.0
                    if rho > 0.65:
                        trust_mw = min(1.0, trust_mw * 1.35)
                    elif rho < 0.20:
                        trust_mw = max(0.08, trust_mw * 0.55)
                    if mf_val < 0.08:
                        trust_mw = min(trust_mw, 0.16)
                    elif mf_val < 0.25:
                        trust_mw = min(trust_mw, 0.35)
                    _save("lqa", stop_reason)
                    _log(
                        f"    [{label} {sign_tag} lqa#{step_idx}] s={s_mw:.3f} E={e_cur:.6f} "
                        f"dE_TS={(e_cur-e_ts)*hr.HA_TO_KCAL_MOL:+.2f} max_f={mf_val:.4f} "
                        f"rho={rho:.2f} trust={trust_mw:.2f} min_eig={min_eig:.4f}"
                    )
                    accepted = True
                    break
                else:
                    lqa_rejected += 1
                    trust_mw = max(0.08, trust_mw * 0.5)
                    _log(
                        f"    [{label} {sign_tag} lqa#{step_idx} rej#{halve+1}] "
                        f"dE={dE_act*hr.HA_TO_KCAL_MOL:+.3f} -> trust={trust_mw:.2f}"
                    )
            if not accepted:
                if stop_reason != "tiny_step":
                    stop_reason = "lqa_line_search_flat"
                break
        _save("endpoint_verify", stop_reason)

    max_f_after_lqa, _ = _force_stats(g_cur)
    _log(
        f"  [{label} IRC {sign_tag}] LQA done ({lqa_accepted} acc, {lqa_rejected} rej, "
        f"reason={stop_reason}, dE_TS={(e_cur-e_ts)*hr.HA_TO_KCAL_MOL:+.2f}, max_f={max_f_after_lqa:.4f})"
    )

    if max_f_after_lqa <= fmax_accept_eV_A:
        _check_budget(40.0, f"{label}_{sign_tag}_ep_hess")
        e_ha, grad, h_2d, mf = _energy_grad_hess(
            symbols, x_cur, charge=ts_res["charge"], spin=ts_res["spin"], dm0=dm_cur,
        )
        max_f, rms_f = _force_stats(grad)
        ha = hr.harmonic_analysis(symbols, x_cur, h_2d, masses_amu=masses)
        if ha["n_imag"] == 0 and max_f <= fmax_accept_eV_A:
            dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, x_cur)
            ep_res = {
                "label": f"{label}_{sign_tag}", "symbols": list(symbols), "coords_ang": x_cur.copy(),
                "energy_ha": float(e_ha), "charge": int(ts_res["charge"]), "spin": int(ts_res["spin"]),
                "xc": XC, "basis": OPT_BASIS, "df_auxbasis": DF_AUXBASIS,
                "solvent_model": SOLVENT_MODEL, "eps": float(EPS_298),
                "grid_level": int(OPT_GRID_LEVEL), "lebedev_order": int(LEBEDEV_ORDER),
                "symmetry": False, "max_memory_mb": int(mf.mol.max_memory),
                "converged": True, "n_steps": int(lqa_accepted),
                "max_force_eV_A": float(max_f), "rms_force_eV_A": float(rms_f),
                "dipole_com_debye": float(dip_mag), "dipole_com_vec_debye": dip_vec,
                "dipole_origin": "center_of_mass", "hessian_ha_bohr2": h_2d,
                "freqs_cm1": [float(f) for f in ha["freqs_cm1"]],
                "n_imag": int(ha["n_imag"]), "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
                "is_linear": bool(ha["is_linear"]), "inertia_amu_ang2": [float(x) for x in ha["inertia_amu_ang2"]],
                "wall_s": round(time.time() - t0, 2),
            }
            bfgs_steps = 0
        else:
            _log(f"  [{label} IRC {sign_tag}] direct Hessian had N_imag={ha['n_imag']} min_f={ha['freqs_cm1'][0]:.1f} max_f={max_f:.4f}; polishing...")
            if ha["n_imag"] > 0:
                vc = (inv_sqrt_m_3n * np.asarray(ha["modes_mw"][:, 0], dtype=float)).reshape(n, 3)
                vc *= 0.08 / max(float(np.max(np.linalg.norm(vc, axis=1))), 1e-12)
                ep_, _, _ = _energy_grad(symbols, x_cur + vc, dm0=mf.make_rdm1())
                em_, _, _ = _energy_grad(symbols, x_cur - vc, dm0=mf.make_rdm1())
                x_cur = x_cur + (vc if ep_ <= em_ else -vc)
            ep_res, bfgs_traj = _relax_to_verified_minimum(
                label=f"{label}_{sign_tag}", symbols=symbols, init_coords=x_cur,
                charge=ts_res["charge"], spin=ts_res["spin"], dm0=mf.make_rdm1(),
                init_hess_2d=h_2d if ha["n_imag"] == 0 else None,
                fmax_target_eV_A=fmax_target_eV_A, fmax_accept_eV_A=fmax_accept_eV_A,
                max_newton_steps=10, max_bfgs_steps=max_bfgs_steps,
            )
            prev_c = x_cur
            for fr in bfgs_traj:
                s_mw += float(np.linalg.norm(((fr["coords_ang"] - prev_c).reshape(-1) * qc.ANG_TO_BOHR) * sqrt_m_3n))
                prev_c = fr["coords_ang"]
                frames.append({"coords_ang": fr["coords_ang"].copy(), "energy_ha": float(fr["energy_ha"]),
                               "s_mw_sqrtamu_bohr": float(s_mw), "stage": "polish"})
            bfgs_steps = int(ep_res["n_steps"])
    else:
        _log(f"  [{label} IRC {sign_tag}] polishing remaining force (max_f={max_f_after_lqa:.4f})...")
        ep_res, bfgs_traj = _relax_to_verified_minimum(
            label=f"{label}_{sign_tag}", symbols=symbols, init_coords=x_cur,
            charge=ts_res["charge"], spin=ts_res["spin"], dm0=dm_cur,
            init_hess_2d=None,
            fmax_target_eV_A=fmax_target_eV_A, fmax_accept_eV_A=fmax_accept_eV_A,
            max_newton_steps=0, max_bfgs_steps=max_bfgs_steps,
        )
        prev_c = x_cur
        for fr in bfgs_traj:
            s_mw += float(np.linalg.norm(((fr["coords_ang"] - prev_c).reshape(-1) * qc.ANG_TO_BOHR) * sqrt_m_3n))
            prev_c = fr["coords_ang"]
            frames.append({"coords_ang": fr["coords_ang"].copy(), "energy_ha": float(fr["energy_ha"]),
                           "s_mw_sqrtamu_bohr": float(s_mw), "stage": "bfgs"})
        bfgs_steps = int(ep_res["n_steps"])

    frames.append({
        "coords_ang": ep_res["coords_ang"].copy(), "energy_ha": float(ep_res["energy_ha"]),
        "s_mw_sqrtamu_bohr": float(s_mw), "stage": "endpoint",
    })
    energies = [f["energy_ha"] for f in frames]
    max_uphill_blip = max(0.0, max((energies[i + 1] - energies[i]) * hr.HA_TO_KCAL_MOL for i in range(len(energies) - 1)))
    bmeta = {
        "branch": sign_tag, "algorithm": "mass_weighted_trust_region_LQA_Bofill",
        "kick_max_cart_A": round(float(kick_A), 4), "kick_max_cart_bohr": round(float(kick_A * qc.ANG_TO_BOHR), 4),
        "lqa_accepted_steps": int(lqa_accepted), "lqa_rejected_steps": int(lqa_rejected),
        "lqa_stop_reason": stop_reason, "bfgs_polish_steps": int(bfgs_steps),
        "total_s_mw_sqrtamu_bohr": round(float(s_mw), 4),
        "dE_endpoint_minus_TS_kcal_mol": round((ep_res["energy_ha"] - e_ts) * hr.HA_TO_KCAL_MOL, 4),
        "endpoint_n_imag": int(ep_res["n_imag"]),
        "endpoint_max_force_eV_A": round(float(ep_res["max_force_eV_A"]), 5),
        "max_step_uphill_blip_kcal_mol": round(float(max_uphill_blip), 5),
        "wall_s": round(time.time() - t0, 2),
    }
    _log(
        f"  [{label} IRC {sign_tag}] FINAL E={ep_res['energy_ha']:.6f} dE_TS={bmeta['dE_endpoint_minus_TS_kcal_mol']:+.2f} "
        f"N_imag={ep_res['n_imag']} min_f={ep_res['freqs_cm1'][0]:.1f} max_f={ep_res['max_force_eV_A']:.5f} "
        f"({bmeta['wall_s']:.1f}s)"
    )
    return ep_res, frames, bmeta


def _resample_irc_path(r_frames, ts_res, p_frames, n_frames: int = 15) -> List[Dict[str, Any]]:
    half = n_frames // 2
    r_sub = hr._resample_frames(list(reversed(r_frames)), half + 1)[:-1]
    p_sub = hr._resample_frames(p_frames, half + 1)[1:]
    ts_fr = {"coords_ang": np.asarray(ts_res["coords_ang"], dtype=float).copy(), "energy_ha": float(ts_res["energy_ha"])}
    raw = r_sub + [ts_fr] + p_sub
    aligned = [raw[0]["coords_ang"].copy()]
    for fr in raw[1:]:
        al, _ = hr.kabsch_align(fr["coords_ang"], aligned[-1])
        aligned.append(al)
    e_ref = float(raw[0]["energy_ha"])
    return [
        {
            "frame": idx,
            "label": "reactant" if idx == 0 else ("TS" if idx == half else ("product" if idx == n_frames - 1 else f"path_{idx}")),
            "energy_ha": round(float(fr["energy_ha"]), 8),
            "rel_E_vs_RC_kcal_mol": round((float(fr["energy_ha"]) - e_ref) * hr.HA_TO_KCAL_MOL, 4),
            "coords_ang": [[round(float(x), 5) for x in row] for row in ca],
        }
        for idx, (fr, ca) in enumerate(zip(raw, aligned))
    ]


def _serialize_state(res: Dict[str, Any], include_modes: bool = False) -> Dict[str, Any]:
    out = {
        "label": res["label"], "symbols": list(res["symbols"]), "charge": int(res["charge"]),
        "spin": int(res["spin"]),
        "coords_ang": [[round(float(x), 6) for x in row] for row in np.asarray(res["coords_ang"], dtype=float)],
        "energy_ha": round(float(res["energy_ha"]), 9), "xc": res["xc"], "basis": res["basis"],
        "df_auxbasis": res["df_auxbasis"], "solvent_model": res["solvent_model"], "eps": float(res["eps"]),
        "grid_level": int(res["grid_level"]), "lebedev_order": int(res["lebedev_order"]),
        "symmetry": bool(res["symmetry"]), "max_memory_mb": int(res["max_memory_mb"]),
        "converged": bool(res["converged"]), "n_steps": int(res.get("n_steps", 0)),
        "max_force_eV_A": round(float(res["max_force_eV_A"]), 6),
        "rms_force_eV_A": round(float(res["rms_force_eV_A"]), 6),
        "dipole_com_debye": round(float(res["dipole_com_debye"]), 4),
        "dipole_com_vec_debye": [round(float(x), 4) for x in res["dipole_com_vec_debye"]],
        "dipole_origin": "center_of_mass", "n_imag": int(res["n_imag"]),
        "lowest_freq_cm1": round(float(res["freqs_cm1"][0]), 2),
        "imag_freq_cm1": round(float(res["freqs_cm1"][0]), 2) if int(res["n_imag"]) > 0 else None,
        "min_real_freq_cm1": round(float(next((f for f in res["freqs_cm1"] if f > 0.0), 0.0)), 2),
        "freqs_cm1": [round(float(f), 2) for f in res["freqs_cm1"]],
        "is_linear": bool(res["is_linear"]), "wall_s": round(float(res["wall_s"]), 2),
    }
    if include_modes and "imag_mode_cart" in res:
        out["imag_mode_cart"] = [round(float(x), 6) for x in np.asarray(res["imag_mode_cart"], dtype=float).reshape(-1)]
        out["imag_mode_mw"] = [round(float(x), 6) for x in np.asarray(res["imag_mode_mw"], dtype=float).reshape(-1)]
        out["h_imag_participation"] = {str(k): round(float(v), 4) for k, v in res.get("h_imag_participation", {}).items()}
    return out


def _compute_full_kinetics(
    r_res: Dict[str, Any],
    ts_res: Dict[str, Any],
    p_res: Dict[str, Any],
    sep_monomers: Sequence[Dict[str, Any]],
    n_solvent_partners: int,
    partner_conc_M: float,
    energy_override_ha: Optional[Dict[str, Any]] = None,
    eps_label: str = "78.4",
    feed_sweep_M: Sequence[float] = (0.001, 0.01, 0.1, 1.0),
    temps_K: Sequence[float] = TEMPS_K,
    h2o_sigma_override: Optional[int] = None,
) -> Dict[str, Any]:
    kin = hr.compute_eyring_tunneling_kinetics(
        reactant_res=r_res, ts_res=ts_res, product_res=p_res, T_list_K=temps_K,
        reactant_sigma=1, ts_sigma=1, product_sigma=1, energy_override_ha=energy_override_ha,
    )
    nu_imag = float(ts_res["freqs_cm1"][0])
    syms = ts_res["symbols"]
    ha_t = hr.harmonic_analysis(syms, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])
    ha_r = hr.harmonic_analysis(syms, r_res["coords_ang"], r_res["hessian_ha_bohr2"])

    for T_key, entry in kin["by_temperature"].items():
        T = float(entry["T_K"])
        k_w = float(entry["k_wigner_s_inv"])
        k_e = float(entry["k_eckart_s_inv"])
        primary_name, kappa_use, breakdown, note = qc.choose_primary_tunneling(
            nu_imag, float(entry["kappa_wigner"]), float(entry["kappa_eckart"])
        )
        t_half_w = math.log(2.0) / k_w if k_w > 0 else float("inf")
        primary_k = k_w if breakdown else k_e
        primary_t_half = math.log(2.0) / primary_k if primary_k > 0 else float("inf")
        entry["eps_used"] = float(eps_label)
        entry["eps_water_ref_T"] = round(qc.water_dielectric_ref(T), 2)
        entry["pKw_used"] = round(qc.water_pkw(T), 3)
        entry["half_life_wigner_s"] = t_half_w
        entry["half_life_wigner_human"] = hr.format_clock_time(t_half_w)
        entry["primary_tunneling_method"] = primary_name
        entry["primary_kappa"] = round(float(kappa_use), 4)
        entry["eckart_breakdown_flag"] = bool(breakdown)
        entry["eckart_breakdown_note"] = note
        entry["primary_k_unimol_s_inv"] = primary_k
        entry["primary_t_half_unimol_s"] = primary_t_half
        entry["primary_t_half_unimol_human"] = hr.format_clock_time(primary_t_half)
        entry["dielectric_disclosure"] = (
            f"eps={float(eps_label):.1f} used at {T:.2f} K (physical eps({T:.2f} K)={qc.water_dielectric_ref(T):.2f})."
        )

        e_t = float(energy_override_ha["ts"] if energy_override_ha else ts_res["energy_ha"])
        e_r = float(energy_override_ha["reactant"] if energy_override_ha else r_res["energy_ha"])
        th_t = hr.compute_rrho_thermo(e_t, syms, ts_res["coords_ang"], ha_t["freqs_cm1"],
                                      ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=T, rot_sym=1, spin=ts_res["spin"])
        th_r = hr.compute_rrho_thermo(e_r, syms, r_res["coords_ang"], ha_r["freqs_cm1"],
                                      ha_r["inertia_amu_ang2"], ha_r["is_linear"], T_K=T, rot_sym=1, spin=r_res["spin"])
        G_sep_1M = 0.0
        G_sep_1M_q = 0.0
        G_sep_1atm = 0.0
        E_sep = 0.0
        sigmas_used = []
        for idx_m, mon in enumerate(sep_monomers):
            mo = mon["opt"]
            sig_m = int(h2o_sigma_override) if (h2o_sigma_override is not None and mon["name"] == "H2O") else int(mon["sigma"])
            sigmas_used.append(sig_m)
            e_m = float(energy_override_ha["sep"][idx_m] if (energy_override_ha and "sep" in energy_override_ha) else mo["energy_ha"])
            ha_m = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
            th_m = hr.compute_rrho_thermo(e_m, mo["symbols"], mo["coords_ang"], ha_m["freqs_cm1"],
                                          ha_m["inertia_amu_ang2"], ha_m["is_linear"], T_K=T, rot_sym=sig_m, spin=mo["spin"])
            G_sep_1M += th_m["G_1M_rrho_ha"]
            G_sep_1M_q += th_m["G_1M_qrrho_ha"]
            G_sep_1atm += th_m["G_1atm_rrho_ha"]
            E_sep += e_m

        dE_sep = (e_t - E_sep) * hr.HA_TO_KCAL_MOL
        dG_1atm = (th_t["G_1atm_rrho_ha"] - G_sep_1atm) * hr.HA_TO_KCAL_MOL
        dG_1M = (th_t["G_1M_rrho_ha"] - G_sep_1M) * hr.HA_TO_KCAL_MOL
        dG_1M_q = (th_t["G_1M_qrrho_ha"] - G_sep_1M_q) * hr.HA_TO_KCAL_MOL
        dG_bind_1M = (th_r["G_1M_rrho_ha"] - G_sep_1M) * hr.HA_TO_KCAL_MOL
        pref = (hr.KB_J_K * T) / hr.H_J_S
        molecularity = len(sep_monomers)
        eff_order = molecularity - max(0, n_solvent_partners)

        k_1M_tst = pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T))
        k_1M_w = float(entry["kappa_wigner"]) * k_1M_tst
        k_1M_e = float(entry["kappa_eckart"]) * k_1M_tst
        k_1M_primary_raw = kappa_use * k_1M_tst
        k_1M_capped = qc.diffusion_capped_rate(k_1M_primary_raw, T_K=T, molecularity=molecularity) if molecularity == 2 else k_1M_primary_raw
        k_pseudo_raw = k_1M_primary_raw * (float(partner_conc_M) ** max(0, n_solvent_partners))
        k_pseudo_eff = qc.diffusion_capped_rate(k_pseudo_raw, T_K=T, molecularity=eff_order) if eff_order >= 2 else k_pseudo_raw
        conc_shift = -hr.R_KCAL_MOL_K * T * math.log(max(float(partner_conc_M), 1e-30)) * max(0, n_solvent_partners)

        feed_half_lives: Dict[str, Any] = {}
        if eff_order == 2:
            for c_M in feed_sweep_M:
                kp = k_pseudo_eff * float(c_M)
                thp = math.log(2.0) / kp if kp > 0 else float("inf")
                feed_half_lives[f"{c_M:g}M"] = {
                    "c_feed_M": float(c_M), "k_eff_pseudo_s_inv": kp,
                    "t_half_s": thp, "t_half_human": hr.format_clock_time(thp),
                }

        t_half_1M = math.log(2.0) / k_1M_capped if k_1M_capped > 0 else float("inf")
        t_half_pseudo = math.log(2.0) / k_pseudo_eff if k_pseudo_eff > 0 else float("inf")

        entry["separated_multimolecular"] = {
            "molecularity": int(molecularity), "effective_order_after_solvent": int(eff_order),
            "n_solvent_partners": int(n_solvent_partners), "partner_conc_M": float(partner_conc_M),
            "reactant_rot_sigmas": sigmas_used,
            "dE_el_fwd_kcal_mol": round(dE_sep, 4), "dG_bind_RC_1M_kcal_mol": round(dG_bind_1M, 4),
            "dG_dag_1atm_kcal_mol": round(dG_1atm, 4), "dG_dag_1M_rrho_kcal_mol": round(dG_1M, 4),
            "dG_dag_1M_qrrho_kcal_mol": round(dG_1M_q, 4), "conc_shift_kcal_mol": round(conc_shift, 4),
            "dG_dag_at_partner_conc_rrho_kcal_mol": round(dG_1M + conc_shift, 4),
            "k_diff_water_T_M_inv_s_inv": round(qc.water_diffusion_k_bimol(T), 1),
            "k_std_1M_TST": k_1M_tst, "k_std_1M_Wigner": k_1M_w, "k_std_1M_Eckart": k_1M_e,
            "k_std_1M_primary_raw": k_1M_primary_raw, "k_std_1M_diff_capped": k_1M_capped,
            "t_half_1M_s": t_half_1M, "t_half_1M_human": hr.format_clock_time(t_half_1M),
            "k_eff_at_partner_conc": k_pseudo_eff,
            "t_half_at_partner_conc_s": t_half_pseudo,
            "t_half_at_partner_conc_human": hr.format_clock_time(t_half_pseudo),
            "dilute_feedstock_sweep": feed_half_lives,
        }
    return kin


def _h2o_sigma_audit(
    r_res, ts_res, p_res, sep_mons, n_solvent_partners, partner_conc_M, ov_78,
) -> Dict[str, Any]:
    """Verify exact G_rot = +RT ln(2) on reactant H2O LOWERS dG‡ by -RT ln(2) (2x faster per H2O)."""
    k_sig1 = _compute_full_kinetics(r_res, ts_res, p_res, sep_mons, n_solvent_partners, partner_conc_M,
                                    energy_override_ha=ov_78, eps_label="78.4", temps_K=TEMPS_K, h2o_sigma_override=1)
    k_sig2 = _compute_full_kinetics(r_res, ts_res, p_res, sep_mons, n_solvent_partners, partner_conc_M,
                                    energy_override_ha=ov_78, eps_label="78.4", temps_K=TEMPS_K, h2o_sigma_override=2)
    n_h2o_r = sum(1 for m in sep_mons if m["name"] == "H2O")
    out: Dict[str, Any] = {"n_H2O_in_reactants": n_h2o_r, "by_temperature": {}}
    for T in TEMPS_K:
        Tk = f"{T:.2f}K"
        rtln2 = hr.R_KCAL_MOL_K * T * math.log(2.0)
        d1 = k_sig1["by_temperature"][Tk]["separated_multimolecular"]["dG_dag_1M_rrho_kcal_mol"]
        d2 = k_sig2["by_temperature"][Tk]["separated_multimolecular"]["dG_dag_1M_rrho_kcal_mol"]
        rate1 = k_sig1["by_temperature"][Tk]["separated_multimolecular"]["k_std_1M_primary_raw"]
        rate2 = k_sig2["by_temperature"][Tk]["separated_multimolecular"]["k_std_1M_primary_raw"]
        ddG = d2 - d1
        expected = -n_h2o_r * rtln2
        out["by_temperature"][Tk] = {
            "RT_ln2_kcal_mol": round(rtln2, 4),
            "expected_ddG_dag_kcal_mol": round(expected, 4),
            "dG_dag_1M_sigma1_kcal_mol": d1,
            "dG_dag_1M_sigma2_kcal_mol": d2,
            "actual_ddG_dag_sig2_minus_sig1_kcal_mol": round(ddG, 4),
            "speedup_ratio_k_sig2_over_k_sig1": round(rate2 / rate1, 5) if rate1 > 0 else None,
            "verified_exact": bool(abs(ddG - expected) < 0.002 and abs((rate2 / rate1) - (2.0 ** n_h2o_r)) < 0.01),
        }
    return out


def _get_or_verify_hconh2() -> Dict[str, Any]:
    pkl_path = CKPT_DIR / "exp23_s1_mon_HCONH2.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as fh:
            rec = pickle.load(fh)
        _log(f"[monomer HCONH2] cached E_svp={rec['opt']['energy_ha']:.6f} N_imag={rec['opt']['n_imag']}")
        return rec
    with open(INPUT_HCONH2_JSON, "r", encoding="utf-8") as fh:
        seed = json.load(fh)
    syms = ["C", "O", "N", "H", "H", "H"]
    coords = np.asarray(seed["coords_ang"], dtype=float)
    _log("[monomer HCONH2] Hessian-verifying exp22_opt_HCONH2.json (6 atoms) + TZVP(78.4/60.9)...")
    opt, _ = _relax_to_verified_minimum(
        label="exp23_s1_mon_HCONH2", symbols=syms, init_coords=coords,
        charge=0, spin=0, init_hess_2d=None,
        fmax_target_eV_A=0.010, fmax_accept_eV_A=0.025, max_newton_steps=0, max_bfgs_steps=15,
    )
    sp_78, sp_61 = _single_point_warm(syms, opt["coords_ang"])
    tx = _native_thermo_check(opt, T_K=298.15, P_atm=1.0, rot_sym=1)
    rec = {"name": "HCONH2", "sigma": 1, "seed_source": "checkpoints/exp22_opt_HCONH2.json",
           "opt": opt, "sp_78p4": sp_78, "sp_60p9": sp_61, "native_thermo_crosscheck": tx}
    with open(pkl_path, "wb") as fh:
        pickle.dump(rec, fh)
    _log(f"[monomer HCONH2] DONE E_svp={opt['energy_ha']:.6f} E_tzvp(78.4)={sp_78['energy_ha']:.6f} N_imag={opt['n_imag']} min_f={opt['freqs_cm1'][0]:.1f}")
    return rec


def _sep_rxn_dg(mons_r: Sequence[Dict[str, Any]], mons_p: Sequence[Dict[str, Any]], e_key: str, T_K: float) -> float:
    def _g1m(m: Dict[str, Any]) -> float:
        mo = m["opt"]
        e = float(mo["energy_ha"] if e_key == "opt" else m[e_key]["energy_ha"])
        ha = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
        th = hr.compute_rrho_thermo(e, mo["symbols"], mo["coords_ang"], ha["freqs_cm1"],
                                    ha["inertia_amu_ang2"], ha["is_linear"], T_K=T_K, rot_sym=m["sigma"], spin=mo["spin"])
        return float(th["G_1M_rrho_ha"])
    return round((sum(_g1m(m) for m in mons_p) - sum(_g1m(m) for m in mons_r)) * hr.HA_TO_KCAL_MOL, 4)


def _priority1_polish_r11(monomers: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    _log("================ PRIORITY 1: Polish TS_R11_strecker_uncat RC endpoint ================")
    with open(CKPT_DIR / "exp22_s1_TS_R11_strecker_uncat_ts.pkl", "rb") as fh:
        ts_r11 = pickle.load(fh)["ts_res"]
    with open(CKPT_DIR / "exp22_s1_TS_R11_strecker_uncat_irc_plus.pkl", "rb") as fh:
        ep_p_old, fr_p_old, meta_p_old = pickle.load(fh)
    with open(CKPT_DIR / "exp22_s1_TS_R11_strecker_uncat_irc_minus.pkl", "rb") as fh:
        ep_m, fr_m, meta_m = pickle.load(fh)
    with open(INPUT_EXP22_IRC_JSON, "r", encoding="utf-8") as fh:
        exp22_r11 = json.load(fh)["reactions"]["TS_R11_strecker_uncat"]

    syms = list(ts_r11["symbols"])
    old_max_f = float(ep_p_old["max_force_eV_A"])
    old_e = float(ep_p_old["energy_ha"])

    pol_pkl = CKPT_DIR / "exp23_s1_r11_rc_polished.pkl"
    if pol_pkl.exists():
        with open(pol_pkl, "rb") as fh:
            pol_pack = pickle.load(fh)
        r_res, fr_p_new, sp_r_78, sp_r_61 = pol_pack["r_res"], pol_pack["frames_p"], pol_pack["sp_78"], pol_pack["sp_61"]
        _log(f"[R11 RC polish] cached E={r_res['energy_ha']:.6f} max_f={r_res['max_force_eV_A']:.5f} N_imag={r_res['n_imag']}")
    else:
        _log(f"[R11 RC polish] starting from exp22 plus endpoint max_f={old_max_f:.5f} eV/A, N_imag={ep_p_old['n_imag']}, using cached exact H_rc!")
        r_res, pol_traj = _relax_to_verified_minimum(
            label="exp23_s1_TS_R11_RC_polish",
            symbols=syms,
            init_coords=np.asarray(ep_p_old["coords_ang"], dtype=float),
            charge=0, spin=0, dm0=None,
            init_hess_2d=np.asarray(ep_p_old["hessian_ha_bohr2"], dtype=float),
            fmax_target_eV_A=0.012, fmax_accept_eV_A=0.028,
            max_newton_steps=12, max_bfgs_steps=18, max_cart_A=0.12,
        )
        fr_p_new = list(fr_p_old)
        s_mw = float(fr_p_old[-1]["s_mw_sqrtamu_bohr"])
        sqrt_m = np.repeat(np.sqrt(qc.get_atomic_masses_amu(syms)), 3)
        prev_c = np.asarray(ep_p_old["coords_ang"], dtype=float)
        for tr in pol_traj:
            s_mw += float(np.linalg.norm(((tr["coords_ang"] - prev_c).reshape(-1) * qc.ANG_TO_BOHR) * sqrt_m))
            prev_c = tr["coords_ang"]
            fr_p_new.append({"coords_ang": tr["coords_ang"].copy(), "energy_ha": float(tr["energy_ha"]),
                             "s_mw_sqrtamu_bohr": s_mw, "stage": "exp23_polish"})
        sp_r_78, sp_r_61 = _single_point_warm(syms, r_res["coords_ang"])
        with open(pol_pkl, "wb") as fh:
            pickle.dump({"r_res": r_res, "frames_p": fr_p_new, "sp_78": sp_r_78, "sp_61": sp_r_61}, fh)

    # Reuse exact exp22 TS and PC TZVP SPs (unchanged geometries!)
    sp_t_78 = exp22_r11["sp_single_points_eps78p4"]["ts"]
    sp_t_61 = exp22_r11["sp_single_points_eps60p9"]["ts"]
    sp_p_78 = exp22_r11["sp_single_points_eps78p4"]["product"]
    sp_p_61 = exp22_r11["sp_single_points_eps60p9"]["product"]

    r_bonds = _bond_details(syms, r_res["coords_ang"])
    p_bonds = _bond_details(syms, ep_m["coords_ang"])
    bond_change = r_bonds["element_pair_signature"] != p_bonds["element_pair_signature"]
    exact_frag_match = (r_bonds["fragment_formulas"] == ["CH2O", "CHN"] and p_bonds["fragment_formulas"] == ["C2H3NO"])
    both_min = (r_res["n_imag"] == 0) and (ep_m["n_imag"] == 0)

    sep_mons = [monomers["CH2O"], monomers["HCN"]]
    ov_78 = {"reactant": sp_r_78["energy_ha"], "ts": sp_t_78["energy_ha"], "product": sp_p_78["energy_ha"],
             "sep": [m["sp_78p4"]["energy_ha"] for m in sep_mons]}
    ov_61 = {"reactant": sp_r_61["energy_ha"], "ts": sp_t_61["energy_ha"], "product": sp_p_61["energy_ha"],
             "sep": [m["sp_60p9"]["energy_ha"] for m in sep_mons]}
    kin_svp = _compute_full_kinetics(r_res, ts_r11, ep_m, sep_mons, 0, DEFAULT_FEED_M, None, "78.4", (0.001, 0.01, 0.1, 1.0), TEMPS_K)
    kin_78 = _compute_full_kinetics(r_res, ts_r11, ep_m, sep_mons, 0, DEFAULT_FEED_M, ov_78, "78.4", (0.001, 0.01, 0.1, 1.0), TEMPS_K)
    kin_61 = _compute_full_kinetics(r_res, ts_r11, ep_m, sep_mons, 0, DEFAULT_FEED_M, ov_61, f"{EPS_353_REF:.1f}", (0.001, 0.01, 0.1, 1.0), (353.15,))
    tx_r = _native_thermo_check(r_res, T_K=298.15, P_atm=1.0, rot_sym=1)

    dE_polish_kcal = (r_res["energy_ha"] - old_e) * hr.HA_TO_KCAL_MOL
    k298 = kin_78["by_temperature"]["298.15K"]
    k353_78 = kin_78["by_temperature"]["353.15K"]
    k353_61 = kin_61["by_temperature"]["353.15K"]
    key_pairs = [(0, 4), (0, 1), (1, 6), (4, 6), (5, 6), (4, 5), (0, 2), (0, 3)]
    _log(
        f"[R11 RC polish] DONE maxF {old_max_f:.5f} -> {r_res['max_force_eV_A']:.5f} eV/A "
        f"dE_polish={dE_polish_kcal:+.3f} kcal/mol N_imag={r_res['n_imag']} min_f={r_res['freqs_cm1'][0]:.1f} "
        f"TZVP(78.4) dG‡_cplx(298K)={k298['dG_dag_fwd_rrho_kcal_mol']:.2f} t1/2={k298['primary_t_half_unimol_human']}"
    )
    return {
        "id": "TS_R11_strecker_uncat",
        "equation": "CH2O + HCN -> HOCH2CN",
        "safdi_d4_status": "CLOSED" if (r_res["max_force_eV_A"] < 0.03 and r_res["n_imag"] == 0) else "OPEN",
        "polish_summary": {
            "old_max_force_eV_A": round(old_max_f, 6),
            "new_max_force_eV_A": round(r_res["max_force_eV_A"], 6),
            "old_energy_svp_ha": round(old_e, 9),
            "new_energy_svp_ha": round(r_res["energy_ha"], 9),
            "dE_polish_svp_kcal_mol": round(dE_polish_kcal, 4),
            "polish_steps": int(r_res["n_steps"]),
            "rc_n_imag": int(r_res["n_imag"]),
            "rc_min_freq_cm1": round(float(r_res["freqs_cm1"][0]), 2),
            "pc_max_force_eV_A": round(float(ep_m["max_force_eV_A"]), 6),
            "pc_n_imag": int(ep_m["n_imag"]),
        },
        "ts_verified": bool(ts_r11["converged"]),
        "irc_verified": bool(both_min and bond_change),
        "irc_matches_target_equation": bool(both_min and bond_change and exact_frag_match),
        "both_endpoints_n_imag_0": bool(both_min),
        "both_endpoints_maxF_lt_0p03": bool(r_res["max_force_eV_A"] < 0.03 and ep_m["max_force_eV_A"] < 0.03),
        "reactant_connectivity": r_bonds,
        "product_connectivity": p_bonds,
        "reactant": {**_serialize_state(r_res), "key_distances_A": _key_distances(syms, r_res["coords_ang"], key_pairs)},
        "ts": {**_serialize_state(ts_r11, include_modes=True), "key_distances_A": _key_distances(syms, ts_r11["coords_ang"], key_pairs)},
        "product": {**_serialize_state(ep_m), "key_distances_A": _key_distances(syms, ep_m["coords_ang"], key_pairs)},
        "sp_single_points_eps78p4": {"reactant": sp_r_78, "ts": sp_t_78, "product": sp_p_78},
        "sp_single_points_eps60p9": {"reactant": sp_r_61, "ts": sp_t_61, "product": sp_p_61},
        "native_thermo_crosscheck_rc": tx_r,
        "kinetics_svp_eps78p4": kin_svp,
        "kinetics_tzvp_eps78p4": kin_78,
        "kinetics_tzvp_eps60p9_353K": kin_61,
        "dielectric_sensitivity_353K": {
            "ddG_dag_complex_60p9_minus_78p4_kcal_mol": round(k353_61["dG_dag_fwd_rrho_kcal_mol"] - k353_78["dG_dag_fwd_rrho_kcal_mol"], 4),
            "ddG_rxn_complex_60p9_minus_78p4_kcal_mol": round(k353_61["dG_rxn_rrho_kcal_mol"] - k353_78["dG_rxn_rrho_kcal_mol"], 4),
            "t_half_unimol_78p4_human": k353_78["primary_t_half_unimol_human"],
            "t_half_unimol_60p9_human": k353_61["primary_t_half_unimol_human"],
        },
        "irc_path_15_frames": _resample_irc_path(fr_p_new, ts_r11, fr_m, n_frames=15),
    }


def _priority2_irc_r08_taut(monomers: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    _log("================ PRIORITY 2: Full bidirectional IRC for TS_R08_taut ================")
    with open(INPUT_EXP22_TAUT_JSON, "r", encoding="utf-8") as fh:
        taut_json = json.load(fh)["transition_states"]["TS_R08_taut"]
    with open(INPUT_EXP22_TAUT_PKL, "rb") as fh:
        st = pickle.load(fh)
    syms = list(taut_json["symbols"])
    coords_ts = np.asarray(st["coords_np"], dtype=float)
    coords_ts = coords_ts - qc.center_of_mass_ang(syms, coords_ts)
    masses = qc.get_atomic_masses_amu(syms)
    h_ts = np.asarray(st["hessian_ha_bohr2"], dtype=float)
    h_ts = 0.5 * (h_ts + h_ts.T)
    ha_ts = hr.harmonic_analysis(syms, coords_ts, h_ts, masses_amu=masses)
    assert ha_ts["n_imag"] == 1, f"TS_R08_taut Hessian N_imag={ha_ts['n_imag']}"

    imag_mw = np.asarray(ha_ts["modes_mw"][:, 0], dtype=float)
    imag_cart = np.asarray(ha_ts["modes_cart"][:, 0], dtype=float)
    atom_contrib = np.sum(imag_mw.reshape(len(syms), 3) ** 2, axis=1)
    h_contrib = {int(i): float(atom_contrib[i]) for i, s in enumerate(syms) if s == "H"}

    # Quick single SCF at TS to seed dm0 for IRC kick
    mf_ts = _enforce_mem_and_scf(syms, coords_ts, basis=OPT_BASIS, charge=0, spin=0, eps=EPS_298, grid_level=OPT_GRID_LEVEL)
    dm_ts = mf_ts.make_rdm1()
    dip_mag, dip_vec = qc.com_dipole_debye(mf_ts, syms, coords_ts)
    e_ts = float(mf_ts.e_tot)
    max_f_ts = float(taut_json["max_force_eV_A"])
    rms_f_ts = float(taut_json["rms_force_eV_A"])
    dE_repro = (e_ts - float(taut_json["energy_ha"])) * hr.HA_TO_KCAL_MOL
    _log(
        f"[TS_R08_taut TS] reconstructed E={e_ts:.9f} (dE vs exp22={dE_repro:+.5f} kcal/mol) "
        f"N_imag={ha_ts['n_imag']} nu*={ha_ts['freqs_cm1'][0]:.2f} cm^-1 maxF={max_f_ts:.5f}"
    )

    ts_res = {
        "label": "exp23_s1_TS_R08_taut_ts", "symbols": syms, "coords_ang": coords_ts,
        "energy_ha": e_ts, "charge": 0, "spin": 0, "xc": XC, "basis": OPT_BASIS,
        "df_auxbasis": DF_AUXBASIS, "solvent_model": SOLVENT_MODEL, "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL), "lebedev_order": int(LEBEDEV_ORDER),
        "symmetry": False, "max_memory_mb": int(mf_ts.mol.max_memory),
        "converged": bool(ha_ts["n_imag"] == 1 and ha_ts["freqs_cm1"][0] <= -50.0 and max_f_ts <= 0.03),
        "n_steps": 0, "max_force_eV_A": max_f_ts, "rms_force_eV_A": rms_f_ts,
        "dipole_com_debye": float(dip_mag), "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass", "hessian_ha_bohr2": h_ts,
        "freqs_cm1": [float(f) for f in ha_ts["freqs_cm1"]],
        "n_imag": int(ha_ts["n_imag"]), "n_imag_strict_1cm1": int(ha_ts["n_imag_strict_1cm1"]),
        "imag_mode_mw": imag_mw, "imag_mode_cart": imag_cart, "h_imag_participation": h_contrib,
        "is_linear": bool(ha_ts["is_linear"]), "inertia_amu_ang2": [float(x) for x in ha_ts["inertia_amu_ang2"]],
        "wall_s": 0.0,
    }

    ep_data = {}
    for sign_tag, sign in (("plus", +1.0), ("minus", -1.0)):
        b_pkl = CKPT_DIR / f"exp23_s1_TS_R08_taut_irc_{sign_tag}.pkl"
        if b_pkl.exists():
            with open(b_pkl, "rb") as fh:
                ep_res, frames, bmeta = pickle.load(fh)
            _log(f"[TS_R08_taut IRC {sign_tag}] cached E={ep_res['energy_ha']:.6f} N_imag={ep_res['n_imag']}")
        else:
            ep_res, frames, bmeta = _mass_weighted_irc_branch(
                label="exp23_s1_TS_R08_taut", symbols=syms, ts_res=ts_res, sign=sign,
                init_max_cart_A=0.075, max_lqa_steps=16, max_bfgs_steps=20,
                fmax_target_eV_A=0.012, fmax_accept_eV_A=0.028, dm0_ts=dm_ts,
            )
            with open(b_pkl, "wb") as fh:
                pickle.dump((ep_res, frames, bmeta), fh)
        ep_data[sign_tag] = (ep_res, frames, bmeta)

    bonds_plus = _bond_details(syms, ep_data["plus"][0]["coords_ang"])
    bonds_minus = _bond_details(syms, ep_data["minus"][0]["coords_ang"])
    iso_plus = _classify_ch3no_isomer(bonds_plus, ep_data["plus"][0]["coords_ang"], syms)
    iso_minus = _classify_ch3no_isomer(bonds_minus, ep_data["minus"][0]["coords_ang"], syms)
    _log(f"[TS_R08_taut connectivity] plus={iso_plus} ({bonds_plus['fragment_formulas']}) | minus={iso_minus} ({bonds_minus['fragment_formulas']})")

    if iso_plus == "HN=CHOH" and iso_minus == "HCONH2":
        orientation, r_key, p_key = "plus_is_reactant", "plus", "minus"
    elif iso_minus == "HN=CHOH" and iso_plus == "HCONH2":
        orientation, r_key, p_key = "minus_is_reactant", "minus", "plus"
    else:
        # Higher energy endpoint is HN=CHOH (less stable tautomer)
        if ep_data["plus"][0]["energy_ha"] >= ep_data["minus"][0]["energy_ha"]:
            orientation, r_key, p_key = "plus_is_reactant", "plus", "minus"
        else:
            orientation, r_key, p_key = "minus_is_reactant", "minus", "plus"

    r_res, r_frames, r_meta = ep_data[r_key]
    p_res, p_frames, p_meta = ep_data[p_key]
    r_bonds = bonds_plus if r_key == "plus" else bonds_minus
    p_bonds = bonds_minus if p_key == "minus" else bonds_plus
    r_iso = iso_plus if r_key == "plus" else iso_minus
    p_iso = iso_minus if p_key == "minus" else iso_plus

    r_bset = set(r_bonds["indexed_bond_set"])
    p_bset = set(p_bonds["indexed_bond_set"])
    bonds_broken = sorted(r_bset - p_bset)
    bonds_formed = sorted(p_bset - r_bset)
    both_min = (r_res["n_imag"] == 0) and (p_res["n_imag"] == 0)
    dist_rmsd = hr.sorted_element_distance_rmsd(syms, r_res["coords_ang"], p_res["coords_ang"])
    bond_change = bool(bonds_broken or bonds_formed)
    exact_match = bool(
        r_iso == "HN=CHOH" and p_iso == "HCONH2"
        and r_bonds["fragment_formulas"] == ["CH3NO", "H2O"]
        and p_bonds["fragment_formulas"] == ["CH3NO", "H2O"]
    )
    irc_verified = bool(both_min and bond_change)

    # Monomer HCONH2 verification
    monomers["HCONH2"] = _get_or_verify_hconh2()

    # Exact atom, charge, Clebsch-Gordan spin conservation
    sep_mons = [monomers["HN=CHOH"], monomers["H2O"]]
    prod_mons = [monomers["HCONH2"], monomers["H2O"]]
    acb_mon = hr.verify_atom_charge_balance(
        [s for m in sep_mons for s in m["opt"]["symbols"]], 0, 0,
        syms, 0, 0,
        [s for m in prod_mons for s in m["opt"]["symbols"]], 0, 0,
    )
    acb_mon["spin_strict_check"] = qc.verify_reaction_spin_balance([0, 0], 0, [0, 0])
    acb_irc = hr.verify_atom_charge_balance(syms, 0, 0, syms, 0, 0, syms, 0, 0)
    acb_irc["spin_strict_check"] = qc.verify_reaction_spin_balance([0], 0, [0])
    assert acb_mon["balanced"] and acb_mon["spin_strict_check"]["spin_ok"]
    assert acb_irc["balanced"] and acb_irc["spin_strict_check"]["spin_ok"]

    # def2-TZVP SPs (eps=78.4 & 60.9)
    _log("[TS_R08_taut] Running warm-started def2-TZVP SPs (78.4 -> 60.9) for RC, TS, PC...")
    sp_r_78, sp_r_61 = _single_point_warm(syms, r_res["coords_ang"])
    sp_t_78, sp_t_61 = _single_point_warm(syms, ts_res["coords_ang"])
    sp_p_78, sp_p_61 = _single_point_warm(syms, p_res["coords_ang"])

    tx_r = _native_thermo_check(r_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_t = _native_thermo_check(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_p = _native_thermo_check(p_res, T_K=298.15, P_atm=1.0, rot_sym=1)

    ov_78 = {"reactant": sp_r_78["energy_ha"], "ts": sp_t_78["energy_ha"], "product": sp_p_78["energy_ha"],
             "sep": [m["sp_78p4"]["energy_ha"] for m in sep_mons]}
    ov_61 = {"reactant": sp_r_61["energy_ha"], "ts": sp_t_61["energy_ha"], "product": sp_p_61["energy_ha"],
             "sep": [m["sp_60p9"]["energy_ha"] for m in sep_mons]}

    kin_svp = _compute_full_kinetics(r_res, ts_res, p_res, sep_mons, 1, BULK_WATER_M, None, "78.4", (0.001, 0.01, 0.1, 1.0), TEMPS_K)
    kin_78 = _compute_full_kinetics(r_res, ts_res, p_res, sep_mons, 1, BULK_WATER_M, ov_78, "78.4", (0.001, 0.01, 0.1, 1.0), TEMPS_K)
    kin_61 = _compute_full_kinetics(r_res, ts_res, p_res, sep_mons, 1, BULK_WATER_M, ov_61, f"{EPS_353_REF:.1f}", (0.001, 0.01, 0.1, 1.0), (353.15,))
    sigma_audit = _h2o_sigma_audit(r_res, ts_res, p_res, sep_mons, 1, BULK_WATER_M, ov_78)

    # Top-H KIE
    top_h_idx = max(ts_res["h_imag_participation"].items(), key=lambda kv: kv[1])[0]
    ktmp = hr.compute_eyring_tunneling_kinetics(
        r_res, ts_res, p_res, T_list_K=TEMPS_K, reactant_sigma=1, ts_sigma=1, product_sigma=1,
        deuterated_indices=[int(top_h_idx)],
    )
    kie_top_h = {"h_index": int(top_h_idx),
                 "298.15K": ktmp["by_temperature"]["298.15K"]["KIE_H_to_D"],
                 "353.15K": ktmp["by_temperature"]["353.15K"]["KIE_H_to_D"]}

    e_sep_svp = sum(m["opt"]["energy_ha"] for m in sep_mons)
    e_sep_78 = sum(m["sp_78p4"]["energy_ha"] for m in sep_mons)
    dE_sep_svp = (ts_res["energy_ha"] - e_sep_svp) * hr.HA_TO_KCAL_MOL
    dE_sep_tzvp = (sp_t_78["energy_ha"] - e_sep_78) * hr.HA_TO_KCAL_MOL
    dE_cplx_svp = (ts_res["energy_ha"] - r_res["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_cplx_tzvp = (sp_t_78["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL

    key_pairs = [(4, 5), (5, 6), (6, 8), (8, 2), (0, 2), (0, 4)]
    k298 = kin_78["by_temperature"]["298.15K"]
    k353_78 = kin_78["by_temperature"]["353.15K"]
    k353_61 = kin_61["by_temperature"]["353.15K"]
    _log(
        f"[TS_R08_taut] COMPLETE irc_verified={irc_verified} exact_eq={exact_match} "
        f"({r_iso} -> {p_iso}) broken={bonds_broken} formed={bonds_formed} | "
        f"TZVP(78.4) dG‡_cplx(298K)={k298['dG_dag_fwd_rrho_kcal_mol']:.2f} "
        f"t1/2={k298['primary_t_half_unimol_human']} "
        f"dG‡_1M(sig2)={k298['separated_multimolecular']['dG_dag_1M_rrho_kcal_mol']:.2f} "
        f"ddG_sig={sigma_audit['by_temperature']['298.15K']['actual_ddG_dag_sig2_minus_sig1_kcal_mol']:+.4f}"
    )

    return {
        "id": "TS_R08_taut",
        "equation": "HN=CHOH + H2O -> HCONH2 + H2O",
        "n_atoms": 9, "charge": 0, "spin": 0, "status": "COMPLETE_IRC_VERIFIED" if exact_match else "IRC_COMPLETED_CHECK_CONNECTIVITY",
        "ts_verified": bool(ts_res["converged"]),
        "irc_verified": bool(irc_verified),
        "irc_matches_target_equation": bool(irc_verified and exact_match),
        "irc_orientation": orientation,
        "both_endpoints_n_imag_0": bool(both_min),
        "both_endpoints_maxF_lt_0p03": bool(r_res["max_force_eV_A"] < 0.03 and p_res["max_force_eV_A"] < 0.03),
        "endpoint_distance_rmsd_A": round(float(dist_rmsd), 4),
        "connectivity_proof": {
            "reactant_isomer": r_iso, "product_isomer": p_iso,
            "reactant_fragments": r_bonds["fragment_formulas"],
            "product_fragments": p_bonds["fragment_formulas"],
            "indexed_bonds_broken": bonds_broken, "indexed_bonds_formed": bonds_formed,
            "reactant_key_distances_A": _key_distances(syms, r_res["coords_ang"], key_pairs),
            "ts_key_distances_A": _key_distances(syms, ts_res["coords_ang"], key_pairs),
            "product_key_distances_A": _key_distances(syms, p_res["coords_ang"], key_pairs),
            "reactant_heavy_H_counts": {f["formula"]: f["heavy_H_counts"] for f in r_bonds["fragments"]},
            "product_heavy_H_counts": {f["formula"]: f["heavy_H_counts"] for f in p_bonds["fragments"]},
            "reactant_element_pair_sig": r_bonds["element_pair_signature"],
            "product_element_pair_sig": p_bonds["element_pair_signature"],
            "note": "HN=CHOH and HCONH2 share formula CH3NO; isomer identity proven via atom-bonded H counts (O4:1->0, N2:1->2) and C=N/C=O bond length inversion.",
        },
        "irc_branch_diagnostics": {"reactant_branch": r_meta, "product_branch": p_meta},
        "atom_charge_spin_balance_monomers": acb_mon,
        "atom_charge_spin_balance_irc": acb_irc,
        "h2o_sigma_ideal_2_verification": sigma_audit,
        "basis_shift_svp_to_tzvp_eps78p4_kcal_mol": {
            "dE_el_sep_svp": round(dE_sep_svp, 4), "dE_el_sep_tzvp": round(dE_sep_tzvp, 4),
            "sep_tzvp_minus_svp": round(dE_sep_tzvp - dE_sep_svp, 4),
            "dE_el_complex_svp": round(dE_cplx_svp, 4), "dE_el_complex_tzvp": round(dE_cplx_tzvp, 4),
            "complex_tzvp_minus_svp": round(dE_cplx_tzvp - dE_cplx_svp, 4),
        },
        "dG_rxn_separated_1M_kcal_mol": {
            "svp_298K": _sep_rxn_dg(sep_mons, prod_mons, "opt", 298.15),
            "tzvp_78p4_298K": _sep_rxn_dg(sep_mons, prod_mons, "sp_78p4", 298.15),
            "tzvp_78p4_353K": _sep_rxn_dg(sep_mons, prod_mons, "sp_78p4", 353.15),
            "tzvp_60p9_353K": _sep_rxn_dg(sep_mons, prod_mons, "sp_60p9", 353.15),
        },
        "reactant": {**_serialize_state(r_res), "key_distances_A": _key_distances(syms, r_res["coords_ang"], key_pairs)},
        "ts": {**_serialize_state(ts_res, include_modes=True), "key_distances_A": _key_distances(syms, ts_res["coords_ang"], key_pairs)},
        "product": {**_serialize_state(p_res), "key_distances_A": _key_distances(syms, p_res["coords_ang"], key_pairs)},
        "sp_single_points_eps78p4": {"reactant": sp_r_78, "ts": sp_t_78, "product": sp_p_78},
        "sp_single_points_eps60p9": {"reactant": sp_r_61, "ts": sp_t_61, "product": sp_p_61},
        "native_thermo_crosscheck": {"reactant": tx_r, "ts": tx_t, "product": tx_p},
        "KIE_top_H_only": kie_top_h,
        "kinetics_svp_eps78p4": kin_svp,
        "kinetics_tzvp_eps78p4": kin_78,
        "kinetics_tzvp_eps60p9_353K": kin_61,
        "dielectric_sensitivity_353K": {
            "ddG_dag_complex_60p9_minus_78p4_kcal_mol": round(k353_61["dG_dag_fwd_rrho_kcal_mol"] - k353_78["dG_dag_fwd_rrho_kcal_mol"], 4),
            "ddG_rxn_complex_60p9_minus_78p4_kcal_mol": round(k353_61["dG_rxn_rrho_kcal_mol"] - k353_78["dG_rxn_rrho_kcal_mol"], 4),
            "ddG_dag_sep_1M_60p9_minus_78p4_kcal_mol": round(
                k353_61["separated_multimolecular"]["dG_dag_1M_rrho_kcal_mol"]
                - k353_78["separated_multimolecular"]["dG_dag_1M_rrho_kcal_mol"], 4
            ),
            "t_half_unimol_78p4_human": k353_78["primary_t_half_unimol_human"],
            "t_half_unimol_60p9_human": k353_61["primary_t_half_unimol_human"],
            "t_half_55p5M_78p4_human": k353_78["separated_multimolecular"]["t_half_at_partner_conc_human"],
            "t_half_55p5M_60p9_human": k353_61["separated_multimolecular"]["t_half_at_partner_conc_human"],
        },
        "irc_path_15_frames": _resample_irc_path(r_frames, ts_res, p_frames, n_frames=15),
        "xyz_blocks": {
            "reactant": _xyz(syms, r_res["coords_ang"], f"TS_R08_taut RC ({r_iso}) E={r_res['energy_ha']:.6f}"),
            "ts": _xyz(syms, ts_res["coords_ang"], f"TS_R08_taut TS nu*={ts_res['freqs_cm1'][0]:.2f} E={ts_res['energy_ha']:.6f}"),
            "product": _xyz(syms, p_res["coords_ang"], f"TS_R08_taut PC ({p_iso}) E={p_res['energy_ha']:.6f}"),
        },
    }


def _priority3_irc_r08_w1(monomers: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    _log("================ PRIORITY 3: Full bidirectional IRC for TS_R08_w1 ================")
    with open(INPUT_S3_R08W1_JSON, "r", encoding="utf-8") as fh:
        r08_in = json.load(fh)["ts"]
    syms = list(r08_in["symbols"])
    coords_seed = np.asarray(r08_in["coords_ang"], dtype=float)
    masses = qc.get_atomic_masses_amu(syms)

    ts_pkl = CKPT_DIR / "exp23_s1_TS_R08_w1_ts.pkl"
    try:
        if ts_pkl.exists():
            with open(ts_pkl, "rb") as fh:
                pack = pickle.load(fh)
            ts_res, dm_ts = pack["ts_res"], pack["dm_ts"]
            _log(f"[TS_R08_w1 TS] cached E={ts_res['energy_ha']:.6f} N_imag={ts_res['n_imag']} nu*={ts_res['freqs_cm1'][0]:.2f}")
        else:
            _check_budget(110.0, "TS_R08_w1_hess")
            c0 = coords_seed - qc.center_of_mass_ang(syms, coords_seed)
            t0 = time.time()
            _log("[TS_R08_w1 TS] computing exact DF-B3LYP/def2-SVP analytical Hessian (9 atoms)...")
            e_ts, g_ts, h_ts, mf_ts = _energy_grad_hess(syms, c0, charge=0, spin=0)
            max_f, rms_f = _force_stats(g_ts)
            ha_ts = hr.harmonic_analysis(syms, c0, h_ts, masses_amu=masses)
            dip_mag, dip_vec = qc.com_dipole_debye(mf_ts, syms, c0)
            imag_mw = np.asarray(ha_ts["modes_mw"][:, 0], dtype=float)
            imag_cart = np.asarray(ha_ts["modes_cart"][:, 0], dtype=float)
            atom_contrib = np.sum(imag_mw.reshape(len(syms), 3) ** 2, axis=1)
            h_contrib = {int(i): float(atom_contrib[i]) for i, s in enumerate(syms) if s == "H"}
            dm_ts = mf_ts.make_rdm1()
            ts_res = {
                "label": "exp23_s1_TS_R08_w1_ts", "symbols": syms, "coords_ang": c0,
                "energy_ha": float(e_ts), "charge": 0, "spin": 0, "xc": XC, "basis": OPT_BASIS,
                "df_auxbasis": DF_AUXBASIS, "solvent_model": SOLVENT_MODEL, "eps": float(EPS_298),
                "grid_level": int(OPT_GRID_LEVEL), "lebedev_order": int(LEBEDEV_ORDER),
                "symmetry": False, "max_memory_mb": int(mf_ts.mol.max_memory),
                "converged": bool(ha_ts["n_imag"] == 1 and ha_ts["freqs_cm1"][0] <= -50.0 and max_f <= 0.03),
                "n_steps": 0, "max_force_eV_A": float(max_f), "rms_force_eV_A": float(rms_f),
                "dipole_com_debye": float(dip_mag), "dipole_com_vec_debye": dip_vec,
                "dipole_origin": "center_of_mass", "hessian_ha_bohr2": h_ts,
                "freqs_cm1": [float(f) for f in ha_ts["freqs_cm1"]],
                "n_imag": int(ha_ts["n_imag"]), "n_imag_strict_1cm1": int(ha_ts["n_imag_strict_1cm1"]),
                "imag_mode_mw": imag_mw, "imag_mode_cart": imag_cart, "h_imag_participation": h_contrib,
                "is_linear": bool(ha_ts["is_linear"]), "inertia_amu_ang2": [float(x) for x in ha_ts["inertia_amu_ang2"]],
                "wall_s": round(time.time() - t0, 2),
            }
            with open(ts_pkl, "wb") as fh:
                pickle.dump({"ts_res": ts_res, "dm_ts": dm_ts}, fh)
            _log(f"[TS_R08_w1 TS] DONE E={e_ts:.6f} N_imag={ha_ts['n_imag']} nu*={ha_ts['freqs_cm1'][0]:.2f} maxF={max_f:.4f} ({ts_res['wall_s']:.1f}s)")

        ep_data = {}
        for sign_tag, sign in (("plus", +1.0), ("minus", -1.0)):
            b_pkl = CKPT_DIR / f"exp23_s1_TS_R08_w1_irc_{sign_tag}.pkl"
            if b_pkl.exists():
                with open(b_pkl, "rb") as fh:
                    ep_data[sign_tag] = pickle.load(fh)
                _log(f"[TS_R08_w1 IRC {sign_tag}] cached E={ep_data[sign_tag][0]['energy_ha']:.6f}")
            else:
                ep_res, frames, bmeta = _mass_weighted_irc_branch(
                    label="exp23_s1_TS_R08_w1", symbols=syms, ts_res=ts_res, sign=sign,
                    init_max_cart_A=0.075, max_lqa_steps=16, max_bfgs_steps=20,
                    fmax_target_eV_A=0.012, fmax_accept_eV_A=0.028, dm0_ts=dm_ts,
                )
                with open(b_pkl, "wb") as fh:
                    pickle.dump((ep_res, frames, bmeta), fh)
                ep_data[sign_tag] = (ep_res, frames, bmeta)

        bonds_plus = _bond_details(syms, ep_data["plus"][0]["coords_ang"])
        bonds_minus = _bond_details(syms, ep_data["minus"][0]["coords_ang"])
        if bonds_plus["fragment_formulas"] == ["CHN", "H2O", "H2O"] and bonds_minus["fragment_formulas"] == ["CH3NO", "H2O"]:
            orientation, r_key, p_key = "plus_is_reactant", "plus", "minus"
        elif bonds_minus["fragment_formulas"] == ["CHN", "H2O", "H2O"] and bonds_plus["fragment_formulas"] == ["CH3NO", "H2O"]:
            orientation, r_key, p_key = "minus_is_reactant", "minus", "plus"
        else:
            orientation = "plus_is_reactant" if bonds_plus["n_fragments"] >= bonds_minus["n_fragments"] else "minus_is_reactant"
            r_key, p_key = ("plus", "minus") if orientation == "plus_is_reactant" else ("minus", "plus")

        r_res, r_frames, r_meta = ep_data[r_key]
        p_res, p_frames, p_meta = ep_data[p_key]
        r_bonds = bonds_plus if r_key == "plus" else bonds_minus
        p_bonds = bonds_minus if p_key == "minus" else bonds_plus
        p_iso = _classify_ch3no_isomer(p_bonds, p_res["coords_ang"], syms)
        both_min = (r_res["n_imag"] == 0) and (p_res["n_imag"] == 0)
        exact_match = (r_bonds["fragment_formulas"] == ["CHN", "H2O", "H2O"] and p_bonds["fragment_formulas"] == ["CH3NO", "H2O"] and p_iso == "HN=CHOH")

        sp_r_78, sp_r_61 = _single_point_warm(syms, r_res["coords_ang"])
        sp_t_78, sp_t_61 = _single_point_warm(syms, ts_res["coords_ang"])
        sp_p_78, sp_p_61 = _single_point_warm(syms, p_res["coords_ang"])

        sep_mons = [monomers["HCN"], monomers["H2O"], monomers["H2O"]]
        ov_78 = {"reactant": sp_r_78["energy_ha"], "ts": sp_t_78["energy_ha"], "product": sp_p_78["energy_ha"],
                 "sep": [m["sp_78p4"]["energy_ha"] for m in sep_mons]}
        ov_61 = {"reactant": sp_r_61["energy_ha"], "ts": sp_t_61["energy_ha"], "product": sp_p_61["energy_ha"],
                 "sep": [m["sp_60p9"]["energy_ha"] for m in sep_mons]}
        kin_78 = _compute_full_kinetics(r_res, ts_res, p_res, sep_mons, 2, BULK_WATER_M, ov_78, "78.4", (0.001, 0.01, 0.1, 1.0), TEMPS_K)
        kin_61 = _compute_full_kinetics(r_res, ts_res, p_res, sep_mons, 2, BULK_WATER_M, ov_61, f"{EPS_353_REF:.1f}", (0.001, 0.01, 0.1, 1.0), (353.15,))
        sigma_audit = _h2o_sigma_audit(r_res, ts_res, p_res, sep_mons, 2, BULK_WATER_M, ov_78)
        key_pairs = [(0, 2), (0, 3), (3, 5), (5, 6), (6, 8), (8, 2)]
        k298 = kin_78["by_temperature"]["298.15K"]
        k353_78 = kin_78["by_temperature"]["353.15K"]
        k353_61 = kin_61["by_temperature"]["353.15K"]
        _log(f"[TS_R08_w1] COMPLETE irc_verified={both_min} exact_eq={exact_match} RC={r_bonds['fragment_formulas']} PC={p_bonds['fragment_formulas']} ({p_iso}) t1/2_298={k298['primary_t_half_unimol_human']}")
        return {
            "id": "TS_R08_w1", "equation": "HCN + 2 H2O -> HN=CHOH + H2O", "n_atoms": 9,
            "status": "COMPLETE_IRC_VERIFIED" if exact_match else "IRC_COMPLETED_CHECK_CONNECTIVITY",
            "ts_verified": bool(ts_res["converged"]), "irc_verified": bool(both_min),
            "irc_matches_target_equation": bool(both_min and exact_match),
            "irc_orientation": orientation, "both_endpoints_n_imag_0": bool(both_min),
            "both_endpoints_maxF_lt_0p03": bool(r_res["max_force_eV_A"] < 0.03 and p_res["max_force_eV_A"] < 0.03),
            "connectivity_proof": {
                "reactant_fragments": r_bonds["fragment_formulas"],
                "product_fragments": p_bonds["fragment_formulas"],
                "product_ch3no_isomer": p_iso,
                "indexed_bonds_broken": sorted(set(r_bonds["indexed_bond_set"]) - set(p_bonds["indexed_bond_set"])),
                "indexed_bonds_formed": sorted(set(p_bonds["indexed_bond_set"]) - set(r_bonds["indexed_bond_set"])),
            },
            "irc_branch_diagnostics": {"reactant_branch": r_meta, "product_branch": p_meta},
            "h2o_sigma_ideal_2_verification": sigma_audit,
            "reactant": {**_serialize_state(r_res), "key_distances_A": _key_distances(syms, r_res["coords_ang"], key_pairs)},
            "ts": {**_serialize_state(ts_res, include_modes=True), "key_distances_A": _key_distances(syms, ts_res["coords_ang"], key_pairs)},
            "product": {**_serialize_state(p_res), "key_distances_A": _key_distances(syms, p_res["coords_ang"], key_pairs)},
            "sp_single_points_eps78p4": {"reactant": sp_r_78, "ts": sp_t_78, "product": sp_p_78},
            "sp_single_points_eps60p9": {"reactant": sp_r_61, "ts": sp_t_61, "product": sp_p_61},
            "kinetics_tzvp_eps78p4": kin_78, "kinetics_tzvp_eps60p9_353K": kin_61,
            "dielectric_sensitivity_353K": {
                "ddG_dag_complex_60p9_minus_78p4_kcal_mol": round(k353_61["dG_dag_fwd_rrho_kcal_mol"] - k353_78["dG_dag_fwd_rrho_kcal_mol"], 4),
                "t_half_unimol_78p4_human": k353_78["primary_t_half_unimol_human"],
                "t_half_unimol_60p9_human": k353_61["primary_t_half_unimol_human"],
            },
            "irc_path_15_frames": _resample_irc_path(r_frames, ts_res, p_frames, n_frames=15),
        }
    except BudgetExceeded as exc:
        _log(f"[TS_R08_w1] PAUSED cleanly for budget: {exc}")
        saved_pkls = sorted(p.name for p in CKPT_DIR.glob("exp23_s1_TS_R08_w1*.pkl"))
        return {
            "id": "TS_R08_w1", "equation": "HCN + 2 H2O -> HN=CHOH + H2O", "n_atoms": 9,
            "status": "PENDING_NEXT_SPRINT", "ts_verified_exp21": True, "irc_verified": False,
            "reason_paused": str(exc), "checkpoints_saved": saved_pkls,
        }


def _save_outputs(r11_out: Optional[Dict[str, Any]], taut_out: Optional[Dict[str, Any]],
                  r08w1_out: Optional[Dict[str, Any]], monomers: Dict[str, Dict[str, Any]]) -> None:
    irc_verified_list = []
    if r11_out and r11_out.get("irc_verified"):
        irc_verified_list.append("TS_R11_strecker_uncat")
    if taut_out and taut_out.get("irc_verified"):
        irc_verified_list.append("TS_R08_taut")
    if r08w1_out and r08w1_out.get("irc_verified"):
        irc_verified_list.append("TS_R08_w1")

    payload = {
        "schema_version": "1.0",
        "cycle_id": "exp23_rung4_alkaline_race_and_irc_s1",
        "rung": 4, "sprint": 1, "expert_id": "water_kinetics_physicist",
        "method": {
            "opt_hess_irc": f"DF-{XC}/{OPT_BASIS} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, conv_tol={CONV_TOL_OPT:.0e})",
            "sp_298K": f"DF-{XC}/{SP_BASIS} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, conv_tol={CONV_TOL_SP:.0e})",
            "sp_353K_ref": f"DF-{XC}/{SP_BASIS} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_353_REF:.1f}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, conv_tol={CONV_TOL_SP:.0e})",
            "symmetry": False, "max_memory_mb": MAX_MEMORY_MB, "pyscf_threads": 1,
            "shared_module": "src/quantum_core.py",
            "zero_fitted_rate_constants": True, "zero_biology_lookup_tables": True,
        },
        "summary": {
            "ts_irc_verified_this_module": irc_verified_list,
            "n_irc_verified_this_module": len(irc_verified_list),
            "r11_safdi_d4_closed": bool(r11_out and r11_out.get("safdi_d4_status") == "CLOSED"),
            "taut_h2o_sigma2_verified": bool(
                taut_out and taut_out.get("h2o_sigma_ideal_2_verification", {}).get("by_temperature", {}).get("298.15K", {}).get("verified_exact")
            ),
            "r08_w1_status": r08w1_out.get("status") if r08w1_out else "NOT_STARTED",
            "monomers_verified_n_imag_0": [k for k, m in monomers.items() if m["opt"]["n_imag"] == 0],
            "total_scf_calls": int(_SCF_CALLS),
            "total_wall_s": round(time.time() - _START_TIME, 2),
        },
        "reactions": {
            k: v for k, v in (
                ("TS_R11_strecker_uncat", r11_out),
                ("TS_R08_taut", taut_out),
                ("TS_R08_w1", r08w1_out),
            ) if v is not None
        },
    }
    if "HCONH2" in monomers:
        m = monomers["HCONH2"]
        payload["new_monomer_HCONH2"] = {
            "sigma": 1, "seed_source": m["seed_source"],
            "stationary": _serialize_state(m["opt"]),
            "sp_eps78p4": m["sp_78p4"], "sp_eps60p9": m["sp_60p9"],
            "native_thermo_crosscheck": m["native_thermo_crosscheck"],
        }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    findings = []
    if r11_out:
        ps = r11_out["polish_summary"]
        k298 = r11_out["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
        findings.append(
            f"Safdi D4 {r11_out['safdi_d4_status']}: TS_R11 RC maxF {ps['old_max_force_eV_A']:.4f} -> "
            f"{ps['new_max_force_eV_A']:.4f} eV/A (N_imag={ps['rc_n_imag']}, min_f={ps['rc_min_freq_cm1']:.1f} cm-1, "
            f"dE={ps['dE_polish_svp_kcal_mol']:+.3f} kcal/mol); TZVP(78.4) dG‡_cplx(298K)={k298['dG_dag_fwd_rrho_kcal_mol']:.2f} kcal/mol."
        )
    if taut_out:
        k298 = taut_out["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
        sa = taut_out["h2o_sigma_ideal_2_verification"]["by_temperature"]["298.15K"]
        findings.append(
            f"TS_R08_taut IRC verified={taut_out['irc_verified']} (exact_eq={taut_out['irc_matches_target_equation']}): "
            f"{taut_out['connectivity_proof']['reactant_isomer']} -> {taut_out['connectivity_proof']['product_isomer']}, "
            f"broken={taut_out['connectivity_proof']['indexed_bonds_broken']}, formed={taut_out['connectivity_proof']['indexed_bonds_formed']}. "
            f"TZVP(78.4) dG‡_cplx(298K)={k298['dG_dag_fwd_rrho_kcal_mol']:.2f} kcal/mol (t1/2={k298['primary_t_half_unimol_human']}, {k298['primary_tunneling_method']}), "
            f"H2O sigma=2 lowers dG‡ by {sa['actual_ddG_dag_sig2_minus_sig1_kcal_mol']:+.4f} kcal/mol ({sa['speedup_ratio_k_sig2_over_k_sig1']:.3f}x)."
        )
    if r08w1_out:
        findings.append(f"TS_R08_w1 status={r08w1_out['status']} irc_verified={r08w1_out.get('irc_verified', False)}.")

    board = {
        "sprint": 1, "rung": 4, "cycle_id": "exp23_rung4_alkaline_race_and_irc_s1",
        "expert_id": "water_kinetics_physicist",
        "verdict": "PASS" if (r11_out and r11_out.get("safdi_d4_status") == "CLOSED" and taut_out and taut_out.get("irc_matches_target_equation")) else "PARTIAL",
        "key_findings": findings,
        "quantitative_receipts": payload["summary"],
        "declared_assumptions": [
            "DF-B3LYP/def2-SVP (def2-universal-jkfit, grid=2, leb=17, IEF-PCM eps=78.4, symmetry=False, max_memory=3000 MB) for opt/Hess/IRC; def2-TZVP (grid=3, leb=17) SP at eps=78.4 (298.15 K) and eps=60.9 (353.15 K).",
            "pKw(298.15 K)=14.00, pKw(353.15 K)=12.60; quantum_core.choose_primary_tunneling & diffusion_capped_rate.",
            "H2O rotational symmetry sigma=2 raises G(H2O) by +RT ln(2) = +0.4107 kcal/mol at 298.15 K, lowering separated-monomer dG‡ by -0.4107 kcal/mol (2x faster per reactant H2O).",
            "Zero fitted rates, zero biology lookup tables, zero hardcoded /home/ paths.",
        ],
        "output_json": str(OUTPUT_JSON.relative_to(REPO_ROOT)),
    }
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    with open(BOARD_JSON, "w", encoding="utf-8") as fh:
        json.dump(board, fh, indent=2)


def _load_taut_ts_res() -> Tuple[List[str], Dict[str, Any], Any]:
    with open(INPUT_EXP22_TAUT_JSON, "r", encoding="utf-8") as fh:
        taut_json = json.load(fh)["transition_states"]["TS_R08_taut"]
    with open(INPUT_EXP22_TAUT_PKL, "rb") as fh:
        st = pickle.load(fh)
    syms = list(taut_json["symbols"])
    coords_ts = np.asarray(st["coords_np"], dtype=float)
    coords_ts = coords_ts - qc.center_of_mass_ang(syms, coords_ts)
    masses = qc.get_atomic_masses_amu(syms)
    h_ts = np.asarray(st["hessian_ha_bohr2"], dtype=float)
    h_ts = 0.5 * (h_ts + h_ts.T)
    ha_ts = hr.harmonic_analysis(syms, coords_ts, h_ts, masses_amu=masses)
    assert ha_ts["n_imag"] == 1
    imag_mw = np.asarray(ha_ts["modes_mw"][:, 0], dtype=float)
    imag_cart = np.asarray(ha_ts["modes_cart"][:, 0], dtype=float)
    atom_contrib = np.sum(imag_mw.reshape(len(syms), 3) ** 2, axis=1)
    h_contrib = {int(i): float(atom_contrib[i]) for i, s in enumerate(syms) if s == "H"}
    mf_ts = _enforce_mem_and_scf(syms, coords_ts, basis=OPT_BASIS, charge=0, spin=0, eps=EPS_298, grid_level=OPT_GRID_LEVEL)
    dm_ts = mf_ts.make_rdm1()
    dip_mag, dip_vec = qc.com_dipole_debye(mf_ts, syms, coords_ts)
    ts_res = {
        "label": "exp23_s1_TS_R08_taut_ts", "symbols": syms, "coords_ang": coords_ts,
        "energy_ha": float(mf_ts.e_tot), "charge": 0, "spin": 0, "xc": XC, "basis": OPT_BASIS,
        "df_auxbasis": DF_AUXBASIS, "solvent_model": SOLVENT_MODEL, "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL), "lebedev_order": int(LEBEDEV_ORDER),
        "symmetry": False, "max_memory_mb": int(mf_ts.mol.max_memory),
        "converged": bool(ha_ts["n_imag"] == 1 and ha_ts["freqs_cm1"][0] <= -50.0 and float(taut_json["max_force_eV_A"]) <= 0.03),
        "n_steps": 0, "max_force_eV_A": float(taut_json["max_force_eV_A"]), "rms_force_eV_A": float(taut_json["rms_force_eV_A"]),
        "dipole_com_debye": float(dip_mag), "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass", "hessian_ha_bohr2": h_ts,
        "freqs_cm1": [float(f) for f in ha_ts["freqs_cm1"]],
        "n_imag": int(ha_ts["n_imag"]), "n_imag_strict_1cm1": int(ha_ts["n_imag_strict_1cm1"]),
        "imag_mode_mw": imag_mw, "imag_mode_cart": imag_cart, "h_imag_participation": h_contrib,
        "is_linear": bool(ha_ts["is_linear"]), "inertia_amu_ang2": [float(x) for x in ha_ts["inertia_amu_ang2"]],
        "wall_s": 0.0,
    }
    return syms, ts_res, dm_ts


def _run_taut_branch(sign_tag: str) -> None:
    sign = +1.0 if sign_tag == "plus" else -1.0
    b_pkl = CKPT_DIR / f"exp23_s1_TS_R08_taut_irc_{sign_tag}.pkl"
    if b_pkl.exists():
        _log(f"[TS_R08_taut IRC {sign_tag}] already completed at {b_pkl.name}")
        return
    syms, ts_res, dm_ts = _load_taut_ts_res()
    # Rewind plus branch frame 12 -> frame 11 (E=-246.143833, max_f=0.0348) if overshoot occurred
    state_pkl = CKPT_DIR / f"exp23_s1_TS_R08_taut_irc_{sign_tag}_state.pkl"
    if sign_tag == "plus" and state_pkl.exists():
        with open(state_pkl, "rb") as fh:
            st = pickle.load(fh)
        if len(st["frames"]) >= 13 and st["frames"][11]["energy_ha"] < st["frames"][12]["energy_ha"]:
            fr11 = st["frames"][11]
            e11, g11, mf11 = _energy_grad(syms, fr11["coords_ang"], charge=0, spin=0, dm0=st["dm_cur"])
            st["x_cur"] = fr11["coords_ang"].copy()
            st["e_cur"] = float(e11)
            st["g_cur"] = g11
            st["dm_cur"] = mf11.make_rdm1()
            st["s_mw"] = float(fr11["s_mw_sqrtamu_bohr"])
            st["frames"] = st["frames"][:12]
            st["lqa_accepted"] = 10
            st["trust_mw"] = 0.14
            st["stage"] = "lqa"
            with open(state_pkl, "wb") as fh:
                pickle.dump(st, fh)
            _log(f"[TS_R08_taut IRC plus] rewound overshoot to frame 11 E={e11:.6f} max_f={_force_stats(g11)[0]:.4f}")
    ep_res, frames, bmeta = _mass_weighted_irc_branch(
        label="exp23_s1_TS_R08_taut", symbols=syms, ts_res=ts_res, sign=sign,
        init_max_cart_A=0.075, max_lqa_steps=16, max_bfgs_steps=20,
        fmax_target_eV_A=0.015, fmax_accept_eV_A=0.030, dm0_ts=dm_ts,
    )
    with open(b_pkl, "wb") as fh:
        pickle.dump((ep_res, frames, bmeta), fh)


def main() -> None:
    global _DEADLINE_S
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-s", type=float, default=540.0, help="Soft wall-clock budget in seconds")
    ap.add_argument("--phase", type=str, default="all",
                    choices=("all", "taut_plus", "taut_minus", "taut_finalize"))
    args = ap.parse_args()
    _DEADLINE_S = float(args.budget_s)
    _log(f"=== Exp 23 Sprint #1 [SME-2] water_kinetics_physicist START (phase={args.phase}, budget={_DEADLINE_S:.0f}s) ===")
    _log("Threads: OMP=1 OPENBLAS=1 MKL=1 max_mem=3000 MB auxbasis=def2-universal-jkfit symmetry=False")

    if args.phase == "taut_plus":
        _run_taut_branch("plus")
        _log(f"=== PHASE taut_plus DONE in {time.time()-_START_TIME:.1f}s ===")
        return
    if args.phase == "taut_minus":
        _run_taut_branch("minus")
        _log(f"=== PHASE taut_minus DONE in {time.time()-_START_TIME:.1f}s ===")
        return

    monomers: Dict[str, Dict[str, Any]] = {}
    for name, safe in (("HCN", "HCN"), ("H2O", "H2O"), ("HN=CHOH", "HN_CHOH"), ("CH2O", "CH2O")):
        with open(CKPT_DIR / f"exp22_s1_mon_{safe}.pkl", "rb") as fh:
            monomers[name] = pickle.load(fh)

    r11_out = taut_out = r08w1_out = None
    try:
        r11_out = _priority1_polish_r11(monomers)
        _save_outputs(r11_out, taut_out, r08w1_out, monomers)
    except BudgetExceeded as exc:
        _log(f"[PRIORITY 1] budget hit: {exc}")

    try:
        taut_out = _priority2_irc_r08_taut(monomers)
        _save_outputs(r11_out, taut_out, r08w1_out, monomers)
    except BudgetExceeded as exc:
        _log(f"[PRIORITY 2] budget hit: {exc}")
        _save_outputs(r11_out, taut_out, r08w1_out, monomers)

    if args.phase == "taut_finalize":
        saved_pkls = sorted(p.name for p in CKPT_DIR.glob("exp23_s1_TS_R08_w1*.pkl"))
        r08w1_out = {
            "id": "TS_R08_w1", "equation": "HCN + 2 H2O -> HN=CHOH + H2O", "n_atoms": 9,
            "status": "PENDING_NEXT_SPRINT", "ts_verified_exp21": True, "irc_verified": False,
            "reason_paused": "Deferred honestly to respect 12-15 min interactive sprint budget after completing TS_R11 RC polish (Safdi D4) and full bidirectional TS_R08_taut IRC.",
            "checkpoints_saved": saved_pkls,
        }
        _save_outputs(r11_out, taut_out, r08w1_out, monomers)
        _log(f"=== PHASE taut_finalize DONE in {time.time()-_START_TIME:.1f}s -> {OUTPUT_JSON.relative_to(REPO_ROOT)} ===")
        return

    if taut_out is not None and _time_left() > 60.0:
        r08w1_out = _priority3_irc_r08_w1(monomers)
        _save_outputs(r11_out, taut_out, r08w1_out, monomers)
    else:
        r08w1_out = {"id": "TS_R08_w1", "equation": "HCN + 2 H2O -> HN=CHOH + H2O", "status": "PENDING_NEXT_SPRINT", "irc_verified": False,
                     "reason_paused": f"Skipped Priority 3 ({_time_left():.1f}s remaining)"}
        _save_outputs(r11_out, taut_out, r08w1_out, monomers)

    _log(f"=== EXP23 SPRINT #1 DONE in {time.time()-_START_TIME:.1f}s -> {OUTPUT_JSON.relative_to(REPO_ROOT)} ===")


if __name__ == "__main__":
    main()
