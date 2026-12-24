#!/usr/bin/env python3
"""
[SME-3] Prebiotic Network & Tar-Hunter Chemist — Rung 3 Sprint 1
Self-contained quantum scaffold builder for prebiotic reaction complex pairs
and cyclic water-bridge (+1 H2O, +2 H2O) transition states in IEF-PCM water.

Level of theory:
  - Geometry opt, P-RFO TS search, IRC downhill checks, analytical Hessians:
      RI-B3LYP/def2-SVP + IEF-PCM (eps=78.4, lebedev_order=11), symmetry=False, grid_level=3
  - Single-point energy upgrade on all verified endpoints & TSs:
      RI-B3LYP/def2-TZVP + IEF-PCM (eps=78.4, lebedev_order=11), symmetry=False, grid_level=3

Outputs:
  - results/rung3_quantum_hill_referee/sprint1_relay_scaffolds.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers
from ase.optimize import BFGS, FIRE
from ase.optimize.optimize import Dynamics
from ase.calculators.calculator import Calculator, all_changes
from scipy.optimize import minimize as sp_minimize

import pyscf
from pyscf import dft, gto
from pyscf.hessian import thermo

pyscf.lib.num_threads(1)

# ---------------------------------------------------------------------------
# Paths & Physical Constants (ZERO hardcoded /home/... paths)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "rung3_quantum_hill_referee"
OUT_JSON = OUT_DIR / "sprint1_relay_scaffolds.json"
RUNG2_FOOD_JSON = ROOT / "results" / "rung2_water_and_food" / "sprint1_food_network_thermo.json"

BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
HA_TO_EV = 27.211386245988
HA_TO_KCAL = 627.5094740631
HA_PER_BOHR_TO_EV_PER_ANG = HA_TO_EV / BOHR_TO_ANG
H_C_CM_TO_HA = 4.556335252912e-6
R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.082057366080960
KB_J_K = 1.380649e-23
H_J_S = 6.62607015e-34
C_CM_S = 2.99792458e10
HA_J = 4.3597447222071e-18
AMU_TO_ME = 1822.888486209

EPS_WATER = 78.4
T_REF_K = 298.15
T_VENT_K = 353.15
P_ATM_PA = 101325.0
WATER_MOLARITY = 55.5
FEED_MOLARITY = 0.1

START_TIME = time.time()
MAX_WALL_S = 580.0  # ~9.7 min soft budget so total subagent time stays <= 14 min


def log(msg: str) -> None:
    dt = time.time() - START_TIME
    print(f"[{dt:6.1f}s] {msg}", flush=True)


def time_remaining() -> float:
    return MAX_WALL_S - (time.time() - START_TIME)


# ---------------------------------------------------------------------------
# PySCF Helpers
# ---------------------------------------------------------------------------
def build_mol(symbols: List[str], coords_ang: np.ndarray, basis: str, charge: int = 0, spin: int = 0) -> gto.Mole:
    atom_spec = [(s, tuple(float(x) for x in c)) for s, c in zip(symbols, coords_ang)]
    mol = gto.Mole()
    mol.atom = atom_spec
    mol.basis = basis
    mol.charge = charge
    mol.spin = spin
    mol.unit = "Angstrom"
    mol.symmetry = False
    mol.verbose = 0
    mol.build()
    return mol


def make_mf(
    mol: gto.Mole,
    xc: str = "b3lyp",
    eps: float = EPS_WATER,
    grid_level: int = 3,
    conv_tol: float = 1e-9,
    dm0: Optional[np.ndarray] = None,
    lebedev_order: int = 11,
) -> Any:
    mf = dft.RKS(mol)
    mf.xc = xc
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.max_cycle = 140
    mf = mf.density_fit()
    mf = mf.PCM()
    mf.with_solvent.method = "IEF-PCM"
    mf.with_solvent.eps = float(eps)
    mf.with_solvent.lebedev_order = lebedev_order
    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf.level_shift = 0.25
        mf.kernel(dm0=mf.make_rdm1())
        mf.level_shift = 0.0
        mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        mf = mf.newton()
        mf.kernel(dm0=mf.make_rdm1())
    return mf


def sp_energy_tzvp(symbols: List[str], coords_ang: np.ndarray, charge: int = 0, spin: int = 0) -> Dict[str, Any]:
    t0 = time.time()
    mol = build_mol(symbols, coords_ang, "def2-tzvp", charge=charge, spin=spin)
    mf = make_mf(mol, grid_level=3, conv_tol=1e-9)
    if not mf.converged:
        raise RuntimeError("TZVP SP failed to converge")
    dip = np.asarray(mf.dip_moment(unit="Debye", verbose=0), dtype=float)
    return {
        "e_tzvp_ha": float(mf.e_tot),
        "dipole_tzvp_D": float(np.linalg.norm(dip)),
        "wall_s": round(time.time() - t0, 2),
    }


def eval_eg(
    symbols: List[str],
    coords_ang: np.ndarray,
    basis: str = "def2-svp",
    charge: int = 0,
    spin: int = 0,
    grid_level: int = 3,
    conv_tol: float = 1e-9,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, Any]:
    """Return energy (Ha), gradient (Ha/Bohr, shape Nx3), and converged mf."""
    mol = build_mol(symbols, coords_ang, basis, charge=charge, spin=spin)
    use_dm = dm0 if (dm0 is not None and dm0.shape[0] == mol.nao) else None
    mf = make_mf(mol, grid_level=grid_level, conv_tol=conv_tol, dm0=use_dm)
    if not mf.converged:
        raise RuntimeError("SCF failed to converge")
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
    return float(mf.e_tot), grad, mf


class PySCFPcmCalc(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, symbols: List[str], basis: str = "def2-svp", charge: int = 0, spin: int = 0,
                 grid_level: int = 3, conv_tol: float = 1e-9):
        super().__init__()
        self.symbols = symbols
        self.basis = basis
        self.charge = charge
        self.spin = spin
        self.grid_level = grid_level
        self.conv_tol = conv_tol
        self._dm: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.n_evals = 0

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        e_ha, grad_hb, mf = eval_eg(
            self.symbols, atoms.get_positions(), self.basis, self.charge, self.spin,
            self.grid_level, self.conv_tol, self._dm
        )
        self._dm = mf.make_rdm1()
        self.last_mf = mf
        self.n_evals += 1
        self.results["energy"] = e_ha * HA_TO_EV
        if "forces" in properties:
            self.results["forces"] = -grad_hb * HA_PER_BOHR_TO_EV_PER_ANG


def optimize_minimum(
    symbols: List[str],
    init_coords: np.ndarray,
    fmax: float = 0.008,
    max_steps: int = 60,
    maxstep: float = 0.12,
    basis: str = "def2-svp",
    grid_level: int = 3,
    conv_tol: float = 1e-9,
    charge: int = 0,
    spin: int = 0,
) -> Tuple[np.ndarray, float, float, int, bool, Any]:
    atoms = Atoms(symbols=symbols, positions=np.array(init_coords, dtype=float))
    calc = PySCFPcmCalc(symbols, basis=basis, charge=charge, spin=spin,
                        grid_level=grid_level, conv_tol=conv_tol)
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None, maxstep=maxstep)
    conv = opt.run(fmax=fmax, steps=max_steps)
    forces = atoms.get_forces()
    fmax_final = float(np.max(np.linalg.norm(forces, axis=1)))
    if not conv and fmax_final > fmax * 1.5 and time_remaining() > 90:
        opt2 = FIRE(atoms, logfile=None, maxstep=0.07)
        opt2.run(fmax=fmax, steps=35)
        opt3 = BFGS(atoms, logfile=None, maxstep=0.06)
        conv = opt3.run(fmax=fmax, steps=35)
        forces = atoms.get_forces()
        fmax_final = float(np.max(np.linalg.norm(forces, axis=1)))
    e_ha = float(atoms.get_potential_energy()) / HA_TO_EV
    return atoms.get_positions().copy(), e_ha, fmax_final, calc.n_evals, bool(fmax_final <= fmax * 1.25), calc.last_mf


# ---------------------------------------------------------------------------
# Hessian, TR Projection, Thermochemistry & Kinetics
# ---------------------------------------------------------------------------
def get_masses_amu(symbols: List[str]) -> np.ndarray:
    return np.array([atomic_masses[atomic_numbers[s]] for s in symbols], dtype=float)


def tr_projector(coords_bohr: np.ndarray, masses_amu: np.ndarray) -> np.ndarray:
    """Orthonormal basis for translation + rotation in mass-weighted coords (3N x k)."""
    n = len(masses_amu)
    m = masses_amu
    sqrt_m = np.sqrt(m)
    com = np.sum(coords_bohr * m[:, None], axis=0) / np.sum(m)
    rc = coords_bohr - com[None, :]
    vecs = []
    for axis in range(3):
        v = np.zeros((n, 3))
        v[:, axis] = sqrt_m
        vecs.append(v.reshape(-1))
    # Rotational vectors: r x e_axis * sqrt(m)
    for axis in range(3):
        e = np.zeros(3)
        e[axis] = 1.0
        v = np.cross(rc, e) * sqrt_m[:, None]
        if np.linalg.norm(v) > 1e-10:
            vecs.append(v.reshape(-1))
    B = np.column_stack(vecs)
    Q, R = np.linalg.qr(B)
    keep = np.abs(np.diag(R)) > 1e-8
    return Q[:, keep]


def mw_modes_from_hessian(hess_4d: np.ndarray, coords_ang: np.ndarray, symbols: List[str]):
    """
    Compute projected mass-weighted eigenvalues (Ha/(Bohr^2*amu)),
    signed frequencies (cm^-1), and Cartesian displacement modes (unit norm).
    hess_4d has PySCF shape (N, N, 3, 3) in Ha/Bohr^2.
    """
    n = len(symbols)
    H = np.asarray(hess_4d, dtype=float).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    H = 0.5 * (H + H.T)
    m = get_masses_amu(symbols)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(m), 3)
    H_mw = H * np.outer(inv_sqrt_m, inv_sqrt_m)
    Q_tr = tr_projector(coords_ang * ANG_TO_BOHR, m)
    P = np.eye(3 * n) - Q_tr @ Q_tr.T
    H_proj = P @ H_mw @ P
    evals, evecs = np.linalg.eigh(H_proj)
    # Remove the k TR zero modes (smallest |evals| overlapping Q_tr)
    tr_overlap = np.sum((Q_tr.T @ evecs) ** 2, axis=0)
    int_idx = np.argsort(tr_overlap)[: 3 * n - Q_tr.shape[1]]
    int_idx = int_idx[np.argsort(evals[int_idx])]
    int_evals = evals[int_idx]
    int_evecs = evecs[:, int_idx]
    # Convert eval (Ha / (Bohr^2 * amu)) -> cm^-1
    conv = math.sqrt(HA_J / ((BOHR_TO_ANG * 1e-10) ** 2 * 1.66053906660e-27)) / (2.0 * math.pi * C_CM_S)
    freqs = np.array([math.copysign(math.sqrt(abs(ev)) * conv, ev) for ev in int_evals], dtype=float)
    # Cartesian unit vectors corresponding to mass-weighted eigenvectors
    cart_modes = int_evecs * inv_sqrt_m[:, None]
    norms = np.linalg.norm(cart_modes, axis=0)
    cart_modes = cart_modes / np.maximum(norms[None, :], 1e-15)
    return H, int_evals, int_evecs, freqs, cart_modes


def extract_signed_freqs(freq_arr: np.ndarray) -> List[float]:
    out = []
    for w in freq_arr:
        if isinstance(w, complex) or np.iscomplexobj(w):
            if abs(w.imag) > 1e-6 and abs(w.imag) > abs(w.real):
                out.append(float(-abs(w.imag)))
            else:
                out.append(float(w.real))
        else:
            out.append(float(w))
    out.sort()
    return out


def analyze_hessian(mf: Any, symbols: List[str], coords_ang: np.ndarray, rot_sym: int = 1,
                    is_ts: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    mol = mf.mol
    hess_4d = mf.Hessian().kernel()
    har = thermo.harmonic_analysis(mol, hess_4d, exclude_trans=True, exclude_rot=True, imaginary_freq=True)
    freqs_pyscf = extract_signed_freqs(har["freq_wavenumber"])
    H_cart, mw_evals, mw_evecs, freqs_proj, cart_modes = mw_modes_from_hessian(hess_4d, coords_ang, symbols)

    n_imag = int(sum(1 for f in freqs_pyscf if f < 0.0))
    n_imag_sig10 = int(sum(1 for f in freqs_pyscf if f < -10.0))
    n_imag_sig50 = int(sum(1 for f in freqs_pyscf if f < -50.0))
    min_freq = float(min(freqs_pyscf)) if freqs_pyscf else 0.0

    # Real frequencies for ZPE & RRHO thermo
    pos_freqs = [f for f in freqs_pyscf if f > 0.0]
    zpe_ha = 0.5 * sum(pos_freqs) * H_C_CM_TO_HA

    # Clean RRHO thermochemistry using real modes in PySCF's native atomic frequency unit
    # (Safdi Blind Audit BUG-01 fix: never multiply cm^-1 by H_C_CM_TO_HA; that shrinks freqs 42.7x!)
    raw_freq_au = np.asarray(har["freq_au"])
    freq_au_real = np.array(
        [float(np.real(x)) for x in raw_freq_au if abs(float(np.imag(x))) < 1e-12 and float(np.real(x)) > 0.0],
        dtype=float,
    )
    def rrho_at_T(temp_k: float) -> Dict[str, float]:
        # Safdi Blind Audit BUG-02 fix: pyscf.hessian.thermo already detects rotational symmetry number sigma.
        th = thermo.thermo(mf, freq_au_real, temperature=temp_k, pressure=P_ATM_PA)
        g_tot_ha = float(th["G_tot"][0])
        h_tot_ha = float(th["H_tot"][0])
        g_corr_ha = g_tot_ha - float(mf.e_tot)
        h_corr_ha = h_tot_ha - float(mf.e_tot)
        v_molar_l = R_L_ATM_MOL_K * temp_k / 1.0
        dg_1atm_to_1m_kcal = R_KCAL_MOL_K * temp_k * math.log(v_molar_l)
        return {
            "g_tot_1atm_ha": g_tot_ha,
            "h_tot_1atm_ha": h_tot_ha,
            "g_corr_1atm_ha": g_corr_ha,
            "g_corr_1atm_kcal": g_corr_ha * HA_TO_KCAL,
            "h_corr_1atm_ha": h_corr_ha,
            "dg_1atm_to_1m_kcal": dg_1atm_to_1m_kcal,
        }

    rrho_298 = rrho_at_T(T_REF_K)
    rrho_353 = rrho_at_T(T_VENT_K)

    dip = np.asarray(mf.dip_moment(unit="Debye", verbose=0), dtype=float)
    out: Dict[str, Any] = {
        "e_svp_ha": float(mf.e_tot),
        "dipole_svp_D": float(np.linalg.norm(dip)),
        "freqs_cm1": [round(f, 2) for f in freqs_pyscf],
        "n_modes": len(freqs_pyscf),
        "n_imag": n_imag,
        "n_imag_lt_minus10": n_imag_sig10,
        "n_imag_lt_minus50": n_imag_sig50,
        "min_freq_cm1": round(min_freq, 2),
        "zpe_ha": float(zpe_ha),
        "zpe_kcal": float(zpe_ha * HA_TO_KCAL),
        "rrho_298K": rrho_298,
        "rrho_353K": rrho_353,
        "hess_wall_s": round(time.time() - t0, 2),
    }
    if is_ts:
        out["imag_mode_cart"] = [[round(float(x), 6) for x in cart_modes[3 * i: 3 * i + 3, 0]]
                                 for i in range(len(symbols))]
        out["imag_freq_proj_cm1"] = round(float(freqs_proj[0]), 2)
    return out, H_cart


def wigner_kappa(imag_freq_cm1: float, temp_k: float) -> float:
    if imag_freq_cm1 >= 0:
        return 1.0
    u = (H_J_S * C_CM_S * abs(imag_freq_cm1)) / (KB_J_K * temp_k)
    return float(1.0 + (u * u) / 24.0)


def eyring_rate_and_halflife(dG_dag_kcal: float, temp_k: float, kappa: float = 1.0) -> Dict[str, Any]:
    pref = (KB_J_K * temp_k) / H_J_S
    log10_k = math.log10(kappa * pref) - (dG_dag_kcal / (R_KCAL_MOL_K * temp_k * math.log(10.0)))
    if -300.0 < log10_k < 300.0:
        k_s = 10.0 ** log10_k
        t_half_s = math.log(2.0) / k_s
    else:
        k_s = 0.0 if log10_k <= -300.0 else float("inf")
        t_half_s = float("inf") if log10_k <= -300.0 else 0.0
    log10_thalf_s = math.log10(math.log(2.0)) - log10_k
    return {
        "prefactor_s_inv": pref,
        "kappa_wigner_preview": kappa,
        "log10_k_s_inv": round(log10_k, 4),
        "k_s_inv": k_s if abs(log10_k) < 120 else f"10^{log10_k:.2f}",
        "log10_t_half_s": round(log10_thalf_s, 4),
        "t_half_s": t_half_s if abs(log10_thalf_s) < 120 else f"10^{log10_thalf_s:.2f}",
        "t_half_years": (t_half_s / 3.15576e7) if (math.isfinite(t_half_s) and abs(log10_thalf_s) < 120) else f"10^{log10_thalf_s - 7.4991:.2f}",
    }


def check_balance(r_syms: List[str], p_syms: List[str], r_chg: int = 0, p_chg: int = 0) -> Dict[str, Any]:
    cr, cp = Counter(r_syms), Counter(p_syms)
    diff = {el: cp.get(el, 0) - cr.get(el, 0) for el in sorted(set(cr) | set(cp)) if cp.get(el, 0) != cr.get(el, 0)}
    return {
        "reactant_counts": dict(sorted(cr.items())),
        "product_counts": dict(sorted(cp.items())),
        "atom_diff": diff,
        "charge_diff": p_chg - r_chg,
        "balanced": (len(diff) == 0 and r_chg == p_chg),
    }


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    C = Pc.T @ Qc
    V, _, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    U = V @ np.diag([1.0, 1.0, d]) @ Wt
    diff = Pc @ U - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def dist(coords: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(coords[i] - coords[j]))


# ---------------------------------------------------------------------------
# P-RFO (Partitioned Rational Function Optimization) Saddle Finder
# ---------------------------------------------------------------------------
def bofill_update(H: np.ndarray, dx: np.ndarray, dg: np.ndarray) -> np.ndarray:
    """Bofill symmetric Hessian update for transition state searches."""
    y = dg - H @ dx
    dx2 = float(dx @ dx)
    if dx2 < 1e-14:
        return H
    denom_sr1 = float(y @ dx)
    if abs(denom_sr1) > 1e-12:
        dH_sr1 = np.outer(y, y) / denom_sr1
    else:
        dH_sr1 = np.zeros_like(H)
    dH_psb = (np.outer(y, dx) + np.outer(dx, y)) / dx2 - (denom_sr1 / (dx2 * dx2)) * np.outer(dx, dx)
    yy = float(y @ y)
    if yy > 1e-16:
        phi = min(1.0, max(0.0, (denom_sr1 * denom_sr1) / (dx2 * yy)))
    else:
        phi = 0.0
    dH = phi * dH_sr1 + (1.0 - phi) * dH_psb
    H_new = H + dH
    return 0.5 * (H_new + H_new.T)


def solve_rfo_lambda(b_sub: np.ndarray, g_sub: np.ndarray, maximize: bool) -> float:
    """Solve RFO augmented matrix eigenvalue for lambda_p (max) or lambda_n (min)."""
    k = len(b_sub)
    M = np.zeros((k + 1, k + 1))
    M[:k, :k] = np.diag(b_sub)
    M[:k, k] = g_sub
    M[k, :k] = g_sub
    evals = np.linalg.eigvalsh(M)
    if maximize:
        return float(evals[-1])
    return float(evals[0])


def prfo_search(
    symbols: List[str],
    init_coords_ang: np.ndarray,
    seed_vec_cart: Optional[np.ndarray] = None,
    max_steps: int = 32,
    grad_max_tol: float = 0.0010,  # Ha/Bohr (~0.051 eV/A)
    grad_rms_tol: float = 0.00035,
    init_trust_bohr: float = 0.18,
    max_trust_bohr: float = 0.25,
    min_trust_bohr: float = 0.02,
    rehess_every: int = 8,
    label: str = "TS",
    wall_limit_s: float = 180.0,
) -> Dict[str, Any]:
    """
    Self-contained Cartesian/mass-weighted P-RFO transition state optimizer using
    exact PySCF analytical Hessian + Bofill updates.
    """
    t0 = time.time()
    n = len(symbols)
    m = get_masses_amu(symbols)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(m), 3)
    sqrt_m = np.repeat(np.sqrt(m), 3)

    x_bohr = np.array(init_coords_ang, dtype=float).reshape(-1) * ANG_TO_BOHR
    dm = None
    e_ha, g_cart, mf = eval_eg(symbols, (x_bohr * BOHR_TO_ANG).reshape(n, 3), dm0=dm)
    dm = mf.make_rdm1()
    g_flat = g_cart.reshape(-1)

    H_cart = np.asarray(mf.Hessian().kernel(), dtype=float).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    H_cart = 0.5 * (H_cart + H_cart.T)
    n_hess = 1

    # Convert seed vector to mass-weighted normalized vector if provided
    prev_ts_mode_mw: Optional[np.ndarray] = None
    if seed_vec_cart is not None:
        sv = np.asarray(seed_vec_cart, dtype=float).reshape(-1) * sqrt_m
        if np.linalg.norm(sv) > 1e-12:
            prev_ts_mode_mw = sv / np.linalg.norm(sv)

    trust = init_trust_bohr
    best_ts_cand: Optional[Dict[str, Any]] = None
    history = []

    def project_and_diag(x_b: np.ndarray, H_c: np.ndarray, g_c: np.ndarray):
        H_mw = H_c * np.outer(inv_sqrt_m, inv_sqrt_m)
        g_mw = g_c * inv_sqrt_m
        Q_tr = tr_projector(x_b.reshape(n, 3), m)
        P = np.eye(3 * n) - Q_tr @ Q_tr.T
        H_p = P @ H_mw @ P
        g_p = P @ g_mw
        evals, evecs = np.linalg.eigh(H_p)
        tr_ov = np.sum((Q_tr.T @ evecs) ** 2, axis=0)
        int_idx = np.argsort(tr_ov)[: 3 * n - Q_tr.shape[1]]
        int_idx = int_idx[np.argsort(evals[int_idx])]
        return evals[int_idx], evecs[:, int_idx], g_p

    for step in range(max_steps):
        g_norm_max = float(np.max(np.linalg.norm(g_flat.reshape(n, 3), axis=1)))
        g_norm_rms = float(np.sqrt(np.mean(g_flat * g_flat)))
        evals, evecs, g_p = project_and_diag(x_bohr, H_cart, g_flat)

        # Pick mode to follow UP
        if step == 0 and prev_ts_mode_mw is not None:
            # Prefer a negative mode with good seed overlap; else lowest negative mode
            ov = np.abs(evecs.T @ prev_ts_mode_mw)
            neg_mask = evals < -1e-4
            if np.any(neg_mask):
                score = np.where(neg_mask, ov, -1.0)
                if np.max(score) > 0.25:
                    i_ts = int(np.argmax(score))
                else:
                    i_ts = 0
            else:
                i_ts = int(np.argmax(ov))
        elif prev_ts_mode_mw is not None:
            ov = np.abs(evecs.T @ prev_ts_mode_mw)
            # Only track if overlap is strong (>0.4) or pick lowest mode
            best_ov = int(np.argmax(ov))
            if ov[best_ov] > 0.40 and (evals[best_ov] < 0.01 or evals[0] > -1e-4):
                i_ts = best_ov
            else:
                i_ts = 0
        else:
            i_ts = 0

        ts_mode_mw = evecs[:, i_ts].copy()
        prev_ts_mode_mw = ts_mode_mw
        # Express frequency of tracked mode
        conv_cm = math.sqrt(HA_J / ((BOHR_TO_ANG * 1e-10) ** 2 * 1.66053906660e-27)) / (2.0 * math.pi * C_CM_S)
        ts_freq_cm = math.copysign(math.sqrt(abs(evals[i_ts])) * conv_cm, evals[i_ts])
        n_neg = int(np.sum(evals < -1e-5))

        history.append({
            "step": step, "e_ha": round(e_ha, 7), "g_max": round(g_norm_max, 6),
            "g_rms": round(g_norm_rms, 6), "ts_freq_cm1": round(ts_freq_cm, 1),
            "n_neg": n_neg, "trust": round(trust, 4),
        })
        if step % 3 == 0 or g_norm_max < grad_max_tol * 2:
            log(f"  [{label}] step {step:2d}: E={e_ha:.7f} gmax={g_norm_max:.5f} grms={g_norm_rms:.5f} "
                f"ts_nu={ts_freq_cm:.1f} n_neg={n_neg} tr={trust:.3f}")

        if g_norm_max < grad_max_tol and g_norm_rms < grad_rms_tol:
            log(f"  [{label}] CONVERGED gradient at step {step}!")
            break
        if (time.time() - t0) > wall_limit_s or time_remaining() < 90:
            log(f"  [{label}] hitting wall-clock limit at step {step} (gmax={g_norm_max:.5f})")
            break

        # Periodic exact Hessian refresh if still far or many steps
        if step > 0 and step % rehess_every == 0:
            H_cart = np.asarray(mf.Hessian().kernel(), dtype=float).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
            H_cart = 0.5 * (H_cart + H_cart.T)
            n_hess += 1
            evals, evecs, g_p = project_and_diag(x_bohr, H_cart, g_flat)
            ov = np.abs(evecs.T @ prev_ts_mode_mw)
            best_ov = int(np.argmax(ov))
            i_ts = best_ov if ov[best_ov] > 0.35 else 0
            prev_ts_mode_mw = evecs[:, i_ts].copy()

        # Partition modes: maximize along [i_ts], minimize along all others
        g_int = evecs.T @ g_p
        b_p = np.array([evals[i_ts]])
        g_p_sub = np.array([g_int[i_ts]])
        lam_p = solve_rfo_lambda(b_p, g_p_sub, maximize=True)

        min_mask = np.ones(len(evals), dtype=bool)
        min_mask[i_ts] = False
        b_n = evals[min_mask]
        g_n_sub = g_int[min_mask]
        lam_n = solve_rfo_lambda(b_n, g_n_sub, maximize=False)

        dx_int = np.zeros_like(evals)
        denom_p = evals[i_ts] - lam_p
        dx_int[i_ts] = -g_int[i_ts] / (denom_p if abs(denom_p) > 1e-8 else -1e-8)
        denom_n = b_n - lam_n
        denom_n = np.where(np.abs(denom_n) > 1e-6, denom_n, np.sign(denom_n + 1e-12) * 1e-6)
        dx_int[min_mask] = -g_n_sub / denom_n

        dx_mw = evecs @ dx_int
        dx_cart = dx_mw * inv_sqrt_m

        # Scale step in max-atom-displacement Bohr
        atom_disp = np.linalg.norm(dx_cart.reshape(n, 3), axis=1)
        max_d = float(np.max(atom_disp))
        if max_d > trust:
            dx_cart *= trust / max_d

        # Evaluate new point
        x_try = x_bohr + dx_cart
        try:
            e_new, g_new_cart, mf_new = eval_eg(
                symbols, (x_try * BOHR_TO_ANG).reshape(n, 3), dm0=dm
            )
        except Exception as exc:
            log(f"  [{label}] SCF error on step {step}: {exc}, shrinking trust")
            trust = max(min_trust_bohr, trust * 0.4)
            continue

        g_new = g_new_cart.reshape(-1)
        # Check step quality in quadratic model
        dE_pred = float(g_flat @ dx_cart + 0.5 * dx_cart @ (H_cart @ dx_cart))
        dE_act = e_new - e_ha
        # Accept step if close or improves gradient norm significantly
        g_new_max = float(np.max(np.linalg.norm(g_new.reshape(n, 3), axis=1)))
        err_ratio = abs((dE_act - dE_pred) / max(abs(dE_pred), 1e-6))

        accept = True
        if abs(dE_act) > 0.05 and err_ratio > 2.5 and trust > min_trust_bohr * 1.1:
            accept = False

        if accept:
            dg = g_new - g_flat
            H_cart = bofill_update(H_cart, dx_cart, dg)
            x_bohr = x_try
            e_ha = e_new
            g_flat = g_new
            mf = mf_new
            dm = mf_new.make_rdm1()
            if err_ratio < 0.35 and max_d >= 0.85 * trust:
                trust = min(max_trust_bohr, trust * 1.35)
            elif err_ratio > 1.2:
                trust = max(min_trust_bohr, trust * 0.65)
            if best_ts_cand is None or g_new_max < best_ts_cand["g_max"]:
                best_ts_cand = {"x": x_bohr.copy(), "e": e_ha, "g_max": g_new_max}
        else:
            trust = max(min_trust_bohr, trust * 0.5)
            log(f"  [{label}] rejected step {step} (dE_act={dE_act:.5f}, dE_pred={dE_pred:.5f}), tr={trust:.3f}")

    # Final exact analytical Hessian & verification at converged geometry
    coords_final = (x_bohr * BOHR_TO_ANG).reshape(n, 3)
    hess_info, _ = analyze_hessian(mf, symbols, coords_final, rot_sym=1, is_ts=True)

    # If tiny extra spurious imaginary mode between -50 and 0 cm^-1, tighten slightly with 1 extra exact-Hessian PRFO pass
    if hess_info["n_imag"] != 1 and time_remaining() > 110 and (time.time() - t0) < wall_limit_s:
        log(f"  [{label}] final Hessian gave n_imag={hess_info['n_imag']} freqs[:4]={hess_info['freqs_cm1'][:4]}; doing 8-step polish")
        H_cart = np.asarray(mf.Hessian().kernel(), dtype=float).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        H_cart = 0.5 * (H_cart + H_cart.T)
        trust = min(trust, 0.08)
        for pstep in range(8):
            g_norm_max = float(np.max(np.linalg.norm(g_flat.reshape(n, 3), axis=1)))
            g_norm_rms = float(np.sqrt(np.mean(g_flat * g_flat)))
            if pstep > 0 and g_norm_max < 0.00045 and g_norm_rms < 0.00018:
                break
            evals, evecs, g_p = project_and_diag(x_bohr, H_cart, g_flat)
            i_ts = 0
            if prev_ts_mode_mw is not None:
                ov = np.abs(evecs.T @ prev_ts_mode_mw)
                best_ov = int(np.argmax(ov))
                if ov[best_ov] > 0.4 and evals[best_ov] < -1e-4:
                    i_ts = best_ov
            prev_ts_mode_mw = evecs[:, i_ts].copy()
            g_int = evecs.T @ g_p
            lam_p = solve_rfo_lambda(np.array([evals[i_ts]]), np.array([g_int[i_ts]]), maximize=True)
            mask = np.ones(len(evals), dtype=bool)
            mask[i_ts] = False
            lam_n = solve_rfo_lambda(evals[mask], g_int[mask], maximize=False)
            dx_int = np.zeros_like(evals)
            dx_int[i_ts] = -g_int[i_ts] / (evals[i_ts] - lam_p)
            dn = evals[mask] - lam_n
            dn = np.where(np.abs(dn) > 1e-6, dn, np.sign(dn + 1e-12) * 1e-6)
            dx_int[mask] = -g_int[mask] / dn
            dx_cart = (evecs @ dx_int) * inv_sqrt_m
            md = float(np.max(np.linalg.norm(dx_cart.reshape(n, 3), axis=1)))
            if md > trust:
                dx_cart *= trust / md
            x_try = x_bohr + dx_cart
            e_new, g_new_cart, mf_new = eval_eg(symbols, (x_try * BOHR_TO_ANG).reshape(n, 3), dm0=dm)
            g_new = g_new_cart.reshape(-1)
            H_cart = bofill_update(H_cart, dx_cart, g_new - g_flat)
            x_bohr, e_ha, g_flat, mf = x_try, e_new, g_new, mf_new
            dm = mf_new.make_rdm1()
        coords_final = (x_bohr * BOHR_TO_ANG).reshape(n, 3)
        hess_info, _ = analyze_hessian(mf, symbols, coords_final, rot_sym=1, is_ts=True)

    g_final_max = float(np.max(np.linalg.norm(g_flat.reshape(n, 3), axis=1)))
    verified_ts = (hess_info["n_imag"] == 1 and hess_info["min_freq_cm1"] <= -50.0)
    log(f"  [{label}] DONE verified={verified_ts} n_imag={hess_info['n_imag']} "
        f"min_freq={hess_info['min_freq_cm1']:.1f} cm^-1 gmax={g_final_max:.5f} dt={time.time()-t0:.1f}s")
    return {
        "symbols": symbols,
        "coords_A": [[round(float(v), 6) for v in row] for row in coords_final],
        "verified_1imag": verified_ts,
        "final_gmax_ha_bohr": round(g_final_max, 6),
        "n_hess_evals": n_hess,
        "opt_steps": len(history),
        "history": history,
        "hessian": hess_info,
        "wall_s": round(time.time() - t0, 2),
    }


def bidirectional_irc_check(
    symbols: List[str],
    ts_coords_ang: np.ndarray,
    imag_mode_cart: np.ndarray,
    disp_max_ang: float = 0.22,
    fmax: float = 0.010,
    max_steps: int = 55,
    label: str = "IRC",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Displace ±along imaginary mode and relax downhill to nearest valleys."""
    mode = np.array(imag_mode_cart, dtype=float)
    max_norm = float(np.max(np.linalg.norm(mode, axis=1)))
    if max_norm > 1e-12:
        mode = mode / max_norm
    results = []
    for sign, tag in [(+1.0, "plus"), (-1.0, "minus")]:
        c_init = ts_coords_ang + sign * disp_max_ang * mode
        c_opt, e_ha, fmax_f, n_ev, conv, mf = optimize_minimum(
            symbols, c_init, fmax=fmax, max_steps=max_steps, maxstep=0.14
        )
        log(f"  [{label} {tag}] E={e_ha:.7f} fmax={fmax_f:.4f} eV/A conv={conv} evals={n_ev}")
        results.append({
            "direction": tag,
            "coords": c_opt,
            "e_svp_ha": e_ha,
            "fmax_eV_A": fmax_f,
            "n_evals": n_ev,
            "converged": conv,
            "mf": mf,
        })
    return results[0], results[1]


# ---------------------------------------------------------------------------
# Analytical Cyclic Water-Bridge & Prebiotic Geometry Constructors
# ---------------------------------------------------------------------------
def rot_z(v: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def solve_2d_ring(target_dists: Dict[Tuple[int, int], float], init_pts: np.ndarray, fixed_idx: Tuple[int, ...] = (0, 1)) -> np.ndarray:
    """Quick 2D geometric distance-fit for cyclic heavy-atom scaffolds (< 1 ms)."""
    pts0 = init_pts.copy()
    free = [i for i in range(len(pts0)) if i not in fixed_idx]

    def loss(x):
        pts = pts0.copy()
        for k, idx in enumerate(free):
            pts[idx, 0] = x[2 * k]
            pts[idx, 1] = x[2 * k + 1]
        val = 0.0
        for (i, j), d0 in target_dists.items():
            d = np.linalg.norm(pts[i] - pts[j])
            val += (d - d0) ** 2
        # Mild area/repulsion to keep convex
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if (i, j) not in target_dists and (j, i) not in target_dists:
                    d = np.linalg.norm(pts[i] - pts[j])
                    if d < 2.2:
                        val += 2.0 * (2.2 - d) ** 2
        return val

    x0 = np.array([pts0[i, k] for i in free for k in (0, 1)])
    res = sp_minimize(loss, x0, method="BFGS")
    pts = pts0.copy()
    for k, idx in enumerate(free):
        pts[idx, 0] = res.x[2 * k]
        pts[idx, 1] = res.x[2 * k + 1]
    return pts


def place_bridge_h(p_a: np.ndarray, p_b: np.ndarray, frac: float = 0.50, out_bow: float = 0.05) -> np.ndarray:
    mid = (1.0 - frac) * p_a + frac * p_b
    v = p_b - p_a
    n = np.array([-v[1], v[0], 0.0])
    nl = np.linalg.norm(n)
    if nl > 1e-8:
        n /= nl
    return mid + out_bow * n


def place_spec_h(p_o: np.ndarray, p_prev: np.ndarray, p_next: np.ndarray, z_sign: float = 1.0, bond_len: float = 0.97) -> np.ndarray:
    bis = (p_o - p_prev) / np.linalg.norm(p_o - p_prev) + (p_o - p_next) / np.linalg.norm(p_o - p_next)
    if np.linalg.norm(bis) < 1e-6:
        bis = np.array([0.0, 1.0, 0.0])
    bis = bis / np.linalg.norm(bis)
    d = 0.68 * bis + 0.73 * np.array([0.0, 0.0, z_sign])
    d /= np.linalg.norm(d)
    return p_o + bond_len * d


def build_co2_water_bridge_ts(n_extra_w: int) -> Tuple[List[str], np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Build cyclic TS guess for CO2 + (1+n_extra_w) H2O -> H2CO3 + n_extra_w H2O.
    n_extra_w=1 -> 6-membered ring (C, O2, Ow2, Ow1) + 2 bridging H + spectator O1 & Hs.
    n_extra_w=2 -> 8-membered ring (C, O2, Ow2, Ow3, Ow1) + 3 bridging H.
    """
    if n_extra_w == 1:
        # Heavy atoms: 0=C, 1=O2, 2=Ow2, 3=Ow1
        init = np.array([[0.0, 0.0, 0.0], [1.26, 0.0, 0.0], [1.7, 2.35, 0.0], [-0.4, 1.55, 0.0]])
        dists = {(0, 1): 1.27, (1, 2): 2.40, (2, 3): 2.42, (3, 0): 1.58, (0, 2): 2.95, (1, 3): 2.45}
        ring = solve_2d_ring(dists, init)
        C, O2, Ow2, Ow1 = ring
        u_co2 = (O2 - C) / np.linalg.norm(O2 - C)
        u_cow = (Ow1 - C) / np.linalg.norm(Ow1 - C)
        bis = -(u_co2 + u_cow)
        bis /= np.linalg.norm(bis)
        O1 = C + 1.19 * bis

        H2b = place_bridge_h(Ow2, O2, frac=0.50, out_bow=-0.05)  # between O2 and Ow2
        H1b = place_bridge_h(Ow1, Ow2, frac=0.50, out_bow=-0.05) # between Ow1 and Ow2
        H2a = place_spec_h(Ow2, O2, Ow1, z_sign=+1.0)
        H1a = place_spec_h(Ow1, Ow2, C, z_sign=-1.0)

        syms = ["C", "O", "O", "O", "H", "H", "O", "H", "H"]
        coords = np.array([C, O1, O2, Ow1, H1a, H1b, Ow2, H2a, H2b])
        # Reaction coordinate seed: C-Ow1 forms, H1b goes Ow1->Ow2, H2b goes Ow2->O2
        seed = np.zeros_like(coords)
        seed[3] += (C - Ow1) / np.linalg.norm(C - Ow1) * 0.8
        seed[0] += (Ow1 - C) / np.linalg.norm(Ow1 - C) * 0.4
        seed[5] += (Ow2 - Ow1) / np.linalg.norm(Ow2 - Ow1) * 1.0
        seed[8] += (O2 - Ow2) / np.linalg.norm(O2 - Ow2) * 1.0
        meta = {"ring_atoms": [0, 2, 6, 3], "c_idx": 0, "o_carb_idx": 1, "o_acc_idx": 2, "o_nuc_idx": 3}
        return syms, coords, seed, meta
    elif n_extra_w == 2:
        # 5-heavy ring: 0=C, 1=O2, 2=Ow2, 3=Ow3, 4=Ow1
        init = np.array([
            [0.0, 0.0, 0.0], [1.26, 0.0, 0.0], [2.25, 2.15, 0.0],
            [0.35, 3.65, 0.0], [-0.85, 1.50, 0.0]
        ])
        dists = {(0, 1): 1.27, (1, 2): 2.43, (2, 3): 2.45, (3, 4): 2.45, (4, 0): 1.66, (0, 3): 3.60, (1, 4): 2.65}
        ring = solve_2d_ring(dists, init)
        # Gentle non-planar pucker for realistic 8-membered ring
        ring[2, 2] = 0.25
        ring[3, 2] = -0.25
        C, O2, Ow2, Ow3, Ow1 = ring
        bis = -((O2 - C) / np.linalg.norm(O2 - C) + (Ow1 - C) / np.linalg.norm(Ow1 - C))
        bis /= np.linalg.norm(bis)
        O1 = C + 1.19 * bis
        H1b = 0.50 * (Ow1 + Ow3)
        H3b = 0.50 * (Ow3 + Ow2)
        H2b = 0.50 * (Ow2 + O2)
        H1a = place_spec_h(Ow1, Ow3, C, z_sign=-1.0)
        H3a = place_spec_h(Ow3, Ow2, Ow1, z_sign=+1.0)
        H2a = place_spec_h(Ow2, O2, Ow3, z_sign=-1.0)
        syms = ["C", "O", "O", "O", "H", "H", "O", "H", "H", "O", "H", "H"]
        coords = np.array([C, O1, O2, Ow1, H1a, H1b, Ow3, H3a, H3b, Ow2, H2a, H2b])
        seed = np.zeros_like(coords)
        seed[3] += (C - Ow1) / np.linalg.norm(C - Ow1) * 0.8
        seed[5] += (Ow3 - Ow1) / np.linalg.norm(Ow3 - Ow1) * 1.0
        seed[8] += (Ow2 - Ow3) / np.linalg.norm(Ow2 - Ow3) * 1.0
        seed[11] += (O2 - Ow2) / np.linalg.norm(O2 - Ow2) * 1.0
        meta = {"c_idx": 0, "o_carb_idx": 1, "o_acc_idx": 2, "o_nuc_idx": 3}
        return syms, coords, seed, meta
    raise ValueError(n_extra_w)


def build_ch2o_water_bridge_ts(n_extra_w: int) -> Tuple[List[str], np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Build cyclic TS guess for CH2O + (1+n_extra_w) H2O -> CH2(OH)2 + n_extra_w H2O.
    """
    if n_extra_w == 1:
        init = np.array([[0.0, 0.0, 0.0], [1.31, 0.0, 0.0], [1.75, 2.32, 0.0], [-0.42, 1.54, 0.0]])
        dists = {(0, 1): 1.32, (1, 2): 2.38, (2, 3): 2.40, (3, 0): 1.58, (0, 2): 2.95, (1, 3): 2.48}
        ring = solve_2d_ring(dists, init)
        C, O2, Ow2, Ow1 = ring
        bis = -((O2 - C) / np.linalg.norm(O2 - C) + (Ow1 - C) / np.linalg.norm(Ow1 - C))
        bis /= np.linalg.norm(bis)
        d1 = 0.56 * bis + 0.83 * np.array([0.0, 0.0, +1.0]); d1 /= np.linalg.norm(d1)
        d2 = 0.56 * bis + 0.83 * np.array([0.0, 0.0, -1.0]); d2 /= np.linalg.norm(d2)
        Hc1 = C + 1.10 * d1
        Hc2 = C + 1.10 * d2
        H2b = place_bridge_h(Ow2, O2, frac=0.50, out_bow=-0.05)
        H1b = place_bridge_h(Ow1, Ow2, frac=0.50, out_bow=-0.05)
        H2a = place_spec_h(Ow2, O2, Ow1, z_sign=+1.0)
        H1a = place_spec_h(Ow1, Ow2, C, z_sign=-1.0)
        syms = ["C", "H", "H", "O", "O", "H", "H", "O", "H", "H"]
        coords = np.array([C, Hc1, Hc2, O2, Ow1, H1a, H1b, Ow2, H2a, H2b])
        seed = np.zeros_like(coords)
        seed[4] += (C - Ow1) / np.linalg.norm(C - Ow1) * 0.8
        seed[6] += (Ow2 - Ow1) / np.linalg.norm(Ow2 - Ow1) * 1.0
        seed[9] += (O2 - Ow2) / np.linalg.norm(O2 - Ow2) * 1.0
        meta = {"c_idx": 0, "o_acc_idx": 3, "o_nuc_idx": 4}
        return syms, coords, seed, meta
    elif n_extra_w == 2:
        init = np.array([
            [0.0, 0.0, 0.0], [1.31, 0.0, 0.0], [2.25, 2.15, 0.0],
            [0.35, 3.65, 0.0], [-0.85, 1.52, 0.0]
        ])
        dists = {(0, 1): 1.32, (1, 2): 2.42, (2, 3): 2.44, (3, 4): 2.44, (4, 0): 1.66, (0, 3): 3.60, (1, 4): 2.65}
        ring = solve_2d_ring(dists, init)
        ring[2, 2] = 0.25
        ring[3, 2] = -0.25
        C, O2, Ow2, Ow3, Ow1 = ring
        bis = -((O2 - C) / np.linalg.norm(O2 - C) + (Ow1 - C) / np.linalg.norm(Ow1 - C))
        bis /= np.linalg.norm(bis)
        d1 = 0.56 * bis + 0.83 * np.array([0.0, 0.0, +1.0]); d1 /= np.linalg.norm(d1)
        d2 = 0.56 * bis + 0.83 * np.array([0.0, 0.0, -1.0]); d2 /= np.linalg.norm(d2)
        Hc1 = C + 1.10 * d1
        Hc2 = C + 1.10 * d2
        H1b = 0.50 * (Ow1 + Ow3)
        H3b = 0.50 * (Ow3 + Ow2)
        H2b = 0.50 * (Ow2 + O2)
        H1a = place_spec_h(Ow1, Ow3, C, z_sign=-1.0)
        H3a = place_spec_h(Ow3, Ow2, Ow1, z_sign=+1.0)
        H2a = place_spec_h(Ow2, O2, Ow3, z_sign=-1.0)
        syms = ["C", "H", "H", "O", "O", "H", "H", "O", "H", "H", "O", "H", "H"]
        coords = np.array([C, Hc1, Hc2, O2, Ow1, H1a, H1b, Ow3, H3a, H3b, Ow2, H2a, H2b])
        seed = np.zeros_like(coords)
        seed[4] += (C - Ow1) / np.linalg.norm(C - Ow1) * 0.8
        seed[6] += (Ow3 - Ow1) / np.linalg.norm(Ow3 - Ow1) * 1.0
        seed[9] += (Ow2 - Ow3) / np.linalg.norm(Ow2 - Ow3) * 1.0
        seed[12] += (O2 - Ow2) / np.linalg.norm(O2 - Ow2) * 1.0
        meta = {"c_idx": 0, "o_acc_idx": 3, "o_nuc_idx": 4}
        return syms, coords, seed, meta
    raise ValueError(n_extra_w)


def build_r01_co2_h2_ts() -> Tuple[List[str], np.ndarray, np.ndarray, Dict[str, Any]]:
    """Concerted 4-center planar TS for CO2 + H2 -> HCOOH."""
    syms = ["C", "O", "O", "H", "H"]
    coords = np.array([
        [0.00, 0.00, 0.00],    # C
        [-1.18, -0.32, 0.00],  # O1 (=O)
        [1.24, -0.18, 0.00],   # O2 (accepts H2)
        [-0.08, 1.32, 0.00],   # H1 (adds to C)
        [1.02, 1.06, 0.00],    # H2 (adds to O2)
    ])
    seed = np.zeros_like(coords)
    seed[3] = [0.0, -1.0, 0.0]
    seed[4] = [0.25, -0.95, 0.0]
    seed[0] = [0.0, 0.4, 0.0]
    seed[2] = [0.0, 0.4, 0.0]
    return syms, coords, seed, {"c_idx": 0, "o_acc_idx": 2, "h_c_idx": 3, "h_o_idx": 4}


def build_hcn_w1_ts() -> Tuple[List[str], np.ndarray, np.ndarray, Dict[str, Any]]:
    """Cyclic 6-membered TS guess for HCN + 2 H2O -> HN=CHOH + H2O."""
    init = np.array([[0.0, 0.0, 0.0], [1.24, 0.0, 0.0], [1.75, 2.38, 0.0], [-0.45, 1.58, 0.0]])
    dists = {(0, 1): 1.24, (1, 2): 2.45, (2, 3): 2.42, (3, 0): 1.66, (0, 2): 3.00, (1, 3): 2.55}
    ring = solve_2d_ring(dists, init)
    C, N, Ow2, Ow1 = ring
    bis = -((N - C) / np.linalg.norm(N - C) + (Ow1 - C) / np.linalg.norm(Ow1 - C))
    bis /= np.linalg.norm(bis)
    Hc = C + 1.09 * bis
    H2b = place_bridge_h(Ow2, N, frac=0.50, out_bow=-0.05)
    H1b = place_bridge_h(Ow1, Ow2, frac=0.50, out_bow=-0.05)
    H2a = place_spec_h(Ow2, N, Ow1, z_sign=+1.0)
    H1a = place_spec_h(Ow1, Ow2, C, z_sign=-1.0)
    syms = ["C", "H", "N", "O", "H", "H", "O", "H", "H"]
    coords = np.array([C, Hc, N, Ow1, H1a, H1b, Ow2, H2a, H2b])
    seed = np.zeros_like(coords)
    seed[3] += (C - Ow1) / np.linalg.norm(C - Ow1) * 0.8
    seed[5] += (Ow2 - Ow1) / np.linalg.norm(Ow2 - Ow1) * 1.0
    seed[8] += (N - Ow2) / np.linalg.norm(N - Ow2) * 1.0
    return syms, coords, seed, {"c_idx": 0, "n_idx": 2, "o_nuc_idx": 3}


def build_r08_taut_ts() -> Tuple[List[str], np.ndarray, np.ndarray, Dict[str, Any]]:
    """Cyclic 6-membered TS guess for HN=CHOH + H2O -> HCONH2 + H2O."""
    init = np.array([[0.0, 0.0, 0.0], [1.31, 0.0, 0.0], [1.70, 2.38, 0.0], [-0.45, 1.24, 0.0]])
    dists = {(0, 1): 1.31, (1, 2): 2.42, (2, 3): 2.42, (3, 0): 1.30, (0, 2): 2.95, (1, 3): 2.28}
    ring = solve_2d_ring(dists, init)
    C, N, Ow, O = ring
    bis = -((N - C) / np.linalg.norm(N - C) + (O - C) / np.linalg.norm(O - C))
    bis /= np.linalg.norm(bis)
    Hc = C + 1.09 * bis
    Hn = N + 1.01 * ((N - C) / np.linalg.norm(N - C) * 0.75 + np.array([0.0, -0.65, 0.0]))
    H_ob = place_bridge_h(O, Ow, frac=0.50, out_bow=-0.04)
    H_wb = place_bridge_h(Ow, N, frac=0.50, out_bow=-0.04)
    H_wa = place_spec_h(Ow, N, O, z_sign=+1.0)
    syms = ["C", "H", "N", "H", "O", "H", "O", "H", "H"]
    coords = np.array([C, Hc, N, Hn, O, H_ob, Ow, H_wa, H_wb])
    seed = np.zeros_like(coords)
    seed[5] += (Ow - O) / np.linalg.norm(Ow - O) * 1.0
    seed[8] += (N - Ow) / np.linalg.norm(N - Ow) * 1.0
    return syms, coords, seed, {"c_idx": 0, "n_idx": 2, "o_idx": 4}


def build_monomer_library() -> Dict[str, Dict[str, Any]]:
    """Initial geometries (loads Rung 2 verified coordinates when available!)."""
    r2_mols = {}
    if RUNG2_FOOD_JSON.exists():
        d = json.loads(RUNG2_FOOD_JSON.read_text())
        r2_mols = d.get("molecules", {})

    def from_r2(name: str, fallback_syms: List[str], fallback_coords: List[List[float]], rot_sym: int = 1):
        if name in r2_mols and "coords_relaxed_A" in r2_mols[name]:
            raw = r2_mols[name]["coords_relaxed_A"]
            if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], dict):
                syms = [x["symbol"] for x in raw]
                coords = [[x["x"], x["y"], x["z"]] for x in raw]
                return {"symbols": syms, "coords": np.array(coords, dtype=float), "rot_sym": r2_mols[name].get("sigma_rot", rot_sym)}
            elif isinstance(raw, dict) and "symbols" in raw:
                return {"symbols": raw["symbols"], "coords": np.array(raw["coords"], dtype=float), "rot_sym": r2_mols[name].get("sigma_rot", rot_sym)}
            elif isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], list) and len(raw[0]) == 4:
                return {"symbols": [x[0] for x in raw], "coords": np.array([x[1:] for x in raw], dtype=float), "rot_sym": r2_mols[name].get("sigma_rot", rot_sym)}
        return {"symbols": fallback_syms, "coords": np.array(fallback_coords, dtype=float), "rot_sym": rot_sym}

    lib = {
        "H2": from_r2("H2", ["H", "H"], [[0, 0, 0], [0, 0, 0.74]], 2),
        "H2O": from_r2("H2O", ["O", "H", "H"], [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], 2),
        "CO": from_r2("CO", ["C", "O"], [[0, 0, 0], [0, 0, 1.13]], 1),
        "CO2": from_r2("CO2", ["C", "O", "O"], [[0, 0, 0], [0, 0, 1.16], [0, 0, -1.16]], 2),
        "HCN": from_r2("HCN", ["H", "C", "N"], [[0, 0, -1.07], [0, 0, 0], [0, 0, 1.15]], 1),
        "CH2O": from_r2("CH2O", ["C", "O", "H", "H"], [[0, 0, 0], [0, 0, 1.21], [0, 0.94, -0.58], [0, -0.94, -0.58]], 2),
        "HCOOH": from_r2("HCOOH", ["C", "O", "O", "H", "H"],
                         [[0.0, 0.0, 0.0], [-1.18, 0.25, 0.0], [1.14, 0.68, 0.0], [1.85, 0.01, 0.0], [-0.15, -1.09, 0.0]], 1),
        "H2CO3": from_r2("H2CO3", ["C", "O", "O", "O", "H", "H"],
                         [[0, 0, 0], [0, 1.21, 0], [1.15, -0.68, 0], [-1.15, -0.68, 0], [1.85, -0.02, 0], [-1.85, -0.02, 0]], 2),
        "CH2(OH)2": from_r2("CH2(OH)2", ["C", "O", "O", "H", "H", "H", "H"],
                            [[0, 0, 0], [1.18, 0.72, 0], [-1.18, 0.72, 0], [1.85, 0.02, 0.3], [-1.85, 0.02, -0.3], [0, -0.64, 0.89], [0, -0.64, -0.89]], 2),
        "HCONH2": from_r2("HCONH2", ["C", "O", "N", "H", "H", "H"],
                          [[0, 0, 0], [0, 1.22, 0], [1.16, -0.69, 0], [-0.95, -0.55, 0], [2.04, -0.20, 0], [1.15, -1.70, 0]], 1),
        # New intermediates not in Rung 2:
        "HNCHOH": {
            "symbols": ["C", "H", "N", "H", "O", "H"],
            "coords": np.array([
                [0.00, 0.00, 0.00], [-0.95, -0.55, 0.00],
                [1.14, -0.56, 0.00], [1.12, -1.58, 0.00],
                [-0.08, 1.33, 0.00], [0.81, 1.72, 0.00],
            ], dtype=float),
            "rot_sym": 1,
        },
        "HOCH2CN": {
            "symbols": ["C", "H", "H", "O", "H", "C", "N"],
            "coords": np.array([
                [0.00, 0.00, 0.00],
                [-0.55, -0.55, 0.89],
                [-0.55, -0.55, -0.89],
                [0.05, 1.39, 0.00],
                [0.98, 1.66, 0.00],
                [1.36, -0.56, 0.00],
                [2.43, -1.01, 0.00],
            ], dtype=float),
            "rot_sym": 1,
        },
    }
    return lib


# ---------------------------------------------------------------------------
# Reaction Complex Endpoint Builders (for pairs without TS yet)
# ---------------------------------------------------------------------------
def build_endpoint_guess(kind: str) -> Tuple[List[str], np.ndarray, str]:
    if kind == "R08_w1_RC":
        # HCN + 2 H2O H-bonded chain targeting C and N
        syms = ["C", "H", "N", "O", "H", "H", "O", "H", "H"]
        coords = np.array([
            [0.00, 0.00, 0.00], [-1.07, 0.00, 0.00], [1.16, 0.00, 0.00],
            [0.10, 2.85, 0.00], [-0.45, 3.63, 0.25], [1.02, 3.12, -0.10],
            [2.75, 2.45, -0.10], [3.32, 3.12, 0.30], [2.25, 1.62, -0.05],
        ])
        return syms, coords, "HCN·(H2O)2 encounter complex"
    if kind == "R08_w1_PC":
        # HN=CHOH + H2O H-bonded at N and OH
        syms = ["C", "H", "N", "O", "H", "H", "O", "H", "H"]
        coords = np.array([
            [0.00, 0.00, 0.00], [-1.04, -0.36, 0.00], [1.16, -0.49, 0.00],
            [0.09, 1.33, 0.00], [-0.82, 1.68, 0.15], [1.18, 3.05, 0.10],
            [2.85, 1.75, -0.05], [3.48, 2.42, 0.25], [2.00, 0.18, 0.02],
        ])
        # Wait: ensure water O(6)-H(5)-H(7) and imidic O(3)-H(4) N(2)-H(8) cleanly!
        # Cleaner atom order matching R08_w1_RC: C(0), Hc(1), N(2), Ow1(3), H1a(4), H1b(5), Ow2(6), H2a(7), H2b(8)
        coords = np.array([
            [0.00, 0.00, 0.00], [-0.95, -0.55, 0.00], [1.14, -0.55, 0.00],
            [-0.08, 1.34, 0.00], [-0.96, 1.72, 0.05], [1.46, 2.38, -0.05],
            [2.32, 1.94, 0.00], [3.02, 2.58, 0.15], [1.14, -1.56, 0.00],
        ])
        # Let's place Ow2 H-bonded to HO(3) and N(2) nicely:
        coords = np.array([
            [0.00, 0.00, 0.00],   # C
            [-0.95, -0.54, 0.00], # Hc
            [1.13, -0.58, 0.00],  # N
            [-0.08, 1.33, 0.00],  # O (from Ow1)
            [-0.99, 1.65, 0.10],  # H1a on O
            [1.42, 2.18, 0.00],   # H1b on Ow2 pointing toward O
            [2.16, 1.56, 0.00],   # Ow2
            [2.94, 2.12, 0.15],   # H2a on Ow2
            [1.82, 0.12, 0.00],   # H2b on N (Wait: imidic H on N should point toward Ow2!)
        ])
        # Fix H2b on N pointing toward Ow2:
        coords[8] = [1.80, 0.15, 0.00]
        coords[5] = [0.75, 1.85, 0.00]
        coords[6] = [2.45, 1.95, 0.00]
        coords[7] = [3.20, 2.55, 0.15]
        #Wait! Make H1b(5) bonded to Ow2(6) and H2b(8) bonded to N(2)!
        # Let's put HN=CHOH flat and H2O bridging N and OH cleanly:
        coords = np.array([
            [0.00, 0.00, 0.00],    # C
            [-0.96, -0.53, 0.00],  # Hc
            [1.12, -0.58, 0.00],   # N
            [-0.07, 1.34, 0.00],   # O (OH)
            [-0.92, 1.77, 0.05],   # H1a (HO-)
            [1.76, 1.65, 0.00],    # H1b (bonded to Ow2, H-bonds to O)
            [2.58, 1.15, 0.00],    # Ow2
            [3.42, 1.60, 0.10],    # H2a (bonded to Ow2)
            [1.85, 0.10, 0.00],    # H2b (bonded to N, H-bonds to Ow2)
        ])
        return syms, coords, "HN=CHOH·H2O product complex"
    if kind == "R08_taut_RC":
        # HN=CHOH + H2O (O-H points to Ow, Ow H points to N)
        syms = ["C", "H", "N", "H", "O", "H", "O", "H", "H"]
        coords = np.array([
            [0.00, 0.00, 0.00],    # C
            [-0.96, -0.52, 0.00],  # Hc
            [1.13, -0.57, 0.00],   # N
            [1.12, -1.59, 0.00],   # Hn
            [-0.07, 1.33, 0.00],   # O (OH)
            [0.77, 1.82, 0.00],    # H_ob (on O, H-bonds to Ow)
            [2.45, 2.08, 0.00],    # Ow
            [3.12, 2.75, 0.15],    # H_wa
            [2.16, 1.16, 0.00],    # H_wb (on Ow, H-bonds to N)
        ])
        return syms, coords, "HN=CHOH·H2O tautomer RC"
    if kind == "R08_taut_PC":
        # HCONH2 + H2O (C=O H-bonded to Ow, NH2 H-bonded to Ow)
        syms = ["C", "H", "N", "H", "O", "H", "O", "H", "H"]
        coords = np.array([
            [0.00, 0.00, 0.00],    # C
            [-0.96, -0.55, 0.00],  # Hc
            [1.16, -0.66, 0.00],   # N
            [1.15, -1.67, 0.00],   # Hn
            [-0.04, 1.23, 0.00],   # O (=O)
            [1.62, 2.08, 0.00],    # H_ob (on Ow, H-bonds to =O)
            [2.48, 2.38, 0.00],    # Ow
            [3.02, 3.10, 0.15],    # H_wa
            [2.04, -0.18, 0.00],   # H_wb (on N, H-bonds to Ow)
        ])
        return syms, coords, "HCONH2·H2O product complex"
    if kind == "R01_RC":
        syms = ["C", "O", "O", "H", "H"]
        coords = np.array([
            [0.00, 0.00, 0.00], [-1.16, 0.00, 0.00], [1.16, 0.00, 0.00],
            [0.00, 3.05, 0.00], [0.74, 3.05, 0.00],
        ])
        return syms, coords, "CO2·H2 encounter complex"
    if kind == "R01_PC":
        syms = ["C", "O", "O", "H", "H"]
        coords = np.array([
            [0.00, 0.00, 0.00], [-1.19, 0.18, 0.00], [1.08, 0.78, 0.00],
            [-0.12, -1.09, 0.00], [1.86, 0.19, 0.00],
        ])
        return syms, coords, "HCOOH (trans)"
    if kind == "R02_w1_RC":
        syms = ["C", "O", "O", "H", "H", "O", "H", "H"]
        coords = np.array([
            [0.00, 0.00, 0.00], [-1.13, 0.00, 0.00],
            [2.75, 0.90, 0.00], [2.25, 0.08, 0.00], [3.65, 0.65, 0.15],
            [2.45, 3.45, -0.10], [2.62, 2.52, -0.05], [3.08, 4.02, 0.25],
        ])
        return syms, coords, "CO·(H2O)2 encounter complex"
    if kind == "R02_w1_PC":
        syms = ["C", "O", "O", "H", "H", "O", "H", "H"]
        coords = np.array([
            [0.00, 0.00, 0.00], [-1.19, 0.18, 0.00], [1.08, 0.78, 0.00],
            [-0.12, -1.09, 0.00], [1.86, 0.19, 0.00],
            [3.15, -0.85, 0.00], [2.90, -1.78, 0.15], [4.09, -0.65, -0.15],
        ])
        return syms, coords, "HCOOH·H2O product complex"
    if kind == "R11_RC":
        # CH2O + HCN H-bonded (H-CN to O=CH2)
        syms = ["C", "O", "H", "H", "H", "C", "N"]
        coords = np.array([
            [0.00, 0.00, 0.00], [1.21, 0.00, 0.00], [-0.58, 0.94, 0.00], [-0.58, -0.94, 0.00],
            [3.15, 0.35, 0.00], [4.20, 0.55, 0.00], [5.33, 0.77, 0.00],
        ])
        return syms, coords, "CH2O·HCN encounter complex"
    if kind == "R11_PC":
        syms = ["C", "O", "H", "H", "H", "C", "N"]
        coords = np.array([
            [0.00, 0.00, 0.00], [0.05, 1.39, 0.00], [-0.55, -0.55, 0.89], [-0.55, -0.55, -0.89],
            [0.98, 1.66, 0.00], [1.36, -0.56, 0.00], [2.43, -1.01, 0.00],
        ])
        return syms, coords, "HOCH2CN (glycolonitrile)"
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Checkpoint Helper
# ---------------------------------------------------------------------------
def save_checkpoint(data: Dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data["elapsed_wall_s"] = round(time.time() - START_TIME, 2)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(OUT_JSON)


def eval_complex(name: str, syms: List[str], init_coords: np.ndarray, rot_sym: int = 1,
                 fmax: float = 0.008, max_steps: int = 60, do_tzvp: bool = True,
                 already_opt_mf: Any = None, already_opt_coords: Optional[np.ndarray] = None) -> Dict[str, Any]:
    t0 = time.time()
    if already_opt_mf is not None and already_opt_coords is not None:
        coords_opt, mf, fmax_f, n_ev, conv = already_opt_coords, already_opt_mf, 0.0, 0, True
    else:
        coords_opt, e_ha, fmax_f, n_ev, conv, mf = optimize_minimum(
            syms, init_coords, fmax=fmax, max_steps=max_steps, maxstep=0.12
        )
    hess, _ = analyze_hessian(mf, syms, coords_opt, rot_sym=rot_sym, is_ts=False)
    # If soft spurious imaginary mode from slightly loose convergence, tighten & re-Hessian once
    if hess["n_imag"] > 0 and time_remaining() > 100:
        log(f"  [{name}] n_imag={hess['n_imag']} min={hess['min_freq_cm1']:.1f}; nudging & tightening fmax=0.003")
        coords_opt2, e_ha2, fmax_f, n_ev2, conv2, mf2 = optimize_minimum(
            syms, coords_opt, fmax=0.003, max_steps=45, maxstep=0.06
        )
        hess2, _ = analyze_hessian(mf2, syms, coords_opt2, rot_sym=rot_sym, is_ts=False)
        if hess2["n_imag"] < hess["n_imag"] or (hess2["n_imag"] == 0):
            coords_opt, mf, hess, conv = coords_opt2, mf2, hess2, conv2
            n_ev += n_ev2
        # If STILL 1 tiny mode between -35 and 0 cm^-1, try displacing 0.08 A along lowest mode? Quick 1-try
        if hess["n_imag"] > 0 and time_remaining() > 120:
            hess_4d = mf.Hessian().kernel()
            _, _, _, freqs_p, cmodes = mw_modes_from_hessian(hess_4d, coords_opt, syms)
            if freqs_p[0] < 0:
                disp = cmodes[:, 0].reshape(len(syms), 3)
                disp = disp / max(np.max(np.linalg.norm(disp, axis=1)), 1e-12)
                c_kick = coords_opt + 0.14 * disp
                c3, _, fmax3, n_ev3, conv3, mf3 = optimize_minimum(
                    syms, c_kick, fmax=0.003, max_steps=45, maxstep=0.08
                )
                h3, _ = analyze_hessian(mf3, syms, c3, rot_sym=rot_sym, is_ts=False)
                if h3["n_imag"] < hess["n_imag"] or h3["e_svp_ha"] < hess["e_svp_ha"] - 1e-5:
                    coords_opt, mf, hess, fmax_f, conv = c3, mf3, h3, fmax3, conv3
                    n_ev += n_ev3

    tzvp = sp_energy_tzvp(syms, coords_opt) if do_tzvp else None
    g_tot_tzvp_sp_298 = (tzvp["e_tzvp_ha"] + hess["rrho_298K"]["g_corr_1atm_ha"]) if tzvp else None
    g_tot_tzvp_sp_353 = (tzvp["e_tzvp_ha"] + hess["rrho_353K"]["g_corr_1atm_ha"]) if tzvp else None
    log(f"  [{name}] MIN verified={hess['n_imag']==0} n_imag={hess['n_imag']} "
        f"min_nu={hess['min_freq_cm1']:.1f} E_svp={hess['e_svp_ha']:.6f} "
        f"E_tzvp={tzvp['e_tzvp_ha'] if tzvp else 0:.6f} dt={time.time()-t0:.1f}s")
    return {
        "name": name,
        "symbols": syms,
        "charge": 0,
        "spin": 0,
        "rot_sym": rot_sym,
        "coords_A": [[round(float(v), 6) for v in row] for row in coords_opt],
        "converged": conv,
        "fmax_eV_A": round(fmax_f, 5),
        "n_opt_evals": n_ev,
        "verified_0imag": (hess["n_imag"] == 0),
        "hessian": hess,
        "tzvp_sp": tzvp,
        "g_tot_svp_1atm_298K_ha": hess["rrho_298K"]["g_tot_1atm_ha"],
        "g_tot_tzvp_sp_1atm_298K_ha": g_tot_tzvp_sp_298,
        "g_tot_tzvp_sp_1atm_353K_ha": g_tot_tzvp_sp_353,
        "wall_s": round(time.time() - t0, 2),
    }


def summarize_barrier(ts_res: Dict[str, Any], rc: Dict[str, Any], pc: Dict[str, Any],
                      monomers: Dict[str, Dict[str, Any]], r_mols: List[str], n_h2o_react: int) -> Dict[str, Any]:
    e_ts_svp = ts_res["hessian"]["e_svp_ha"]
    e_rc_svp = rc["hessian"]["e_svp_ha"]
    e_pc_svp = pc["hessian"]["e_svp_ha"]
    e_ts_tz = ts_res["tzvp_sp"]["e_tzvp_ha"]
    e_rc_tz = rc["tzvp_sp"]["e_tzvp_ha"]
    e_pc_tz = pc["tzvp_sp"]["e_tzvp_ha"]

    g_ts_svp = ts_res["hessian"]["rrho_298K"]["g_tot_1atm_ha"]
    g_rc_svp = rc["g_tot_svp_1atm_298K_ha"]
    g_pc_svp = pc["g_tot_svp_1atm_298K_ha"]
    g_ts_tz = e_ts_tz + ts_res["hessian"]["rrho_298K"]["g_corr_1atm_ha"]
    g_rc_tz = rc["g_tot_tzvp_sp_1atm_298K_ha"]
    g_pc_tz = pc["g_tot_tzvp_sp_1atm_298K_ha"]

    g_ts_tz_353 = e_ts_tz + ts_res["hessian"]["rrho_353K"]["g_corr_1atm_ha"]
    g_rc_tz_353 = rc["g_tot_tzvp_sp_1atm_353K_ha"]

    # Complex-referenced (unimolecular inside encounter complex)
    dE_dag_c_svp = (e_ts_svp - e_rc_svp) * HA_TO_KCAL
    dE_dag_c_tz = (e_ts_tz - e_rc_tz) * HA_TO_KCAL
    dG_dag_c_svp = (g_ts_svp - g_rc_svp) * HA_TO_KCAL
    dG_dag_c_tz = (g_ts_tz - g_rc_tz) * HA_TO_KCAL
    dG_dag_c_tz_353 = (g_ts_tz_353 - g_rc_tz_353) * HA_TO_KCAL
    dG_rxn_c_tz = (g_pc_tz - g_rc_tz) * HA_TO_KCAL

    # Separated-monomer reference (with 1 atm -> 1 M and 55.5 M water corrections!)
    sep_ok = all(m in monomers for m in r_mols)
    sep_info = {}
    if sep_ok:
        sum_e_sep_svp = sum(monomers[m]["hessian"]["e_svp_ha"] for m in r_mols)
        sum_e_sep_tz = sum(monomers[m]["tzvp_sp"]["e_tzvp_ha"] for m in r_mols)
        sum_g_sep_tz = sum(monomers[m]["g_tot_tzvp_sp_1atm_298K_ha"] for m in r_mols)
        dg_std = ts_res["hessian"]["rrho_298K"]["dg_1atm_to_1m_kcal"]  # ~1.894 kcal/mol
        dn_1atm_1m = 1 - len(r_mols)  # negative when bringing multiple monomers together -> adds entropy penalty!
        # Correction for reactants at 1M and water at 55.5M (TS at 1M -> dG(1M) = dG(1atm) + (1 - N_r)*1.894)
        dG_1M = (g_ts_tz - sum_g_sep_tz) * HA_TO_KCAL + dn_1atm_1m * dg_std
        # Shift reacting waters to 55.5 M and non-water reactants to 0.1 M if desired:
        # Pure 55.5 M water shift: - n_h2o_react * R T ln(55.5)
        dg_water_55 = -n_h2o_react * R_KCAL_MOL_K * T_REF_K * math.log(WATER_MOLARITY)
        dG_55M_H2O_1M_sub = dG_1M + dg_water_55
        sep_info = {
            "reactant_monomers": r_mols,
            "dE_dag_sep_svp_kcal": round((e_ts_svp - sum_e_sep_svp) * HA_TO_KCAL, 2),
            "dE_dag_sep_tzvp_sp_kcal": round((e_ts_tz - sum_e_sep_tz) * HA_TO_KCAL, 2),
            "dG_dag_sep_1M_tzvp_sp_298K_kcal": round(dG_1M, 2),
            "dG_dag_sep_55p5M_H2O_1M_sub_298K_kcal": round(dG_55M_H2O_1M_sub, 2),
            "eyring_sep_55p5M_H2O_298K": eyring_rate_and_halflife(
                dG_55M_H2O_1M_sub, T_REF_K, wigner_kappa(ts_res["hessian"]["min_freq_cm1"], T_REF_K)
            ),
        }

    k_w_298 = wigner_kappa(ts_res["hessian"]["min_freq_cm1"], T_REF_K)
    k_w_353 = wigner_kappa(ts_res["hessian"]["min_freq_cm1"], T_VENT_K)

    return {
        "dE_dag_complex_svp_kcal": round(dE_dag_c_svp, 2),
        "dE_dag_complex_tzvp_sp_kcal": round(dE_dag_c_tz, 2),
        "dG_dag_complex_svp_298K_kcal": round(dG_dag_c_svp, 2),
        "dG_dag_complex_tzvp_sp_298K_kcal": round(dG_dag_c_tz, 2),
        "dG_dag_complex_tzvp_sp_353K_kcal": round(dG_dag_c_tz_353, 2),
        "dG_rxn_complex_tzvp_sp_298K_kcal": round(dG_rxn_c_tz, 2),
        "dE_rev_complex_tzvp_sp_kcal": round((e_ts_tz - e_pc_tz) * HA_TO_KCAL, 2),
        "dG_rev_complex_tzvp_sp_298K_kcal": round((g_ts_tz - g_pc_tz) * HA_TO_KCAL, 2),
        "imag_freq_cm1": ts_res["hessian"]["min_freq_cm1"],
        "eyring_complex_298K_wigner": eyring_rate_and_halflife(dG_dag_c_tz, T_REF_K, k_w_298),
        "eyring_complex_298K_classical": eyring_rate_and_halflife(dG_dag_c_tz, T_REF_K, 1.0),
        "eyring_complex_353K_wigner": eyring_rate_and_halflife(dG_dag_c_tz_353, T_VENT_K, k_w_353),
        "separated_monomer_barrier": sep_info,
    }


# ---------------------------------------------------------------------------
# Connectivity Characterization (Bond Changes Along IRC)
# ---------------------------------------------------------------------------
def bond_fingerprint(symbols: List[str], coords: np.ndarray, key_pairs: List[Tuple[int, int, str]]) -> Dict[str, float]:
    return {lbl: round(dist(coords, i, j), 3) for i, j, lbl in key_pairs}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log("=== Rung 3 Sprint 1 [SME-3]: Relay Scaffolds & Prebiotic Competing Hills ===")
    log(f"ROOT={ROOT}")

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "rung": 3,
        "sprint": 1,
        "expert_id": "prebiotic_tar_chemist",
        "cycle_id": "exp20_rung3_quantum_hill_referee_marathon",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "method": {
            "opt_hess_irc": "RI-B3LYP/def2-SVP + IEF-PCM (eps=78.4, lebedev_order=11), grid_level=3, symmetry=False",
            "sp_upgrade": "RI-B3LYP/def2-TZVP + IEF-PCM (eps=78.4, lebedev_order=11), grid_level=3, symmetry=False",
            "threads": 1,
            "temperature_K": T_REF_K,
            "vent_temperature_K": T_VENT_K,
            "note": "Wigner kappa values are quick previews; full Eckart/KIE handled by SME-2.",
        },
        "monomers": {},
        "reaction_pairs": {},
        "transition_states": {},
        "summary": {},
    }

    # ------------------------------------------------------------------
    # STAGE 1: Verify tiny monomers (needed for separated-monomer refs!)
    # ------------------------------------------------------------------
    log("STAGE 1: Monomers (B3LYP/def2-SVP IEF-PCM Hessians + def2-TZVP SP)")
    mon_lib = build_monomer_library()
    for name in ["H2", "H2O", "CO", "CO2", "HCN", "CH2O", "HCOOH", "H2CO3", "CH2(OH)2", "HNCHOH", "HCONH2", "HOCH2CN"]:
        if time_remaining() < 350:
            log(f"Skipping monomer {name} due to time budget")
            break
        spec = mon_lib[name]
        report["monomers"][name] = eval_complex(
            f"mon_{name}", spec["symbols"], spec["coords"], rot_sym=spec["rot_sym"],
            fmax=0.006, max_steps=35, do_tzvp=True
        )
    save_checkpoint(report)

    # ------------------------------------------------------------------
    # STAGE 2: Priority Cyclic Water-Bridge & Prebiotic TS Hunts!
    # For each TS found, bidirectional IRC gives RC & PC directly ->
    # tighten & run analytical Hessian (N_imag==0) + def2-TZVP SP!
    # ------------------------------------------------------------------
    ts_plan = [
        {
            "ts_id": "TS_R07_w1",
            "rxn_id": "R07_w1",
            "equation": "CO2 + 2 H2O -> H2CO3 + H2O",
            "ring": "6-membered (+1 catalytic H2O)",
            "builder": lambda: build_co2_water_bridge_ts(1),
            "r_mols": ["CO2", "H2O", "H2O"],
            "p_mols": ["H2CO3", "H2O"],
            "n_h2o_react": 2,
            "key_bonds": [(0, 3, "C-Ow1"), (0, 2, "C-O2"), (3, 5, "Ow1-H1b"), (6, 5, "Ow2-H1b"), (6, 8, "Ow2-H2b"), (2, 8, "O2-H2b")],
            "rc_key": "C-Ow1",
            "wall_s": 130.0,
        },
        {
            "ts_id": "TS_R10_w1",
            "rxn_id": "R10_w1",
            "equation": "CH2O + 2 H2O -> CH2(OH)2 + H2O",
            "ring": "6-membered (+1 catalytic H2O)",
            "builder": lambda: build_ch2o_water_bridge_ts(1),
            "r_mols": ["CH2O", "H2O", "H2O"],
            "p_mols": ["CH2(OH)2", "H2O"],
            "n_h2o_react": 2,
            "key_bonds": [(0, 4, "C-Ow1"), (0, 3, "C-O2"), (4, 6, "Ow1-H1b"), (7, 6, "Ow2-H1b"), (7, 9, "Ow2-H2b"), (3, 9, "O2-H2b")],
            "rc_key": "C-Ow1",
            "wall_s": 130.0,
        },
        {
            "ts_id": "TS_R01_CO2_H2",
            "rxn_id": "R01_uncat",
            "equation": "CO2 + H2 -> HCOOH",
            "ring": "4-center concerted H-H cleavage",
            "builder": build_r01_co2_h2_ts,
            "r_mols": ["CO2", "H2"],
            "p_mols": ["HCOOH"],
            "n_h2o_react": 0,
            "key_bonds": [(0, 3, "C-H1"), (2, 4, "O2-H2"), (3, 4, "H1-H2"), (0, 2, "C-O2")],
            "rc_key": "C-H1",
            "wall_s": 90.0,
        },
        {
            "ts_id": "TS_R07_w2",
            "rxn_id": "R07_w2",
            "equation": "CO2 + 3 H2O -> H2CO3 + 2 H2O",
            "ring": "8-membered (+2 catalytic H2O)",
            "builder": lambda: build_co2_water_bridge_ts(2),
            "r_mols": ["CO2", "H2O", "H2O", "H2O"],
            "p_mols": ["H2CO3", "H2O", "H2O"],
            "n_h2o_react": 3,
            "key_bonds": [(0, 3, "C-Ow1"), (0, 2, "C-O2"), (3, 5, "Ow1-H1b"), (6, 5, "Ow3-H1b"), (6, 8, "Ow3-H3b"), (9, 8, "Ow2-H3b"), (9, 11, "Ow2-H2b"), (2, 11, "O2-H2b")],
            "rc_key": "C-Ow1",
            "wall_s": 160.0,
        },
        {
            "ts_id": "TS_R10_w2",
            "rxn_id": "R10_w2",
            "equation": "CH2O + 3 H2O -> CH2(OH)2 + 2 H2O",
            "ring": "8-membered (+2 catalytic H2O)",
            "builder": lambda: build_ch2o_water_bridge_ts(2),
            "r_mols": ["CH2O", "H2O", "H2O", "H2O"],
            "p_mols": ["CH2(OH)2", "H2O", "H2O"],
            "n_h2o_react": 3,
            "key_bonds": [(0, 4, "C-Ow1"), (0, 3, "C-O2"), (4, 6, "Ow1-H1b"), (7, 6, "Ow3-H1b"), (7, 9, "Ow3-H3b"), (10, 9, "Ow2-H3b"), (10, 12, "Ow2-H2b"), (3, 12, "O2-H2b")],
            "rc_key": "C-Ow1",
            "wall_s": 160.0,
        },
    ]

    log("STAGE 2: Priority Cyclic Water-Bridge & Prebiotic Transition States")
    for item in ts_plan:
        if time_remaining() < 120:
            log(f"Skipping TS {item['ts_id']} (only {time_remaining():.0f}s left)")
            break
        ts_id = item["ts_id"]
        rxn_id = item["rxn_id"]
        log(f"--- Hunting {ts_id}: {item['equation']} ---")
        syms, init_c, seed, meta = item["builder"]()
        try:
            ts_res = prfo_search(
                syms, init_c, seed_vec_cart=seed,
                max_steps=30, grad_max_tol=0.0010, grad_rms_tol=0.00035,
                init_trust_bohr=0.16, max_trust_bohr=0.22,
                rehess_every=7, label=ts_id, wall_limit_s=min(item["wall_s"], time_remaining() - 95),
            )
            tz_ts = sp_energy_tzvp(syms, np.array(ts_res["coords_A"]))
            ts_res["tzvp_sp"] = tz_ts
            ts_res["equation"] = item["equation"]
            ts_res["ring_type"] = item["ring"]
            ts_res["key_bonds_A"] = bond_fingerprint(syms, np.array(ts_res["coords_A"]), item["key_bonds"])
            report["transition_states"][ts_id] = ts_res

            # Bidirectional IRC from TS -> yields verified RC and PC!
            if ts_res["verified_1imag"] and time_remaining() > 100:
                p_end, m_end = bidirectional_irc_check(
                    syms, np.array(ts_res["coords_A"]), np.array(ts_res["hessian"]["imag_mode_cart"]),
                    disp_max_ang=0.22, fmax=0.012, max_steps=50, label=ts_id,
                )
                fp_p = bond_fingerprint(syms, p_end["coords"], item["key_bonds"])
                fp_m = bond_fingerprint(syms, m_end["coords"], item["key_bonds"])
                # Identify which side is reactant (longer C-Ow1 or C-H1) vs product (shorter!)
                rc_k = item["rc_key"]
                if fp_p[rc_k] >= fp_m[rc_k]:
                    rc_raw, pc_raw, fp_rc, fp_pc = p_end, m_end, fp_p, fp_m
                else:
                    rc_raw, pc_raw, fp_rc, fp_pc = m_end, p_end, fp_m, fp_p
                connected = (fp_rc[rc_k] - fp_pc[rc_k]) > 0.35
                log(f"  [{ts_id}] IRC bond {rc_k}: RC={fp_rc[rc_k]:.3f} A, TS={ts_res['key_bonds_A'][rc_k]:.3f} A, "
                    f"PC={fp_pc[rc_k]:.3f} A | connected={connected}")

                rc_v = eval_complex(f"{rxn_id}_RC", syms, rc_raw["coords"], rot_sym=1, fmax=0.006, max_steps=35, do_tzvp=True)
                pc_v = eval_complex(f"{rxn_id}_PC", syms, pc_raw["coords"], rot_sym=1, fmax=0.006, max_steps=35, do_tzvp=True)

                bal = check_balance(syms, syms, 0, 0)
                barrier = summarize_barrier(ts_res, rc_v, pc_v, report["monomers"], item["r_mols"], item["n_h2o_react"])
                ts_res["irc_connected"] = connected
                ts_res["irc_bond_progression"] = {"rc": fp_rc, "ts": ts_res["key_bonds_A"], "pc": fp_pc}
                ts_res["barriers"] = barrier
                ts_res["atom_charge_balance"] = bal

                report["reaction_pairs"][rxn_id] = {
                    "rxn_id": rxn_id,
                    "equation": item["equation"],
                    "ring_type": item["ring"],
                    "atom_charge_balance": bal,
                    "rc": rc_v,
                    "pc": pc_v,
                    "dE_rxn_complex_svp_kcal": round((pc_v["hessian"]["e_svp_ha"] - rc_v["hessian"]["e_svp_ha"]) * HA_TO_KCAL, 2),
                    "dE_rxn_complex_tzvp_sp_kcal": round((pc_v["tzvp_sp"]["e_tzvp_ha"] - rc_v["tzvp_sp"]["e_tzvp_ha"]) * HA_TO_KCAL, 2),
                    "dG_rxn_complex_tzvp_sp_298K_kcal": round((pc_v["g_tot_tzvp_sp_1atm_298K_ha"] - rc_v["g_tot_tzvp_sp_1atm_298K_ha"]) * HA_TO_KCAL, 2),
                    "both_valleys_0imag": (rc_v["verified_0imag"] and pc_v["verified_0imag"]),
                    "linked_ts_id": ts_id,
                    "irc_connected": connected,
                }
        except Exception as exc:
            log(f"  [{ts_id}] FAILED: {exc}")
            report["transition_states"][ts_id] = {"error": str(exc), "verified_1imag": False}
        save_checkpoint(report)

    # ------------------------------------------------------------------
    # STAGE 3: Remaining Reaction Complex Pairs (R08_w1, R08_taut, R02_w1, R11_strecker_pre, plus fallbacks!)
    # ------------------------------------------------------------------
    log("STAGE 3: Verifying Remaining Atom-Balanced Prebiotic Reaction Complex Pairs")
    remaining_pairs = [
        ("R08_w1", "HCN + 2 H2O -> HN=CHOH + H2O", "R08_w1_RC", "R08_w1_PC", "6-membered (+1 H2O hydrolysis step 1)"),
        ("R08_taut", "HN=CHOH + H2O -> HCONH2 + H2O", "R08_taut_RC", "R08_taut_PC", "6-membered (+1 H2O tautomerization step 2)"),
        ("R02_w1", "CO + 2 H2O -> HCOOH + H2O", "R02_w1_RC", "R02_w1_PC", "CO hydration (+1 catalytic H2O)"),
        ("R11_strecker_pre", "CH2O + HCN -> HOCH2CN", "R11_RC", "R11_PC", "Strecker C-C condensation vs R10 hydration"),
        ("R01_uncat", "CO2 + H2 -> HCOOH", "R01_RC", "R01_PC", "4-center concerted H-H cleavage"),
    ]
    # Also ensure fallback endpoints if any TS in Stage 2 didn't produce RC/PC
    for rxn_id, eq, rc_k, pc_k, rtype in remaining_pairs:
        if rxn_id in report["reaction_pairs"] and report["reaction_pairs"][rxn_id].get("both_valleys_0imag"):
            continue
        if time_remaining() < 45:
            log(f"Stopping Stage 3 before {rxn_id} (time left {time_remaining():.0f}s)")
            break
        log(f"--- Complex Pair {rxn_id}: {eq} ---")
        try:
            rs, rc0, _ = build_endpoint_guess(rc_k)
            ps, pc0, _ = build_endpoint_guess(pc_k)
            bal = check_balance(rs, ps, 0, 0)
            rc_v = eval_complex(f"{rxn_id}_RC", rs, rc0, rot_sym=1, fmax=0.006, max_steps=50, do_tzvp=True)
            pc_v = eval_complex(f"{rxn_id}_PC", ps, pc0, rot_sym=1, fmax=0.006, max_steps=50, do_tzvp=True)
            report["reaction_pairs"][rxn_id] = {
                "rxn_id": rxn_id,
                "equation": eq,
                "ring_type": rtype,
                "atom_charge_balance": bal,
                "rc": rc_v,
                "pc": pc_v,
                "dE_rxn_complex_svp_kcal": round((pc_v["hessian"]["e_svp_ha"] - rc_v["hessian"]["e_svp_ha"]) * HA_TO_KCAL, 2),
                "dE_rxn_complex_tzvp_sp_kcal": round((pc_v["tzvp_sp"]["e_tzvp_ha"] - rc_v["tzvp_sp"]["e_tzvp_ha"]) * HA_TO_KCAL, 2),
                "dG_rxn_complex_tzvp_sp_298K_kcal": round((pc_v["g_tot_tzvp_sp_1atm_298K_ha"] - rc_v["g_tot_tzvp_sp_1atm_298K_ha"]) * HA_TO_KCAL, 2),
                "both_valleys_0imag": (rc_v["verified_0imag"] and pc_v["verified_0imag"]),
                "linked_ts_id": None,
                "irc_connected": None,
            }
        except Exception as exc:
            log(f"  [{rxn_id}] FAILED: {exc}")
            report["reaction_pairs"][rxn_id] = {"rxn_id": rxn_id, "error": str(exc), "both_valleys_0imag": False}
        save_checkpoint(report)

    # Fallback R07/R10 complex pairs if any Stage 2 TS failed to finish IRC
    # ------------------------------------------------------------------
    # STAGE 4: Bonus TSs if wall-clock budget remains! (R08_w1, R08_taut)
    # ------------------------------------------------------------------
    bonus_ts = [
        {
            "ts_id": "TS_R08_w1",
            "rxn_id": "R08_w1",
            "equation": "HCN + 2 H2O -> HN=CHOH + H2O",
            "ring": "6-membered (+1 catalytic H2O)",
            "builder": build_hcn_w1_ts,
            "r_mols": ["HCN", "H2O", "H2O"],
            "n_h2o_react": 2,
            "key_bonds": [(0, 3, "C-Ow1"), (0, 2, "C-N"), (3, 5, "Ow1-H1b"), (6, 5, "Ow2-H1b"), (6, 8, "Ow2-H2b"), (2, 8, "N-H2b")],
            "rc_key": "C-Ow1",
            "wall_s": 110.0,
        },
        {
            "ts_id": "TS_R08_taut",
            "rxn_id": "R08_taut",
            "equation": "HN=CHOH + H2O -> HCONH2 + H2O",
            "ring": "6-membered (+1 catalytic H2O)",
            "builder": build_r08_taut_ts,
            "r_mols": ["HNCHOH", "H2O"],
            "n_h2o_react": 1,
            "key_bonds": [(0, 4, "C-O"), (0, 2, "C-N"), (4, 5, "O-Hob"), (6, 5, "Ow-Hob"), (6, 8, "Ow-Hwb"), (2, 8, "N-Hwb")],
            "rc_key": "O-Hob",
            "wall_s": 110.0,
        },
    ]
    for item in bonus_ts:
        if time_remaining() < 150:
            break
        ts_id = item["ts_id"]
        rxn_id = item["rxn_id"]
        if rxn_id not in report["reaction_pairs"] or not report["reaction_pairs"][rxn_id].get("both_valleys_0imag"):
            continue
        log(f"--- BONUS TS {ts_id}: {item['equation']} (time left {time_remaining():.0f}s) ---")
        try:
            syms, init_c, seed, _ = item["builder"]()
            ts_res = prfo_search(
                syms, init_c, seed_vec_cart=seed,
                max_steps=26, grad_max_tol=0.0010, grad_rms_tol=0.00035,
                init_trust_bohr=0.16, max_trust_bohr=0.22,
                rehess_every=7, label=ts_id, wall_limit_s=min(item["wall_s"], time_remaining() - 90),
            )
            tz_ts = sp_energy_tzvp(syms, np.array(ts_res["coords_A"]))
            ts_res["tzvp_sp"] = tz_ts
            ts_res["equation"] = item["equation"]
            ts_res["ring_type"] = item["ring"]
            ts_res["key_bonds_A"] = bond_fingerprint(syms, np.array(ts_res["coords_A"]), item["key_bonds"])
            if ts_res["verified_1imag"] and time_remaining() > 75:
                p_end, m_end = bidirectional_irc_check(
                    syms, np.array(ts_res["coords_A"]), np.array(ts_res["hessian"]["imag_mode_cart"]),
                    disp_max_ang=0.22, fmax=0.015, max_steps=40, label=ts_id,
                )
                fp_p = bond_fingerprint(syms, p_end["coords"], item["key_bonds"])
                fp_m = bond_fingerprint(syms, m_end["coords"], item["key_bonds"])
                rk = item["rc_key"]
                ts_res["irc_bond_progression"] = {"plus": fp_p, "ts": ts_res["key_bonds_A"], "minus": fp_m}
                if rk == "O-Hob":
                    ts_res["irc_connected"] = abs(fp_p[rk] - fp_m[rk]) > 0.35
                else:
                    ts_res["irc_connected"] = abs(fp_p[rk] - fp_m[rk]) > 0.35
            pair = report["reaction_pairs"][rxn_id]
            ts_res["barriers"] = summarize_barrier(ts_res, pair["rc"], pair["pc"], report["monomers"], item["r_mols"], item["n_h2o_react"])
            report["transition_states"][ts_id] = ts_res
            pair["linked_ts_id"] = ts_id
            pair["irc_connected"] = ts_res.get("irc_connected")
        except Exception as exc:
            log(f"  [{ts_id}] FAILED: {exc}")
            report["transition_states"][ts_id] = {"error": str(exc), "verified_1imag": False}
        save_checkpoint(report)

    # ------------------------------------------------------------------
    # Summary Block
    # ------------------------------------------------------------------
    n_mon_ok = sum(1 for v in report["monomers"].values() if v.get("verified_0imag"))
    n_pairs_ok = sum(1 for v in report["reaction_pairs"].values() if v.get("both_valleys_0imag"))
    n_ts_ok = sum(1 for v in report["transition_states"].values() if v.get("verified_1imag"))
    n_ts_irc = sum(1 for v in report["transition_states"].values() if v.get("verified_1imag") and v.get("irc_connected"))
    bal_errs = sum(1 for v in report["reaction_pairs"].values()
                   if not v.get("atom_charge_balance", {}).get("balanced", False))
    report["summary"] = {
        "monomers_verified_0imag": n_mon_ok,
        "monomers_total": len(report["monomers"]),
        "reaction_pairs_both_0imag": n_pairs_ok,
        "reaction_pairs_total": len(report["reaction_pairs"]),
        "atom_charge_balance_errors": bal_errs,
        "transition_states_verified_1imag": n_ts_ok,
        "transition_states_irc_connected": n_ts_irc,
        "transition_states_attempted": len(report["transition_states"]),
        "total_wall_s": round(time.time() - START_TIME, 2),
    }
    save_checkpoint(report)
    log(f"=== COMPLETE: {json.dumps(report['summary'])} ===")


if __name__ == "__main__":
    main()
