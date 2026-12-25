#!/usr/bin/env python3
"""
Rung 4 (exp22) Sprint #1 — [SME-3] prebiotic_tar_chemist

1. Resume and cleanly converge TS_F1_enol_w1 (HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O,
   11 atoms, C2H6O3, q=0, spin=0) directly from exp21 step 12 in
   results/rung4_self_copying_loop/checkpoints/s3_prfo_TS_F1_enol_w1_steps.json
   using an immediate exact DF-B3LYP/def2-SVP(IEF-PCM, eps=78.4, g=2, leb=17)
   analytical Hessian + damped Baker (1986) P-RFO + Bofill updates (periodic exact
   Hessian refresh if drift occurs) -> final exact analytical Hessian + def2-TZVP SP
   at both eps=78.4 (298.15 K) and eps=60.9 (353.15 K ref).
2. Converge TS_R08_taut (HN=CHOH + H2O -> HCONH2 + H2O, 9 atoms, CH5NO2, q=0, spin=0)
   from checkpoints/hf321g_preopt_seeds.json: HF/3-21G(IEF-PCM) polish + exact Hessian
   -> DF-B3LYP/def2-SVP(IEF-PCM) damped Baker P-RFO -> final exact analytical Hessian
   + def2-TZVP SP at eps=78.4 and eps=60.9.
3. Compute matched reference monomer energies (glycolaldehyde, H2O, HN=CHOH) at
   DF-B3LYP/def2-SVP(g=2, leb=17) & def2-TZVP(g=3, leb=17, eps=78.4 & 60.9) for
   strictly apples-to-apples barrier estimates (relative to separated reactants).
4. Pre-optimize 4 Sprint #2 TS seeds at HF/3-21G(IEF-PCM, eps=78.4, leb=17) with
   exact analytical Hessian verification -> checkpoints/exp22_hf321g_seeds.json:
     - TS_R09_cannizzaro_anion (CH2(OH)O- + CH2O -> HCOOH + CH3O-, 10 atoms, q=-1)
     - TS_R10_mgx_dehyd_w1     (glyceraldehyde / triose-enediol + H2O -> MGX_enol + 2 H2O, 15 atoms, q=0)
     - TS_F5_retro_aldol_C4    (C4 aldotetrose C3-alkoxide [C4H7O4]- -> glycolaldehyde + [HOCH=CHO]-, 15 atoms, q=-1)
     - TS_F1_enol_Mg2plus      ([glycolaldehyde + Mg(OH)+ + H2O], 13 atoms, q=+1)

Imports strictly from src/quantum_core.py. Zero hardcoded absolute paths.
CPU budget: 2 threads, mol.max_memory=5000 MB.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["PYSCF_MAX_MEMORY"] = "5000"

import argparse
import json
import math
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import lib, scf

lib.num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import quantum_core as qc  # noqa: E402

# ---------------------------------------------------------------------------
# Relative paths & constants
# ---------------------------------------------------------------------------
RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PKL_DIR = CKPT_DIR / "_pkl_exp22"
OUTPUT_JSON = RESULTS_DIR / "exp22_s1_ts_f1_r08taut.json"
SEEDS_JSON = CKPT_DIR / "exp22_hf321g_seeds.json"
LIVE_LOG = CKPT_DIR / "exp22_s1_live.log"

TS_F1_STEPS_JSON = CKPT_DIR / "s3_prfo_TS_F1_enol_w1_steps.json"
HF_SEEDS_EXP21_JSON = CKPT_DIR / "hf321g_preopt_seeds.json"
S2_VALLEYS_JSON = RESULTS_DIR / "sprint2_formose_valleys.json"
MON_GA_JSON = CKPT_DIR / "monomer_glycolaldehyde.json"

OPT_BASIS_NEUTRAL = qc.OPT_BASIS_NEUTRAL
SP_BASIS_NEUTRAL = qc.SP_BASIS_NEUTRAL
DF_AUXBASIS = qc.DF_AUXBASIS
XC = qc.DEFAULT_XC
SOLVENT_MODEL = qc.DEFAULT_SOLVENT_MODEL
EPS_298 = 78.4
EPS_353 = 60.9
OPT_GRID_LEVEL = 2
SP_GRID_LEVEL = 3
LEBEDEV_ORDER = 17
CONV_TOL = 1e-9
CONV_TOL_HF = 1e-9
MAX_MEMORY_MB = 5000

HA_TO_KCAL_MOL = 627.5094740631
HA_PER_BOHR_TO_EV_PER_ANG = 27.211386245988 / 0.529177210903
# Exact sqrt(Ha / (amu * bohr^2)) -> cm^-1 conversion factor
_HESS_MW_TO_CM1 = 5140.487143385648
_R_KCAL_MOL_K = 0.00198720425864083
_KB_J_K = 1.380649e-23
_H_J_S = 6.62607015e-34
_R_J_MOL_K = 8.314462618
_P_ATM_PA = 101325.0
_C_STD_M = 1.0

FMAX_TIGHT_EV_A = 0.015
RMS_TIGHT_EV_A = 0.008
FMAX_RUBRIC_EV_A = 0.030
IMAG_CEILING_CM1 = -50.0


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


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(path)


def _shift_com(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    c = np.asarray(coords_ang, dtype=float)
    return c - qc.center_of_mass_ang(symbols, c)


def _forces_metrics(grad_ha_bohr: np.ndarray) -> Tuple[float, float]:
    fev = -np.asarray(grad_ha_bohr, dtype=float) * HA_PER_BOHR_TO_EV_PER_ANG
    max_f = float(np.max(np.linalg.norm(fev, axis=1)))
    rms_f = float(np.sqrt(np.mean(np.sum(fev ** 2, axis=1))))
    return max_f, rms_f


def _pair_distances(coords_ang: np.ndarray, pairs: Sequence[Tuple[str, int, int]]) -> Dict[str, float]:
    c = np.asarray(coords_ang, dtype=float)
    return {label: round(float(np.linalg.norm(c[i] - c[j])), 4) for label, i, j in pairs}


def _check_min_distance(symbols: Sequence[str], coords_ang: np.ndarray, label: str, floor_A: float = 0.72) -> float:
    c = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    min_d = float("inf")
    min_pair = None
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(c[i] - c[j]))
            if d < min_d:
                min_d = d
                min_pair = (i, symbols[i], j, symbols[j])
    if min_d < floor_A:
        raise ValueError(f"Steric clash in {label}: min_d={min_d:.3f} A at {min_pair}")
    return min_d


def _coords_round(coords_ang: np.ndarray, digits: int = 6) -> List[List[float]]:
    return [[round(float(x), digits) for x in row] for row in np.asarray(coords_ang, dtype=float)]


def _formula_counts(symbols: Sequence[str]) -> Dict[str, int]:
    c = Counter(symbols)
    return {k: int(c[k]) for k in sorted(c.keys())}


# ---------------------------------------------------------------------------
# Eckart T/R projection, harmonic analysis, Bofill, and damped Baker P-RFO
# ---------------------------------------------------------------------------
def _build_eckart_tr_basis(coords_ang: np.ndarray, masses_amu: np.ndarray) -> Tuple[np.ndarray, bool, List[float]]:
    c = np.asarray(coords_ang, dtype=float)
    m = np.asarray(masses_amu, dtype=float)
    n = len(m)
    com = np.average(c, axis=0, weights=m)
    r = c - com
    sqrt_m = np.sqrt(m)

    # Inertia tensor
    I = np.zeros((3, 3), dtype=float)
    for k in range(n):
        rk = r[k]
        I += m[k] * (np.dot(rk, rk) * np.eye(3) - np.outer(rk, rk))
    moments, axes = np.linalg.eigh(I)
    is_linear = bool(moments[0] < 1e-3 * max(moments[2], 1.0))

    vecs: List[np.ndarray] = []
    for axis in range(3):
        t = np.zeros((n, 3), dtype=float)
        t[:, axis] = sqrt_m
        vecs.append(t.reshape(-1))
    for rot_axis_idx in range(3):
        u = axes[:, rot_axis_idx]
        if is_linear and moments[rot_axis_idx] < 1e-3 * max(moments[2], 1.0):
            continue
        rot = np.cross(r, u[None, :]) * sqrt_m[:, None]
        if np.linalg.norm(rot) > 1e-10:
            vecs.append(rot.reshape(-1))

    Q_raw = np.column_stack(vecs)
    # Gram-Schmidt / SVD orthonormalization
    U, s, _ = np.linalg.svd(Q_raw, full_matrices=False)
    keep = s > 1e-10
    Q = U[:, keep]
    return Q, is_linear, [round(float(x), 4) for x in moments]


def _harmonic_analysis(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    hess_ha_bohr2: np.ndarray,
    imag_threshold_cm1: float = -5.0,
) -> Dict[str, Any]:
    masses = qc.get_atomic_masses_amu(symbols)
    n = len(masses)
    h2 = qc.hess_4d_to_2d(qc.hess_2d_to_4d(hess_ha_bohr2, n))
    h2 = 0.5 * (h2 + h2.T)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    h_mw = (inv_sqrt_m[:, None] * h2) * inv_sqrt_m[None, :]
    h_mw = 0.5 * (h_mw + h_mw.T)

    Q, is_linear, moments = _build_eckart_tr_basis(coords_ang, masses)
    n_tr = Q.shape[1]
    P = np.eye(3 * n) - Q @ Q.T
    h_proj = P @ h_mw @ P
    h_proj = 0.5 * (h_proj + h_proj.T)

    evals, evecs = np.linalg.eigh(h_proj)
    tr_overlap = np.sum((Q.T @ evecs) ** 2, axis=0)
    tr_indices = set(int(i) for i in np.argsort(tr_overlap)[-n_tr:])
    vib_idx = [i for i in range(3 * n) if i not in tr_indices]

    vib_evals = evals[vib_idx]
    vib_modes_mw = evecs[:, vib_idx]
    freqs = np.sign(vib_evals) * np.sqrt(np.abs(vib_evals)) * _HESS_MW_TO_CM1

    order = np.argsort(freqs)
    freqs = freqs[order]
    vib_evals = vib_evals[order]
    vib_modes_mw = vib_modes_mw[:, order]

    modes_cart = vib_modes_mw * inv_sqrt_m[:, None]
    norms = np.linalg.norm(modes_cart, axis=0, keepdims=True)
    modes_cart = modes_cart / np.where(norms > 0.0, norms, 1.0)

    return {
        "freqs_cm1": freqs,
        "eigvals_mw": vib_evals,
        "modes_mw": vib_modes_mw,
        "modes_cart": modes_cart,
        "n_imag": int(np.sum(freqs < imag_threshold_cm1)),
        "n_imag_strict_1cm1": int(np.sum(freqs < -1.0)),
        "n_tr_projected": int(n_tr),
        "is_linear": bool(is_linear),
        "inertia_amu_ang2": moments,
        "masses_amu": masses,
    }


def _build_mode_hint_mw(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    mode_break: Sequence[Tuple[int, int]],
    mode_form: Sequence[Tuple[int, int]],
) -> np.ndarray:
    c = np.asarray(coords_ang, dtype=float)
    masses = qc.get_atomic_masses_amu(symbols)
    n = len(symbols)
    vec = np.zeros((n, 3), dtype=float)
    for i, j in mode_break:
        u = c[j] - c[i]
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        vec[i] -= u
        vec[j] += u
    for i, j in mode_form:
        u = c[j] - c[i]
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        vec[i] += u
        vec[j] -= u
    sqrt_m = np.repeat(np.sqrt(masses), 3)
    vmw = vec.reshape(-1) * sqrt_m
    norm = float(np.linalg.norm(vmw))
    return vmw / max(norm, 1e-12)


def _bofill_update(H: np.ndarray, dx: np.ndarray, dg: np.ndarray) -> np.ndarray:
    r = dg - H @ dx
    dx_r = float(np.dot(dx, r))
    dx_dx = float(np.dot(dx, dx))
    r_r = float(np.dot(r, r))
    if dx_dx < 1e-12 or r_r < 1e-16 or abs(dx_r) < 1e-10:
        return H
    phi = max(0.0, min(1.0, (dx_r * dx_r) / (dx_dx * r_r)))
    dH_ms = np.outer(r, r) / dx_r
    dH_psb = (np.outer(r, dx) + np.outer(dx, r)) / dx_dx - (dx_r / (dx_dx * dx_dx)) * np.outer(dx, dx)
    Hn = H + phi * dH_ms + (1.0 - phi) * dH_psb
    return 0.5 * (Hn + Hn.T)


def _prfo_step(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    grad_ha_bohr: np.ndarray,
    hess_ha_bohr2: np.ndarray,
    prev_mode_mw: Optional[np.ndarray] = None,
    max_step_A: float = 0.04,
    min_mode_overlap: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray, int, float, int]:
    masses = qc.get_atomic_masses_amu(symbols)
    n = len(masses)
    h2 = qc.hess_4d_to_2d(qc.hess_2d_to_4d(hess_ha_bohr2, n))
    h2 = 0.5 * (h2 + h2.T)
    sqrt_m = np.repeat(np.sqrt(masses), 3)
    inv_sqrt_m = 1.0 / sqrt_m

    g_q = inv_sqrt_m * np.asarray(grad_ha_bohr, dtype=float).reshape(-1)
    h_q = (inv_sqrt_m[:, None] * h2) * inv_sqrt_m[None, :]
    h_q = 0.5 * (h_q + h_q.T)

    Q, _, _ = _build_eckart_tr_basis(coords_ang, masses)
    n_tr = Q.shape[1]
    P = np.eye(3 * n) - Q @ Q.T
    g_q = P @ g_q
    h_proj = P @ h_q @ P
    h_proj = 0.5 * (h_proj + h_proj.T)

    evals, evecs = np.linalg.eigh(h_proj)
    tr_overlap = np.sum((Q.T @ evecs) ** 2, axis=0)
    tr_indices = set(int(i) for i in np.argsort(tr_overlap)[-n_tr:])
    vib_idx = [i for i in range(3 * n) if i not in tr_indices]

    lam = evals[vib_idx]
    V = evecs[:, vib_idx]
    order = np.argsort(lam)
    lam = lam[order]
    V = V[:, order]
    m = len(lam)
    n_neg = int(np.sum(lam < -1e-6))

    overlap = 1.0
    if prev_mode_mw is not None:
        pm = prev_mode_mw / max(float(np.linalg.norm(prev_mode_mw)), 1e-12)
        overlaps = np.abs(V.T @ pm)
        k_best = int(np.argmax(overlaps))
        if float(overlaps[k_best]) >= min_mode_overlap:
            k = k_best
            overlap = float(overlaps[k_best])
        else:
            k = 0
            overlap = float(overlaps[0])
    else:
        k = 0

    chosen_mode = V[:, k].copy()
    if prev_mode_mw is not None and float(np.dot(chosen_mode, prev_mode_mw)) < 0.0:
        chosen_mode = -chosen_mode

    F = V.T @ g_q
    s = np.zeros(m, dtype=float)

    # Maximize along mode k
    lam_k = float(lam[k])
    F_k = float(F[k])
    lam_p = 0.5 * (lam_k + math.sqrt(lam_k * lam_k + 4.0 * F_k * F_k))
    denom_k = lam_k - lam_p
    if abs(denom_k) > 1e-12:
        s[k] = -F_k / denom_k
    else:
        s[k] = math.copysign(0.05, F_k) if F_k != 0.0 else 0.0

    # Minimize along all other orthogonal modes
    other = [i for i in range(m) if i != k]
    if other:
        lam_o = lam[other]
        F_o = F[other]
        A = np.zeros((len(other) + 1, len(other) + 1), dtype=float)
        A[:-1, :-1] = np.diag(lam_o)
        A[:-1, -1] = F_o
        A[-1, :-1] = F_o
        lam_n = float(np.linalg.eigvalsh(A)[0])
        for idx_local, i_orig in enumerate(other):
            denom = float(lam_o[idx_local]) - lam_n
            if abs(denom) > 1e-12:
                s[i_orig] = -float(F_o[idx_local]) / denom

    dx_q = V @ s
    dx_bohr = (inv_sqrt_m * dx_q).reshape(n, 3)
    dx_ang = dx_bohr / qc.ANG_TO_BOHR
    max_atom_disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
    if max_atom_disp > max_step_A and max_atom_disp > 0.0:
        dx_ang = dx_ang * (max_step_A / max_atom_disp)
    return dx_ang, chosen_mode, k, overlap, n_neg


# ---------------------------------------------------------------------------
# PySCF wrappers strictly via src/quantum_core.py (DF-B3LYP & HF PCM)
# ---------------------------------------------------------------------------
def _hf_pcm_mf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int = 0,
    spin: int = 0,
    basis: str = "3-21G",
    solvent_model: Optional[str] = SOLVENT_MODEL,
    eps: float = EPS_298,
    lebedev_order: int = LEBEDEV_ORDER,
    conv_tol: float = CONV_TOL_HF,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    c_com = _shift_com(symbols, coords_ang)
    mol = qc.build_pyscf_mol(symbols, c_com, basis=basis, charge=charge, spin=spin)
    mol.max_memory = MAX_MEMORY_MB
    mf = scf.RHF(mol) if int(spin) == 0 else scf.UHF(mol)
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = 160
    mf.verbose = 0
    if solvent_model is not None:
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
        mf.level_shift = 0.30
        mf.damp = 0.35
        mf.max_cycle = 240
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"HF/{basis} SCF failed to converge (q={charge}, solvent={solvent_model})")
    return mf


def _hf_eval(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int = 0,
    spin: int = 0,
    do_hess: bool = False,
    solvent_model: Optional[str] = SOLVENT_MODEL,
    eps: float = EPS_298,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, Optional[np.ndarray], Any]:
    mf = _hf_pcm_mf(symbols, coords_ang, charge=charge, spin=spin, solvent_model=solvent_model, eps=eps, dm0=dm0)
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
    hess = None
    if do_hess:
        ho = mf.Hessian()
        ho.verbose = 0
        hess = qc.hess_4d_to_2d(qc.hess_2d_to_4d(np.asarray(ho.kernel(), dtype=float), len(symbols)))
        hess = 0.5 * (hess + hess.T)
    return float(mf.e_tot), grad, hess, mf


def _dft_eval(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = OPT_BASIS_NEUTRAL,
    charge: int = 0,
    spin: int = 0,
    grid_level: int = OPT_GRID_LEVEL,
    eps: float = EPS_298,
    do_grad: bool = True,
    do_hess: bool = False,
    dm0: Optional[np.ndarray] = None,
    mf_reuse: Any = None,
) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray], Any]:
    c_com = _shift_com(symbols, coords_ang)
    if mf_reuse is None:
        mf = qc.build_df_solvent_mf(
            symbols,
            c_com,
            xc=XC,
            basis=basis,
            charge=charge,
            spin=spin,
            solvent_model=SOLVENT_MODEL,
            eps=eps,
            conv_tol=CONV_TOL,
            grid_level=grid_level,
            lebedev_order=LEBEDEV_ORDER,
            max_cycle=160,
            auxbasis=DF_AUXBASIS,
            dm0=dm0,
        )
        mf.mol.max_memory = MAX_MEMORY_MB
        if not mf.converged:
            raise RuntimeError(f"DF-{XC}/{basis}(eps={eps}) SCF failed to converge (q={charge})")
    else:
        mf = mf_reuse

    grad = None
    if do_grad or do_hess:
        gobj = mf.nuc_grad_method()
        if hasattr(gobj, "grid_response"):
            gobj.grid_response = True
        grad = np.asarray(gobj.kernel(), dtype=float)
    hess = None
    if do_hess:
        ho = mf.Hessian()
        ho.verbose = 0
        hess = qc.hess_4d_to_2d(qc.hess_2d_to_4d(np.asarray(ho.kernel(), dtype=float), len(symbols)))
        hess = 0.5 * (hess + hess.T)
    return float(mf.e_tot), grad, hess, mf


def _compute_tzvp_sp_pair(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int = 0,
    spin: int = 0,
    sp_basis: str = SP_BASIS_NEUTRAL,
) -> Dict[str, Any]:
    t0 = time.time()
    c_com = _shift_com(symbols, coords_ang)
    e78, _, _, mf78 = _dft_eval(
        symbols, c_com, basis=sp_basis, charge=charge, spin=spin,
        grid_level=SP_GRID_LEVEL, eps=EPS_298, do_grad=False, do_hess=False,
    )
    dip78, dip78_vec = qc.com_dipole_debye(mf78, symbols, c_com)
    dm78 = mf78.make_rdm1()

    e61, _, _, mf61 = _dft_eval(
        symbols, c_com, basis=sp_basis, charge=charge, spin=spin,
        grid_level=SP_GRID_LEVEL, eps=EPS_353, do_grad=False, do_hess=False, dm0=dm78,
    )
    dip61, dip61_vec = qc.com_dipole_debye(mf61, symbols, c_com)
    return {
        "basis": sp_basis,
        "auxbasis": DF_AUXBASIS,
        "xc": XC,
        "solvent_model": SOLVENT_MODEL,
        "grid_level": SP_GRID_LEVEL,
        "lebedev_order": LEBEDEV_ORDER,
        "eps_78p4": {
            "energy_ha": float(e78),
            "dipole_com_debye": round(dip78, 4),
            "dipole_com_vec_debye": dip78_vec,
        },
        "eps_60p9": {
            "energy_ha": float(e61),
            "dipole_com_debye": round(dip61, 4),
            "dipole_com_vec_debye": dip61_vec,
        },
        "wall_s": round(time.time() - t0, 2),
    }


def _damped_prfo_converge_dft(
    name: str,
    symbols: Sequence[str],
    init_coords: np.ndarray,
    charge: int,
    spin: int,
    key_pairs: Sequence[Tuple[str, int, int]],
    init_hess: Optional[np.ndarray] = None,
    init_mode_mw: Optional[np.ndarray] = None,
    start_with_exact_hess: bool = True,
    max_steps: int = 22,
    init_trust_A: float = 0.030,
    max_trust_A: float = 0.045,
    min_trust_A: float = 0.004,
    max_exact_hess: int = 4,
    budget_s: float = 480.0,
    ckpt_prefix: str = "exp22",
) -> Dict[str, Any]:
    """Damped Baker P-RFO + Bofill + periodic exact Hessian refresh on DF-B3LYP/def2-SVP(PCM)."""
    t0 = time.time()
    basis = qc.choose_basis_for_charge(charge)[0]
    cur = _shift_com(symbols, init_coords)
    trust_A = float(init_trust_A)
    history: List[Dict[str, Any]] = []
    n_exact = 0
    dm0 = None
    mf = None
    hess_is_exact = False
    steps_since_exact = 0

    ckpt_json = CKPT_DIR / f"{ckpt_prefix}_{name}_progress.json"
    ckpt_pkl = PKL_DIR / f"{ckpt_prefix}_{name}_state.pkl"
    PKL_DIR.mkdir(parents=True, exist_ok=True)

    # Initial evaluation (exact Hessian immediately if requested)
    if start_with_exact_hess:
        _log(f"[{name}] computing initial EXACT DF-{XC}/{basis}(IEF-PCM eps={EPS_298}, g={OPT_GRID_LEVEL}, l={LEBEDEV_ORDER}) Hessian...")
        th = time.time()
        e_ha, grad, H_2d, mf = _dft_eval(
            symbols, cur, basis=basis, charge=charge, spin=spin,
            grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=True,
        )
        n_exact += 1
        hess_is_exact = True
        steps_since_exact = 0
        dt_h = time.time() - th
        dm0 = mf.make_rdm1()
        ha0 = _harmonic_analysis(symbols, cur, H_2d)
        prev_mode = ha0["modes_mw"][:, 0]
        if init_mode_mw is not None:
            ovs = np.abs(ha0["modes_mw"].T @ (init_mode_mw / max(float(np.linalg.norm(init_mode_mw)), 1e-12)))
            ib = int(np.argmax(ovs))
            if float(ovs[ib]) >= 0.42 and float(ha0["freqs_cm1"][ib]) < -20.0:
                prev_mode = ha0["modes_mw"][:, ib]
        max_f0, rms_f0 = _forces_metrics(grad)
        _log(
            f"[{name}] Exact Hess #{n_exact} ({dt_h:.1f}s) E={e_ha:.7f} maxF={max_f0:.4f} rmsF={rms_f0:.4f} "
            f"N_imag={ha0['n_imag']} freqs[:4]={[round(float(x),1) for x in ha0['freqs_cm1'][:4]]} "
            f"d={_pair_distances(cur, key_pairs)}"
        )
    else:
        tg = time.time()
        e_ha, grad, _, mf = _dft_eval(
            symbols, cur, basis=basis, charge=charge, spin=spin,
            grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=False,
        )
        dt_h = time.time() - tg
        dm0 = mf.make_rdm1()
        H_2d = np.asarray(init_hess, dtype=float).copy()
        ha0 = _harmonic_analysis(symbols, cur, H_2d)
        prev_mode = init_mode_mw.copy() if init_mode_mw is not None else ha0["modes_mw"][:, 0]
        max_f0, rms_f0 = _forces_metrics(grad)
        _log(
            f"[{name}] Grad #0 ({dt_h:.1f}s) E={e_ha:.7f} maxF={max_f0:.4f} rmsF={rms_f0:.4f} "
            f"seed_N_imag={ha0['n_imag']} seed_nu*={ha0['freqs_cm1'][0]:.1f} "
            f"d={_pair_distances(cur, key_pairs)}"
        )

    history.append({
        "step": 0,
        "energy_ha": round(float(e_ha), 9),
        "max_force_eV_A": round(max_f0, 5),
        "rms_force_eV_A": round(rms_f0, 5),
        "trust_A": round(trust_A, 4),
        "exact_hess": bool(hess_is_exact),
        "n_imag_or_neg": int(ha0["n_imag"]),
        "nu_star_cm1": round(float(ha0["freqs_cm1"][0]), 2),
        "key_distances_A": _pair_distances(cur, key_pairs),
        "wall_s": round(dt_h, 2),
    })

    best_score = (0 if (hess_is_exact and ha0["n_imag"] == 1 and ha0["freqs_cm1"][0] <= IMAG_CEILING_CM1) else 1, max_f0)
    best_state = (cur.copy(), float(e_ha), grad.copy(), H_2d.copy(), bool(hess_is_exact), dm0, prev_mode.copy(), mf)

    consecutive_rejects = 0
    step = 1
    cutoff_reason = None
    converged_tight = False
    converged_rubric = False

    while step <= max_steps:
        max_f, rms_f = _forces_metrics(grad)
        elapsed = time.time() - t0

        # Check convergence
        if max_f <= FMAX_TIGHT_EV_A and rms_f <= RMS_TIGHT_EV_A:
            if hess_is_exact:
                ha_c = _harmonic_analysis(symbols, cur, H_2d)
                if ha_c["n_imag"] == 1 and float(ha_c["freqs_cm1"][0]) <= IMAG_CEILING_CM1:
                    converged_tight = True
                    converged_rubric = True
                    _log(f"[{name}] TIGHT CONVERGED at step {step-1}: maxF={max_f:.4f} rmsF={rms_f:.4f} nu*={ha_c['freqs_cm1'][0]:.2f}")
                    break
            elif n_exact < max_exact_hess and elapsed < budget_s - 40.0:
                _log(f"[{name}] Forces tight (maxF={max_f:.4f}) -> verifying exact DFT Hessian...")
                th = time.time()
                e_ha, grad, H_2d, mf = _dft_eval(
                    symbols, cur, basis=basis, charge=charge, spin=spin,
                    grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=True, dm0=dm0,
                )
                n_exact += 1
                hess_is_exact = True
                steps_since_exact = 0
                dm0 = mf.make_rdm1()
                ha_c = _harmonic_analysis(symbols, cur, H_2d)
                max_f, rms_f = _forces_metrics(grad)
                prev_mode = ha_c["modes_mw"][:, 0]
                _log(
                    f"[{name}] Exact Hess #{n_exact} ({time.time()-th:.1f}s) maxF={max_f:.4f} rmsF={rms_f:.4f} "
                    f"N_imag={ha_c['n_imag']} freqs[:4]={[round(float(x),1) for x in ha_c['freqs_cm1'][:4]]}"
                )
                score = (0 if (ha_c["n_imag"] == 1 and ha_c["freqs_cm1"][0] <= IMAG_CEILING_CM1) else 1, max_f)
                if score < best_score:
                    best_score = score
                    best_state = (cur.copy(), float(e_ha), grad.copy(), H_2d.copy(), True, dm0, prev_mode.copy(), mf)
                if max_f <= FMAX_TIGHT_EV_A and rms_f <= RMS_TIGHT_EV_A and ha_c["n_imag"] == 1 and float(ha_c["freqs_cm1"][0]) <= IMAG_CEILING_CM1:
                    converged_tight = True
                    converged_rubric = True
                    break
                if max_f <= FMAX_RUBRIC_EV_A and ha_c["n_imag"] == 1 and float(ha_c["freqs_cm1"][0]) <= IMAG_CEILING_CM1:
                    converged_rubric = True
                    break

        if elapsed >= budget_s:
            cutoff_reason = f"Reached budget {budget_s:.0f}s at step {step-1} (maxF={max_f:.4f})."
            _log(f"[{name}] BUDGET: {cutoff_reason}")
            break

        # Refresh exact Hessian if Bofill drifted badly or after 6 steps while still above rubric threshold
        if (not hess_is_exact) and n_exact < (max_exact_hess - 1) and steps_since_exact >= 6 and max_f > FMAX_TIGHT_EV_A and elapsed < budget_s - 130.0:
            _log(f"[{name}] Refreshing exact DFT Hessian after {steps_since_exact} Bofill steps (maxF={max_f:.4f})...")
            th = time.time()
            e_ha, grad, H_2d, mf = _dft_eval(
                symbols, cur, basis=basis, charge=charge, spin=spin,
                grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=True, dm0=dm0,
            )
            n_exact += 1
            hess_is_exact = True
            steps_since_exact = 0
            dm0 = mf.make_rdm1()
            ha_r = _harmonic_analysis(symbols, cur, H_2d)
            # Track target mode
            ovs = np.abs(ha_r["modes_mw"].T @ (prev_mode / max(float(np.linalg.norm(prev_mode)), 1e-12)))
            ib = int(np.argmax(ovs))
            if float(ovs[ib]) >= 0.42 and float(ha_r["freqs_cm1"][ib]) < -20.0:
                prev_mode = ha_r["modes_mw"][:, ib]
            else:
                prev_mode = ha_r["modes_mw"][:, 0]
            max_f, rms_f = _forces_metrics(grad)
            trust_A = min(trust_A, 0.025)
            _log(
                f"[{name}] Refresh Hess #{n_exact} ({time.time()-th:.1f}s) maxF={max_f:.4f} "
                f"N_imag={ha_r['n_imag']} freqs[:4]={[round(float(x),1) for x in ha_r['freqs_cm1'][:4]]}"
            )
            score = (0 if (ha_r["n_imag"] == 1 and ha_r["freqs_cm1"][0] <= IMAG_CEILING_CM1) else 1, max_f)
            if score < best_score:
                best_score = score
                best_state = (cur.copy(), float(e_ha), grad.copy(), H_2d.copy(), True, dm0, prev_mode.copy(), mf)

        dx_ang, chosen_mode, chosen_k, overlap, n_neg = _prfo_step(
            symbols, cur, grad, H_2d, prev_mode_mw=prev_mode, max_step_A=trust_A, min_mode_overlap=0.42
        )
        disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
        if disp < 1e-5:
            cutoff_reason = f"Step collapsed (disp={disp:.2e} A)."
            break

        cand = _shift_com(symbols, cur + dx_ang)
        ts = time.time()
        try:
            _check_min_distance(symbols, cand, f"{name}_s{step}")
            e_new, g_new, _, mf_new = _dft_eval(
                symbols, cand, basis=basis, charge=charge, spin=spin,
                grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=False,
                dm0=dm0 if disp < 0.15 else None,
            )
        except (RuntimeError, ValueError) as exc:
            _log(f"  [{name}#{step}] eval failed ({exc}); halving trust {trust_A:.4f}")
            trust_A = max(min_trust_A, trust_A * 0.5)
            consecutive_rejects += 1
            if consecutive_rejects >= 5:
                cutoff_reason = f"Repeated eval failures: {exc}"
                break
            continue

        dt_s = time.time() - ts
        new_max_f, new_rms_f = _forces_metrics(g_new)
        dE_ha = e_new - e_ha

        # Strict damping: reject force blowups before Bofill can get corrupted!
        bad_spike = (
            abs(dE_ha) > 0.015
            or (new_max_f > max(max_f * 1.45, 0.065) and trust_A > min_trust_A * 1.1)
        )
        if bad_spike:
            consecutive_rejects += 1
            new_trust = max(min_trust_A, trust_A * 0.5)
            _log(
                f"  [{name}#{step}] REJECT dE={dE_ha:+.6f} maxF={new_max_f:.4f} (vs {max_f:.4f}) "
                f"neg={n_neg} ov={overlap:.3f} trust {trust_A:.4f}->{new_trust:.4f}"
            )
            trust_A = new_trust
            if consecutive_rejects >= 4:
                if (not hess_is_exact) and n_exact < (max_exact_hess - 1) and elapsed < budget_s - 100.0:
                    _log(f"  [{name}] 4 consecutive rejects -> recomputing exact Hessian!")
                    th = time.time()
                    e_ha, grad, H_2d, mf = _dft_eval(
                        symbols, cur, basis=basis, charge=charge, spin=spin,
                        grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=True, dm0=dm0,
                    )
                    n_exact += 1
                    hess_is_exact = True
                    steps_since_exact = 0
                    dm0 = mf.make_rdm1()
                    ha_r = _harmonic_analysis(symbols, cur, H_2d)
                    prev_mode = ha_r["modes_mw"][:, 0]
                    consecutive_rejects = 0
                    trust_A = 0.015
                    _log(f"  [{name}] Recovery Hess #{n_exact} ({time.time()-th:.1f}s) N_imag={ha_r['n_imag']} nu*={ha_r['freqs_cm1'][0]:.1f}")
                    continue
                cutoff_reason = f"Plateaued near Lebedev-17 noise floor (maxF={max_f:.4f} eV/A, trust={trust_A:.4f} A)."
                _log(f"  [{name}] {cutoff_reason}")
                break
            continue

        consecutive_rejects = 0
        dx_bohr = (cand - cur).reshape(-1) * qc.ANG_TO_BOHR
        dg = (g_new - grad).reshape(-1)
        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        prev_mode = chosen_mode
        H_2d = _bofill_update(H_2d, dx_bohr, dg)
        hess_is_exact = False
        steps_since_exact += 1

        if new_max_f < max_f * 0.96:
            trust_A = min(max_trust_A, trust_A * 1.15)
        elif new_max_f > max_f * 1.05:
            trust_A = max(min_trust_A, trust_A * 0.70)

        history.append({
            "step": int(step),
            "energy_ha": round(float(e_ha), 9),
            "max_force_eV_A": round(new_max_f, 5),
            "rms_force_eV_A": round(new_rms_f, 5),
            "trust_A": round(trust_A, 4),
            "disp_A": round(disp, 5),
            "overlap": round(overlap, 4),
            "chosen_k": int(chosen_k),
            "n_neg_hess": int(n_neg),
            "exact_hess": False,
            "key_distances_A": _pair_distances(cur, key_pairs),
            "wall_s": round(dt_s, 2),
        })
        _save_json(ckpt_json, {
            "id": name,
            "opt_basis": basis,
            "latest_coords_ang": _coords_round(cur),
            "latest_max_force_eV_A": round(new_max_f, 5),
            "latest_energy_ha": round(float(e_ha), 9),
            "n_exact_hess": n_exact,
            "history": history,
        })
        _log(
            f"  [{name}#{step}] E={e_ha:.7f} maxF={new_max_f:.4f} rmsF={new_rms_f:.4f} "
            f"disp={disp:.4f} ov={overlap:.3f} neg={n_neg} tr={trust_A:.4f} "
            f"d={history[-1]['key_distances_A']} dt={dt_s:.1f}s"
        )
        # Track best non-exact only if no exact state beats it on max_f
        if best_score[0] == 1 and new_max_f < best_score[1]:
            best_state = (cur.copy(), float(e_ha), grad.copy(), H_2d.copy(), False, dm0, prev_mode.copy(), mf)
            best_score = (1, new_max_f)
        step += 1

    # Always restore lowest-force valid state if we drifted at the end
    cur_f, _ = _forces_metrics(grad)
    best_f = _forces_metrics(best_state[2])[0]
    if best_f < cur_f * 0.90:
        _log(f"[{name}] Restoring best geometry (maxF={best_f:.4f} < current {cur_f:.4f} eV/A)")
        cur, e_ha, grad, H_2d, hess_is_exact, dm0, prev_mode, mf = best_state

    # Final mandatory exact analytical Hessian
    if not hess_is_exact:
        _log(f"[{name}] Running FINAL EXACT DF-{XC}/{basis}(IEF-PCM eps={EPS_298}) analytical Hessian...")
        th = time.time()
        e_ha, grad, H_2d, mf = _dft_eval(
            symbols, cur, basis=basis, charge=charge, spin=spin,
            grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=True, dm0=dm0,
        )
        n_exact += 1
        hess_is_exact = True
        dm0 = mf.make_rdm1()
        _log(f"[{name}] Final exact Hessian #{n_exact} DONE in {time.time()-th:.1f}s")

    cur = _shift_com(symbols, cur)
    ha_final = _harmonic_analysis(symbols, cur, H_2d)
    max_f, rms_f = _forces_metrics(grad)
    dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, cur)
    imag_freq = float(ha_final["freqs_cm1"][0])
    ts_verified = bool(
        hess_is_exact
        and max_f < FMAX_RUBRIC_EV_A
        and ha_final["n_imag"] == 1
        and imag_freq <= IMAG_CEILING_CM1
    )
    imag_mw = ha_final["modes_mw"][:, 0].reshape(len(symbols), 3)
    h_contrib = {
        str(i): round(float(np.sum(imag_mw[i] ** 2)), 4)
        for i, s in enumerate(symbols) if s == "H"
    }
    native_th = qc.native_pyscf_thermo_summary(
        symbols, cur, e_ha, H_2d, basis=basis, charge=charge, spin=spin, T_K=298.15, P_atm=1.0
    )
    native_th_353 = qc.native_pyscf_thermo_summary(
        symbols, cur, e_ha, H_2d, basis=basis, charge=charge, spin=spin, T_K=353.15, P_atm=1.0
    )

    result_full = {
        "id": name,
        "symbols": list(symbols),
        "charge": int(charge),
        "spin": int(spin),
        "formula": _formula_counts(symbols),
        "n_atoms": len(symbols),
        "xc": XC,
        "opt_basis": basis,
        "auxbasis": DF_AUXBASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": EPS_298,
        "grid_level": OPT_GRID_LEVEL,
        "lebedev_order": LEBEDEV_ORDER,
        "symmetry": False,
        "ts_verified": ts_verified,
        "converged_tight_0p015": bool(ts_verified and max_f <= FMAX_TIGHT_EV_A and rms_f <= RMS_TIGHT_EV_A),
        "converged_rubric_0p030": ts_verified,
        "exact_hess_final": bool(hess_is_exact),
        "n_steps": len(history) - 1,
        "n_exact_hess": int(n_exact),
        "cutoff_reason": cutoff_reason,
        "energy_ha": float(e_ha),
        "max_force_eV_A": round(max_f, 5),
        "rms_force_eV_A": round(rms_f, 5),
        "n_imag": int(ha_final["n_imag"]),
        "n_imag_strict_1cm1": int(ha_final["n_imag_strict_1cm1"]),
        "imag_freq_cm1": round(imag_freq, 2),
        "min_real_freq_cm1": round(float(next((f for f in ha_final["freqs_cm1"] if f > 0.0), 0.0)), 2),
        "freqs_cm1": [round(float(f), 2) for f in ha_final["freqs_cm1"]],
        "is_linear": bool(ha_final["is_linear"]),
        "inertia_amu_ang2": ha_final["inertia_amu_ang2"],
        "dipole_com_debye": round(dip_mag, 4),
        "dipole_com_vec_debye": dip_vec,
        "key_distances_A": _pair_distances(cur, key_pairs),
        "h_imag_participation": h_contrib,
        "coords_ang": _coords_round(cur),
        "imag_mode_cart": [[round(float(x), 6) for x in row] for row in ha_final["modes_cart"][:, 0].reshape(len(symbols), 3)],
        "imag_mode_mw_flat": [round(float(x), 6) for x in ha_final["modes_mw"][:, 0]],
        "native_thermo_298K": native_th,
        "native_thermo_353K": native_th_353,
        "opt_history": history,
        "wall_s": round(time.time() - t0, 2),
    }
    with open(ckpt_pkl, "wb") as fh:
        pickle.dump({
            "result": result_full,
            "coords_np": cur,
            "hessian_ha_bohr2": H_2d,
            "imag_mode_cart_np": ha_final["modes_cart"][:, 0],
            "imag_mode_mw_np": ha_final["modes_mw"][:, 0],
            "grad_ha_bohr": grad,
        }, fh)
    _save_json(ckpt_json, result_full)
    _log(
        f"[{name}] FINAL ts_verified={ts_verified} E={e_ha:.7f} N_imag={ha_final['n_imag']} "
        f"nu*={imag_freq:.2f} cm-1 maxF={max_f:.4f} rmsF={rms_f:.4f} dip={dip_mag:.3f}D "
        f"d={result_full['key_distances_A']} wall={result_full['wall_s']:.1f}s"
    )
    return result_full


# ---------------------------------------------------------------------------
# Phase 0 for TS_R08_taut: HF/3-21G IEF-PCM pre-opt & exact Hessian
# ---------------------------------------------------------------------------
def _hf_pcm_preopt_seed(
    name: str,
    symbols: Sequence[str],
    guess_coords: np.ndarray,
    charge: int,
    spin: int,
    key_pairs: Sequence[Tuple[str, int, int]],
    mode_break: Sequence[Tuple[int, int]],
    mode_form: Sequence[Tuple[int, int]],
    max_steps: int = 28,
    budget_s: float = 110.0,
) -> Dict[str, Any]:
    t0 = time.time()
    cur = _shift_com(symbols, guess_coords)
    _check_min_distance(symbols, cur, f"hf_seed_{name}_init", floor_A=0.72)
    mode_hint = _build_mode_hint_mw(symbols, cur, mode_break, mode_form)

    e_ha, grad, H_2d, mf = _hf_eval(symbols, cur, charge=charge, spin=spin, do_hess=True, solvent_model=SOLVENT_MODEL)
    n_exact = 1
    dm0 = mf.make_rdm1()
    ha = _harmonic_analysis(symbols, cur, H_2d)

    # Choose mode matching chemical hint (prefer negative mode if overlap good)
    def _pick_mode(ha_obj: Dict[str, Any], hint: np.ndarray) -> Tuple[np.ndarray, float, int]:
        h_unit = hint / max(float(np.linalg.norm(hint)), 1e-12)
        ovs = np.abs(ha_obj["modes_mw"].T @ h_unit)
        neg_idxs = [i for i, f in enumerate(ha_obj["freqs_cm1"]) if f < -25.0]
        if neg_idxs:
            best_neg = max(neg_idxs, key=lambda i: float(ovs[i]))
            if float(ovs[best_neg]) >= 0.25:
                return ha_obj["modes_mw"][:, best_neg], float(ovs[best_neg]), int(best_neg)
        ib = int(np.argmax(ovs))
        if float(ovs[ib]) >= 0.30:
            return ha_obj["modes_mw"][:, ib], float(ovs[ib]), int(ib)
        return ha_obj["modes_mw"][:, 0], float(ovs[0]), 0

    prev_mode, ov_hint, idx_m = _pick_mode(ha, mode_hint)
    max_f, rms_f = _forces_metrics(grad)
    _log(
        f"[HF-SEED {name}] init E={e_ha:.6f} maxF={max_f:.4f} N_imag={ha['n_imag']} "
        f"freqs[:4]={[round(float(x),1) for x in ha['freqs_cm1'][:4]]} pick={idx_m} ov_hint={ov_hint:.3f}"
    )

    trust_A = 0.08
    steps_since_exact = 0
    hess_exact = True
    best_state = (cur.copy(), e_ha, grad.copy(), H_2d.copy(), dm0, prev_mode.copy(), True)
    best_score = (0 if (ha["n_imag"] == 1 and ha["freqs_cm1"][0] <= -50.0) else abs(ha["n_imag"] - 1) + 1, max_f)
    consec_rej = 0
    n_steps = 0

    for step in range(1, max_steps + 1):
        max_f, rms_f = _forces_metrics(grad)
        if max_f <= 0.015 and rms_f <= 0.008 and hess_exact:
            ha_c = _harmonic_analysis(symbols, cur, H_2d)
            if ha_c["n_imag"] == 1 and ha_c["freqs_cm1"][0] <= -50.0:
                break
        if time.time() - t0 > budget_s:
            _log(f"[HF-SEED {name}] hit budget {budget_s:.0f}s at step {step-1} (maxF={max_f:.4f})")
            break

        if (not hess_exact) and steps_since_exact >= 7 and n_exact < 4 and (time.time() - t0) < budget_s - 20.0:
            e_ha, grad, H_2d, mf = _hf_eval(symbols, cur, charge=charge, spin=spin, do_hess=True, solvent_model=SOLVENT_MODEL, dm0=dm0)
            n_exact += 1
            hess_exact = True
            steps_since_exact = 0
            dm0 = mf.make_rdm1()
            ha_r = _harmonic_analysis(symbols, cur, H_2d)
            prev_mode, _, _ = _pick_mode(ha_r, prev_mode)
            max_f, rms_f = _forces_metrics(grad)
            sc = (0 if (ha_r["n_imag"] == 1 and ha_r["freqs_cm1"][0] <= -50.0) else abs(ha_r["n_imag"] - 1) + 1, max_f)
            if sc < best_score:
                best_score = sc
                best_state = (cur.copy(), e_ha, grad.copy(), H_2d.copy(), dm0, prev_mode.copy(), True)
            if max_f <= 0.025 and ha_r["n_imag"] == 1 and ha_r["freqs_cm1"][0] <= -50.0:
                break

        dx_ang, chosen_mode, _, ov, n_neg = _prfo_step(
            symbols, cur, grad, H_2d, prev_mode_mw=prev_mode, max_step_A=trust_A, min_mode_overlap=0.35
        )
        disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
        if disp < 1e-5:
            break
        cand = _shift_com(symbols, cur + dx_ang)
        try:
            _check_min_distance(symbols, cand, f"hf_{name}_{step}", floor_A=0.70)
            e_new, g_new, _, mf_new = _hf_eval(
                symbols, cand, charge=charge, spin=spin, do_hess=False,
                solvent_model=SOLVENT_MODEL, dm0=dm0 if disp < 0.25 else None,
            )
        except (RuntimeError, ValueError):
            trust_A = max(0.012, trust_A * 0.5)
            consec_rej += 1
            if consec_rej >= 5:
                break
            continue

        nf, _ = _forces_metrics(g_new)
        if (abs(e_new - e_ha) > 0.08 or nf > max(max_f * 2.2, 2.0)) and trust_A > 0.016:
            trust_A = max(0.012, trust_A * 0.5)
            consec_rej += 1
            if consec_rej >= 5:
                break
            continue

        consec_rej = 0
        dx_bohr = (cand - cur).reshape(-1) * qc.ANG_TO_BOHR
        dg = (g_new - grad).reshape(-1)
        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        prev_mode = chosen_mode
        H_2d = _bofill_update(H_2d, dx_bohr, dg)
        hess_exact = False
        steps_since_exact += 1
        n_steps = step
        trust_A = min(0.09, trust_A * 1.15) if nf < max_f else max(0.012, trust_A * 0.72)

    if not hess_exact:
        e_ha, grad, H_2d, mf = _hf_eval(symbols, cur, charge=charge, spin=spin, do_hess=True, solvent_model=SOLVENT_MODEL, dm0=dm0)
        n_exact += 1
        hess_exact = True
    cur = _shift_com(symbols, cur)
    ha_f = _harmonic_analysis(symbols, cur, H_2d)
    max_f, rms_f = _forces_metrics(grad)

    # Compare final vs best_state if final lost N_imag==1
    if best_score[0] == 0 and not (ha_f["n_imag"] == 1 and ha_f["freqs_cm1"][0] <= -50.0):
        cur, e_ha, grad, H_2d, dm0, prev_mode, _ = best_state
        cur = _shift_com(symbols, cur)
        e_ha, grad, H_2d, mf = _hf_eval(symbols, cur, charge=charge, spin=spin, do_hess=True, solvent_model=SOLVENT_MODEL, dm0=dm0)
        ha_f = _harmonic_analysis(symbols, cur, H_2d)
        max_f, rms_f = _forces_metrics(grad)

    dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, cur)
    mode_hint_f = _build_mode_hint_mw(symbols, cur, mode_break, mode_form)
    ov_final = float(abs(np.dot(ha_f["modes_mw"][:, 0], mode_hint_f)))
    dists = _pair_distances(cur, key_pairs)
    imag_ok = bool(ha_f["n_imag"] == 1 and float(ha_f["freqs_cm1"][0]) <= -50.0)
    imag_mw = ha_f["modes_mw"][:, 0].reshape(len(symbols), 3)
    top_atoms = sorted(
        [(f"{symbols[i]}{i}", round(float(np.sum(imag_mw[i] ** 2)), 3)) for i in range(len(symbols))],
        key=lambda kv: kv[1], reverse=True,
    )[:5]

    out = {
        "id": name,
        "level": f"HF/3-21G (IEF-PCM, eps={EPS_298}, lebedev_order={LEBEDEV_ORDER})",
        "symmetry": False,
        "symbols": list(symbols),
        "charge": int(charge),
        "spin": int(spin),
        "n_atoms": len(symbols),
        "formula": _formula_counts(symbols),
        "energy_ha": round(float(e_ha), 9),
        "max_force_eV_A": round(max_f, 5),
        "rms_force_eV_A": round(rms_f, 5),
        "n_steps": int(n_steps),
        "n_exact_hess": int(n_exact),
        "n_imag": int(ha_f["n_imag"]),
        "n_imag_strict_1cm1": int(ha_f["n_imag_strict_1cm1"]),
        "imag_freq_cm1": round(float(ha_f["freqs_cm1"][0]), 2),
        "freqs_first_6_cm1": [round(float(x), 1) for x in ha_f["freqs_cm1"][:6]],
        "seed_n_imag_1_verified": imag_ok,
        "converged_fmax_0p03": bool(max_f < FMAX_RUBRIC_EV_A),
        "mode_hint_overlap": round(ov_final, 4),
        "top_imag_atom_participation": dict(top_atoms),
        "key_distances_A": dists,
        "dipole_com_debye": round(dip_mag, 4),
        "dipole_com_vec_debye": dip_vec,
        "coords_ang": _coords_round(cur),
        "imag_mode_cart": [[round(float(x), 6) for x in row] for row in ha_f["modes_cart"][:, 0].reshape(len(symbols), 3)],
        "wall_s": round(time.time() - t0, 2),
        "_raw_coords": cur,
        "_raw_hess": H_2d,
        "_raw_mode_mw": ha_f["modes_mw"][:, 0],
    }
    _log(
        f"[HF-SEED {name}] DONE n_imag={ha_f['n_imag']} nu*={ha_f['freqs_cm1'][0]:.1f} "
        f"maxF={max_f:.4f} ov={ov_final:.3f} d={dists} top={top_atoms[:3]} wall={out['wall_s']:.1f}s"
    )
    return out


# ---------------------------------------------------------------------------
# Reference monomer energies (apples-to-apples SVP/TZVP, g=2/3, leb=17)
# ---------------------------------------------------------------------------
def _compute_matched_refs() -> Dict[str, Any]:
    _log("[REFS] Computing matched reference energies (glycolaldehyde, H2O, HN=CHOH) at eps=78.4 & 60.9...")
    s2v = json.loads(S2_VALLEYS_JSON.read_text(encoding="utf-8"))["valleys"]
    ga_old = json.loads(MON_GA_JSON.read_text(encoding="utf-8"))

    refs: Dict[str, Any] = {}
    # 1. H2O & HN=CHOH (already optimized at exact DF-B3LYP/def2-SVP g=2, leb=17 in sprint2_formose_valleys)
    for key in ("H2O", "HN_CHOH"):
        v = s2v[key]
        syms = v["symbols"]
        coords = np.asarray(v["coords_ang"], dtype=float)
        sp_pair = _compute_tzvp_sp_pair(syms, coords, charge=0, spin=0, sp_basis=SP_BASIS_NEUTRAL)
        refs[key] = {
            "source": "sprint2_formose_valleys.json (exact g=2, leb=17 SVP opt+Hess N_imag=0)",
            "symbols": syms,
            "charge": 0,
            "spin": 0,
            "n_imag": v["n_imag"],
            "E_svp_ha": float(v["E_svp_ha"]),
            "G_corr_298K_1M_ha": float(v["thermo_298K_rrho"]["G_1M_sigma_ideal_ha"]) - float(v["E_svp_ha"]),
            "G_corr_353K_1M_ha": float(v["thermo_353K_rrho"]["G_1M_sigma_ideal_ha"]) - float(v["E_svp_ha"]),
            "E_tzvp_eps78p4_ha": sp_pair["eps_78p4"]["energy_ha"],
            "E_tzvp_eps60p9_ha": sp_pair["eps_60p9"]["energy_ha"],
            "dipole_tzvp_eps78p4_debye": sp_pair["eps_78p4"]["dipole_com_debye"],
            "dipole_tzvp_eps60p9_debye": sp_pair["eps_60p9"]["dipole_com_debye"],
        }

    # 2. Glycolaldehyde (monomer_glycolaldehyde.json was g=3, leb=11 -> re-evaluate exact g=2, leb=17 SVP + Hess!)
    ga_syms = ga_old["symbols"]
    ga_coords = _shift_com(ga_syms, np.asarray(ga_old["coords_ang"], dtype=float))
    e_svp, g_svp, H_ga, mf_ga = _dft_eval(
        ga_syms, ga_coords, basis=OPT_BASIS_NEUTRAL, charge=0, spin=0,
        grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=True,
    )
    ha_ga = _harmonic_analysis(ga_syms, ga_coords, H_ga)
    max_f_ga, _ = _forces_metrics(g_svp)
    th298 = qc.native_pyscf_thermo_summary(ga_syms, ga_coords, e_svp, H_ga, basis=OPT_BASIS_NEUTRAL, T_K=298.15)
    th353 = qc.native_pyscf_thermo_summary(ga_syms, ga_coords, e_svp, H_ga, basis=OPT_BASIS_NEUTRAL, T_K=353.15)
    sp_ga = _compute_tzvp_sp_pair(ga_syms, ga_coords, charge=0, spin=0, sp_basis=SP_BASIS_NEUTRAL)
    # 1 atm -> 1 M standard state correction: RT * ln(V_1atm / V_1M) = RT * ln(R*T*1000/P)
    def _dG_1atm_to_1M_ha(T_K: float) -> float:
        return (_R_KCAL_MOL_K * T_K * math.log((_R_J_MOL_K * T_K / _P_ATM_PA) * 1000.0 * _C_STD_M)) / HA_TO_KCAL_MOL

    refs["glycolaldehyde"] = {
        "source": "monomer_glycolaldehyde.json geometry evaluated at exact g=2, leb=17 DF-B3LYP/def2-SVP + Hess",
        "symbols": ga_syms,
        "charge": 0,
        "spin": 0,
        "n_imag": int(ha_ga["n_imag"]),
        "max_force_eV_A": round(max_f_ga, 5),
        "E_svp_ha": float(e_svp),
        "G_corr_298K_1M_ha": float((th298["G_tot_ha"] - e_svp) + _dG_1atm_to_1M_ha(298.15)),
        "G_corr_353K_1M_ha": float((th353["G_tot_ha"] - e_svp) + _dG_1atm_to_1M_ha(353.15)),
        "E_tzvp_eps78p4_ha": sp_ga["eps_78p4"]["energy_ha"],
        "E_tzvp_eps60p9_ha": sp_ga["eps_60p9"]["energy_ha"],
        "dipole_tzvp_eps78p4_debye": sp_ga["eps_78p4"]["dipole_com_debye"],
        "dipole_tzvp_eps60p9_debye": sp_ga["eps_60p9"]["dipole_com_debye"],
    }
    _log(
        f"[REFS] GA E_svp={e_svp:.7f} E_tzvp(78.4)={sp_ga['eps_78p4']['energy_ha']:.7f} N_imag={ha_ga['n_imag']} maxF={max_f_ga:.4f} | "
        f"H2O E_tzvp(78.4)={refs['H2O']['E_tzvp_eps78p4_ha']:.7f} | "
        f"HN=CHOH E_tzvp(78.4)={refs['HN_CHOH']['E_tzvp_eps78p4_ha']:.7f}"
    )
    return refs


def _barrier_summary(ts_rec: Dict[str, Any], sp_pair: Dict[str, Any], reactants: Sequence[Dict[str, Any]], water_partner_55M: bool = True) -> Dict[str, Any]:
    """Electronic and 1 M / 55.5 M RRHO barrier estimates vs separated reactants."""
    def _dG_1atm_to_1M_ha(T_K: float) -> float:
        return (_R_KCAL_MOL_K * T_K * math.log((_R_J_MOL_K * T_K / _P_ATM_PA) * 1000.0 * _C_STD_M)) / HA_TO_KCAL_MOL

    e_r_svp = sum(r["E_svp_ha"] for r in reactants)
    e_r_78 = sum(r["E_tzvp_eps78p4_ha"] for r in reactants)
    e_r_61 = sum(r["E_tzvp_eps60p9_ha"] for r in reactants)

    dE_svp = (ts_rec["energy_ha"] - e_r_svp) * HA_TO_KCAL_MOL
    dE_78 = (sp_pair["eps_78p4"]["energy_ha"] - e_r_78) * HA_TO_KCAL_MOL
    dE_61 = (sp_pair["eps_60p9"]["energy_ha"] - e_r_61) * HA_TO_KCAL_MOL

    # Free energy barrier at 1 M standard state (using SVP thermo corrections + TZVP electronic energy)
    g_corr_ts_298 = (ts_rec["native_thermo_298K"]["G_tot_ha"] - ts_rec["energy_ha"]) + _dG_1atm_to_1M_ha(298.15)
    g_corr_ts_353 = (ts_rec["native_thermo_353K"]["G_tot_ha"] - ts_rec["energy_ha"]) + _dG_1atm_to_1M_ha(353.15)
    g_corr_r_298 = sum(r["G_corr_298K_1M_ha"] for r in reactants)
    g_corr_r_353 = sum(r["G_corr_353K_1M_ha"] for r in reactants)

    dG_1M_298_svp = (ts_rec["energy_ha"] + g_corr_ts_298 - (e_r_svp + g_corr_r_298)) * HA_TO_KCAL_MOL
    dG_1M_298_tzvp = (sp_pair["eps_78p4"]["energy_ha"] + g_corr_ts_298 - (e_r_78 + g_corr_r_298)) * HA_TO_KCAL_MOL
    dG_1M_353_tzvp61 = (sp_pair["eps_60p9"]["energy_ha"] + g_corr_ts_353 - (e_r_61 + g_corr_r_353)) * HA_TO_KCAL_MOL

    # Pseudo-first-order correction for 1 bulk water partner (55.5 M)
    water_corr_298 = -_R_KCAL_MOL_K * 298.15 * math.log(qc.BULK_WATER_M) if water_partner_55M else 0.0
    water_corr_353 = -_R_KCAL_MOL_K * 353.15 * math.log(qc.BULK_WATER_M) if water_partner_55M else 0.0
    dG_eff_298 = dG_1M_298_tzvp + water_corr_298
    dG_eff_353 = dG_1M_353_tzvp61 + water_corr_353

    # Eyring (uncorrected kappa=1 and Wigner tunneling estimate)
    def _eyring(dG_kcal: float, T_K: float, nu_cm1: float) -> Dict[str, Any]:
        k_tst = (_KB_J_K * T_K / _H_J_S) * math.exp(-dG_kcal / (_R_KCAL_MOL_K * T_K))
        x = (_H_J_S * (abs(nu_cm1) * 2.99792458e10)) / (_KB_J_K * T_K)
        kappa_w = 1.0 + (x * x) / 24.0
        k_w = k_tst * kappa_w
        t_half_s = math.log(2.0) / k_w if k_w > 0 else float("inf")
        return {
            "dG_dag_kcal_mol": round(dG_kcal, 3),
            "kappa_wigner": round(kappa_w, 3),
            "k_eyring_wigner_s1": float(f"{k_w:.3e}"),
            "t_half_s": float(f"{t_half_s:.3e}"),
            "t_half_human": _human_time(t_half_s),
        }

    return {
        "dE_elec_svp_eps78p4_kcal_mol": round(dE_svp, 3),
        "dE_elec_tzvp_eps78p4_kcal_mol": round(dE_78, 3),
        "dE_elec_tzvp_eps60p9_kcal_mol": round(dE_61, 3),
        "dG_dag_1M_298K_svp_kcal_mol": round(dG_1M_298_svp, 3),
        "dG_dag_1M_298K_tzvp_eps78p4_kcal_mol": round(dG_1M_298_tzvp, 3),
        "dG_dag_1M_353K_tzvp_eps60p9_kcal_mol": round(dG_1M_353_tzvp61, 3),
        "dG_dag_eff_55p5M_H2O_298K_kcal_mol": round(dG_eff_298, 3),
        "dG_dag_eff_55p5M_H2O_353K_kcal_mol": round(dG_eff_353, 3),
        "eyring_298K_eff_55p5M_H2O": _eyring(dG_eff_298, 298.15, ts_rec["imag_freq_cm1"]),
        "eyring_353K_eff_55p5M_H2O": _eyring(dG_eff_353, 353.15, ts_rec["imag_freq_cm1"]),
        "note": "RRHO 1M barrier uses exact DF-B3LYP/def2-TZVP//def2-SVP energies (separate eps=78.4 and 60.9); IRC confirmation queued for Sprint #2.",
    }


def _human_time(sec: float) -> str:
    if not math.isfinite(sec):
        return ">1e30 yr"
    if sec < 1e-3:
        return f"{sec*1e6:.2f} us"
    if sec < 1.0:
        return f"{sec*1e3:.2f} ms"
    if sec < 60.0:
        return f"{sec:.2f} s"
    if sec < 3600.0:
        return f"{sec/60.0:.2f} min"
    if sec < 86400.0:
        return f"{sec/3600.0:.2f} hr"
    if sec < 3.15576e7:
        return f"{sec/86400.0:.2f} days"
    yr = sec / 3.15576e7
    if yr < 1e4:
        return f"{yr:.2f} yr"
    return f"{yr:.2e} yr"


# ---------------------------------------------------------------------------
# Sprint #2 HF/3-21G(IEF-PCM) TS seed geometries
# ---------------------------------------------------------------------------
def _sprint2_seed_specs() -> List[Dict[str, Any]]:
    return [
        # 1. TS_R09_cannizzaro_anion: CH2(OH)O- + CH2O -> HCOOH + CH3O- (10 atoms, C2H5O3-, q=-1)
        #    Anti OH orientation so it tracks clean intermolecular C-H-C hydride transfer (not concerted OH->O)
        {
            "id": "TS_R09_cannizzaro_anion",
            "equation": "CH2(OH)O- + CH2O -> HCOOH + CH3O-",
            "reaction_class": "parasitic_tar_trap_Cannizzaro_pure_hydride_transfer",
            "symbols": ["C", "O", "O", "H", "H", "H", "C", "O", "H", "H"],
            # Donor CH2(OH)O-: 0 C_d, 1 O_d(- -> =O), 2 O_dh(OH, trans), 3 H_dh(on O2, away), 4 H_d_spec, 5 H_hyd(transfer)
            # Acceptor CH2O:   6 C_a, 7 O_a, 8 H_a1, 9 H_a2
            "coords": [
                (-1.35,  0.00,  0.00),   # 0 C_d
                (-1.68,  1.21,  0.10),   # 1 O_d (alkoxide -> carbonyl)
                (-2.08, -0.82, -0.89),   # 2 O_dh (OH)
                (-2.98, -0.90, -0.58),   # 3 H_dh (pointing AWAY from CH2O!)
                (-1.55, -0.52,  0.95),   # 4 H_d_spec
                ( 0.00,  0.02,  0.02),   # 5 H_hyd (in flight between C0 and C6)
                ( 1.38,  0.05,  0.02),   # 6 C_a
                ( 1.80, -1.14,  0.05),   # 7 O_a (carbonyl -> methoxide)
                ( 1.65,  0.66,  0.88),   # 8 H_a1
                ( 1.68,  0.64, -0.84),   # 9 H_a2
            ],
            "charge": -1,
            "spin": 0,
            "mode_break": [(0, 5)],
            "mode_form": [(5, 6)],
            "key_pairs": [("Cd-Hhyd", 0, 5), ("Hhyd-Ca", 5, 6), ("Cd-Od", 0, 1), ("Ca-Oa", 6, 7), ("Cd-Odh", 0, 2), ("Hdh-Oa", 3, 7)],
            "sprint2_basis_note": "MANDATORY ANION DIFFUSE BASIS: def2-SVPD opt/Hess/IRC + def2-TZVPD SP.",
        },
        # 2. TS_R10_mgx_dehyd_w1: Glyceraldehyde + H2O -> MGX_enol + 2 H2O (15 atoms, C3H8O4, q=0)
        #    Direct 6-membered cyclic beta-elimination: C2-H2 -> Ow -> O3(leaving OH) as C3-O3 breaks
        {
            "id": "TS_R10_mgx_dehyd_w1",
            "equation": "HOCH2-CH(OH)-CHO + H2O -> CH2=C(OH)-CHO + 2 H2O",
            "reaction_class": "parasitic_MGX_dehydration_6ring_water_relay",
            "symbols": ["C", "O", "H", "C", "O", "H", "H", "C", "O", "H", "H", "H", "O", "H", "H"],
            # 0 C1, 1 O1, 2 H1 | 3 C2, 4 O2, 5 H2o, 6 H2(->Ow) | 7 C3, 8 O3(leave), 9 H3o, 10 H3a, 11 H3b | 12 Ow, 13 Hw1(->O3), 14 Hw2
            "coords": [
                (-2.00,  0.00,  0.05),   # 0 C1 (CHO)
                (-2.32,  1.18, -0.05),   # 1 O1
                (-2.78, -0.77,  0.15),   # 2 H1
                (-0.55, -0.35,  0.05),   # 3 C2
                (-0.35, -1.72,  0.02),   # 4 O2 (OH)
                (-1.18, -2.18, -0.05),   # 5 H2o
                (-0.08,  0.15,  1.32),   # 6 H2 (C2 -> Ow)
                ( 0.45,  0.22, -0.78),   # 7 C3 (CH2OH)
                ( 1.92,  0.70,  0.10),   # 8 O3 (leaving OH)
                ( 2.65,  0.12, -0.10),   # 9 H3o
                ( 0.56, -0.32, -1.72),   # 10 H3a
                ( 0.35,  1.28, -0.92),   # 11 H3b
                ( 0.52,  0.85,  2.15),   # 12 Ow
                ( 1.32,  0.85,  1.30),   # 13 Hw1 (Ow -> O3)
                ( 0.25,  1.76,  2.35),   # 14 Hw2
            ],
            "charge": 0,
            "spin": 0,
            "mode_break": [(3, 6), (12, 13), (7, 8)],
            "mode_form": [(6, 12), (13, 8)],
            "key_pairs": [("C2-H2", 3, 6), ("H2-Ow", 6, 12), ("Ow-Hw1", 12, 13), ("Hw1-O3", 13, 8), ("C3-O3", 7, 8), ("C2-C3", 3, 7)],
            "sprint2_basis_note": "Neutral DF-B3LYP/def2-SVP opt/Hess/IRC + def2-TZVP SP. Product enol CH2=C(OH)-CHO tautomerizes to methylglyoxal (CH3-CO-CHO).",
        },
        # 3. TS_F5_retro_aldol_C4: C4 aldotetrose C3-alkoxide [HOCH2-CH(O-)-CH(OH)-CHO] -> HOCH2-CHO + [HOCH=CHO]-
        #    (15 atoms, C4H7O4-, q=-1, spin=0 — literal 1 -> 2 C-C cleavage!)
        #    Note: Erythrose/threose C3-alkoxide is the exact [C4H7O4]- isomer that cleaves directly to glycolaldehyde + [HOCH=CHO]-.
        {
            "id": "TS_F5_retro_aldol_C4",
            "equation": "[HOCH2-CH(O-)-CH(OH)-CHO] -> HOCH2-CHO + [HOCH=CHO]-",
            "reaction_class": "formose_1_to_2_C2C3_retro_aldol_fission",
            "symbols": ["C", "O", "H", "C", "O", "H", "H", "C", "O", "H", "C", "O", "H", "H", "H"],
            # Fragment A (forming enolate [OCH-CH(OH)]-): 0 C1, 1 O1, 2 H1, 3 C2, 4 O2, 5 H2o, 6 H2
            # Fragment B (forming glycolaldehyde HOCH2-CHO): 7 C3, 8 O3(alkoxide->=O), 9 H3, 10 C4, 11 O4, 12 H4o, 13 H4a, 14 H4b
            "coords": [
                (-2.10, -0.05,  0.00),   # 0 C1
                (-2.55,  1.12,  0.05),   # 1 O1
                (-2.78, -0.92, -0.02),   # 2 H1
                (-0.72, -0.25, -0.05),   # 3 C2 (breaking C2-C3)
                (-0.22, -1.52, -0.05),   # 4 O2 (OH)
                (-0.98, -2.10,  0.02),   # 5 H2o
                (-0.18,  0.55, -0.58),   # 6 H2
                ( 1.25,  0.05,  0.55),   # 7 C3
                ( 1.50,  1.25,  0.70),   # 8 O3 (alkoxide -> carbonyl)
                ( 1.22, -0.58,  1.45),   # 9 H3
                ( 2.15, -0.62, -0.45),   # 10 C4
                ( 1.65, -1.92, -0.78),   # 11 O4 (OH, H-bond to O2)
                ( 1.28, -2.28,  0.04),   # 12 H4o (bonded to O4, ~1.7 A H-bond to O2)
                ( 2.25, -0.05, -1.38),   # 13 H4a
                ( 3.15, -0.68, -0.02),   # 14 H4b
            ],
            "charge": -1,
            "spin": 0,
            "mode_break": [(3, 7)],
            "mode_form": [],
            "key_pairs": [("C2-C3", 3, 7), ("C3-O3", 7, 8), ("C1-C2", 0, 3), ("C1-O1", 0, 1), ("O2-H4o", 4, 12)],
            "sprint2_basis_note": "MANDATORY ANION DIFFUSE BASIS: def2-SVPD opt/Hess/IRC + def2-TZVPD SP. Exact isomer note: aldotetrose C3-alkoxide [C4H7O4]- (not ketose erythrulose) yields glycolaldehyde + [HOCH=CHO]- in 1 step.",
        },
        # 4. TS_F1_enol_Mg2plus: [glycolaldehyde + Mg(OH)+ + H2O] -> [Mg2+-enediolate + 2 H2O]
        #    (14 atoms, C2H7MgO4+, q=+1, spin=0 — metal-assisted C2-H deprotonation / enolization!)
        {
            "id": "TS_F1_enol_Mg2plus",
            "equation": "[HOCH2-CHO + Mg(OH) + H2O]+ -> [HOCH=CHO-Mg + 2 H2O]+",
            "reaction_class": "Mg2plus_chelated_enolization_general_base",
            "symbols": ["C", "O", "H", "C", "O", "H", "H", "H", "Mg", "O", "H", "O", "H", "H"],
            "coords": [
                (-1.05, -0.45, -0.05),   # 0 C1
                (-0.48,  0.67,  0.00),   # 1 O1 (chelated to Mg)
                (-2.15, -0.56, -0.05),   # 2 H1
                (-0.22, -1.65, -0.08),   # 3 C2
                ( 1.15, -1.35, -0.15),   # 4 O2 (chelated to Mg)
                ( 0.18, -1.42,  1.25),   # 5 H2a (C2 -> O_base 9)
                (-0.55, -2.55, -0.55),   # 6 H2b
                ( 1.62, -1.80, -0.88),   # 7 H2o
                ( 1.45,  0.58,  0.02),   # 8 Mg2+
                ( 0.62, -0.45,  1.88),   # 9 O_base (Mg-OH abstracting H2a)
                ( 1.28, -0.40,  2.58),   # 10 H_base
                ( 3.25,  1.25, -0.35),   # 11 O_w (spectator water on Mg)
                ( 3.70,  1.92,  0.18),   # 12 H_w1
                ( 3.82,  0.80, -0.98),   # 13 H_w2
            ],
            "charge": 1,
            "spin": 0,
            "mode_break": [(3, 5)],
            "mode_form": [(5, 9)],
            "key_pairs": [("C2-H2a", 3, 5), ("H2a-Ob", 5, 9), ("Mg-O1", 8, 1), ("Mg-O2", 8, 4), ("Mg-Ob", 8, 9), ("Mg-Ow", 8, 11)],
            "sprint2_basis_note": "14 atoms (C2H7MgO4+, q=+1). Cationic DF-B3LYP/def2-SVP opt/Hess/IRC + def2-TZVP SP. Tests Mg2+ chelation + coordinated OH- general-base catalysis of glycolaldehyde enolization.",
        },
    ]


def _run_all_sprint2_seeds() -> Dict[str, Any]:
    seeds_out: Dict[str, Any] = {
        "schema_version": "1.0",
        "cycle_id": "exp22_rung4_formose_ts_and_irc_marathon",
        "sprint": 1,
        "expert_id": "prebiotic_tar_chemist",
        "level": f"HF/3-21G (IEF-PCM, eps={EPS_298}, lebedev_order={LEBEDEV_ORDER})",
        "symmetry": False,
        "seeds": {},
    }
    specs = _sprint2_seed_specs()
    # Backup fallback for TS_R10_mgx_dehyd_w1: 8-ring triose 1,2-enediol + H2O beta-elimination
    enediol_fallback = {
        "id": "TS_R10_mgx_dehyd_w1",
        "equation": "HOCH2-C(OH)=CH(OH) + H2O -> CH2=C(OH)-CHO + 2 H2O",
        "reaction_class": "parasitic_MGX_dehydration_8ring_enediol_water_relay",
        "symbols": ["C", "O", "H", "H", "C", "O", "H", "C", "O", "H", "H", "H", "O", "H", "H"],
        # 0 C1, 1 O1, 2 H1o(->Ow), 3 H1 | 4 C2, 5 O2, 6 H2o | 7 C3, 8 O3(leave), 9 H3o, 10 H3a, 11 H3b | 12 Ow, 13 Hw1(->O3), 14 Hw2
        "coords": [
            (-1.25,  0.40,  0.00),   # 0 C1
            (-1.05,  1.65,  0.08),   # 1 O1
            ( 0.08,  1.95,  0.15),   # 2 H1o (O1 -> Ow)
            (-2.28,  0.06, -0.05),   # 3 H1
            (-0.22, -0.50, -0.02),   # 4 C2
            (-0.45, -1.85, -0.08),   # 5 O2
            (-1.38, -2.06, -0.05),   # 6 H2o
            ( 1.15,  0.02, -0.10),   # 7 C3
            ( 2.25,  0.80,  0.90),   # 8 O3 (leaving OH)
            ( 3.12,  0.42,  0.75),   # 9 H3o
            ( 1.38, -0.55, -1.00),   # 10 H3a
            ( 1.80,  0.82, -0.45),   # 11 H3b
            ( 1.12,  2.18,  0.22),   # 12 Ow
            ( 1.82,  1.52,  0.72),   # 13 Hw1 (Ow -> O3)
            ( 1.25,  2.98,  0.75),   # 14 Hw2
        ],
        "charge": 0,
        "spin": 0,
        "mode_break": [(1, 2), (12, 13), (7, 8)],
        "mode_form": [(2, 12), (13, 8)],
        "key_pairs": [("O1-H1o", 1, 2), ("H1o-Ow", 2, 12), ("Ow-Hw1", 12, 13), ("Hw1-O3", 13, 8), ("C3-O3", 7, 8), ("C2-C3", 4, 7)],
        "sprint2_basis_note": "Neutral DF-B3LYP/def2-SVP opt/Hess/IRC + def2-TZVP SP. Enediol vinylogous beta-elimination (8-membered H2O-bridged relay).",
    }

    for sp in specs:
        sid = sp["id"]
        _log(f"[SEEDS] Running HF/3-21G(IEF-PCM) pre-opt for {sid} ({len(sp['symbols'])} atoms, q={sp['charge']})...")
        try:
            res = _hf_pcm_preopt_seed(
                sid, sp["symbols"], np.asarray(sp["coords"], dtype=float),
                sp["charge"], sp["spin"], sp["key_pairs"], sp["mode_break"], sp["mode_form"],
                max_steps=26, budget_s=110.0,
            )
            res["equation"] = sp["equation"]
            res["reaction_class"] = sp["reaction_class"]
            res["sprint2_basis_note"] = sp["sprint2_basis_note"]
        except Exception as exc:
            _log(f"[SEEDS] {sid} primary failed: {exc}")
            res = {"id": sid, "error": str(exc), "seed_n_imag_1_verified": False}

        # Fallback for TS_R10_mgx_dehyd_w1 if direct 6-ring didn't find N_imag==1
        if sid == "TS_R10_mgx_dehyd_w1" and not res.get("seed_n_imag_1_verified"):
            _log("[SEEDS] TS_R10 primary lacked N_imag=1; testing 8-ring triose 1,2-enediol + H2O relay...")
            try:
                res2 = _hf_pcm_preopt_seed(
                    sid + "_enediol", enediol_fallback["symbols"], np.asarray(enediol_fallback["coords"], dtype=float),
                    enediol_fallback["charge"], enediol_fallback["spin"], enediol_fallback["key_pairs"],
                    enediol_fallback["mode_break"], enediol_fallback["mode_form"],
                    max_steps=26, budget_s=110.0,
                )
                res2["equation"] = enediol_fallback["equation"]
                res2["reaction_class"] = enediol_fallback["reaction_class"]
                res2["sprint2_basis_note"] = enediol_fallback["sprint2_basis_note"]
                res["fallback_enediol_attempt"] = {k: v for k, v in res2.items() if not k.startswith("_raw")}
                if res2.get("seed_n_imag_1_verified"):
                    res2["primary_glyceraldehyde_6ring_attempt"] = {k: v for k, v in res.items() if not k.startswith("_raw") and k != "fallback_enediol_attempt"}
                    res = res2
                    res["id"] = sid
            except Exception as exc2:
                _log(f"[SEEDS] TS_R10 enediol fallback failed: {exc2}")

        clean_res = {k: v for k, v in res.items() if not k.startswith("_raw")}
        seeds_out["seeds"][sid] = clean_res
        _save_json(SEEDS_JSON, seeds_out)

    return seeds_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all", choices=["all", "f1", "r08taut", "refs", "seeds"])
    args = parser.parse_args()

    t_start = time.time()
    _log(f"=== exp22 Sprint #1 [SME-3] start phase={args.phase} threads=2 max_mem={MAX_MEMORY_MB}MB ===")

    existing: Dict[str, Any] = {}
    if OUTPUT_JSON.exists():
        try:
            existing = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    out: Dict[str, Any] = {
        "schema_version": "1.0",
        "cycle_id": "exp22_rung4_formose_ts_and_irc_marathon",
        "rung": 4,
        "sprint": 1,
        "expert_id": "prebiotic_tar_chemist",
        "method": {
            "opt_hess": f"DF-{XC}/{OPT_BASIS_NEUTRAL} + {SOLVENT_MODEL}(eps={EPS_298}, g={OPT_GRID_LEVEL}, leb={LEBEDEV_ORDER}, aux={DF_AUXBASIS})",
            "sp_298K": f"DF-{XC}/{SP_BASIS_NEUTRAL} + {SOLVENT_MODEL}(eps={EPS_298}, g={SP_GRID_LEVEL}, leb={LEBEDEV_ORDER}, aux={DF_AUXBASIS})",
            "sp_353K_ref": f"DF-{XC}/{SP_BASIS_NEUTRAL} + {SOLVENT_MODEL}(eps={EPS_353}, g={SP_GRID_LEVEL}, leb={LEBEDEV_ORDER}, aux={DF_AUXBASIS})",
            "symmetry": False,
            "threads": 2,
            "max_memory_MB": MAX_MEMORY_MB,
            "shared_module": "src/quantum_core.py",
        },
        "transition_states": existing.get("transition_states", {}),
        "reference_monomers": existing.get("reference_monomers", {}),
        "barriers_vs_separated": existing.get("barriers_vs_separated", {}),
        "sprint2_seeds_path": "results/rung4_self_copying_loop/checkpoints/exp22_hf321g_seeds.json",
    }

    # --- Task 1: TS_F1_enol_w1 (resume from step 12) ---
    if args.phase in ("all", "f1"):
        f1_ckpt = json.loads(TS_F1_STEPS_JSON.read_text(encoding="utf-8"))
        step12 = next(h for h in f1_ckpt["history"] if h["step"] == 12)
        f1_syms = ["C", "O", "H", "C", "O", "H", "H", "H", "O", "H", "H"]
        f1_pairs = [("C2-H2a", 3, 5), ("H2a-Ow", 5, 8), ("Ow-Hw1", 8, 9), ("Hw1-O1", 9, 1), ("C1-O1", 0, 1), ("C1-C2", 0, 3)]
        _log(f"[TS_F1_enol_w1] Resuming from exp21 step 12 (E={step12['energy_ha']}, maxF={step12['max_force_eV_A']})...")
        ts_f1 = _damped_prfo_converge_dft(
            "TS_F1_enol_w1",
            f1_syms,
            np.asarray(step12["coords_ang"], dtype=float),
            charge=0,
            spin=0,
            key_pairs=f1_pairs,
            start_with_exact_hess=True,
            max_steps=20,
            init_trust_A=0.025,
            max_trust_A=0.035,
            min_trust_A=0.004,
            max_exact_hess=4,
            budget_s=450.0,
            ckpt_prefix="exp22",
        )
        sp_f1 = _compute_tzvp_sp_pair(f1_syms, np.asarray(ts_f1["coords_ang"], dtype=float), charge=0, spin=0)
        ts_f1["equation"] = "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O"
        ts_f1["resumed_from"] = "checkpoints/s3_prfo_TS_F1_enol_w1_steps.json (step 12)"
        ts_f1["def2_tzvp_sp"] = sp_f1
        ts_f1["spin_balance"] = qc.verify_reaction_spin_balance([0, 0], 0, [0, 0])
        out["transition_states"]["TS_F1_enol_w1"] = ts_f1
        _save_json(OUTPUT_JSON, out)

    # --- Task 2: TS_R08_taut ---
    if args.phase in ("all", "r08taut"):
        exp21_seeds = json.loads(HF_SEEDS_EXP21_JSON.read_text(encoding="utf-8"))
        r08_seed_json = exp21_seeds["TS_R08_taut"]
        r08_syms = r08_seed_json["symbols"]
        r08_pairs = [("O4-H5", 4, 5), ("H5-O6", 5, 6), ("O6-H8", 6, 8), ("H8-N2", 8, 2), ("C0-N2", 0, 2), ("C0-O4", 0, 4)]
        _log("[TS_R08_taut] Phase 0: HF/3-21G(IEF-PCM, eps=78.4) pre-opt from exp21 gas seed...")
        r08_hf = _hf_pcm_preopt_seed(
            "TS_R08_taut", r08_syms, np.asarray(r08_seed_json["coords_A"], dtype=float),
            charge=0, spin=0, key_pairs=r08_pairs,
            mode_break=[(4, 5), (6, 8)], mode_form=[(5, 6), (8, 2)],
            max_steps=16, budget_s=75.0,
        )
        _log("[TS_R08_taut] Phase 1: DF-B3LYP/def2-SVP(IEF-PCM) damped Baker P-RFO + exact Hessian...")
        ts_r08 = _damped_prfo_converge_dft(
            "TS_R08_taut",
            r08_syms,
            r08_hf["_raw_coords"],
            charge=0,
            spin=0,
            key_pairs=r08_pairs,
            init_hess=r08_hf["_raw_hess"],
            init_mode_mw=r08_hf["_raw_mode_mw"],
            start_with_exact_hess=False,
            max_steps=22,
            init_trust_A=0.045,
            max_trust_A=0.055,
            min_trust_A=0.004,
            max_exact_hess=4,
            budget_s=420.0,
            ckpt_prefix="exp22",
        )
        sp_r08 = _compute_tzvp_sp_pair(r08_syms, np.asarray(ts_r08["coords_ang"], dtype=float), charge=0, spin=0)
        ts_r08["equation"] = "HN=CHOH + H2O -> HCONH2 + H2O"
        ts_r08["hf321g_pcm_preopt"] = {k: v for k, v in r08_hf.items() if not k.startswith("_raw")}
        ts_r08["def2_tzvp_sp"] = sp_r08
        ts_r08["spin_balance"] = qc.verify_reaction_spin_balance([0, 0], 0, [0, 0])
        out["transition_states"]["TS_R08_taut"] = ts_r08
        _save_json(OUTPUT_JSON, out)

    # --- Reference monomers & barrier calculations ---
    if args.phase in ("all", "refs"):
        refs = _compute_matched_refs()
        out["reference_monomers"] = refs
        if "TS_F1_enol_w1" in out["transition_states"] and "glycolaldehyde" in refs and "H2O" in refs:
            t = out["transition_states"]["TS_F1_enol_w1"]
            out["barriers_vs_separated"]["TS_F1_enol_w1"] = _barrier_summary(
                t, t["def2_tzvp_sp"], [refs["glycolaldehyde"], refs["H2O"]], water_partner_55M=True
            )
        if "TS_R08_taut" in out["transition_states"] and "HN_CHOH" in refs and "H2O" in refs:
            t = out["transition_states"]["TS_R08_taut"]
            out["barriers_vs_separated"]["TS_R08_taut"] = _barrier_summary(
                t, t["def2_tzvp_sp"], [refs["HN_CHOH"], refs["H2O"]], water_partner_55M=True
            )
        _save_json(OUTPUT_JSON, out)

    # --- Task 3: Sprint #2 HF/3-21G(IEF-PCM) TS seeds ---
    if args.phase in ("all", "seeds"):
        seeds_out = _run_all_sprint2_seeds()
        out["sprint2_seeds_summary"] = {
            sid: {
                "seed_n_imag_1_verified": sv.get("seed_n_imag_1_verified", False),
                "n_imag": sv.get("n_imag"),
                "imag_freq_cm1": sv.get("imag_freq_cm1"),
                "max_force_eV_A": sv.get("max_force_eV_A"),
                "energy_ha": sv.get("energy_ha"),
                "key_distances_A": sv.get("key_distances_A"),
                "wall_s": sv.get("wall_s"),
            }
            for sid, sv in seeds_out["seeds"].items()
        }
        _save_json(OUTPUT_JSON, out)

    out["total_wall_s"] = round(time.time() - t_start, 2)
    _save_json(OUTPUT_JSON, out)
    _log(f"=== exp22 Sprint #1 [SME-3] COMPLETE in {out['total_wall_s']:.1f}s ===")


if __name__ == "__main__":
    main()
