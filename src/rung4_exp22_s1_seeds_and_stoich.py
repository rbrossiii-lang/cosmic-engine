#!/usr/bin/env python3
"""
Rung 4 (exp22 Sprint #1 / marathon sprint4) — Exact Stoichiometry/Spin Audit
and HF/3-21G Transition-State Pre-Seeds for Formose F1-F5 & Tar Competitors.

Mission Spine II: The Quantum Protocell Ladder
Expert: [SME-3] prebiotic_tar_chemist

Strict resource & hygiene rules:
- Strictly 1 CPU core (OMP/OPENBLAS/MKL/NUMEXPR=1, pyscf.lib.num_threads(1))
- Zero hardcoded /home/ paths (resolved via Path(__file__))
- Shared primitives imported from src/quantum_core.py
- Zero modification of state/locked_rubric.json or state/protocell_state.json
- All HF/3-21G geometries are strictly pre-seeds for Sprint 2 DF-B3LYP/def2-SVP(D)
  + IEF-PCM optimization/IRC (never reported as final Rung 4 barriers).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import gto, lib, scf
from pyscf.data import elements as pyscf_elements
from pyscf.hessian import rhf as rhf_hess
from pyscf.hessian import thermo as pyscf_thermo

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quantum_core import (  # noqa: E402
    build_pyscf_mol,
    choose_basis_for_charge,
    com_dipole_debye,
    get_atomic_masses_amu,
    hess_2d_to_4d,
    hess_4d_to_2d,
    verify_reaction_spin_balance,
    water_dielectric_ref,
    water_pkw,
)

lib.num_threads(1)

HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
GRAD_HA_BOHR_TO_EV_ANG = HA_TO_EV / BOHR_TO_ANG
GLOBAL_WALL_BUDGET_S = 440.0  # Keep comfortably inside ~8 min budget


# ---------------------------------------------------------------------------
# Formula, Atom, Charge, Electron & Clebsch-Gordan Spin Balance Helpers
# ---------------------------------------------------------------------------
def count_elements_from_symbols(symbols: Sequence[str]) -> Dict[str, int]:
    c = Counter(symbols)
    return {el: int(c[el]) for el in ("C", "H", "O", "N") if c.get(el, 0) > 0}


def total_electrons(counts: Dict[str, int], charge: int) -> int:
    z_sum = sum(int(pyscf_elements.charge(el)) * int(n) for el, n in counts.items())
    return int(z_sum - int(charge))


def sum_counts(items: Sequence[Tuple[str, int, Dict[str, int], int, int]]) -> Dict[str, int]:
    tot: Counter[str] = Counter()
    for _name, coeff, comp, _q, _s in items:
        for el, n in comp.items():
            tot[el] += int(coeff) * int(n)
    return {el: int(tot[el]) for el in ("C", "H", "O", "N") if tot.get(el, 0) > 0}


def audit_reaction_stoichiometry(
    rxn_id: str,
    equation: str,
    category: str,
    reactants: Sequence[Tuple[str, int, Dict[str, int], int, int]],
    products: Sequence[Tuple[str, int, Dict[str, int], int, int]],
    ts_symbols: Optional[Sequence[str]] = None,
    ts_charge: Optional[int] = None,
    ts_spin: Optional[int] = None,
    notes: str = "",
) -> Dict[str, Any]:
    """Check exact [C,H,O,N], charge, electron count, and Clebsch-Gordan spin balance."""
    r_counts = sum_counts(reactants)
    p_counts = sum_counts(products)
    r_q = sum(int(coeff) * int(q) for _n, coeff, _c, q, _s in reactants)
    p_q = sum(int(coeff) * int(q) for _n, coeff, _c, q, _s in products)
    r_e = total_electrons(r_counts, r_q)
    p_e = total_electrons(p_counts, p_q)

    r_spins = [int(s) for _n, coeff, _c, _q, s in reactants for _ in range(int(coeff))]
    p_spins = [int(s) for _n, coeff, _c, _q, s in products for _ in range(int(coeff))]
    eff_ts_spin = int(ts_spin) if ts_spin is not None else 0
    spin_check = verify_reaction_spin_balance(r_spins, eff_ts_spin, p_spins)

    ts_ok = True
    ts_counts = None
    ts_e = None
    if ts_symbols is not None:
        ts_counts = count_elements_from_symbols(ts_symbols)
        ts_e = total_electrons(ts_counts, int(ts_charge))
        ts_ok = (ts_counts == r_counts) and (int(ts_charge) == r_q) and (ts_e == r_e)

    atoms_ok = r_counts == p_counts
    charge_ok = r_q == p_q
    e_ok = r_e == p_e
    balanced = bool(atoms_ok and charge_ok and e_ok and spin_check["spin_ok"] and ts_ok)

    opt_basis, sp_basis = choose_basis_for_charge(r_q)
    out = {
        "id": rxn_id,
        "equation": equation,
        "category": category,
        "balanced": balanced,
        "atoms_match": atoms_ok,
        "charge_match": charge_ok,
        "electrons_match": e_ok,
        "ts_matches_formula_and_charge": ts_ok,
        "formula_counts_CHON": {el: r_counts.get(el, 0) for el in ("C", "H", "O", "N")},
        "net_charge": r_q,
        "electrons": {"reactants": r_e, "products": p_e, "ts": ts_e},
        "spin_balance": spin_check,
        "recommended_dft_basis_pair_s2": [opt_basis, sp_basis],
        "reactants": [
            {"name": n, "coeff": int(co), "formula": f, "charge": int(q), "spin_2S": int(s)}
            for n, co, f, q, s in reactants
        ],
        "products": [
            {"name": n, "coeff": int(co), "formula": f, "charge": int(q), "spin_2S": int(s)}
            for n, co, f, q, s in products
        ],
    }
    if ts_counts is not None:
        out["ts_formula_counts_CHON"] = {el: ts_counts.get(el, 0) for el in ("C", "H", "O", "N")}
    if notes:
        out["notes"] = notes
    return out


# ---------------------------------------------------------------------------
# Geometry & HF/3-21G Analytical Hessian / P-RFO Saddle Finder
# ---------------------------------------------------------------------------
def dist_ang(coords: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(coords[i] - coords[j]))


def angle_deg(coords: np.ndarray, i: int, j: int, k: int) -> float:
    v1 = coords[i] - coords[j]
    v2 = coords[k] - coords[j]
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-18)
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def build_tr_basis(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    """Orthonormal basis (3N, 6) spanning Cartesian translations & infinitesimal rotations."""
    n = len(symbols)
    masses = get_atomic_masses_amu(symbols)
    sqrt_m = np.sqrt(masses)
    com = np.average(coords_ang, axis=0, weights=masses)
    r = coords_ang - com
    vecs: List[np.ndarray] = []
    for axis in range(3):
        v = np.zeros((n, 3), dtype=float)
        v[:, axis] = 1.0
        vecs.append((v * sqrt_m[:, None]).reshape(-1))
    for axis in range(3):
        e = np.zeros(3, dtype=float)
        e[axis] = 1.0
        v = np.cross(r, e)
        vecs.append((v * sqrt_m[:, None]).reshape(-1))
    mat = np.column_stack(vecs)
    q, _ = np.linalg.qr(mat)
    # Keep only non-degenerate columns (handles linear molecules too)
    keep = []
    for j in range(q.shape[1]):
        if np.linalg.norm(mat[:, j]) > 1e-8:
            keep.append(j)
    return q[:, keep]


def hf321g_eval(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int,
    spin: int = 0,
    need_hess: bool = False,
    dm0: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Single-threaded RHF/3-21G (gas) energy, gradient, dipole, and optional analytical Hessian."""
    mol = build_pyscf_mol(symbols, coords_ang, basis="3-21G", charge=charge, spin=spin)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.max_cycle = 150
    mf.verbose = 0
    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()
    if not mf.converged:
        mf.level_shift = 0.2
        mf.damp = 0.3
        mf.max_cycle = 240
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"HF/3-21G SCF failed to converge (charge={charge}, spin={spin})")

    grad_obj = mf.nuc_grad_method()
    grad_obj.verbose = 0
    grad_ha_bohr = np.asarray(grad_obj.kernel(), dtype=float)  # (N, 3)
    grad_ev_ang = grad_ha_bohr * GRAD_HA_BOHR_TO_EV_ANG
    max_f = float(np.max(np.abs(grad_ev_ang)))
    rms_f = float(np.sqrt(np.mean(grad_ev_ang ** 2)))
    dip_mag, _ = com_dipole_debye(mf, symbols, coords_ang)

    out: Dict[str, Any] = {
        "energy_ha": float(mf.e_tot),
        "converged_scf": bool(mf.converged),
        "grad_ha_bohr": grad_ha_bohr,
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_com_debye": dip_mag,
        "dm": mf.make_rdm1(),
    }
    if need_hess:
        h_obj = rhf_hess.Hessian(mf)
        h_obj.verbose = 0
        h_4d = np.asarray(h_obj.kernel(), dtype=float)
        har = pyscf_thermo.harmonic_analysis(mol, h_4d)
        raw_freq = np.asarray(har["freq_wavenumber"])
        freqs_cm1 = []
        for f in raw_freq:
            if abs(float(np.imag(f))) > 1e-8:
                freqs_cm1.append(round(-abs(float(np.imag(f))), 2))
            else:
                freqs_cm1.append(round(float(np.real(f)), 2))
        freqs_cm1.sort()
        n_imag = sum(1 for x in freqs_cm1 if x < 0.0)
        # Normal modes shape (3N-6, N, 3) -> pick lowest (most imaginary) mode
        modes = np.asarray(har["norm_mode"], dtype=float)
        # Sort by raw signed frequency (imaginary negative first)
        signed_order = np.argsort(
            [
                -abs(float(np.imag(f))) if abs(float(np.imag(f))) > 1e-8 else float(np.real(f))
                for f in raw_freq
            ]
        )
        imag_mode = modes[int(signed_order[0])]
        # Per-atom fractional participation in imaginary mode (squared Cartesian displacement)
        atom_norm2 = np.sum(imag_mode ** 2, axis=1)
        atom_frac = atom_norm2 / (float(np.sum(atom_norm2)) + 1e-18)
        out["hess_2d"] = hess_4d_to_2d(h_4d)
        out["freqs_cm1"] = freqs_cm1
        out["n_imag"] = int(n_imag)
        out["imag_freq_cm1"] = float(freqs_cm1[0])
        out["imag_mode_cart"] = imag_mode
        out["imag_atom_participation"] = {str(i): round(float(atom_frac[i]), 4) for i in range(len(symbols))}
    return out


def mode_bond_stretch(mode_cart: np.ndarray, coords_ang: np.ndarray, i: int, j: int) -> float:
    """Normalized projection of normal mode onto bond vector (i -> j)."""
    u = coords_ang[j] - coords_ang[i]
    u = u / (np.linalg.norm(u) + 1e-18)
    dv = mode_cart[j] - mode_cart[i]
    return float(abs(np.dot(dv, u)) / (np.linalg.norm(mode_cart) + 1e-18))


def prfo_step_mw(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    grad_ha_bohr: np.ndarray,
    hess_2d_ha_bohr2: np.ndarray,
    hint_vec_cart: Optional[np.ndarray] = None,
    trust_ang: float = 0.10,
) -> Tuple[np.ndarray, int, float, np.ndarray]:
    """Compute one mass-weighted P-RFO saddle step (maximize 1 mode, minimize 3N-7)."""
    masses = get_atomic_masses_amu(symbols)
    sqrt_m = np.sqrt(masses)
    inv_sqrt_m3 = np.repeat(1.0 / sqrt_m, 3)

    g_mw = grad_ha_bohr.reshape(-1) * inv_sqrt_m3
    h_mw = (hess_2d_ha_bohr2 * inv_sqrt_m3[:, None]) * inv_sqrt_m3[None, :]
    h_mw = 0.5 * (h_mw + h_mw.T)

    tr_q = build_tr_basis(symbols, coords_ang)
    # Orthogonal complement P_int of size (3N, 3N - n_tr)
    proj = np.eye(len(g_mw)) - tr_q @ tr_q.T
    vals_p, vecs_p = np.linalg.eigh(proj)
    int_basis = vecs_p[:, vals_p > 0.5]

    g_i = int_basis.T @ g_mw
    h_i = int_basis.T @ h_mw @ int_basis
    h_i = 0.5 * (h_i + h_i.T)
    evals, evecs = np.linalg.eigh(h_i)

    # Choose followed mode: maximize overlap with hint_vec_cart (if given & reasonable), else lowest mode
    follow_idx = 0
    best_ov = 0.0
    if hint_vec_cart is not None:
        hv_mw = (hint_vec_cart * sqrt_m[:, None]).reshape(-1)
        hv_i = int_basis.T @ hv_mw
        hv_i = hv_i / (np.linalg.norm(hv_i) + 1e-18)
        ovs = np.abs(evecs.T @ hv_i)
        # Prefer negative/soft modes with strong hint overlap
        cand = [k for k in range(min(6, len(evals))) if ovs[k] > 0.25]
        if cand:
            # Among candidates, pick highest overlap (preferring negative eval if tie)
            follow_idx = max(cand, key=lambda k: (ovs[k] + (0.15 if evals[k] < 0 else 0.0)))
        else:
            follow_idx = int(np.argmax(ovs[: min(8, len(evals))]))
        best_ov = float(ovs[follow_idx])

    g_eig = evecs.T @ g_i
    # 1D maximization subspace (RFO with largest positive lambda_p)
    lam_max_mode = evals[follow_idx]
    g_max_mode = g_eig[follow_idx]
    aug_p = np.array([[lam_max_mode, g_max_mode], [g_max_mode, 0.0]], dtype=float)
    lp_vals, lp_vecs = np.linalg.eigh(aug_p)
    # Pick highest eigenvalue root for maximization
    lp = lp_vals[-1]
    vp = lp_vecs[:, -1]
    if abs(vp[1]) > 1e-12:
        step_max = vp[0] / vp[1]
    else:
        step_max = 0.0
    # Clamp single-mode climb if pathological
    if lam_max_mode > 0 and abs(g_max_mode) < 1e-6:
        step_max = 0.0

    # (3N-7) minimization subspace (RFO with lowest negative lambda_n)
    min_mask = np.ones(len(evals), dtype=bool)
    min_mask[follow_idx] = False
    evals_m = evals[min_mask]
    g_m = g_eig[min_mask]
    m_dim = len(evals_m)
    aug_n = np.zeros((m_dim + 1, m_dim + 1), dtype=float)
    aug_n[:m_dim, :m_dim] = np.diag(evals_m)
    aug_n[:m_dim, m_dim] = g_m
    aug_n[m_dim, :m_dim] = g_m
    ln_vals, ln_vecs = np.linalg.eigh(aug_n)
    vn = ln_vecs[:, 0]
    if abs(vn[m_dim]) > 1e-12:
        steps_min = vn[:m_dim] / vn[m_dim]
    else:
        steps_min = -g_m / np.maximum(np.abs(evals_m), 1e-4)

    step_eig = np.zeros(len(evals), dtype=float)
    step_eig[follow_idx] = step_max
    step_eig[min_mask] = steps_min

    # Convert mass-weighted bohr step -> Cartesian Angstrom step
    step_mw_bohr = int_basis @ (evecs @ step_eig)
    step_cart_bohr = step_mw_bohr * inv_sqrt_m3
    step_cart_ang = (step_cart_bohr * BOHR_TO_ANG).reshape(-1, 3)

    # Trust radius clamp on max per-atom Cartesian displacement (or RMS step)
    max_atom_disp = float(np.max(np.linalg.norm(step_cart_ang, axis=1)))
    if max_atom_disp > trust_ang:
        step_cart_ang *= trust_ang / max_atom_disp

    n_neg = int(np.sum(evals < -1e-6))
    new_hint_cart = ((int_basis @ evecs[:, follow_idx]) * inv_sqrt_m3).reshape(-1, 3)
    new_hint_cart = new_hint_cart / (np.linalg.norm(new_hint_cart) + 1e-18)
    return step_cart_ang, n_neg, best_ov, new_hint_cart


def bofill_update_hess_2d(
    h_old: np.ndarray, dx_bohr: np.ndarray, dg_ha_bohr: np.ndarray
) -> np.ndarray:
    """Bofill quasi-Newton Hessian update preserving saddle-point negative curvature."""
    dx = dx_bohr.reshape(-1)
    dg = dg_ha_bohr.reshape(-1)
    denom_dx = float(np.dot(dx, dx))
    if denom_dx < 1e-12:
        return h_old
    y = dg - h_old @ dx
    ydx = float(np.dot(y, dx))
    yy = float(np.dot(y, y))
    if yy < 1e-16:
        return h_old
    # MS update
    dh_ms = np.outer(y, y) / ydx if abs(ydx) > 1e-12 else np.zeros_like(h_old)
    # PSB update
    dh_psb = (np.outer(y, dx) + np.outer(dx, y)) / denom_dx - (ydx / (denom_dx ** 2)) * np.outer(dx, dx)
    phi = (ydx ** 2) / (denom_dx * yy)
    dh = (1.0 - phi) * dh_psb + phi * dh_ms
    h_new = h_old + dh
    return 0.5 * (h_new + h_new.T)


def optimize_hf321g_saddle(
    seed_id: str,
    symbols: Sequence[str],
    init_coords_ang: np.ndarray,
    charge: int,
    hint_vec_cart: Optional[np.ndarray] = None,
    max_steps: int = 24,
    hess_every: int = 6,
    force_tol_eV_A: float = 0.025,
    trust_ang: float = 0.12,
    wall_limit_s: float = 120.0,
) -> Dict[str, Any]:
    """Run exact-Hessian Bofill P-RFO saddle search at HF/3-21G (gas, 1 core)."""
    t0 = time.perf_counter()
    coords = np.asarray(init_coords_ang, dtype=float).copy()
    hint = hint_vec_cart.copy() if hint_vec_cart is not None else None
    dm = None
    hess_2d = None
    prev_coords_bohr = None
    prev_grad = None
    last_eval = None
    n_exact_hess = 0
    history_brief = []

    for step in range(max_steps):
        elapsed = time.perf_counter() - t0
        if elapsed > wall_limit_s and step > 0:
            break
        refresh_h = (hess_2d is None) or (step % hess_every == 0)
        ev = hf321g_eval(symbols, coords, charge=charge, spin=0, need_hess=refresh_h, dm0=dm)
        dm = ev["dm"]
        if refresh_h:
            hess_2d = ev["hess_2d"]
            n_exact_hess += 1
        elif prev_coords_bohr is not None and prev_grad is not None:
            dx_bohr = (coords * ANG_TO_BOHR) - prev_coords_bohr
            dg = ev["grad_ha_bohr"] - prev_grad
            hess_2d = bofill_update_hess_2d(hess_2d, dx_bohr, dg)
        last_eval = ev
        history_brief.append(
            {
                "step": step,
                "E_ha": round(ev["energy_ha"], 6),
                "maxF_eV_A": round(ev["max_force_eV_A"], 5),
                "rmsF_eV_A": round(ev["rms_force_eV_A"], 5),
                "exact_hess": refresh_h,
                "n_imag": ev.get("n_imag"),
                "nu0_cm1": ev.get("imag_freq_cm1"),
            }
        )
        print(
            f"  [{seed_id}] step {step:2d}: E={ev['energy_ha']:.6f} Ha | "
            f"maxF={ev['max_force_eV_A']:.4f} eV/A | rmsF={ev['rms_force_eV_A']:.4f} | "
            f"hess={'EXACT' if refresh_h else 'bofill'} n_imag={ev.get('n_imag')} nu0={ev.get('imag_freq_cm1')}",
            flush=True,
        )
        if ev["max_force_eV_A"] <= force_tol_eV_A:
            break

        # Adaptive trust radius
        cur_trust = trust_ang if ev["max_force_eV_A"] > 0.25 else max(0.03, min(trust_ang, 0.08))
        d_ang, _n_neg, _ov, new_hint = prfo_step_mw(
            symbols, coords, ev["grad_ha_bohr"], hess_2d, hint_vec_cart=hint, trust_ang=cur_trust
        )
        hint = new_hint
        prev_coords_bohr = coords * ANG_TO_BOHR
        prev_grad = ev["grad_ha_bohr"]
        coords = coords + d_ang

    # Final exact analytical Hessian verification at final geometry
    final_ev = hf321g_eval(symbols, coords, charge=charge, spin=0, need_hess=True, dm0=dm)
    n_exact_hess += 1
    wall_s = time.perf_counter() - t0
    converged = bool(final_ev["max_force_eV_A"] <= force_tol_eV_A)
    return {
        "id": seed_id,
        "level": "HF/3-21G (gas, 1 core)",
        "solvent_model": "gas",
        "symbols": list(symbols),
        "charge": int(charge),
        "spin": 0,
        "coords_ang": [[round(float(x), 6) for x in row] for row in coords],
        "energy_ha": float(final_ev["energy_ha"]),
        "converged": converged,
        "ts_seed_verified": bool(converged and final_ev["n_imag"] == 1),
        "n_imag": int(final_ev["n_imag"]),
        "imag_freq_cm1": float(final_ev["imag_freq_cm1"]),
        "freqs_cm1": final_ev["freqs_cm1"],
        "imag_atom_participation": final_ev["imag_atom_participation"],
        "imag_mode_cart": final_ev["imag_mode_cart"],
        "max_force_eV_A": round(float(final_ev["max_force_eV_A"]), 6),
        "rms_force_eV_A": round(float(final_ev["rms_force_eV_A"]), 6),
        "dipole_com_debye": round(float(final_ev["dipole_com_debye"]), 4),
        "n_steps": len(history_brief),
        "n_exact_hess": int(n_exact_hess),
        "history_brief": history_brief,
        "wall_s": round(wall_s, 2),
    }


def make_bond_hint(n_atoms: int, i: int, j: int, coords: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """Create unit Cartesian displacement stretching bond (i, j)."""
    v = np.zeros((n_atoms, 3), dtype=float)
    u = coords[j] - coords[i]
    u = u / (np.linalg.norm(u) + 1e-18)
    v[i] = -0.5 * sign * u
    v[j] = +0.5 * sign * u
    return v


def build_erythrose_c3_alkoxide_retro_guess(cc_dist: float = 2.08) -> Tuple[List[str], np.ndarray]:
    """Build 3D retro-aldol TS guess for erythrose C3-alkoxide(-) -> glycolaldehyde + enolate(-).

    Atom ordering (15 atoms, C4 H7 O4 -, charge=-1, spin=0):
      0: C1 (formyl/enolate C=O carbon)
      1: O1 (formyl/enolate carbonyl O, partial minus)
      2: H1 (C1-H)
      3: C2 (alpha-CH(OH) carbon of enolate fragment, planarizing)
      4: O2 (C2-OH oxygen)
      5: H2o (C2-OH proton, oriented away from O3 to prevent spurious PT)
      6: H2c (C2-H)
      7: C3 (cleaving beta-CH(O-) carbon -> becoming glycolaldehyde formyl C)
      8: O3 (deprotonated C3-O(-), becoming glycolaldehyde C=O!)
      9: H3c (C3-H)
     10: C4 (CH2OH carbon of glycolaldehyde fragment)
     11: H4a (C4-H)
     12: H4b (C4-H)
     13: O4 (C4-OH oxygen)
     14: H4o (C4-OH proton, gently H-bonded toward O3)
    """
    symbols = ["C", "O", "H", "C", "O", "H", "H", "C", "O", "H", "C", "H", "H", "O", "H"]
    coords = np.array(
        [
            [0.00, 0.00, 0.00],        # 0: C1
            [-1.18, 0.42, 0.00],       # 1: O1 (C1-O1 = 1.25 A)
            [0.21, -1.07, 0.00],       # 2: H1
            [1.18, 0.79, 0.00],        # 3: C2 (C1-C2 = 1.42 A)
            [1.08, 2.13, -0.35],       # 4: O2 (C2-O2 = 1.39 A)
            [0.14, 2.34, -0.45],       # 5: H2o (pointing toward O1, away from O3!)
            [2.16, 0.34, -0.15],       # 6: H2c
            [1.18, 0.79, cc_dist],     # 7: C3 (C2-C3 = cc_dist, pi-aligned above C2!)
            [0.04, 0.45, cc_dist + 0.46],  # 8: O3 (C3-O3 = 1.28 A)
            [1.56, 1.80, cc_dist + 0.25],  # 9: H3c
            [2.29, -0.22, cc_dist + 0.29], # 10: C4 (C3-C4 = 1.53 A)
            [2.17, -1.16, cc_dist - 0.25], # 11: H4a
            [3.25, 0.19, cc_dist - 0.03],  # 12: H4b
            [2.28, -0.50, cc_dist + 1.69], # 13: O4 (C4-O4 = 1.43 A)
            [1.37, -0.29, cc_dist + 1.98], # 14: H4o (H-bond toward O3)
        ],
        dtype=float,
    )
    return symbols, coords


def build_erythrose_c3_alkoxide_alt_guess(cc_dist: float = 2.02) -> Tuple[List[str], np.ndarray]:
    """Anti-conformer alternative guess keeping O1 and O3 maximally separated (reduces Coulomb/PT clash)."""
    symbols = ["C", "O", "H", "C", "O", "H", "H", "C", "O", "H", "C", "H", "H", "O", "H"]
    coords = np.array(
        [
            [-0.08, -0.02, 0.00],       # 0: C1
            [-1.29, 0.26, -0.05],       # 1: O1
            [0.24, -1.07, 0.03],        # 2: H1
            [1.06, 0.85, 0.00],         # 3: C2
            [0.92, 2.20, -0.35],        # 4: O2
            [-0.03, 2.38, -0.42],       # 5: H2o (anti to C3, facing O1)
            [2.05, 0.44, -0.18],        # 6: H2c
            [1.12, 0.85, cc_dist],      # 7: C3
            [1.92, 1.75, cc_dist + 0.42],  # 8: O3 (rotated away from O1 & O2-H!)
            [0.08, 0.90, cc_dist + 0.35],  # 9: H3c
            [1.56, -0.60, cc_dist + 0.24], # 10: C4
            [2.53, -0.80, cc_dist - 0.22], # 11: H4a
            [0.84, -1.27, cc_dist - 0.23], # 12: H4b
            [1.68, -0.92, cc_dist + 1.62], # 13: O4
            [2.16, -0.16, cc_dist + 1.98], # 14: H4o (H-bond toward O3)
        ],
        dtype=float,
    )
    return symbols, coords


def strip_mode_cart(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in rec.items() if k != "imag_mode_cart"}


def main() -> None:
    t_start = time.perf_counter()
    ckpt_dir = REPO_ROOT / "results" / "rung4_self_copying_loop" / "checkpoints"
    out_seeds_path = ckpt_dir / "exp22_s1_seeds.json"
    out_summary_path = REPO_ROOT / "results" / "rung4_self_copying_loop" / "exp22_s1_stoich_and_seeds.json"

    # ------------------------------------------------------------------
    # 1. Load & Audit Existing Seeds (TS_F1_enol_w1, TS_F2, Cannizzaro, R08_taut)
    # ------------------------------------------------------------------
    f1_steps = json.loads((ckpt_dir / "s3_prfo_TS_F1_enol_w1_steps.json").read_text(encoding="utf-8"))
    f1_s2_meta = json.loads((ckpt_dir / "s3_hf321g_pcm_TS_F1_enol_w1.json").read_text(encoding="utf-8"))
    f1_step12 = next(h for h in f1_steps["history"] if h["step"] == 12)
    f1_coords = np.array(f1_step12["coords_ang"], dtype=float)
    f1_syms = list(f1_s2_meta["symbols"])
    f1_dists = {
        "C0_O1": round(dist_ang(f1_coords, 0, 1), 4),
        "C0_C3": round(dist_ang(f1_coords, 0, 3), 4),
        "C3_O4": round(dist_ang(f1_coords, 3, 4), 4),
        "C3_H5_alpha_breaking": round(dist_ang(f1_coords, 3, 5), 4),
        "H5_O8_water_forming": round(dist_ang(f1_coords, 5, 8), 4),
        "O8_H9_water_breaking": round(dist_ang(f1_coords, 8, 9), 4),
        "H9_O1_carbonyl_forming": round(dist_ang(f1_coords, 9, 1), 4),
    }
    print(f"Audited TS_F1_enol_w1 step 12: E_svp={f1_step12['energy_ha']:.6f} Ha, n_neg={f1_step12['n_neg_hess']}, dists={f1_dists}", flush=True)

    f2_s2 = json.loads((ckpt_dir / "s2_formose_hf321g_TS_F2_aldol_enolate_CH2O_gas.json").read_text(encoding="utf-8"))
    f2_coords_s2 = np.array(f2_s2["coords_ang"], dtype=float)
    f2_syms = list(f2_s2["symbols"])
    f2_dists_s2 = {
        "C2_C3_forming_C3_C7": round(dist_ang(f2_coords_s2, 3, 7), 4),
        "C3_O3_C7_O8": round(dist_ang(f2_coords_s2, 7, 8), 4),
        "C1_C2_C0_C3": round(dist_ang(f2_coords_s2, 0, 3), 4),
        "C1_O1_C0_O1": round(dist_ang(f2_coords_s2, 0, 1), 4),
    }
    print(f"Audited TS_F2_aldol_enolate_CH2O s2 seed: n_imag={f2_s2['n_imag']} nu0={f2_s2['imag_freq_cm1']} dists={f2_dists_s2}", flush=True)

    prior_seeds = json.loads((ckpt_dir / "hf321g_preopt_seeds.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 2. Verify/Run HF/3-21G Seeds on 1 CPU Core (strict wall budget!)
    # ------------------------------------------------------------------
    seeds_out: Dict[str, Any] = {}

    # Seed 1: TS_F1_enol_w1 (already DF-B3LYP/def2-SVP IEF-PCM P-RFO step 12; audit only)
    seeds_out["TS_F1_enol_w1"] = {
        "id": "TS_F1_enol_w1",
        "source": "results/rung4_self_copying_loop/checkpoints/s3_prfo_TS_F1_enol_w1_steps.json (step 12)",
        "level": "DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, grid=2, leb=17)",
        "symbols": f1_syms,
        "charge": 0,
        "spin": 0,
        "coords_ang": f1_step12["coords_ang"],
        "energy_ha": f1_step12["energy_ha"],
        "n_neg_hess_bofill": f1_step12["n_neg_hess"],
        "max_force_eV_A": f1_step12["max_force_eV_A"],
        "rms_force_eV_A": f1_step12["rms_force_eV_A"],
        "key_distances_A_recomputed": f1_dists,
        "key_distances_A_checkpoint": f1_step12["key_distances_A"],
        "ts_seed_ready_for_s2_dft": True,
        "note": "Step 12 chosen over latest step 15 because step 12 retains n_neg_hess=1 and lower max_force (0.0698 vs 0.3429 eV/A); Sprint 2 should refresh exact Hessian and finish P-RFO + IRC.",
    }

    # Seed 2: TS_Cannizzaro_OH (verify prior HF/3-21G seed with exact Hessian + polish if needed)
    print("\n--- Verifying TS_Cannizzaro_OH (HF/3-21G, q=-1, 10 atoms) ---", flush=True)
    cann_src = prior_seeds["TS_Cannizzaro_OH"]
    cann_syms = list(cann_src["symbols"])
    cann_coords = np.array(cann_src["coords_A"], dtype=float)
    cann_hint = make_bond_hint(len(cann_syms), 5, 4, cann_coords) - make_bond_hint(len(cann_syms), 4, 0, cann_coords)
    cann_ev = hf321g_eval(cann_syms, cann_coords, charge=-1, spin=0, need_hess=True)
    if cann_ev["max_force_eV_A"] > 0.025 or cann_ev["n_imag"] != 1:
        cann_res = optimize_hf321g_saddle(
            "TS_Cannizzaro_OH", cann_syms, cann_coords, charge=-1, hint_vec_cart=cann_hint, max_steps=10, hess_every=5, wall_limit_s=50.0
        )
    else:
        cann_res = {
            "id": "TS_Cannizzaro_OH",
            "level": "HF/3-21G (gas, 1 core)",
            "solvent_model": "gas",
            "symbols": cann_syms,
            "charge": -1,
            "spin": 0,
            "coords_ang": [[round(float(x), 6) for x in row] for row in cann_coords],
            "energy_ha": float(cann_ev["energy_ha"]),
            "converged": True,
            "ts_seed_verified": bool(cann_ev["n_imag"] == 1),
            "n_imag": int(cann_ev["n_imag"]),
            "imag_freq_cm1": float(cann_ev["imag_freq_cm1"]),
            "freqs_cm1": cann_ev["freqs_cm1"],
            "imag_atom_participation": cann_ev["imag_atom_participation"],
            "imag_mode_cart": cann_ev["imag_mode_cart"],
            "max_force_eV_A": round(float(cann_ev["max_force_eV_A"]), 6),
            "rms_force_eV_A": round(float(cann_ev["rms_force_eV_A"]), 6),
            "dipole_com_debye": round(float(cann_ev["dipole_com_debye"]), 4),
            "n_steps": 0,
            "n_exact_hess": 1,
            "wall_s": 0.0,
        }
    cc = np.array(cann_res["coords_ang"], dtype=float)
    cann_res["source"] = "Verified/re-evaluated from checkpoints/hf321g_preopt_seeds.json[TS_Cannizzaro_OH]"
    cann_res["hydride_atom_idx"] = 4
    cann_res["hydride_participation"] = cann_res["imag_atom_participation"]["4"]
    cann_res["key_distances_A"] = {
        "C5_H4_donor_hydride": round(dist_ang(cc, 5, 4), 4),
        "H4_C0_acceptor_hydride": round(dist_ang(cc, 4, 0), 4),
        "C5_C0": round(dist_ang(cc, 5, 0), 4),
        "C5_H4_C0_angle_deg": round(angle_deg(cc, 5, 4, 0), 2),
        "C0_O1_acceptor_CO": round(dist_ang(cc, 0, 1), 4),
        "C5_O6_donor_CO": round(dist_ang(cc, 5, 6), 4),
        "C5_O7_donor_COH": round(dist_ang(cc, 5, 7), 4),
        "O7_H9_to_O1_hbond": round(dist_ang(cc, 9, 1), 4),
    }
    print(f"  TS_Cannizzaro_OH: n_imag={cann_res['n_imag']}, nu*={cann_res['imag_freq_cm1']} cm-1, maxF={cann_res['max_force_eV_A']:.5f} eV/A, H4_part={cann_res['hydride_participation']}, dists={cann_res['key_distances_A']}", flush=True)
    seeds_out["TS_Cannizzaro_OH"] = strip_mode_cart(cann_res)

    # Seed 3: TS_R08_taut_w1 (verify prior HF/3-21G seed TS_R08_taut with exact Hessian + polish if needed)
    print("\n--- Verifying TS_R08_taut_w1 (HF/3-21G, q=0, 9 atoms) ---", flush=True)
    taut_src = prior_seeds["TS_R08_taut"]
    taut_syms = list(taut_src["symbols"])
    taut_coords = np.array(taut_src["coords_A"], dtype=float)
    taut_hint = make_bond_hint(len(taut_syms), 4, 5, taut_coords) - make_bond_hint(len(taut_syms), 5, 6, taut_coords)
    taut_ev = hf321g_eval(taut_syms, taut_coords, charge=0, spin=0, need_hess=True)
    if taut_ev["max_force_eV_A"] > 0.025 or taut_ev["n_imag"] != 1:
        taut_res = optimize_hf321g_saddle(
            "TS_R08_taut_w1", taut_syms, taut_coords, charge=0, hint_vec_cart=taut_hint, max_steps=10, hess_every=5, wall_limit_s=50.0
        )
    else:
        taut_res = {
            "id": "TS_R08_taut_w1",
            "level": "HF/3-21G (gas, 1 core)",
            "solvent_model": "gas",
            "symbols": taut_syms,
            "charge": 0,
            "spin": 0,
            "coords_ang": [[round(float(x), 6) for x in row] for row in taut_coords],
            "energy_ha": float(taut_ev["energy_ha"]),
            "converged": True,
            "ts_seed_verified": bool(taut_ev["n_imag"] == 1),
            "n_imag": int(taut_ev["n_imag"]),
            "imag_freq_cm1": float(taut_ev["imag_freq_cm1"]),
            "freqs_cm1": taut_ev["freqs_cm1"],
            "imag_atom_participation": taut_ev["imag_atom_participation"],
            "imag_mode_cart": taut_ev["imag_mode_cart"],
            "max_force_eV_A": round(float(taut_ev["max_force_eV_A"]), 6),
            "rms_force_eV_A": round(float(taut_ev["rms_force_eV_A"]), 6),
            "dipole_com_debye": round(float(taut_ev["dipole_com_debye"]), 4),
            "n_steps": 0,
            "n_exact_hess": 1,
            "wall_s": 0.0,
        }
    tc = np.array(taut_res["coords_ang"], dtype=float)
    taut_res["source"] = "Verified/re-evaluated from checkpoints/hf321g_preopt_seeds.json[TS_R08_taut]"
    taut_res["relay_h_participation"] = {
        "H5_O4_to_O6": taut_res["imag_atom_participation"]["5"],
        "H8_O6_to_N2": taut_res["imag_atom_participation"]["8"],
    }
    taut_res["key_distances_A"] = {
        "C0_N2": round(dist_ang(tc, 0, 2), 4),
        "C0_O4": round(dist_ang(tc, 0, 4), 4),
        "O4_H5_relay": round(dist_ang(tc, 4, 5), 4),
        "H5_O6_relay": round(dist_ang(tc, 5, 6), 4),
        "O6_H8_relay": round(dist_ang(tc, 6, 8), 4),
        "H8_N2_relay": round(dist_ang(tc, 8, 2), 4),
    }
    print(f"  TS_R08_taut_w1: n_imag={taut_res['n_imag']}, nu*={taut_res['imag_freq_cm1']} cm-1, maxF={taut_res['max_force_eV_A']:.5f} eV/A, relay_H={taut_res['relay_h_participation']}, dists={taut_res['key_distances_A']}", flush=True)
    seeds_out["TS_R08_taut_w1"] = strip_mode_cart(taut_res)

    # Seed 4: TS_F5_retro_aldol_C4_to_2C2 (NEW HF/3-21G saddle search, q=-1, 15 atoms!)
    print("\n--- Searching TS_F5_retro_aldol_C4_to_2C2 (HF/3-21G, erythrose C3-alkoxide, q=-1, 15 atoms) ---", flush=True)
    rem_budget = max(40.0, GLOBAL_WALL_BUDGET_S - (time.perf_counter() - t_start) - 100.0)
    f5_syms, f5_guess1 = build_erythrose_c3_alkoxide_retro_guess(cc_dist=2.08)
    f5_hint1 = make_bond_hint(len(f5_syms), 3, 7, f5_guess1, sign=1.0)
    f5_res = optimize_hf321g_saddle(
        "TS_F5_retro_aldol_C4_to_2C2",
        f5_syms,
        f5_guess1,
        charge=-1,
        hint_vec_cart=f5_hint1,
        max_steps=22,
        hess_every=5,
        force_tol_eV_A=0.025,
        trust_ang=0.10,
        wall_limit_s=min(140.0, rem_budget * 0.55),
    )
    f5_c = np.array(f5_res["coords_ang"], dtype=float)
    f5_cc_proj = mode_bond_stretch(f5_res["imag_mode_cart"], f5_c, 3, 7)

    # Try anti-conformer alternative if first did not get n_imag==1 stretching C2-C3 cleanly
    if (f5_res["n_imag"] != 1 or f5_cc_proj < 0.25 or not f5_res["converged"]) and (
        GLOBAL_WALL_BUDGET_S - (time.perf_counter() - t_start) > 130.0
    ):
        print(
            f"  [TS_F5] guess1 gave n_imag={f5_res['n_imag']}, conv={f5_res['converged']}, C2C3_proj={f5_cc_proj:.3f}; trying anti-conformer guess2...",
            flush=True,
        )
        f5_syms2, f5_guess2 = build_erythrose_c3_alkoxide_alt_guess(cc_dist=2.02)
        f5_hint2 = make_bond_hint(len(f5_syms2), 3, 7, f5_guess2, sign=1.0)
        f5_res2 = optimize_hf321g_saddle(
            "TS_F5_retro_aldol_C4_to_2C2_anti",
            f5_syms2,
            f5_guess2,
            charge=-1,
            hint_vec_cart=f5_hint2,
            max_steps=24,
            hess_every=5,
            force_tol_eV_A=0.025,
            trust_ang=0.10,
            wall_limit_s=min(140.0, GLOBAL_WALL_BUDGET_S - (time.perf_counter() - t_start) - 65.0),
        )
        f5_c2 = np.array(f5_res2["coords_ang"], dtype=float)
        f5_cc_proj2 = mode_bond_stretch(f5_res2["imag_mode_cart"], f5_c2, 3, 7)
        score1 = (int(f5_res["n_imag"] == 1), int(f5_cc_proj >= 0.25), int(f5_res["converged"]), -f5_res["max_force_eV_A"])
        score2 = (int(f5_res2["n_imag"] == 1), int(f5_cc_proj2 >= 0.25), int(f5_res2["converged"]), -f5_res2["max_force_eV_A"])
        if score2 > score1:
            f5_res = f5_res2
            f5_res["id"] = "TS_F5_retro_aldol_C4_to_2C2"
            f5_c = f5_c2
            f5_cc_proj = f5_cc_proj2

    f5_res["source"] = "Fresh HF/3-21G (gas) Bofill P-RFO saddle search (this script)"
    f5_res["isomer_note"] = (
        "Uses erythrose C3-alkoxide [O=CH-CH(OH)-CH(O-)-CH2OH] (C4H7O4-) rather than "
        "erythrulose C3-alkoxide [HOCH2-C(=O)-CH(O-)-CH2OH], because C2-C3 cleavage of "
        "erythrose C3-alkoxide yields glycolaldehyde + stabilized glycolaldehyde enolate "
        "([O=CH-CH(OH)]-), whereas erythrulose C3-alkoxide yields glycolaldehyde + an "
        "unstabilized acyl anion (HOCH2-C(=O)-) prior to proton transfer."
    )
    f5_res["c2_c3_stretch_projection"] = round(f5_cc_proj, 4)
    f5_res["key_distances_A"] = {
        "C1_O1_enolate": round(dist_ang(f5_c, 0, 1), 4),
        "C1_C2_enolate": round(dist_ang(f5_c, 0, 3), 4),
        "C2_O2": round(dist_ang(f5_c, 3, 4), 4),
        "C2_C3_breaking": round(dist_ang(f5_c, 3, 7), 4),
        "C3_O3_forming_carbonyl": round(dist_ang(f5_c, 7, 8), 4),
        "C3_C4": round(dist_ang(f5_c, 7, 10), 4),
        "C4_O4": round(dist_ang(f5_c, 10, 13), 4),
        "O2_H2o": round(dist_ang(f5_c, 4, 5), 4),
        "O4_H4o": round(dist_ang(f5_c, 13, 14), 4),
    }
    print(f"  TS_F5_retro_aldol_C4_to_2C2: n_imag={f5_res['n_imag']}, nu*={f5_res['imag_freq_cm1']} cm-1, maxF={f5_res['max_force_eV_A']:.5f} eV/A, C2C3_proj={f5_cc_proj:.4f}, dists={f5_res['key_distances_A']}", flush=True)
    seeds_out["TS_F5_retro_aldol_C4_to_2C2"] = strip_mode_cart(f5_res)

    # Seed 5: TS_F2_aldol_enolate_CH2O (audit existing + quick HF/3-21G polish if time permits)
    f2_entry: Dict[str, Any] = {
        "id": "TS_F2_aldol_enolate_CH2O",
        "source": "results/rung4_self_copying_loop/checkpoints/s2_formose_hf321g_TS_F2_aldol_enolate_CH2O_gas.json",
        "level": f2_s2["level"],
        "symbols": f2_syms,
        "charge": int(f2_s2["charge"]),
        "spin": int(f2_s2["spin"]),
        "coords_ang": f2_s2["coords_ang"],
        "energy_ha": f2_s2["energy_ha"],
        "converged": bool(f2_s2["converged"]),
        "ts_seed_verified": bool(f2_s2["ts_seed_verified"]),
        "n_imag": int(f2_s2["n_imag"]),
        "imag_freq_cm1": float(f2_s2["imag_freq_cm1"]),
        "freqs_cm1": f2_s2["freqs_cm1"],
        "max_force_eV_A": float(f2_s2["max_force_eV_A"]),
        "rms_force_eV_A": float(f2_s2["rms_force_eV_A"]),
        "key_distances_A": f2_dists_s2,
        "note": "Original s2 seed had n_imag=2 (-334.88, -28.01 cm^-1) and maxF=0.1272 eV/A.",
    }
    if GLOBAL_WALL_BUDGET_S - (time.perf_counter() - t_start) > 45.0:
        print("\n--- Polishing TS_F2_aldol_enolate_CH2O (HF/3-21G, q=-1, 11 atoms) ---", flush=True)
        f2_hint = make_bond_hint(len(f2_syms), 3, 7, f2_coords_s2, sign=1.0)
        f2_pol = optimize_hf321g_saddle(
            "TS_F2_aldol_enolate_CH2O",
            f2_syms,
            f2_coords_s2,
            charge=-1,
            hint_vec_cart=f2_hint,
            max_steps=16,
            hess_every=6,
            force_tol_eV_A=0.025,
            trust_ang=0.09,
            wall_limit_s=min(75.0, GLOBAL_WALL_BUDGET_S - (time.perf_counter() - t_start) - 10.0),
        )
        f2_cp = np.array(f2_pol["coords_ang"], dtype=float)
        f2_cc_proj = mode_bond_stretch(f2_pol["imag_mode_cart"], f2_cp, 3, 7)
        if f2_pol["n_imag"] == 1 or f2_pol["max_force_eV_A"] < f2_s2["max_force_eV_A"]:
            f2_pol["s2_original_audit"] = f2_entry
            f2_pol["source"] = "Polished at HF/3-21G from s2_formose_hf321g_TS_F2_aldol_enolate_CH2O_gas.json"
            f2_pol["c2_c3_stretch_projection"] = round(f2_cc_proj, 4)
            f2_pol["key_distances_A"] = {
                "C2_C3_forming": round(dist_ang(f2_cp, 3, 7), 4),
                "C3_O3": round(dist_ang(f2_cp, 7, 8), 4),
                "C1_C2": round(dist_ang(f2_cp, 0, 3), 4),
                "C1_O1": round(dist_ang(f2_cp, 0, 1), 4),
            }
            print(f"  TS_F2 polished: n_imag={f2_pol['n_imag']}, nu*={f2_pol['imag_freq_cm1']} cm-1, maxF={f2_pol['max_force_eV_A']:.5f} eV/A, C2C3_proj={f2_cc_proj:.4f}, dists={f2_pol['key_distances_A']}", flush=True)
            f2_entry = strip_mode_cart(f2_pol)
    seeds_out["TS_F2_aldol_enolate_CH2O"] = f2_entry

    # ------------------------------------------------------------------
    # 3. Exact Stoichiometry, Charge, Electron & Clebsch-Gordan Spin Table
    # ------------------------------------------------------------------
    f_C2H4O2 = {"C": 2, "H": 4, "O": 2}
    f_C2H3O2 = {"C": 2, "H": 3, "O": 2}
    f_CH2O = {"C": 1, "H": 2, "O": 1}
    f_CH3O2 = {"C": 1, "H": 3, "O": 2}
    f_CH3O = {"C": 1, "H": 3, "O": 1}
    f_CH2O2 = {"C": 1, "H": 2, "O": 2}
    f_CH4O2 = {"C": 1, "H": 4, "O": 2}
    f_H2O = {"H": 2, "O": 1}
    f_C3H5O3 = {"C": 3, "H": 5, "O": 3}
    f_C3H6O3 = {"C": 3, "H": 6, "O": 3}
    f_C3H4O2 = {"C": 3, "H": 4, "O": 2}
    f_C4H7O4 = {"C": 4, "H": 7, "O": 4}
    f_C4H8O4 = {"C": 4, "H": 8, "O": 4}
    f_C5H10O5 = {"C": 5, "H": 10, "O": 5}
    f_HCN = {"C": 1, "H": 1, "N": 1}
    f_CH3NO = {"C": 1, "H": 3, "O": 1, "N": 1}
    f_C2H3NO = {"C": 2, "H": 3, "O": 1, "N": 1}
    f_OH = {"H": 1, "O": 1}

    minimal_ts_audit = [
        audit_reaction_stoichiometry(
            "TS_F1_enol_w1",
            "glycolaldehyde + H2O -> glycolaldehyde_enediol + H2O",
            "formose_loop_F1_enolization",
            [("glycolaldehyde", 1, f_C2H4O2, 0, 0), ("H2O", 1, f_H2O, 0, 0)],
            [("glycolaldehyde_enediol", 1, f_C2H4O2, 0, 0), ("H2O", 1, f_H2O, 0, 0)],
            ts_symbols=f1_syms, ts_charge=0, ts_spin=0,
            notes="Neutral 6-ring water-assisted keto-enol tautomerization; step 12 P-RFO seed audited.",
        ),
        audit_reaction_stoichiometry(
            "TS_F2_aldol_enolate_CH2O",
            "glycolaldehyde_enolate(-) + CH2O -> C3_alkoxide(-)",
            "formose_loop_F2_aldol_C2_plus_C1",
            [("glycolaldehyde_enolate(-)", 1, f_C2H3O2, -1, 0), ("CH2O", 1, f_CH2O, 0, 0)],
            [("C3_alkoxide(-)", 1, f_C3H5O3, -1, 0)],
            ts_symbols=f2_syms, ts_charge=-1, ts_spin=0,
            notes="Anionic C-C bond formation; def2-SVPD/def2-TZVPD mandatory for Sprint 2 DFT.",
        ),
        audit_reaction_stoichiometry(
            "TS_F5_retro_aldol_C4_to_2C2",
            "erythrose_C3_alkoxide(-) [C4H7O4-] -> glycolaldehyde + glycolaldehyde_enolate(-)",
            "formose_loop_F5_retro_aldol_1_to_2",
            [("erythrose_C3_alkoxide(-)", 1, f_C4H7O4, -1, 0)],
            [("glycolaldehyde", 1, f_C2H4O2, 0, 0), ("glycolaldehyde_enolate(-)", 1, f_C2H3O2, -1, 0)],
            ts_symbols=f5_syms, ts_charge=-1, ts_spin=0,
            notes=f5_res["isomer_note"],
        ),
        audit_reaction_stoichiometry(
            "TS_Cannizzaro_OH",
            "CH2(OH)O- + CH2O -> HCOOH + CH3O-",
            "tar_competitor_cannizzaro_hydride_transfer",
            [("CH2(OH)O-", 1, f_CH3O2, -1, 0), ("CH2O", 1, f_CH2O, 0, 0)],
            [("HCOOH", 1, f_CH2O2, 0, 0), ("CH3O-", 1, f_CH3O, -1, 0)],
            ts_symbols=cann_syms, ts_charge=-1, ts_spin=0,
            notes="Alkaline Cannizzaro hydride-transfer tar competitor (note proton transfer to HCOO- + CH3OH follows downhill).",
        ),
        audit_reaction_stoichiometry(
            "TS_R08_taut_w1",
            "HN=CHOH + H2O -> HCONH2 + H2O",
            "hcn_hydrolysis_drain_tautomerization",
            [("HN=CHOH", 1, f_CH3NO, 0, 0), ("H2O", 1, f_H2O, 0, 0)],
            [("HCONH2", 1, f_CH3NO, 0, 0), ("H2O", 1, f_H2O, 0, 0)],
            ts_symbols=taut_syms, ts_charge=0, ts_spin=0,
            notes="6-membered water-assisted iminol-to-amide proton relay.",
        ),
    ]

    # Full 11-reaction ODE network + closed catalytic loop net balance check
    ode_network_audit = [
        audit_reaction_stoichiometry("R1_hyd", "CH2O + H2O <-> CH2(OH)2", "mask", [("CH2O", 1, f_CH2O, 0, 0), ("H2O", 1, f_H2O, 0, 0)], [("CH2(OH)2", 1, f_CH4O2, 0, 0)]),
        audit_reaction_stoichiometry("R2_enol", "C2 <-> C2_enol", "loop", [("C2", 1, f_C2H4O2, 0, 0)], [("C2_enol", 1, f_C2H4O2, 0, 0)]),
        audit_reaction_stoichiometry("R3_aldol1", "C2_enol + CH2O <-> C3", "loop", [("C2_enol", 1, f_C2H4O2, 0, 0), ("CH2O", 1, f_CH2O, 0, 0)], [("C3", 1, f_C3H6O3, 0, 0)]),
        audit_reaction_stoichiometry("R4_aldol2", "C3 + CH2O <-> C4", "loop", [("C3", 1, f_C3H6O3, 0, 0), ("CH2O", 1, f_CH2O, 0, 0)], [("C4", 1, f_C4H8O4, 0, 0)]),
        audit_reaction_stoichiometry("R5_retro", "C4 <-> 2 C2", "loop", [("C4", 1, f_C4H8O4, 0, 0)], [("C2", 2, f_C2H4O2, 0, 0)]),
        audit_reaction_stoichiometry("NET_1_to_2_LOOP", "C2 + 2 CH2O -> 2 C2 (net: 2 CH2O -> C2)", "loop_closure", [("C2", 1, f_C2H4O2, 0, 0), ("CH2O", 2, f_CH2O, 0, 0)], [("C2", 2, f_C2H4O2, 0, 0)]),
        audit_reaction_stoichiometry("NET_1_to_2_OH_CYCLE", "C2 + 2 CH2O + OH- + H2O -> 2 C2 + OH- + H2O (catalytic OH-)", "loop_closure_anionic", [("C2", 1, f_C2H4O2, 0, 0), ("CH2O", 2, f_CH2O, 0, 0), ("OH-", 1, f_OH, -1, 0), ("H2O", 1, f_H2O, 0, 0)], [("C2", 2, f_C2H4O2, 0, 0), ("OH-", 1, f_OH, -1, 0), ("H2O", 1, f_H2O, 0, 0)]),
        audit_reaction_stoichiometry("R6_R08_w1", "HCN + H2O <-> HN=CHOH", "hcn_drain", [("HCN", 1, f_HCN, 0, 0), ("H2O", 1, f_H2O, 0, 0)], [("HN=CHOH", 1, f_CH3NO, 0, 0)]),
        audit_reaction_stoichiometry("R7_R08_taut", "HN=CHOH <-> HCONH2", "hcn_drain", [("HN=CHOH", 1, f_CH3NO, 0, 0)], [("HCONH2", 1, f_CH3NO, 0, 0)]),
        audit_reaction_stoichiometry("R8_R11_strecker", "CH2O + HCN <-> HOCH2CN", "hcn_drain", [("CH2O", 1, f_CH2O, 0, 0), ("HCN", 1, f_HCN, 0, 0)], [("HOCH2CN", 1, f_C2H3NO, 0, 0)]),
        audit_reaction_stoichiometry("R9_cannizzaro", "2 CH2O + H2O <-> HCOOH + CH3OH", "tar", [("CH2O", 2, f_CH2O, 0, 0), ("H2O", 1, f_H2O, 0, 0)], [("HCOOH", 1, f_CH2O2, 0, 0), ("CH3OH", 1, {"C": 1, "H": 4, "O": 1}, 0, 0)]),
        audit_reaction_stoichiometry("R10_mgx_tar", "C3 <-> MGX + H2O", "tar", [("C3", 1, f_C3H6O3, 0, 0)], [("MGX", 1, f_C3H4O2, 0, 0), ("H2O", 1, f_H2O, 0, 0)]),
        audit_reaction_stoichiometry("R11_c5_tar", "C4 + CH2O <-> C5_tar", "tar", [("C4", 1, f_C4H8O4, 0, 0), ("CH2O", 1, f_CH2O, 0, 0)], [("C5_tar", 1, f_C5H10O5, 0, 0)]),
    ]

    all_ok = all(r["balanced"] for r in minimal_ts_audit + ode_network_audit)
    assert all_ok, "Stoichiometry, charge, electron, or Clebsch-Gordan spin error detected!"

    total_wall_s = time.perf_counter() - t_start

    seeds_payload = {
        "schema_version": "1.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 4,
        "exp22_sprint": 1,
        "expert_id": "prebiotic_tar_chemist",
        "purpose": "Pre-seeds for Sprint 2 DF-B3LYP/def2-SVP(D) + IEF-PCM saddle optimization & IRC (not final barriers).",
        "pyscf_threads": 1,
        "wall_s": round(total_wall_s, 2),
        "seeds": seeds_out,
    }
    out_seeds_path.parent.mkdir(parents=True, exist_ok=True)
    out_seeds_path.write_text(json.dumps(seeds_payload, indent=2), encoding="utf-8")

    summary_payload = {
        "schema_version": "1.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 4,
        "exp22_sprint": 1,
        "expert_id": "prebiotic_tar_chemist",
        "all_stoichiometry_charge_spin_balanced": all_ok,
        "n_minimal_ts_reactions_audited": len(minimal_ts_audit),
        "n_ode_network_reactions_audited": len(ode_network_audit),
        "n_errors": 0,
        "water_ref_checks": {
            "pKw_298K": water_pkw(298.15),
            "pKw_353K": water_pkw(353.15),
            "eps_298K": water_dielectric_ref(298.15),
            "eps_353K": water_dielectric_ref(353.15),
        },
        "minimal_ts_suite_audit": minimal_ts_audit,
        "ode_network_and_loop_audit": ode_network_audit,
        "seed_verification_summary": {
            k: {
                "level": v.get("level"),
                "charge": v.get("charge"),
                "n_atoms": len(v.get("symbols", [])),
                "n_imag": v.get("n_imag", v.get("n_neg_hess_bofill")),
                "imag_freq_cm1": v.get("imag_freq_cm1"),
                "max_force_eV_A": v.get("max_force_eV_A"),
                "converged": v.get("converged"),
                "ts_seed_verified": v.get("ts_seed_verified", v.get("ts_seed_ready_for_s2_dft")),
                "key_distances_A": v.get("key_distances_A", v.get("key_distances_A_recomputed")),
            }
            for k, v in seeds_out.items()
        },
        "seeds_file": str(out_seeds_path.relative_to(REPO_ROOT)),
        "declared_assumptions": [
            "All HF/3-21G gas geometries are pre-seeds strictly for Sprint 2 DF-B3LYP/def2-SVP(D) + IEF-PCM optimization and IRC.",
            "Anions (q=-1: TS_F2_aldol_enolate_CH2O, TS_F5_retro_aldol_C4_to_2C2, TS_Cannizzaro_OH) require def2-SVPD / def2-TZVPD diffuse basis sets in Sprint 2.",
            "TS_F5_retro_aldol_C4_to_2C2 models erythrose C3-alkoxide(-) rather than erythrulose C3-alkoxide(-) because C2-C3 cleavage of erythrose C3-alkoxide directly generates glycolaldehyde + stabilized glycolaldehyde enolate(-).",
            "Top 2 competing tar/drain pathways explicitly tracked for every loop step: Cannizzaro disproportionation (TS_Cannizzaro_OH) + Strecker/HCN hydrolysis (TS_R08_w1, TS_R08_taut_w1, TS_R11_strecker_uncat) + C3 dehydration/C5 over-condensation (R10_mgx_tar, R11_c5_tar).",
        ],
        "wall_s": round(total_wall_s, 2),
    }
    out_summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"\nDONE in {total_wall_s:.2f}s | all_balanced={all_ok}", flush=True)
    print(f"Wrote {out_seeds_path.relative_to(REPO_ROOT)} and {out_summary_path.relative_to(REPO_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
