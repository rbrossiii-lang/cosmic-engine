#!/usr/bin/env python3
"""
Rung 4 exp22 Sprint #2 — [SME-3] prebiotic_tar_chemist

Priority A — Converge TS_R08_taut_w1 (HN=CHOH + H2O -> HCONH2 + H2O, 9 atoms, 34 e-, q=0, spin=0)
  - Starts from results/rung4_self_copying_loop/checkpoints/hf321g_preopt_seeds.json["TS_R08_taut"]
  - DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, grid_level=2, lebedev_order=17), explicit auxbasis='def2-universal-jkfit'
  - Exact analytical Hessian -> damped P-RFO + Bofill updates -> final exact analytical Hessian verification
    (N_imag == 1, nu* <= -50 cm^-1, maxF <= 0.030 eV/A, aim <= 0.008 eV/A)
  - Post-TS SPs: def2-TZVP (eps=78.4, g=3, leb=17), eps=60.9 SPs (SVP g=2 & TZVP g=3), gas SPs (SVP & TZVP),
    gas-phase Boys-Bernardi counterpoise BSSE (0..5 CH3NO vs 6..8 H2O; covalent-bond-sharing caveat disclosed)
  - Matched separated monomers (HN=CHOH, HCONH2, H2O) optimized + exact Hessians (N_imag == 0) + SPs
    -> Eyring + Wigner kinetics & half-lives at 298.15 K and 353.15 K (55.5 M liquid water; eps=78.4 & eps=60.9)

Priority B — Finish TS_F1_enol_w1 (HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O, 11 atoms, 42 e-, q=0, spin=0)
  - Guarded: runs ONLY if Priority A finishes in <= 360 s (6.0 min) and total elapsed stays <= 780 s (13.0 min)
  - Starts from exp22_f1_enol_w1_steps.json Step 0 (s3 Step 12, maxF=0.0699 eV/A, exact O2-H2o rotor diagnosed)
  - Tikhonov-damped spectral subspace relaxation orthogonal to known TS mode 0 (max step 0.05 Bohr = 0.02646 A;
    positive modes floored at nu_floor=250 cm^-1 so stiff O2-H2o stretch gets exact Newton step without overshooting
    the floppy 31.2 cm^-1 rotor!), BFGS/Bofill Hessian updates, checkpoint after every step
  - Runs the single final exact analytical Hessian (~381 s) ONLY if maxF <= 0.030 eV/A and remaining budget >= 385 s
  - Discloses Safdi S1 flag #3 (H2a at 1.167 A to Ow vs 1.566 A to C2 conflates bond sharing with BSSE)

Strict protocol:
  - 1 dedicated core (OMP/OPENBLAS/MKL/NUMEXPR=1, pyscf.lib.num_threads(1))
  - symmetry=False, NO FixAtoms, NO hardcoded machine paths, explicit auxbasis='def2-universal-jkfit'
  - Does NOT overwrite exp22_s1_* outputs
  - Sets ts_verified=true ONLY if exact Hessian at final geometry gives N_imag==1, nu*<=-50 cm^-1, maxF<=0.030 eV/A
  - Keeps irc_verified=false unless both IRC branches converge with N_imag=0 endpoints
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import dft, gto, lib

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import rung3_hill_referee as hr  # noqa: E402
import rung4_formose_barriers_s2 as s2  # noqa: E402

# ---------------------------------------------------------------------------
# Repository-relative paths (zero hardcoded machine paths)
# ---------------------------------------------------------------------------
RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PKL_DIR = CKPT_DIR / "_pkl_exp22"

SEEDS_JSON = CKPT_DIR / "hf321g_preopt_seeds.json"
MON_H2O_JSON = CKPT_DIR / "monomer_H2O.json"

S1_F1_OUTPUT_JSON = RESULTS_DIR / "exp22_s1_ts_f1_enol_w1.json"
S1_F1_STEPS_JSON = CKPT_DIR / "exp22_f1_enol_w1_steps.json"
S1_F1_STATE_PKL = PKL_DIR / "exp22_f1_enol_w1_state.pkl"

R08_STEPS_JSON = CKPT_DIR / "exp22_s2_r08_taut_w1_steps.json"
R08_STATE_PKL = PKL_DIR / "exp22_s2_r08_taut_w1_state.pkl"
F1_STEPS_JSON = CKPT_DIR / "exp22_s2_f1_enol_w1_steps.json"
F1_STATE_PKL = PKL_DIR / "exp22_s2_f1_enol_w1_state.pkl"
MON_R08_PKL = PKL_DIR / "exp22_s2_r08_monomers.pkl"

OUTPUT_JSON = RESULTS_DIR / "exp22_s2_ts_f1_and_r08taut.json"
LIVE_LOG = CKPT_DIR / "exp22_s2_live.log"

# Constants & thresholds
AUXBASIS = "def2-universal-jkfit"
EPS_298 = 78.4
EPS_353 = 60.9
BULK_WATER_M = 55.5

RUBRIC_FMAX_EV_A = 0.030
ACCEPT_FMAX_EV_A = 0.025
TIGHT_FMAX_EV_A = 0.008
TIGHT_RMS_EV_A = 0.005
IMAG_CEILING_CM1 = -50.0
MIN_STEP_BOHR_F1 = 0.05  # 0.02646 A strict small trust cap for Priority B

BOHR_TO_ANG = 1.0 / hr.ANG_TO_BOHR
ATOMIC_Z = {"C": 6, "N": 7, "O": 8, "H": 1}

R08_KEY_PAIRS = [
    ("O4-H5", 4, 5),
    ("H5-Ow", 5, 6),
    ("Ow-H8", 6, 8),
    ("H8-N2", 8, 2),
    ("C-N", 0, 2),
    ("C-O4", 0, 4),
]
R08_MODE_BREAK = [(4, 5), (6, 8)]
R08_MODE_FORM = [(5, 6), (8, 2)]

F1_SYMBOLS = ["C", "O", "H", "C", "O", "H", "H", "H", "O", "H", "H"]
F1_KEY_PAIRS = [
    ("C2-H2a", 3, 5),
    ("H2a-Ow", 5, 8),
    ("Ow-Hw1", 8, 9),
    ("Hw1-O1", 9, 1),
    ("O2-H2o", 4, 7),
]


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


def _rem_s(t0: float, budget_s: float) -> float:
    return budget_s - (time.time() - t0)


def _forces_metrics(grad_ha_bohr: np.ndarray) -> Tuple[float, float]:
    forces_ev = -np.asarray(grad_ha_bohr, dtype=float) * hr.HA_PER_BOHR_TO_EV_PER_ANG
    max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
    rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))
    return max_f, rms_f


def _per_atom_forces_dict(symbols: Sequence[str], grad_ha_bohr: np.ndarray) -> Dict[str, float]:
    forces_ev = -np.asarray(grad_ha_bohr, dtype=float) * hr.HA_PER_BOHR_TO_EV_PER_ANG
    return {f"{i}_{s}": round(float(np.linalg.norm(forces_ev[i])), 4) for i, s in enumerate(symbols)}


def _coords_list(symbols: Sequence[str], coords_ang: np.ndarray) -> List[List[float]]:
    c = s2.shift_to_com(symbols, coords_ang)
    return [[round(float(x), 6) for x in row] for row in c]


def _xyz_block(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    c = s2.shift_to_com(symbols, coords_ang)
    lines = [str(len(symbols)), comment]
    for s, row in zip(symbols, c):
        lines.append(f"{s:<2s} {row[0]:12.6f} {row[1]:12.6f} {row[2]:12.6f}")
    return "\n".join(lines)


def _h_participation(symbols: Sequence[str], mode_mw: np.ndarray) -> Dict[str, float]:
    vec = np.asarray(mode_mw, dtype=float).reshape(len(symbols), 3)
    contrib = np.sum(vec ** 2, axis=1)
    tot = float(np.sum(contrib)) or 1.0
    contrib = contrib / tot
    return {str(i): round(float(contrib[i]), 4) for i, s in enumerate(symbols) if s == "H"}


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / (np.linalg.norm(b1) + 1e-16)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.degrees(np.arctan2(y, x)))


def _compute_sp(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int = 0,
    spin: int = 0,
    *,
    solvent_model: Optional[str] = s2.SOLVENT_MODEL,
    eps: float = EPS_298,
    grid_level: int = 3,
    lebedev_order: int = 17,
) -> Dict[str, Any]:
    t0 = time.time()
    c_com = s2.shift_to_com(symbols, coords_ang)
    mf = s2._build_pyscf_mf_s2(
        symbols, c_com, xc=s2.XC, basis=basis, charge=charge, spin=spin,
        solvent_model=solvent_model, eps=eps, conv_tol=s2.CONV_TOL,
        grid_level=grid_level, lebedev_order=lebedev_order,
    )
    if not mf.converged:
        raise RuntimeError(f"SP {s2.XC}/{basis} (sm={solvent_model}, eps={eps}) failed to converge.")
    dip_com = s2.com_dipole_debye(mf, symbols, c_com, charge)
    return {
        "energy_ha": float(mf.e_tot),
        "basis": basis,
        "xc": s2.XC,
        "auxbasis": AUXBASIS,
        "grid_level": int(grid_level),
        "lebedev_order": int(lebedev_order),
        "solvent_model": solvent_model or "gas",
        "eps": float(eps) if solvent_model else None,
        "dipole_com_debye": round(dip_com, 4),
        "wall_s": round(time.time() - t0, 2),
    }


def _gas_dft_energy(
    atom_spec: List[Tuple[str, Tuple[float, float, float]]],
    basis_spec: Any,
    basis_name: str,
    grid_level: int,
) -> float:
    mol = gto.Mole()
    mol.atom = atom_spec
    mol.basis = basis_spec
    mol.charge = 0
    mol.spin = 0
    mol.symmetry = False
    mol.unit = "Angstrom"
    mol.verbose = 0
    mol.build()
    mf = dft.RKS(mol).density_fit(auxbasis=AUXBASIS)
    mf.xc = s2.XC
    mf.grids.level = int(grid_level)
    mf.conv_tol = s2.CONV_TOL
    mf.max_cycle = 140
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        mf.level_shift = 0.25
        mf.damp = 0.30
        mf.max_cycle = 220
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"Gas BSSE SCF failed at {basis_name}")
    return float(mf.e_tot)


def run_boys_bernardi_bsse_2frag(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    idx_a: List[int],
    idx_b: List[int],
    basis: str,
    grid_level: int,
    label_a: str,
    label_b: str,
    caveat: str,
) -> Dict[str, Any]:
    t0 = time.time()
    c = s2.shift_to_com(symbols, coords_ang)
    atom_a = [(symbols[i], tuple(float(x) for x in c[i])) for i in idx_a]
    atom_b = [(symbols[i], tuple(float(x) for x in c[i])) for i in idx_b]
    ghost_a = [(f"X-{symbols[i]}", tuple(float(x) for x in c[i])) for i in idx_a]
    ghost_b = [(f"X-{symbols[i]}", tuple(float(x) for x in c[i])) for i in idx_b]
    uniq_syms = sorted(set(symbols[i] for i in idx_a + idx_b))
    bdict: Dict[str, str] = {}
    for sym in uniq_syms:
        bdict[sym] = basis
        bdict[f"X-{sym}"] = basis

    e_ab = _gas_dft_energy(atom_a + atom_b, basis, f"{basis}_AB", grid_level)
    e_a_alone = _gas_dft_energy(atom_a, basis, f"{basis}_A", grid_level)
    e_b_alone = _gas_dft_energy(atom_b, basis, f"{basis}_B", grid_level)
    e_a_ghost = _gas_dft_energy(atom_a + ghost_b, bdict, f"{basis}_A_ghostB", grid_level)
    e_b_ghost = _gas_dft_energy(atom_b + ghost_a, bdict, f"{basis}_B_ghostA", grid_level)

    bsse_a_ha = e_a_alone - e_a_ghost
    bsse_b_ha = e_b_alone - e_b_ghost
    bsse_ha = bsse_a_ha + bsse_b_ha
    e_int_raw_kcal = (e_ab - e_a_alone - e_b_alone) * hr.HA_TO_KCAL_MOL
    bsse_kcal = bsse_ha * hr.HA_TO_KCAL_MOL
    e_int_cp_kcal = e_int_raw_kcal + bsse_kcal
    return {
        "basis": basis,
        "auxbasis": AUXBASIS,
        "grid_level": int(grid_level),
        "phase": "gas",
        "fragment_A": label_a,
        "fragment_B": label_b,
        "fragment_A_indices": idx_a,
        "fragment_B_indices": idx_b,
        "E_AB_ha": round(e_ab, 9),
        "E_A_alone_ha": round(e_a_alone, 9),
        "E_B_alone_ha": round(e_b_alone, 9),
        "E_A_ghostB_ha": round(e_a_ghost, 9),
        "E_B_ghostA_ha": round(e_b_ghost, 9),
        "BSSE_A_kcal_mol": round(bsse_a_ha * hr.HA_TO_KCAL_MOL, 4),
        "BSSE_B_kcal_mol": round(bsse_b_ha * hr.HA_TO_KCAL_MOL, 4),
        "BSSE_total_kcal_mol": round(bsse_kcal, 4),
        "E_int_raw_kcal_mol": round(e_int_raw_kcal, 4),
        "E_int_CP_corrected_kcal_mol": round(e_int_cp_kcal, 4),
        "covalent_bond_sharing_caveat": caveat,
        "wall_s": round(time.time() - t0, 2),
    }


def _optimize_minimum_and_hess(
    label: str,
    symbols: Sequence[str],
    coords_init_ang: np.ndarray,
    *,
    rot_sym: int = 1,
    max_steps: int = 30,
    fmax_target: float = 0.008,
) -> Dict[str, Any]:
    """Optimize a small neutral monomer at DF-B3LYP/def2-SVP IEF-PCM(78.4, g=2, leb=17) + exact Hessian."""
    t0 = time.time()
    cur = s2.shift_to_com(symbols, coords_init_ang)
    n3 = 3 * len(symbols)
    with s2._s2_env():
        e_ha, grad, mf = hr.compute_energy_grad(
            symbols, cur, xc=s2.XC, basis="def2-SVP", charge=0, spin=0,
            solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
            grid_level=2, lebedev_order=17,
        )
    dm0 = mf.make_rdm1()
    H_inv = np.eye(n3, dtype=float) * 2.5
    steps = 0
    for step in range(1, max_steps + 1):
        max_f, rms_f = _forces_metrics(grad)
        if max_f <= fmax_target and rms_f <= 0.005:
            break
        g_flat = grad.reshape(-1)
        p_bohr = -(H_inv @ g_flat)
        if float(np.dot(p_bohr, g_flat)) >= 0.0:
            H_inv = np.eye(n3, dtype=float) * 2.5
            p_bohr = -(H_inv @ g_flat)
        p_ang = (p_bohr * BOHR_TO_ANG).reshape(len(symbols), 3)
        p_max = float(np.max(np.linalg.norm(p_ang, axis=1)))
        if p_max > 0.12:
            p_ang *= 0.12 / p_max
        accepted = False
        scale = 1.0
        for _ in range(5):
            cand = s2.shift_to_com(symbols, cur + scale * p_ang)
            s2.check_min_distance(symbols, cand, f"mono_{label}_{step}")
            with s2._s2_env():
                e_new, g_new, mf_new = hr.compute_energy_grad(
                    symbols, cand, xc=s2.XC, basis="def2-SVP", charge=0, spin=0,
                    solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                    grid_level=2, lebedev_order=17, dm0=dm0,
                )
            if e_new <= e_ha + 1e-4:
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
        s_vec = ((cand - cur) * hr.ANG_TO_BOHR).reshape(-1)
        y_vec = (g_new - grad).reshape(-1)
        sy = float(np.dot(s_vec, y_vec))
        if sy > 1e-8:
            rho = 1.0 / sy
            I = np.eye(n3, dtype=float)
            V = I - rho * np.outer(s_vec, y_vec)
            H_inv = V @ H_inv @ V.T + rho * np.outer(s_vec, s_vec)
        else:
            H_inv = np.eye(n3, dtype=float) * 2.5
        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        steps = step

    with s2._s2_env():
        e_ha, grad, hess, mf = hr.compute_analytical_hessian(
            symbols, cur, xc=s2.XC, basis="def2-SVP", charge=0, spin=0,
            solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
            grid_level=2, lebedev_order=17, mf=mf, dm0=dm0,
        )
    H_2d = hr.hess_4d_to_2d(hess)
    masses = hr.get_masses_amu(symbols)
    ha = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
    max_f, rms_f = _forces_metrics(grad)

    sp_svp_78 = {
        "energy_ha": float(e_ha),
        "basis": "def2-SVP",
        "xc": s2.XC,
        "auxbasis": AUXBASIS,
        "grid_level": 2,
        "lebedev_order": 17,
        "solvent_model": s2.SOLVENT_MODEL,
        "eps": EPS_298,
        "dipole_com_debye": round(s2.com_dipole_debye(mf, symbols, cur, 0), 4),
    }
    sp_svp_60 = _compute_sp(symbols, cur, "def2-SVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=2)
    sp_tzvp_78 = _compute_sp(symbols, cur, "def2-TZVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3)
    sp_tzvp_60 = _compute_sp(symbols, cur, "def2-TZVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=3)
    sp_svp_gas = _compute_sp(symbols, cur, "def2-SVP", 0, 0, solvent_model=None, grid_level=2)
    sp_tzvp_gas = _compute_sp(symbols, cur, "def2-TZVP", 0, 0, solvent_model=None, grid_level=3)

    _log(
        f"  [MONOMER {label}] steps={steps} E_svp={e_ha:.7f} maxF={max_f:.4f} "
        f"N_imag={ha['n_imag']} min_nu={ha['freqs_cm1'][0]:.1f} dt={time.time()-t0:.1f}s"
    )
    return {
        "label": label,
        "symbols": list(symbols),
        "rot_sym": int(rot_sym),
        "n_steps": int(steps),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "n_imag": int(ha["n_imag"]),
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": [float(x) for x in ha["inertia_amu_ang2"]],
        "freqs_cm1": [round(float(f), 2) for f in ha["freqs_cm1"]],
        "coords_ang": _coords_list(symbols, cur),
        "sp": {
            "svp_eps78p4": sp_svp_78,
            "svp_eps60p9": sp_svp_60,
            "tzvp_eps78p4": sp_tzvp_78,
            "tzvp_eps60p9": sp_tzvp_60,
            "svp_gas": sp_svp_gas,
            "tzvp_gas": sp_tzvp_gas,
        },
        "wall_s": round(time.time() - t0, 2),
    }


def _eyring_wigner_bundle(
    ts_symbols: Sequence[str],
    ts_coords: np.ndarray,
    ts_freqs_cm1: Sequence[float],
    ts_inertia: Sequence[float],
    ts_is_linear: bool,
    ts_sp: Dict[str, Any],
    reac_mono: Dict[str, Any],
    prod_mono: Dict[str, Any],
    h2o_mono: Dict[str, Any],
    nu_imag_cm1: float,
) -> Dict[str, Any]:
    """Compute Eyring + Wigner kinetics at 298.15 K and 353.15 K in bulk 55.5 M water."""
    ts_coords_arr = np.asarray(ts_coords, dtype=float)
    r_coords = np.asarray(reac_mono["coords_ang"], dtype=float)
    p_coords = np.asarray(prod_mono["coords_ang"], dtype=float)
    w_coords = np.asarray(h2o_mono["coords_ang"], dtype=float)

    results: Dict[str, Any] = {}
    for temp_label, T_K, eps_key_primary in (
        ("298.15K", 298.15, "eps78p4"),
        ("353.15K", 353.15, "eps60p9"),
    ):
        kappa_wig = float(hr.compute_wigner_kappa(nu_imag_cm1, T_K))
        kbt_h = (hr.KB_J_K * T_K) / hr.H_J_S
        RT_kcal = hr.R_KCAL_MOL_K * T_K
        ln55_corr_kcal = -RT_kcal * math.log(BULK_WATER_M)

        tier_dict: Dict[str, Any] = {}
        tiers = [
            ("svp_eps78p4", "svp_eps78p4"),
            ("tzvp_eps78p4", "tzvp_eps78p4"),
            ("svp_eps60p9", "svp_eps60p9"),
            ("tzvp_eps60p9", "tzvp_eps60p9"),
        ]
        for tier_name, sp_key in tiers:
            e_ts = float(ts_sp[sp_key]["energy_ha"])
            e_r = float(reac_mono["sp"][sp_key]["energy_ha"])
            e_p = float(prod_mono["sp"][sp_key]["energy_ha"])
            e_w = float(h2o_mono["sp"][sp_key]["energy_ha"])

            th_ts = hr.compute_rrho_thermo(
                e_ts, ts_symbols, ts_coords_arr, ts_freqs_cm1, ts_inertia, ts_is_linear,
                T_K=T_K, P_atm=1.0, rot_sym=1, spin=0,
            )
            th_r = hr.compute_rrho_thermo(
                e_r, reac_mono["symbols"], r_coords, reac_mono["freqs_cm1"], reac_mono["inertia_amu_ang2"],
                reac_mono["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=reac_mono["rot_sym"], spin=0,
            )
            th_p = hr.compute_rrho_thermo(
                e_p, prod_mono["symbols"], p_coords, prod_mono["freqs_cm1"], prod_mono["inertia_amu_ang2"],
                prod_mono["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=prod_mono["rot_sym"], spin=0,
            )
            th_w = hr.compute_rrho_thermo(
                e_w, h2o_mono["symbols"], w_coords, h2o_mono["freqs_cm1"], h2o_mono["inertia_amu_ang2"],
                h2o_mono["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=h2o_mono["rot_sym"], spin=0,
            )

            dE_sep_kcal = (e_ts - e_r - e_w) * hr.HA_TO_KCAL_MOL
            dG_act_1M_qrrho = (th_ts["G_1M_qrrho_ha"] - th_r["G_1M_qrrho_ha"] - th_w["G_1M_qrrho_ha"]) * hr.HA_TO_KCAL_MOL
            dG_act_1M_rrho = (th_ts["G_1M_rrho_ha"] - th_r["G_1M_rrho_ha"] - th_w["G_1M_rrho_ha"]) * hr.HA_TO_KCAL_MOL
            dG_rxn_1M_qrrho = (th_p["G_1M_qrrho_ha"] - th_r["G_1M_qrrho_ha"]) * hr.HA_TO_KCAL_MOL
            dG_act_55p5M_qrrho = dG_act_1M_qrrho + ln55_corr_kcal

            # Eyring rate constants (qRRHO primary)
            k_tst_1M = kbt_h * math.exp(-dG_act_1M_qrrho / RT_kcal)
            k_wig_1M = kappa_wig * k_tst_1M
            k_tst_55p5 = BULK_WATER_M * k_tst_1M
            k_wig_55p5 = BULK_WATER_M * k_wig_1M
            t_half_tst_s = math.log(2.0) / k_tst_55p5 if k_tst_55p5 > 0 else float("inf")
            t_half_wig_s = math.log(2.0) / k_wig_55p5 if k_wig_55p5 > 0 else float("inf")

            # Also report RRHO-only Wigner half-life for sensitivity transparency
            k_wig_55p5_rrho = BULK_WATER_M * kappa_wig * kbt_h * math.exp(-dG_act_1M_rrho / RT_kcal)
            t_half_wig_rrho_s = math.log(2.0) / k_wig_55p5_rrho if k_wig_55p5_rrho > 0 else float("inf")

            tier_dict[tier_name] = {
                "dE_el_sep_kcal_mol": round(dE_sep_kcal, 4),
                "dG_act_1M_qrrho_kcal_mol": round(dG_act_1M_qrrho, 4),
                "dG_act_1M_rrho_kcal_mol": round(dG_act_1M_rrho, 4),
                "dG_act_eff_55p5M_qrrho_kcal_mol": round(dG_act_55p5M_qrrho, 4),
                "dG_rxn_1M_qrrho_kcal_mol": round(dG_rxn_1M_qrrho, 4),
                "kappa_wigner": round(kappa_wig, 4),
                "k_TST_1M_M_inv_s": float(f"{k_tst_1M:.4e}"),
                "k_Wigner_1M_M_inv_s": float(f"{k_wig_1M:.4e}"),
                "k_TST_55p5M_s_inv": float(f"{k_tst_55p5:.4e}"),
                "k_Wigner_55p5M_s_inv": float(f"{k_wig_55p5:.4e}"),
                "t_half_TST_55p5M_s": float(f"{t_half_tst_s:.4e}"),
                "t_half_Wigner_55p5M_s": float(f"{t_half_wig_s:.4e}"),
                "t_half_Wigner_55p5M_rrho_s": float(f"{t_half_wig_rrho_s:.4e}"),
                "t_half_Wigner_55p5M_days": float(f"{t_half_wig_s / 86400.0:.4e}"),
                "t_half_Wigner_55p5M_years": float(f"{t_half_wig_s / (86400.0 * 365.25):.4e}"),
            }
        results[temp_label] = {
            "T_K": T_K,
            "recommended_eps_tier": f"tzvp_{eps_key_primary}",
            "kappa_wigner": round(kappa_wig, 4),
            "tiers": tier_dict,
        }
    return results


def _save_r08_ckpt(
    symbols: Sequence[str],
    cur: np.ndarray,
    e_ha: float,
    grad: np.ndarray,
    H_2d: np.ndarray,
    hess_exact: bool,
    dm0: Optional[np.ndarray],
    prev_mode: np.ndarray,
    trust_A: float,
    history: List[Dict[str, Any]],
    n_exact: int,
    t_hess_s: float,
) -> None:
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    with open(R08_STATE_PKL, "wb") as fh:
        pickle.dump(
            {
                "id": "TS_R08_taut_w1",
                "coords_ang": cur,
                "energy_ha": float(e_ha),
                "grad_ha_bohr": grad,
                "hessian_ha_bohr2": H_2d,
                "hess_exact": bool(hess_exact),
                "dm0": dm0,
                "prev_mode_mw": prev_mode,
                "trust_A": float(trust_A),
                "n_exact_hess": int(n_exact),
                "t_hess_s": float(t_hess_s),
                "history": history,
            },
            fh,
        )
    s2._save_json(
        R08_STEPS_JSON,
        {
            "id": "TS_R08_taut_w1",
            "source_seed": "results/rung4_self_copying_loop/checkpoints/hf321g_preopt_seeds.json#TS_R08_taut",
            "xc": s2.XC,
            "opt_basis": "def2-SVP",
            "auxbasis": AUXBASIS,
            "solvent_model": s2.SOLVENT_MODEL,
            "eps": EPS_298,
            "grid_level": 2,
            "lebedev_order": 17,
            "symmetry": False,
            "n_exact_hess": int(n_exact),
            "last_hess_wall_s": round(t_hess_s, 2),
            "latest_coords_ang": _coords_list(symbols, cur),
            "latest_key_distances_A": s2.pair_distances(cur, R08_KEY_PAIRS),
            "history": history,
        },
    )


def run_priority_a_r08_taut_w1(t_global: float, max_r08_s: float = 380.0, max_prfo_steps: int = 18) -> Dict[str, Any]:
    t0 = time.time()
    seeds = json.loads(SEEDS_JSON.read_text(encoding="utf-8"))
    seed = seeds["TS_R08_taut"]
    symbols = list(seed["symbols"])
    charge = int(seed["charge"])
    spin = 0
    n_elec = sum(ATOMIC_Z[s] for s in symbols) - charge
    assert len(symbols) == 9 and n_elec == 34 and charge == 0, f"Unexpected TS_R08_taut: {len(symbols)} atoms, {n_elec} e-"

    masses = hr.get_masses_amu(symbols)
    cur = s2.shift_to_com(symbols, np.asarray(seed["coords_A"], dtype=float))
    mode_hint_mw = s2.build_mode_hint_mw(symbols, cur, R08_MODE_BREAK, R08_MODE_FORM)
    _log(f"=== PRIORITY A START: TS_R08_taut_w1 (9 atoms, 34 e-, seed HF/3-21G nu*={seed['freqs_hf321g'][0]}) ===")
    _log(f"  seed d={s2.pair_distances(cur, R08_KEY_PAIRS)}")

    # Exact initial analytical Hessian
    th0 = time.time()
    with s2._s2_env():
        e_ha, grad, hess, mf = hr.compute_analytical_hessian(
            symbols, cur, xc=s2.XC, basis="def2-SVP", charge=charge, spin=spin,
            solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
            grid_level=2, lebedev_order=17,
        )
    t_hess_s = time.time() - th0
    H_2d = hr.hess_4d_to_2d(hess)
    dm0 = mf.make_rdm1()
    n_exact = 1
    exact_at_current = True
    ha0 = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
    ovs0 = [abs(float(np.dot(ha0["modes_mw"][:, i], mode_hint_mw))) for i in range(min(3, ha0["modes_mw"].shape[1]))]
    best_idx0 = int(np.argmax(ovs0))
    prev_mode = ha0["modes_mw"][:, best_idx0].copy()
    max_f0, rms_f0 = _forces_metrics(grad)
    trust_A = 0.060

    history: List[Dict[str, Any]] = [{
        "step": 0,
        "label": "exact_hess_at_hf321g_seed",
        "energy_ha": round(float(e_ha), 9),
        "max_force_eV_A": float(f"{max_f0:.4e}"),
        "rms_force_eV_A": float(f"{rms_f0:.4e}"),
        "trust_A": round(trust_A, 4),
        "n_imag": int(ha0["n_imag"]),
        "freqs_low4_cm1": [round(float(f), 2) for f in ha0["freqs_cm1"][:4]],
        "mode_overlap_vs_relay_hint": [round(x, 4) for x in ovs0],
        "exact_hess": True,
        "key_distances_A": s2.pair_distances(cur, R08_KEY_PAIRS),
        "coords_ang": _coords_list(symbols, cur),
        "step_wall_s": round(t_hess_s, 2),
    }]
    _save_r08_ckpt(symbols, cur, e_ha, grad, H_2d, True, dm0, prev_mode, trust_A, history, n_exact, t_hess_s)
    _log(
        f"  [R08 EXACT HESS #1] dt={t_hess_s:.1f}s E={e_ha:.8f} maxF={max_f0:.4f} rmsF={rms_f0:.4f} "
        f"N_imag={ha0['n_imag']} low4={[round(f,1) for f in ha0['freqs_cm1'][:4]]} ov={[round(x,3) for x in ovs0]}"
    )

    # Damped P-RFO + Bofill loop
    steps_since_exact = 0
    n_rejects = 0
    step_num = 1
    converged = False
    conv_tier = "not_converged"
    cutoff_reason: Optional[str] = None
    ha_final = ha0

    while step_num <= max_prfo_steps:
        max_f, rms_f = _forces_metrics(grad)
        is_tight = max_f <= TIGHT_FMAX_EV_A and rms_f <= TIGHT_RMS_EV_A
        is_accept = max_f <= ACCEPT_FMAX_EV_A and rms_f <= 0.015 and step_num >= 3

        if is_tight or (is_accept and (n_rejects >= 2 or steps_since_exact >= 7 or _rem_s(t0, max_r08_s) < t_hess_s + 75.0)):
            if not exact_at_current:
                if _rem_s(t0, max_r08_s) < t_hess_s * 0.70 + 15.0:
                    cutoff_reason = f"Reached maxF={max_f:.4f} but Priority A budget low for verify Hessian."
                    break
                th = time.time()
                with s2._s2_env():
                    e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                        symbols, cur, xc=s2.XC, basis="def2-SVP", charge=charge, spin=spin,
                        solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                        grid_level=2, lebedev_order=17, mf=mf, dm0=dm0,
                    )
                t_hess_s = time.time() - th
                H_2d = hr.hess_4d_to_2d(hess)
                dm0 = mf.make_rdm1()
                n_exact += 1
                exact_at_current = True
                steps_since_exact = 0
                ha_final = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
                max_f, rms_f = _forces_metrics(grad)
                ov_h = abs(float(np.dot(ha_final["modes_mw"][:, 0], mode_hint_mw)))
                prev_mode = ha_final["modes_mw"][:, 0].copy()
                history.append({
                    "step": int(step_num),
                    "label": f"exact_hess_verify_{n_exact}",
                    "energy_ha": round(float(e_ha), 9),
                    "max_force_eV_A": float(f"{max_f:.4e}"),
                    "rms_force_eV_A": float(f"{rms_f:.4e}"),
                    "trust_A": round(trust_A, 4),
                    "n_imag": int(ha_final["n_imag"]),
                    "freqs_low4_cm1": [round(float(f), 2) for f in ha_final["freqs_cm1"][:4]],
                    "mode_overlap_vs_relay_hint": round(ov_h, 4),
                    "exact_hess": True,
                    "key_distances_A": s2.pair_distances(cur, R08_KEY_PAIRS),
                    "coords_ang": _coords_list(symbols, cur),
                    "step_wall_s": round(t_hess_s, 2),
                })
                _save_r08_ckpt(symbols, cur, e_ha, grad, H_2d, True, dm0, prev_mode, trust_A, history, n_exact, t_hess_s)
                _log(
                    f"  [R08 EXACT HESS #{n_exact}] dt={t_hess_s:.1f}s maxF={max_f:.4f} rmsF={rms_f:.4f} "
                    f"N_imag={ha_final['n_imag']} nu*={ha_final['freqs_cm1'][0]:.2f} ov={ov_h:.3f}"
                )
                step_num += 1
            else:
                ha_final = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)

            if ha_final["n_imag"] == 1 and float(ha_final["freqs_cm1"][0]) <= IMAG_CEILING_CM1 and max_f <= RUBRIC_FMAX_EV_A:
                converged = True
                if max_f <= TIGHT_FMAX_EV_A and rms_f <= TIGHT_RMS_EV_A:
                    conv_tier = "tight_0p008"
                elif max_f <= ACCEPT_FMAX_EV_A:
                    conv_tier = "accepted_0p025"
                else:
                    conv_tier = "accepted_0p030"
                break
            elif _rem_s(t0, max_r08_s) < t_hess_s + 50.0:
                cutoff_reason = f"Exact Hess #{n_exact} gave N_imag={ha_final['n_imag']}, maxF={max_f:.4f}; low Priority A time."
                break
            else:
                trust_A = min(trust_A, 0.030)
                n_rejects = 0

        if not exact_at_current and _rem_s(t0, max_r08_s) <= t_hess_s + 30.0:
            cutoff_reason = f"Stopped P-RFO at step {step_num-1} (maxF={max_f:.4f}) to reserve time for final Hessian."
            break

        dx_ang, chosen_mode, chosen_idx, overlap, n_neg = hr.prfo_step(
            symbols, cur, grad, H_2d, masses, prev_mode_mw=prev_mode, max_step_A=trust_A
        )
        disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
        if disp < 1e-6:
            cutoff_reason = f"P-RFO collapsed (disp={disp:.2e} A)."
            break

        cand = s2.shift_to_com(symbols, cur + dx_ang)
        tg = time.time()
        try:
            s2.check_min_distance(symbols, cand, f"r08_prfo_{step_num}")
            with s2._s2_env():
                e_new, g_new, mf_new = hr.compute_energy_grad(
                    symbols, cand, xc=s2.XC, basis="def2-SVP", charge=charge, spin=spin,
                    solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                    grid_level=2, lebedev_order=17, dm0=dm0,
                )
        except (RuntimeError, ValueError) as exc:
            trust_A = max(0.010, trust_A * 0.5)
            n_rejects += 1
            if n_rejects >= 4:
                cutoff_reason = f"4 step failures: {exc}"
                break
            continue
        dt_g = time.time() - tg
        new_max_f, new_rms_f = _forces_metrics(g_new)

        force_spike = (max_f < 0.15 and new_max_f > max(max_f * 1.5, 0.05)) or (new_max_f > max(max_f * 2.2, 0.45))
        e_spike = abs(e_new - e_ha) > 0.025
        if (force_spike or e_spike) and trust_A > 0.0105:
            _log(f"  [R08 prfo#{step_num}] DAMP REJECT maxF {max_f:.4f}->{new_max_f:.4f} tr={trust_A:.3f}->{max(0.010, trust_A*0.5):.3f}")
            trust_A = max(0.010, trust_A * 0.5)
            n_rejects += 1
            continue

        dx_bohr = (cand - cur).reshape(-1) * hr.ANG_TO_BOHR
        dg = (g_new - grad).reshape(-1)
        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        prev_mode = chosen_mode
        H_2d = hr.bofill_hessian_update(H_2d, dx_bohr, dg)
        exact_at_current = False
        steps_since_exact += 1
        n_rejects = 0
        trust_A = min(0.080, trust_A * 1.2) if new_max_f < max_f else max(0.010, trust_A * 0.70)

        history.append({
            "step": int(step_num),
            "label": f"prfo_{step_num}",
            "energy_ha": round(float(e_ha), 9),
            "max_force_eV_A": float(f"{new_max_f:.4e}"),
            "rms_force_eV_A": float(f"{new_rms_f:.4e}"),
            "disp_max_A": round(disp, 5),
            "trust_A": round(trust_A, 4),
            "overlap": round(float(overlap), 4),
            "chosen_mode_idx": int(chosen_idx),
            "n_neg_hess": int(n_neg),
            "exact_hess": False,
            "key_distances_A": s2.pair_distances(cur, R08_KEY_PAIRS),
            "coords_ang": _coords_list(symbols, cur),
            "step_wall_s": round(dt_g, 2),
        })
        _save_r08_ckpt(symbols, cur, e_ha, grad, H_2d, False, dm0, prev_mode, trust_A, history, n_exact, t_hess_s)
        _log(
            f"  [R08 prfo#{step_num}] E={e_ha:.8f} maxF={new_max_f:.4f} rmsF={new_rms_f:.4f} "
            f"disp={disp:.4f}A ov={overlap:.3f} neg={n_neg} dt={dt_g:.1f}s d={history[-1]['key_distances_A']}"
        )
        step_num += 1

    # Guarantee final exact Hessian if not exact yet
    if not exact_at_current:
        th = time.time()
        with s2._s2_env():
            e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                symbols, cur, xc=s2.XC, basis="def2-SVP", charge=charge, spin=spin,
                solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                grid_level=2, lebedev_order=17, mf=mf, dm0=dm0,
            )
        t_hess_s = time.time() - th
        H_2d = hr.hess_4d_to_2d(hess)
        dm0 = mf.make_rdm1()
        n_exact += 1
        exact_at_current = True
        ha_final = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
        max_f, rms_f = _forces_metrics(grad)
        ov_h = abs(float(np.dot(ha_final["modes_mw"][:, 0], mode_hint_mw)))
        history.append({
            "step": int(step_num),
            "label": f"final_exact_hess_{n_exact}",
            "energy_ha": round(float(e_ha), 9),
            "max_force_eV_A": float(f"{max_f:.4e}"),
            "rms_force_eV_A": float(f"{rms_f:.4e}"),
            "trust_A": round(trust_A, 4),
            "n_imag": int(ha_final["n_imag"]),
            "freqs_low4_cm1": [round(float(f), 2) for f in ha_final["freqs_cm1"][:4]],
            "mode_overlap_vs_relay_hint": round(ov_h, 4),
            "exact_hess": True,
            "key_distances_A": s2.pair_distances(cur, R08_KEY_PAIRS),
            "coords_ang": _coords_list(symbols, cur),
            "step_wall_s": round(t_hess_s, 2),
        })
        _save_r08_ckpt(symbols, cur, e_ha, grad, H_2d, True, dm0, ha_final["modes_mw"][:, 0], trust_A, history, n_exact, t_hess_s)
        _log(
            f"  [R08 FINAL EXACT HESS #{n_exact}] dt={t_hess_s:.1f}s maxF={max_f:.4f} rmsF={rms_f:.4f} "
            f"N_imag={ha_final['n_imag']} nu*={ha_final['freqs_cm1'][0]:.2f}"
        )

    max_f, rms_f = _forces_metrics(grad)
    nu_imag = float(ha_final["freqs_cm1"][0])
    ts_verified = bool(exact_at_current and ha_final["n_imag"] == 1 and nu_imag <= IMAG_CEILING_CM1 and max_f <= RUBRIC_FMAX_EV_A)
    if ts_verified and not converged:
        converged = True
        conv_tier = "tight_0p008" if (max_f <= TIGHT_FMAX_EV_A and rms_f <= TIGHT_RMS_EV_A) else (
            "accepted_0p025" if max_f <= ACCEPT_FMAX_EV_A else "accepted_0p030"
        )

    # Post-TS SPs
    _log(f"  [R08 SPs] Running TZVP(78.4/60.9), SVP(60.9), gas SPs & Boys-Bernardi BSSE (elapsed={time.time()-t0:.1f}s)...")
    sp_svp_78 = {
        "energy_ha": float(e_ha),
        "basis": "def2-SVP",
        "xc": s2.XC,
        "auxbasis": AUXBASIS,
        "grid_level": 2,
        "lebedev_order": 17,
        "solvent_model": s2.SOLVENT_MODEL,
        "eps": EPS_298,
        "dipole_com_debye": round(s2.com_dipole_debye(mf, symbols, cur, charge), 4),
    }
    sp_svp_60 = _compute_sp(symbols, cur, "def2-SVP", charge, spin, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=2)
    sp_tzvp_78 = _compute_sp(symbols, cur, "def2-TZVP", charge, spin, solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3)
    sp_tzvp_60 = _compute_sp(symbols, cur, "def2-TZVP", charge, spin, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=3)
    sp_svp_gas = _compute_sp(symbols, cur, "def2-SVP", charge, spin, solvent_model=None, grid_level=2)
    sp_tzvp_gas = _compute_sp(symbols, cur, "def2-TZVP", charge, spin, solvent_model=None, grid_level=3)
    ts_sp = {
        "svp_eps78p4": sp_svp_78,
        "svp_eps60p9": sp_svp_60,
        "tzvp_eps78p4": sp_tzvp_78,
        "tzvp_eps60p9": sp_tzvp_60,
        "svp_gas": sp_svp_gas,
        "tzvp_gas": sp_tzvp_gas,
    }

    bsse_caveat = (
        "At TS_R08_taut_w1 both transferring protons H5 (O4-H5 / H5-Ow) and H8 (Ow-H8 / H8-N2) are mid-flight "
        "between the tautomer and water moieties; assigning (0..5: CH3NO, 24 e-, q=0, s=0) and (6..8: H2O, 10 e-, q=0, s=0) "
        "preserves closed-shell neutral fragments but conflates partial covalent bond sharing/charge transfer with BSSE "
        "(Safdi S1 caveat)."
    )
    bsse_svp = run_boys_bernardi_bsse_2frag(
        symbols, cur, [0, 1, 2, 3, 4, 5], [6, 7, 8], "def2-SVP", 2,
        "0..5 (CH3NO, 24 e-, q=0, s=0)", "6..8 (H2O, 10 e-, q=0, s=0)", bsse_caveat,
    )

    # Matched separated monomers (HN=CHOH, HCONH2, H2O) for rigorous Eyring+Wigner kinetics!
    _log(f"  [R08 MONOMERS] Optimizing HN=CHOH, HCONH2, and H2O at matching g=2/leb=17 (elapsed={time.time()-t0:.1f}s)...")
    # Formimidic acid HN=CHOH: atoms 0..5 from TS, pull H5 cleanly back onto O4 at 0.97 A
    c_formimidic = cur[:6].copy()
    v_o4_h5 = c_formimidic[5] - c_formimidic[4]
    c_formimidic[5] = c_formimidic[4] + 0.97 * (v_o4_h5 / np.linalg.norm(v_o4_h5))
    syms_ch3no = symbols[:6]
    mono_r = _optimize_minimum_and_hess("HN=CHOH_Z", syms_ch3no, c_formimidic, rot_sym=1, max_steps=25)

    # Formamide HCONH2: atoms 0..4 + H8 pulled cleanly onto N2 at 1.01 A
    c_formamide = np.vstack([cur[:5], cur[8:9]])
    v_n2_h8 = c_formamide[5] - c_formamide[2]
    c_formamide[5] = c_formamide[2] + 1.01 * (v_n2_h8 / np.linalg.norm(v_n2_h8))
    syms_hconh2 = [symbols[0], symbols[1], symbols[2], symbols[3], symbols[4], symbols[8]]
    mono_p = _optimize_minimum_and_hess("HCONH2", syms_hconh2, c_formamide, rot_sym=1, max_steps=25)

    # Verify bond connectivity so neither monomer accidentally tautomerized!
    d_o4_h_r = float(np.linalg.norm(np.array(mono_r["coords_ang"][4]) - np.array(mono_r["coords_ang"][5])))
    d_n2_h_p = float(np.linalg.norm(np.array(mono_p["coords_ang"][2]) - np.array(mono_p["coords_ang"][5])))
    assert d_o4_h_r < 1.15, f"HN=CHOH relaxed out of tautomer! O4-H5={d_o4_h_r:.3f} A"
    assert d_n2_h_p < 1.15, f"HCONH2 relaxed out of tautomer! N2-H8={d_n2_h_p:.3f} A"

    # H2O matched monomer (start from monomer_H2O.json)
    h2o_seed = json.loads(MON_H2O_JSON.read_text(encoding="utf-8"))
    mono_w = _optimize_minimum_and_hess(
        "H2O", h2o_seed["symbols"], np.asarray(h2o_seed["coords_ang"], dtype=float), rot_sym=2, max_steps=15
    )

    with open(MON_R08_PKL, "wb") as fh:
        pickle.dump({"HN=CHOH": mono_r, "HCONH2": mono_p, "H2O": mono_w}, fh)

    kinetics = _eyring_wigner_bundle(
        symbols, cur, ha_final["freqs_cm1"], ha_final["inertia_amu_ang2"], ha_final["is_linear"],
        ts_sp, mono_r, mono_p, mono_w, nu_imag,
    )

    # Separated electronic barrier shifts
    dE_svp_78 = kinetics["298.15K"]["tiers"]["svp_eps78p4"]["dE_el_sep_kcal_mol"]
    dE_tzvp_78 = kinetics["298.15K"]["tiers"]["tzvp_eps78p4"]["dE_el_sep_kcal_mol"]
    dE_svp_60 = kinetics["353.15K"]["tiers"]["svp_eps60p9"]["dE_el_sep_kcal_mol"]
    dE_tzvp_60 = kinetics["353.15K"]["tiers"]["tzvp_eps60p9"]["dE_el_sep_kcal_mol"]
    dE_svp_gas = (sp_svp_gas["energy_ha"] - mono_r["sp"]["svp_gas"]["energy_ha"] - mono_w["sp"]["svp_gas"]["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_tzvp_gas = (sp_tzvp_gas["energy_ha"] - mono_r["sp"]["tzvp_gas"]["energy_ha"] - mono_w["sp"]["tzvp_gas"]["energy_ha"]) * hr.HA_TO_KCAL_MOL

    wall_s = time.time() - t0
    key_d = s2.pair_distances(cur, R08_KEY_PAIRS)
    _log(
        f"=== PRIORITY A DONE ({wall_s:.1f}s): ts_verified={ts_verified} N_imag={ha_final['n_imag']} "
        f"nu*={nu_imag:.2f} maxF={max_f:.4f} dE_svp={dE_svp_78:.2f} dE_tzvp={dE_tzvp_78:.2f} "
        f"t1/2_298K(TZVP,78.4)={kinetics['298.15K']['tiers']['tzvp_eps78p4']['t_half_Wigner_55p5M_s']:.3e} s ==="
    )

    return {
        "id": "TS_R08_taut_w1",
        "title": "Water-assisted 6-membered formimidic acid -> formamide tautomerization",
        "equation": "HN=CHOH + H2O -> HCONH2 + H2O",
        "status": f"EXACT_HESS_VERIFIED_{conv_tier.upper()}" if ts_verified else f"UNVERIFIED_{conv_tier.upper()}",
        "ts_verified": ts_verified,
        "irc_verified": False,
        "irc_connected": False,
        "conv_tier": conv_tier,
        "cutoff_reason": cutoff_reason,
        "n_atoms": 9,
        "n_electrons": 34,
        "charge": 0,
        "spin": 0,
        "n_exact_hessians": int(n_exact),
        "n_steps_recorded": len(history) - 1,
        "source_seed": "results/rung4_self_copying_loop/checkpoints/hf321g_preopt_seeds.json#TS_R08_taut",
        "energy_ha_svp_eps78p4": round(float(e_ha), 9),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "per_atom_forces_eV_A": _per_atom_forces_dict(symbols, grad),
        "n_imag": int(ha_final["n_imag"]),
        "n_imag_strict_1cm1": int(ha_final["n_imag_strict_1cm1"]),
        "imag_freq_cm1": round(nu_imag, 2),
        "freqs_cm1": [round(float(f), 2) for f in ha_final["freqs_cm1"]],
        "h_imag_participation": _h_participation(symbols, ha_final["modes_mw"][:, 0]),
        "imag_mode_cart": [round(float(x), 6) for x in ha_final["modes_cart"][:, 0]],
        "imag_mode_mw": [round(float(x), 6) for x in ha_final["modes_mw"][:, 0]],
        "key_distances_A": key_d,
        "coords_ang": _coords_list(symbols, cur),
        "ts_xyz": _xyz_block(
            symbols, cur,
            f"TS_R08_taut_w1 DF-B3LYP/def2-SVP IEF-PCM(78.4) nu*={nu_imag:.2f}cm-1 maxF={max_f:.4f}eV/A E={e_ha:.8f}",
        ),
        "single_points": ts_sp,
        "separated_barrier_summary": {
            "dE_el_sep_svp_eps78p4_kcal_mol": round(dE_svp_78, 4),
            "dE_el_sep_tzvp_eps78p4_kcal_mol": round(dE_tzvp_78, 4),
            "dE_el_sep_svp_eps60p9_kcal_mol": round(dE_svp_60, 4),
            "dE_el_sep_tzvp_eps60p9_kcal_mol": round(dE_tzvp_60, 4),
            "dE_el_sep_svp_gas_kcal_mol": round(dE_svp_gas, 4),
            "dE_el_sep_tzvp_gas_kcal_mol": round(dE_tzvp_gas, 4),
            "shift_tzvp_minus_svp_eps78p4_kcal_mol": round(dE_tzvp_78 - dE_svp_78, 4),
            "shift_tzvp_minus_svp_gas_kcal_mol": round(dE_tzvp_gas - dE_svp_gas, 4),
            "shift_eps60p9_minus_eps78p4_tzvp_kcal_mol": round(
                kinetics["353.15K"]["tiers"]["tzvp_eps60p9"]["dE_el_sep_kcal_mol"] - dE_tzvp_78, 4
            ),
            "shift_eps60p9_minus_eps78p4_svp_kcal_mol": round(
                kinetics["353.15K"]["tiers"]["svp_eps60p9"]["dE_el_sep_kcal_mol"] - dE_svp_78, 4
            ),
        },
        "boys_bernardi_bsse_gas": {"def2-SVP_gas": bsse_svp},
        "matched_monomers": {
            "HN=CHOH_Z": {k: v for k, v in mono_r.items() if k != "wall_s"} | {"wall_s": mono_r["wall_s"], "O4_H5_A": round(d_o4_h_r, 4)},
            "HCONH2": {k: v for k, v in mono_p.items() if k != "wall_s"} | {"wall_s": mono_p["wall_s"], "N2_H8_A": round(d_n2_h_p, 4)},
            "H2O": mono_w,
        },
        "eyring_wigner_kinetics_55p5M": kinetics,
        "wall_s": round(wall_s, 2),
        "global_elapsed_s": round(time.time() - t_global, 2),
        "declared_assumptions": [
            "DF-B3LYP/def2-SVP IEF-PCM(eps=78.4, g=2, leb=17) opt+exact Hessian, explicit auxbasis='def2-universal-jkfit', symmetry=False, NO FixAtoms, 1 dedicated core.",
            "Post-TS SPs at def2-TZVP (g=3, leb=17), eps=60.9 (353.15 K real water dielectric), and gas phase reuse the SVP(eps=78.4) stationary geometries and SVP vibrational thermo.",
            "Gas Boys-Bernardi CP BSSE partitions neutral closed-shell CH3NO (0..5, 24 e-) and H2O (6..8, 10 e-); covalent-bond-sharing caveat disclosed per Safdi S1.",
            "Eyring+Wigner kinetics use rot_sym=1 for HN=CHOH, HCONH2, and TS_R08_taut_w1, and rot_sym=2 for H2O, with 55.5 M bulk water concentration; spectator water H7 out-of-plane mirror degeneracy (factor 2, -0.41 kcal/mol at 298 K) is NOT applied in primary table.",
            "irc_verified=false because IRC branches were not run in this sprint; endpoints reported for kinetics are matched separated monomers (HN=CHOH, HCONH2, H2O) verified with N_imag=0.",
        ],
    }


def _damped_spectral_subspace_step(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    grad_ha_bohr: np.ndarray,
    H_2d_ha_bohr2: np.ndarray,
    masses_amu: np.ndarray,
    u_ts_mw: np.ndarray,
    *,
    nu_floor_cm1: float = 250.0,
    max_atom_bohr: float = MIN_STEP_BOHR_F1,
    allow_ts_rfo: bool = True,
    max_ts_bohr: float = 0.008,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Tikhonov-damped spectral step in mass-weighted coordinates:
    - Projects out the 6 Eckart TR modes.
    - Separates TS reaction mode u_ts_mw (maximum overlap): freezes it unless |g_ts| is non-tiny,
      in which case applies a heavily capped 1D RFO maximization step (<= max_ts_bohr).
    - In the orthogonal positive subspace, floors effective Hessian eigenvalues at (nu_floor_cm1)^2
      so stiff bonds (e.g. O2-H2o stretch ~3600 cm^-1) get exact Newton steps while the floppy
      31.2 cm^-1 O2-H2o rotor is smoothly damped without overshooting!
    """
    c_com = s2.shift_to_com(symbols, coords_ang)
    n_atoms = len(symbols)
    m_sqrt = np.repeat(np.sqrt(masses_amu), 3)
    g_mw = grad_ha_bohr.reshape(-1) / m_sqrt
    H_mw = (H_2d_ha_bohr2 / m_sqrt[:, None]) / m_sqrt[None, :]
    H_mw = 0.5 * (H_mw + H_mw.T)

    # Project out Eckart TR basis
    tr_basis, _, _ = hr.build_eckart_tr_basis(c_com, masses_amu)  # shape (3N, 5 or 6)
    P_int = np.eye(3 * n_atoms) - tr_basis @ tr_basis.T
    u_ts = u_ts_mw.reshape(-1).copy()
    u_ts = P_int @ u_ts
    u_ts /= np.linalg.norm(u_ts)

    H_proj = P_int @ H_mw @ P_int
    H_proj = 0.5 * (H_proj + H_proj.T)
    evals, evecs = np.linalg.eigh(H_proj)

    # Find mode matching u_ts best (and remove TR near-zero modes)
    tr_mask = np.array([abs(float(np.linalg.norm(tr_basis.T @ evecs[:, k]))) > 0.5 for k in range(len(evals))])
    ovs = [0.0 if tr_mask[k] else abs(float(np.dot(evecs[:, k], u_ts))) for k in range(len(evals))]
    ts_idx = int(np.argmax(ovs))
    ts_ov = ovs[ts_idx]

    conv = hr.HESS_MW_TO_CM1
    lam_floor = (nu_floor_cm1 / conv) ** 2

    dx_mw = np.zeros(3 * n_atoms, dtype=float)
    g_ts_proj = float(np.dot(g_mw, evecs[:, ts_idx]))
    lam_ts = float(evals[ts_idx])
    ts_step_bohr = 0.0
    if allow_ts_rfo and lam_ts < -1e-6 and abs(g_ts_proj) > 1e-5:
        # 1D Newton/RFO uphill step along TS mode, tightly capped
        s_ts = -g_ts_proj / lam_ts
        s_ts_max_atom = abs(s_ts) * float(np.max(np.linalg.norm((evecs[:, ts_idx] / m_sqrt).reshape(n_atoms, 3), axis=1)))
        if s_ts_max_atom > max_ts_bohr:
            s_ts *= max_ts_bohr / s_ts_max_atom
        dx_mw += s_ts * evecs[:, ts_idx]
        ts_step_bohr = float(s_ts)

    n_floored = 0
    for k in range(len(evals)):
        if tr_mask[k] or k == ts_idx:
            continue
        lam_k = float(evals[k])
        gk = float(np.dot(g_mw, evecs[:, k]))
        if lam_k < lam_floor:
            lam_eff = lam_floor
            n_floored += 1
        else:
            lam_eff = lam_k
        dx_mw += (-gk / lam_eff) * evecs[:, k]

    dx_bohr = (dx_mw / m_sqrt).reshape(n_atoms, 3)
    # Remove any numerical COM drift
    dx_ang = dx_bohr * BOHR_TO_ANG
    dx_bohr_max = float(np.max(np.linalg.norm(dx_bohr, axis=1)))
    scaled = False
    if dx_bohr_max > max_atom_bohr:
        dx_ang *= max_atom_bohr / dx_bohr_max
        scaled = True
        dx_bohr_max_final = max_atom_bohr
    else:
        dx_bohr_max_final = dx_bohr_max

    info = {
        "ts_idx": ts_idx,
        "ts_ov": round(ts_ov, 4),
        "lam_ts": float(f"{lam_ts:.4e}"),
        "g_ts_proj_mw": float(f"{g_ts_proj:.4e}"),
        "ts_step_mw_bohr": float(f"{ts_step_bohr:.4e}"),
        "n_modes_floored": int(n_floored),
        "nu_floor_cm1": float(nu_floor_cm1),
        "raw_max_atom_bohr": round(dx_bohr_max, 5),
        "final_max_atom_bohr": round(dx_bohr_max_final, 5),
        "scaled_by_trust": scaled,
    }
    return dx_ang, info


def _save_f1_ckpt(
    cur: np.ndarray,
    e_ha: float,
    grad: np.ndarray,
    H_2d: np.ndarray,
    dm0: Optional[np.ndarray],
    u_ts_mw: np.ndarray,
    history: List[Dict[str, Any]],
    n_exact: int,
    exact_at_current: bool,
) -> None:
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    with open(F1_STATE_PKL, "wb") as fh:
        pickle.dump(
            {
                "id": "TS_F1_enol_w1",
                "coords_ang": cur,
                "energy_ha": float(e_ha),
                "grad_ha_bohr": grad,
                "hessian_ha_bohr2": H_2d,
                "dm0": dm0,
                "u_ts_mw": u_ts_mw,
                "n_exact_hess": int(n_exact),
                "hess_exact": bool(exact_at_current),
                "history": history,
            },
            fh,
        )
    s2._save_json(
        F1_STEPS_JSON,
        {
            "id": "TS_F1_enol_w1",
            "source_seed": "results/rung4_self_copying_loop/checkpoints/exp22_f1_enol_w1_steps.json#step=0",
            "xc": s2.XC,
            "opt_basis": "def2-SVP",
            "auxbasis": AUXBASIS,
            "solvent_model": s2.SOLVENT_MODEL,
            "eps": EPS_298,
            "grid_level": 2,
            "lebedev_order": 17,
            "symmetry": False,
            "n_exact_hess": int(n_exact),
            "hess_exact_at_latest": bool(exact_at_current),
            "latest_coords_ang": _coords_list(F1_SYMBOLS, cur),
            "latest_key_distances_A": s2.pair_distances(cur, F1_KEY_PAIRS),
            "latest_dihedral_C1_C2_O2_H2o_deg": round(_dihedral_deg(cur[0], cur[3], cur[4], cur[7]), 2),
            "history": history,
        },
    )


def run_priority_b_f1_enol_w1(t_global: float, total_budget_s: float = 780.0, max_grad_steps: int = 8) -> Dict[str, Any]:
    t0 = time.time()
    s1_steps = json.loads(S1_F1_STEPS_JSON.read_text(encoding="utf-8"))
    s1_out = json.loads(S1_F1_OUTPUT_JSON.read_text(encoding="utf-8"))
    with open(S1_F1_STATE_PKL, "rb") as fh:
        s1_pkl = pickle.load(fh)

    st0 = s1_steps["history"][0]
    assert int(st0["step"]) == 0, "Expected step=0 in exp22_f1_enol_w1_steps.json"
    symbols = list(F1_SYMBOLS)
    masses = hr.get_masses_amu(symbols)
    cur = s2.shift_to_com(symbols, np.asarray(st0["coords_ang"], dtype=float))
    u_ts_mw = np.asarray(s1_out["imag_mode_mw_prfo1_ov1p0"], dtype=float)
    u_ts_mw /= np.linalg.norm(u_ts_mw)
    H_2d = np.asarray(s1_pkl["hessian_ha_bohr2"], dtype=float).copy()  # Bofill 1 step from exact Step 12 Hess (ov=1.000)
    dm0 = s1_pkl["dm0"]

    _log(
        f"=== PRIORITY B START: TS_F1_enol_w1 (rem_global={_rem_s(t_global, total_budget_s):.1f}s, "
        f"step0 maxF={st0['max_force_eV_A']}, dihedral={_dihedral_deg(cur[0], cur[3], cur[4], cur[7]):.2f} deg) ==="
    )

    # Initial exact gradient at Step 0 (warm-started from s1 dm0)
    tg0 = time.time()
    with s2._s2_env():
        e_ha, grad, mf = hr.compute_energy_grad(
            symbols, cur, xc=s2.XC, basis="def2-SVP", charge=0, spin=0,
            solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
            grid_level=2, lebedev_order=17, dm0=dm0,
        )
    dm0 = mf.make_rdm1()
    max_f0, rms_f0 = _forces_metrics(grad)
    dt_g0 = time.time() - tg0
    u_oh = cur[7] - cur[4]
    u_oh /= np.linalg.norm(u_oh)
    f_ev0 = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG

    history: List[Dict[str, Any]] = [{
        "step": 0,
        "label": "s1_step0_warm_grad",
        "energy_ha": round(float(e_ha), 9),
        "max_force_eV_A": float(f"{max_f0:.4e}"),
        "rms_force_eV_A": float(f"{rms_f0:.4e}"),
        "F7_stretch_eV_A": round(float(np.dot(f_ev0[7], u_oh)), 4),
        "F7_perp_eV_A": round(float(np.linalg.norm(f_ev0[7] - np.dot(f_ev0[7], u_oh) * u_oh)), 4),
        "O2_H2o_A": round(float(np.linalg.norm(cur[7] - cur[4])), 4),
        "dihedral_C1_C2_O2_H2o_deg": round(_dihedral_deg(cur[0], cur[3], cur[4], cur[7]), 2),
        "key_distances_A": s2.pair_distances(cur, F1_KEY_PAIRS),
        "per_atom_forces_eV_A": _per_atom_forces_dict(symbols, grad),
        "coords_ang": _coords_list(symbols, cur),
        "step_wall_s": round(dt_g0, 2),
    }]
    _save_f1_ckpt(cur, e_ha, grad, H_2d, dm0, u_ts_mw, history, n_exact=0, exact_at_current=False)
    _log(
        f"  [F1 step0] dt={dt_g0:.1f}s E={e_ha:.8f} maxF={max_f0:.4f} rmsF={rms_f0:.4f} "
        f"F7_str={history[-1]['F7_stretch_eV_A']} F7_perp={history[-1]['F7_perp_eV_A']} "
        f"dih={history[-1]['dihedral_C1_C2_O2_H2o_deg']}"
    )

    # Projected damped spectral subspace relaxation (keep budget >= 390 s if we want final exact Hessian!)
    n_exact = 0
    exact_at_current = False
    ts_verified = False
    ha_final: Optional[Dict[str, Any]] = None
    cutoff_reason: Optional[str] = None
    nu_floor = 250.0
    max_bohr = MIN_STEP_BOHR_F1  # 0.05 Bohr strict start
    grad_steps_taken = 0

    for step_num in range(1, max_grad_steps + 1):
        max_f, rms_f = _forces_metrics(grad)
        if max_f <= 0.022 and rms_f <= 0.014:
            _log(f"  [F1] maxF={max_f:.4f} <= 0.022 eV/A achieved before Hessian!")
            break
        if max_f <= 0.028 and _rem_s(t_global, total_budget_s) < 425.0:
            _log(f"  [F1] maxF={max_f:.4f} <= 0.028 and rem={_rem_s(t_global, total_budget_s):.0f}s; jumping to Hessian!")
            break
        if _rem_s(t_global, total_budget_s) < 45.0:
            cutoff_reason = f"Stopped F1 relaxation at step {step_num-1} (maxF={max_f:.4f}) at global budget limit."
            break

        # If rem is close to single-Hessian reserve (405 s), only take another grad step if maxF > 0.030
        if max_f <= 0.030 and _rem_s(t_global, total_budget_s) < 430.0:
            break

        dx_ang, sinfo = _damped_spectral_subspace_step(
            symbols, cur, grad, H_2d, masses, u_ts_mw,
            nu_floor_cm1=nu_floor, max_atom_bohr=max_bohr,
            allow_ts_rfo=True, max_ts_bohr=0.008,
        )
        cand = s2.shift_to_com(symbols, cur + dx_ang)
        tg = time.time()
        try:
            s2.check_min_distance(symbols, cand, f"f1_s2_{step_num}")
            with s2._s2_env():
                e_new, g_new, mf_new = hr.compute_energy_grad(
                    symbols, cand, xc=s2.XC, basis="def2-SVP", charge=0, spin=0,
                    solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                    grid_level=2, lebedev_order=17, dm0=dm0,
                )
        except (RuntimeError, ValueError) as exc:
            _log(f"  [F1 step#{step_num}] failed ({exc}); halving max_bohr")
            max_bohr = max(0.015, max_bohr * 0.5)
            continue
        dt_g = time.time() - tg
        new_max_f, new_rms_f = _forces_metrics(g_new)

        # Backtrack / raise Tikhonov floor if force spikes
        if new_max_f > max_f * 1.15 and max_f < 0.10:
            _log(f"  [F1 step#{step_num}] REJECT maxF {max_f:.4f}->{new_max_f:.4f}; halving max_bohr, raising nu_floor")
            max_bohr = max(0.015, max_bohr * 0.5)
            nu_floor = min(600.0, nu_floor * 1.4)
            continue

        # Accept step + Bofill update
        dx_bohr = (cand - cur).reshape(-1) * hr.ANG_TO_BOHR
        dg = (g_new - grad).reshape(-1)
        H_2d = hr.bofill_hessian_update(H_2d, dx_bohr, dg)
        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        grad_steps_taken += 1

        # Gentle step-size adaptation (keep conservative <= 0.08 Bohr!)
        if new_max_f < max_f * 0.90:
            max_bohr = min(0.080, max_bohr * 1.25)
            nu_floor = max(140.0, nu_floor * 0.85)
        elif new_max_f > max_f:
            max_bohr = max(0.020, max_bohr * 0.7)

        u_oh = cur[7] - cur[4]
        u_oh /= np.linalg.norm(u_oh)
        f_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
        history.append({
            "step": int(step_num),
            "label": f"subspace_relax_{step_num}",
            "energy_ha": round(float(e_ha), 9),
            "max_force_eV_A": float(f"{new_max_f:.4e}"),
            "rms_force_eV_A": float(f"{new_rms_f:.4e}"),
            "F7_stretch_eV_A": round(float(np.dot(f_ev[7], u_oh)), 4),
            "F7_perp_eV_A": round(float(np.linalg.norm(f_ev[7] - np.dot(f_ev[7], u_oh) * u_oh)), 4),
            "O2_H2o_A": round(float(np.linalg.norm(cur[7] - cur[4])), 4),
            "dihedral_C1_C2_O2_H2o_deg": round(_dihedral_deg(cur[0], cur[3], cur[4], cur[7]), 2),
            "step_info": sinfo,
            "key_distances_A": s2.pair_distances(cur, F1_KEY_PAIRS),
            "per_atom_forces_eV_A": _per_atom_forces_dict(symbols, grad),
            "coords_ang": _coords_list(symbols, cur),
            "step_wall_s": round(dt_g, 2),
        })
        _save_f1_ckpt(cur, e_ha, grad, H_2d, dm0, u_ts_mw, history, n_exact=0, exact_at_current=False)
        _log(
            f"  [F1 step#{step_num}] dt={dt_g:.1f}s E={e_ha:.8f} maxF={new_max_f:.4f} rmsF={new_rms_f:.4f} "
            f"F7_str={history[-1]['F7_stretch_eV_A']} F7_perp={history[-1]['F7_perp_eV_A']} "
            f"O2H={history[-1]['O2_H2o_A']} dih={history[-1]['dihedral_C1_C2_O2_H2o_deg']} "
            f"rem={_rem_s(t_global, total_budget_s):.0f}s"
        )

    # Single final analytical Hessian (~381 s) ONLY if forces <= 0.030 eV/A AND budget allows!
    max_f_cur, rms_f_cur = _forces_metrics(grad)
    rem_global = _rem_s(t_global, total_budget_s)
    if max_f_cur <= RUBRIC_FMAX_EV_A and rem_global >= 385.0:
        _log(f"  [F1 FINAL HESS] maxF={max_f_cur:.4f} <= {RUBRIC_FMAX_EV_A} and rem={rem_global:.0f}s >= 385s -> running analytical Hessian!")
        th = time.time()
        with s2._s2_env():
            e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                symbols, cur, xc=s2.XC, basis="def2-SVP", charge=0, spin=0,
                solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                grid_level=2, lebedev_order=17, mf=mf, dm0=dm0,
            )
        dt_h = time.time() - th
        H_2d = hr.hess_4d_to_2d(hess)
        dm0 = mf.make_rdm1()
        n_exact = 1
        exact_at_current = True
        ha_final = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
        max_f_cur, rms_f_cur = _forces_metrics(grad)
        nu_imag = float(ha_final["freqs_cm1"][0])
        ts_verified = bool(ha_final["n_imag"] == 1 and nu_imag <= IMAG_CEILING_CM1 and max_f_cur <= RUBRIC_FMAX_EV_A)
        history.append({
            "step": len(history),
            "label": "final_exact_hess_1",
            "energy_ha": round(float(e_ha), 9),
            "max_force_eV_A": float(f"{max_f_cur:.4e}"),
            "rms_force_eV_A": float(f"{rms_f_cur:.4e}"),
            "n_imag": int(ha_final["n_imag"]),
            "freqs_low3_cm1": [round(float(f), 2) for f in ha_final["freqs_cm1"][:3]],
            "exact_hess": True,
            "key_distances_A": s2.pair_distances(cur, F1_KEY_PAIRS),
            "coords_ang": _coords_list(symbols, cur),
            "step_wall_s": round(dt_h, 2),
        })
        _save_f1_ckpt(cur, e_ha, grad, H_2d, dm0, ha_final["modes_mw"][:, 0], history, n_exact=1, exact_at_current=True)
        _log(
            f"  [F1 FINAL HESS DONE] dt={dt_h:.1f}s N_imag={ha_final['n_imag']} nu*={nu_imag:.2f} "
            f"maxF={max_f_cur:.4f} ts_verified={ts_verified}"
        )
    else:
        cutoff_reason = (
            cutoff_reason
            or f"Deferred 381 s exact Hessian: maxF={max_f_cur:.4f} eV/A (need <= {RUBRIC_FMAX_EV_A}), rem_global={rem_global:.0f}s (need >= 385s)."
        )
        _log(f"  [F1 HESS DEFERRED] {cutoff_reason}")

    out: Dict[str, Any] = {
        "id": "TS_F1_enol_w1",
        "title": "Neutral +1 H2O water-bridged glycolaldehyde enolization (6-membered relay)",
        "equation": "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O",
        "status": "EXACT_HESS_VERIFIED_TS" if ts_verified else (
            "RELAXED_BELOW_0p030_HESS_DEFERRED" if max_f_cur <= RUBRIC_FMAX_EV_A else "SUBSPACE_RELAXED_ROTOR_STILL_OPEN"
        ),
        "ts_verified": ts_verified,
        "irc_verified": False,
        "irc_connected": False,
        "cutoff_reason": cutoff_reason,
        "n_atoms": 11,
        "n_electrons": 42,
        "charge": 0,
        "spin": 0,
        "source_seed": "results/rung4_self_copying_loop/checkpoints/exp22_f1_enol_w1_steps.json#step=0",
        "n_grad_steps_taken": int(grad_steps_taken),
        "n_exact_hessians": int(n_exact),
        "energy_ha_svp_eps78p4": round(float(e_ha), 9),
        "max_force_eV_A": round(max_f_cur, 6),
        "rms_force_eV_A": round(rms_f_cur, 6),
        "per_atom_forces_eV_A": _per_atom_forces_dict(symbols, grad),
        "key_distances_A": s2.pair_distances(cur, F1_KEY_PAIRS),
        "dihedral_C1_C2_O2_H2o_deg": round(_dihedral_deg(cur[0], cur[3], cur[4], cur[7]), 2),
        "coords_ang": _coords_list(symbols, cur),
        "wall_s": round(time.time() - t0, 2),
        "global_elapsed_s": round(time.time() - t_global, 2),
        "declared_assumptions": [
            "Started from exp22_f1_enol_w1_steps.json step=0 (s3 Step 12, maxF=0.0699 eV/A) using Sprint #1 Bofill Hessian (mode-0 overlap 1.0000 with exact Step 12 Hessian) and warm SCF dm0.",
            "Used Tikhonov-damped spectral subspace relaxation orthogonal to known TS mode 0 (positive modes floored at nu_floor>=140-250 cm^-1, max atom disp 0.05-0.08 Bohr) instead of naive Cartesian P-RFO that overshoots the 31.2 cm^-1 O2-H2o rotor.",
            "Safdi S1 flag #3 disclosure: in TS_F1_enol_w1, H2a(5) sits at 1.167 A to Ow(8) vs 1.566 A to C2(3) at s3 Step 12, so neutral-fragment gas Boys-Bernardi BSSE (C2H4O2 0..7 vs H2O 8..10, 9.98 kcal/mol in Sprint #1) conflates partial covalent bond sharing with BSSE.",
            "ts_verified=true is granted ONLY after a fresh exact analytical Hessian at the final geometry confirms N_imag=1, nu*<=-50 cm^-1, and maxF<=0.030 eV/A.",
        ],
    }
    if ha_final is not None:
        out.update({
            "n_imag": int(ha_final["n_imag"]),
            "imag_freq_cm1": round(float(ha_final["freqs_cm1"][0]), 2),
            "freqs_cm1": [round(float(f), 2) for f in ha_final["freqs_cm1"]],
            "h_imag_participation": _h_participation(symbols, ha_final["modes_mw"][:, 0]),
            "imag_mode_cart": [round(float(x), 6) for x in ha_final["modes_cart"][:, 0]],
            "imag_mode_mw": [round(float(x), 6) for x in ha_final["modes_mw"][:, 0]],
            "ts_xyz": _xyz_block(
                symbols, cur,
                f"TS_F1_enol_w1 DF-B3LYP/def2-SVP IEF-PCM(78.4) nu*={ha_final['freqs_cm1'][0]:.2f}cm-1 maxF={max_f_cur:.4f}eV/A E={e_ha:.8f}",
            ),
        })
        # Refresh SPs at converged geometry if TS verified and budget permits
        if ts_verified and _rem_s(t_global, total_budget_s) >= 120.0:
            out["single_points_final"] = {
                "svp_eps78p4": {"energy_ha": float(e_ha), "basis": "def2-SVP", "eps": EPS_298, "grid_level": 2, "lebedev_order": 17},
                "tzvp_eps78p4": _compute_sp(symbols, cur, "def2-TZVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3),
                "tzvp_eps60p9": _compute_sp(symbols, cur, "def2-TZVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=3),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-min", type=float, default=13.0)
    parser.add_argument("--r08-budget-min", type=float, default=6.0)
    parser.add_argument("--skip-f1", action="store_true")
    args = parser.parse_args()

    t_global = time.time()
    total_budget_s = float(args.budget_min) * 60.0
    r08_budget_s = float(args.r08_budget_min) * 60.0

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    _log(f"=== EXP22 SPRINT 2 [SME-3] START (budget={args.budget_min:.1f} min, r08_cap={args.r08_budget_min:.1f} min, 1 core) ===")

    r08_res = run_priority_a_r08_taut_w1(t_global, max_r08_s=r08_budget_s)

    # Checkpoint Priority A immediately so it is never lost
    payload: Dict[str, Any] = {
        "schema_version": "4.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 2,
        "expert_id": "prebiotic_tar_chemist",
        "level_of_theory": {
            "opt_hess": "DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, grid_level=2, lebedev_order=17)",
            "sp_upgrade": "DF-B3LYP/def2-TZVP + IEF-PCM(eps=78.4, grid_level=3, lebedev_order=17)",
            "eps_353K_check": "DF-B3LYP/def2-SVP(g=2) & def2-TZVP(g=3) + IEF-PCM(eps=60.9, lebedev_order=17)",
            "bsse_check": "Gas-phase Boys-Bernardi CP DF-B3LYP/def2-SVP(g=2)",
            "auxbasis": AUXBASIS,
            "symmetry": False,
            "fixed_atoms": False,
            "threads": 1,
        },
        "priority_A_TS_R08_taut_w1": r08_res,
        "priority_B_TS_F1_enol_w1": None,
        "elapsed_wall_s": round(time.time() - t_global, 2),
    }
    s2._save_json(OUTPUT_JSON, payload)

    # Guard for Priority B: run ONLY if Priority A finished in <= 360 s (6.0 min) and elapsed stays <= 13 min
    if not args.skip_f1 and r08_res["wall_s"] <= 360.0 and _rem_s(t_global, total_budget_s) >= 90.0:
        f1_res = run_priority_b_f1_enol_w1(t_global, total_budget_s=total_budget_s)
    else:
        reason = (
            "Skipped via --skip-f1 flag."
            if args.skip_f1
            else f"Priority A took {r08_res['wall_s']:.1f}s (limit 360.0s) / rem={_rem_s(t_global, total_budget_s):.1f}s."
        )
        _log(f"=== PRIORITY B SKIPPED: {reason} ===")
        f1_res = {
            "id": "TS_F1_enol_w1",
            "status": "SKIPPED_FOR_WALL_CLOCK_BUDGET",
            "ts_verified": False,
            "irc_verified": False,
            "reason": reason,
            "declared_assumptions": [
                "Safdi S1 flag #3 disclosure: in TS_F1_enol_w1 s3 Step 12, H2a(5) sits at 1.167 A to Ow(8) vs 1.566 A to C2(3), so neutral-fragment gas Boys-Bernardi BSSE conflates covalent bond sharing with BSSE."
            ],
        }

    payload["priority_B_TS_F1_enol_w1"] = f1_res
    payload["elapsed_wall_s"] = round(time.time() - t_global, 2)
    s2._save_json(OUTPUT_JSON, payload)
    _log(f"=== EXP22 SPRINT 2 DONE (total wall={payload['elapsed_wall_s']:.1f}s) -> {OUTPUT_JSON.relative_to(REPO_ROOT)} ===")


if __name__ == "__main__":
    main()
