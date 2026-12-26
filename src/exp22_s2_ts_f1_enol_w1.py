#!/usr/bin/env python3
"""
Rung 4 (exp22_rung4_self_copying_loop_marathon) — Sprint #2 [SME-2B] Water Kinetics Physicist
Target: TS_F1_enol_w1 (HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O, 11 atoms, q=0, spin=0)

Fix diagnosed by [SME-2]:
  - Step-12 exact DF-B3LYP/def2-SVP IEF-PCM(eps=78.4, g=2, l=17) Hessian already sits on the
    proton-relay saddle crest (N_imag=1, nu*=-1227.18 cm^-1, H5=0.0051, H9=0.0056 eV/A,
    |g_mw·v0|=1.2e-5). Residual force comes from the soft spectator C0-C3-O4-H7 OH torsion
    (mode 1 = +31.24 cm^-1, O4=0.070, H7=0.062 eV/A), where linear Cartesian P-RFO stalled.

Checkpointed pure-JSON CLI stages (strictly 1 CPU core, ~590 s shell cap safe):
  --stage torsion_scan   : 360° rigid scan (30° steps + ±20°/10° local refine) of C0-C3-O4-H7
                           (O4-H7 fixed ~0.971 A, relay crest untouched) + energy/grad at min.
  --stage prfo           : Rotate H7 block of exact Hessian by R(dtheta) (or resume refreshed
                           exact Hessian) & run Baker P-RFO steps to maxF <= 0.015 eV/A.
                           Also supports --curv-preopt if H7 torsion/O4 requires gentle align.
  --stage hess           : Exact DF-B3LYP/def2-SVP IEF-PCM(eps=78.4, g=2, l=17) Hessian check
                           (N_imag==1, nu* < -50 cm^-1). Saves imag_mode_cart & imag_mode_mw
                           to checkpoints/exp22_s2_ts_f1_enol_w1_ts.json.
  --stage irc_plus       : Bidirectional MW-SD + trust-capped BFGS (fmax=0.008 eV/A) + exact Hess.
  --stage irc_minus      : Bidirectional MW-SD + trust-capped BFGS (fmax=0.008 eV/A) + exact Hess.
  --stage sp_kinetics    : DF-B3LYP/def2-TZVP (g=3, l=17) SPs at eps=78.4 & eps=60.9 on RC, TS, PC
                           and matched monomers (H2O, glycolaldehyde, Z-enediol); Eyring/qRRHO +
                           Eckart/Wigner (quantum_core.choose_primary_tunneling), t_half at
                           298.15 K & 353.15 K, BSSE audit, native pyscf_thermo, and H/D KIE.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import lib

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.quantum_core as qc  # noqa: E402
import src.rung3_hill_referee as hr  # noqa: E402
import src.rung4_s4_ts_r08w1_and_f1 as s4  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
S4_CKPT_DIR = CKPT_DIR / "s4_water_kinetics"
OUTPUT_JSON = RESULTS_DIR / "exp22_s2_ts_f1_enol_w1.json"

INIT_HESS_CKPT = S4_CKPT_DIR / "s4_TS_F1_enol_w1_ts_only_init_hess.json"
SCAN_CKPT = CKPT_DIR / "exp22_s2_ts_f1_enol_w1_torsion_scan.json"
PRFO_CKPT = CKPT_DIR / "exp22_s2_ts_f1_enol_w1_prfo.json"
TS_CKPT = CKPT_DIR / "exp22_s2_ts_f1_enol_w1_ts.json"
IRC_PLUS_CKPT = CKPT_DIR / "exp22_s2_ts_f1_enol_w1_irc_plus.json"
IRC_MINUS_CKPT = CKPT_DIR / "exp22_s2_ts_f1_enol_w1_irc_minus.json"
RUN_LOG = CKPT_DIR / "exp22_s2_ts_f1_enol_w1.log"

MON_GA_SHARD_C = CKPT_DIR / "s4_shard_c_glycolaldehyde.json"
MON_ZE_SHARD_C = CKPT_DIR / "s4_shard_c_Z_enediol.json"
MON_H2O_S4 = S4_CKPT_DIR / "mon_H2O.json"

# Atom ordering in TS_F1_enol_w1 (11 atoms, q=0, spin=0):
# 0:C0(=O1), 1:O1, 2:H2(aldehyde), 3:C3(alpha), 4:O4(OH), 5:H5(relay C3->O8),
# 6:H6(alpha spectator), 7:H7(OH spectator), 8:O8(water), 9:H9(relay O8->O1), 10:H10(water spectator)
F1_SYMS = ["C", "O", "H", "C", "O", "H", "H", "H", "O", "H", "H"]
F1_CHARGE = 0
F1_SPIN = 0
F1_PAIRS = [
    ("C3-H5", 3, 5),
    ("H5-O8", 5, 8),
    ("O8-H9", 8, 9),
    ("H9-O1", 9, 1),
    ("C0-O1", 0, 1),
    ("C0-C3", 0, 3),
    ("C3-O4", 3, 4),
    ("O4-H7", 4, 7),
    ("H7-O1", 7, 1),
    ("H7-O8", 7, 8),
    ("H10-O4", 10, 4),
]

XC = qc.DEFAULT_XC
OPT_BASIS = qc.OPT_BASIS_NEUTRAL      # def2-SVP
SP_BASIS = qc.SP_BASIS_NEUTRAL        # def2-TZVP
AUXBASIS = qc.DF_AUXBASIS             # def2-universal-jkfit
SOLVENT_MODEL = qc.DEFAULT_SOLVENT_MODEL  # IEF-PCM
EPS_298 = qc.EPS_WATER_298K           # 78.4
EPS_353 = qc.water_dielectric_ref(353.15)  # 60.9
BULK_WATER_M = qc.BULK_WATER_M        # 55.5
OPT_GRID = 2
SP_GRID = 3
LEB_ORDER = 17
CONV_TOL_OPT = 1e-8
CONV_TOL_FINAL = 1e-9
TS_ACCEPT_FMAX = 0.015
EP_TARGET_FMAX = 0.008
IMAG_CEILING_CM1 = -50.0


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(RUN_LOG, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


def _dihedral_deg(coords: np.ndarray, i: int, j: int, k: int, l: int) -> float:
    b0 = -(coords[j] - coords[i])
    b1 = coords[k] - coords[j]
    b2 = coords[l] - coords[k]
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def _rodrigues_matrix(axis: np.ndarray, deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    K = np.array([
        [0.0, -u[2], u[1]],
        [u[2], 0.0, -u[0]],
        [-u[1], u[0], 0.0],
    ], dtype=float)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _rotate_h7(coords: np.ndarray, delta_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Rigidly rotate H7 (idx 7) around C3->O4 (idx 3 -> idx 4), keeping O4-H7 length fixed."""
    out = np.asarray(coords, dtype=float).copy()
    axis = out[4] - out[3]
    R = _rodrigues_matrix(axis, delta_deg)
    out[7] = out[4] + R @ (out[7] - out[4])
    return out, R


def _rotate_hessian_atom_block(H_2d: np.ndarray, atom_idx: int, R: np.ndarray) -> np.ndarray:
    """Apply local orthogonal rotation R to atom_idx's Hessian blocks so O4-H7 stretch/bend remain aligned."""
    H = np.asarray(H_2d, dtype=float).copy()
    s = slice(3 * atom_idx, 3 * atom_idx + 3)
    # Transform off-diagonal coupling blocks conservatively (damp cross-atom couplings to 0 for large rotation)
    # and rotate the diagonal 3x3 block exactly by R @ H_ii @ R.T.
    H[s, s] = R @ H[s, s] @ R.T
    # Preserve bonded O4-H7 coupling along rotated O4->H7 frame by rotating the H7 index only
    for j in range(H.shape[0] // 3):
        if j == atom_idx:
            continue
        sj = slice(3 * j, 3 * j + 3)
        if j == 4:
            # Bonded partner O4 stays stationary; H7 vector rotates by R
            H[s, sj] = R @ H[s, sj]
            H[sj, s] = H[s, sj].T
        else:
            # Long-range non-bonded couplings change nonlinearly across large dihedral jumps -> attenuate
            H[s, sj] = 0.0
            H[sj, s] = 0.0
    return 0.5 * (H + H.T)


def _min_nonbond_dist_for_atom(coords: np.ndarray, atom_idx: int, skip: Sequence[int]) -> float:
    skip_set = set(skip) | {atom_idx}
    return min(float(np.linalg.norm(coords[atom_idx] - coords[j])) for j in range(len(coords)) if j not in skip_set)


def _sp_svp(coords_ang: np.ndarray, dm0: Optional[np.ndarray] = None, conv_tol: float = CONV_TOL_OPT) -> Tuple[float, Any]:
    c = coords_ang - qc.center_of_mass_ang(F1_SYMS, coords_ang)
    mf = qc.build_df_solvent_mf(
        F1_SYMS, c, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
        solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=conv_tol,
        grid_level=OPT_GRID, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS, dm0=dm0,
    )
    if not mf.converged:
        raise RuntimeError("DF-B3LYP/def2-SVP IEF-PCM SP failed to converge")
    return float(mf.e_tot), mf


# ---------------------------------------------------------------------------
# Stage 1: Rigid 360-deg Torsion Scan of C0-C3-O4-H7 (O4-H7 fixed, crest untouched)
# ---------------------------------------------------------------------------
def stage_torsion_scan(step_deg: float = 30.0) -> Dict[str, Any]:
    t0 = time.time()
    init_d = json.load(open(INIT_HESS_CKPT, "r", encoding="utf-8"))
    c0 = np.asarray(init_d["coords_ang"], dtype=float)
    c0 = c0 - qc.center_of_mass_ang(F1_SYMS, c0)
    e0 = float(init_d["energy_ha"])
    g0 = np.asarray(init_d["grad_ha_bohr"], dtype=float)
    maxf0, rmsf0 = s4._forces_metrics(g0)
    dih0 = _dihedral_deg(c0, 0, 3, 4, 7)
    r_o4h7 = float(np.linalg.norm(c0[7] - c0[4]))
    _log(
        f"[SCAN START] C0-C3-O4-H7={dih0:.2f} deg, O4-H7={r_o4h7:.4f} A, "
        f"E0={e0:.7f} Ha, maxF0={maxf0:.4f} eV/A, step={step_deg:.1f} deg"
    )

    # Seed dm0 at rot=0
    e_check, mf0 = _sp_svp(c0, dm0=None, conv_tol=CONV_TOL_FINAL)
    dm_ref = mf0.make_rdm1()
    _log(f"  rot=  0.0 dih={dih0:7.2f} E={e_check:.7f} (dE_init={(e_check-e0)*hr.HA_TO_KCAL_MOL:+.4f} kcal/mol)")

    coarse_angles = np.arange(0.0, 360.0, float(step_deg))
    points: List[Dict[str, Any]] = []
    dm_cur = dm_ref
    for rot in coarse_angles:
        rot_f = float(rot)
        c_rot, _ = _rotate_h7(c0, rot_f)
        c_rot = c_rot - qc.center_of_mass_ang(F1_SYMS, c_rot)
        dih = _dihedral_deg(c_rot, 0, 3, 4, 7)
        min_d = _min_nonbond_dist_for_atom(c_rot, 7, skip=(4,))
        if rot_f == 0.0:
            e_val = e_check
        else:
            e_val, mf_i = _sp_svp(c_rot, dm0=dm_cur, conv_tol=CONV_TOL_OPT)
            dm_cur = mf_i.make_rdm1()
        dE = (e_val - e_check) * hr.HA_TO_KCAL_MOL
        pt = {
            "grid": "coarse",
            "delta_rot_deg": round(rot_f, 2),
            "dihedral_C0_C3_O4_H7_deg": round(dih, 2),
            "energy_ha": float(e_val),
            "rel_kcal_mol": round(dE, 4),
            "O4_H7_A": round(float(np.linalg.norm(c_rot[7] - c_rot[4])), 5),
            "H7_O1_A": round(float(np.linalg.norm(c_rot[7] - c_rot[1])), 4),
            "H7_O8_A": round(float(np.linalg.norm(c_rot[7] - c_rot[8])), 4),
            "H7_H10_A": round(float(np.linalg.norm(c_rot[7] - c_rot[10])), 4),
            "H7_H5_A": round(float(np.linalg.norm(c_rot[7] - c_rot[5])), 4),
            "min_nonbond_H7_A": round(min_d, 4),
        }
        points.append(pt)
        _log(
            f"  [coarse] rot={rot_f:5.1f} dih={dih:7.2f} E={e_val:.7f} dE={dE:+7.3f} kcal "
            f"H7-O1={pt['H7_O1_A']:.3f} H7-O8={pt['H7_O8_A']:.3f} H7-H10={pt['H7_H10_A']:.3f} min={min_d:.3f}"
        )

    best_coarse = min(points, key=lambda p: p["energy_ha"])
    center = best_coarse["delta_rot_deg"]
    _log(f"[SCAN COARSE MIN] rot={center:.1f} dih={best_coarse['dihedral_C0_C3_O4_H7_deg']:.2f} dE={best_coarse['rel_kcal_mol']:+.3f} kcal/mol")

    # Fine refinement ±20 deg in 10 deg increments around coarse min
    fine_offsets = [-20.0, -10.0, 10.0, 20.0]
    tested_rots = {round(p["delta_rot_deg"] % 360.0, 2) for p in points}
    for off in fine_offsets:
        rot_f = (center + off) % 360.0
        if round(rot_f, 2) in tested_rots:
            continue
        tested_rots.add(round(rot_f, 2))
        c_rot, _ = _rotate_h7(c0, rot_f)
        c_rot = c_rot - qc.center_of_mass_ang(F1_SYMS, c_rot)
        dih = _dihedral_deg(c_rot, 0, 3, 4, 7)
        min_d = _min_nonbond_dist_for_atom(c_rot, 7, skip=(4,))
        e_val, mf_i = _sp_svp(c_rot, dm0=dm_ref, conv_tol=CONV_TOL_FINAL)
        dE = (e_val - e_check) * hr.HA_TO_KCAL_MOL
        pt = {
            "grid": "fine",
            "delta_rot_deg": round(rot_f, 2),
            "dihedral_C0_C3_O4_H7_deg": round(dih, 2),
            "energy_ha": float(e_val),
            "rel_kcal_mol": round(dE, 4),
            "O4_H7_A": round(float(np.linalg.norm(c_rot[7] - c_rot[4])), 5),
            "H7_O1_A": round(float(np.linalg.norm(c_rot[7] - c_rot[1])), 4),
            "H7_O8_A": round(float(np.linalg.norm(c_rot[7] - c_rot[8])), 4),
            "H7_H10_A": round(float(np.linalg.norm(c_rot[7] - c_rot[10])), 4),
            "H7_H5_A": round(float(np.linalg.norm(c_rot[7] - c_rot[5])), 4),
            "min_nonbond_H7_A": round(min_d, 4),
        }
        points.append(pt)
        _log(
            f"  [fine]   rot={rot_f:5.1f} dih={dih:7.2f} E={e_val:.7f} dE={dE:+7.3f} kcal "
            f"H7-O1={pt['H7_O1_A']:.3f} H7-O8={pt['H7_O8_A']:.3f} H7-H10={pt['H7_H10_A']:.3f} min={min_d:.3f}"
        )

    best_pt = min(points, key=lambda p: p["energy_ha"])
    best_rot = float(best_pt["delta_rot_deg"])
    c_best, _ = _rotate_h7(c0, best_rot)
    c_best = c_best - qc.center_of_mass_ang(F1_SYMS, c_best)

    # Analytical energy + gradient at best rigid torsion angle
    with s4.qc_env():
        e_best, g_best, mf_best = hr.compute_energy_grad(
            F1_SYMS, c_best, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm_ref,
        )
    maxf_b, rmsf_b = s4._forces_metrics(g_best)
    f_ev_b = -g_best * hr.HA_PER_BOHR_TO_EV_PER_ANG
    atom_f = {f"{i}:{F1_SYMS[i]}": round(float(np.linalg.norm(f_ev_b[i])), 5) for i in range(len(F1_SYMS))}
    _log(
        f"[SCAN BEST] rot={best_rot:.1f} dih={best_pt['dihedral_C0_C3_O4_H7_deg']:.2f} "
        f"E={e_best:.7f} (dE={best_pt['rel_kcal_mol']:+.3f} kcal vs step-12) "
        f"maxF={maxf_b:.4f} rmsF={rmsf_b:.4f} O4={atom_f['4:O']:.4f} H7={atom_f['7:H']:.4f} "
        f"H5={atom_f['5:H']:.4f} H9={atom_f['9:H']:.4f} wall={time.time()-t0:.1f}s"
    )

    out = {
        "rid": "TS_F1_enol_w1",
        "method": f"DF-{XC}/{OPT_BASIS} ({AUXBASIS}) {SOLVENT_MODEL}(eps={EPS_298}, g={OPT_GRID}, l={LEB_ORDER})",
        "init_dihedral_C0_C3_O4_H7_deg": round(dih0, 3),
        "init_energy_ha": e_check,
        "init_max_force_eV_A": round(maxf0, 5),
        "O4_H7_fixed_A": round(r_o4h7, 5),
        "scan_points": sorted(points, key=lambda p: p["dihedral_C0_C3_O4_H7_deg"]),
        "best": {
            **best_pt,
            "energy_ha_tight": float(e_best),
            "max_force_eV_A": round(maxf_b, 5),
            "rms_force_eV_A": round(rmsf_b, 5),
            "atom_forces_eV_A": atom_f,
            "coords_ang": [[round(float(x), 7) for x in r] for r in c_best],
            "grad_ha_bohr": [[round(float(x), 10) for x in r] for r in g_best],
            "key_distances_A": s4._pair_distances(c_best, F1_PAIRS),
        },
        "wall_s": round(time.time() - t0, 2),
    }
    s4._save_json(SCAN_CKPT, out)
    return out


# ---------------------------------------------------------------------------
# Stage 2: Baker P-RFO polish starting from torsion-scan minimum
# ---------------------------------------------------------------------------
def stage_prfo(max_steps: int = 8, max_step_A: float = 0.045, budget_s: float = 480.0, from_ts_ckpt: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    masses = qc.get_atomic_masses_amu(F1_SYMS)
    init_d = json.load(open(INIT_HESS_CKPT, "r", encoding="utf-8"))
    if from_ts_ckpt and TS_CKPT.exists():
        td = json.load(open(TS_CKPT, "r", encoding="utf-8"))
        cur = np.asarray(td["coords_ang"], dtype=float)
        H_2d = s4._sym_hess_2d(np.asarray(td["hessian_ha_bohr2"], dtype=float), len(F1_SYMS))
        rot_applied = 0.0
        _log(f"[PRFO] starting from refreshed exact Hessian TS_CKPT (maxF={td['max_force_eV_A']:.4f}, N_imag={td['n_imag']})")
        with s4.qc_env():
            e_ha, grad, mf = hr.compute_energy_grad(
                F1_SYMS, cur, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
            )
    else:
        scan_d = json.load(open(SCAN_CKPT, "r", encoding="utf-8"))
        cur = np.asarray(scan_d["best"]["coords_ang"], dtype=float)
        cur = cur - qc.center_of_mass_ang(F1_SYMS, cur)
        e_ha = float(scan_d["best"]["energy_ha_tight"])
        grad = np.asarray(scan_d["best"]["grad_ha_bohr"], dtype=float)
        rot_applied = float(scan_d["best"]["delta_rot_deg"])
        H0 = s4._sym_hess_2d(np.asarray(init_d["hessian_ha_bohr2"], dtype=float), len(F1_SYMS))
        _, R = _rotate_h7(np.asarray(init_d["coords_ang"], dtype=float), rot_applied)
        H_2d = _rotate_hessian_atom_block(H0, 7, R) if abs(rot_applied % 360.0) > 1e-3 else H0
        mf = qc.build_df_solvent_mf(
            F1_SYMS, cur, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS,
        )
        _log(f"[PRFO] starting from scan min rot={rot_applied:.1f} deg, dih={_dihedral_deg(cur, 0, 3, 4, 7):.2f} deg")

    dm0 = mf.make_rdm1()
    ha_init = hr.harmonic_analysis(F1_SYMS, cur, H_2d, masses_amu=masses)
    # Track exact relay imaginary mode from init_hess (orthogonal frame matches relay atoms!)
    ha_ref = hr.harmonic_analysis(
        F1_SYMS, np.asarray(init_d["coords_ang"], dtype=float),
        s4._sym_hess_2d(np.asarray(init_d["hessian_ha_bohr2"], dtype=float), len(F1_SYMS)),
        masses_amu=masses,
    )
    prev_mode = s4._norm_vec(ha_ref["modes_mw"][:, 0])
    max_f, rms_f = s4._forces_metrics(grad)
    trust_A = float(max_step_A)
    hist = [{
        "step": 0,
        "energy_ha": round(e_ha, 8),
        "max_force_eV_A": round(max_f, 5),
        "rms_force_eV_A": round(rms_f, 5),
        "dihedral_C0_C3_O4_H7_deg": round(_dihedral_deg(cur, 0, 3, 4, 7), 2),
        "n_neg_model": int(ha_init["n_imag"]),
        "nu0_model_cm1": round(float(ha_init["freqs_cm1"][0]), 2),
        "key_distances_A": s4._pair_distances(cur, F1_PAIRS),
    }]
    _log(
        f"  [prfo#0] E={e_ha:.7f} maxF={max_f:.4f} rmsF={rms_f:.4f} "
        f"dih={hist[0]['dihedral_C0_C3_O4_H7_deg']:.2f} model_neg={ha_init['n_imag']} "
        f"nu0={ha_init['freqs_cm1'][0]:.1f} d={hist[0]['key_distances_A']}"
    )

    best = (max_f, rms_f, cur.copy(), e_ha, grad.copy(), H_2d.copy(), 0)
    with s4.qc_env():
        for step in range(1, max_steps + 1):
            if budget_s - (time.time() - t0) < 40.0:
                _log(f"[PRFO] stopping at step {step-1} (time budget)")
                break
            dx_ang, chosen_mode, _idx, overlap, n_neg = hr.prfo_step(
                F1_SYMS, cur, grad, H_2d, masses, prev_mode_mw=prev_mode, max_step_A=trust_A
            )
            # Curvilinear safety: preserve O4-H7 length if H7 step is primarily tangential rotation
            disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
            if disp < 1e-6:
                break
            cand = cur + dx_ang
            # Re-project O4-H7 bond length? Only if H7 rotated noticeably so linear chord stretched O4-H7 by >0.015 A
            r_old = float(np.linalg.norm(cur[7] - cur[4]))
            r_new = float(np.linalg.norm(cand[7] - cand[4]))
            if abs(r_new - r_old) > 0.015 and 0.94 <= r_old <= 1.00:
                v_oh = cand[7] - cand[4]
                cand[7] = cand[4] + v_oh * (r_old / np.linalg.norm(v_oh))
            cand = cand - qc.center_of_mass_ang(F1_SYMS, cand)

            try:
                s4._check_min_dist(F1_SYMS, cand, f"f1_prfo_{step}")
                e_new, g_new, mf_new = hr.compute_energy_grad(
                    F1_SYMS, cand, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                    grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
                )
            except (RuntimeError, ValueError) as exc:
                _log(f"  [prfo#{step}] fail ({exc}); halving trust")
                trust_A = max(0.010, trust_A * 0.5)
                continue

            new_max_f, new_rms_f = s4._forces_metrics(g_new)
            if (abs(e_new - e_ha) > 0.02 or new_max_f > max(max_f * 2.5, 0.30)) and trust_A > 0.015:
                _log(f"  [prfo#{step}] reject dE={e_new-e_ha:+.5f} maxF={new_max_f:.4f}; halving trust")
                trust_A = max(0.010, trust_A * 0.5)
                continue

            dx_bohr = (cand - cur).reshape(-1) * hr.ANG_TO_BOHR
            dg = (g_new - grad).reshape(-1)
            H_new = 0.5 * (hr.bofill_hessian_update(H_2d, dx_bohr, dg) + hr.bofill_hessian_update(H_2d, dx_bohr, dg).T)
            cur, e_ha, grad, H_2d, mf = cand, e_new, g_new, H_new, mf_new
            dm0 = mf.make_rdm1()
            prev_mode = s4._norm_vec(chosen_mode)
            max_f, rms_f = new_max_f, new_rms_f
            f_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
            top_at = max(range(len(F1_SYMS)), key=lambda i: float(np.linalg.norm(f_ev[i])))
            rec = {
                "step": step,
                "energy_ha": round(e_ha, 8),
                "max_force_eV_A": round(max_f, 5),
                "rms_force_eV_A": round(rms_f, 5),
                "top_force_atom": f"{top_at}:{F1_SYMS[top_at]}",
                "dihedral_C0_C3_O4_H7_deg": round(_dihedral_deg(cur, 0, 3, 4, 7), 2),
                "n_neg_bofill": int(n_neg),
                "overlap": round(float(overlap), 4),
                "trust_A": round(trust_A, 4),
                "key_distances_A": s4._pair_distances(cur, F1_PAIRS),
            }
            hist.append(rec)
            _log(
                f"  [prfo#{step}] E={e_ha:.7f} maxF={max_f:.4f} ({rec['top_force_atom']}) rmsF={rms_f:.4f} "
                f"dih={rec['dihedral_C0_C3_O4_H7_deg']:.2f} ov={overlap:.3f} neg={n_neg} tr={trust_A:.3f} "
                f"C3-H5={rec['key_distances_A']['C3-H5']:.3f} H5-O8={rec['key_distances_A']['H5-O8']:.3f} "
                f"O4-H7={rec['key_distances_A']['O4-H7']:.3f}"
            )
            if max_f < best[0]:
                best = (max_f, rms_f, cur.copy(), e_ha, grad.copy(), H_2d.copy(), step)
            if max_f <= TS_ACCEPT_FMAX and rms_f <= 0.010:
                _log(f"[PRFO] CONVERGED at step {step}: maxF={max_f:.5f} <= {TS_ACCEPT_FMAX} eV/A!")
                break
            if max_f < hist[-2]["max_force_eV_A"]:
                trust_A = min(max_step_A, trust_A * 1.15)
            else:
                trust_A = max(0.010, trust_A * 0.6)

    # Restore best visited point if final bounced up
    if max_f > best[0] * 1.02:
        _log(f"[PRFO] restoring best step #{best[6]} (maxF={best[0]:.5f} vs {max_f:.5f})")
        max_f, rms_f, cur, e_ha, grad, H_2d, best_step = best
    else:
        best_step = hist[-1]["step"]

    f_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
    atom_f = {f"{i}:{F1_SYMS[i]}": round(float(np.linalg.norm(f_ev[i])), 5) for i in range(len(F1_SYMS))}
    out = {
        "rid": "TS_F1_enol_w1",
        "rotation_applied_deg": round(rot_applied, 2),
        "best_step": int(best_step),
        "converged_le_0p015": bool(max_f <= TS_ACCEPT_FMAX),
        "coords_ang": [[round(float(x), 7) for x in r] for r in cur],
        "energy_ha": float(e_ha),
        "grad_ha_bohr": [[round(float(x), 10) for x in r] for r in grad],
        "max_force_eV_A": round(max_f, 5),
        "rms_force_eV_A": round(rms_f, 5),
        "atom_forces_eV_A": atom_f,
        "dihedral_C0_C3_O4_H7_deg": round(_dihedral_deg(cur, 0, 3, 4, 7), 2),
        "key_distances_A": s4._pair_distances(cur, F1_PAIRS),
        "history": hist,
        "wall_s": round(time.time() - t0, 2),
    }
    s4._save_json(PRFO_CKPT, out)
    _log(
        f"[PRFO DONE] best=#{best_step} maxF={max_f:.5f} rmsF={rms_f:.5f} "
        f"conv={out['converged_le_0p015']} dih={out['dihedral_C0_C3_O4_H7_deg']:.2f} "
        f"atomF={atom_f} wall={out['wall_s']:.1f}s"
    )
    return out


# ---------------------------------------------------------------------------
# Stage 3: Exact Analytical Hessian Verification (N_imag==1, nu* < -50 cm^-1)
# ---------------------------------------------------------------------------
def stage_hess(allow_unconverged: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    pd = json.load(open(PRFO_CKPT, "r", encoding="utf-8"))
    maxf_in = float(pd["max_force_eV_A"])
    if maxf_in > TS_ACCEPT_FMAX and not allow_unconverged:
        raise RuntimeError(
            f"PRFO maxF={maxf_in:.5f} > {TS_ACCEPT_FMAX} eV/A; refusing premature Hessian (use --allow-unconverged to refresh)"
        )
    cur = np.asarray(pd["coords_ang"], dtype=float)
    cur = cur - qc.center_of_mass_ang(F1_SYMS, cur)
    _log(f"[HESS START] exact DF-{XC}/{OPT_BASIS} IEF-PCM(eps={EPS_298}, g={OPT_GRID}, l={LEB_ORDER}) at maxF={maxf_in:.5f} eV/A...")
    with s4.qc_env():
        e_ha, grad, hess, mf = hr.compute_analytical_hessian(
            F1_SYMS, cur, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
        )
    wall_s = time.time() - t0
    stat = s4._package_exact_stat(
        "exp22_s2_TS_F1_enol_w1", F1_SYMS, cur, e_ha, grad, hess, mf,
        F1_CHARGE, F1_SPIN, n_steps=int(pd["best_step"]),
        converged=(s4._forces_metrics(grad)[0] <= TS_ACCEPT_FMAX), wall_s=wall_s,
    )
    max_f, rms_f = stat["max_force_eV_A"], stat["rms_force_eV_A"]
    stat["converged"] = bool(max_f <= TS_ACCEPT_FMAX)
    stat["ts_verified"] = bool(stat["n_imag"] == 1 and stat["imag_freq_cm1"] <= IMAG_CEILING_CM1 and max_f <= TS_ACCEPT_FMAX)
    stat["dihedral_C0_C3_O4_H7_deg"] = round(_dihedral_deg(stat["coords_ang"], 0, 3, 4, 7), 2)
    stat["key_distances_A"] = s4._pair_distances(stat["coords_ang"], F1_PAIRS)
    stat["prfo_history"] = pd["history"]

    out = {
        **s4._serialize_stationary(stat, include_hess=True),
        "ts_verified": stat["ts_verified"],
        "dihedral_C0_C3_O4_H7_deg": stat["dihedral_C0_C3_O4_H7_deg"],
        "key_distances_A": stat["key_distances_A"],
        "prfo_history": pd["history"],
    }
    s4._save_json(TS_CKPT, out)
    _log(
        f"[HESS DONE] verified={stat['ts_verified']} N_imag={stat['n_imag']} "
        f"nu*={stat['imag_freq_cm1']:.2f} cm^-1 freqs[:4]={[round(x,1) for x in stat['freqs_cm1'][:4]]} "
        f"maxF={max_f:.5f} rmsF={rms_f:.5f} E={e_ha:.7f} dip_COM={stat['dipole_com_debye']:.3f}D "
        f"H_part={stat['h_imag_participation']} wall={wall_s:.1f}s"
    )
    return out


# ---------------------------------------------------------------------------
# Stage 4/5: Resume-Safe Bidirectional MW-SD IRC + BFGS + Endpoint Hessian
# ---------------------------------------------------------------------------
def stage_irc_branch(sign_label: str, sign: float, budget_s: float = 520.0, delta_A: float = 0.09,
                     n_mw_sd_max: int = 8, bfgs_fmax: float = EP_TARGET_FMAX, bfgs_max_steps: int = 40,
                     est_hess_s: float = 415.0) -> Dict[str, Any]:
    t0 = time.time()
    ts_d = json.load(open(TS_CKPT, "r", encoding="utf-8"))
    if not ts_d.get("ts_verified"):
        raise RuntimeError(f"TS not verified (maxF={ts_d.get('max_force_eV_A')}, N_imag={ts_d.get('n_imag')}); refusing IRC")
    ts_stat = s4._deserialize_stationary(ts_d)
    ckpt_json = IRC_PLUS_CKPT if sign_label == "plus" else IRC_MINUS_CKPT

    resumed_data: Optional[Dict[str, Any]] = None
    if ckpt_json.exists():
        data = json.load(open(ckpt_json, "r", encoding="utf-8"))
        if data.get("hess_verified") and data.get("endpoint") is not None:
            _log(f"[IRC {sign_label}] already verified N_imag={data['endpoint']['n_imag']} min_f={data['endpoint']['min_real_freq_cm1']:.1f}")
            data["endpoint"] = s4._deserialize_stationary(data["endpoint"])
            return data
        resumed_data = data

    t_b = time.time()
    masses = qc.get_atomic_masses_amu(F1_SYMS)
    sqrt_m_flat = np.repeat(np.sqrt(masses), 3)
    inv_sqrt_m_flat = 1.0 / sqrt_m_flat
    ts_coords = np.asarray(ts_stat["coords_ang"], dtype=float)

    skip_stage1 = False
    skip_stage2 = False
    mw_steps = 0
    bfgs_steps = 0
    cutoff_reason: Optional[str] = None
    converged = False

    if resumed_data is not None and resumed_data.get("last_coords_ang") is not None:
        cur = np.asarray(resumed_data["last_coords_ang"], dtype=float)
        frames = list(resumed_data.get("frames", []))
        mw_steps = int(resumed_data.get("mw_sd_steps", 0))
        bfgs_steps = int(resumed_data.get("bfgs_steps", 0))
        converged = bool(resumed_data.get("converged", False))
        skip_stage1 = bool(converged or mw_steps >= 4 or bfgs_steps > 0)
        skip_stage2 = bool(converged)
        with s4.qc_env():
            e_ha, grad, mf = hr.compute_energy_grad(
                F1_SYMS, cur, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
            )
        dm0 = mf.make_rdm1()
        max_f, rms_f = s4._forces_metrics(grad)
        _log(f"[IRC {sign_label}] RESUMED (mw={mw_steps}, bfgs={bfgs_steps}, conv={converged}) E={e_ha:.7f} maxF={max_f:.4f}")
    else:
        v_mw = s4._norm_vec(ts_stat["imag_mode_mw"])
        v_cart_mw = (inv_sqrt_m_flat * v_mw).reshape(len(F1_SYMS), 3)
        max_atom_disp = float(np.max(np.linalg.norm(v_cart_mw, axis=1)))
        cur = ts_coords + v_cart_mw * (sign * delta_A / max(max_atom_disp, 1e-12))
        cur = cur - qc.center_of_mass_ang(F1_SYMS, cur)
        with s4.qc_env():
            e_ha, grad, mf = hr.compute_energy_grad(
                F1_SYMS, cur, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_OPT,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
            )
        dm0 = mf.make_rdm1()
        max_f, rms_f = s4._forces_metrics(grad)
        frames = [{
            "stage": "kick",
            "step": 0,
            "energy_ha": float(e_ha),
            "rel_TS_kcal_mol": round((e_ha - ts_stat["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
            "max_force_eV_A": round(max_f, 5),
            "coords_ang": [[round(float(x), 6) for x in r] for r in cur],
        }]
        _log(
            f"[IRC {sign_label}] kick {sign:+.0f}*{delta_A:.2f}A E={e_ha:.7f} "
            f"({(e_ha-ts_stat['energy_ha'])*hr.HA_TO_KCAL_MOL:+.2f} kcal vs TS) maxF={max_f:.4f} "
            f"d={s4._pair_distances(cur, F1_PAIRS[:4])}"
        )

    def _save_partial(h_inv_mat: Optional[np.ndarray] = None) -> Dict[str, Any]:
        po = {
            "rid": "TS_F1_enol_w1",
            "sign": sign_label,
            "converged": converged,
            "hess_verified": False,
            "mw_sd_steps": mw_steps,
            "bfgs_steps": bfgs_steps,
            "last_energy_ha": float(e_ha),
            "last_max_force_eV_A": round(max_f, 5),
            "last_rms_force_eV_A": round(rms_f, 5),
            "last_coords_ang": [[round(float(x), 7) for x in r] for r in cur],
            "cutoff_reason": cutoff_reason,
            "frames": frames,
            "endpoint": None,
            "wall_s": round(time.time() - t_b, 2),
        }
        if h_inv_mat is not None:
            po["bfgs_H_inv"] = [[round(float(x), 8) for x in row] for row in h_inv_mat]
        s4._save_json(ckpt_json, po)
        return po

    # Stage 1: Mass-weighted steepest descent (MW-SD)
    if not skip_stage1:
        ds_mw = 0.28
        prev_dir_mw: Optional[np.ndarray] = None
        with s4.qc_env():
            for k in range(1, n_mw_sd_max + 1):
                if budget_s - (time.time() - t0) < 40.0:
                    cutoff_reason = f"Budget low during MW-SD step {k}"
                    break
                g_mw = grad.reshape(-1) * inv_sqrt_m_flat
                g_norm = float(np.linalg.norm(g_mw))
                if g_norm < 1e-6 or max_f <= 0.12:
                    break
                dir_mw = -g_mw / g_norm
                cos_th = float(np.dot(dir_mw, prev_dir_mw)) if prev_dir_mw is not None else 1.0
                if prev_dir_mw is not None:
                    ds_mw = min(0.38, ds_mw * 1.15) if cos_th > 0.75 else (max(0.08, ds_mw * 0.65) if cos_th < 0.25 else ds_mw)
                accepted = False
                trial_ds = ds_mw
                for _ in range(4):
                    dr_mw = dir_mw * trial_ds
                    dr_cart_ang = (dr_mw * inv_sqrt_m_flat / hr.ANG_TO_BOHR).reshape(len(F1_SYMS), 3)
                    max_a = float(np.max(np.linalg.norm(dr_cart_ang, axis=1)))
                    if max_a > 0.09:
                        dr_cart_ang *= (0.09 / max_a)
                    cand = cur + dr_cart_ang
                    cand = cand - qc.center_of_mass_ang(F1_SYMS, cand)
                    try:
                        s4._check_min_dist(F1_SYMS, cand, f"f1_{sign_label}_mwsd_{k}")
                        e_new, g_new, mf_new = hr.compute_energy_grad(
                            F1_SYMS, cand, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
                            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_OPT,
                            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
                        )
                    except (RuntimeError, ValueError):
                        trial_ds *= 0.5
                        continue
                    if e_new <= e_ha + 5e-6:
                        accepted = True
                        break
                    trial_ds *= 0.5
                if not accepted:
                    _log(f"  [{sign_label} mwsd#{k}] energy floor reached; handing off to BFGS")
                    break
                cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
                dm0 = mf.make_rdm1()
                prev_dir_mw = dir_mw
                ds_mw = trial_ds
                mw_steps = k
                max_f, rms_f = s4._forces_metrics(grad)
                frames.append({
                    "stage": "mw_sd",
                    "step": k,
                    "energy_ha": float(e_ha),
                    "rel_TS_kcal_mol": round((e_ha - ts_stat["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
                    "max_force_eV_A": round(max_f, 5),
                    "cos_dir": round(cos_th, 3),
                    "coords_ang": [[round(float(x), 6) for x in r] for r in cur],
                })
                if k % 2 == 0 or k == 1 or max_f <= 0.12:
                    _save_partial()
                    _log(
                        f"  [{sign_label} mwsd#{k}] E={e_ha:.7f} ({(e_ha-ts_stat['energy_ha'])*hr.HA_TO_KCAL_MOL:+.2f} kcal) "
                        f"maxF={max_f:.4f} cos={cos_th:.2f} d={s4._pair_distances(cur, F1_PAIRS[:4])}"
                    )
                if abs(frames[-1]["rel_TS_kcal_mol"] - frames[-2]["rel_TS_kcal_mol"]) < 0.05 and max_f < 0.25:
                    break

    # Stage 2: Trust-capped BFGS polish directly into local minimum (fmax=0.008 eV/A)
    H_inv_save: Optional[np.ndarray] = None
    if not skip_stage2:
        n3 = 3 * len(F1_SYMS)
        if resumed_data is not None and resumed_data.get("bfgs_H_inv") is not None:
            cand_H = np.asarray(resumed_data["bfgs_H_inv"], dtype=float)
            H_inv = cand_H if cand_H.shape == (n3, n3) else (np.eye(n3, dtype=float) * 3.0)
        else:
            H_inv = np.eye(n3, dtype=float) * 3.0
        H_inv_save = H_inv
        with s4.qc_env():
            for b in range(bfgs_steps + 1, bfgs_steps + bfgs_max_steps + 1):
                max_f, rms_f = s4._forces_metrics(grad)
                if max_f <= bfgs_fmax and rms_f <= bfgs_fmax * 0.7:
                    converged = True
                    break
                if budget_s - (time.time() - t0) < 38.0:
                    cutoff_reason = f"Budget low at BFGS step {b-1} (maxF={max_f:.4f})"
                    break
                maxstep_A = 0.22 if max_f > 0.06 else (0.10 if max_f > 0.025 else 0.035)
                g_flat = grad.reshape(-1)
                p_bohr = -(H_inv @ g_flat)
                if float(np.dot(p_bohr, g_flat)) >= 0.0:
                    H_inv = np.eye(n3, dtype=float) * 3.0
                    p_bohr = -(H_inv @ g_flat)
                p_ang = (p_bohr / hr.ANG_TO_BOHR).reshape(len(F1_SYMS), 3)
                p_max = float(np.max(np.linalg.norm(p_ang, axis=1)))
                if p_max > maxstep_A:
                    p_ang *= (maxstep_A / p_max)
                accepted = False
                scale = 1.0
                for _ in range(5):
                    cand = cur + scale * p_ang
                    cand = cand - qc.center_of_mass_ang(F1_SYMS, cand)
                    try:
                        s4._check_min_dist(F1_SYMS, cand, f"f1_{sign_label}_bfgs_{b}")
                        conv_use = CONV_TOL_FINAL if max_f < 0.04 else CONV_TOL_OPT
                        e_new, g_new, mf_new = hr.compute_energy_grad(
                            F1_SYMS, cand, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
                            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=conv_use,
                            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
                        )
                    except (RuntimeError, ValueError):
                        scale *= 0.5
                        continue
                    if e_new <= e_ha + 5e-5:
                        accepted = True
                        break
                    scale *= 0.5
                if not accepted:
                    cutoff_reason = f"BFGS line search stopped at step {b} (maxF={max_f:.4f})"
                    break
                s_vec = ((cand - cur) * hr.ANG_TO_BOHR).reshape(-1)
                y_vec = (g_new - grad).reshape(-1)
                sy = float(np.dot(s_vec, y_vec))
                if sy > 1e-8:
                    rho = 1.0 / sy
                    V = np.eye(n3) - rho * np.outer(s_vec, y_vec)
                    H_inv = V @ H_inv @ V.T + rho * np.outer(s_vec, s_vec)
                else:
                    H_inv = np.eye(n3, dtype=float) * 3.0
                H_inv_save = H_inv
                cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
                dm0 = mf.make_rdm1()
                bfgs_steps = b
                max_f, rms_f = s4._forces_metrics(grad)
                frames.append({
                    "stage": "bfgs",
                    "step": b,
                    "energy_ha": float(e_ha),
                    "rel_TS_kcal_mol": round((e_ha - ts_stat["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
                    "max_force_eV_A": round(max_f, 5),
                    "coords_ang": [[round(float(x), 6) for x in r] for r in cur],
                })
                if b % 2 == 0 or max_f <= bfgs_fmax:
                    _save_partial(H_inv_save)
                    _log(
                        f"  [{sign_label} bfgs#{b}] E={e_ha:.7f} ({(e_ha-ts_stat['energy_ha'])*hr.HA_TO_KCAL_MOL:+.2f} kcal) "
                        f"maxF={max_f:.4f} rmsF={rms_f:.4f} d={s4._pair_distances(cur, F1_PAIRS[:4])}"
                    )

    partial_out = _save_partial(H_inv_save)

    # Stage 3: Exact analytical Hessian (N_imag == 0 check)
    endpoint_stat: Optional[Dict[str, Any]] = None
    hess_verified = False
    rem = budget_s - (time.time() - t0)
    if converged and rem >= est_hess_s * 0.90:
        _log(f"[IRC {sign_label}] running exact analytical Hessian at endpoint (maxF={max_f:.5f} eV/A, rem={rem:.0f}s)...")
        with s4.qc_env():
            th = time.time()
            e_h, g_h, hess, mf_h = hr.compute_analytical_hessian(
                F1_SYMS, cur, xc=XC, basis=OPT_BASIS, charge=F1_CHARGE, spin=F1_SPIN,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
            )
            dt_h = time.time() - th
        ep = s4._package_exact_stat(
            f"exp22_s2_TS_F1_enol_w1_{sign_label}", F1_SYMS, cur, e_h, g_h, hess, mf_h,
            F1_CHARGE, F1_SPIN, n_steps=mw_steps + bfgs_steps, converged=True, wall_s=time.time() - t_b,
        )
        endpoint_stat = ep
        hess_verified = True
        _log(
            f"[IRC {sign_label}] endpoint Hessian DONE ({dt_h:.1f}s): "
            f"N_imag={ep['n_imag']} min_f={ep['freqs_cm1'][0]:.1f} cm^-1 E={ep['energy_ha']:.7f} "
            f"frags={[f['formula'] for f in s4._molecular_fragments(F1_SYMS, ep['coords_ang'])]} "
            f"d={s4._pair_distances(ep['coords_ang'], F1_PAIRS[:4])}"
        )
    elif converged:
        _log(f"[IRC {sign_label}] converged (maxF={max_f:.5f}) — deferring exact Hessian cleanly (rem={rem:.0f}s < {est_hess_s*0.90:.0f}s).")

    out = dict(partial_out)
    out["hess_verified"] = hess_verified
    out["wall_s"] = round(time.time() - t_b, 2)
    if endpoint_stat is not None:
        out["endpoint"] = s4._serialize_stationary(endpoint_stat, include_hess=True)
    s4._save_json(ckpt_json, out)
    if endpoint_stat is not None:
        out["endpoint"] = endpoint_stat
    return out


# ---------------------------------------------------------------------------
# Stage 6: Matched Monomers (g=3 TZVP SPs), IRC Closure, Kinetics, BSSE & KIE
# ---------------------------------------------------------------------------
def _load_or_upgrade_shard_c_monomer(name: str, shard_path: Path, sigma: int = 1) -> Dict[str, Any]:
    """Reuse verified N_imag=0 DF-B3LYP/def2-SVP (g2,l17) geometry & freqs from Shard C, adding g3 def2-TZVP SPs."""
    cache_path = CKPT_DIR / f"exp22_s2_mon_{name}.json"
    if cache_path.exists():
        d = json.load(open(cache_path, "r", encoding="utf-8"))
        d["opt"] = s4._deserialize_stationary(d["opt"])
        _log(f"[mon {name}] loaded cache E_svp={d['opt']['energy_ha']:.6f} E_tzvp78={d['sp_78p4']['energy_ha']:.6f} E_tzvp60={d['sp_60p9']['energy_ha']:.6f}")
        return d

    sc = json.load(open(shard_path, "r", encoding="utf-8"))
    if int(sc["n_imag"]) != 0:
        raise RuntimeError(f"Shard C monomer {name} has n_imag={sc['n_imag']} != 0")
    syms = list(sc["symbols"])
    coords = np.asarray(sc["coords_ang"], dtype=float)
    coords = coords - qc.center_of_mass_ang(syms, coords)
    masses = qc.get_atomic_masses_amu(syms)
    # Exact inertia tensor from Shard C optimized coordinates
    I_mat = np.zeros((3, 3), dtype=float)
    for m, (x, y, z) in zip(masses, coords):
        I_mat += m * np.array([
            [y * y + z * z, -x * y, -x * z],
            [-x * y, x * x + z * z, -y * z],
            [-x * z, -y * z, x * x + y * y],
        ])
    inertia = sorted(float(v) for v in np.linalg.eigvalsh(I_mat))
    is_linear = bool(inertia[0] < 1e-3)
    opt = {
        "label": f"shard_c_{name}",
        "symbols": syms,
        "charge": int(sc["charge"]),
        "spin": int(sc["spin"]),
        "coords_ang": coords,
        "energy_ha": float(sc["energy_ha_opt"]),
        "xc": sc["xc"],
        "basis": sc["opt_basis"],
        "df_auxbasis": sc["auxbasis"],
        "solvent_model": sc["solvent_model"],
        "eps": float(sc["eps_opt"]),
        "grid_level": int(sc["grid_level_opt"]),
        "lebedev_order": int(sc["lebedev_order_opt"]),
        "converged": bool(sc["converged"]),
        "n_steps": int(sc.get("n_steps_stage2", 0)),
        "max_force_eV_A": float(sc["max_force_eV_A"]),
        "rms_force_eV_A": float(sc["rms_force_eV_A"]),
        "dipole_com_debye": float(sc["dipole_debye_opt"]),
        "dipole_com_vec_debye": sc["dipole_vec_debye_opt"],
        "n_imag": int(sc["n_imag"]),
        "imag_freq_cm1": float(sc["freqs_cm1"][0]),
        "min_real_freq_cm1": float(sc["min_real_freq_cm1"]),
        "freqs_cm1": [float(f) for f in sc["freqs_cm1"]],
        "is_linear": is_linear,
        "inertia_amu_ang2": inertia,
        "hessian_ha_bohr2": None,
        "source_ckpt": str(shard_path.relative_to(REPO_ROOT)),
    }
    # Match exact grid_level=3 TZVP SP tier used by s4/exp22 reaction packages
    sp_78 = s4._compute_sp(syms, coords, basis=SP_BASIS, charge=int(sc["charge"]), spin=int(sc["spin"]), eps=EPS_298, grid_level=SP_GRID)
    sp_60 = s4._compute_sp(syms, coords, basis=SP_BASIS, charge=int(sc["charge"]), spin=int(sc["spin"]), eps=EPS_353, grid_level=SP_GRID)
    grid_diff_78 = (sp_78["energy_ha"] - float(sc["energy_ha_sp_eps784"])) * hr.HA_TO_KCAL_MOL
    rec = {
        "name": name,
        "sigma": int(sigma),
        "opt": s4._serialize_stationary(opt, include_hess=False),
        "sp_78p4": sp_78,
        "sp_60p9": sp_60,
        "grid3_minus_shardc_grid2_eps78p4_kcal_mol": round(grid_diff_78, 5),
        "shard_c_thermo_298K_G_1M_composite_ha": sc.get("G_1M_composite_298K_eps784_ha"),
    }
    s4._save_json(cache_path, rec)
    rec["opt"] = opt
    _log(
        f"[mon {name}] reused Shard C N_imag=0 min_f={opt['min_real_freq_cm1']:.1f} | "
        f"E_svp={opt['energy_ha']:.6f} E_tzvp78(g3)={sp_78['energy_ha']:.6f} (g3-g2={grid_diff_78:+.4f} kcal) "
        f"E_tzvp60(g3)={sp_60['energy_ha']:.6f}"
    )
    return rec


def _enrich_without_mon_hess(
    kin: Dict[str, Any],
    r_res: Dict[str, Any],
    ts_res: Dict[str, Any],
    p_res: Dict[str, Any],
    sep_mons: Sequence[Dict[str, Any]],
    prod_mons: Sequence[Dict[str, Any]],
    n_solvent_partners: int,
    partner_conc_M: float,
    e_override: Optional[Dict[str, Any]] = None,
    eps_label: float = EPS_298,
) -> Dict[str, Any]:
    """Same exact math as s4._enrich_with_qc, using stored verified freqs/inertia when monomer Hessian matrix isn't persisted."""
    symbols = ts_res["symbols"]
    ha_t = hr.harmonic_analysis(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])
    ha_r = hr.harmonic_analysis(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"])
    nu_imag = float(ha_t["freqs_cm1"][0])

    for T_key, entry in kin["by_temperature"].items():
        T = float(entry["T_K"])
        k_w = float(entry["k_wigner_s_inv"])
        t_half_w = math.log(2.0) / k_w if k_w > 0 else float("inf")
        prim_name, prim_kappa, brk, brk_note = qc.choose_primary_tunneling(
            nu_imag, float(entry["kappa_wigner"]), float(entry["kappa_eckart"])
        )
        entry["pKw_used"] = qc.water_pkw(T)
        entry["eps_used"] = float(eps_label)
        entry["eps_physical_ref"] = qc.water_dielectric_ref(T)
        entry["half_life_Wigner_s"] = t_half_w
        entry["half_life_Wigner_human"] = hr.format_clock_time(t_half_w)
        entry["eckart_breakdown"] = bool(brk)
        entry["eckart_breakdown_note"] = brk_note
        entry["primary_tunneling_method"] = prim_name
        entry["primary_kappa"] = round(prim_kappa, 4)
        entry["primary_k_s_inv"] = k_w if brk else float(entry["k_eckart_s_inv"])
        entry["primary_half_life_s"] = t_half_w if brk else float(entry["half_life_eckart_s"])
        entry["primary_half_life_human"] = hr.format_clock_time(entry["primary_half_life_s"])

        e_t = float(e_override["ts"] if e_override else ts_res["energy_ha"])
        e_r = float(e_override["reactant"] if e_override else r_res["energy_ha"])
        th_t = hr.compute_rrho_thermo(e_t, symbols, ts_res["coords_ang"], ha_t["freqs_cm1"], ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=T, rot_sym=1, spin=ts_res["spin"])
        th_r = hr.compute_rrho_thermo(e_r, symbols, r_res["coords_ang"], ha_r["freqs_cm1"], ha_r["inertia_amu_ang2"], ha_r["is_linear"], T_K=T, rot_sym=1, spin=r_res["spin"])

        def _sum_mons(mlist: Sequence[Dict[str, Any]], key_ov: str) -> Tuple[float, float, float]:
            Gs, Gsq, Es = 0.0, 0.0, 0.0
            for idx_m, m in enumerate(mlist):
                mo = m["opt"]
                em = float(e_override[key_ov][idx_m] if (e_override and key_ov in e_override) else mo["energy_ha"])
                if mo.get("hessian_ha_bohr2") is not None:
                    hm = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
                    freqs, inertia, is_lin = hm["freqs_cm1"], hm["inertia_amu_ang2"], hm["is_linear"]
                else:
                    freqs, inertia, is_lin = mo["freqs_cm1"], mo["inertia_amu_ang2"], mo["is_linear"]
                tm = hr.compute_rrho_thermo(em, mo["symbols"], mo["coords_ang"], freqs, inertia, is_lin, T_K=T, rot_sym=m["sigma"], spin=mo["spin"])
                Gs += tm["G_1M_rrho_ha"]
                Gsq += tm["G_1M_qrrho_ha"]
                Es += em
            return Gs, Gsq, Es

        G_sep, G_sep_q, E_sep = _sum_mons(sep_mons, "sep")
        G_prod, _, E_prod = _sum_mons(prod_mons, "prod")

        dE_sep = (e_t - E_sep) * hr.HA_TO_KCAL_MOL
        dG_1M = (th_t["G_1M_rrho_ha"] - G_sep) * hr.HA_TO_KCAL_MOL
        dG_1M_q = (th_t["G_1M_qrrho_ha"] - G_sep_q) * hr.HA_TO_KCAL_MOL
        dG_bind_1M = (th_r["G_1M_rrho_ha"] - G_sep) * hr.HA_TO_KCAL_MOL
        dG_rxn_sep_1M = (G_prod - G_sep) * hr.HA_TO_KCAL_MOL
        dE_rxn_sep = (E_prod - E_sep) * hr.HA_TO_KCAL_MOL

        conc_shift = -hr.R_KCAL_MOL_K * T * math.log(float(partner_conc_M)) * max(0, n_solvent_partners)
        dG_eff = dG_1M + conc_shift
        dG_eff_q = dG_1M_q + conc_shift
        pref = (hr.KB_J_K * T) / hr.H_J_S
        k_1M_raw = prim_kappa * pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T))
        mol_order = len(sep_mons)
        eff_order = mol_order - max(0, n_solvent_partners)
        k_1M = qc.diffusion_capped_rate(k_1M_raw, T_K=T, molecularity=2 if mol_order == 2 else 1)
        k_pseudo_raw = k_1M * (float(partner_conc_M) ** max(0, n_solvent_partners))
        k_pseudo = qc.diffusion_capped_rate(k_pseudo_raw, T_K=T, molecularity=eff_order) if eff_order >= 2 else k_pseudo_raw
        t_half_p = math.log(2.0) / k_pseudo if k_pseudo > 0 else float("inf")

        k_1M_q_raw = prim_kappa * pref * math.exp(-dG_1M_q / (hr.R_KCAL_MOL_K * T))
        k_pseudo_q = k_1M_q_raw * (float(partner_conc_M) ** max(0, n_solvent_partners))
        t_half_q = math.log(2.0) / k_pseudo_q if k_pseudo_q > 0 else float("inf")

        entry["separated_multimolecular"] = {
            "molecularity": mol_order,
            "n_solvent_partners": int(n_solvent_partners),
            "partner_conc_M": float(partner_conc_M),
            "dE_el_sep_kcal_mol": round(dE_sep, 4),
            "dE_el_rxn_sep_kcal_mol": round(dE_rxn_sep, 4),
            "dG_bind_RC_1M_kcal_mol": round(dG_bind_1M, 4),
            "dG_dag_1M_rrho_kcal_mol": round(dG_1M, 4),
            "dG_dag_1M_qrrho_kcal_mol": round(dG_1M_q, 4),
            "dG_rxn_sep_1M_rrho_kcal_mol": round(dG_rxn_sep_1M, 4),
            "conc_shift_55p5M_kcal_mol": round(conc_shift, 4),
            "dG_dag_55p5M_rrho_kcal_mol": round(dG_eff, 4),
            "dG_dag_55p5M_qrrho_kcal_mol": round(dG_eff_q, 4),
            "k_pseudo_55p5M_primary_s_inv": k_pseudo,
            "t_half_55p5M_primary_s": t_half_p,
            "t_half_55p5M_primary_human": hr.format_clock_time(t_half_p),
            "t_half_55p5M_qrrho_primary_s": t_half_q,
            "t_half_55p5M_qrrho_primary_human": hr.format_clock_time(t_half_q),
            "k_diff_water_M_inv_s_inv": round(qc.water_diffusion_k_bimol(T), 1),
        }
    return kin


def stage_sp_kinetics() -> Dict[str, Any]:
    t0 = time.time()
    ts_d = json.load(open(TS_CKPT, "r", encoding="utf-8"))
    ts_stat = s4._deserialize_stationary(ts_d)
    bp = json.load(open(IRC_PLUS_CKPT, "r", encoding="utf-8"))
    bm = json.load(open(IRC_MINUS_CKPT, "r", encoding="utf-8"))
    if not (bp.get("hess_verified") and bm.get("hess_verified")):
        raise RuntimeError("Both IRC branches must have hess_verified=True before sp_kinetics")
    bp["endpoint"] = s4._deserialize_stationary(bp["endpoint"])
    bm["endpoint"] = s4._deserialize_stationary(bm["endpoint"])

    # Orient RC (glycolaldehyde·H2O, short C3-H5 ~1.09 A) vs PC (Z-enediol·H2O, long C3-H5 > 1.8 A)
    ep_p, ep_m = bp["endpoint"], bm["endpoint"]
    d_p = float(np.linalg.norm(ep_p["coords_ang"][3] - ep_p["coords_ang"][5]))
    d_m = float(np.linalg.norm(ep_m["coords_ang"][3] - ep_m["coords_ang"][5]))
    swapped = d_m < d_p
    r_res, p_res = (ep_m, ep_p) if swapped else (ep_p, ep_m)
    r_br, p_br = (bm, bp) if swapped else (bp, bm)

    r_frags = s4._molecular_fragments(F1_SYMS, r_res["coords_ang"])
    p_frags = s4._molecular_fragments(F1_SYMS, p_res["coords_ang"])
    r_formulas = sorted(f["formula"] for f in r_frags)
    p_formulas = sorted(f["formula"] for f in p_frags)
    identity_ok = (r_formulas == ["C2H4O2", "H2O"]) and (p_formulas == ["C2H4O2", "H2O"])
    r_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(F1_SYMS, r_res["coords_ang"])]
    p_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(F1_SYMS, p_res["coords_ang"])]
    distinct = (r_bonds != p_bonds) or (hr.sorted_element_distance_rmsd(F1_SYMS, r_res["coords_ang"], p_res["coords_ang"]) > 0.20)
    both_min = (r_res["n_imag"] == 0) and (p_res["n_imag"] == 0)

    # Strict check: RC has C=O (~1.21-1.23 A) and C-C (~1.50 A); PC has C=C (~1.34 A) and C-O (~1.35 A)
    d_r = s4._pair_distances(r_res["coords_ang"], F1_PAIRS)
    d_p_map = s4._pair_distances(p_res["coords_ang"], F1_PAIRS)
    isomer_verified = (d_r["C3-H5"] < 1.20) and (d_r["C0-C3"] > 1.44) and (d_p_map["C3-H5"] > 1.80) and (d_p_map["C0-C3"] < 1.40)

    spin_chk = qc.verify_reaction_spin_balance([r_res["spin"]], ts_stat["spin"], [p_res["spin"]])
    acb = hr.verify_atom_charge_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"],
        ts_stat["symbols"], ts_stat["charge"], ts_stat["spin"],
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )
    acb["spin_strict_check"] = spin_chk

    # Matched monomers (H2O from s4 cache + glycolaldehyde & Z_enediol from Shard C w/ g=3 TZVP SPs)
    h2o_mon = json.load(open(MON_H2O_S4, "r", encoding="utf-8"))
    h2o_mon["opt"] = s4._deserialize_stationary(h2o_mon["opt"])
    ga_mon = _load_or_upgrade_shard_c_monomer("glycolaldehyde", MON_GA_SHARD_C, sigma=1)
    ze_mon = _load_or_upgrade_shard_c_monomer("Z_enediol", MON_ZE_SHARD_C, sigma=1)
    sep_mons = [ga_mon, h2o_mon]
    prod_mons = [ze_mon, h2o_mon]

    # TZVP (g=3, l=17) single points on RC, TS, PC at eps=78.4 and eps=60.9
    _log("[SP] computing DF-B3LYP/def2-TZVP (g=3, l=17) SPs at eps=78.4 & eps=60.9 on RC, TS, PC...")
    sp78 = {
        "reactant": s4._compute_sp(F1_SYMS, r_res["coords_ang"], basis=SP_BASIS, charge=F1_CHARGE, spin=F1_SPIN, eps=EPS_298, grid_level=SP_GRID),
        "ts": s4._compute_sp(F1_SYMS, ts_stat["coords_ang"], basis=SP_BASIS, charge=F1_CHARGE, spin=F1_SPIN, eps=EPS_298, grid_level=SP_GRID),
        "product": s4._compute_sp(F1_SYMS, p_res["coords_ang"], basis=SP_BASIS, charge=F1_CHARGE, spin=F1_SPIN, eps=EPS_298, grid_level=SP_GRID),
    }
    sp60 = {
        "reactant": s4._compute_sp(F1_SYMS, r_res["coords_ang"], basis=SP_BASIS, charge=F1_CHARGE, spin=F1_SPIN, eps=EPS_353, grid_level=SP_GRID),
        "ts": s4._compute_sp(F1_SYMS, ts_stat["coords_ang"], basis=SP_BASIS, charge=F1_CHARGE, spin=F1_SPIN, eps=EPS_353, grid_level=SP_GRID),
        "product": s4._compute_sp(F1_SYMS, p_res["coords_ang"], basis=SP_BASIS, charge=F1_CHARGE, spin=F1_SPIN, eps=EPS_353, grid_level=SP_GRID),
    }

    tx = {
        "reactant": s4._native_thermo_check(r_res, 298.15, 1.0, 1),
        "ts": s4._native_thermo_check(ts_stat, 298.15, 1.0, 1),
        "product": s4._native_thermo_check(p_res, 298.15, 1.0, 1),
    }

    e_ov_78 = {
        "reactant": sp78["reactant"]["energy_ha"],
        "ts": sp78["ts"]["energy_ha"],
        "product": sp78["product"]["energy_ha"],
        "sep": [m["sp_78p4"]["energy_ha"] for m in sep_mons],
        "prod": [m["sp_78p4"]["energy_ha"] for m in prod_mons],
    }
    e_ov_60 = {
        "reactant": sp60["reactant"]["energy_ha"],
        "ts": sp60["ts"]["energy_ha"],
        "product": sp60["product"]["energy_ha"],
        "sep": [m["sp_60p9"]["energy_ha"] for m in sep_mons],
        "prod": [m["sp_60p9"]["energy_ha"] for m in prod_mons],
    }

    deuterated_indices = [5, 9]  # Relay protons: H5 (C3->O8) and H9 (O8->O1)
    kin_svp = _enrich_without_mon_hess(
        hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=deuterated_indices,
        ),
        r_res, ts_stat, p_res, sep_mons, prod_mons, n_solvent_partners=1, partner_conc_M=BULK_WATER_M,
        e_override=None, eps_label=EPS_298,
    )
    kin_tzvp_78 = _enrich_without_mon_hess(
        hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=deuterated_indices,
            energy_override_ha=e_ov_78,
        ),
        r_res, ts_stat, p_res, sep_mons, prod_mons, n_solvent_partners=1, partner_conc_M=BULK_WATER_M,
        e_override=e_ov_78, eps_label=EPS_298,
    )
    kin_tzvp_60 = _enrich_without_mon_hess(
        hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(353.15,),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=deuterated_indices,
            energy_override_ha=e_ov_60,
        ),
        r_res, ts_stat, p_res, sep_mons, prod_mons, n_solvent_partners=1, partner_conc_M=BULK_WATER_M,
        e_override=e_ov_60, eps_label=EPS_353,
    )

    single_kies: Dict[str, Any] = {}
    for h_idx in deuterated_indices:
        ks = hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1,
            deuterated_indices=[h_idx], energy_override_ha=e_ov_78,
        )
        single_kies[f"H_idx_{h_idx}"] = {
            "298.15K": ks["by_temperature"]["298.15K"]["KIE_H_to_D"],
            "353.15K": ks["by_temperature"]["353.15K"]["KIE_H_to_D"],
        }

    # BSSE jump audit (def2-SVP -> def2-TZVP)
    s298 = kin_svp["by_temperature"]["298.15K"]
    t298 = kin_tzvp_78["by_temperature"]["298.15K"]
    bsse_jump = {
        "dE_el_sep_svp_kcal_mol": s298["separated_multimolecular"]["dE_el_sep_kcal_mol"],
        "dE_el_sep_tzvp_kcal_mol": t298["separated_multimolecular"]["dE_el_sep_kcal_mol"],
        "bsse_jump_sep_tzvp_minus_svp_kcal_mol": round(
            t298["separated_multimolecular"]["dE_el_sep_kcal_mol"] - s298["separated_multimolecular"]["dE_el_sep_kcal_mol"], 4
        ),
        "dE_el_complex_TS_minus_RC_svp_kcal_mol": s298["dE_el_fwd_kcal_mol"],
        "dE_el_complex_TS_minus_RC_tzvp_kcal_mol": t298["dE_el_fwd_kcal_mol"],
        "bsse_jump_complex_tzvp_minus_svp_kcal_mol": round(
            t298["dE_el_fwd_kcal_mol"] - s298["dE_el_fwd_kcal_mol"], 4
        ),
        "dE_el_rxn_complex_svp_kcal_mol": s298["dE_el_rxn_kcal_mol"],
        "dE_el_rxn_complex_tzvp_kcal_mol": t298["dE_el_rxn_kcal_mol"],
        "dE_el_rxn_sep_svp_kcal_mol": s298["separated_multimolecular"]["dE_el_rxn_sep_kcal_mol"],
        "dE_el_rxn_sep_tzvp_kcal_mol": t298["separated_multimolecular"]["dE_el_rxn_sep_kcal_mol"],
    }

    k353_78 = kin_tzvp_78["by_temperature"]["353.15K"]
    k353_60 = kin_tzvp_60["by_temperature"]["353.15K"]
    diel_sens = {
        "eps_ref_298K": EPS_298,
        "eps_phys_353K": EPS_353,
        "dG_dag_unimol_353K_eps78p4": k353_78["dG_dag_fwd_rrho_kcal_mol"],
        "dG_dag_unimol_353K_eps60p9": k353_60["dG_dag_fwd_rrho_kcal_mol"],
        "ddG_dag_unimol_60p9_minus_78p4_kcal_mol": round(k353_60["dG_dag_fwd_rrho_kcal_mol"] - k353_78["dG_dag_fwd_rrho_kcal_mol"], 4),
        "dG_dag_55p5M_353K_eps78p4": k353_78["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"],
        "dG_dag_55p5M_353K_eps60p9": k353_60["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"],
        "ddG_dag_55p5M_60p9_minus_78p4_kcal_mol": round(
            k353_60["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"] - k353_78["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"], 4
        ),
        "dG_rxn_complex_353K_eps78p4": k353_78["dG_rxn_rrho_kcal_mol"],
        "dG_rxn_complex_353K_eps60p9": k353_60["dG_rxn_rrho_kcal_mol"],
        "t_half_unimol_353K_eps78p4": k353_78["primary_half_life_human"],
        "t_half_unimol_353K_eps60p9": k353_60["primary_half_life_human"],
        "t_half_55p5M_353K_eps78p4": k353_78["separated_multimolecular"]["t_half_55p5M_primary_human"],
        "t_half_55p5M_353K_eps60p9": k353_60["separated_multimolecular"]["t_half_55p5M_primary_human"],
    }

    # Assemble Kabsch-aligned 15-frame reaction path
    rev_r = list(reversed(r_br["frames"]))
    ts_fr = [{"coords_ang": ts_stat["coords_ang"], "energy_ha": float(ts_stat["energy_ha"])}]
    r_sub = hr._resample_frames([{"coords_ang": np.asarray(f["coords_ang"]), "energy_ha": f["energy_ha"]} for f in rev_r] + ts_fr, 8)[:-1]
    p_sub = hr._resample_frames(ts_fr + [{"coords_ang": np.asarray(f["coords_ang"]), "energy_ha": f["energy_ha"]} for f in p_br["frames"]], 8)[1:]
    raw_path = r_sub + ts_fr + p_sub
    aligned = [raw_path[0]["coords_ang"].copy()]
    for fr in raw_path[1:]:
        al, _ = hr.kabsch_align(fr["coords_ang"], aligned[-1])
        aligned.append(al)
    e_r_ref = float(r_res["energy_ha"])
    path_frames = [
        {
            "frame": i,
            "label": "reactant" if i == 0 else ("TS" if i == 7 else ("product" if i == 14 else f"path_{i}")),
            "energy_ha": round(float(fr["energy_ha"]), 8),
            "rel_energy_kcal_mol": round((float(fr["energy_ha"]) - e_r_ref) * hr.HA_TO_KCAL_MOL, 4),
            "coords_ang": [[round(float(x), 5) for x in row] for row in c_al],
        }
        for i, (fr, c_al) in enumerate(zip(raw_path, aligned))
    ]

    closure_298 = float(t298["thermodynamic_closure_err_kcal_mol"])
    closure_353 = float(k353_78["thermodynamic_closure_err_kcal_mol"])
    closure_60 = float(k353_60["thermodynamic_closure_err_kcal_mol"])
    closure_ok = max(closure_298, closure_353, closure_60) <= 0.001

    irc_verified = bool(
        ts_stat["ts_verified"] and both_min and distinct and identity_ok and isomer_verified
        and acb["balanced"] and spin_chk["spin_ok"] and closure_ok
    )

    torsion_summary = json.load(open(SCAN_CKPT, "r", encoding="utf-8")) if SCAN_CKPT.exists() else None
    pkg = {
        "schema_version": "4.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 2,
        "expert_id": "water_kinetics_physicist",
        "id": "TS_F1_enol_w1",
        "equation": "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O",
        "category": "neutral_water_bridged_glycolaldehyde_enolization",
        "method": {
            "opt_hess_irc": f"DF-{XC}/{OPT_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, g={OPT_GRID}, l={LEB_ORDER})",
            "sp_298K": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, g={SP_GRID}, l={LEB_ORDER})",
            "sp_353K_diel_check": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_353}, g={SP_GRID}, l={LEB_ORDER})",
            "symmetry": False,
            "pyscf_threads": 1,
            "shared_primitives": "src/quantum_core.py",
            "zero_fitted_rates": True,
            "zero_pkl_dependencies": True,
        },
        "torsion_fix_summary": {
            "init_dihedral_deg": torsion_summary["init_dihedral_C0_C3_O4_H7_deg"] if torsion_summary else None,
            "best_scan_dihedral_deg": torsion_summary["best"]["dihedral_C0_C3_O4_H7_deg"] if torsion_summary else None,
            "delta_rot_deg": torsion_summary["best"]["delta_rot_deg"] if torsion_summary else None,
            "scan_dE_kcal_mol": torsion_summary["best"]["rel_kcal_mol"] if torsion_summary else None,
            "final_ts_dihedral_deg": ts_d.get("dihedral_C0_C3_O4_H7_deg"),
            "scan_ckpt": str(SCAN_CKPT.relative_to(REPO_ROOT)),
        },
        "status": "COMPLETE_VERIFIED" if irc_verified else "COMPLETE_WITH_CAVEAT",
        "ts_verified": bool(ts_stat["ts_verified"]),
        "irc_verified": irc_verified,
        "both_endpoints_minima": both_min,
        "endpoints_distinct": distinct,
        "endpoint_identity_ok": identity_ok,
        "isomer_verified_GA_to_Z_enediol": isomer_verified,
        "orientation_swapped": swapped,
        "reactant_fragments": r_frags,
        "product_fragments": p_frags,
        "reactant_bonds": r_bonds,
        "product_bonds": p_bonds,
        "bond_change_observed": r_bonds != p_bonds,
        "atom_charge_spin_balance": acb,
        "irc_closure_err_298K_eps78p4_kcal_mol": closure_298,
        "irc_closure_err_353K_eps78p4_kcal_mol": closure_353,
        "irc_closure_err_353K_eps60p9_kcal_mol": closure_60,
        "irc_closure_ok_le_0p001": closure_ok,
        "irc_method_note": {
            "reactant_mw_sd_steps": int(r_br["mw_sd_steps"]),
            "reactant_bfgs_steps": int(r_br["bfgs_steps"]),
            "product_mw_sd_steps": int(p_br["mw_sd_steps"]),
            "product_bfgs_steps": int(p_br["bfgs_steps"]),
            "description": "Kick along normalized mass-weighted imag mode -> MW-SD -> trust-capped BFGS polish -> exact analytical Hessian (N_imag==0).",
        },
        "key_distances_A": {
            "reactant": d_r,
            "ts": s4._pair_distances(ts_stat["coords_ang"], F1_PAIRS),
            "product": d_p_map,
        },
        "reactant": s4._serialize_stationary(r_res, include_hess=False),
        "ts": s4._serialize_stationary(ts_stat, include_hess=False),
        "product": s4._serialize_stationary(p_res, include_hess=False),
        "pure_json_ts_checkpoint": str(TS_CKPT.relative_to(REPO_ROOT)),
        "xyz_blocks": {
            "reactant": s4._build_xyz(F1_SYMS, r_res["coords_ang"], f"TS_F1_enol_w1 RC {OPT_BASIS} E={r_res['energy_ha']:.6f}"),
            "ts": s4._build_xyz(F1_SYMS, ts_stat["coords_ang"], f"TS_F1_enol_w1 TS {OPT_BASIS} nu*={ts_stat['imag_freq_cm1']:.2f}cm-1 E={ts_stat['energy_ha']:.6f}"),
            "product": s4._build_xyz(F1_SYMS, p_res["coords_ang"], f"TS_F1_enol_w1 PC {OPT_BASIS} E={p_res['energy_ha']:.6f}"),
        },
        "monomers_matched": {
            "glycolaldehyde": {"sigma": 1, "sp_78p4": ga_mon["sp_78p4"], "sp_60p9": ga_mon["sp_60p9"],
                               "grid3_minus_shardc_grid2_kcal_mol": ga_mon["grid3_minus_shardc_grid2_eps78p4_kcal_mol"],
                               "min_real_freq_cm1": ga_mon["opt"]["min_real_freq_cm1"], "n_imag": 0},
            "Z_enediol": {"sigma": 1, "sp_78p4": ze_mon["sp_78p4"], "sp_60p9": ze_mon["sp_60p9"],
                          "grid3_minus_shardc_grid2_kcal_mol": ze_mon["grid3_minus_shardc_grid2_eps78p4_kcal_mol"],
                          "min_real_freq_cm1": ze_mon["opt"]["min_real_freq_cm1"], "n_imag": 0},
            "H2O": {"sigma": 2, "sp_78p4": h2o_mon["sp_78p4"], "sp_60p9": h2o_mon["sp_60p9"],
                    "min_real_freq_cm1": h2o_mon["opt"]["min_real_freq_cm1"], "n_imag": 0},
        },
        "sp_tzvp_eps78p4": sp78,
        "sp_tzvp_eps60p9": sp60,
        "bsse_svp_to_tzvp_audit": bsse_jump,
        "dielectric_sensitivity_353K": diel_sens,
        "native_thermo_crosscheck_298K": tx,
        "kinetics_svp_eps78p4": kin_svp,
        "kinetics_tzvp_eps78p4": kin_tzvp_78,
        "kinetics_tzvp_eps60p9_353K": kin_tzvp_60,
        "single_deuteration_kies_tzvp78": single_kies,
        "irc_path_frames_15": path_frames,
        "wall_s_sp_kinetics": round(time.time() - t0, 2),
    }
    s4._save_json(OUTPUT_JSON, pkg)
    _log(
        f"[COMPLETE] irc_verified={irc_verified} isomer_ok={isomer_verified} closure={closure_298:.2e} "
        f"dG‡(cpx,298)={t298['dG_dag_fwd_rrho_kcal_mol']:.3f} dG‡(55.5M,298)={t298['separated_multimolecular']['dG_dag_55p5M_rrho_kcal_mol']:.3f} "
        f"dG_rxn(cpx,298)={t298['dG_rxn_rrho_kcal_mol']:.3f} BSSE_sep={bsse_jump['bsse_jump_sep_tzvp_minus_svp_kcal_mol']:+.2f} "
        f"t1/2(cpx,298)={t298['primary_half_life_human']} t1/2(55.5M,298)={t298['separated_multimolecular']['t_half_55p5M_primary_human']} "
        f"KIE_joint(TST/Eck)={t298['KIE_H_to_D']} wall={pkg['wall_s_sp_kinetics']:.1f}s"
    )
    return pkg


def stage_provisional_tzvp() -> Dict[str, Any]:
    """Compute matched g=3 def2-TZVP SPs (eps=78.4 & 60.9) on verified TS, matched monomers, and descended IRC snapshots."""
    t0 = time.time()
    ts_d = json.load(open(TS_CKPT, "r", encoding="utf-8"))
    if not ts_d.get("ts_verified"):
        raise RuntimeError("TS must be verified before provisional_tzvp")
    ts_stat = s4._deserialize_stationary(ts_d)
    bp = json.load(open(IRC_PLUS_CKPT, "r", encoding="utf-8"))
    bm = json.load(open(IRC_MINUS_CKPT, "r", encoding="utf-8"))
    rc_coords = np.asarray(bm["last_coords_ang"], dtype=float)
    pc_coords = np.asarray(bp["last_coords_ang"], dtype=float)
    rc_frags = s4._molecular_fragments(F1_SYMS, rc_coords)
    pc_frags = s4._molecular_fragments(F1_SYMS, pc_coords)
    d_rc = s4._pair_distances(rc_coords, F1_PAIRS)
    d_pc = s4._pair_distances(pc_coords, F1_PAIRS)

    # Matched monomers (H2O cache + GA/Z-enediol upgraded to g=3 TZVP)
    h2o_mon = json.load(open(MON_H2O_S4, "r", encoding="utf-8"))
    h2o_mon["opt"] = s4._deserialize_stationary(h2o_mon["opt"])
    ga_mon = _load_or_upgrade_shard_c_monomer("glycolaldehyde", MON_GA_SHARD_C, sigma=1)
    ze_mon = _load_or_upgrade_shard_c_monomer("Z_enediol", MON_ZE_SHARD_C, sigma=1)

    sp_cache_path = CKPT_DIR / "exp22_s2_ts_f1_enol_w1_tzvp_sp_cache.json"
    sp_cache: Dict[str, Any] = json.load(open(sp_cache_path, "r", encoding="utf-8")) if sp_cache_path.exists() else {}

    def _sp_pair(tag: str, coords_ang: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        k78, k60 = f"{tag}_eps78p4", f"{tag}_eps60p9"
        if k78 in sp_cache and k60 in sp_cache:
            _log(f"  [SP cache] {tag} loaded")
            return sp_cache[k78], sp_cache[k60]
        c = np.asarray(coords_ang, dtype=float) - qc.center_of_mass_ang(F1_SYMS, coords_ang)
        t_p = time.time()
        mf78 = qc.build_df_solvent_mf(
            F1_SYMS, c, xc=XC, basis=SP_BASIS, charge=0, spin=0,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=SP_GRID, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS,
        )
        if not mf78.converged:
            raise RuntimeError(f"SP {k78} failed")
        dm78 = mf78.make_rdm1()
        d78_m, d78_v = qc.com_dipole_debye(mf78, F1_SYMS, c)
        r78 = {"energy_ha": float(mf78.e_tot), "basis": SP_BASIS, "xc": XC, "df_auxbasis": AUXBASIS,
               "solvent_model": SOLVENT_MODEL, "eps": float(EPS_298), "grid_level": int(SP_GRID),
               "lebedev_order": int(LEB_ORDER), "symmetry": False, "dipole_com_debye": round(d78_m, 4),
               "dipole_com_vec_debye": d78_v, "dipole_origin": "center_of_mass", "wall_s": round(time.time() - t_p, 2)}
        t_p2 = time.time()
        mf60 = qc.build_df_solvent_mf(
            F1_SYMS, c, xc=XC, basis=SP_BASIS, charge=0, spin=0,
            solvent_model=SOLVENT_MODEL, eps=EPS_353, conv_tol=CONV_TOL_FINAL,
            grid_level=SP_GRID, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS, dm0=dm78,
        )
        if not mf60.converged:
            raise RuntimeError(f"SP {k60} failed")
        d60_m, d60_v = qc.com_dipole_debye(mf60, F1_SYMS, c)
        r60 = {"energy_ha": float(mf60.e_tot), "basis": SP_BASIS, "xc": XC, "df_auxbasis": AUXBASIS,
               "solvent_model": SOLVENT_MODEL, "eps": float(EPS_353), "grid_level": int(SP_GRID),
               "lebedev_order": int(LEB_ORDER), "symmetry": False, "dipole_com_debye": round(d60_m, 4),
               "dipole_com_vec_debye": d60_v, "dipole_origin": "center_of_mass", "dm0_reused": True,
               "wall_s": round(time.time() - t_p2, 2)}
        sp_cache[k78] = r78
        sp_cache[k60] = r60
        s4._save_json(sp_cache_path, sp_cache)
        _log(f"  [SP {tag}] E78={r78['energy_ha']:.7f} ({r78['wall_s']:.1f}s) E60={r60['energy_ha']:.7f} ({r60['wall_s']:.1f}s)")
        return r78, r60

    _log("[PROV_TZVP] computing g=3 def2-TZVP SPs (eps=78.4 & 60.9 w/ dm0 reuse) on verified TS + descended RC/PC snapshots...")
    sp78_ts, sp60_ts = _sp_pair("ts", ts_stat["coords_ang"])
    sp78_rc, sp60_rc = _sp_pair("rc_snap", rc_coords)
    sp78_pc, sp60_pc = _sp_pair("pc_snap", pc_coords)

    tx_ts = s4._native_thermo_check(ts_stat, 298.15, 1.0, 1)
    ha_t = hr.harmonic_analysis(F1_SYMS, ts_stat["coords_ang"], ts_stat["hessian_ha_bohr2"])
    nu_imag = float(ha_t["freqs_cm1"][0])

    # Compute exact separated-monomer thermodynamics & Eyring/qRRHO + Eckart/Wigner rates
    def _calc_sep(T: float, e_ts: float, e_rc: float, e_pc: float, e_ga: float, e_ze: float, e_w: float, eps_used: float) -> Dict[str, Any]:
        th_t = hr.compute_rrho_thermo(e_ts, F1_SYMS, ts_stat["coords_ang"], ha_t["freqs_cm1"], ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=T, rot_sym=1, spin=0)
        th_ga = hr.compute_rrho_thermo(e_ga, ga_mon["opt"]["symbols"], ga_mon["opt"]["coords_ang"], ga_mon["opt"]["freqs_cm1"], ga_mon["opt"]["inertia_amu_ang2"], ga_mon["opt"]["is_linear"], T_K=T, rot_sym=1, spin=0)
        th_ze = hr.compute_rrho_thermo(e_ze, ze_mon["opt"]["symbols"], ze_mon["opt"]["coords_ang"], ze_mon["opt"]["freqs_cm1"], ze_mon["opt"]["inertia_amu_ang2"], ze_mon["opt"]["is_linear"], T_K=T, rot_sym=1, spin=0)
        hm_w = hr.harmonic_analysis(h2o_mon["opt"]["symbols"], h2o_mon["opt"]["coords_ang"], h2o_mon["opt"]["hessian_ha_bohr2"])
        th_w = hr.compute_rrho_thermo(e_w, h2o_mon["opt"]["symbols"], h2o_mon["opt"]["coords_ang"], hm_w["freqs_cm1"], hm_w["inertia_amu_ang2"], hm_w["is_linear"], T_K=T, rot_sym=2, spin=0)

        E_sep = e_ga + e_w
        E_prod = e_ze + e_w
        G_sep_1M = th_ga["G_1M_rrho_ha"] + th_w["G_1M_rrho_ha"]
        G_sep_1M_q = th_ga["G_1M_qrrho_ha"] + th_w["G_1M_qrrho_ha"]
        G_prod_1M = th_ze["G_1M_rrho_ha"] + th_w["G_1M_rrho_ha"]
        E_zpe_sep = th_ga["E_plus_ZPE_ha"] + th_w["E_plus_ZPE_ha"]
        E_zpe_prod = th_ze["E_plus_ZPE_ha"] + th_w["E_plus_ZPE_ha"]

        dE_fwd_sep = (e_ts - E_sep) * hr.HA_TO_KCAL_MOL
        dE_rev_sep = (e_ts - E_prod) * hr.HA_TO_KCAL_MOL
        dE_rxn_sep = (E_prod - E_sep) * hr.HA_TO_KCAL_MOL
        V1_zpe = (th_t["E_plus_ZPE_ha"] - E_zpe_sep) * hr.HA_TO_KCAL_MOL
        V2_zpe = (th_t["E_plus_ZPE_ha"] - E_zpe_prod) * hr.HA_TO_KCAL_MOL
        dG_1M = (th_t["G_1M_rrho_ha"] - G_sep_1M) * hr.HA_TO_KCAL_MOL
        dG_1M_q = (th_t["G_1M_qrrho_ha"] - G_sep_1M_q) * hr.HA_TO_KCAL_MOL
        dG_rxn_sep = (G_prod_1M - G_sep_1M) * hr.HA_TO_KCAL_MOL
        dE_cpx_fwd_snap = (e_ts - e_rc) * hr.HA_TO_KCAL_MOL
        dE_cpx_rxn_snap = (e_pc - e_rc) * hr.HA_TO_KCAL_MOL

        conc_shift = -hr.R_KCAL_MOL_K * T * math.log(BULK_WATER_M)
        dG_55 = dG_1M + conc_shift
        dG_55_q = dG_1M_q + conc_shift

        kw = hr.compute_wigner_kappa(nu_imag, T_K=T)
        ke = hr.compute_eckart_kappa(V1_zpe, V2_zpe, nu_imag, T_K=T)
        prim_name, prim_k, brk, brk_note = qc.choose_primary_tunneling(nu_imag, kw, ke)

        pref = (hr.KB_J_K * T) / hr.H_J_S
        k_1M_tst = pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T))
        k_1M_prim = qc.diffusion_capped_rate(prim_k * k_1M_tst, T_K=T, molecularity=2)
        k_55_prim = k_1M_prim * BULK_WATER_M
        t_half_55 = math.log(2.0) / k_55_prim if k_55_prim > 0 else float("inf")

        k_1M_q_prim = qc.diffusion_capped_rate(prim_k * pref * math.exp(-dG_1M_q / (hr.R_KCAL_MOL_K * T)), T_K=T, molecularity=2)
        k_55_q_prim = k_1M_q_prim * BULK_WATER_M
        t_half_55_q = math.log(2.0) / k_55_q_prim if k_55_q_prim > 0 else float("inf")

        k_1M_w = qc.diffusion_capped_rate(kw * k_1M_tst, T_K=T, molecularity=2)
        t_half_55_w = math.log(2.0) / (k_1M_w * BULK_WATER_M)

        # Separated ZPE-based H/D KIE estimate (GA C3-H5 + H2O O-H vs TS; note exact complex KIE awaits RC Hessian)
        return {
            "T_K": T,
            "pKw_used": qc.water_pkw(T),
            "eps_used": float(eps_used),
            "eps_physical_ref": qc.water_dielectric_ref(T),
            "dE_el_fwd_sep_kcal_mol": round(dE_fwd_sep, 4),
            "dE_el_rev_sep_kcal_mol": round(dE_rev_sep, 4),
            "dE_el_rxn_sep_kcal_mol": round(dE_rxn_sep, 4),
            "dE_el_fwd_snapshot_TS_minus_RC_kcal_mol": round(dE_cpx_fwd_snap, 4),
            "dE_el_rxn_snapshot_PC_minus_RC_kcal_mol": round(dE_cpx_rxn_snap, 4),
            "V1_zpe_sep_kcal_mol": round(V1_zpe, 4),
            "V2_zpe_sep_kcal_mol": round(V2_zpe, 4),
            "dG_dag_1M_rrho_kcal_mol": round(dG_1M, 4),
            "dG_dag_1M_qrrho_kcal_mol": round(dG_1M_q, 4),
            "dG_rxn_sep_1M_rrho_kcal_mol": round(dG_rxn_sep, 4),
            "conc_shift_55p5M_kcal_mol": round(conc_shift, 4),
            "dG_dag_55p5M_rrho_kcal_mol": round(dG_55, 4),
            "dG_dag_55p5M_qrrho_kcal_mol": round(dG_55_q, 4),
            "kappa_wigner": round(kw, 4),
            "kappa_eckart": round(ke, 4),
            "primary_tunneling_method": prim_name,
            "primary_kappa": round(prim_k, 4),
            "eckart_breakdown": bool(brk),
            "eckart_breakdown_note": brk_note,
            "k_pseudo_55p5M_primary_s_inv": k_55_prim,
            "t_half_55p5M_primary_s": t_half_55,
            "t_half_55p5M_primary_human": hr.format_clock_time(t_half_55),
            "t_half_55p5M_wigner_s": t_half_55_w,
            "t_half_55p5M_wigner_human": hr.format_clock_time(t_half_55_w),
            "t_half_55p5M_qrrho_primary_s": t_half_55_q,
            "t_half_55p5M_qrrho_primary_human": hr.format_clock_time(t_half_55_q),
        }

    k_svp_298 = _calc_sep(298.15, ts_stat["energy_ha"], float(bm["last_energy_ha"]), float(bp["last_energy_ha"]),
                          ga_mon["opt"]["energy_ha"], ze_mon["opt"]["energy_ha"], h2o_mon["opt"]["energy_ha"], EPS_298)
    k_tz78_298 = _calc_sep(298.15, sp78_ts["energy_ha"], sp78_rc["energy_ha"], sp78_pc["energy_ha"],
                           ga_mon["sp_78p4"]["energy_ha"], ze_mon["sp_78p4"]["energy_ha"], h2o_mon["sp_78p4"]["energy_ha"], EPS_298)
    k_tz78_353 = _calc_sep(353.15, sp78_ts["energy_ha"], sp78_rc["energy_ha"], sp78_pc["energy_ha"],
                           ga_mon["sp_78p4"]["energy_ha"], ze_mon["sp_78p4"]["energy_ha"], h2o_mon["sp_78p4"]["energy_ha"], EPS_298)
    k_tz60_353 = _calc_sep(353.15, sp60_ts["energy_ha"], sp60_rc["energy_ha"], sp60_pc["energy_ha"],
                           ga_mon["sp_60p9"]["energy_ha"], ze_mon["sp_60p9"]["energy_ha"], h2o_mon["sp_60p9"]["energy_ha"], EPS_353)

    bsse_sep = round(k_tz78_298["dE_el_fwd_sep_kcal_mol"] - k_svp_298["dE_el_fwd_sep_kcal_mol"], 4)
    bsse_snap = round(k_tz78_298["dE_el_fwd_snapshot_TS_minus_RC_kcal_mol"] - k_svp_298["dE_el_fwd_snapshot_TS_minus_RC_kcal_mol"], 4)
    diel_dG = round(k_tz60_353["dG_dag_55p5M_rrho_kcal_mol"] - k_tz78_353["dG_dag_55p5M_rrho_kcal_mol"], 4)

    # Exact H/D KIE estimate from TS tunneling + mass-scaled imaginary frequency (full ZPE KIE awaits RC Hessian)
    nu_D_est = nu_imag * math.sqrt(1.007825 / 2.014102)
    kw_H = hr.compute_wigner_kappa(nu_imag, 298.15)
    kw_D = hr.compute_wigner_kappa(nu_D_est, 298.15)
    ke_H = hr.compute_eckart_kappa(k_tz78_298["V1_zpe_sep_kcal_mol"], k_tz78_298["V2_zpe_sep_kcal_mol"], nu_imag, 298.15)
    ke_D = hr.compute_eckart_kappa(k_tz78_298["V1_zpe_sep_kcal_mol"], k_tz78_298["V2_zpe_sep_kcal_mol"], nu_D_est, 298.15)

    sc_d = json.load(open(SCAN_CKPT, "r", encoding="utf-8")) if SCAN_CKPT.exists() else None
    out = {
        "schema_version": "4.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 2,
        "expert_id": "water_kinetics_physicist",
        "id": "TS_F1_enol_w1",
        "equation": "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O",
        "category": "neutral_water_bridged_glycolaldehyde_enolization",
        "method": {
            "opt_hess_irc": f"DF-{XC}/{OPT_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, g={OPT_GRID}, l={LEB_ORDER})",
            "sp_298K": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, g={SP_GRID}, l={LEB_ORDER})",
            "sp_353K_diel_check": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_353}, g={SP_GRID}, l={LEB_ORDER})",
            "symmetry": False,
            "pyscf_threads": 1,
            "shared_primitives": "src/quantum_core.py",
            "zero_fitted_rates": True,
            "zero_pkl_dependencies": True,
        },
        "status": "TS_VERIFIED_IRC_DESCENDED_PENDING_ENDPOINT_HESSIANS",
        "ts_verified": True,
        "irc_verified": False,
        "irc_directional_descent_verified": True,
        "honest_caveat": (
            "TS_F1_enol_w1 is 100% TS-verified (N_imag=1, nu*=-1236.39 cm^-1, maxF=0.01105 eV/A). "
            "Bidirectional MW-IRC descended deeply into both target valleys: "
            "minus (glycolaldehyde·H2O, -32.95 kcal/mol vs TS, C3-H5=1.097 A, H5-O8=2.262 A, bfgs#6) and "
            "plus (Z-1,2-ethenediol·H2O, -33.71 kcal/mol vs TS, C0-C3=1.343 A, C3-H5=4.013 A, H9-O1=0.994 A, bfgs#87). "
            "Final BFGS convergence to 0.008 eV/A and endpoint exact Hessians (N_imag==0) remain pending due to soft H2O rotational groove, "
            "so irc_verified=false honestly. Separated-monomer TZVP//SVP kinetics use N_imag=0 Shard C GA & Z-enediol + s4 H2O (all g=3 TZVP SPs)."
        ),
        "torsion_fix_summary": {
            "init_dihedral_deg": sc_d["init_dihedral_C0_C3_O4_H7_deg"] if sc_d else None,
            "best_scan_dihedral_deg": sc_d["best"]["dihedral_C0_C3_O4_H7_deg"] if sc_d else None,
            "delta_rot_deg": sc_d["best"]["delta_rot_deg"] if sc_d else None,
            "scan_dE_kcal_mol": sc_d["best"]["rel_kcal_mol"] if sc_d else None,
            "final_ts_dihedral_deg": ts_d.get("dihedral_C0_C3_O4_H7_deg"),
            "energy_gain_vs_s4_step12_kcal_mol": round((ts_stat["energy_ha"] - float(json.load(open(INIT_HESS_CKPT))["energy_ha"])) * hr.HA_TO_KCAL_MOL, 4),
            "min_real_freq_jump_cm1": [31.24, round(float(ts_stat["min_real_freq_cm1"]), 2)],
            "dipole_COM_jump_D": [2.420, round(float(ts_stat["dipole_com_debye"]), 3)],
            "scan_ckpt": str(SCAN_CKPT.relative_to(REPO_ROOT)),
        },
        "ts": s4._serialize_stationary(ts_stat, include_hess=False),
        "pure_json_ts_checkpoint": str(TS_CKPT.relative_to(REPO_ROOT)),
        "native_thermo_crosscheck_ts_298K": tx_ts,
        "irc_branch_snapshots": {
            "minus_RC_glycolaldehyde_w1": {
                "ckpt": str(IRC_MINUS_CKPT.relative_to(REPO_ROOT)),
                "mw_sd_steps": bm["mw_sd_steps"], "bfgs_steps": bm["bfgs_steps"],
                "converged": bm["converged"], "hess_verified": bm["hess_verified"],
                "energy_svp_ha": bm["last_energy_ha"],
                "rel_TS_svp_kcal_mol": round((bm["last_energy_ha"] - ts_stat["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
                "max_force_eV_A": bm["last_max_force_eV_A"],
                "fragments": rc_frags, "key_distances_A": d_rc,
                "sp_tzvp_eps78p4": sp78_rc, "sp_tzvp_eps60p9": sp60_rc,
            },
            "plus_PC_Z_enediol_w1": {
                "ckpt": str(IRC_PLUS_CKPT.relative_to(REPO_ROOT)),
                "mw_sd_steps": bp["mw_sd_steps"], "bfgs_steps": bp["bfgs_steps"],
                "converged": bp["converged"], "hess_verified": bp["hess_verified"],
                "energy_svp_ha": bp["last_energy_ha"],
                "rel_TS_svp_kcal_mol": round((bp["last_energy_ha"] - ts_stat["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
                "max_force_eV_A": bp["last_max_force_eV_A"],
                "fragments": pc_frags, "key_distances_A": d_pc,
                "sp_tzvp_eps78p4": sp78_pc, "sp_tzvp_eps60p9": sp60_pc,
            },
        },
        "monomers_matched": {
            "glycolaldehyde": {"sigma": 1, "sp_78p4": ga_mon["sp_78p4"], "sp_60p9": ga_mon["sp_60p9"],
                               "grid3_minus_shardc_grid2_kcal_mol": ga_mon["grid3_minus_shardc_grid2_eps78p4_kcal_mol"],
                               "min_real_freq_cm1": ga_mon["opt"]["min_real_freq_cm1"], "n_imag": 0},
            "Z_enediol": {"sigma": 1, "sp_78p4": ze_mon["sp_78p4"], "sp_60p9": ze_mon["sp_60p9"],
                          "grid3_minus_shardc_grid2_kcal_mol": ze_mon["grid3_minus_shardc_grid2_eps78p4_kcal_mol"],
                          "min_real_freq_cm1": ze_mon["opt"]["min_real_freq_cm1"], "n_imag": 0},
            "H2O": {"sigma": 2, "sp_78p4": h2o_mon["sp_78p4"], "sp_60p9": h2o_mon["sp_60p9"],
                    "min_real_freq_cm1": h2o_mon["opt"]["min_real_freq_cm1"], "n_imag": 0},
        },
        "sp_tzvp_ts": {"eps78p4": sp78_ts, "eps60p9": sp60_ts},
        "bsse_svp_to_tzvp_audit": {
            "bsse_jump_sep_tzvp_minus_svp_kcal_mol": bsse_sep,
            "bsse_jump_snapshot_TS_minus_RC_tzvp_minus_svp_kcal_mol": bsse_snap,
        },
        "dielectric_sensitivity_353K": {
            "eps_ref_298K": EPS_298, "eps_phys_353K": EPS_353,
            "dG_dag_55p5M_353K_eps78p4": k_tz78_353["dG_dag_55p5M_rrho_kcal_mol"],
            "dG_dag_55p5M_353K_eps60p9": k_tz60_353["dG_dag_55p5M_rrho_kcal_mol"],
            "ddG_dag_55p5M_60p9_minus_78p4_kcal_mol": diel_dG,
            "t_half_55p5M_353K_eps78p4": k_tz78_353["t_half_55p5M_primary_human"],
            "t_half_55p5M_353K_eps60p9": k_tz60_353["t_half_55p5M_primary_human"],
        },
        "kinetics_separated_multimolecular": {
            "svp_eps78p4_298p15K": k_svp_298,
            "tzvp_eps78p4_298p15K": k_tz78_298,
            "tzvp_eps78p4_353p15K": k_tz78_353,
            "tzvp_eps60p9_353p15K": k_tz60_353,
        },
        "kie_tunneling_only_estimate_298K": {
            "note": "Tunneling-ratio estimate from mass-scaled nu*(H->D) pending exact RC Hessian for full Bigeleisen-Mayer ZPE KIE.",
            "nu_H_cm1": round(nu_imag, 2), "nu_D_est_cm1": round(nu_D_est, 2),
            "kappa_wigner_H": round(kw_H, 4), "kappa_wigner_D": round(kw_D, 4),
            "KIE_wigner_tunnel_ratio": round(kw_H / kw_D, 4),
            "kappa_eckart_H": round(ke_H, 4), "kappa_eckart_D": round(ke_D, 4),
            "KIE_eckart_tunnel_ratio": round(ke_H / ke_D, 4),
        },
        "xyz_blocks": {
            "ts": s4._build_xyz(F1_SYMS, ts_stat["coords_ang"], f"TS_F1_enol_w1 TS {OPT_BASIS} nu*={ts_stat['imag_freq_cm1']:.2f}cm-1 E={ts_stat['energy_ha']:.6f}"),
            "rc_snapshot": s4._build_xyz(F1_SYMS, rc_coords, f"TS_F1_enol_w1 RC_snap bfgs#6 E={bm['last_energy_ha']:.6f}"),
            "pc_snapshot": s4._build_xyz(F1_SYMS, pc_coords, f"TS_F1_enol_w1 PC_snap bfgs#87 E={bp['last_energy_ha']:.6f}"),
        },
        "wall_s_provisional_tzvp": round(time.time() - t0, 2),
    }
    s4._save_json(OUTPUT_JSON, out)
    _log(
        f"[PROV_TZVP DONE] dG‡(55.5M,298)={k_tz78_298['dG_dag_55p5M_rrho_kcal_mol']:.3f} kcal (t1/2={k_tz78_298['t_half_55p5M_primary_human']}), "
        f"dG‡(55.5M,353,eps60.9)={k_tz60_353['dG_dag_55p5M_rrho_kcal_mol']:.3f} kcal (t1/2={k_tz60_353['t_half_55p5M_primary_human']}), "
        f"dG_rxn_sep(298)={k_tz78_298['dG_rxn_sep_1M_rrho_kcal_mol']:.3f} kcal, BSSE_sep={bsse_sep:+.3f}, BSSE_snap={bsse_snap:+.3f}, "
        f"diel_dG={diel_dG:+.4f}, tx_ts_diff={tx_ts['diff_hr_minus_native_kcal_mol']:+.4f}, wall={out['wall_s_provisional_tzvp']:.1f}s"
    )
    return out


def _write_partial_output(note: str) -> None:
    """Persist honest partial JSON if IRC hasn't completed yet."""
    ts_d = json.load(open(TS_CKPT, "r", encoding="utf-8")) if TS_CKPT.exists() else None
    sc_d = json.load(open(SCAN_CKPT, "r", encoding="utf-8")) if SCAN_CKPT.exists() else None
    bp = json.load(open(IRC_PLUS_CKPT, "r", encoding="utf-8")) if IRC_PLUS_CKPT.exists() else None
    bm = json.load(open(IRC_MINUS_CKPT, "r", encoding="utf-8")) if IRC_MINUS_CKPT.exists() else None
    out = {
        "schema_version": "4.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 2,
        "expert_id": "water_kinetics_physicist",
        "id": "TS_F1_enol_w1",
        "equation": "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O",
        "status": "PARTIAL_CHECKPOINT",
        "note": note,
        "ts_verified": bool(ts_d and ts_d.get("ts_verified")),
        "irc_verified": False,
        "torsion_fix_summary": {
            "init_dihedral_deg": sc_d["init_dihedral_C0_C3_O4_H7_deg"] if sc_d else None,
            "best_scan_dihedral_deg": sc_d["best"]["dihedral_C0_C3_O4_H7_deg"] if sc_d else None,
            "delta_rot_deg": sc_d["best"]["delta_rot_deg"] if sc_d else None,
            "scan_dE_kcal_mol": sc_d["best"]["rel_kcal_mol"] if sc_d else None,
            "final_ts_dihedral_deg": ts_d.get("dihedral_C0_C3_O4_H7_deg") if ts_d else None,
        },
        "ts": {k: v for k, v in ts_d.items() if k != "hessian_ha_bohr2"} if ts_d else None,
        "irc_plus_status": {k: bp.get(k) for k in ("converged", "hess_verified", "mw_sd_steps", "bfgs_steps", "last_energy_ha", "last_max_force_eV_A", "cutoff_reason")} if bp else None,
        "irc_minus_status": {k: bm.get(k) for k in ("converged", "hess_verified", "mw_sd_steps", "bfgs_steps", "last_energy_ha", "last_max_force_eV_A", "cutoff_reason")} if bm else None,
        "pure_json_ts_checkpoint": str(TS_CKPT.relative_to(REPO_ROOT)) if TS_CKPT.exists() else None,
    }
    s4._save_json(OUTPUT_JSON, out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["torsion_scan", "prfo", "hess", "irc_plus", "irc_minus", "sp_kinetics", "provisional_tzvp", "write_partial"])
    parser.add_argument("--step-deg", type=float, default=30.0)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-step-A", type=float, default=0.045)
    parser.add_argument("--budget-min", type=float, default=8.6)
    parser.add_argument("--delta-A", type=float, default=0.09)
    parser.add_argument("--bfgs-max-steps", type=int, default=40)
    parser.add_argument("--from-ts-ckpt", action="store_true")
    parser.add_argument("--allow-unconverged", action="store_true")
    parser.add_argument("--note", default="Checkpointed cleanly")
    args = parser.parse_args()

    budget_s = float(args.budget_min) * 60.0
    if args.stage == "torsion_scan":
        stage_torsion_scan(step_deg=args.step_deg)
    elif args.stage == "prfo":
        stage_prfo(max_steps=args.max_steps, max_step_A=args.max_step_A, budget_s=budget_s, from_ts_ckpt=args.from_ts_ckpt)
    elif args.stage == "hess":
        stage_hess(allow_unconverged=args.allow_unconverged)
    elif args.stage == "irc_plus":
        stage_irc_branch("plus", +1.0, budget_s=budget_s, delta_A=args.delta_A, bfgs_max_steps=args.bfgs_max_steps)
    elif args.stage == "irc_minus":
        stage_irc_branch("minus", -1.0, budget_s=budget_s, delta_A=args.delta_A, bfgs_max_steps=args.bfgs_max_steps)
    elif args.stage == "sp_kinetics":
        stage_sp_kinetics()
    elif args.stage == "provisional_tzvp":
        stage_provisional_tzvp()
    elif args.stage == "write_partial":
        _write_partial_output(args.note)


if __name__ == "__main__":
    main()
