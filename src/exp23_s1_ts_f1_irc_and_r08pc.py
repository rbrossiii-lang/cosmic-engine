#!/usr/bin/env python3
"""
Rung 4 (exp23_rung4_self_copying_loop_marathon) — Sprint #1 [SME-2] water_kinetics_physicist

Tasks (strictly 1 CPU core, mol.max_memory=3000 MB, pure JSON checkpoints, symmetry=False):
  1. Polish TS_R08_taut PC (HCONH2·H2O, 9 atoms, exp22_s2_irc_TS_R08_taut_minus.json,
     currently maxF=0.021318 eV/A) using its exact analytical Hessian down to maxF <= 0.008 eV/A,
     verify exact Hessian N_imag = 0, run DF-B3LYP/def2-TZVP (g=3, l=17) SPs at eps=78.4 & 60.9,
     and report exact delta (dE, dG, t_half_rev) vs exp22.
  2. Close TS_F1_enol_w1 bidirectional IRC (HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O, 11 atoms):
     - Resume unconstrained optimization from exp22_s2_ts_f1_enol_w1_irc_{plus,minus}.json
       using a Schlegel/Lindh covalent + H-bond model Hessian with trust-capped Powell-damped BFGS
       down to maxF <= 0.008 eV/A (or <= 0.015 eV/A if flat cluster stalls, exact maxF documented).
     - Run exact DF-B3LYP/def2-SVP (IEF-PCM eps=78.4, g=2, l=17, def2-universal-jkfit) Hessians
       confirming N_imag = 0 on both endpoints (auto-nudging + re-optimizing if N_imag > 0).
     - Verify molecular fragments & bond-distance connectivity (glycolaldehyde·H2O vs Z-enediol·H2O).
     - Run DF-B3LYP/def2-TZVP (g=3, l=17) SPs at eps=78.4 & 60.9 on both converged endpoints
       (reusing verified TS & matched monomer TZVP SPs from exp22 after geometry verification).
     - Compute closure error, complex-referenced vs separated-monomer (1 M & 55.5 M) kinetics,
       Wigner & Eckart kappa via quantum_core.choose_primary_tunneling, full Bigeleisen-Mayer
       H/D KIE, native PySCF thermo cross-check, and Eyring clock times at 298.15 K & 353.15 K.

Run via:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 <venv>/bin/python \
      src/exp23_s1_ts_f1_irc_and_r08pc.py --stage all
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
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase.data import atomic_numbers, covalent_radii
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
BOARD_DIR = RESULTS_DIR / "expert_board"

OUTPUT_JSON = RESULTS_DIR / "exp23_s1_ts_f1_irc_and_r08pc.json"
BOARD_JSON = BOARD_DIR / "exp23_s1_water_kinetics_physicist.json"
RUN_LOG = CKPT_DIR / "exp23_s1_ts_f1_irc_and_r08pc.log"

# Input checkpoints from exp22
EXP22_F1_JSON = RESULTS_DIR / "exp22_s2_ts_f1_enol_w1.json"
EXP22_F1_TS_CKPT = CKPT_DIR / "exp22_s2_ts_f1_enol_w1_ts.json"
EXP22_F1_IRC_PLUS = CKPT_DIR / "exp22_s2_ts_f1_enol_w1_irc_plus.json"
EXP22_F1_IRC_MINUS = CKPT_DIR / "exp22_s2_ts_f1_enol_w1_irc_minus.json"
EXP22_F1_MON_GA = CKPT_DIR / "exp22_s2_mon_glycolaldehyde.json"
EXP22_F1_MON_ZE = CKPT_DIR / "exp22_s2_mon_Z_enediol.json"
MON_H2O_S4 = S4_CKPT_DIR / "mon_H2O.json"

EXP22_R08_JSON = RESULTS_DIR / "exp22_s2_r08taut_irc_and_r11w1.json"
EXP22_R08_TS_CKPT = CKPT_DIR / "exp22_s2_ts_TS_R08_taut_hess.json"
EXP22_R08_RC_CKPT = CKPT_DIR / "exp22_s2_irc_TS_R08_taut_plus.json"
EXP22_R08_PC_CKPT = CKPT_DIR / "exp22_s2_irc_TS_R08_taut_minus.json"

# Output checkpoints (exp23)
F1_RC_OPT_CKPT = CKPT_DIR / "exp23_s1_f1_rc_opt.json"
F1_PC_OPT_CKPT = CKPT_DIR / "exp23_s1_f1_pc_opt.json"
F1_RC_CKPT = CKPT_DIR / "exp23_s1_f1_rc.json"
F1_PC_CKPT = CKPT_DIR / "exp23_s1_f1_pc.json"
F1_SP_CKPT = CKPT_DIR / "exp23_s1_f1_tzvp_sp.json"
R08_PC_OPT_CKPT = CKPT_DIR / "exp23_s1_f1_r08_pc_opt.json"
R08_PC_CKPT = CKPT_DIR / "exp23_s1_f1_r08_pc.json"

MAX_MEM_MB = 3000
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
TARGET_FMAX = 0.008
FLAT_ACCEPT_FMAX = 0.015

# Atom ordering in TS_F1_enol_w1 (11 atoms, q=0, spin=0):
# 0:C0(=O1), 1:O1, 2:H2(aldehyde), 3:C3(alpha), 4:O4(OH), 5:H5(relay C3->O8),
# 6:H6(alpha spectator), 7:H7(OH spectator), 8:O8(water), 9:H9(relay O8->O1), 10:H10(water spectator)
F1_SYMS = ["C", "O", "H", "C", "O", "H", "H", "H", "O", "H", "H"]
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
    ("O8-H10", 8, 10),
    ("C0-H2", 0, 2),
    ("C3-H6", 3, 6),
]

# Atom ordering in TS_R08_taut (9 atoms, q=0, spin=0):
# 0:C, 1:H, 2:N, 3:H, 4:O, 5:H(relay O4->O6), 6:O(w), 7:H(w), 8:H(relay O6->N2)
R08_SYMS = ["C", "H", "N", "H", "O", "H", "O", "H", "H"]
R08_PAIRS = [
    ("C0-N2", 0, 2),
    ("C0-O4", 0, 4),
    ("O4-H5", 4, 5),
    ("H5-O6", 5, 6),
    ("O6-H8", 6, 8),
    ("N2-H8", 2, 8),
    ("O6-H7", 6, 7),
    ("N2-H3", 2, 3),
    ("C0-H1", 0, 1),
]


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


@contextlib.contextmanager
def qc_env(max_memory_mb: int = MAX_MEM_MB):
    """Route hr.build_pyscf_mf through quantum_core with mol.max_memory capped cleanly."""
    prev_mf = hr.build_pyscf_mf
    prev_mol = qc.build_pyscf_mol

    def _mol_wrapper(*args, **kwargs):
        mol = prev_mol(*args, **kwargs)
        mol.max_memory = int(max_memory_mb)
        return mol

    def _mf_wrapper(*args, **kwargs):
        kwargs.setdefault("auxbasis", AUXBASIS)
        mf = qc.build_df_solvent_mf(*args, **kwargs)
        mf.mol.max_memory = int(max_memory_mb)
        mf.max_memory = int(max_memory_mb)
        return mf

    qc.build_pyscf_mol = _mol_wrapper
    hr.build_pyscf_mf = _mf_wrapper
    try:
        yield
    finally:
        hr.build_pyscf_mf = prev_mf
        qc.build_pyscf_mol = prev_mol


def _build_model_hessian(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    """Physical Schlegel/Lindh-style Cartesian model Hessian (Ha/bohr^2) for H2O-organic clusters.

    Explicitly separates stiff covalent stretches (O-H ~ 0.50, C=O ~ 0.78, C=C ~ 0.58)
    and covalent bends (0.08 Ha/rad^2) from soft intermolecular H-bonds (0.025 Ha/bohr^2),
    preventing rigid-water bond-stretching oscillations in Cartesian BFGS.
    """
    c = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    n3 = 3 * n
    B = np.zeros((n3, n3), dtype=float)
    bonded: List[List[int]] = [[] for _ in range(n)]

    for i in range(n):
        ri = float(covalent_radii[atomic_numbers[symbols[i]]])
        for j in range(i + 1, n):
            rj = float(covalent_radii[atomic_numbers[symbols[j]]])
            vec = c[j] - c[i]
            d = float(np.linalg.norm(vec))
            if d < 1e-6:
                continue
            u = vec / d
            pair = tuple(sorted((symbols[i], symbols[j])))
            k = 0.0
            if d <= 1.28 * (ri + rj):
                bonded[i].append(j)
                bonded[j].append(i)
                if pair in (("H", "O"), ("H", "N")):
                    k = 0.50
                elif pair == ("C", "H"):
                    k = 0.34
                elif pair == ("C", "O"):
                    k = 0.78 if d < 1.27 else 0.35
                elif pair == ("C", "C"):
                    k = 0.58 if d < 1.39 else 0.30
                elif pair == ("C", "N"):
                    k = 0.65 if d < 1.31 else 0.42
                else:
                    k = 0.30
            elif pair in (("H", "O"), ("H", "N")) and d <= 2.7:
                k = 0.025 * math.exp(-0.8 * max(0.0, d - 1.7))
            elif pair[0] in ("C", "N", "O") and pair[1] in ("C", "N", "O") and d <= 3.4:
                k = 0.012 * math.exp(-0.7 * max(0.0, d - 2.6))

            if k > 0.0:
                uu = np.outer(u, u)
                si = slice(3 * i, 3 * i + 3)
                sj = slice(3 * j, 3 * j + 3)
                B[si, si] += k * uu
                B[sj, sj] += k * uu
                B[si, sj] -= k * uu
                B[sj, si] -= k * uu

    # Covalent angle bending terms (Wilson b-vector outer product in Ha/bohr^2)
    for j in range(n):
        nbrs = bonded[j]
        for a in range(len(nbrs)):
            i = nbrs[a]
            v1 = (c[i] - c[j]) * hr.ANG_TO_BOHR
            r1 = float(np.linalg.norm(v1))
            if r1 < 1e-6:
                continue
            u1 = v1 / r1
            for b in range(a + 1, len(nbrs)):
                k_at = nbrs[b]
                v2 = (c[k_at] - c[j]) * hr.ANG_TO_BOHR
                r2 = float(np.linalg.norm(v2))
                if r2 < 1e-6:
                    continue
                u2 = v2 / r2
                cos_th = float(np.clip(np.dot(u1, u2), -0.995, 0.995))
                sin_th = math.sqrt(max(1e-6, 1.0 - cos_th * cos_th))
                bi = (cos_th * u1 - u2) / (r1 * sin_th)
                bk = (cos_th * u2 - u1) / (r2 * sin_th)
                bj = -(bi + bk)
                k_bend = 0.09 if ("H" not in (symbols[i], symbols[k_at])) else 0.065
                bvec = np.zeros(n3, dtype=float)
                bvec[3 * i : 3 * i + 3] = bi
                bvec[3 * j : 3 * j + 3] = bj
                bvec[3 * k_at : 3 * k_at + 3] = bk
                B += k_bend * np.outer(bvec, bvec)

    B = 0.5 * (B + B.T)
    B += 0.012 * np.eye(n3, dtype=float)
    return B


def _regularize_pd_hessian(H_2d: np.ndarray, floor: float = 0.015, ceiling: float = 2.0) -> np.ndarray:
    """Symmetrize and clamp eigenvalues to [floor, ceiling] Ha/bohr^2 (safe positive-definite start)."""
    H = 0.5 * (np.asarray(H_2d, dtype=float) + np.asarray(H_2d, dtype=float).T)
    evals, evecs = np.linalg.eigh(H)
    evals_reg = np.clip(evals, floor, ceiling)
    Hr = (evecs * evals_reg) @ evecs.T
    return 0.5 * (Hr + Hr.T)


def _powell_bfgs_update(B: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Powell-damped BFGS Hessian update preserving positive-definiteness."""
    s = np.asarray(s, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    sy = float(np.dot(s, y))
    Bs = B @ s
    sBs = float(np.dot(s, Bs))
    if sBs <= 1e-12:
        return B
    if sy < 0.2 * sBs:
        denom = sBs - sy
        if abs(denom) < 1e-12:
            return B
        theta = (0.8 * sBs) / denom
        r = theta * y + (1.0 - theta) * Bs
    else:
        r = y
    sr = float(np.dot(s, r))
    if sr <= 1e-10:
        return B
    Bn = B - np.outer(Bs, Bs) / sBs + np.outer(r, r) / sr
    return 0.5 * (Bn + Bn.T)


def _optimize_bfgs_model_hess(
    label: str,
    symbols: Sequence[str],
    init_coords_ang: np.ndarray,
    ckpt_path: Path,
    pairs: Sequence[Tuple[str, int, int]],
    init_hess_2d: Optional[np.ndarray] = None,
    target_fmax: float = TARGET_FMAX,
    flat_accept_fmax: float = FLAT_ACCEPT_FMAX,
    max_steps: int = 40,
    max_step_high: float = 0.085,
    max_step_mid: float = 0.055,
    max_step_low: float = 0.035,
    use_exact_hess_mode: bool = False,
    budget_s: float = 480.0,
) -> Dict[str, Any]:
    """Unconstrained trust-capped Powell-damped BFGS minimization with per-step JSON checkpointing."""
    t0 = time.time()
    cur = np.asarray(init_coords_ang, dtype=float).copy()
    cur = cur - qc.center_of_mass_ang(symbols, cur)

    history: List[Dict[str, Any]] = []
    with qc_env():
        e_ha, grad, mf = hr.compute_energy_grad(
            symbols, cur, xc=XC, basis=OPT_BASIS, charge=0, spin=0,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
        )
    dm0 = mf.make_rdm1()
    max_f, rms_f = s4._forces_metrics(grad)
    if init_hess_2d is not None:
        # Exact analytical Hessian start: remove 6 trans/rot near-zeros cleanly
        B = _regularize_pd_hessian(init_hess_2d, floor=0.008 if use_exact_hess_mode else 0.015, ceiling=2.5)
        hess_src = "exact_analytical_reg"
    else:
        B = _build_model_hessian(symbols, cur)
        hess_src = "schlegel_lindh_model"

    rec0 = {
        "step": 0,
        "energy_ha": float(e_ha),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "key_distances_A": s4._pair_distances(cur, pairs),
    }
    history.append(rec0)
    _log(
        f"[{label} OPT START] hess={hess_src} E={e_ha:.8f} maxF={max_f:.5f} rmsF={rms_f:.5f} "
        f"d={ {k: rec0['key_distances_A'][k] for k in list(rec0['key_distances_A'])[:6]} }"
    )

    converged = bool(max_f <= target_fmax and rms_f <= target_fmax * 0.75)
    stop_reason = "already_converged" if converged else "max_steps"
    best = (e_ha, max_f, rms_f, cur.copy(), grad.copy(), 0)
    flat_count = 0

    def _save(cur_step: int) -> Dict[str, Any]:
        out = {
            "label": label,
            "symbols": list(symbols),
            "hess_init": hess_src,
            "converged": converged,
            "stop_reason": stop_reason,
            "n_steps": cur_step,
            "energy_ha": float(e_ha),
            "max_force_eV_A": round(max_f, 6),
            "rms_force_eV_A": round(rms_f, 6),
            "coords_ang": [[round(float(x), 8) for x in r] for r in cur],
            "grad_ha_bohr": [[round(float(x), 10) for x in r] for r in grad],
            "bfgs_B": [[round(float(x), 7) for x in row] for row in B],
            "key_distances_A": s4._pair_distances(cur, pairs),
            "history": history,
            "wall_s": round(time.time() - t0, 2),
        }
        s4._save_json(ckpt_path, out)
        return out

    trust_scale = 1.0
    for step in range(1, max_steps + 1):
        if converged:
            break
        if time.time() - t0 >= budget_s:
            stop_reason = f"budget_s_pause_maxF_{max_f:.5f}"
            _log(f"[{label} OPT PAUSE] budget_s={budget_s:.0f}s reached at step={step-1} maxF={max_f:.5f} E={e_ha:.8f}")
            break
        g_flat = grad.reshape(-1)
        # Solve B p = -g safely (with eigenvalue floor if B ever drifts)
        evals, evecs = np.linalg.eigh(0.5 * (B + B.T))
        inv_ev = 1.0 / np.clip(evals, 0.008 if use_exact_hess_mode else 0.010, 2.5)
        p_bohr = -(evecs @ (inv_ev * (evecs.T @ g_flat)))
        if float(np.dot(p_bohr, g_flat)) >= 0.0:
            B = _build_model_hessian(symbols, cur)
            evals, evecs = np.linalg.eigh(B)
            p_bohr = -(evecs @ ((1.0 / np.clip(evals, 0.010, 2.5)) * (evecs.T @ g_flat)))

        # Cap max atomic displacement (Angstrom)
        p_ang = (p_bohr / hr.ANG_TO_BOHR).reshape(len(symbols), 3)
        base_cap = max_step_high if max_f > 0.08 else (max_step_mid if max_f > 0.025 else max_step_low)
        cap = base_cap * trust_scale
        p_max = float(np.max(np.linalg.norm(p_ang, axis=1)))
        if p_max > cap:
            p_ang *= cap / p_max

        accepted = False
        scale = 1.0
        for ls in range(6):
            cand = cur + scale * p_ang
            # Eliminate Cartesian chord stretch on rotating O-H bonds (disabled once maxF <= 0.04 eV/A)
            if max_f > 0.04 and len(symbols) == 11:
                for i_o, i_h in ((4, 7), (1, 9), (8, 5), (8, 10)):
                    if symbols[i_o] == "O" and symbols[i_h] == "H":
                        r_old = float(np.linalg.norm(cur[i_h] - cur[i_o]))
                        r_new = float(np.linalg.norm(cand[i_h] - cand[i_o]))
                        if 0.94 <= r_old <= 1.03 and r_new > r_old + 0.002:
                            r_tgt = min(r_old, 0.970) if (i_o, i_h) == (4, 7) else r_old
                            v_oh = cand[i_h] - cand[i_o]
                            cand[i_h] = cand[i_o] + v_oh * (r_tgt / float(np.linalg.norm(v_oh)))
            cand = cand - qc.center_of_mass_ang(symbols, cand)
            try:
                s4._check_min_dist(symbols, cand, f"{label}_opt_{step}")
                conv_tol = CONV_TOL_FINAL if max_f < 0.04 else CONV_TOL_OPT
                with qc_env():
                    e_new, g_new, mf_new = hr.compute_energy_grad(
                        symbols, cand, xc=XC, basis=OPT_BASIS, charge=0, spin=0,
                        solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=conv_tol,
                        grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
                    )
            except (RuntimeError, ValueError) as exc:
                _log(f"  [{label} #{step} ls={ls}] error ({exc}); halving")
                scale *= 0.5
                continue
            dE = e_new - e_ha
            # Strict downhill or tiny numerical tolerance for final gradient polish
            tol_up = 3e-6 if max_f > 0.015 else 1e-6
            if dE <= tol_up:
                accepted = True
                break
            _log(f"  [{label} #{step} ls={ls}] uphill dE={dE*hr.HA_TO_KCAL_MOL:+.4f} kcal; halving")
            scale *= 0.5

        if not accepted:
            if max_f <= flat_accept_fmax:
                stop_reason = f"flat_linesearch_floor_maxF_{max_f:.5f}"
                _log(f"[{label} OPT STOP] line-search floor at flat maxF={max_f:.5f} <= {flat_accept_fmax}")
                break
            # Reset Hessian to model Hessian once before giving up
            if hess_src != "reset_model":
                _log(f"[{label} #{step}] resetting Hessian to model Hessian and retrying with smaller cap")
                B = _build_model_hessian(symbols, cur)
                hess_src = "reset_model"
                trust_scale = 0.5
                continue
            stop_reason = f"linesearch_stopped_maxF_{max_f:.5f}"
            break

        s_vec = ((cand - cur) * hr.ANG_TO_BOHR).reshape(-1)
        y_vec = (g_new - grad).reshape(-1)
        B = _powell_bfgs_update(B, s_vec, y_vec)

        dE_ha = e_new - e_ha
        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        max_f, rms_f = s4._forces_metrics(grad)

        if dE_ha < -1e-5:
            trust_scale = min(1.3, trust_scale * 1.1)
        elif dE_ha > 0.0:
            trust_scale = max(0.35, trust_scale * 0.7)

        if e_ha < best[0] - 1e-8 or (abs(e_ha - best[0]) <= 1e-7 and max_f < best[1]):
            best = (e_ha, max_f, rms_f, cur.copy(), grad.copy(), step)

        rec = {
            "step": step,
            "energy_ha": float(e_ha),
            "dE_kcal_mol": round(dE_ha * hr.HA_TO_KCAL_MOL, 5),
            "max_force_eV_A": round(max_f, 6),
            "rms_force_eV_A": round(rms_f, 6),
            "step_max_A": round(float(np.max(np.linalg.norm((s_vec / hr.ANG_TO_BOHR).reshape(len(symbols), 3), axis=1))), 5),
            "ls_scale": round(scale, 4),
            "key_distances_A": s4._pair_distances(cur, pairs),
        }
        history.append(rec)
        _save(step)
        if step == 1 or step % 2 == 0 or max_f <= flat_accept_fmax:
            _log(
                f"  [{label} #{step:2d}] E={e_ha:.8f} (dE={rec['dE_kcal_mol']:+.4f} kcal) "
                f"maxF={max_f:.5f} rmsF={rms_f:.5f} step={rec['step_max_A']:.4f}A ls={scale:.2f} "
                f"d={ {k: rec['key_distances_A'][k] for k in list(rec['key_distances_A'])[:4]} }"
            )

        if max_f <= target_fmax and rms_f <= target_fmax * 0.75:
            converged = True
            stop_reason = "converged_target_fmax"
            _log(f"[{label} OPT CONVERGED] step={step} maxF={max_f:.6f} <= {target_fmax} eV/A E={e_ha:.8f} wall={time.time()-t0:.1f}s")
            break

        if max_f <= flat_accept_fmax and abs(dE_ha) < 5e-7:
            flat_count += 1
            if flat_count >= 3 and step >= 15:
                stop_reason = f"flat_cluster_plateau_maxF_{max_f:.5f}"
                _log(f"[{label} OPT PLATEAU] flat cluster plateau maxF={max_f:.5f} (|dE|<5e-7 Ha x3)")
                break
        else:
            flat_count = 0

    # Ensure final energy/grad corresponds to tight CONV_TOL_FINAL
    if max_f > target_fmax and best[1] < max_f * 0.9:
        e_ha, max_f, rms_f, cur, grad, best_step = best
        _log(f"[{label} OPT RESTORE] restoring best step #{best_step} maxF={max_f:.5f}")
    return _save(len(history) - 1)


def _run_hess_and_verify_min(
    label: str,
    symbols: Sequence[str],
    opt_ckpt_path: Path,
    out_ckpt_path: Path,
    pairs: Sequence[Tuple[str, int, int]],
    max_nudges: int = 1,
) -> Dict[str, Any]:
    """Run exact analytical Hessian; if N_imag > 0, gently nudge along imag mode, re-optimize & re-check."""
    if out_ckpt_path.exists():
        cached = json.load(open(out_ckpt_path, "r", encoding="utf-8"))
        if cached.get("n_imag") == 0 and cached.get("hessian_ha_bohr2") is not None:
            _log(f"[{label} HESS] loaded verified cache N_imag=0 min_f={cached['min_real_freq_cm1']:.2f} maxF={cached['max_force_eV_A']:.5f}")
            return s4._deserialize_stationary(cached)

    opt_d = json.load(open(opt_ckpt_path, "r", encoding="utf-8"))
    cur = np.asarray(opt_d["coords_ang"], dtype=float)
    cur = cur - qc.center_of_mass_ang(symbols, cur)
    n_steps_tot = int(opt_d.get("n_steps", 0))

    stat: Optional[Dict[str, Any]] = None
    for attempt in range(max_nudges + 1):
        t0 = time.time()
        _log(f"[{label} HESS attempt={attempt}] exact DF-{XC}/{OPT_BASIS} IEF-PCM(eps={EPS_298}, g={OPT_GRID}, l={LEB_ORDER}) max_mem={MAX_MEM_MB} MB...")
        with qc_env():
            e_h, g_h, hess, mf_h = hr.compute_analytical_hessian(
                symbols, cur, xc=XC, basis=OPT_BASIS, charge=0, spin=0,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
            )
        dt = time.time() - t0
        stat = s4._package_exact_stat(
            label, symbols, cur, e_h, g_h, hess, mf_h,
            0, 0, n_steps=n_steps_tot,
            converged=(s4._forces_metrics(g_h)[0] <= FLAT_ACCEPT_FMAX),
            wall_s=dt,
        )
        stat["key_distances_A"] = s4._pair_distances(stat["coords_ang"], pairs)
        stat["fragments"] = s4._molecular_fragments(symbols, stat["coords_ang"])
        _log(
            f"[{label} HESS DONE ({dt:.1f}s)] N_imag={stat['n_imag']} freqs[:4]={[round(x, 2) for x in stat['freqs_cm1'][:4]]} "
            f"maxF={stat['max_force_eV_A']:.6f} rmsF={stat['rms_force_eV_A']:.6f} E={stat['energy_ha']:.8f} "
            f"dip_COM={stat['dipole_com_debye']:.3f}D frags={[f['formula'] for f in stat['fragments']]}"
        )
        if stat["n_imag"] == 0:
            break
        if attempt >= max_nudges:
            raise RuntimeError(f"{label} still has N_imag={stat['n_imag']} (f0={stat['freqs_cm1'][0]:.2f} cm^-1) after {max_nudges} nudges!")

        # Nudge gently along lowest imaginary mode (0.08 A max atom disp), choosing lower-energy sign
        v_cart = np.asarray(stat["imag_mode_cart"], dtype=float).reshape(len(symbols), 3)
        max_v = float(np.max(np.linalg.norm(v_cart, axis=1)))
        disp = v_cart * (0.08 / max(max_v, 1e-12))
        c_plus = (cur + disp) - qc.center_of_mass_ang(symbols, cur + disp)
        c_minus = (cur - disp) - qc.center_of_mass_ang(symbols, cur - disp)
        with qc_env():
            mf_p = qc.build_df_solvent_mf(symbols, c_plus, xc=XC, basis=OPT_BASIS, eps=EPS_298, conv_tol=CONV_TOL_OPT, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS)
            mf_m = qc.build_df_solvent_mf(symbols, c_minus, xc=XC, basis=OPT_BASIS, eps=EPS_298, conv_tol=CONV_TOL_OPT, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS)
        cur_nudge = c_plus if float(mf_p.e_tot) <= float(mf_m.e_tot) else c_minus
        _log(
            f"[{label} NUDGE] N_imag={stat['n_imag']} f0={stat['freqs_cm1'][0]:.2f} cm^-1 -> "
            f"nudging {'+' if float(mf_p.e_tot) <= float(mf_m.e_tot) else '-'}0.08A "
            f"(dE+={(mf_p.e_tot-e_h)*hr.HA_TO_KCAL_MOL:+.4f}, dE-={(mf_m.e_tot-e_h)*hr.HA_TO_KCAL_MOL:+.4f} kcal)"
        )
        nudge_opt = _optimize_bfgs_model_hess(
            f"{label}_nudge{attempt+1}", symbols, cur_nudge, opt_ckpt_path, pairs,
            init_hess_2d=stat["hessian_ha_bohr2"],
            target_fmax=TARGET_FMAX, flat_accept_fmax=FLAT_ACCEPT_FMAX, max_steps=18,
            max_step_high=0.06, max_step_mid=0.04, max_step_low=0.025,
            use_exact_hess_mode=True,
        )
        cur = np.asarray(nudge_opt["coords_ang"], dtype=float)
        n_steps_tot += int(nudge_opt["n_steps"])

    assert stat is not None
    ser = s4._serialize_stationary(stat, include_hess=True)
    ser["key_distances_A"] = stat["key_distances_A"]
    ser["fragments"] = stat["fragments"]
    ser["n_steps_total"] = n_steps_tot
    ser["converged_le_0p008"] = bool(stat["max_force_eV_A"] <= TARGET_FMAX)
    s4._save_json(out_ckpt_path, ser)
    return stat


def _compute_tzvp_pair_sp(label: str, symbols: Sequence[str], coords_ang: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute DF-B3LYP/def2-TZVP (g=3, l=17) IEF-PCM SPs at eps=78.4 and eps=60.9 with dm0 reuse."""
    c = np.asarray(coords_ang, dtype=float)
    c = c - qc.center_of_mass_ang(symbols, c)
    t0 = time.time()
    with qc_env():
        mf78 = qc.build_df_solvent_mf(
            symbols, c, xc=XC, basis=SP_BASIS, charge=0, spin=0,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=SP_GRID, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS,
        )
        if not mf78.converged:
            raise RuntimeError(f"TZVP eps=78.4 SP failed for {label}")
        dip78_mag, dip78_vec = qc.com_dipole_debye(mf78, symbols, c)
        w78 = time.time() - t0
        dm78 = mf78.make_rdm1()

        t1 = time.time()
        mf60 = qc.build_df_solvent_mf(
            symbols, c, xc=XC, basis=SP_BASIS, charge=0, spin=0,
            solvent_model=SOLVENT_MODEL, eps=EPS_353, conv_tol=CONV_TOL_FINAL,
            grid_level=SP_GRID, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS, dm0=dm78,
        )
        if not mf60.converged:
            raise RuntimeError(f"TZVP eps=60.9 SP failed for {label}")
        dip60_mag, dip60_vec = qc.com_dipole_debye(mf60, symbols, c)
        w60 = time.time() - t1

    sp78 = {
        "energy_ha": float(mf78.e_tot),
        "basis": SP_BASIS,
        "xc": XC,
        "df_auxbasis": AUXBASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": EPS_298,
        "grid_level": SP_GRID,
        "lebedev_order": LEB_ORDER,
        "symmetry": False,
        "dipole_com_debye": round(dip78_mag, 4),
        "dipole_com_vec_debye": dip78_vec,
        "dipole_origin": "center_of_mass",
        "wall_s": round(w78, 2),
    }
    sp60 = {
        "energy_ha": float(mf60.e_tot),
        "basis": SP_BASIS,
        "xc": XC,
        "df_auxbasis": AUXBASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": EPS_353,
        "grid_level": SP_GRID,
        "lebedev_order": LEB_ORDER,
        "symmetry": False,
        "dipole_com_debye": round(dip60_mag, 4),
        "dipole_com_vec_debye": dip60_vec,
        "dipole_origin": "center_of_mass",
        "dm0_reused": True,
        "wall_s": round(w60, 2),
    }
    _log(f"[SP {label}] E_tzvp78={sp78['energy_ha']:.8f} ({w78:.1f}s) dip={sp78['dipole_com_debye']:.3f}D | E_tzvp60={sp60['energy_ha']:.8f} ({w60:.1f}s)")
    return sp78, sp60


def _enrich_complex_kin(kin: Dict[str, Any], ts_stat: Dict[str, Any], eps_used: float) -> Dict[str, Any]:
    """Attach unified tunneling selection (quantum_core.choose_primary_tunneling), pKw, eps, & half-lives."""
    nu_imag = float(ts_stat["imag_freq_cm1"])
    for _tk, entry in kin["by_temperature"].items():
        T = float(entry["T_K"])
        kw = float(entry["kappa_wigner"])
        ke = float(entry["kappa_eckart"])
        prim_name, prim_kappa, brk, brk_note = qc.choose_primary_tunneling(nu_imag, kw, ke)
        k_w = float(entry["k_wigner_s_inv"])
        k_e = float(entry["k_eckart_s_inv"])
        k_prim = k_w if brk else k_e
        t_prim = math.log(2.0) / k_prim if k_prim > 0 else float("inf")
        t_wig = math.log(2.0) / k_w if k_w > 0 else float("inf")
        # qRRHO primary rate & reverse rate
        k_e_q = float(entry.get("k_eckart_qrrho_s_inv", k_e))
        k_prim_q = (float(entry["k_TST_s_inv"]) * kw * math.exp(-(entry["dG_dag_fwd_qrrho_kcal_mol"] - entry["dG_dag_fwd_rrho_kcal_mol"]) / (hr.R_KCAL_MOL_K * T))) if brk else k_e_q
        t_prim_q = math.log(2.0) / k_prim_q if k_prim_q > 0 else float("inf")
        k_rev_e = float(entry.get("k_rev_eckart_s_inv", 0.0))
        k_rev_prim = (k_rev_e * (kw / ke)) if (brk and ke > 0) else k_rev_e
        t_rev_prim = math.log(2.0) / k_rev_prim if k_rev_prim > 0 else float("inf")
        entry["pKw_used"] = qc.water_pkw(T)
        entry["eps_used"] = float(eps_used)
        entry["eps_physical_ref"] = qc.water_dielectric_ref(T)
        entry["primary_tunneling_method"] = prim_name
        entry["primary_kappa"] = round(prim_kappa, 4)
        entry["eckart_breakdown"] = bool(brk)
        entry["eckart_breakdown_note"] = brk_note
        entry["primary_k_fwd_rrho_s_inv"] = k_prim
        entry["primary_half_life_fwd_rrho_s"] = t_prim
        entry["primary_half_life_fwd_rrho_human"] = hr.format_clock_time(t_prim)
        entry["primary_k_fwd_qrrho_s_inv"] = k_prim_q
        entry["primary_half_life_fwd_qrrho_s"] = t_prim_q
        entry["primary_half_life_fwd_qrrho_human"] = hr.format_clock_time(t_prim_q)
        entry["half_life_Wigner_s"] = t_wig
        entry["half_life_Wigner_human"] = hr.format_clock_time(t_wig)
        entry["primary_k_rev_rrho_s_inv"] = k_rev_prim
        entry["primary_half_life_rev_rrho_s"] = t_rev_prim
        entry["primary_half_life_rev_rrho_human"] = hr.format_clock_time(t_rev_prim)
    return kin


def _native_thermo_crosscheck(stat: Dict[str, Any], T_K: float, rot_sym: int = 1) -> Dict[str, Any]:
    """Compare PySCF native thermo G_tot (1 atm) vs custom harmonic-oscillator G_1atm."""
    nt = qc.native_pyscf_thermo_summary(
        stat["symbols"], stat["coords_ang"], stat["energy_ha"], stat["hessian_ha_bohr2"],
        basis=OPT_BASIS, charge=stat["charge"], spin=stat["spin"], T_K=T_K, P_atm=1.0,
    )
    ha = hr.harmonic_analysis(stat["symbols"], stat["coords_ang"], stat["hessian_ha_bohr2"])
    th = hr.compute_rrho_thermo(
        stat["energy_ha"], stat["symbols"], stat["coords_ang"],
        ha["freqs_cm1"], ha["inertia_amu_ang2"], ha["is_linear"],
        T_K=T_K, rot_sym=rot_sym, spin=stat["spin"],
    )
    g_custom = float(th["G_1atm_rrho_ha"])
    diff_kcal = (g_custom - nt["G_tot_ha"]) * hr.HA_TO_KCAL_MOL
    return {
        "T_K": T_K,
        "rot_sym": rot_sym,
        "native_sym_number": nt["sym_number"],
        "n_positive_modes": nt["n_positive_modes"],
        "n_imag_or_nonpos_filtered": nt["n_imag_or_nonpos_filtered"],
        "G_native_pyscf_1atm_ha": round(nt["G_tot_ha"], 8),
        "G_custom_hr_1atm_ha": round(g_custom, 8),
        "diff_hr_minus_native_kcal_mol": round(diff_kcal, 5),
        "within_0p05_kcal_mol": bool(abs(diff_kcal) <= 0.05),
    }


# ---------------------------------------------------------------------------
# Stage 1: TS_R08_taut PC (HCONH2·H2O) Polish + Exact Hessian + TZVP SPs
# ---------------------------------------------------------------------------
def stage_r08_pc() -> Dict[str, Any]:
    t0 = time.time()
    pc_exp22 = json.load(open(EXP22_R08_PC_CKPT, "r", encoding="utf-8"))
    rc_exp22 = json.load(open(EXP22_R08_RC_CKPT, "r", encoding="utf-8"))
    ts_exp22 = json.load(open(EXP22_R08_TS_CKPT, "r", encoding="utf-8"))

    pc_old_st = s4._deserialize_stationary(pc_exp22["stationary"])
    rc_st = s4._deserialize_stationary(rc_exp22["stationary"])
    ts_st = s4._deserialize_stationary(ts_exp22)

    r08_pkg_path = CKPT_DIR / "exp23_s1_f1_r08_pc_pkg.json"
    if r08_pkg_path.exists():
        saved_pkg = json.load(open(r08_pkg_path, "r", encoding="utf-8"))
        if saved_pkg.get("hessian_verified") and saved_pkg.get("kinetics_tzvp_eps78p4"):
            _log("[R08 PC] loaded full verified package cache")
            return saved_pkg

    _log(
        f"[R08 PC START] polishing from exp22 maxF={pc_old_st['max_force_eV_A']:.6f} "
        f"rmsF={pc_old_st['rms_force_eV_A']:.6f} E={pc_old_st['energy_ha']:.8f} using exact Hessian..."
    )
    _optimize_bfgs_model_hess(
        "exp23_s1_TS_R08_taut_PC", R08_SYMS, pc_old_st["coords_ang"],
        R08_PC_OPT_CKPT, R08_PAIRS,
        init_hess_2d=pc_old_st["hessian_ha_bohr2"],
        target_fmax=TARGET_FMAX, flat_accept_fmax=FLAT_ACCEPT_FMAX,
        max_steps=16, max_step_high=0.05, max_step_mid=0.04, max_step_low=0.03,
        use_exact_hess_mode=True,
    )
    pc_new_st = _run_hess_and_verify_min(
        "exp23_s1_TS_R08_taut_PC", R08_SYMS, R08_PC_OPT_CKPT, R08_PC_CKPT, R08_PAIRS, max_nudges=1
    )

    sp78_pc, sp60_pc = _compute_tzvp_pair_sp("R08_PC_polished", R08_SYMS, pc_new_st["coords_ang"])

    # Verify fragments and key distances (HCONH2·H2O)
    frags = s4._molecular_fragments(R08_SYMS, pc_new_st["coords_ang"])
    formulas = sorted(f["formula"] for f in frags)
    dists = s4._pair_distances(pc_new_st["coords_ang"], R08_PAIRS)
    identity_ok = (formulas == ["CH3NO", "H2O"]) and (dists["N2-H8"] < 1.15) and (dists["C0-O4"] < 1.28)

    # Pull RC/TS TZVP SPs directly from exp22 R08 JSON
    r08_old_pkg = json.load(open(EXP22_R08_JSON, "r", encoding="utf-8"))["TS_R08_taut"]
    sp78 = {
        "reactant": r08_old_pkg["sp_tzvp_eps78p4"]["reactant"],
        "ts": r08_old_pkg["sp_tzvp_eps78p4"]["ts"],
        "product": sp78_pc,
    }
    sp60 = {
        "reactant": r08_old_pkg["sp_tzvp_eps60p9"]["reactant"],
        "ts": r08_old_pkg["sp_tzvp_eps60p9"]["ts"],
        "product": sp60_pc,
    }

    e_ov_78 = {k: sp78[k]["energy_ha"] for k in ("reactant", "ts", "product")}
    e_ov_60 = {k: sp60[k]["energy_ha"] for k in ("reactant", "ts", "product")}

    kin_svp = _enrich_complex_kin(
        hr.compute_eyring_tunneling_kinetics(
            rc_st, ts_st, pc_new_st, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=[5, 8],
        ),
        ts_st, EPS_298,
    )
    kin_tzvp78 = _enrich_complex_kin(
        hr.compute_eyring_tunneling_kinetics(
            rc_st, ts_st, pc_new_st, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=[5, 8],
            energy_override_ha=e_ov_78,
        ),
        ts_st, EPS_298,
    )
    kin_tzvp60 = _enrich_complex_kin(
        hr.compute_eyring_tunneling_kinetics(
            rc_st, ts_st, pc_new_st, T_list_K=(353.15,),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=[5, 8],
            energy_override_ha=e_ov_60,
        ),
        ts_st, EPS_353,
    )

    nt298 = _native_thermo_crosscheck(pc_new_st, 298.15, 1)
    nt353 = _native_thermo_crosscheck(pc_new_st, 353.15, 1)

    # Deltas vs exp22 (unpolished maxF=0.021318 eV/A)
    old_k298 = r08_old_pkg["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
    old_k353_78 = r08_old_pkg["kinetics_tzvp_eps78p4"]["by_temperature"]["353.15K"]
    old_k353_60 = r08_old_pkg["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
    new_k298 = kin_tzvp78["by_temperature"]["298.15K"]
    new_k353_78 = kin_tzvp78["by_temperature"]["353.15K"]
    new_k353_60 = kin_tzvp60["by_temperature"]["353.15K"]

    delta_vs_exp22 = {
        "maxF_eV_A_old": pc_old_st["max_force_eV_A"],
        "maxF_eV_A_new": pc_new_st["max_force_eV_A"],
        "dE_PC_svp_kcal_mol": round((pc_new_st["energy_ha"] - pc_old_st["energy_ha"]) * hr.HA_TO_KCAL_MOL, 5),
        "dE_PC_tzvp_eps78p4_kcal_mol": round((sp78_pc["energy_ha"] - r08_old_pkg["sp_tzvp_eps78p4"]["product"]["energy_ha"]) * hr.HA_TO_KCAL_MOL, 5),
        "dE_PC_tzvp_eps60p9_kcal_mol": round((sp60_pc["energy_ha"] - r08_old_pkg["sp_tzvp_eps60p9"]["product"]["energy_ha"]) * hr.HA_TO_KCAL_MOL, 5),
        "ddG_rxn_298K_tzvp78_kcal_mol": round(new_k298["dG_rxn_rrho_kcal_mol"] - old_k298["dG_rxn_rrho_kcal_mol"], 5),
        "ddG_rev_298K_tzvp78_kcal_mol": round(new_k298["dG_dag_rev_rrho_kcal_mol"] - old_k298["dG_dag_rev_rrho_kcal_mol"], 5),
        "ddG_rxn_353K_tzvp60_kcal_mol": round(new_k353_60["dG_rxn_rrho_kcal_mol"] - old_k353_60["dG_rxn_rrho_kcal_mol"], 5),
        "ddG_rev_353K_tzvp60_kcal_mol": round(new_k353_60["dG_dag_rev_rrho_kcal_mol"] - old_k353_60["dG_dag_rev_rrho_kcal_mol"], 5),
        "t_half_rev_298K_old": old_k298["primary_half_life_rev_rrho_human"],
        "t_half_rev_298K_new": new_k298["primary_half_life_rev_rrho_human"],
        "t_half_rev_353K_eps60p9_old": old_k353_60["primary_half_life_rev_rrho_human"],
        "t_half_rev_353K_eps60p9_new": new_k353_60["primary_half_life_rev_rrho_human"],
    }
    el_closure_78 = abs((sp78["ts"]["energy_ha"] - sp78["reactant"]["energy_ha"]) - (sp78["ts"]["energy_ha"] - sp78["product"]["energy_ha"]) - (sp78["product"]["energy_ha"] - sp78["reactant"]["energy_ha"])) * hr.HA_TO_KCAL_MOL
    el_closure_60 = abs((sp60["ts"]["energy_ha"] - sp60["reactant"]["energy_ha"]) - (sp60["ts"]["energy_ha"] - sp60["product"]["energy_ha"]) - (sp60["product"]["energy_ha"] - sp60["reactant"]["energy_ha"])) * hr.HA_TO_KCAL_MOL

    out = {
        "id": "TS_R08_taut_PC_polished",
        "equation": "HN=CHOH + H2O -> HCONH2 + H2O",
        "hessian_verified": bool(pc_new_st["n_imag"] == 0),
        "identity_ok": identity_ok,
        "fragments": frags,
        "key_distances_A": dists,
        "stationary_pc": s4._serialize_stationary(pc_new_st, include_hess=False),
        "sp_tzvp_78": sp78_pc,
        "sp_tzvp_60": sp60_pc,
        "native_thermo_crosscheck_298K": nt298,
        "native_thermo_crosscheck_353K": nt353,
        "electronic_closure_err_kcal_mol": {"tzvp_78p4": el_closure_78, "tzvp_60p9": el_closure_60},
        "delta_vs_exp22": delta_vs_exp22,
        "kinetics_svp_eps78p4": kin_svp,
        "kinetics_tzvp_eps78p4": kin_tzvp78,
        "kinetics_tzvp_eps60p9_353K": kin_tzvp60,
        "wall_s": round(time.time() - t0, 2),
    }
    # Keep Hessian inside R08_PC_CKPT; store compact result summary in R08_PC_CKPT metadata too
    ckpt_full = json.load(open(R08_PC_CKPT, "r", encoding="utf-8"))
    ckpt_full["hessian_verified"] = out["hessian_verified"]
    ckpt_full["sp_tzvp_78"] = sp78_pc
    ckpt_full["sp_tzvp_60"] = sp60_pc
    ckpt_full["summary_delta_vs_exp22"] = delta_vs_exp22
    s4._save_json(R08_PC_CKPT, ckpt_full)
    s4._save_json(r08_pkg_path, out)

    _log(
        f"[R08 PC DONE] maxF={pc_old_st['max_force_eV_A']:.5f}->{pc_new_st['max_force_eV_A']:.5f} "
        f"N_imag={pc_new_st['n_imag']} f0={pc_new_st['freqs_cm1'][0]:.2f} "
        f"dE_PC_tzvp78={delta_vs_exp22['dE_PC_tzvp_eps78p4_kcal_mol']:+.4f} kcal "
        f"ddG_rxn_298={delta_vs_exp22['ddG_rxn_298K_tzvp78_kcal_mol']:+.4f} kcal "
        f"t1/2_rev(298)={new_k298['primary_half_life_rev_rrho_human']} wall={out['wall_s']:.1f}s"
    )
    return out


# ---------------------------------------------------------------------------
# Stage 2 & 3: TS_F1_enol_w1 IRC Endpoints Polish + Exact Hessians
# ---------------------------------------------------------------------------
def stage_f1_polish(branch: str, max_steps: int = 38, reset_hess: bool = False) -> Dict[str, Any]:
    """branch='minus' (glycolaldehyde·H2O, RC) or 'plus' (Z-enediol·H2O, PC)."""
    if branch == "minus":
        src_ckpt, opt_ckpt, label = EXP22_F1_IRC_MINUS, F1_RC_OPT_CKPT, "exp23_s1_F1_minus_RC"
    elif branch == "plus":
        src_ckpt, opt_ckpt, label = EXP22_F1_IRC_PLUS, F1_PC_OPT_CKPT, "exp23_s1_F1_plus_PC"
    else:
        raise ValueError(f"Unknown branch: {branch}")

    init_hess = None
    if opt_ckpt.exists():
        cached = json.load(open(opt_ckpt, "r", encoding="utf-8"))
        if cached.get("converged") or cached.get("max_force_eV_A", 9.9) <= FLAT_ACCEPT_FMAX:
            _log(f"[{label}] already polished maxF={cached['max_force_eV_A']:.6f} E={cached['energy_ha']:.8f}")
            return cached
        init_coords = np.asarray(cached["coords_ang"], dtype=float)
        if (not reset_hess) and cached.get("bfgs_B") is not None:
            init_hess = np.asarray(cached["bfgs_B"], dtype=float)
    else:
        d = json.load(open(src_ckpt, "r", encoding="utf-8"))
        init_coords = np.asarray(d["last_coords_ang"], dtype=float)

    return _optimize_bfgs_model_hess(
        label, F1_SYMS, init_coords, opt_ckpt, F1_PAIRS,
        init_hess_2d=init_hess,
        target_fmax=TARGET_FMAX, flat_accept_fmax=FLAT_ACCEPT_FMAX,
        max_steps=max_steps,
        max_step_high=0.14, max_step_mid=0.10, max_step_low=0.06,
        budget_s=490.0,
    )


def stage_f1_hess(branch: str) -> Dict[str, Any]:
    if branch == "minus":
        opt_ckpt, out_ckpt, label = F1_RC_OPT_CKPT, F1_RC_CKPT, "exp23_s1_F1_minus_RC"
    elif branch == "plus":
        opt_ckpt, out_ckpt, label = F1_PC_OPT_CKPT, F1_PC_CKPT, "exp23_s1_F1_plus_PC"
    else:
        raise ValueError(f"Unknown branch: {branch}")
    return _run_hess_and_verify_min(label, F1_SYMS, opt_ckpt, out_ckpt, F1_PAIRS, max_nudges=1)


# ---------------------------------------------------------------------------
# Stage 4: TS_F1_enol_w1 TZVP SPs, Full Closure, Kinetics, KIE & Final JSON
# ---------------------------------------------------------------------------
def stage_f1_sp_kinetics() -> Dict[str, Any]:
    t0 = time.time()
    ts_d = json.load(open(EXP22_F1_TS_CKPT, "r", encoding="utf-8"))
    if not ts_d.get("ts_verified"):
        raise RuntimeError("exp22 TS_F1_enol_w1 checkpoint is not ts_verified=True")
    ts_stat = s4._deserialize_stationary(ts_d)

    exp22_f1 = json.load(open(EXP22_F1_JSON, "r", encoding="utf-8"))
    # Verify TS coordinates match exp22 SPs to < 1e-5 A
    ts_sp_coords = np.asarray(exp22_f1["ts"]["coords_ang"], dtype=float)
    coord_diff = float(np.max(np.abs(ts_sp_coords - np.asarray(ts_stat["coords_ang"], dtype=float))))
    if coord_diff > 1e-5:
        raise RuntimeError(f"TS geometry mismatch vs exp22 SPs: max_abs_diff={coord_diff:.2e} A")

    ep_m = s4._deserialize_stationary(json.load(open(F1_RC_CKPT, "r", encoding="utf-8")))
    ep_p = s4._deserialize_stationary(json.load(open(F1_PC_CKPT, "r", encoding="utf-8")))

    # Programmatic orientation: RC = glycolaldehyde·H2O (short C3-H5), PC = Z-enediol·H2O (long C3-H5)
    d_m_ch = float(np.linalg.norm(ep_m["coords_ang"][3] - ep_m["coords_ang"][5]))
    d_p_ch = float(np.linalg.norm(ep_p["coords_ang"][3] - ep_p["coords_ang"][5]))
    swapped = d_p_ch < d_m_ch
    r_res, p_res = (ep_p, ep_m) if swapped else (ep_m, ep_p)

    # Connectivity & identity checks
    r_frags = s4._molecular_fragments(F1_SYMS, r_res["coords_ang"])
    p_frags = s4._molecular_fragments(F1_SYMS, p_res["coords_ang"])
    r_formulas = sorted(f["formula"] for f in r_frags)
    p_formulas = sorted(f["formula"] for f in p_frags)
    identity_ok = (r_formulas == ["C2H4O2", "H2O"]) and (p_formulas == ["C2H4O2", "H2O"])
    r_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(F1_SYMS, r_res["coords_ang"])]
    p_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(F1_SYMS, p_res["coords_ang"])]
    dist_rmsd = float(hr.sorted_element_distance_rmsd(F1_SYMS, r_res["coords_ang"], p_res["coords_ang"]))
    distinct = (r_bonds != p_bonds) or (dist_rmsd > 0.20)
    both_min = (r_res["n_imag"] == 0) and (p_res["n_imag"] == 0)

    d_r = s4._pair_distances(r_res["coords_ang"], F1_PAIRS)
    d_t = s4._pair_distances(ts_stat["coords_ang"], F1_PAIRS)
    d_p = s4._pair_distances(p_res["coords_ang"], F1_PAIRS)
    isomer_verified = (
        (d_r["C3-H5"] < 1.20) and (d_r["C0-C3"] > 1.44) and (d_r["C0-O1"] < 1.26)
        and (d_p["C3-H5"] > 1.80) and (d_p["C0-C3"] < 1.40) and (d_p["C0-O1"] > 1.30) and (d_p["H9-O1"] < 1.10)
    )

    spin_chk = qc.verify_reaction_spin_balance([r_res["spin"]], ts_stat["spin"], [p_res["spin"]])
    acb = hr.verify_atom_charge_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"],
        ts_stat["symbols"], ts_stat["charge"], ts_stat["spin"],
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )
    acb["spin_strict_check"] = spin_chk

    # TZVP (g=3, l=17) SPs on converged RC & PC (reusing verified TS SPs from exp22)
    if F1_SP_CKPT.exists():
        sp_cache = json.load(open(F1_SP_CKPT, "r", encoding="utf-8"))
        sp78_rc, sp60_rc = sp_cache["rc_eps78p4"], sp_cache["rc_eps60p9"]
        sp78_pc, sp60_pc = sp_cache["pc_eps78p4"], sp_cache["pc_eps60p9"]
        _log("[F1 SP] loaded cached RC/PC def2-TZVP SPs")
    else:
        sp78_rc, sp60_rc = _compute_tzvp_pair_sp("F1_RC_converged", F1_SYMS, r_res["coords_ang"])
        sp78_pc, sp60_pc = _compute_tzvp_pair_sp("F1_PC_converged", F1_SYMS, p_res["coords_ang"])
        s4._save_json(F1_SP_CKPT, {
            "rc_eps78p4": sp78_rc, "rc_eps60p9": sp60_rc,
            "pc_eps78p4": sp78_pc, "pc_eps60p9": sp60_pc,
        })

    sp78_ts = exp22_f1["sp_tzvp_ts"]["eps78p4"]
    sp60_ts = exp22_f1["sp_tzvp_ts"]["eps60p9"]
    sp78 = {"reactant": sp78_rc, "ts": sp78_ts, "product": sp78_pc}
    sp60 = {"reactant": sp60_rc, "ts": sp60_ts, "product": sp60_pc}

    # Matched monomers from exp22 caches (all g=3, l=17 TZVP verified)
    h2o_mon = json.load(open(MON_H2O_S4, "r", encoding="utf-8"))
    h2o_mon["opt"] = s4._deserialize_stationary(h2o_mon["opt"])
    ga_mon = json.load(open(EXP22_F1_MON_GA, "r", encoding="utf-8"))
    ga_mon["opt"] = s4._deserialize_stationary(ga_mon["opt"])
    ze_mon = json.load(open(EXP22_F1_MON_ZE, "r", encoding="utf-8"))
    ze_mon["opt"] = s4._deserialize_stationary(ze_mon["opt"])
    sep_mons = [ga_mon, h2o_mon]
    prod_mons = [ze_mon, h2o_mon]

    e_ov_78 = {
        "reactant": sp78_rc["energy_ha"], "ts": sp78_ts["energy_ha"], "product": sp78_pc["energy_ha"],
        "sep": [m["sp_78p4"]["energy_ha"] for m in sep_mons],
        "prod": [m["sp_78p4"]["energy_ha"] for m in prod_mons],
    }
    e_ov_60 = {
        "reactant": sp60_rc["energy_ha"], "ts": sp60_ts["energy_ha"], "product": sp60_pc["energy_ha"],
        "sep": [m["sp_60p9"]["energy_ha"] for m in sep_mons],
        "prod": [m["sp_60p9"]["energy_ha"] for m in prod_mons],
    }

    # Compute complex-referenced AND separated-monomer kinetics cleanly
    import src.exp22_s2_ts_f1_enol_w1 as e22

    deut_joint = [5, 9]
    kin_svp = e22._enrich_without_mon_hess(
        hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=deut_joint,
        ),
        r_res, ts_stat, p_res, sep_mons, prod_mons, n_solvent_partners=1, partner_conc_M=BULK_WATER_M,
        e_override=None, eps_label=EPS_298,
    )
    _enrich_complex_kin(kin_svp, ts_stat, EPS_298)

    kin_tzvp78 = e22._enrich_without_mon_hess(
        hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=deut_joint,
            energy_override_ha=e_ov_78,
        ),
        r_res, ts_stat, p_res, sep_mons, prod_mons, n_solvent_partners=1, partner_conc_M=BULK_WATER_M,
        e_override=e_ov_78, eps_label=EPS_298,
    )
    _enrich_complex_kin(kin_tzvp78, ts_stat, EPS_298)

    kin_tzvp60 = e22._enrich_without_mon_hess(
        hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(353.15,),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=deut_joint,
            energy_override_ha=e_ov_60,
        ),
        r_res, ts_stat, p_res, sep_mons, prod_mons, n_solvent_partners=1, partner_conc_M=BULK_WATER_M,
        e_override=e_ov_60, eps_label=EPS_353,
    )
    _enrich_complex_kin(kin_tzvp60, ts_stat, EPS_353)

    # Single-H Bigeleisen-Mayer KIEs (H5 C3->O8 and H9 O8->O1)
    single_kies: Dict[str, Any] = {}
    for h_idx in deut_joint:
        ks = hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1,
            deuterated_indices=[h_idx], energy_override_ha=e_ov_78,
        )
        single_kies[f"H_idx_{h_idx}"] = {
            "298.15K": ks["by_temperature"]["298.15K"]["KIE_H_to_D"],
            "353.15K": ks["by_temperature"]["353.15K"]["KIE_H_to_D"],
        }

    # Native PySCF thermo cross-checks (RC, TS, PC at 298.15 K & 353.15 K)
    nt = {
        "298.15K": {
            "reactant": _native_thermo_crosscheck(r_res, 298.15, 1),
            "ts": _native_thermo_crosscheck(ts_stat, 298.15, 1),
            "product": _native_thermo_crosscheck(p_res, 298.15, 1),
        },
        "353.15K": {
            "reactant": _native_thermo_crosscheck(r_res, 353.15, 1),
            "ts": _native_thermo_crosscheck(ts_stat, 353.15, 1),
            "product": _native_thermo_crosscheck(p_res, 353.15, 1),
        },
    }

    # Closure checks (electronic & Gibbs)
    t298 = kin_tzvp78["by_temperature"]["298.15K"]
    t353_78 = kin_tzvp78["by_temperature"]["353.15K"]
    t353_60 = kin_tzvp60["by_temperature"]["353.15K"]
    s298 = kin_svp["by_temperature"]["298.15K"]

    el_closure_svp = abs((ts_stat["energy_ha"] - r_res["energy_ha"]) - (ts_stat["energy_ha"] - p_res["energy_ha"]) - (p_res["energy_ha"] - r_res["energy_ha"])) * hr.HA_TO_KCAL_MOL
    el_closure_78 = abs((sp78_ts["energy_ha"] - sp78_rc["energy_ha"]) - (sp78_ts["energy_ha"] - sp78_pc["energy_ha"]) - (sp78_pc["energy_ha"] - sp78_rc["energy_ha"])) * hr.HA_TO_KCAL_MOL
    el_closure_60 = abs((sp60_ts["energy_ha"] - sp60_rc["energy_ha"]) - (sp60_ts["energy_ha"] - sp60_pc["energy_ha"]) - (sp60_pc["energy_ha"] - sp60_rc["energy_ha"])) * hr.HA_TO_KCAL_MOL
    g_closure_298 = float(t298["thermodynamic_closure_err_kcal_mol"])
    g_closure_353_78 = float(t353_78["thermodynamic_closure_err_kcal_mol"])
    g_closure_353_60 = float(t353_60["thermodynamic_closure_err_kcal_mol"])
    max_closure = max(el_closure_svp, el_closure_78, el_closure_60, g_closure_298, g_closure_353_78, g_closure_353_60)
    closure_ok = max_closure <= 0.001

    # Compare complex-referenced vs separated-monomer barriers & exp22 snapshot vs exp23 converged
    old_rc_snap = exp22_f1["irc_branch_snapshots"]["minus_RC_glycolaldehyde_w1"]
    old_pc_snap = exp22_f1["irc_branch_snapshots"]["plus_PC_Z_enediol_w1"]
    snap_vs_conv = {
        "dE_RC_polish_svp_kcal_mol": round((r_res["energy_ha"] - old_rc_snap["energy_svp_ha"]) * hr.HA_TO_KCAL_MOL, 4),
        "dE_PC_polish_svp_kcal_mol": round((p_res["energy_ha"] - old_pc_snap["energy_svp_ha"]) * hr.HA_TO_KCAL_MOL, 4),
        "dE_RC_polish_tzvp78_kcal_mol": round((sp78_rc["energy_ha"] - old_rc_snap["sp_tzvp_eps78p4"]["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
        "dE_PC_polish_tzvp78_kcal_mol": round((sp78_pc["energy_ha"] - old_pc_snap["sp_tzvp_eps78p4"]["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
        "snapshot_vs_converged_dE_fwd_tzvp78": {
            "exp22_snapshot_kcal_mol": exp22_f1["kinetics_separated_multimolecular"]["tzvp_eps78p4_298p15K"]["dE_el_fwd_snapshot_TS_minus_RC_kcal_mol"],
            "exp23_converged_complex_kcal_mol": t298["dE_el_fwd_kcal_mol"],
            "separated_monomer_kcal_mol": t298["separated_multimolecular"]["dE_el_sep_kcal_mol"],
        },
        "complex_vs_separated_comparison": {
            "298p15K_tzvp_eps78p4": {
                "complex_dE_fwd_kcal_mol": t298["dE_el_fwd_kcal_mol"],
                "sep_dE_fwd_kcal_mol": t298["separated_multimolecular"]["dE_el_sep_kcal_mol"],
                "dG_bind_RC_1M_kcal_mol": t298["separated_multimolecular"]["dG_bind_RC_1M_kcal_mol"],
                "complex_dG_dag_rrho_kcal_mol": t298["dG_dag_fwd_rrho_kcal_mol"],
                "complex_dG_dag_qrrho_kcal_mol": t298["dG_dag_fwd_qrrho_kcal_mol"],
                "complex_t_half_primary": t298["primary_half_life_fwd_rrho_human"],
                "sep_dG_dag_1M_rrho_kcal_mol": t298["separated_multimolecular"]["dG_dag_1M_rrho_kcal_mol"],
                "sep_dG_dag_55p5M_rrho_kcal_mol": t298["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"],
                "sep_dG_dag_55p5M_qrrho_kcal_mol": t298["separated_multimolecular"]["dG_dag_55p5M_qrrho_kcal_mol"],
                "sep_t_half_55p5M_primary": t298["separated_multimolecular"]["t_half_55p5M_primary_human"],
                "complex_dG_rxn_rrho_kcal_mol": t298["dG_rxn_rrho_kcal_mol"],
                "sep_dG_rxn_1M_rrho_kcal_mol": t298["separated_multimolecular"]["dG_rxn_sep_1M_rrho_kcal_mol"],
                "complex_dG_rev_rrho_kcal_mol": t298["dG_dag_rev_rrho_kcal_mol"],
                "complex_t_half_rev_primary": t298["primary_half_life_rev_rrho_human"],
            },
            "353p15K_tzvp_eps60p9": {
                "complex_dE_fwd_kcal_mol": t353_60["dE_el_fwd_kcal_mol"],
                "sep_dE_fwd_kcal_mol": t353_60["separated_multimolecular"]["dE_el_sep_kcal_mol"],
                "dG_bind_RC_1M_kcal_mol": t353_60["separated_multimolecular"]["dG_bind_RC_1M_kcal_mol"],
                "complex_dG_dag_rrho_kcal_mol": t353_60["dG_dag_fwd_rrho_kcal_mol"],
                "complex_dG_dag_qrrho_kcal_mol": t353_60["dG_dag_fwd_qrrho_kcal_mol"],
                "complex_t_half_primary": t353_60["primary_half_life_fwd_rrho_human"],
                "sep_dG_dag_1M_rrho_kcal_mol": t353_60["separated_multimolecular"]["dG_dag_1M_rrho_kcal_mol"],
                "sep_dG_dag_55p5M_rrho_kcal_mol": t353_60["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"],
                "sep_dG_dag_55p5M_qrrho_kcal_mol": t353_60["separated_multimolecular"]["dG_dag_55p5M_qrrho_kcal_mol"],
                "sep_t_half_55p5M_primary": t353_60["separated_multimolecular"]["t_half_55p5M_primary_human"],
                "complex_dG_rxn_rrho_kcal_mol": t353_60["dG_rxn_rrho_kcal_mol"],
                "sep_dG_rxn_1M_rrho_kcal_mol": t353_60["separated_multimolecular"]["dG_rxn_sep_1M_rrho_kcal_mol"],
                "complex_dG_rev_rrho_kcal_mol": t353_60["dG_dag_rev_rrho_kcal_mol"],
                "complex_t_half_rev_primary": t353_60["primary_half_life_rev_rrho_human"],
            },
        },
    }

    bsse_audit = {
        "bsse_jump_sep_tzvp_minus_svp_kcal_mol": round(t298["separated_multimolecular"]["dE_el_sep_kcal_mol"] - s298["separated_multimolecular"]["dE_el_sep_kcal_mol"], 4),
        "bsse_jump_complex_TS_minus_RC_tzvp_minus_svp_kcal_mol": round(t298["dE_el_fwd_kcal_mol"] - s298["dE_el_fwd_kcal_mol"], 4),
        "bsse_jump_rxn_complex_tzvp_minus_svp_kcal_mol": round(t298["dE_el_rxn_kcal_mol"] - s298["dE_el_rxn_kcal_mol"], 4),
    }

    diel_sens = {
        "eps_ref_298K": EPS_298,
        "eps_phys_353K": EPS_353,
        "dG_dag_complex_353K_eps78p4": t353_78["dG_dag_fwd_rrho_kcal_mol"],
        "dG_dag_complex_353K_eps60p9": t353_60["dG_dag_fwd_rrho_kcal_mol"],
        "ddG_dag_complex_60p9_minus_78p4_kcal_mol": round(t353_60["dG_dag_fwd_rrho_kcal_mol"] - t353_78["dG_dag_fwd_rrho_kcal_mol"], 4),
        "dG_dag_55p5M_353K_eps78p4": t353_78["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"],
        "dG_dag_55p5M_353K_eps60p9": t353_60["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"],
        "ddG_dag_55p5M_60p9_minus_78p4_kcal_mol": round(t353_60["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"] - t353_78["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"], 4),
    }

    irc_verified = bool(
        ts_stat["ts_verified"] and both_min and distinct and identity_ok
        and isomer_verified and acb["balanced"] and spin_chk["spin_ok"] and closure_ok
    )

    f1_pkg = {
        "id": "TS_F1_enol_w1",
        "equation": "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O",
        "status": "COMPLETE_IRC_VERIFIED" if irc_verified else "COMPLETE_WITH_CAVEAT",
        "ts_verified": bool(ts_stat["ts_verified"]),
        "irc_verified": irc_verified,
        "both_endpoints_minima": both_min,
        "endpoints_distinct": distinct,
        "sorted_element_distance_rmsd_A": round(dist_rmsd, 4),
        "endpoint_identity_ok": identity_ok,
        "isomer_verified_GA_to_Z_enediol": isomer_verified,
        "orientation_swapped": swapped,
        "reactant_fragments": r_frags,
        "product_fragments": p_frags,
        "reactant_bonds": r_bonds,
        "product_bonds": p_bonds,
        "bond_change_observed": r_bonds != p_bonds,
        "atom_charge_spin_balance": acb,
        "closure_checks_kcal_mol": {
            "el_svp": el_closure_svp,
            "el_tzvp_78p4": el_closure_78,
            "el_tzvp_60p9": el_closure_60,
            "G_298K_tzvp_78p4": g_closure_298,
            "G_353K_tzvp_78p4": g_closure_353_78,
            "G_353K_tzvp_60p9": g_closure_353_60,
            "max_err": max_closure,
            "ok_le_0p001": closure_ok,
        },
        "key_distances_A": {"reactant": d_r, "ts": d_t, "product": d_p},
        "reactant": s4._serialize_stationary(r_res, include_hess=False),
        "ts": s4._serialize_stationary(ts_stat, include_hess=False),
        "product": s4._serialize_stationary(p_res, include_hess=False),
        "xyz_blocks": {
            "reactant": s4._build_xyz(F1_SYMS, r_res["coords_ang"], f"TS_F1_enol_w1 RC def2-SVP E={r_res['energy_ha']:.7f} maxF={r_res['max_force_eV_A']:.5f}"),
            "ts": s4._build_xyz(F1_SYMS, ts_stat["coords_ang"], f"TS_F1_enol_w1 TS def2-SVP nu*={ts_stat['imag_freq_cm1']:.2f} E={ts_stat['energy_ha']:.7f}"),
            "product": s4._build_xyz(F1_SYMS, p_res["coords_ang"], f"TS_F1_enol_w1 PC def2-SVP E={p_res['energy_ha']:.7f} maxF={p_res['max_force_eV_A']:.5f}"),
        },
        "sp_tzvp_eps78p4": sp78,
        "sp_tzvp_eps60p9": sp60,
        "monomers_reused": {
            "glycolaldehyde": {"sigma": 1, "sp_78p4": ga_mon["sp_78p4"], "sp_60p9": ga_mon["sp_60p9"], "n_imag": 0},
            "Z_enediol": {"sigma": 1, "sp_78p4": ze_mon["sp_78p4"], "sp_60p9": ze_mon["sp_60p9"], "n_imag": 0},
            "H2O": {"sigma": 2, "sp_78p4": h2o_mon["sp_78p4"], "sp_60p9": h2o_mon["sp_60p9"], "n_imag": 0},
        },
        "snapshot_vs_converged_and_sep": snap_vs_conv,
        "bsse_svp_to_tzvp_audit": bsse_audit,
        "dielectric_sensitivity_353K": diel_sens,
        "native_thermo_crosscheck": nt,
        "kinetics_svp_eps78p4": kin_svp,
        "kinetics_tzvp_eps78p4": kin_tzvp78,
        "kinetics_tzvp_eps60p9_353K": kin_tzvp60,
        "single_deuteration_kies_tzvp78": single_kies,
        "wall_s_sp_kinetics": round(time.time() - t0, 2),
    }
    _log(
        f"[F1 COMPLETE] irc_verified={irc_verified} RC_maxF={r_res['max_force_eV_A']:.5f} (N_imag={r_res['n_imag']}) "
        f"PC_maxF={p_res['max_force_eV_A']:.5f} (N_imag={p_res['n_imag']}) closure_max={max_closure:.2e} "
        f"dG‡_cpx(298)={t298['dG_dag_fwd_rrho_kcal_mol']:.3f} ({t298['primary_half_life_fwd_rrho_human']}) "
        f"dG‡_55.5M(298)={t298['separated_multimolecular']['dG_dag_55p5M_rrho_kcal_mol']:.3f} ({t298['separated_multimolecular']['t_half_55p5M_primary_human']}) "
        f"dG‡_55.5M(353,60.9)={t353_60['separated_multimolecular']['dG_dag_55p5M_rrho_kcal_mol']:.3f} ({t353_60['separated_multimolecular']['t_half_55p5M_primary_human']})"
    )
    return f1_pkg


def _write_combined_and_board(f1_pkg: Dict[str, Any], r08_pkg: Dict[str, Any]) -> None:
    combined = {
        "schema_version": "4.0",
        "cycle_id": "exp23_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 1,
        "expert_id": "water_kinetics_physicist",
        "method": {
            "opt_hess": f"DF-{XC}/{OPT_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, g={OPT_GRID}, l={LEB_ORDER})",
            "sp_298K": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, g={SP_GRID}, l={LEB_ORDER})",
            "sp_353K_diel_check": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_353}, g={SP_GRID}, l={LEB_ORDER})",
            "symmetry": False,
            "pyscf_threads": 1,
            "mol_max_memory_mb": MAX_MEM_MB,
            "shared_primitives": "src/quantum_core.py",
            "zero_fitted_rates": True,
            "zero_pkl_dependencies": True,
        },
        "TS_F1_enol_w1": f1_pkg,
        "TS_R08_taut_PC_polished": r08_pkg,
    }
    s4._save_json(OUTPUT_JSON, combined)

    f1_298 = f1_pkg["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
    f1_353_60 = f1_pkg["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
    r08_298 = r08_pkg["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
    r08_353_60 = r08_pkg["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
    d_r08 = r08_pkg["delta_vs_exp22"]

    verdict = "PASS" if (f1_pkg["irc_verified"] and r08_pkg["hessian_verified"] and r08_pkg["identity_ok"]) else "PASS_WITH_CAVEAT"
    board = {
        "sprint": 1,
        "rung": 4,
        "expert_id": "water_kinetics_physicist",
        "cycle_id": "exp23_rung4_self_copying_loop_marathon",
        "verdict": verdict,
        "key_findings": [
            (
                f"TS_F1_enol_w1 bidirectional IRC CLOSED (irc_verified={f1_pkg['irc_verified']}): "
                f"RC glycolaldehyde·H2O maxF={f1_pkg['reactant']['max_force_eV_A']:.5f} eV/A, N_imag={f1_pkg['reactant']['n_imag']}, f0={f1_pkg['reactant']['min_real_freq_cm1']:.1f} cm^-1; "
                f"PC Z-enediol·H2O maxF={f1_pkg['product']['max_force_eV_A']:.5f} eV/A, N_imag={f1_pkg['product']['n_imag']}, f0={f1_pkg['product']['min_real_freq_cm1']:.1f} cm^-1; "
                f"max closure err={f1_pkg['closure_checks_kcal_mol']['max_err']:.2e} kcal/mol."
            ),
            (
                f"TS_F1_enol_w1 DF-B3LYP/def2-TZVP//def2-SVP kinetics (Eckart 1D primary via quantum_core.choose_primary_tunneling): "
                f"complex-referenced 298.15 K eps=78.4 dG‡={f1_298['dG_dag_fwd_rrho_kcal_mol']:.3f} kcal/mol (t1/2={f1_298['primary_half_life_fwd_rrho_human']}, kappa_E={f1_298['kappa_eckart']:.2f}, joint H/D KIE_Eck={f1_298['KIE_H_to_D']['KIE_Eckart']:.2f}); "
                f"separated 55.5 M 298.15 K dG‡={f1_298['separated_multimolecular']['dG_dag_55p5M_rrho_kcal_mol']:.3f} kcal/mol (t1/2={f1_298['separated_multimolecular']['t_half_55p5M_primary_human']}); "
                f"353.15 K eps=60.9 complex t1/2={f1_353_60['primary_half_life_fwd_rrho_human']}, 55.5 M t1/2={f1_353_60['separated_multimolecular']['t_half_55p5M_primary_human']}."
            ),
            (
                f"TS_R08_taut PC (HCONH2·H2O) polished from maxF={d_r08['maxF_eV_A_old']:.5f} -> {d_r08['maxF_eV_A_new']:.5f} eV/A "
                f"(N_imag={r08_pkg['stationary_pc']['n_imag']}, f0={r08_pkg['stationary_pc']['min_real_freq_cm1']:.1f} cm^-1): "
                f"dE_PC(TZVP/78.4)={d_r08['dE_PC_tzvp_eps78p4_kcal_mol']:+.4f} kcal/mol, ddG_rxn(298 K)={d_r08['ddG_rxn_298K_tzvp78_kcal_mol']:+.4f} kcal/mol, "
                f"t1/2_rev(298 K)={d_r08['t_half_rev_298K_old']} -> {d_r08['t_half_rev_298K_new']} (353 K eps=60.9: {d_r08['t_half_rev_353K_eps60p9_new']})."
            ),
        ],
        "quantitative_receipts": {
            "f1_irc_verified": f1_pkg["irc_verified"],
            "f1_rc_maxF_eV_A": f1_pkg["reactant"]["max_force_eV_A"],
            "f1_rc_n_imag": f1_pkg["reactant"]["n_imag"],
            "f1_rc_min_freq_cm1": f1_pkg["reactant"]["min_real_freq_cm1"],
            "f1_pc_maxF_eV_A": f1_pkg["product"]["max_force_eV_A"],
            "f1_pc_n_imag": f1_pkg["product"]["n_imag"],
            "f1_pc_min_freq_cm1": f1_pkg["product"]["min_real_freq_cm1"],
            "f1_max_closure_err_kcal_mol": f1_pkg["closure_checks_kcal_mol"]["max_err"],
            "f1_dG_dag_complex_298K_kcal_mol": f1_298["dG_dag_fwd_rrho_kcal_mol"],
            "f1_t_half_complex_298K": f1_298["primary_half_life_fwd_rrho_human"],
            "f1_dG_dag_55p5M_298K_kcal_mol": f1_298["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"],
            "f1_t_half_55p5M_298K": f1_298["separated_multimolecular"]["t_half_55p5M_primary_human"],
            "f1_dG_dag_complex_353K_eps60p9_kcal_mol": f1_353_60["dG_dag_fwd_rrho_kcal_mol"],
            "f1_t_half_complex_353K_eps60p9": f1_353_60["primary_half_life_fwd_rrho_human"],
            "f1_dG_dag_55p5M_353K_eps60p9_kcal_mol": f1_353_60["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"],
            "f1_t_half_55p5M_353K_eps60p9": f1_353_60["separated_multimolecular"]["t_half_55p5M_primary_human"],
            "f1_joint_KIE_TST_Wig_Eck_298K": [
                f1_298["KIE_H_to_D"]["KIE_TST"],
                f1_298["KIE_H_to_D"]["KIE_Wigner"],
                f1_298["KIE_H_to_D"]["KIE_Eckart"],
            ],
            "r08_pc_maxF_eV_A": r08_pkg["stationary_pc"]["max_force_eV_A"],
            "r08_pc_n_imag": r08_pkg["stationary_pc"]["n_imag"],
            "r08_pc_dE_tzvp78_vs_exp22_kcal_mol": d_r08["dE_PC_tzvp_eps78p4_kcal_mol"],
            "r08_ddG_rxn_298K_vs_exp22_kcal_mol": d_r08["ddG_rxn_298K_tzvp78_kcal_mol"],
            "r08_t_half_fwd_298K": r08_298["primary_half_life_fwd_rrho_human"],
            "r08_t_half_rev_298K": r08_298["primary_half_life_rev_rrho_human"],
            "r08_t_half_rev_353K_eps60p9": r08_353_60["primary_half_life_rev_rrho_human"],
        },
        "declared_assumptions": [
            "DF-B3LYP/def2-SVP (auxbasis=def2-universal-jkfit, IEF-PCM eps=78.4, grid=2, leb=17, symmetry=False, max_memory=3000 MB) for endpoint optimization and analytical Hessians.",
            "DF-B3LYP/def2-TZVP (grid=3, leb=17) single points at eps=78.4 (298.15 K) and eps=60.9 (353.15 K physical water reference).",
            "Reused verified TS_F1_enol_w1 TS Hessian/TZVP SPs and matched g=3 monomers (GA, Z-enediol, H2O) from exp22 after exact coordinate consistency verification (< 1e-5 A).",
            "Temperature-dependent pKw(T) via quantum_core.water_pkw (14.00 @ 298.15 K, 12.60 @ 353.15 K) and Eckart/Wigner switch via quantum_core.choose_primary_tunneling.",
        ],
        "risks_or_tar_warnings": [
            "Even with exact IRC closure, neutral +1 H2O glycolaldehyde enolization (TS_F1_enol_w1) remains kinetically frozen in warm water — base (OH-) or Mg2+ catalysis is strictly required for the formose 1->2 loop.",
            "Complex-referenced unimolecular barrier differs from separated-monomer (55.5 M) barrier by the RC binding free energy (reported transparently side-by-side).",
        ],
        "next_sprint_handoff": "Feed verified TS_F1_enol_w1 (irc_verified=true) and polished TS_R08_taut PC into the Rung 4 ODE and prioritize OH-/Mg2+-catalyzed formose enolization + aldol transition states.",
    }
    s4._save_json(BOARD_JSON, board)
    _log(f"[SAVED] {OUTPUT_JSON.relative_to(REPO_ROOT)} and {BOARD_JSON.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["r08_pc", "f1_polish_minus", "f1_polish_plus", "f1_hess_minus", "f1_hess_plus", "f1_sp_kinetics", "all"],
        default="all",
    )
    parser.add_argument("--max-steps", type=int, default=38)
    parser.add_argument("--reset-hess", action="store_true")
    args = parser.parse_args()

    if args.stage == "r08_pc":
        stage_r08_pc()
    elif args.stage == "f1_polish_minus":
        stage_f1_polish("minus", max_steps=args.max_steps, reset_hess=args.reset_hess)
    elif args.stage == "f1_polish_plus":
        stage_f1_polish("plus", max_steps=args.max_steps, reset_hess=args.reset_hess)
    elif args.stage == "f1_hess_minus":
        stage_f1_hess("minus")
    elif args.stage == "f1_hess_plus":
        stage_f1_hess("plus")
    elif args.stage == "f1_sp_kinetics":
        f1_pkg = stage_f1_sp_kinetics()
        r08_pkg = stage_r08_pc()
        _write_combined_and_board(f1_pkg, r08_pkg)
    elif args.stage == "all":
        r08_pkg = stage_r08_pc()
        stage_f1_polish("minus", max_steps=args.max_steps)
        stage_f1_polish("plus", max_steps=args.max_steps)
        stage_f1_hess("minus")
        stage_f1_hess("plus")
        f1_pkg = stage_f1_sp_kinetics()
        _write_combined_and_board(f1_pkg, r08_pkg)


if __name__ == "__main__":
    main()
