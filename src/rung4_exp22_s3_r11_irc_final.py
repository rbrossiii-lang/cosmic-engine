#!/usr/bin/env python3
"""
Rung 4 exp22 Sprint #3 — [SME-2] water_kinetics_physicist
Lock Rung 4's FIRST irc_verified=true transition state (TS_R11_strecker_uncat, 7 atoms)
directly from the converged Sprint #2 GS2 IRC checkpoint (exp22_irc_r11.pkl),
and (budget permitting) verify TS_R08_w1 saddle + start GS2 IRC branch 1.

Fixes Safdi S2 LOW notes:
  - #1: Verify and disclose exact bond lengths from JSON/coords for unrelaxed IRC endpoints
        and relaxed endpoints (correcting Sprint #2 prose discrepancy on HOCH2CN).
  - #4: Track exact real Python compute elapsed_wall_s accumulated across every stage
        (never reporting 0.01 s on finalize re-entry).

Hard runtime safety:
  - Every CLI invocation enforces a soft --max-wall-s deadline (default 350 s <= 420 s cap).
  - Per-step checkpointed BFGS saves coords, dm0, BFGS Hessian H, r0, f0, and accumulated
    wall_s after every SCF evaluation so nothing is ever lost on pause/resume.
  - Does NOT overwrite exp22_s1_*, exp22_s2_*, or sprint3_* files.
  - Strict single-threaded PySCF (OMP/OPENBLAS/MKL/NUMEXPR=1, lib.num_threads(1)),
    symmetry=False, NO FixAtoms, NO hardcoded /home/ paths, explicit auxbasis='def2-universal-jkfit'.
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
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import lib

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.rung3_hill_referee as hr  # noqa: E402
import src.rung4_hcn_and_tar_races as r4  # noqa: E402
import src.rung4_exp22_irc_r11_r08 as s1  # noqa: E402
import src.rung4_exp22_s2_irc_r11_r08 as s2  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
EXP22_CKPT_DIR = RESULTS_DIR / "checkpoints" / "exp22_irc"
S1_OUTPUT_JSON = RESULTS_DIR / "exp22_s1_irc_r11_r08.json"
S2_OUTPUT_JSON = RESULTS_DIR / "exp22_s2_irc_r11_r08.json"
OUTPUT_JSON = RESULTS_DIR / "exp22_s3_r11_irc_final.json"
LOG_PATH = EXP22_CKPT_DIR / "exp22_s3_irc.log"
WALL_LEDGER_JSON = EXP22_CKPT_DIR / "exp22_s3_wall_ledger.json"

IRC_R11_JSON = RESULTS_DIR / "checkpoints" / "exp22_irc_r11.json"
IRC_R08_JSON = RESULTS_DIR / "checkpoints" / "exp22_irc_r08w1.json"
IRC_R11_PKL = EXP22_CKPT_DIR / "exp22_irc_r11.pkl"
IRC_R08_PKL = EXP22_CKPT_DIR / "exp22_irc_r08w1.pkl"
TS_R11_PKL = EXP22_CKPT_DIR / "TS_R11_strecker_uncat_ts_verified.pkl"
TS_R08_PKL = EXP22_CKPT_DIR / "TS_R08_w1_ts_verified.pkl"
EP_MINUS_CKPT = EXP22_CKPT_DIR / "TS_R11_strecker_uncat_ep_minus_opt.pkl"
EP_PLUS_CKPT = EXP22_CKPT_DIR / "TS_R11_strecker_uncat_ep_plus_opt.pkl"
EP_MINUS_FINAL = EXP22_CKPT_DIR / "TS_R11_strecker_uncat_ep_minus.pkl"
EP_PLUS_FINAL = EXP22_CKPT_DIR / "TS_R11_strecker_uncat_ep_plus.pkl"


def _log_s3(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    EXP22_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as lf:
            lf.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


s1._log = _log_s3


def _load_wall_ledger() -> Dict[str, Any]:
    if WALL_LEDGER_JSON.exists():
        with open(WALL_LEDGER_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"stages": {}, "invocations": [], "total_s3_compute_wall_s": 0.0}


def _record_wall(stage: str, delta_s: float, note: str = "") -> Dict[str, Any]:
    EXP22_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = _load_wall_ledger()
    ledger["stages"][stage] = round(float(ledger["stages"].get(stage, 0.0)) + float(delta_s), 3)
    ledger["invocations"].append({
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": stage,
        "wall_s": round(float(delta_s), 3),
        "note": note,
    })
    ledger["total_s3_compute_wall_s"] = round(sum(float(v) for v in ledger["stages"].values()), 3)
    tmp = WALL_LEDGER_JSON.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    os.replace(tmp, WALL_LEDGER_JSON)
    return ledger


def _save_pkl_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _eval_energy_grad(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int,
    spin: int,
    conv_tol: float,
    dm0: Any = None,
) -> Tuple[float, np.ndarray, Any, float]:
    t0 = time.time()
    with s1.isolated_env():
        try:
            e_ha, grad, mf = hr.compute_energy_grad(
                symbols, coords_ang, xc=s1.XC, basis=s1.OPT_BASIS,
                charge=charge, spin=spin, solvent_model=s1.SOLVENT_MODEL,
                eps=s1.EPS_298, conv_tol=conv_tol,
                grid_level=s1.OPT_GRID, lebedev_order=s1.LEB_ORDER, dm0=dm0,
            )
        except RuntimeError:
            e_ha, grad, mf = hr.compute_energy_grad(
                symbols, coords_ang, xc=s1.XC, basis=s1.OPT_BASIS,
                charge=charge, spin=spin, solvent_model=s1.SOLVENT_MODEL,
                eps=s1.EPS_298, conv_tol=conv_tol,
                grid_level=s1.OPT_GRID, lebedev_order=s1.LEB_ORDER, dm0=None,
            )
    dt = time.time() - t0
    return float(e_ha), np.asarray(grad, dtype=float), mf, dt


def _bfgs_step_vector(
    x: np.ndarray,
    f: np.ndarray,
    H: np.ndarray,
    maxstep_A: float,
    n_atoms: int,
) -> np.ndarray:
    omega, V = np.linalg.eigh(0.5 * (H + H.T))
    eig_safe = np.where(np.abs(omega) < 1e-4, 1e-4, np.abs(omega))
    dr = V @ ((V.T @ f) / eig_safe)
    dr_atoms = dr.reshape(n_atoms, 3)
    steplengths = np.linalg.norm(dr_atoms, axis=1)
    longest = float(np.max(steplengths))
    if longest > maxstep_A:
        dr = dr * (maxstep_A / longest)
    return dr


def _bfgs_update_H(
    H: np.ndarray,
    dr: np.ndarray,
    df_neg: np.ndarray,
) -> np.ndarray:
    """Standard BFGS Hessian update: dg = - (f - f0) = df_neg, dr = r - r0."""
    curv = float(np.dot(dr, df_neg))
    if abs(curv) < 1e-10 or curv <= 0.0:
        return H
    Hdr = H @ dr
    denom2 = float(np.dot(dr, Hdr))
    if abs(denom2) < 1e-12:
        return H
    H_new = H + np.outer(df_neg, df_neg) / curv - np.outer(Hdr, Hdr) / denom2
    return 0.5 * (H_new + H_new.T)


def relax_endpoint_checkpointed(
    label: str,
    symbols: Sequence[str],
    init_coords_ang: np.ndarray,
    init_dm0: Any,
    charge: int,
    spin: int,
    opt_ckpt_path: Path,
    final_pkl_path: Path,
    fmax_eV_A: float = 0.015,
    tighten_fmax_eV_A: float = 0.005,
    max_steps: int = 80,
    maxstep_A: float = 0.18,
    alpha_init: float = 70.0,
    deadline_epoch: Optional[float] = None,
    stage_name: str = "ep_opt",
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Per-step checkpointed BFGS relaxation + analytical Hessian (conv_tol=1e-9).
    Returns ('done', ep_clean) or ('paused', None).
    """
    t_call_start = time.time()
    n_atoms = len(symbols)
    ndof = 3 * n_atoms

    if final_pkl_path.exists():
        with open(final_pkl_path, "rb") as f:
            ep_clean = pickle.load(f)
        _log_s3(
            f"[{label}] loaded final {final_pkl_path.name} | E={ep_clean['energy_ha']:.6f} "
            f"N_imag={ep_clean['n_imag']} nu0={ep_clean['freqs_cm1'][0]:.2f} "
            f"maxF={ep_clean['max_force_eV_A']:.5f} wall={ep_clean['wall_s']:.1f}s"
        )
        return "done", ep_clean

    if opt_ckpt_path.exists():
        with open(opt_ckpt_path, "rb") as f:
            st = pickle.load(f)
        _log_s3(
            f"[{label}] RESUMED opt ckpt att={st['attempt']} step={st['nsteps']} "
            f"scf={st['n_scf']} E={st['energy_ha']:.6f} maxF={st['max_f']:.5f} "
            f"accum_wall={st['accum_wall_s']:.1f}s"
        )
    else:
        c0 = np.asarray(init_coords_ang, dtype=float).copy()
        c0 = c0 - r4.center_of_mass_ang(symbols, c0)
        st = {
            "label": label,
            "symbols": list(symbols),
            "charge": int(charge),
            "spin": int(spin),
            "attempt": 0,
            "fmax_target": float(fmax_eV_A),
            "coords_ang": c0,
            "dm0": init_dm0,
            "energy_ha": None,
            "grad_ha_bohr": None,
            "max_f": None,
            "rms_f": None,
            "H": np.eye(ndof) * float(alpha_init),
            "r0": None,
            "f0": None,
            "nsteps": 0,
            "n_scf": 0,
            "accum_wall_s": 0.0,
            "history": [],
            "opt_done": False,
        }

    # Ensure initial energy/gradient evaluated
    if st["energy_ha"] is None:
        e0, g0, mf0, dt0 = _eval_energy_grad(
            symbols, st["coords_ang"], charge, spin, conv_tol=s1.CONV_OPT, dm0=st["dm0"]
        )
        max_f, rms_f = s1._forces_metrics(g0)
        st["energy_ha"] = e0
        st["grad_ha_bohr"] = g0
        st["max_f"] = max_f
        st["rms_f"] = rms_f
        st["dm0"] = mf0.make_rdm1()
        st["n_scf"] += 1
        st["accum_wall_s"] += dt0
        st["history"].append({
            "att": st["attempt"], "step": st["nsteps"], "E_ha": round(e0, 8),
            "max_f": round(max_f, 5), "rms_f": round(rms_f, 5), "dt_s": round(dt0, 2),
        })
        _save_pkl_atomic(opt_ckpt_path, st)
        _log_s3(f"  [{label} init] E={e0:.6f} maxF={max_f:.4f} eV/A ({dt0:.1f}s)")

    while True:
        # Optimization loop for current attempt
        while not st["opt_done"]:
            if st["max_f"] <= st["fmax_target"]:
                st["opt_done"] = True
                _save_pkl_atomic(opt_ckpt_path, st)
                _log_s3(
                    f"  [{label} att={st['attempt']}] CONVERGED step={st['nsteps']} "
                    f"scf={st['n_scf']} E={st['energy_ha']:.6f} maxF={st['max_f']:.5f} <= {st['fmax_target']:.4f}"
                )
                break
            if st["nsteps"] >= max_steps:
                st["opt_done"] = True
                _save_pkl_atomic(opt_ckpt_path, st)
                _log_s3(
                    f"  [{label} att={st['attempt']}] MAX_STEPS={max_steps} reached "
                    f"E={st['energy_ha']:.6f} maxF={st['max_f']:.5f} eV/A"
                )
                break
            if deadline_epoch is not None and (deadline_epoch - time.time()) < 22.0:
                _save_pkl_atomic(opt_ckpt_path, st)
                call_dt = time.time() - t_call_start
                _record_wall(stage_name, call_dt, f"paused at att={st['attempt']} step={st['nsteps']} maxF={st['max_f']:.5f}")
                _log_s3(f"  [{label}] PAUSED cleanly before deadline (step={st['nsteps']}, maxF={st['max_f']:.5f})")
                return "paused", None

            x = st["coords_ang"].reshape(-1)
            f = (-st["grad_ha_bohr"] * hr.HA_PER_BOHR_TO_EV_PER_ANG).reshape(-1)
            if st["r0"] is not None and st["f0"] is not None:
                st["H"] = _bfgs_update_H(st["H"], x - st["r0"], -(f - st["f0"]))

            # Adaptive maxstep: gently damp near convergence if oscillating
            ms_use = maxstep_A if st["max_f"] > 0.08 else min(maxstep_A, 0.12)
            dr = _bfgs_step_vector(x, f, st["H"], ms_use, n_atoms)

            # Simple energy guard: halve step up to 2 times if uphill > 0.002 Ha (~1.25 kcal/mol)
            accepted = False
            for ls in range(3):
                scale = 0.5 ** ls
                cand_coords = (x + scale * dr).reshape(n_atoms, 3)
                cand_coords = cand_coords - r4.center_of_mass_ang(symbols, cand_coords)
                dist_max = float(np.max(np.linalg.norm(cand_coords - st["coords_ang"], axis=1)))
                use_dm = st["dm0"] if dist_max <= 0.35 else None
                e_new, g_new, mf_new, dt = _eval_energy_grad(
                    symbols, cand_coords, charge, spin, conv_tol=s1.CONV_OPT, dm0=use_dm
                )
                st["n_scf"] += 1
                st["accum_wall_s"] += dt
                dE_ha = e_new - st["energy_ha"]
                max_f_new, rms_f_new = s1._forces_metrics(g_new)
                if dE_ha <= 0.0025 or ls == 2:
                    # Keep r0/f0 relative to previous coords before COM recentering
                    st["r0"] = x.copy()
                    st["f0"] = f.copy()
                    # Realign candidate only slightly: COM shift doesn't change internal grad/H
                    st["coords_ang"] = cand_coords
                    st["energy_ha"] = e_new
                    st["grad_ha_bohr"] = g_new
                    st["max_f"] = max_f_new
                    st["rms_f"] = rms_f_new
                    st["dm0"] = mf_new.make_rdm1()
                    st["nsteps"] += 1
                    st["history"].append({
                        "att": st["attempt"], "step": st["nsteps"], "E_ha": round(e_new, 8),
                        "dE_kcal": round(dE_ha * hr.HA_TO_KCAL_MOL, 4),
                        "max_f": round(max_f_new, 5), "rms_f": round(rms_f_new, 5),
                        "ls": ls, "dt_s": round(dt, 2),
                    })
                    _save_pkl_atomic(opt_ckpt_path, st)
                    if st["nsteps"] <= 5 or st["nsteps"] % 5 == 0 or max_f_new <= st["fmax_target"] or ls > 0:
                        _log_s3(
                            f"  [{label} a{st['attempt']}#{st['nsteps']}] E={e_new:.6f} "
                            f"dE={dE_ha*hr.HA_TO_KCAL_MOL:+.3f} maxF={max_f_new:.4f} ls={ls} ({dt:.1f}s)"
                        )
                    accepted = True
                    break
                else:
                    _log_s3(
                        f"  [{label} a{st['attempt']}#{st['nsteps']+1} ls={ls}] uphill "
                        f"dE={dE_ha*hr.HA_TO_KCAL_MOL:+.3f} kcal/mol -> halving step ({dt:.1f}s)"
                    )
                    if deadline_epoch is not None and (deadline_epoch - time.time()) < 22.0:
                        _save_pkl_atomic(opt_ckpt_path, st)
                        call_dt = time.time() - t_call_start
                        _record_wall(stage_name, call_dt, f"paused during ls at step={st['nsteps']}")
                        return "paused", None
            if not accepted:
                break

        # Exact analytical Hessian at conv_tol=1e-9 (needs ~70-95s for 7 atoms)
        if deadline_epoch is not None and (deadline_epoch - time.time()) < 110.0:
            _save_pkl_atomic(opt_ckpt_path, st)
            call_dt = time.time() - t_call_start
            _record_wall(stage_name, call_dt, f"opt_done; paused before analytical Hessian (maxF={st['max_f']:.5f})")
            _log_s3(
                f"  [{label}] opt_done (maxF={st['max_f']:.5f}) — PAUSED cleanly before analytical Hessian "
                f"(rem={deadline_epoch - time.time():.1f}s < 110s)"
            )
            return "paused", None

        _log_s3(
            f"  [{label} att={st['attempt']}] running exact DF-{s1.XC}/{s1.OPT_BASIS} "
            f"IEF-PCM(eps=78.4, g=2, l=17, conv=1e-9) analytical Hessian..."
        )
        t_h0 = time.time()
        with s1.isolated_env():
            e_h, g_h, hess, mf_h = hr.compute_analytical_hessian(
                symbols, st["coords_ang"], xc=s1.XC, basis=s1.OPT_BASIS,
                charge=charge, spin=spin, solvent_model=s1.SOLVENT_MODEL,
                eps=s1.EPS_298, conv_tol=s1.CONV_FINAL,
                grid_level=s1.OPT_GRID, lebedev_order=s1.LEB_ORDER,
                mf=None, dm0=st["dm0"],
            )
        dt_h = time.time() - t_h0
        st["accum_wall_s"] += dt_h
        st["energy_ha"] = float(e_h)
        st["grad_ha_bohr"] = np.asarray(g_h, dtype=float)
        st["dm0"] = mf_h.make_rdm1()
        max_f, rms_f = s1._forces_metrics(g_h)
        st["max_f"] = max_f
        st["rms_f"] = rms_f
        ha = hr.harmonic_analysis(symbols, st["coords_ang"], hess)
        _log_s3(
            f"  [{label} att={st['attempt']}] HESS DONE ({dt_h:.1f}s) | E={e_h:.6f} "
            f"maxF={max_f:.5f} N_imag={ha['n_imag']} nu0={ha['freqs_cm1'][0]:.2f} "
            f"nu1={ha['freqs_cm1'][1]:.2f} cm^-1"
        )

        # If N_imag == 0, OR we already tightened once (attempt >= 1), finalize!
        if ha["n_imag"] == 0 or st["attempt"] >= 1:
            dip_mag, dip_vec = r4.com_dipole_debye(mf_h, symbols, st["coords_ang"])
            ep_clean = {
                "label": label,
                "symbols": list(symbols),
                "coords_ang": st["coords_ang"].copy(),
                "energy_ha": float(e_h),
                "charge": int(charge),
                "spin": int(spin),
                "xc": s1.XC,
                "basis": s1.OPT_BASIS,
                "solvent_model": s1.SOLVENT_MODEL,
                "eps": float(s1.EPS_298),
                "grid_level": int(s1.OPT_GRID),
                "lebedev_order": int(s1.LEB_ORDER),
                "conv_tol_opt": float(s1.CONV_OPT),
                "conv_tol_final": float(s1.CONV_FINAL),
                "converged": bool(max_f <= max(fmax_eV_A, st["fmax_target"])),
                "n_steps": int(st["nsteps"]),
                "n_scf_calls": int(st["n_scf"]),
                "n_attempts": int(st["attempt"] + 1),
                "max_force_eV_A": float(max_f),
                "rms_force_eV_A": float(rms_f),
                "dipole_debye": float(dip_mag),
                "dipole_com_debye": float(dip_mag),
                "dipole_com_vec_debye": [float(v) for v in dip_vec],
                "dipole_origin": "center_of_mass",
                "hessian_ha_bohr2": hr.hess_4d_to_2d(hess),
                "freqs_cm1": [float(x) for x in ha["freqs_cm1"]],
                "n_imag": int(ha["n_imag"]),
                "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
                "is_linear": bool(ha["is_linear"]),
                "inertia_amu_ang2": [float(x) for x in ha["inertia_amu_ang2"]],
                "wall_s": round(float(st["accum_wall_s"]), 2),
                "history_tail": st["history"][-10:],
            }
            _save_pkl_atomic(final_pkl_path, ep_clean)
            _save_pkl_atomic(opt_ckpt_path, st)
            call_dt = time.time() - t_call_start
            _record_wall(stage_name, call_dt, f"DONE N_imag={ha['n_imag']} nu0={ha['freqs_cm1'][0]:.2f} maxF={max_f:.5f}")
            return "done", ep_clean

        # Attempt 0 had imaginary mode(s): nudge along mode 0 and tighten to tighten_fmax_eV_A!
        mode0 = ha["modes_cart"][:, 0].reshape(-1, 3)
        max_disp = float(np.max(np.linalg.norm(mode0, axis=1)))
        nudge = 0.12 if abs(ha["freqs_cm1"][0]) < 50.0 else 0.08
        new_c = st["coords_ang"] + mode0 * (nudge / max(max_disp, 1e-8))
        new_c = new_c - r4.center_of_mass_ang(symbols, new_c)
        st["attempt"] = 1
        st["fmax_target"] = float(tighten_fmax_eV_A)
        st["coords_ang"] = new_c
        st["opt_done"] = False
        st["r0"] = None
        st["f0"] = None
        st["H"] = np.eye(ndof) * float(alpha_init)
        st["nsteps"] = 0
        e_n, g_n, mf_n, dt_n = _eval_energy_grad(
            symbols, new_c, charge, spin, conv_tol=s1.CONV_OPT, dm0=st["dm0"]
        )
        max_f_n, rms_f_n = s1._forces_metrics(g_n)
        st["energy_ha"] = e_n
        st["grad_ha_bohr"] = g_n
        st["max_f"] = max_f_n
        st["rms_f"] = rms_f_n
        st["dm0"] = mf_n.make_rdm1()
        st["n_scf"] += 1
        st["accum_wall_s"] += dt_n
        _save_pkl_atomic(opt_ckpt_path, st)
        _log_s3(
            f"  [{label}] nudged {nudge:.2f} A along imag mode0 ({ha['freqs_cm1'][0]:.2f} cm^-1); "
            f"tightening fmax -> {tighten_fmax_eV_A:.4f} eV/A (E={e_n:.6f}, maxF={max_f_n:.4f})"
        )


def _bond_audit_r11(
    irc_state: Dict[str, Any],
    ts_res: Dict[str, Any],
    ep_plus: Dict[str, Any],
    ep_minus: Dict[str, Any],
) -> Dict[str, Any]:
    syms = list(ts_res["symbols"])
    plus_last = irc_state["branches"]["plus"]["steps"][-1]
    minus_last = irc_state["branches"]["minus"]["steps"][-1]
    d_plus_unrel = s1._key_distances_r11(syms, np.asarray(plus_last["coords_ang"], dtype=float))
    d_minus_unrel = s1._key_distances_r11(syms, np.asarray(minus_last["coords_ang"], dtype=float))
    d_ts = s1._key_distances_r11(syms, np.asarray(ts_res["coords_ang"], dtype=float))
    d_plus_rel = s1._key_distances_r11(syms, np.asarray(ep_plus["coords_ang"], dtype=float))
    d_minus_rel = s1._key_distances_r11(syms, np.asarray(ep_minus["coords_ang"], dtype=float))
    return {
        "atom_index_map": {"0": "C(CH2O)", "1": "O(CH2O)", "2": "H(CH2O)", "3": "H(CH2O)", "4": "C(HCN)", "5": "N(HCN)", "6": "H(HCN/OH)"},
        "unrelaxed_gs2_plus_last_step": {"step": int(plus_last["step"]), "key_distances_A": d_plus_unrel},
        "relaxed_ep_plus_CH2O_HCN": {"key_distances_A": d_plus_rel},
        "ts_saddle": {"key_distances_A": d_ts},
        "unrelaxed_gs2_minus_last_step": {"step": int(minus_last["step"]), "key_distances_A": d_minus_unrel},
        "relaxed_ep_minus_HOCH2CN": {"key_distances_A": d_minus_rel},
        "safdi_s2_low1_prose_correction": (
            f"Sprint #2 prose in irc_verified_blocker mistakenly quoted HOCH2CN bond lengths "
            f"(C-C 1.501 A, C-O 1.400 A, O-H 0.969 A, C-N 1.162 A). Actual exp22_irc_r11.json/pkl "
            f"unrelaxed GS2 minus step {int(minus_last['step'])} values are: "
            f"C0-C4={d_minus_unrel['C0_C4']:.4f} A, C0-O1={d_minus_unrel['C0_O1']:.4f} A, "
            f"O1-H6={d_minus_unrel['O1_H6']:.4f} A, C4-N5={d_minus_unrel['C4_N5']:.4f} A. "
            f"Relaxed N_imag={ep_minus['n_imag']} ep_minus (HOCH2CN) values are: "
            f"C0-C4={d_minus_rel['C0_C4']:.4f} A, C0-O1={d_minus_rel['C0_O1']:.4f} A, "
            f"O1-H6={d_minus_rel['O1_H6']:.4f} A, C4-N5={d_minus_rel['C4_N5']:.4f} A."
        ),
    }


def _build_or_load_hoch2cn_monomer(
    ep_minus: Dict[str, Any], mon_cache: Dict[str, Dict[str, Any]]
) -> float:
    """Reuse relaxed N_imag=0 ep_minus as HOCH2CN monomer; returns new compute wall_s."""
    if "HOCH2CN" in mon_cache:
        return 0.0
    syms = list(ep_minus["symbols"])
    ref_sig = Counter(hr.covalent_bond_signature(
        r4.MONOMER_DEFS["HOCH2CN"]["symbols"],
        np.asarray(r4.MONOMER_DEFS["HOCH2CN"]["coords"], dtype=float),
    ))
    ep_sig = Counter(hr.covalent_bond_signature(syms, ep_minus["coords_ang"]))
    comps = s2._count_connected_components(syms, ep_minus["coords_ang"])
    if (
        len(comps) == 1
        and s1._bond_dist_score(ep_sig, ref_sig) == 0
        and ep_minus["n_imag"] == 0
        and ep_minus["max_force_eV_A"] <= 0.015
    ):
        t0 = time.time()
        mon_cache["HOCH2CN"] = s2._build_monomer_from_endpoint("HOCH2CN", ep_minus, sigma=1)
        dt = time.time() - t0
        _record_wall("mon_HOCH2CN_sp_thermo", dt, "Reused relaxed ep_minus + TZVP SP eps=78.4/60.9 + native thermo")
        return dt
    raise RuntimeError(
        f"ep_minus does not match single-component N_imag=0 HOCH2CN: comps={len(comps)}, "
        f"bond_diff={s1._bond_dist_score(ep_sig, ref_sig)}, n_imag={ep_minus['n_imag']}, "
        f"maxF={ep_minus['max_force_eV_A']}"
    )


def _coords_match(c1: Any, c2: Any, tol: float = 1e-5) -> bool:
    a = np.asarray(c1, dtype=float)
    b = np.asarray(c2, dtype=float)
    if a.shape != b.shape:
        return False
    return float(np.max(np.abs(a - b))) <= tol


def _extract_eckart_summary(kin: Dict[str, Any], T_key: str) -> Dict[str, Any]:
    e = kin["by_temperature"][T_key]
    sm = e.get("separated_multimolecular", {})
    return {
        "T_K": e["T_K"],
        "eps": e.get("eps_electronic_used"),
        "V1_ZPE_fwd_kcal_mol": e["dE_ZPE_fwd_kcal_mol"],
        "V2_ZPE_rev_kcal_mol": e["dE_ZPE_rev_kcal_mol"],
        "dE_el_fwd_cx_kcal_mol": e["dE_el_fwd_kcal_mol"],
        "dE_el_rev_cx_kcal_mol": e["dE_el_rev_kcal_mol"],
        "dG_dag_fwd_cx_rrho_kcal_mol": e["dG_dag_fwd_rrho_kcal_mol"],
        "dG_dag_rev_cx_rrho_kcal_mol": e["dG_dag_rev_rrho_kcal_mol"],
        "dG_rxn_cx_rrho_kcal_mol": e["dG_rxn_rrho_kcal_mol"],
        "closure_err_kcal_mol": e["thermodynamic_closure_err_kcal_mol"],
        "kappa_wigner": e["kappa_wigner"],
        "kappa_eckart": e["kappa_eckart"],
        "t_half_unimol_cx_eckart_human": e.get("primary_half_life_human"),
        "dG_dag_sep_1M_rrho_kcal_mol": sm.get("dG_dag_1M_rrho_kcal_mol"),
        "std_states_0p1M_and_1M": sm.get("standard_states_0p1M_and_1M"),
    }


def _save_s3_payload(
    results: Dict[str, Any],
    mon_cache: Dict[str, Dict[str, Any]],
    r08_bsse_standalone: Optional[Dict[str, Any]],
    r08_eps_standalone: Optional[Dict[str, Any]],
    grid_info: Dict[str, str],
    std_state_check: Dict[str, Any],
    rrho_code_check: Dict[str, Any],
    inherited_wall_info: Dict[str, Any],
    call_start: float,
) -> Dict[str, Any]:
    ledger = _load_wall_ledger()
    elapsed_real_s = round(float(ledger["total_s3_compute_wall_s"]), 2)
    r11 = results.get("TS_R11_strecker_uncat", {})
    r08 = results.get("TS_R08_w1", {})

    r08_vs_ts8 = None
    if r08 and "kinetics_tzvp_eps78p4" in r08:
        with open(s1.S3_R08_JSON, "r", encoding="utf-8") as f:
            r3_anchor = json.load(f).get("rung3_anchor", {})
        if r3_anchor:
            r08_298 = r08["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
            r08_353_78 = r08["kinetics_tzvp_eps78p4"]["by_temperature"]["353.15K"]
            r08_353_61 = r08["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
            r08_vs_ts8 = {
                "anchor_id": r3_anchor.get("id"),
                "anchor_t_half_unimol_298K_s": r3_anchor.get("t_half_eckart_298K_s"),
                "ts_r08w1_298K_eps78p4_dG_55p5M_kcal_mol": r08_298["separated_multimolecular"]["dG_dag_at_partner_conc_rrho_kcal_mol"],
                "ts_r08w1_298K_eps78p4_t_half_55p5M_human": r08_298["separated_multimolecular"]["half_life_pseudo_human"],
                "ts_r08w1_353K_eps78p4_dG_55p5M_kcal_mol": r08_353_78["separated_multimolecular"]["dG_dag_at_partner_conc_rrho_kcal_mol"],
                "ts_r08w1_353K_eps78p4_t_half_55p5M_human": r08_353_78["separated_multimolecular"]["half_life_pseudo_human"],
                "ts_r08w1_353K_eps60p9_dG_55p5M_kcal_mol": r08_353_61["separated_multimolecular"]["dG_dag_at_partner_conc_rrho_kcal_mol"],
                "ts_r08w1_353K_eps60p9_t_half_55p5M_human": r08_353_61["separated_multimolecular"]["half_life_pseudo_human"],
            }

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "rung": 4,
        "sprint": 3,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "expert_id": "water_kinetics_physicist",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": {
            "opt_hess_irc": f"DF-{s1.XC}/{s1.OPT_BASIS} (auxbasis={s1.AUXBASIS}) + {s1.SOLVENT_MODEL}(eps={s1.EPS_298}, leb={s1.LEB_ORDER}, grid={s1.OPT_GRID}, conv_opt={s1.CONV_OPT}, conv_final={s1.CONV_FINAL})",
            "irc_algorithm": "Mass-weighted Gonzalez-Schlegel 2nd-order (GS2) with Bofill Hessian updates + Eckart TR projection + checkpointed BFGS endpoint relaxation (N_imag=0)",
            "sp_upgrade_298K_353K": f"DF-{s1.XC}/{s1.SP_BASIS} (auxbasis={s1.AUXBASIS}) + {s1.SOLVENT_MODEL}(eps={s1.EPS_298}, leb={s1.LEB_ORDER}, grid={s1.SP_GRID}, conv_tol={s1.CONV_FINAL})",
            "sp_dielectric_353K": f"DF-{s1.XC}/{s1.SP_BASIS} (auxbasis={s1.AUXBASIS}) + {s1.SOLVENT_MODEL}(eps={s1.EPS_353}, leb={s1.LEB_ORDER}, grid={s1.SP_GRID}, conv_tol={s1.CONV_FINAL})",
            "bsse_method": f"Gas-phase Boys-Bernardi 3-body counterpoise DF-{s1.XC}/{{def2-SVP, def2-TZVP}} (auxbasis={s1.AUXBASIS}, grid=3, symmetry=False)",
            "dft_grid_scheme": grid_info,
            "symmetry": False,
            "frozen_atoms": False,
            "pyscf_threads": 1,
            "zero_fitted_rate_constants": True,
        },
        "safdi_s2_audit_fixes": {
            "low1_bond_length_correction": (
                r11.get("bond_length_audit", {}).get("safdi_s2_low1_prose_correction")
                if r11 else "Pending TS_R11 finalize."
            ),
            "low4_elapsed_wall_s_fix": (
                "Accumulates exact real Python compute durations across every exp22 Sprint #3 stage "
                f"in {WALL_LEDGER_JSON.relative_to(REPO_ROOT)} (elapsed_wall_s={elapsed_real_s:.2f}s), "
                "replacing the 0.01 s post-timeout finalize artifact."
            ),
            "standard_state_verification": rrho_code_check,
            "grid_parity_disclosure": (
                f"PySCF default integration grid is becke_scheme={grid_info['becke_scheme']} "
                f"(NOT stratmann), prune={grid_info['prune']}, radi_method={grid_info['radi_method']}."
            ),
        },
        "elapsed_wall_s": elapsed_real_s,
        "wall_breakdown_s3": ledger["stages"],
        "inherited_wall_s1_s2_note": inherited_wall_info,
        "summary": {
            "ts_ids_processed": list(results.keys()),
            "ts_verified": [k for k, v in results.items() if v.get("ts_verified")],
            "irc_verified": [k for k, v in results.items() if v.get("irc_verified")],
            "verified_valleys_n_imag_0_in_this_file": sorted([
                name for name, m in mon_cache.items() if m["opt"]["n_imag"] == 0
            ]),
            "ts_r11_irc_verified": bool(r11.get("irc_verified", False)),
            "ts_r08_w1_irc_verified": bool(r08.get("irc_verified", False)),
            "elapsed_wall_s": elapsed_real_s,
            "this_invocation_wall_s": round(time.time() - call_start, 2),
        },
        "transition_states": results,
        "monomers": {k: s2._serialize_monomer_clean(v) for k, v in mon_cache.items()},
        "head_to_head_vs_TS8_anchor": r08_vs_ts8,
        "r08_w1_boys_bernardi_bsse_3body": r08_bsse_standalone,
        "r08_w1_eps60p9_and_separated_kinetics": r08_eps_standalone,
        "declared_assumptions": [
            "Symmetry=False, no FixAtoms, 1 PySCF thread, explicit auxbasis=def2-universal-jkfit everywhere.",
            f"DFT integration grid parity: PySCF default becke_scheme={grid_info['becke_scheme']} (NOT stratmann), prune={grid_info['prune']}, radi_method={grid_info['radi_method']}; grid_level=2 for opt/Hess/IRC (def2-SVP), grid_level=3 for SP/BSSE (def2-TZVP); IEF-PCM lebedev_order=17.",
            "Optimization used conv_tol=1e-8 (r4.CONV_TOL_OPT); final analytical Hessians and all def2-TZVP SPs used conv_tol=1e-9 (r4.CONV_TOL_FINAL).",
            "Standard-state 1 atm -> 1 M compression uses exact ideal-gas RT*ln(RT/P) in compute_rrho_thermo: +1.89433 kcal/mol at 298.15 K (V_m=24.4654 L/mol) and +2.36259 kcal/mol at 353.15 K (V_m=28.9786 L/mol).",
            "353.15 K eps=60.9 sensitivity keeps DF-B3LYP/def2-SVP(eps=78.4) RRHO thermal corrections and swaps electronic energies to DF-B3LYP/def2-TZVP(eps=60.9).",
            "Boys-Bernardi 3-body counterpoise BSSE on TS_R08_w1 is evaluated strictly in gas phase (zero PCM/gas mixing) with ghost atoms using identical basis/auxbasis/grid=3.",
            "TS_R11_strecker_uncat Sprint 3 CCSD(T)/cc-pVDZ T1 diagnostic = 0.024566 (>0.020 preferred, <=0.025 hard flag in locked_rubric.json) — DFT zwitterionic barrier carries multi-reference/method caveat.",
            "k_diff(T) = 7e9 * (T/298.15) M^-1 s^-1; imag_freq_cm1 is explicitly null for all N_imag=0 stationary points.",
        ],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT_JSON.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, OUTPUT_JSON)
    return payload


def _finalize_r11(
    mon_cache: Dict[str, Dict[str, Any]],
    s2_data: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.time()
    with open(TS_R11_PKL, "rb") as f:
        ts_res = pickle.load(f)
    with open(IRC_R11_PKL, "rb") as f:
        irc_state = pickle.load(f)
    with open(EP_PLUS_FINAL, "rb") as f:
        ep_plus = pickle.load(f)
    with open(EP_MINUS_FINAL, "rb") as f:
        ep_minus = pickle.load(f)

    syms = list(ts_res["symbols"])
    charge = int(ts_res["charge"])
    spin = int(ts_res["spin"])
    kdist_fn = s1._key_dist_fn("TS_R11_strecker_uncat")

    # Build/reuse HOCH2CN monomer directly from ep_minus (computes TZVP SP 78.4/60.9 + native thermo if new)
    _build_or_load_hoch2cn_monomer(ep_minus, mon_cache)

    both_branches_done = (
        irc_state["branches"]["plus"]["status"] == "done"
        and irc_state["branches"]["minus"]["status"] == "done"
    )
    both_handoff = (
        bool(irc_state["branches"]["plus"]["converged_valley_handoff"])
        and bool(irc_state["branches"]["minus"]["converged_valley_handoff"])
    )

    ba = Counter(hr.covalent_bond_signature(syms, ep_plus["coords_ang"]))
    bb = Counter(hr.covalent_bond_signature(syms, ep_minus["coords_ang"]))
    r_sig = Counter()
    for m in ("CH2O", "HCN"):
        mo = mon_cache[m]["opt"]
        r_sig.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))
    p_sig = Counter(hr.covalent_bond_signature(mon_cache["HOCH2CN"]["opt"]["symbols"], mon_cache["HOCH2CN"]["opt"]["coords_ang"]))

    score_pm = s1._bond_dist_score(ba, r_sig) + s1._bond_dist_score(bb, p_sig)
    score_mp = s1._bond_dist_score(bb, r_sig) + s1._bond_dist_score(ba, p_sig)
    if score_mp < score_pm:
        r_side, p_side, r_res, p_res, bond_mismatch = "minus", "plus", ep_minus, ep_plus, score_mp
    else:
        r_side, p_side, r_res, p_res, bond_mismatch = "plus", "minus", ep_plus, ep_minus, score_pm

    r_bonds = s1._bond_list(syms, r_res["coords_ang"])
    p_bonds = s1._bond_list(syms, p_res["coords_ang"])
    r_comps = s2._count_connected_components(syms, r_res["coords_ang"])
    p_comps = s2._count_connected_components(syms, p_res["coords_ang"])
    r_formulas = s2._component_formulas(syms, r_comps)
    p_formulas = s2._component_formulas(syms, p_comps)

    both_minima = bool(r_res["n_imag"] == 0 and p_res["n_imag"] == 0)
    stoich_match = bool(sorted(r_formulas) == ["CH2O", "CHN"] and sorted(p_formulas) == ["C2H3NO"])
    distinct = bool(
        r_bonds != p_bonds
        or hr.sorted_element_distance_rmsd(syms, r_res["coords_ang"], p_res["coords_ang"]) > 0.20
    )
    bond_change = bool(r_bonds != p_bonds)

    r_ms = [s for m in ("CH2O", "HCN") for s in r4.MONOMER_DEFS[m]["symbols"]]
    r_mq = sum(int(r4.MONOMER_DEFS[m]["charge"]) for m in ("CH2O", "HCN"))
    r_msp = [int(r4.MONOMER_DEFS[m]["spin"]) for m in ("CH2O", "HCN")]
    p_ms = list(r4.MONOMER_DEFS["HOCH2CN"]["symbols"])
    p_mq = int(r4.MONOMER_DEFS["HOCH2CN"]["charge"])
    p_msp = [int(r4.MONOMER_DEFS["HOCH2CN"]["spin"])]
    acb = hr.verify_atom_charge_balance(r_ms, r_mq, sum(r_msp), syms, charge, spin, p_ms, p_mq, sum(p_msp))
    acb["spin_strict_check"] = r4.verify_reaction_spin_balance(r_msp, spin, p_msp)
    acb_irc = hr.verify_atom_charge_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"], syms, charge, spin,
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )
    acb_irc["spin_strict_check"] = r4.verify_reaction_spin_balance([r_res["spin"]], spin, [p_res["spin"]])

    # TZVP SP upgrades at eps=78.4 and eps=60.9 (reuse verified exact-coord ts11 SPs from S2 and reused HOCH2CN SPs)
    t_sp0 = time.time()
    s2_r11 = s2_data.get("transition_states", {}).get("TS_R11_strecker_uncat", {})
    with s1.isolated_env():
        sp_r_78 = r4.compute_sp(syms, r_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_298)
        sp_r_61 = r4.compute_sp(syms, r_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_353)

        if (
            s2_r11
            and "sp_single_points" in s2_r11
            and _coords_match(s2_r11["ts"]["coords_ang"], ts_res["coords_ang"], tol=1e-5)
        ):
            sp_t_78 = dict(s2_r11["sp_single_points"]["ts_eps78p4"])
            sp_t_61 = dict(s2_r11["sp_single_points"]["ts_eps60p9"])
            sp_t_source = "reused_exact_coord_match_exp22_s2"
        else:
            sp_t_78 = r4.compute_sp(syms, ts_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_298)
            sp_t_61 = r4.compute_sp(syms, ts_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_353)
            sp_t_source = "freshly_computed_s3"

        if mon_cache["HOCH2CN"]["seed_source"] == f"reused_exact_irc_endpoint_{p_res['label']}":
            sp_p_78 = dict(mon_cache["HOCH2CN"]["sp"])
            sp_p_61 = dict(mon_cache["HOCH2CN"]["sp_eps60p9"])
            sp_p_source = "reused_exact_irc_endpoint_mon_HOCH2CN"
        else:
            sp_p_78 = r4.compute_sp(syms, p_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_298)
            sp_p_61 = r4.compute_sp(syms, p_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_353)
            sp_p_source = "freshly_computed_s3"

        tx_r = r4.native_pyscf_thermo_crosscheck(r_res, T_K=298.15, P_atm=1.0, rot_sym=1)
        tx_t = r4.native_pyscf_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
        tx_p = r4.native_pyscf_thermo_crosscheck(p_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    dt_sp = time.time() - t_sp0
    _record_wall("r11_finalize_sp_and_thermo", dt_sp, f"ep_plus TZVP eps=78.4/60.9 + thermo (ts={sp_t_source}, p={sp_p_source})")

    sep_mons = [mon_cache["CH2O"], mon_cache["HCN"]]
    prod_mons = [mon_cache["HOCH2CN"]]
    e_ov_78 = {"reactant": sp_r_78["energy_ha"], "ts": sp_t_78["energy_ha"], "product": sp_p_78["energy_ha"], "sep": [m["sp"]["energy_ha"] for m in sep_mons]}
    e_ov_61 = {"reactant": sp_r_61["energy_ha"], "ts": sp_t_61["energy_ha"], "product": sp_p_61["energy_ha"], "sep": [m["sp_eps60p9"]["energy_ha"] for m in sep_mons]}
    e_ov_svp = {"reactant": r_res["energy_ha"], "ts": ts_res["energy_ha"], "product": p_res["energy_ha"], "sep": [m["opt"]["energy_ha"] for m in sep_mons]}

    kin_svp = s1._enrich_kinetics_with_conc_table(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(298.15, 353.15), reactant_sigma=1, ts_sigma=1, product_sigma=1),
        "TS_R11_strecker_uncat", sep_mons, ts_res, r_res, p_res, e_ov_svp, 0, 0.1, s1.EPS_298, True,
    )
    kin_tzvp_78 = s1._enrich_kinetics_with_conc_table(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(298.15, 353.15), reactant_sigma=1, ts_sigma=1, product_sigma=1, energy_override_ha=e_ov_78),
        "TS_R11_strecker_uncat", sep_mons, ts_res, r_res, p_res, e_ov_78, 0, 0.1, s1.EPS_298, True,
    )
    kin_tzvp_61_353 = s1._enrich_kinetics_with_conc_table(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(353.15,), reactant_sigma=1, ts_sigma=1, product_sigma=1, energy_override_ha=e_ov_61),
        "TS_R11_strecker_uncat", sep_mons, ts_res, r_res, p_res, e_ov_61, 0, 0.1, s1.EPS_353, True,
    )

    def _g_mon(mon: Dict[str, Any], e_ha: float, T_K: float) -> float:
        mo = mon["opt"]
        ha = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
        return hr.compute_rrho_thermo(
            e_ha, mo["symbols"], mo["coords_ang"], ha["freqs_cm1"],
            ha["inertia_amu_ang2"], ha["is_linear"], T_K=T_K, rot_sym=mon["sigma"], spin=mo["spin"],
        )["G_1M_rrho_ha"]

    dG_rxn_sep_78_298 = round((sum(_g_mon(m, m["sp"]["energy_ha"], 298.15) for m in prod_mons) - sum(_g_mon(m, m["sp"]["energy_ha"], 298.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL, 4)
    dG_rxn_sep_78_353 = round((sum(_g_mon(m, m["sp"]["energy_ha"], 353.15) for m in prod_mons) - sum(_g_mon(m, m["sp"]["energy_ha"], 353.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL, 4)
    dG_rxn_sep_61_353 = round((sum(_g_mon(m, m["sp_eps60p9"]["energy_ha"], 353.15) for m in prod_mons) - sum(_g_mon(m, m["sp_eps60p9"]["energy_ha"], 353.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL, 4)

    # Complexation binding energies (CH2O+HCN complex vs separated monomers)
    dE_bind_svp = round((r_res["energy_ha"] - sum(m["opt"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL, 4)
    dE_bind_tzvp_78 = round((sp_r_78["energy_ha"] - sum(m["sp"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL, 4)
    dE_bind_tzvp_61 = round((sp_r_61["energy_ha"] - sum(m["sp_eps60p9"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL, 4)

    dE_ts_rc_78 = (sp_t_78["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_ts_rc_61 = (sp_t_61["energy_ha"] - sp_r_61["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_ts_sep_78 = (sp_t_78["energy_ha"] - sum(m["sp"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dE_ts_sep_61 = (sp_t_61["energy_ha"] - sum(m["sp_eps60p9"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dE_rxn_rc_78 = (sp_p_78["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_rxn_rc_61 = (sp_p_61["energy_ha"] - sp_r_61["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_sep_svp = (ts_res["energy_ha"] - sum(m["opt"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dE_rc_svp = (ts_res["energy_ha"] - r_res["energy_ha"]) * hr.HA_TO_KCAL_MOL

    k298 = kin_tzvp_78["by_temperature"]["298.15K"]
    k353_78 = kin_tzvp_78["by_temperature"]["353.15K"]
    k353_61 = kin_tzvp_61_353["by_temperature"]["353.15K"]
    closure_298 = float(k298["thermodynamic_closure_err_kcal_mol"])
    closure_353 = float(k353_78["thermodynamic_closure_err_kcal_mol"])
    closure_353_61 = float(k353_61["thermodynamic_closure_err_kcal_mol"])
    max_closure = max(closure_298, closure_353, closure_353_61)

    irc_verified = bool(
        ts_res["ts_verified"]
        and both_branches_done
        and both_handoff
        and both_minima
        and stoich_match
        and distinct
        and bond_change
        and bond_mismatch == 0
        and acb["balanced"]
        and acb["spin_strict_check"]["spin_ok"]
        and acb_irc["balanced"]
        and acb_irc["spin_strict_check"]["spin_ok"]
        and max_closure <= 0.001
    )

    top_h = max(ts_res["h_imag_participation"].items(), key=lambda kv: kv[1])[0] if ts_res["h_imag_participation"] else None
    kie_top_h = None
    if top_h is not None:
        kh = hr.compute_eyring_tunneling_kinetics(
            r_res, ts_res, p_res, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1,
            deuterated_indices=[int(top_h)], energy_override_ha=e_ov_78,
        )
        kie_top_h = {
            "h_index": int(top_h),
            "298.15K": kh["by_temperature"]["298.15K"]["KIE_H_to_D"],
            "353.15K": kh["by_temperature"]["353.15K"]["KIE_H_to_D"],
        }

    rc_ser = s2._serialize_stationary_clean(r_res)
    ts_ser = s2._serialize_stationary_clean({k: v for k, v in ts_res.items() if k != "_dm0"})
    pc_ser = s2._serialize_stationary_clean(p_res)
    rc_ser["key_distances_A"] = kdist_fn(syms, r_res["coords_ang"])
    rc_ser["connected_components_formulas"] = r_formulas
    rc_ser["dipole_com_debye_tzvp_78p4"] = sp_r_78["dipole_com_debye"]
    rc_ser["binding_energy_vs_sep_kcal_mol"] = {"def2-SVP_eps78p4": dE_bind_svp, "def2-TZVP_eps78p4": dE_bind_tzvp_78, "def2-TZVP_eps60p9": dE_bind_tzvp_61}
    ts_ser["key_distances_A"] = kdist_fn(syms, ts_res["coords_ang"])
    ts_ser["h_imag_participation"] = {str(k): round(float(v), 4) for k, v in ts_res["h_imag_participation"].items()}
    ts_ser["imag_mode_cart"] = [round(float(v), 7) for v in ts_res["imag_mode_cart"]]
    ts_ser["dipole_com_vec_debye"] = ts_res["dipole_com_vec_debye"]
    ts_ser["dipole_com_debye_tzvp_78p4"] = sp_t_78["dipole_com_debye"]
    pc_ser["key_distances_A"] = kdist_fn(syms, p_res["coords_ang"])
    pc_ser["connected_components_formulas"] = p_formulas
    pc_ser["dipole_com_debye_tzvp_78p4"] = sp_p_78["dipole_com_debye"]

    bond_audit = _bond_audit_r11(irc_state, ts_res, ep_plus, ep_minus)
    eckart_summary = {
        "298.15K_eps78p4": _extract_eckart_summary(kin_tzvp_78, "298.15K"),
        "353.15K_eps78p4": _extract_eckart_summary(kin_tzvp_78, "353.15K"),
        "353.15K_eps60p9": _extract_eckart_summary(kin_tzvp_61_353, "353.15K"),
    }

    finalize_dt = time.time() - t0
    _record_wall("r11_finalize_assembly", max(0.0, finalize_dt - dt_sp), "Kinetics, Eckart, KIE, and bond audit")

    record: Dict[str, Any] = {
        "id": "TS_R11_strecker_uncat",
        "equation": "CH2O + HCN -> HOCH2CN",
        "n_atoms": len(syms),
        "charge": charge,
        "spin": spin,
        "ts_verified": bool(ts_res["ts_verified"]),
        "ts_converged_tight_0p008": bool(ts_res["max_force_eV_A"] <= 0.008),
        "irc_verified": irc_verified,
        "irc_verified_blocker": None if irc_verified else (
            f"Check failed: both_done={both_branches_done}, both_handoff={both_handoff}, "
            f"both_minima={both_minima} (r_n_imag={r_res['n_imag']} nu0={r_res['freqs_cm1'][0]:.2f}, "
            f"p_n_imag={p_res['n_imag']} nu0={p_res['freqs_cm1'][0]:.2f}), "
            f"stoich_match={stoich_match}, bond_change={bond_change}, mismatch={bond_mismatch}, max_closure={max_closure:.2e}"
        ),
        "irc_diagnostics": {
            "method": "Gonzalez-Schlegel 2nd-order (GS2) mass-weighted IRC + checkpointed BFGS endpoint relaxation (N_imag=0)",
            "checkpoint_file": str(IRC_R11_JSON.relative_to(REPO_ROOT)),
            "resume_pkl": str(IRC_R11_PKL.relative_to(REPO_ROOT)),
            "both_branches_done": both_branches_done,
            "both_branches_valley_handoff": both_handoff,
            "plus_status": irc_state["branches"]["plus"]["status"],
            "plus_stop_reason": irc_state["branches"]["plus"]["stop_reason"],
            "plus_n_macro_steps": len(irc_state["branches"]["plus"]["steps"]) - 1,
            "plus_n_scf_evals": int(irc_state["branches"]["plus"]["n_scf_evals"]),
            "plus_end_rel_TS_kcal_mol": irc_state["branches"]["plus"]["steps"][-1]["rel_TS_kcal_mol"],
            "minus_status": irc_state["branches"]["minus"]["status"],
            "minus_stop_reason": irc_state["branches"]["minus"]["stop_reason"],
            "minus_n_macro_steps": len(irc_state["branches"]["minus"]["steps"]) - 1,
            "minus_n_scf_evals": int(irc_state["branches"]["minus"]["n_scf_evals"]),
            "minus_end_rel_TS_kcal_mol": irc_state["branches"]["minus"]["steps"][-1]["rel_TS_kcal_mol"],
            "reactant_side_branch": r_side,
            "product_side_branch": p_side,
            "both_endpoints_n_imag_0": both_minima,
            "reactant_n_imag": int(r_res["n_imag"]),
            "reactant_nu0_cm1": round(float(r_res["freqs_cm1"][0]), 2),
            "product_n_imag": int(p_res["n_imag"]),
            "product_nu0_cm1": round(float(p_res["freqs_cm1"][0]), 2),
            "stoichiometry_match_CH2O_HCN_to_HOCH2CN": stoich_match,
            "endpoints_distinct": distinct,
            "bond_change_observed": bond_change,
            "bond_signature_mismatch_score": int(bond_mismatch),
            "reactant_bonds": r_bonds,
            "product_bonds": p_bonds,
            "reactant_component_formulas": r_formulas,
            "product_component_formulas": p_formulas,
        },
        "bond_length_audit": bond_audit,
        "atom_charge_balance": acb,
        "atom_charge_balance_irc": acb_irc,
        "reactant": rc_ser,
        "ts": ts_ser,
        "product": pc_ser,
        "xyz_blocks": {
            "reactant": r4._build_xyz_block(syms, r_res["coords_ang"], f"TS_R11 RC {s1.OPT_BASIS} E={r_res['energy_ha']:.6f}"),
            "ts": r4._build_xyz_block(syms, ts_res["coords_ang"], f"TS_R11 TS {s1.OPT_BASIS} nu*={ts_res['imag_freq_cm1']:.2f}cm-1 E={ts_res['energy_ha']:.6f}"),
            "product": r4._build_xyz_block(syms, p_res["coords_ang"], f"TS_R11 PC {s1.OPT_BASIS} E={p_res['energy_ha']:.6f}"),
        },
        "sp_sources": {"ts": sp_t_source, "product": sp_p_source, "reactant": "freshly_computed_s3"},
        "sp_single_points_eps78p4": {"reactant": sp_r_78, "ts": sp_t_78, "product": sp_p_78},
        "sp_single_points_eps60p9": {"reactant": sp_r_61, "ts": sp_t_61, "product": sp_p_61},
        "dielectric_and_basis_shifts": {
            "eps_ref": s1.EPS_298,
            "eps_353K_real": s1.EPS_353,
            "TS_abs_shift_eps60p9_minus_78p4_kcal_mol": round((sp_t_61["energy_ha"] - sp_t_78["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
            "RC_abs_shift_eps60p9_minus_78p4_kcal_mol": round((sp_r_61["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
            "PC_abs_shift_eps60p9_minus_78p4_kcal_mol": round((sp_p_61["energy_ha"] - sp_p_78["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
            "sep_reactants_abs_shift_kcal_mol": round(sum(m["sp_eps60p9"]["energy_ha"] - m["sp"]["energy_ha"] for m in sep_mons) * hr.HA_TO_KCAL_MOL, 4),
            "ddE_barrier_TS_minus_RC_kcal_mol": round(dE_ts_rc_61 - dE_ts_rc_78, 4),
            "ddE_barrier_TS_minus_sep_kcal_mol": round(dE_ts_sep_61 - dE_ts_sep_78, 4),
            "ddE_rxn_PC_minus_RC_kcal_mol": round(dE_rxn_rc_61 - dE_rxn_rc_78, 4),
            "TS_dipole_COM_eps78p4_D": sp_t_78["dipole_com_debye"],
            "TS_dipole_COM_eps60p9_D": sp_t_61["dipole_com_debye"],
            "basis_shift_TZVP_minus_SVP_TS_minus_sep_kcal_mol": round(dE_ts_sep_78 - dE_sep_svp, 4),
            "basis_shift_TZVP_minus_SVP_TS_minus_RC_kcal_mol": round(dE_ts_rc_78 - dE_rc_svp, 4),
        },
        "native_thermo_crosscheck": {"reactant": tx_r, "ts": tx_t, "product": tx_p},
        "closure_err_kcal_mol": float(f"{max_closure:.2e}"),
        "thermodynamic_closure_err_298K_kcal_mol": closure_298,
        "thermodynamic_closure_err_353K_eps78p4_kcal_mol": closure_353,
        "thermodynamic_closure_err_353K_eps60p9_kcal_mol": closure_353_61,
        "dG_rxn_separated_1M_eps78p4_298K_kcal_mol": dG_rxn_sep_78_298,
        "dG_rxn_separated_1M_eps78p4_353K_kcal_mol": dG_rxn_sep_78_353,
        "dG_rxn_separated_1M_eps60p9_353K_kcal_mol": dG_rxn_sep_61_353,
        "eckart_and_wigner_summary": eckart_summary,
        "KIE_top_H_only": kie_top_h,
        "kinetics_svp_eps78p4": kin_svp,
        "kinetics_tzvp_eps78p4": kin_tzvp_78,
        "kinetics_tzvp_eps60p9_353K": kin_tzvp_61_353,
        "wall_s_finalize": round(finalize_dt, 2),
        "note_ccsdt_T1": "Sprint 3 gas CCSD(T)/cc-pVDZ T1 = 0.024566 (>0.020 preferred, <=0.025 hard flag in locked_rubric.json).",
    }
    _log_s3(
        f"[TS_R11_strecker_uncat] FINALIZED | irc_verified={irc_verified} | "
        f"R={r_formulas}(N_imag={r_res['n_imag']}, nu0={r_res['freqs_cm1'][0]:.2f}) "
        f"P={p_formulas}(N_imag={p_res['n_imag']}, nu0={p_res['freqs_cm1'][0]:.2f}) | "
        f"298K dG‡_cx={k298['dG_dag_fwd_rrho_kcal_mol']:.3f} dG‡_1M={k298['separated_multimolecular']['dG_dag_1M_rrho_kcal_mol']:.3f} "
        f"dG_rxn_cx={k298['dG_rxn_rrho_kcal_mol']:.3f} kw={k298['kappa_wigner']:.4f} ke={k298['kappa_eckart']:.4f} "
        f"closure={max_closure:.2e}"
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("ep_minus", "ep_plus", "finalize", "r08_ts_and_irc"),
        required=True,
    )
    parser.add_argument("--max-wall-s", type=float, default=350.0)
    parser.add_argument("--fmax", type=float, default=None)
    parser.add_argument("--maxstep", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=80)
    args = parser.parse_args()

    t_call = time.time()
    deadline = t_call + float(args.max_wall_s)
    EXP22_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    grid_info = s2._detect_pyscf_grid_info()
    std_state_check = s2._std_state_check()
    rrho_code_check = s2._verify_rrho_std_state_matches_code()

    s2_data: Dict[str, Any] = {}
    if S2_OUTPUT_JSON.exists():
        with open(S2_OUTPUT_JSON, "r", encoding="utf-8") as f:
            s2_data = json.load(f)
    r08_bsse_standalone = s2_data.get("r08_w1_boys_bernardi_bsse_3body")
    r08_eps_standalone = s2_data.get("r08_w1_eps60p9_and_separated_kinetics")
    if r08_bsse_standalone is None and (EXP22_CKPT_DIR / "r08w1_bsse_cp.pkl").exists():
        with open(EXP22_CKPT_DIR / "r08w1_bsse_cp.pkl", "rb") as f:
            r08_bsse_standalone = pickle.load(f)

    inherited_wall_info = {
        "ts11_verify_hessian_s1_wall_s": s2_data.get("transition_states", {}).get("TS_R11_strecker_uncat", {}).get("ts", {}).get("wall_s"),
        "ts11_tzvp_sp_eps78p4_s2_wall_s": s2_data.get("transition_states", {}).get("TS_R11_strecker_uncat", {}).get("sp_single_points", {}).get("ts_eps78p4", {}).get("wall_s"),
        "ts11_tzvp_sp_eps60p9_s2_wall_s": s2_data.get("transition_states", {}).get("TS_R11_strecker_uncat", {}).get("sp_single_points", {}).get("ts_eps60p9", {}).get("wall_s"),
        "note": "GS2 IRC r11 (plus: 11 steps, 23 SCF; minus: 28 steps, 67 SCF) completed in S1/S2; monomer opt/Hess/SP completed in S1. S3 elapsed_wall_s counts ONLY real S3 Python compute.",
    }

    mon_cache: Dict[str, Dict[str, Any]] = {}
    s2._load_cached_monomers(mon_cache)

    results: Dict[str, Any] = {}
    if OUTPUT_JSON.exists():
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            prev = json.load(f)
        results = prev.get("transition_states", {})

    _log_s3(f"=== exp22 Sprint #3 mode={args.mode} max_wall={args.max_wall_s:.0f}s grid={grid_info['becke_scheme']} ===")

    if args.mode == "ep_minus":
        with open(IRC_R11_PKL, "rb") as f:
            irc11 = pickle.load(f)
        br = irc11["branches"]["minus"]
        fmax_use = 0.015 if args.fmax is None else float(args.fmax)
        ms_use = 0.16 if args.maxstep is None else float(args.maxstep)
        status, ep_m = relax_endpoint_checkpointed(
            "exp22_TS_R11_strecker_uncat_ep_minus",
            irc11["symbols"],
            np.asarray(br["steps"][-1]["coords_ang"], dtype=float),
            br.get("dm0"),
            int(irc11["charge"]),
            int(irc11["spin"]),
            EP_MINUS_CKPT,
            EP_MINUS_FINAL,
            fmax_eV_A=fmax_use,
            tighten_fmax_eV_A=0.005,
            max_steps=args.max_steps,
            maxstep_A=ms_use,
            deadline_epoch=deadline,
            stage_name="r11_ep_minus",
        )
        if status == "done" and ep_m is not None and (deadline - time.time()) > 95.0:
            _build_or_load_hoch2cn_monomer(ep_m, mon_cache)
        _log_s3(f"[mode=ep_minus] status={status} call_wall={time.time()-t_call:.1f}s")

    elif args.mode == "ep_plus":
        with open(IRC_R11_PKL, "rb") as f:
            irc11 = pickle.load(f)
        br = irc11["branches"]["plus"]
        fmax_use = 0.015 if args.fmax is None else float(args.fmax)
        ms_use = 0.18 if args.maxstep is None else float(args.maxstep)
        status, ep_p = relax_endpoint_checkpointed(
            "exp22_TS_R11_strecker_uncat_ep_plus",
            irc11["symbols"],
            np.asarray(br["steps"][-1]["coords_ang"], dtype=float),
            br.get("dm0"),
            int(irc11["charge"]),
            int(irc11["spin"]),
            EP_PLUS_CKPT,
            EP_PLUS_FINAL,
            fmax_eV_A=fmax_use,
            tighten_fmax_eV_A=0.005,
            max_steps=args.max_steps,
            maxstep_A=ms_use,
            deadline_epoch=deadline,
            stage_name="r11_ep_plus",
        )
        _log_s3(f"[mode=ep_plus] status={status} call_wall={time.time()-t_call:.1f}s")

    elif args.mode == "finalize":
        if not (EP_MINUS_FINAL.exists() and EP_PLUS_FINAL.exists()):
            raise FileNotFoundError("Both ep_minus and ep_plus final pkls are required before --mode finalize.")
        results["TS_R11_strecker_uncat"] = _finalize_r11(mon_cache, s2_data)
        if "TS_R08_w1" not in results and "TS_R08_w1" in s2_data.get("transition_states", {}):
            results["TS_R08_w1"] = s2_data["transition_states"]["TS_R08_w1"]
        payload = _save_s3_payload(
            results, mon_cache, r08_bsse_standalone, r08_eps_standalone,
            grid_info, std_state_check, rrho_code_check, inherited_wall_info, t_call,
        )
        _log_s3(
            f"[mode=finalize] wrote {OUTPUT_JSON.relative_to(REPO_ROOT)} | "
            f"irc_verified={payload['summary']['irc_verified']} | "
            f"elapsed_wall_s={payload['elapsed_wall_s']:.2f}s"
        )

    elif args.mode == "r08_ts_and_irc":
        syms08, c08, q08, sp08 = s1.load_xyz_from_s3_json(s1.S3_R08_JSON, ts_key=None)
        t_h0 = time.time()
        ts08 = s1.verify_ts_saddle(
            "TS_R08_w1", syms08, c08, q08, sp08,
            tighten_if_gt_eV_A=None, accept_max_f_eV_A=0.030,
        )
        dt_h = time.time() - t_h0
        _record_wall("r08_w1_ts_verify", dt_h, f"N_imag={ts08['n_imag']} nu*={ts08['imag_freq_cm1']:.2f}")
        rem = deadline - time.time()
        _log_s3(f"[TS_R08_w1] verified N_imag={ts08['n_imag']} nu*={ts08['imag_freq_cm1']:.2f} maxF={ts08['max_force_eV_A']:.5f} | rem={rem:.1f}s")
        if rem > 35.0:
            t_i0 = time.time()
            irc08 = s1.run_gs2_irc_bidirectional(
                "TS_R08_w1", ts08, IRC_R08_JSON, IRC_R08_PKL,
                s_init_mw=0.25, s_min_mw=0.05, s_max_mw=0.40,
                max_steps_per_branch=28, max_micro=2, perp_tol_mw=0.0025,
                deadline_epoch=deadline,
            )
            dt_i = time.time() - t_i0
            bp08 = irc08["branches"]["plus"]
            bm08 = irc08["branches"]["minus"]
            _record_wall("r08_w1_gs2_irc", dt_i, f"plus={bp08['status']}({len(bp08['steps'])-1}), minus={bm08['status']}({len(bm08['steps'])-1})")
            results["TS_R08_w1"] = s2._partial_irc_record(
                "TS_R08_w1", "HCN + 2 H2O -> HN=CHOH + H2O", ts08, irc08,
                f"GS2 IRC progress: plus={bp08['status']} ({len(bp08['steps'])-1} steps), minus={bm08['status']} ({len(bm08['steps'])-1} steps); resume from {IRC_R08_PKL.relative_to(REPO_ROOT)}.",
            )
        else:
            results["TS_R08_w1"] = {
                "id": "TS_R08_w1",
                "equation": "HCN + 2 H2O -> HN=CHOH + H2O",
                "n_atoms": len(syms08),
                "charge": int(q08),
                "spin": int(sp08),
                "ts_verified": bool(ts08["ts_verified"]),
                "ts_converged_tight_0p008": bool(ts08["max_force_eV_A"] <= 0.008),
                "irc_verified": False,
                "irc_verified_blocker": "TS_R08_w1 Hessian freshly verified and cached; wall-clock budget reached before GS2 IRC steps.",
                "ts": s2._serialize_stationary_clean({k: v for k, v in ts08.items() if k != "_dm0"}),
            }
        payload = _save_s3_payload(
            results, mon_cache, r08_bsse_standalone, r08_eps_standalone,
            grid_info, std_state_check, rrho_code_check, inherited_wall_info, t_call,
        )
        _log_s3(f"[mode=r08_ts_and_irc] wrote {OUTPUT_JSON.relative_to(REPO_ROOT)} | elapsed_wall_s={payload['elapsed_wall_s']:.2f}s")


if __name__ == "__main__":
    main()
