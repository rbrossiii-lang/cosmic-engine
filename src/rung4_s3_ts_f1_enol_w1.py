#!/usr/bin/env python3
"""
Rung 4 Sprint 3 — Quantum TS Worker C (water_kinetics_physicist)

Polishes TS_F1_enol_w1 (HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O, 11 atoms, q=0, spin=0)
directly from Sprint #2's converged HF/3-21G gas saddle checkpoint:
  results/rung4_self_copying_loop/checkpoints/s2_formose_hf321g_TS_F1_enol_w1_gas.json

Pipeline (strictly 1 single-threaded PySCF process, relative paths via Path(__file__)):
  0. Fast HF/3-21G IEF-PCM(eps=78.4, leb=17) Hessian (+ optional quick HF-PCM polish
     if maxF is large and mode overlap stays >= 0.45) to seed P-RFO in water.
  1. DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb=17, grid=2) P-RFO optimization
     (max_step_A=0.06, auxbasis='def2-universal-jkfit', symmetry=False), saving
     every per-step geometry & gradient for exact auditability / resume.
  2. Exact analytical Hessian verification (N_imag == 1, nu* <= -50 cm^-1).
  3. Bidirectional IRC downhill relaxation (delta_A=0.12 A along imag_mode_mw,
     per-step checkpointing) + exact analytical Hessians on both endpoints
     (N_imag == 0, distinct) + 9-15 frame Kabsch-aligned path for 3D viewer.
  4. DF-B3LYP/def2-TZVP (grid=3, leb=17) SP upgrades on TS/RC/PC (and reference
     monomers glycolaldehyde + H2O when present) + exact dG‡, dG_rxn, closure err,
     Wigner & Eckart kappa (BUG-R4-06 switch), H/D KIE ([5, 9]), and t1/2 at
     298.15 K & 353.15 K (pKw=12.60, BUG-R4-01 disclosure).

Every completed step, Hessian, and IRC branch is checkpointed immediately, and
ts_verified / irc_verified are flagged strictly truthfully if wall-clock cuts off.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import lib

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import rung3_hill_referee as hr  # noqa: E402
import rung4_formose_barriers_s2 as s2  # noqa: E402

# ---------------------------------------------------------------------------
# Repository-relative output paths (zero absolute machine paths)
# ---------------------------------------------------------------------------
RID = "TS_F1_enol_w1"
RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PKL_DIR = CKPT_DIR / "_pkl_s3"
BOARD_DIR = RESULTS_DIR / "expert_board"

HF_GAS_SEED_PKL = CKPT_DIR / "_pkl_s2" / "s2_formose_hf321g_TS_F1_enol_w1_gas.pkl"
HF_GAS_SEED_JSON = CKPT_DIR / "s2_formose_hf321g_TS_F1_enol_w1_gas.json"

LIVE_LOG = CKPT_DIR / "s3_ts_f1_enol_w1_live.log"
HF_PCM_SEED_PKL = PKL_DIR / "s3_hf321g_pcm_TS_F1_enol_w1.pkl"
HF_PCM_SEED_JSON = CKPT_DIR / "s3_hf321g_pcm_TS_F1_enol_w1.json"
PRFO_STEPS_JSON = CKPT_DIR / "s3_prfo_TS_F1_enol_w1_steps.json"
PRFO_STATE_PKL = PKL_DIR / "s3_prfo_TS_F1_enol_w1_state.pkl"
TS_ONLY_PKL = PKL_DIR / "s3_TS_F1_enol_w1_ts_only.pkl"
TS_ONLY_JSON = CKPT_DIR / "s3_TS_F1_enol_w1_ts_only.json"

OUTPUT_JSON = RESULTS_DIR / "sprint3_ts_f1_enol_w1.json"
BOARD_JSON = BOARD_DIR / "sprint3_ts_worker_c.json"

FMAX_TS_EV_A = 0.010
RMS_FMAX_TS_EV_A = 0.005
IMAG_CEILING_CM1 = -50.0
MAX_STEP_A = 0.06
IRC_DELTA_A = 0.12
IRC_FMAX_EV_A = 0.015
IRC_RMS_FMAX_EV_A = 0.008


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


def _coords_list(symbols: Sequence[str], coords_ang: np.ndarray) -> List[List[float]]:
    c = s2.shift_to_com(symbols, coords_ang)
    return [[round(float(x), 6) for x in row] for row in c]


def _get_spec() -> Dict[str, Any]:
    for sp in s2.reaction_specs():
        if sp["id"] == RID:
            return sp
    raise KeyError(f"Reaction spec {RID} not found in rung4_formose_barriers_s2")


# ---------------------------------------------------------------------------
# Phase 0: Fast HF/3-21G IEF-PCM Hessian (+ optional brief polish)
# ---------------------------------------------------------------------------
def build_hf_pcm_seed(
    spec: Dict[str, Any],
    t0: float,
    budget_s: float,
) -> Dict[str, Any]:
    if HF_PCM_SEED_PKL.exists() and HF_PCM_SEED_JSON.exists():
        with open(HF_PCM_SEED_PKL, "rb") as fh:
            out = pickle.load(fh)
        _log(
            f"[HF-PCM SEED] loaded cache N_imag={out['n_imag']} nu*={out['imag_freq_cm1']:.1f} "
            f"maxF={out['max_force_eV_A']:.3e} ov={out['mode_overlap_vs_gas']:.3f}"
        )
        return out

    symbols = spec["symbols"]
    masses = hr.get_masses_amu(symbols)
    if HF_GAS_SEED_PKL.exists():
        with open(HF_GAS_SEED_PKL, "rb") as fh:
            gas = pickle.load(fh)
        gas_coords = s2.shift_to_com(symbols, np.asarray(gas["coords_np"], dtype=float))
        gas_mode = np.asarray(gas["imag_mode_mw"], dtype=float)
        gas_hess = np.asarray(gas["hessian_ha_bohr2"], dtype=float)
        gas_nu = float(gas["imag_freq_cm1"])
    else:
        with open(HF_GAS_SEED_JSON, "r", encoding="utf-8") as fh:
            gas = json.load(fh)
        gas_coords = s2.shift_to_com(symbols, np.asarray(gas["coords_ang"], dtype=float))
        gas_mode = s2.build_mode_hint_mw(symbols, gas_coords, spec["mode_break"], spec["mode_form"])
        gas_hess = None
        gas_nu = float(gas["imag_freq_cm1"])

    ts = time.time()
    _log("[HF-PCM SEED] computing HF/3-21G IEF-PCM(eps=78.4, leb=17) Hessian at gas saddle...")
    e_ha, grad, hess, mf = s2._hf_energy_grad_hess(
        symbols, gas_coords, spec["charge"], spec["spin"],
        solvent_model=s2.SOLVENT_MODEL, do_hess=True, lebedev_order=s2.LEBEDEV_ORDER,
    )
    dt_hess = time.time() - ts
    H_2d = hr.hess_4d_to_2d(hess)
    ha = hr.harmonic_analysis(symbols, gas_coords, H_2d, masses_amu=masses)
    max_f, rms_f = _forces_metrics(grad)
    ov_gas = abs(float(np.dot(ha["modes_mw"][:, 0], gas_mode)))
    _log(
        f"[HF-PCM SEED @gas] E={e_ha:.6f} maxF={max_f:.3e} rmsF={rms_f:.3e} "
        f"N_imag={ha['n_imag']} nu*={ha['freqs_cm1'][0]:.1f} ov_gas={ov_gas:.3f} "
        f"d={s2.pair_distances(gas_coords, spec['key_pairs'])} dt={dt_hess:.1f}s"
    )

    cur = gas_coords.copy()
    best_cur, best_e, best_grad, best_H, best_ha, best_mf = cur, e_ha, grad, H_2d, ha, mf
    dm0 = mf.make_rdm1()
    polished = False
    n_polish_steps = 0

    # If the water cavity shifts the saddle noticeably, polish briefly at HF/3-21G PCM
    # so the DFT P-RFO starts closer to the solvated crest.
    if max_f > 0.08 and dt_hess <= 30.0 and (time.time() - t0) < 40.0 and _rem_s(t0, budget_s) > 480.0:
        _log("[HF-PCM SEED] maxF > 0.08 eV/A; running quick HF/3-21G PCM P-RFO polish (<=10 steps)...")
        prev_mode = ha["modes_mw"][:, 0] if (ha["n_imag"] >= 1 and ov_gas >= 0.45) else gas_mode
        trust_A = 0.05
        p_cur, p_e, p_grad, p_H = cur.copy(), e_ha, grad.copy(), H_2d.copy()
        for step in range(10):
            if (time.time() - ts) > 65.0:
                break
            mf_f, rms_fv = _forces_metrics(p_grad)
            if mf_f <= 0.015 and rms_fv <= 0.008:
                break
            dx_ang, chosen_mode, _, ov, _ = hr.prfo_step(
                symbols, p_cur, p_grad, p_H, masses, prev_mode_mw=prev_mode, max_step_A=trust_A
            )
            disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
            if disp < 1e-6:
                break
            cand = s2.shift_to_com(symbols, p_cur + dx_ang)
            try:
                s2.check_min_distance(symbols, cand, f"hf_pcm_step_{step}")
                e_new, g_new, _, mf_new = s2._hf_energy_grad_hess(
                    symbols, cand, spec["charge"], spec["spin"],
                    solvent_model=s2.SOLVENT_MODEL, do_hess=False,
                    dm0=dm0 if disp < 0.2 else None, lebedev_order=s2.LEBEDEV_ORDER,
                )
            except (RuntimeError, ValueError):
                trust_A = max(0.015, trust_A * 0.5)
                continue
            new_max_f, _ = _forces_metrics(g_new)
            if (abs(e_new - p_e) > 0.06 or new_max_f > max(mf_f * 2.5, 2.5)) and trust_A > 0.02:
                trust_A = max(0.015, trust_A * 0.5)
                continue
            dx_bohr = (cand - p_cur).reshape(-1) * hr.ANG_TO_BOHR
            dg = (g_new - p_grad).reshape(-1)
            p_cur, p_e, p_grad, mf_p = cand, e_new, g_new, mf_new
            dm0 = mf_p.make_rdm1()
            prev_mode = chosen_mode
            p_H = hr.bofill_hessian_update(p_H, dx_bohr, dg)
            n_polish_steps += 1
            trust_A = min(0.05, trust_A * 1.15) if new_max_f < mf_f else max(0.015, trust_A * 0.75)

        if n_polish_steps > 0 and (time.time() - ts) < 85.0:
            pe2, pg2, ph2, pmf2 = s2._hf_energy_grad_hess(
                symbols, p_cur, spec["charge"], spec["spin"],
                solvent_model=s2.SOLVENT_MODEL, do_hess=True, dm0=dm0,
                lebedev_order=s2.LEBEDEV_ORDER,
            )
            pH2 = hr.hess_4d_to_2d(ph2)
            pha2 = hr.harmonic_analysis(symbols, p_cur, pH2, masses_amu=masses)
            pmf_f, prms_f = _forces_metrics(pg2)
            pov = abs(float(np.dot(pha2["modes_mw"][:, 0], gas_mode)))
            _log(
                f"[HF-PCM SEED @polished] steps={n_polish_steps} E={pe2:.6f} maxF={pmf_f:.3e} "
                f"N_imag={pha2['n_imag']} nu*={pha2['freqs_cm1'][0]:.1f} ov_gas={pov:.3f} "
                f"d={s2.pair_distances(p_cur, spec['key_pairs'])}"
            )
            if pha2["n_imag"] == 1 and float(pha2["freqs_cm1"][0]) <= -50.0 and pov >= 0.45:
                best_cur, best_e, best_grad, best_H, best_ha, best_mf = p_cur, pe2, pg2, pH2, pha2, pmf2
                polished = True
                ov_gas = pov

    b_max_f, b_rms_f = _forces_metrics(best_grad)
    use_gas_fallback = (best_ha["n_imag"] != 1 or ov_gas < 0.35) and (gas_hess is not None)
    if use_gas_fallback:
        _log("[HF-PCM SEED] PCM Hessian lost target mode; keeping HF/3-21G gas seed geometry + PCM/gas notice.")
        init_coords = gas_coords
        init_H = gas_hess
        init_mode = gas_mode
        source_label = "hf321g_gas_fallback_after_pcm_check"
    else:
        init_coords = best_cur
        init_H = best_H
        init_mode = best_ha["modes_mw"][:, 0]
        source_label = "hf321g_iefpcm_polished" if polished else "hf321g_iefpcm_at_gas_saddle"

    out = {
        "id": RID,
        "level": "HF/3-21G (IEF-PCM, eps=78.4, lebedev_order=17)",
        "source_label": source_label,
        "gas_seed_nu_cm1": round(gas_nu, 2),
        "polished": bool(polished),
        "n_polish_steps": int(n_polish_steps),
        "symbols": list(symbols),
        "charge": int(spec["charge"]),
        "spin": int(spec["spin"]),
        "coords_ang": _coords_list(symbols, init_coords),
        "coords_np": init_coords,
        "hessian_ha_bohr2": init_H,
        "imag_mode_mw": init_mode,
        "energy_ha": float(best_e),
        "n_imag": int(best_ha["n_imag"]),
        "imag_freq_cm1": round(float(best_ha["freqs_cm1"][0]), 2),
        "mode_overlap_vs_gas": round(float(ov_gas), 4),
        "key_distances_A": s2.pair_distances(init_coords, spec["key_pairs"]),
        "max_force_eV_A": float(f"{b_max_f:.3e}"),
        "rms_force_eV_A": float(f"{b_rms_f:.3e}"),
        "dipole_com_debye": round(s2.com_dipole_debye(best_mf, symbols, init_coords, spec["charge"]), 4),
        "hess_at_gas_wall_s": round(dt_hess, 2),
        "wall_s": round(time.time() - ts, 2),
    }
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    with open(HF_PCM_SEED_PKL, "wb") as fh:
        pickle.dump(out, fh)
    s2._save_json(
        HF_PCM_SEED_JSON,
        {k: v for k, v in out.items() if k not in ("coords_np", "hessian_ha_bohr2", "imag_mode_mw")},
    )
    return out


# ---------------------------------------------------------------------------
# Phase 1 & 2: Step-checkpointed DFT P-RFO + Exact Analytical Hessian
# ---------------------------------------------------------------------------
def _save_prfo_checkpoint(
    spec: Dict[str, Any],
    cur: np.ndarray,
    e_ha: float,
    grad: np.ndarray,
    H_2d: np.ndarray,
    hess_exact: bool,
    dm0: Optional[np.ndarray],
    prev_mode: np.ndarray,
    trust_A: float,
    next_step: int,
    history: List[Dict[str, Any]],
    n_exact: int,
    avg_grad_s: float,
) -> None:
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    state = {
        "id": RID,
        "coords_ang": cur,
        "energy_ha": float(e_ha),
        "grad_ha_bohr": grad,
        "hessian_ha_bohr2": H_2d,
        "hess_exact": bool(hess_exact),
        "dm0": dm0,
        "prev_mode_mw": prev_mode,
        "trust_A": float(trust_A),
        "next_step": int(next_step),
        "n_exact_hess": int(n_exact),
        "avg_grad_s": float(avg_grad_s),
        "history": history,
    }
    with open(PRFO_STATE_PKL, "wb") as fh:
        pickle.dump(state, fh)
    s2._save_json(
        PRFO_STEPS_JSON,
        {
            "id": RID,
            "opt_basis": spec["opt_basis"],
            "xc": s2.XC,
            "solvent_model": s2.SOLVENT_MODEL,
            "eps": s2.EPS_WATER_298,
            "grid_level": s2.OPT_GRID_LEVEL,
            "lebedev_order": s2.LEBEDEV_ORDER,
            "auxbasis": s2.DF_AUXBASIS,
            "symmetry": False,
            "max_step_A": MAX_STEP_A,
            "next_step": int(next_step),
            "n_exact_hess": int(n_exact),
            "latest_coords_ang": _coords_list(spec["symbols"], cur),
            "latest_key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
            "history": history,
        },
    )


def _package_stationary_res(
    label: str,
    symbols: Sequence[str],
    cur: np.ndarray,
    e_ha: float,
    grad: np.ndarray,
    H_2d: np.ndarray,
    mf: Any,
    spec: Dict[str, Any],
    n_steps: int,
    n_exact: int,
    converged: bool,
    wall_s: float,
    basis: str,
    grid_level: int,
) -> Dict[str, Any]:
    masses = hr.get_masses_amu(symbols)
    cur_com = s2.shift_to_com(symbols, cur)
    ha = hr.harmonic_analysis(symbols, cur_com, H_2d, masses_amu=masses)
    max_f, rms_f = _forces_metrics(grad)
    dip_com = s2.com_dipole_debye(mf, symbols, cur_com, spec["charge"])
    imag_freq = float(ha["freqs_cm1"][0])
    imag_vec_mw = ha["modes_mw"][:, 0].reshape(len(symbols), 3)
    atom_contrib = np.sum(imag_vec_mw ** 2, axis=1)
    h_contrib = {int(i): float(atom_contrib[i]) for i, s in enumerate(symbols) if s == "H"}
    ts_verified = bool(
        converged
        and max_f <= FMAX_TS_EV_A
        and rms_f <= RMS_FMAX_TS_EV_A
        and ha["n_imag"] == 1
        and imag_freq <= IMAG_CEILING_CM1
    )
    res = {
        "label": label,
        "symbols": list(symbols),
        "coords_ang": cur_com,
        "energy_ha": float(e_ha),
        "charge": int(spec["charge"]),
        "spin": int(spec["spin"]),
        "xc": s2.XC,
        "basis": basis,
        "solvent_model": s2.SOLVENT_MODEL,
        "eps": float(s2.EPS_WATER_298),
        "grid_level": int(grid_level),
        "lebedev_order": int(s2.LEBEDEV_ORDER),
        "converged": bool(converged),
        "ts_verified": ts_verified,
        "n_steps": int(n_steps),
        "n_exact_hessians": int(n_exact),
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_debye": dip_com,
        "dipole_com_debye": dip_com,
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": ha["freqs_cm1"],
        "imag_freq_cm1": imag_freq,
        "n_imag": int(ha["n_imag"]),
        "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "imag_mode_mw": ha["modes_mw"][:, 0],
        "imag_mode_cart": ha["modes_cart"][:, 0],
        "h_imag_participation": h_contrib,
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "wall_s": round(wall_s, 2),
    }
    s2.assert_mode_count(res, label)
    return res


def run_dft_ts_polish(
    spec: Dict[str, Any],
    hf_seed: Dict[str, Any],
    t0: float,
    budget_s: float,
    resume: bool = False,
    max_steps: int = 24,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Returns (ts_res_or_None, sp_ts_or_None, meta).
    ts_res carries exact DFT Hessian whenever exact_hess_completed=True.
    """
    if TS_ONLY_PKL.exists() and TS_ONLY_JSON.exists() and not resume:
        with open(TS_ONLY_PKL, "rb") as fh:
            ts_res, sp_ts, meta = pickle.load(fh)
        _log(
            f"[DFT TS] loaded cache verified={ts_res.get('ts_verified')} "
            f"N_imag={ts_res['n_imag']} nu*={ts_res['imag_freq_cm1']:.1f} maxF={ts_res['max_force_eV_A']:.3e}"
        )
        return ts_res, sp_ts, meta

    t_phase = time.time()
    symbols = spec["symbols"]
    masses = hr.get_masses_amu(symbols)
    opt_basis = spec["opt_basis"]
    sp_basis = spec["sp_basis"]

    mf = None
    grad_times: List[float] = []
    if resume and PRFO_STATE_PKL.exists():
        with open(PRFO_STATE_PKL, "rb") as fh:
            st = pickle.load(fh)
        cur = s2.shift_to_com(symbols, np.asarray(st["coords_ang"], dtype=float))
        e_ha = float(st["energy_ha"])
        grad = np.asarray(st["grad_ha_bohr"], dtype=float)
        H_2d = np.asarray(st["hessian_ha_bohr2"], dtype=float)
        hess_exact = bool(st["hess_exact"])
        dm0 = st["dm0"]
        prev_mode = np.asarray(st["prev_mode_mw"], dtype=float)
        trust_A = float(st["trust_A"])
        start_step = int(st["next_step"])
        n_exact = int(st["n_exact_hess"])
        avg_grad_s = float(st["avg_grad_s"])
        history = list(st["history"])
        _log(f"[DFT TS] resuming P-RFO from step {start_step} (maxF={_forces_metrics(grad)[0]:.3e}, exact={hess_exact})")
    else:
        cur = s2.shift_to_com(symbols, np.asarray(hf_seed["coords_np"], dtype=float))
        H_2d = np.asarray(hf_seed["hessian_ha_bohr2"], dtype=float)
        prev_mode = np.asarray(hf_seed["imag_mode_mw"], dtype=float)
        trust_A = MAX_STEP_A
        start_step = 0
        n_exact = 0
        history = []
        hess_exact = False
        _log(
            f"[DFT TS] starting DF-{s2.XC}/{opt_basis} IEF-PCM(eps={s2.EPS_WATER_298}, "
            f"g={s2.OPT_GRID_LEVEL}, leb={s2.LEBEDEV_ORDER}, aux={s2.DF_AUXBASIS}, max_step={MAX_STEP_A} A)"
        )
        tg = time.time()
        with s2._s2_env():
            e_ha, grad, mf = hr.compute_energy_grad(
                symbols, cur, xc=s2.XC, basis=opt_basis, charge=spec["charge"], spin=spec["spin"],
                solvent_model=s2.SOLVENT_MODEL, eps=s2.EPS_WATER_298, conv_tol=s2.CONV_TOL,
                grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER,
            )
        dt_g = time.time() - tg
        grad_times.append(dt_g)
        avg_grad_s = dt_g
        dm0 = mf.make_rdm1()
        max_f0, rms_f0 = _forces_metrics(grad)
        history.append({
            "step": 0,
            "energy_ha": round(float(e_ha), 9),
            "max_force_eV_A": float(f"{max_f0:.4e}"),
            "rms_force_eV_A": float(f"{rms_f0:.4e}"),
            "trust_A": round(trust_A, 4),
            "overlap": None,
            "n_neg_hess": None,
            "exact_hess": False,
            "key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
            "coords_ang": _coords_list(symbols, cur),
            "step_wall_s": round(dt_g, 2),
        })
        _save_prfo_checkpoint(
            spec, cur, e_ha, grad, H_2d, False, dm0, prev_mode, trust_A, 1, history, n_exact, avg_grad_s
        )
        _log(
            f"  [prfo#0] E={e_ha:.7f} maxF={max_f0:.4f} rmsF={rms_f0:.4f} "
            f"d={history[-1]['key_distances_A']} dt={dt_g:.1f}s"
        )
        start_step = 1

    converged = False
    polish_round_used = False
    t_hess_measured: Optional[float] = None
    exact_hess_completed = False
    last_ts_res: Optional[Dict[str, Any]] = None
    last_sp_ts: Optional[Dict[str, Any]] = None
    cutoff_reason: Optional[str] = None

    def _est_hess_s() -> float:
        if t_hess_measured is not None:
            return t_hess_measured
        # On 1 thread, 11-atom DF-B3LYP/def2-SVP IEF-PCM(g2,l17) Hessian is ~13-18x grad time.
        return max(160.0, min(280.0, 15.0 * max(avg_grad_s, 8.0)))

    step = start_step
    while step <= max_steps:
        max_f, rms_f = _forces_metrics(grad)
        if max_f <= FMAX_TS_EV_A and rms_f <= RMS_FMAX_TS_EV_A:
            if not hess_exact:
                est_h = _est_hess_s()
                if _rem_s(t0, budget_s) < est_h * 0.80:
                    cutoff_reason = (
                        f"Converged gradient (maxF={max_f:.4f} eV/A) at step {step-1} "
                        f"but remaining budget {_rem_s(t0, budget_s):.0f}s < est Hessian {est_h:.0f}s."
                    )
                    _log(f"[DFT TS] BUDGET GUARD: {cutoff_reason}")
                    break
                _log(f"[DFT TS] Forces converged (maxF={max_f:.4f}, rmsF={rms_f:.4f})! Running exact DFT Hessian...")
                th = time.time()
                with s2._s2_env():
                    e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                        symbols, cur, xc=s2.XC, basis=opt_basis, charge=spec["charge"], spin=spec["spin"],
                        solvent_model=s2.SOLVENT_MODEL, eps=s2.EPS_WATER_298, conv_tol=s2.CONV_TOL,
                        grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER,
                        mf=mf, dm0=dm0,
                    )
                t_hess_measured = time.time() - th
                H_2d = hr.hess_4d_to_2d(hess)
                hess_exact = True
                exact_hess_completed = True
                n_exact += 1
                dm0 = mf.make_rdm1()
                max_f, rms_f = _forces_metrics(grad)
                _log(f"[DFT TS] Exact Hessian #{n_exact} DONE in {t_hess_measured:.1f}s (maxF={max_f:.4f}, rmsF={rms_f:.4f})")

            ha_chk = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
            _log(f"[DFT TS] Curvature check: N_imag={ha_chk['n_imag']} nu*={ha_chk['freqs_cm1'][0]:.2f} cm-1 min_real={next((f for f in ha_chk['freqs_cm1'] if f > 0), 0.0):.1f}")
            _save_prfo_checkpoint(
                spec, cur, e_ha, grad, H_2d, True, dm0, ha_chk["modes_mw"][:, 0], trust_A, step, history, n_exact, avg_grad_s
            )
            if max_f <= FMAX_TS_EV_A and rms_f <= RMS_FMAX_TS_EV_A and ha_chk["n_imag"] == 1 and float(ha_chk["freqs_cm1"][0]) <= IMAG_CEILING_CM1:
                converged = True
                break
            elif polish_round_used or _rem_s(t0, budget_s) < _est_hess_s() + 90.0:
                cutoff_reason = (
                    f"After exact Hessian #{n_exact}: maxF={max_f:.4f}, rmsF={rms_f:.4f}, "
                    f"N_imag={ha_chk['n_imag']}, nu*={ha_chk['freqs_cm1'][0]:.2f} cm-1."
                )
                break
            else:
                # Wrong curvature or tiny drift after exact Hessian -> keep stepping cleanly
                polish_round_used = True
                prev_mode = ha_chk["modes_mw"][:, 0]

        # Reserve time for mandatory final exact DFT Hessian
        reserve_s = _est_hess_s() + 25.0
        if not hess_exact and _rem_s(t0, budget_s) <= reserve_s:
            cutoff_reason = (
                f"Stopped P-RFO at step {step-1} (maxF={max_f:.4f} eV/A) to reserve "
                f"{_rem_s(t0, budget_s):.0f}s for exact DFT analytical Hessian (est {reserve_s-25:.0f}s)."
            )
            _log(f"[DFT TS] {cutoff_reason}")
            break

        dx_ang, chosen_mode, _, overlap, n_neg = hr.prfo_step(
            symbols, cur, grad, H_2d, masses, prev_mode_mw=prev_mode, max_step_A=trust_A
        )
        disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
        if disp < 1e-6:
            cutoff_reason = f"P-RFO step collapsed (disp={disp:.2e} A)."
            break

        cand = s2.shift_to_com(symbols, cur + dx_ang)
        tg = time.time()
        try:
            s2.check_min_distance(symbols, cand, f"dft_step_{step}")
            with s2._s2_env():
                e_new, g_new, mf_new = hr.compute_energy_grad(
                    symbols, cand, xc=s2.XC, basis=opt_basis, charge=spec["charge"], spin=spec["spin"],
                    solvent_model=s2.SOLVENT_MODEL, eps=s2.EPS_WATER_298, conv_tol=s2.CONV_TOL,
                    grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER,
                    dm0=dm0 if disp < 0.20 else None,
                )
        except (RuntimeError, ValueError) as exc:
            _log(f"  [prfo#{step}] rejected ({exc}); halving trust_A {trust_A:.3f} -> {max(0.015, trust_A*0.5):.3f}")
            trust_A = max(0.015, trust_A * 0.5)
            if trust_A <= 0.0151:
                cutoff_reason = f"Repeated step failures: {exc}"
                break
            continue
        dt_g = time.time() - tg
        grad_times.append(dt_g)
        avg_grad_s = float(np.mean(grad_times[-5:]))

        new_max_f, new_rms_f = _forces_metrics(g_new)
        if (abs(e_new - e_ha) > 0.06 or new_max_f > max(max_f * 2.5, 2.5)) and trust_A > 0.02:
            _log(
                f"  [prfo#{step}] guard reject dE={e_new-e_ha:+.5f} maxF={new_max_f:.4f}; "
                f"halving trust_A -> {max(0.015, trust_A*0.5):.3f}"
            )
            trust_A = max(0.015, trust_A * 0.5)
            continue

        dx_bohr = (cand - cur).reshape(-1) * hr.ANG_TO_BOHR
        dg = (g_new - grad).reshape(-1)
        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        prev_mode = chosen_mode
        H_2d = hr.bofill_hessian_update(H_2d, dx_bohr, dg)
        hess_exact = False
        exact_hess_completed = False

        if new_max_f < max_f:
            trust_A = min(MAX_STEP_A, trust_A * 1.15)
        else:
            trust_A = max(0.018, trust_A * 0.80)

        history.append({
            "step": int(step),
            "energy_ha": round(float(e_ha), 9),
            "max_force_eV_A": float(f"{new_max_f:.4e}"),
            "rms_force_eV_A": float(f"{new_rms_f:.4e}"),
            "trust_A": round(trust_A, 4),
            "overlap": round(float(overlap), 4),
            "n_neg_hess": int(n_neg),
            "exact_hess": False,
            "key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
            "coords_ang": _coords_list(symbols, cur),
            "step_wall_s": round(dt_g, 2),
        })
        _save_prfo_checkpoint(
            spec, cur, e_ha, grad, H_2d, False, dm0, prev_mode, trust_A, step + 1, history, n_exact, avg_grad_s
        )
        _log(
            f"  [prfo#{step}] E={e_ha:.7f} maxF={new_max_f:.4f} rmsF={new_rms_f:.4f} "
            f"ov={overlap:.3f} neg={n_neg} tr={trust_A:.3f} d={history[-1]['key_distances_A']} "
            f"dt={dt_g:.1f}s rem={_rem_s(t0, budget_s):.0f}s"
        )
        step += 1

    # Mandatory exact analytical Hessian if we stopped without one and budget allows
    if not exact_hess_completed:
        est_h = _est_hess_s()
        if _rem_s(t0, budget_s) >= min(est_h * 0.85, 220.0):
            _log(f"[DFT TS] Running final exact analytical Hessian (rem={_rem_s(t0, budget_s):.0f}s, est={est_h:.0f}s)...")
            th = time.time()
            with s2._s2_env():
                e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                    symbols, cur, xc=s2.XC, basis=opt_basis, charge=spec["charge"], spin=spec["spin"],
                    solvent_model=s2.SOLVENT_MODEL, eps=s2.EPS_WATER_298, conv_tol=s2.CONV_TOL,
                    grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER,
                    mf=mf, dm0=dm0,
                )
            t_hess_measured = time.time() - th
            H_2d = hr.hess_4d_to_2d(hess)
            hess_exact = True
            exact_hess_completed = True
            n_exact += 1
            dm0 = mf.make_rdm1()
            _save_prfo_checkpoint(
                spec, cur, e_ha, grad, H_2d, True, dm0, prev_mode, trust_A, step, history, n_exact, avg_grad_s
            )
            max_f, rms_f = _forces_metrics(grad)
            _log(f"[DFT TS] Final exact Hessian #{n_exact} DONE in {t_hess_measured:.1f}s (maxF={max_f:.4f}, rmsF={rms_f:.4f})")
        else:
            _log(f"[DFT TS] SKIPPED final exact Hessian (rem={_rem_s(t0, budget_s):.0f}s < needed).")

    if exact_hess_completed:
        if mf is None:
            mf = s2._build_pyscf_mf_s2(
                symbols, cur, xc=s2.XC, basis=opt_basis, charge=spec["charge"], spin=spec["spin"],
                solvent_model=s2.SOLVENT_MODEL, eps=s2.EPS_WATER_298, conv_tol=s2.CONV_TOL,
                grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, dm0=dm0,
            )
        last_ts_res = _package_stationary_res(
            f"s3_{RID}", symbols, cur, e_ha, grad, H_2d, mf, spec,
            n_steps=len(history), n_exact=n_exact, converged=converged,
            wall_s=time.time() - t_phase, basis=opt_basis, grid_level=s2.OPT_GRID_LEVEL,
        )
        # Re-check strict convergence flag after final Hessian
        if (
            last_ts_res["max_force_eV_A"] <= FMAX_TS_EV_A
            and last_ts_res["rms_force_eV_A"] <= RMS_FMAX_TS_EV_A
            and last_ts_res["n_imag"] == 1
            and last_ts_res["imag_freq_cm1"] <= IMAG_CEILING_CM1
        ):
            last_ts_res["converged"] = True
            last_ts_res["ts_verified"] = True

        # SP upgrade on TS (def2-TZVP, g3, leb=17) if budget allows
        if _rem_s(t0, budget_s) >= 25.0:
            last_sp_ts = s2.compute_sp_com(
                symbols, last_ts_res["coords_ang"], sp_basis,
                spec["charge"], spec["spin"], grid_level=s2.SP_GRID_LEVEL,
                lebedev_order=s2.LEBEDEV_ORDER, solvent_model=s2.SOLVENT_MODEL,
            )
        meta = {
            "exact_hess_completed": True,
            "t_ts_hess_s": round(float(t_hess_measured or 0.0), 2),
            "avg_grad_s": round(avg_grad_s, 2),
            "cutoff_reason": cutoff_reason,
            "n_steps": len(history),
            "n_exact_hess": n_exact,
        }
        PKL_DIR.mkdir(parents=True, exist_ok=True)
        with open(TS_ONLY_PKL, "wb") as fh:
            pickle.dump((last_ts_res, last_sp_ts, meta), fh)

        native_ts = s2.pyscf_native_thermo_check(
            symbols, last_ts_res["coords_ang"], last_ts_res["hessian_ha_bohr2"],
            last_ts_res["energy_ha"], spec["charge"], spec["spin"], basis=opt_basis, T_K=s2.T_STD_K,
        )
        s2._save_json(
            TS_ONLY_JSON,
            {
                "id": RID,
                "ts_verified": bool(last_ts_res["ts_verified"]),
                "converged": bool(last_ts_res["converged"]),
                "n_imag": int(last_ts_res["n_imag"]),
                "imag_freq_cm1": round(float(last_ts_res["imag_freq_cm1"]), 2),
                "h_imag_participation": {str(k): round(v, 4) for k, v in last_ts_res["h_imag_participation"].items()},
                "key_distances_ts_A": s2.pair_distances(last_ts_res["coords_ang"], spec["key_pairs"]),
                "ts": s2.serialize_stationary(last_ts_res, last_sp_ts, sp_label="sp", com_dipole=last_ts_res["dipole_com_debye"]),
                "native_pyscf_thermo_TS_298K": native_ts,
                "meta": meta,
            },
        )
        _log(
            f"[DFT TS] SAVED ts_only verified={last_ts_res['ts_verified']} N_imag={last_ts_res['n_imag']} "
            f"nu*={last_ts_res['imag_freq_cm1']:.2f} maxF={last_ts_res['max_force_eV_A']:.4f} "
            f"E_svp={last_ts_res['energy_ha']:.7f} E_tzvp={last_sp_ts['energy_ha'] if last_sp_ts else None}"
        )
        return last_ts_res, last_sp_ts, meta

    meta = {
        "exact_hess_completed": False,
        "t_ts_hess_s": None,
        "avg_grad_s": round(avg_grad_s, 2),
        "cutoff_reason": cutoff_reason or "No exact Hessian completed within wall-clock budget.",
        "n_steps": len(history),
        "n_exact_hess": n_exact,
        "latest_energy_ha": round(float(e_ha), 9),
        "latest_max_force_eV_A": float(f"{_forces_metrics(grad)[0]:.4e}"),
        "latest_rms_force_eV_A": float(f"{_forces_metrics(grad)[1]:.4e}"),
        "latest_coords_ang": _coords_list(symbols, cur),
        "latest_key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
    }
    return None, None, meta


# ---------------------------------------------------------------------------
# Phase 3: Budget-aware, per-step-checkpointed bidirectional IRC
# ---------------------------------------------------------------------------
def _bfgs_downhill_branch(
    sign_label: str,
    start_coords: np.ndarray,
    spec: Dict[str, Any],
    t0: float,
    budget_s: float,
    est_hess_s: float,
    max_steps: int = 32,
) -> Dict[str, Any]:
    """
    Smooth trust-capped BFGS downhill minimization from TS ± delta_A * imag_vec.
    Checkpoints every step immediately to s3_TS_F1_enol_w1_irc_{sign_label}_traj.json
    and _irc_{sign_label}.pkl. Never overruns the worker wall-clock budget.
    """
    traj_json = CKPT_DIR / f"s3_{RID}_irc_{sign_label}_traj.json"
    br_pkl = PKL_DIR / f"s3_{RID}_irc_{sign_label}.pkl"
    if br_pkl.exists():
        with open(br_pkl, "rb") as fh:
            data = pickle.load(fh)
        if data.get("hess_verified"):
            _log(f"[IRC {sign_label}] loaded verified cache N_imag={data['endpoint']['n_imag']}")
            return data

    symbols = spec["symbols"]
    opt_basis = spec["opt_basis"]
    t_b = time.time()
    cur = s2.shift_to_com(symbols, start_coords)
    with s2._s2_env():
        e_ha, grad, mf = hr.compute_energy_grad(
            symbols, cur, xc=s2.XC, basis=opt_basis, charge=spec["charge"], spin=spec["spin"],
            solvent_model=s2.SOLVENT_MODEL, eps=s2.EPS_WATER_298, conv_tol=s2.CONV_TOL,
            grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER,
        )
    dm0 = mf.make_rdm1()
    max_f, rms_f = _forces_metrics(grad)
    frames: List[Dict[str, Any]] = [{
        "coords_ang": cur.copy(),
        "energy_ha": float(e_ha),
        "max_force_eV_A": float(f"{max_f:.4e}"),
    }]

    # BFGS inverse Hessian in atomic units (bohr / Ha), initialized at ~0.04*I?
    # Note typical bond stiffness is ~0.3-0.5 Ha/bohr^2 -> H_inv ~ 3.0 bohr^2/Ha.
    n3 = 3 * len(symbols)
    H_inv = np.eye(n3, dtype=float) * 3.0
    converged = False
    cutoff_reason: Optional[str] = None
    min_step_reserve = 25.0

    for step in range(1, max_steps + 1):
        max_f, rms_f = _forces_metrics(grad)
        if max_f <= IRC_FMAX_EV_A and rms_f <= IRC_RMS_FMAX_EV_A:
            converged = True
            break
        if _rem_s(t0, budget_s) < min_step_reserve:
            cutoff_reason = f"Stopped IRC {sign_label} at step {step-1} (maxF={max_f:.4f} eV/A) due to budget."
            break

        maxstep_A = 0.055 if step <= 10 else 0.13
        g_flat = grad.reshape(-1)
        p_bohr = -(H_inv @ g_flat)
        p_ang = (p_bohr / hr.ANG_TO_BOHR).reshape(len(symbols), 3)
        # Ensure downhill direction
        if float(np.dot(p_bohr, g_flat)) >= 0.0:
            H_inv = np.eye(n3, dtype=float) * 3.0
            p_bohr = -(H_inv @ g_flat)
            p_ang = (p_bohr / hr.ANG_TO_BOHR).reshape(len(symbols), 3)
        p_max = float(np.max(np.linalg.norm(p_ang, axis=1)))
        if p_max > maxstep_A:
            p_ang = p_ang * (maxstep_A / p_max)
            p_bohr = (p_ang * hr.ANG_TO_BOHR).reshape(-1)

        accepted = False
        scale = 1.0
        for _ in range(4):
            cand = s2.shift_to_com(symbols, cur + scale * p_ang)
            try:
                s2.check_min_distance(symbols, cand, f"irc_{sign_label}_{step}")
                with s2._s2_env():
                    e_new, g_new, mf_new = hr.compute_energy_grad(
                        symbols, cand, xc=s2.XC, basis=opt_basis, charge=spec["charge"], spin=spec["spin"],
                        solvent_model=s2.SOLVENT_MODEL, eps=s2.EPS_WATER_298, conv_tol=s2.CONV_TOL,
                        grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, dm0=dm0,
                    )
            except (RuntimeError, ValueError):
                scale *= 0.5
                continue
            if e_new <= e_ha + 2e-4:
                accepted = True
                break
            scale *= 0.5
            if _rem_s(t0, budget_s) < min_step_reserve:
                break

        if not accepted:
            cutoff_reason = f"IRC {sign_label} backtracking stopped at step {step} (maxF={max_f:.4f})."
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
            H_inv = np.eye(n3, dtype=float) * 3.0

        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        max_f, rms_f = _forces_metrics(grad)
        frames.append({
            "coords_ang": cur.copy(),
            "energy_ha": float(e_ha),
            "max_force_eV_A": float(f"{max_f:.4e}"),
        })
        if step % 2 == 0 or converged or step == 1:
            s2._save_json(
                traj_json,
                {
                    "id": RID,
                    "branch": sign_label,
                    "n_frames": len(frames),
                    "converged": converged,
                    "latest_energy_ha": round(float(e_ha), 9),
                    "latest_max_force_eV_A": float(f"{max_f:.4e}"),
                    "latest_key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
                    "frames": [
                        {
                            "step": i,
                            "energy_ha": round(float(fr["energy_ha"]), 9),
                            "max_force_eV_A": fr["max_force_eV_A"],
                            "coords_ang": _coords_list(symbols, fr["coords_ang"]),
                        }
                        for i, fr in enumerate(frames)
                    ],
                },
            )
            _log(
                f"  [IRC {sign_label}#{step}] E={e_ha:.7f} maxF={max_f:.4f} rmsF={rms_f:.4f} "
                f"d={s2.pair_distances(cur, spec['key_pairs'])} rem={_rem_s(t0, budget_s):.0f}s"
            )

    # Always write final trajectory snapshot
    s2._save_json(
        traj_json,
        {
            "id": RID,
            "branch": sign_label,
            "n_frames": len(frames),
            "converged": converged,
            "latest_energy_ha": round(float(e_ha), 9),
            "latest_max_force_eV_A": float(f"{_forces_metrics(grad)[0]:.4e}"),
            "latest_key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
            "cutoff_reason": cutoff_reason,
            "frames": [
                {
                    "step": i,
                    "energy_ha": round(float(fr["energy_ha"]), 9),
                    "max_force_eV_A": fr["max_force_eV_A"],
                    "coords_ang": _coords_list(symbols, fr["coords_ang"]),
                }
                for i, fr in enumerate(frames)
            ],
        },
    )

    endpoint_res: Optional[Dict[str, Any]] = None
    hess_verified = False
    if converged and _rem_s(t0, budget_s) >= max(est_hess_s * 0.85, 60.0):
        _log(f"[IRC {sign_label}] endpoint converged (maxF={_forces_metrics(grad)[0]:.4f}); running exact Hessian...")
        th = time.time()
        with s2._s2_env():
            e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                symbols, cur, xc=s2.XC, basis=opt_basis, charge=spec["charge"], spin=spec["spin"],
                solvent_model=s2.SOLVENT_MODEL, eps=s2.EPS_WATER_298, conv_tol=s2.CONV_TOL,
                grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, mf=mf, dm0=dm0,
            )
        H_2d = hr.hess_4d_to_2d(hess)
        endpoint_res = _package_stationary_res(
            f"s3_{RID}_{sign_label}", symbols, cur, e_ha, grad, H_2d, mf, spec,
            n_steps=len(frames) - 1, n_exact=1, converged=True,
            wall_s=time.time() - t_b, basis=opt_basis, grid_level=s2.OPT_GRID_LEVEL,
        )
        hess_verified = True
        _log(
            f"[IRC {sign_label}] Hessian DONE ({time.time()-th:.1f}s) "
            f"N_imag={endpoint_res['n_imag']} min_f={endpoint_res['freqs_cm1'][0]:.1f} cm-1"
        )
    elif converged:
        cutoff_reason = (
            f"IRC {sign_label} converged (maxF={_forces_metrics(grad)[0]:.4f}) "
            f"but deferred endpoint Hessian (rem={_rem_s(t0, budget_s):.0f}s < est {est_hess_s:.0f}s)."
        )
        _log(f"[IRC {sign_label}] {cutoff_reason}")

    out = {
        "sign": sign_label,
        "converged": bool(converged),
        "hess_verified": bool(hess_verified),
        "endpoint": endpoint_res,
        "last_coords_ang": cur,
        "last_energy_ha": float(e_ha),
        "last_max_force_eV_A": float(f"{_forces_metrics(grad)[0]:.4e}"),
        "frames": frames,
        "cutoff_reason": cutoff_reason,
        "wall_s": round(time.time() - t_b, 2),
    }
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    with open(br_pkl, "wb") as fh:
        pickle.dump(out, fh)
    return out


def _assemble_path_frames(
    r_branch: List[Dict[str, Any]],
    ts_coords: np.ndarray,
    ts_energy_ha: float,
    p_branch: List[Dict[str, Any]],
    e_ref_ha: float,
    target_n: int = 15,
) -> List[Dict[str, Any]]:
    # Both r_branch and p_branch arrive ordered [TS+delta ... endpoint]
    rev_r = list(reversed(r_branch))
    half_n = target_n // 2
    r_sub = hr._resample_frames(rev_r + [{"coords_ang": ts_coords, "energy_ha": ts_energy_ha}], half_n + 1)[:-1]
    p_sub = hr._resample_frames([{"coords_ang": ts_coords, "energy_ha": ts_energy_ha}] + p_branch, half_n + 1)[1:]
    raw_path = r_sub + [{"coords_ang": ts_coords.copy(), "energy_ha": float(ts_energy_ha)}] + p_sub
    aligned = [raw_path[0]["coords_ang"].copy()]
    for fr in raw_path[1:]:
        al, _ = hr.kabsch_align(fr["coords_ang"], aligned[-1])
        aligned.append(al)
    n_tot = len(raw_path)
    out = []
    for i, (fr, c_al) in enumerate(zip(raw_path, aligned)):
        label = "reactant" if i == 0 else ("TS" if i == half_n else ("product" if i == n_tot - 1 else f"path_{i}"))
        out.append({
            "frame": i,
            "label": label,
            "energy_ha": round(float(fr["energy_ha"]), 8),
            "rel_energy_kcal_mol": round((float(fr["energy_ha"]) - e_ref_ha) * hr.HA_TO_KCAL_MOL, 4),
            "coords_ang": [[round(float(x), 5) for x in row] for row in c_al],
        })
    return out


# ---------------------------------------------------------------------------
# Reference monomers (optional separated-monomer bimolecular barrier)
# ---------------------------------------------------------------------------
def _load_s1_monomers_for_sep(spec: Dict[str, Any], t0: float, budget_s: float) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    m_specs = s2.monomer_specs()
    for nm in (spec.get("sep_reactants") or []):
        pkl_path = CKPT_DIR / "_pkl" / f"monomer_{nm}.pkl"
        if not pkl_path.exists():
            continue
        if _rem_s(t0, budget_s) < 25.0:
            break
        with open(pkl_path, "rb") as fh:
            res, _, _ = pickle.load(fh)
        res["coords_ang"] = s2.shift_to_com(res["symbols"], res["coords_ang"])
        sp_tzvp = s2.compute_sp_com(
            res["symbols"], res["coords_ang"], s2.NEUTRAL_SP_BASIS,
            res["charge"], res["spin"], grid_level=s2.SP_GRID_LEVEL,
            lebedev_order=s2.LEBEDEV_ORDER, solvent_model=s2.SOLVENT_MODEL,
        )
        sp_svp = s2.compute_sp_com(
            res["symbols"], res["coords_ang"], s2.NEUTRAL_OPT_BASIS,
            res["charge"], res["spin"], grid_level=s2.OPT_GRID_LEVEL,
            lebedev_order=s2.LEBEDEV_ORDER, solvent_model=s2.SOLVENT_MODEL,
        )
        res["energy_ha"] = float(sp_svp["energy_ha"])
        res["grid_level"] = s2.OPT_GRID_LEVEL
        res["lebedev_order"] = s2.LEBEDEV_ORDER
        res["dipole_com_debye"] = sp_svp["dipole_com_debye"]
        out[nm] = {
            "res": res,
            "sp": sp_tzvp,
            "sigma": int(m_specs[nm]["sigma"]),
            "formula": m_specs[nm]["formula"],
            "source": "s1_cached_geom_hess_g3_l11_plus_s3_matched_g2_g3_l17_SP",
        }
    return out


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-min", type=float, default=9.8, help="Internal soft wall-clock cutoff (minutes)")
    parser.add_argument("--resume", action="store_true", help="Resume P-RFO from s3_prfo_TS_F1_enol_w1_state.pkl")
    parser.add_argument("--skip-irc", action="store_true")
    parser.add_argument("--max-steps", type=int, default=24)
    args = parser.parse_args()

    t0 = time.time()
    budget_s = float(args.budget_min) * 60.0
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)

    spec = _get_spec()
    symbols = spec["symbols"]
    _log(f"=== SPRINT 3 WORKER C START: {RID} (budget={args.budget_min:.1f} min, 1 thread) ===")
    sc = hr.run_analytical_self_checks()
    _log(f"Self-checks OK: eyring_pref(298.15K)={sc['eyring_prefactor_298p15K_s_inv']:.4e} s^-1")

    # Phase 0: Fast HF/3-21G PCM Hessian seed
    hf_seed = build_hf_pcm_seed(spec, t0, budget_s)

    # Phase 1 & 2: DF-B3LYP/def2-SVP IEF-PCM(g2,l17) P-RFO + exact analytical Hessian
    ts_res, sp_ts, ts_meta = run_dft_ts_polish(
        spec, hf_seed, t0, budget_s, resume=args.resume, max_steps=args.max_steps
    )

    ts_verified = bool(ts_res is not None and ts_res.get("ts_verified"))
    irc_verified = False
    irc_connected = False
    irc_block: Dict[str, Any] = {"irc_connected": False, "irc_verified": False}
    r_res = p_res = sp_r = sp_p = None
    kinetics = None
    native_crosscheck = None
    balance = None
    flipped = False
    monomers: Dict[str, Dict[str, Any]] = {}

    # Phase 3: Bidirectional IRC (strictly if TS verified N_imag==1)
    if ts_verified and not args.skip_irc and _rem_s(t0, budget_s) >= 60.0:
        masses = hr.get_masses_amu(symbols)
        inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
        v_mw = np.asarray(ts_res["imag_mode_mw"], dtype=float)
        v_cart = (inv_sqrt_m * v_mw).reshape(len(symbols), 3)
        max_v = float(np.max(np.linalg.norm(v_cart, axis=1)))
        step_vec = v_cart * (IRC_DELTA_A / max(max_v, 1e-12))
        ts_coords = np.asarray(ts_res["coords_ang"], dtype=float)
        est_hess = float(ts_meta.get("t_ts_hess_s") or 180.0)

        _log(f"[IRC] Starting bidirectional IRC (±{IRC_DELTA_A:.2f} A, est_hess={est_hess:.0f}s, rem={_rem_s(t0, budget_s):.0f}s)...")
        br_plus = _bfgs_downhill_branch("plus", ts_coords + step_vec, spec, t0, budget_s, est_hess)
        br_minus = None
        if _rem_s(t0, budget_s) >= 35.0:
            br_minus = _bfgs_downhill_branch("minus", ts_coords - step_vec, spec, t0, budget_s, est_hess)

        if br_minus is not None:
            # Orient using direction_rule == "r_lt_p" on C2-H2a (atoms 3, 5)
            c_plus = br_plus["endpoint"]["coords_ang"] if br_plus["endpoint"] else br_plus["last_coords_ang"]
            c_minus = br_minus["endpoint"]["coords_ang"] if br_minus["endpoint"] else br_minus["last_coords_ang"]
            kp0 = spec["key_pairs"][0]
            d_plus = float(np.linalg.norm(c_plus[kp0[1]] - c_plus[kp0[2]]))
            d_minus = float(np.linalg.norm(c_minus[kp0[1]] - c_minus[kp0[2]]))
            flipped = (d_plus > d_minus) if spec["direction_rule"] == "r_lt_p" else (d_plus < d_minus)
            b_r, b_p = (br_minus, br_plus) if flipped else (br_plus, br_minus)

            r_res, p_res = b_r["endpoint"], b_p["endpoint"]
            c_r = r_res["coords_ang"] if r_res else b_r["last_coords_ang"]
            c_p = p_res["coords_ang"] if p_res else b_p["last_coords_ang"]
            e_r_ref = float(r_res["energy_ha"] if r_res else b_r["last_energy_ha"])

            path_frames = _assemble_path_frames(
                b_r["frames"], ts_coords, float(ts_res["energy_ha"]), b_p["frames"], e_r_ref, target_n=15
            )
            r_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(symbols, c_r)]
            p_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(symbols, c_p)]
            distinct = (
                hr.covalent_bond_signature(symbols, c_r) != hr.covalent_bond_signature(symbols, c_p)
                or hr.sorted_element_distance_rmsd(symbols, c_r, c_p) > 0.20
            )
            both_minima = bool(
                r_res is not None and p_res is not None
                and r_res["n_imag"] == 0 and p_res["n_imag"] == 0
            )
            irc_connected = bool(both_minima and distinct)
            irc_verified = irc_connected
            irc_block = {
                "irc_connected": irc_connected,
                "irc_verified": irc_verified,
                "both_endpoints_converged": bool(b_r["converged"] and b_p["converged"]),
                "both_endpoints_hess_verified": bool(r_res is not None and p_res is not None),
                "both_endpoints_minima": both_minima,
                "endpoints_distinct": bool(distinct),
                "delta_A": IRC_DELTA_A,
                "orientation_flipped_to_match_fwd": bool(flipped),
                "reactant_bonds": r_bonds,
                "product_bonds": p_bonds,
                "n_path_frames": len(path_frames),
                "ts_frame_index": len(path_frames) // 2,
                "partial_cutoff_plus": br_plus.get("cutoff_reason"),
                "partial_cutoff_minus": br_minus.get("cutoff_reason"),
                "xyz_path_frames": path_frames,
            }

            # SP upgrades on RC and PC (def2-TZVP g3, leb=17) if budget allows
            if _rem_s(t0, budget_s) >= 25.0:
                sp_r = s2.compute_sp_com(
                    symbols, c_r, spec["sp_basis"], spec["charge"], spec["spin"],
                    grid_level=s2.SP_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, solvent_model=s2.SOLVENT_MODEL,
                )
            if _rem_s(t0, budget_s) >= 25.0:
                sp_p = s2.compute_sp_com(
                    symbols, c_p, spec["sp_basis"], spec["charge"], spec["spin"],
                    grid_level=s2.SP_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, solvent_model=s2.SOLVENT_MODEL,
                )

            if irc_verified and r_res is not None and p_res is not None:
                balance = s2.verify_strict_spin_and_balance(
                    r_res["symbols"], r_res["charge"], r_res["spin"],
                    ts_res["symbols"], ts_res["charge"], ts_res["spin"],
                    p_res["symbols"], p_res["charge"], p_res["spin"],
                )
                assert balance["balanced"], f"Conservation failed: {balance}"
                native_checks = {
                    "RC": s2.pyscf_native_thermo_check(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"], r_res["energy_ha"], spec["charge"], spec["spin"], basis=spec["opt_basis"], T_K=s2.T_STD_K),
                    "TS": s2.pyscf_native_thermo_check(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"], ts_res["energy_ha"], spec["charge"], spec["spin"], basis=spec["opt_basis"], T_K=s2.T_STD_K),
                    "PC": s2.pyscf_native_thermo_check(symbols, p_res["coords_ang"], p_res["hessian_ha_bohr2"], p_res["energy_ha"], spec["charge"], spec["spin"], basis=spec["opt_basis"], T_K=s2.T_STD_K),
                }
                ha_r = hr.harmonic_analysis(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"])
                ha_t = hr.harmonic_analysis(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])
                hr_r = hr.compute_rrho_thermo(r_res["energy_ha"], symbols, r_res["coords_ang"], ha_r["freqs_cm1"], ha_r["inertia_amu_ang2"], ha_r["is_linear"], T_K=s2.T_STD_K, rot_sym=1, spin=spec["spin"])
                hr_t = hr.compute_rrho_thermo(ts_res["energy_ha"], symbols, ts_res["coords_ang"], ha_t["freqs_cm1"], ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=s2.T_STD_K, rot_sym=1, spin=spec["spin"])
                dG_nat = (native_checks["TS"]["G_1M_ha"] - native_checks["RC"]["G_1M_ha"]) * hr.HA_TO_KCAL_MOL
                dG_hr = (hr_t["G_1M_rrho_ha"] - hr_r["G_1M_rrho_ha"]) * hr.HA_TO_KCAL_MOL
                native_crosscheck = {
                    "RC": native_checks["RC"],
                    "TS": native_checks["TS"],
                    "PC": native_checks["PC"],
                    "dG_dag_native_kcal_mol": round(dG_nat, 4),
                    "dG_dag_hr_kcal_mol": round(dG_hr, 4),
                    "abs_diff_kcal_mol": round(abs(dG_nat - dG_hr), 4),
                }
                # Load S1 monomers if time permits for bimolecular dG‡_1M
                monomers = _load_s1_monomers_for_sep(spec, t0, budget_s)
                if sp_r is not None and sp_p is not None and sp_ts is not None:
                    # Run compute_kinetics_bundle (sep_reactants used only if both GA and H2O loaded)
                    spec_for_kin = dict(spec)
                    if not all(k in monomers for k in (spec.get("sep_reactants") or [])):
                        spec_for_kin["sep_reactants"] = None
                    kinetics = s2.compute_kinetics_bundle(
                        spec_for_kin, r_res, ts_res, p_res, sp_r, sp_ts, sp_p, monomers
                    )
                    # Hard closure error check <= 1e-3 kcal/mol
                    for lvl_name, kin in kinetics.items():
                        for tkey, entry in kin["by_temperature"].items():
                            assert entry["thermodynamic_closure_err_kcal_mol"] <= 1e-3, (
                                f"Closure err too large at {lvl_name} {tkey}: {entry['thermodynamic_closure_err_kcal_mol']}"
                            )
        else:
            irc_block = {
                "irc_connected": False,
                "irc_verified": False,
                "reason": "Wall-clock budget ended after plus branch; minus branch pending.",
                "plus_converged": bool(br_plus["converged"]),
                "plus_hess_verified": bool(br_plus["hess_verified"]),
                "partial_cutoff_plus": br_plus.get("cutoff_reason"),
                "plus_n_frames": len(br_plus["frames"]),
            }
    elif ts_verified and not args.skip_irc:
        irc_block = {
            "irc_connected": False,
            "irc_verified": False,
            "reason": f"Remaining wall-clock {_rem_s(t0, budget_s):.0f}s < 60s after TS Hessian; IRC deferred with verified TS checkpoint saved.",
        }
    elif ts_res is not None:
        irc_block = {
            "irc_connected": False,
            "irc_verified": False,
            "reason": f"TS not strictly verified (converged={ts_res['converged']}, maxF={ts_res['max_force_eV_A']:.4f}, N_imag={ts_res['n_imag']}, nu*={ts_res['imag_freq_cm1']:.2f}).",
        }
    else:
        irc_block = {
            "irc_connected": False,
            "irc_verified": False,
            "reason": f"TS exact Hessian deferred: {ts_meta.get('cutoff_reason')}",
        }

    # Build final status string honestly
    if ts_verified and irc_verified:
        status = "VERIFIED"
    elif ts_verified:
        status = "TS_VERIFIED_IRC_PENDING"
    elif ts_res is not None:
        status = "TS_EXACT_HESS_COMPLETED_NOT_VERIFIED"
    else:
        status = "PRFO_PARTIAL_CHECKPOINT_SAVED"

    # Key distances summary
    kd: Dict[str, Any] = {}
    if r_res is not None:
        kd["reactant"] = s2.pair_distances(r_res["coords_ang"], spec["key_pairs"])
    if ts_res is not None:
        kd["ts"] = s2.pair_distances(ts_res["coords_ang"], spec["key_pairs"])
    if p_res is not None:
        kd["product"] = s2.pair_distances(p_res["coords_ang"], spec["key_pairs"])
    if not kd and "latest_key_distances_A" in ts_meta:
        kd["ts_partial"] = ts_meta["latest_key_distances_A"]

    elapsed_s = time.time() - t0
    payload: Dict[str, Any] = {
        "schema_version": "3.0",
        "cycle_id": "exp21_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 3,
        "worker": "quantum_ts_worker_c",
        "expert_id": "water_kinetics_physicist",
        "id": RID,
        "title": spec["title"],
        "equation": spec["equation"],
        "status": status,
        "ts_verified": ts_verified,
        "irc_verified": irc_verified,
        "irc_connected": irc_connected,
        "n_atoms": len(symbols),
        "charge": int(spec["charge"]),
        "spin": int(spec["spin"]),
        "level_of_theory": {
            "seed_hess": "HF/3-21G IEF-PCM(eps=78.4, lebedev_order=17)",
            "opt_hess_irc": f"DF-{s2.XC}/{spec['opt_basis']} + {s2.SOLVENT_MODEL}(eps={s2.EPS_WATER_298}, lebedev_order={s2.LEBEDEV_ORDER}, grid_level={s2.OPT_GRID_LEVEL})",
            "sp_upgrade": f"DF-{s2.XC}/{spec['sp_basis']} + {s2.SOLVENT_MODEL}(eps={s2.EPS_WATER_298}, lebedev_order={s2.LEBEDEV_ORDER}, grid_level={s2.SP_GRID_LEVEL})",
            "auxbasis": s2.DF_AUXBASIS,
            "symmetry": False,
            "threads": 1,
        },
        "hf321g_pcm_seed": {k: v for k, v in hf_seed.items() if k not in ("coords_np", "hessian_ha_bohr2", "imag_mode_mw")},
        "ts_opt_meta": ts_meta,
        "key_distances_A": kd,
        "conservation_check": balance,
        "ts": s2.serialize_stationary(ts_res, sp_ts, sp_label="sp", com_dipole=ts_res.get("dipole_com_debye")) if ts_res is not None else None,
        "reactant_complex": s2.serialize_stationary(r_res, sp_r, sp_label="sp", com_dipole=r_res.get("dipole_com_debye")) if r_res is not None else None,
        "product_complex": s2.serialize_stationary(p_res, sp_p, sp_label="sp", com_dipole=p_res.get("dipole_com_debye")) if p_res is not None else None,
        "partial_sp_rc_ha": round(float(sp_r["energy_ha"]), 9) if (sp_r is not None and r_res is None) else None,
        "partial_sp_pc_ha": round(float(sp_p["energy_ha"]), 9) if (sp_p is not None and p_res is None) else None,
        "irc": irc_block,
        "native_pyscf_thermo_crosscheck_298K": native_crosscheck,
        "kinetics": kinetics,
        "monomer_sources": {k: v["source"] for k, v in monomers.items()},
        "elapsed_s": round(elapsed_s, 2),
        "declared_assumptions": [
            "BUG-R4-01: pKw=12.60 at 353.15 K; 353.15 K reuses 298.15 K geometry and eps=78.4 PCM energy (vs actual eps(353.15 K)~60.9) and linear k_diff(T) ignores ~2.5x viscosity drop (conservative).",
            "BUG-R4-03/07: Positive-real freq_au filtering and 2D->4D Hessian transpose before native pyscf_thermo.thermo().",
            "BUG-R4-04: Explicit auxbasis='def2-universal-jkfit', symmetry=False, COM-centered origin-invariant dipoles.",
            "BUG-R4-05: Strict exact spin multiplicity match in conservation check.",
            "BUG-R4-06: Standardized Eckart->Wigner switch at |nu*|>1800 cm^-1 or kappa_eckart>1000.",
            "Bimolecular separated-monomer dG‡_1M (if present) uses S1 cached glycolaldehyde/H2O geometries & Hessians (def2-SVP g3, l11) with fresh S3 g2/g3 l17 SP upgrades; complex RC->TS->PC kinetics are strictly matched g2/g3 l17.",
        ],
    }
    s2._save_json(OUTPUT_JSON, payload)

    # Expert board summary brief
    findings = [
        f"TS_F1_enol_w1 status={status} (ts_verified={ts_verified}, irc_verified={irc_verified}, elapsed={elapsed_s:.1f}s).",
        f"HF/3-21G IEF-PCM seed ({hf_seed['source_label']}): N_imag={hf_seed['n_imag']}, nu*={hf_seed['imag_freq_cm1']:.2f} cm^-1, maxF={hf_seed['max_force_eV_A']:.3e} eV/A, ov_gas={hf_seed['mode_overlap_vs_gas']:.3f}.",
    ]
    receipts: Dict[str, Any] = {
        "status": status,
        "ts_verified": ts_verified,
        "irc_verified": irc_verified,
        "elapsed_s": round(elapsed_s, 1),
        "n_prfo_steps": ts_meta.get("n_steps"),
        "n_exact_hess_ts": ts_meta.get("n_exact_hess"),
    }
    if ts_res is not None:
        findings.append(
            f"DFT TS ({spec['opt_basis']}): N_imag={ts_res['n_imag']}, nu*={ts_res['imag_freq_cm1']:.2f} cm^-1, "
            f"maxF={ts_res['max_force_eV_A']:.4f} eV/A, dip_COM={ts_res['dipole_com_debye']:.3f} D."
        )
        receipts.update({
            "nu_imag_cm1": round(float(ts_res["imag_freq_cm1"]), 2),
            "ts_max_force_eV_A": float(f"{ts_res['max_force_eV_A']:.4e}"),
            "E_ts_svp_ha": round(float(ts_res["energy_ha"]), 9),
            "E_ts_tzvp_ha": round(float(sp_ts["energy_ha"]), 9) if sp_ts else None,
        })
    if kinetics is not None:
        tzvp_key = f"{spec['sp_basis'].replace('-', '_')}_SP_on_{spec['opt_basis'].replace('-', '_')}"
        k298 = kinetics[tzvp_key]["by_temperature"]["298.15K"]
        k353 = kinetics[tzvp_key]["by_temperature"]["353.15K"]
        findings.append(
            f"TZVP//SVP RC->TS->PC: dG‡(298K)={k298['dG_dag_fwd_rrho_kcal_mol']:.2f}, dG_rxn={k298['dG_rxn_rrho_kcal_mol']:.2f} kcal/mol, "
            f"t1/2={k298['half_life_uni_primary_human']} (298K) / {k353['half_life_uni_primary_human']} (353K), "
            f"KIE_W={k298['KIE_H_to_D']['KIE_Wigner']}, closure_err={k298['thermodynamic_closure_err_kcal_mol']:.2e}."
        )
        receipts.update({
            "dG_dag_RC_298K_tzvp_kcal": k298["dG_dag_fwd_rrho_kcal_mol"],
            "dG_dag_RC_353K_tzvp_kcal": k353["dG_dag_fwd_rrho_kcal_mol"],
            "dG_rxn_RC_PC_298K_tzvp_kcal": k298["dG_rxn_rrho_kcal_mol"],
            "closure_err_298K": k298["thermodynamic_closure_err_kcal_mol"],
            "kappa_wigner_298K": k298["kappa_wigner"],
            "kappa_eckart_298K": k298["kappa_eckart"],
            "primary_tunnel_298K": k298["primary_tunnel_model"],
            "KIE_298K": k298["KIE_H_to_D"],
            "t_half_uni_298K": k298["half_life_uni_primary_human"],
            "t_half_uni_353K": k353["half_life_uni_primary_human"],
        })
        if "bimolecular_from_separated" in k298:
            receipts["dG_dag_1M_298K_tzvp_kcal"] = k298["bimolecular_from_separated"]["dG_dag_1M_rrho_kcal_mol"]
            receipts["t_half_55p5M_298K"] = k298["bimolecular_from_separated"]["bulk_water_55p5M"]["t_half_human"]
            receipts["t_half_55p5M_353K"] = k353["bimolecular_from_separated"]["bulk_water_55p5M"]["t_half_human"]
    if native_crosscheck is not None:
        receipts["native_thermo_abs_diff_kcal"] = native_crosscheck["abs_diff_kcal_mol"]

    board = {
        "sprint": 3,
        "rung": 4,
        "worker": "quantum_ts_worker_c",
        "expert_id": "water_kinetics_physicist",
        "target": RID,
        "verdict": "PASS" if (ts_verified and irc_verified) else ("PARTIAL" if ts_verified else "PARTIAL_CHECKPOINT"),
        "key_findings": findings,
        "quantitative_receipts": receipts,
        "declared_assumptions": payload["declared_assumptions"],
        "checkpoints_saved": [
            str(HF_PCM_SEED_JSON.relative_to(REPO_ROOT)),
            str(PRFO_STEPS_JSON.relative_to(REPO_ROOT)),
            str(TS_ONLY_JSON.relative_to(REPO_ROOT)) if TS_ONLY_JSON.exists() else None,
            str(OUTPUT_JSON.relative_to(REPO_ROOT)),
        ],
        "next_sprint_handoff": (
            "If VERIFIED, plug TS_F1_enol_w1 barrier into Rung 4 ODE and run CCSD(T) SP check on TS_F1_enol_w1. "
            "Otherwise resume directly from s3_prfo_TS_F1_enol_w1_state.pkl / s3_TS_F1_enol_w1_ts_only.pkl / s3_TS_F1_enol_w1_irc_*_traj.json."
        ),
    }
    s2._save_json(BOARD_JSON, board)
    _log(f"=== SPRINT 3 WORKER C DONE status={status} ts_ok={ts_verified} irc_ok={irc_verified} elapsed={elapsed_s:.1f}s ===")


if __name__ == "__main__":
    main()
