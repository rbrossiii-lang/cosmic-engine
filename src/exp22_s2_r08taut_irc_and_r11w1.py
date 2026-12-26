#!/usr/bin/env python3
"""
Rung 4 (exp22) Sprint 2 — [SME-3C] Prebiotic Tar Chemist
========================================================
1. Finish `TS_R08_taut` (`HN=CHOH + H2O -> HCONH2 + H2O`, 9 atoms, q=0, spin=0):
   - Bidirectional damped mw-BFGS IRC with Eckart projection from
     `checkpoints/s4_ts_TS_R08_taut.json` (`N_imag=1`, `nu*=-1562.45 cm^-1`, `maxF=0.0112 eV/A`)
   - Endpoint optimizations to `fmax <= 0.008 eV/A` + exact DF-B3LYP/def2-SVP Hessians (`N_imag==0`)
   - Recompute exact DF-B3LYP/def2-SVP TS Hessian once (for exact H/D KIE & Eyring/Eckart)
   - `def2-TZVP` SPs (`eps=78.4` @ 298.15 K and `eps=60.9` @ 353.15 K), exact IRC closure error,
     native `pyscf_thermo` cross-check, Eyring/qRRHO + Eckart/Wigner kinetics
     (`quantum_core.choose_primary_tunneling`), BSSE basis-jump disclosure (`SVP -> TZVP`),
     `H/D` KIE (`H5+H8`, plus single `H5` and `H8`), and comparison vs `TS_R08_w1`.
2. Advance `TS_R11_strecker_w1` (`CH2O + HCN + H2O -> HOCH2CN + H2O`, 10 atoms, q=0, spin=0):
   - Polish `RHF/3-21G IEF-PCM(eps=78.4)` seed from
     `checkpoints/s4_seed_TS_R11_strecker_w1_hf321g_pcm.json` (`nu*=-992.02 cm^-1`, `dip=7.43 D`)
   - Baker P-RFO + Bofill updates in `DF-B3LYP/def2-SVP IEF-PCM(eps=78.4)` to `maxF <= 0.015 eV/A`
   - Exact DF-B3LYP/def2-SVP analytical Hessian (`N_imag==1`, `nu* < -50 cm^-1`)
   - Save `checkpoints/exp22_s2_ts_TS_R11_strecker_w1.json` with `imag_mode_cart` + `def2-TZVP` SPs
   - Optional IRC stages (`r11w1_plus`, `r11w1_minus`, `r11w1_combine`) if time permits.

Runtime discipline:
  - Strictly 1 CPU core (`OMP/OPENBLAS/MKL=1`, `PYSCF_MAX_MEMORY=3500`)
  - `symmetry=False`, `def2-universal-jkfit`, COM dipoles, pure-JSON checkpoints (zero `.pkl`)
  - Short modular CLI stages safely under 590 s each.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYSCF_MAX_MEMORY"] = "3500"

import numpy as np
from pyscf import lib, scf

lib.num_threads(1)
lib.param.MAX_MEMORY = 3500

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.quantum_core as qc  # noqa: E402
import src.rung3_hill_referee as hr  # noqa: E402
import src.rung4_s4_ts_strecker_and_taut as s4  # noqa: E402
import src.rung4_s4_r11_irc_and_taut_dft as s4b  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
EXPERT_DIR = RESULTS_DIR / "expert_board"

TS_R08_SRC_CKPT = CKPT_DIR / "s4_ts_TS_R08_taut.json"
SEED_R11W1_SRC_CKPT = CKPT_DIR / "s4_seed_TS_R11_strecker_w1_hf321g_pcm.json"
R08W1_REF_JSON = RESULTS_DIR / "sprint4_ts_r08w1_and_f1.json"

TS_R08_HESS_CKPT = CKPT_DIR / "exp22_s2_ts_TS_R08_taut_hess.json"
R08_PLUS_CKPT = CKPT_DIR / "exp22_s2_irc_TS_R08_taut_plus.json"
R08_MINUS_CKPT = CKPT_DIR / "exp22_s2_irc_TS_R08_taut_minus.json"

R11W1_HF_POL_CKPT = CKPT_DIR / "exp22_s2_seed_TS_R11_strecker_w1_hf321g_pcm_polished.json"
R11W1_PRFO_CKPT = CKPT_DIR / "exp22_s2_ts_TS_R11_strecker_w1_prfo.json"
R11W1_TS_CKPT = CKPT_DIR / "exp22_s2_ts_TS_R11_strecker_w1.json"
R11W1_PLUS_CKPT = CKPT_DIR / "exp22_s2_irc_TS_R11_strecker_w1_plus.json"
R11W1_MINUS_CKPT = CKPT_DIR / "exp22_s2_irc_TS_R11_strecker_w1_minus.json"

OUTPUT_JSON = RESULTS_DIR / "exp22_s2_r08taut_irc_and_r11w1.json"
EXPERT_JSON = EXPERT_DIR / "exp22_s2_prebiotic_tar_r08taut_r11w1.json"
LOG_FILE = CKPT_DIR / "exp22_s2_r08taut_irc_and_r11w1.log"

XC = qc.DEFAULT_XC
OPT_BASIS = qc.OPT_BASIS_NEUTRAL          # def2-SVP
SP_BASIS = qc.SP_BASIS_NEUTRAL            # def2-TZVP
DF_AUXBASIS = qc.DF_AUXBASIS              # def2-universal-jkfit
SOLVENT_MODEL = qc.DEFAULT_SOLVENT_MODEL  # IEF-PCM
EPS_298 = qc.EPS_WATER_298K               # 78.4
EPS_353 = qc.water_dielectric_ref(353.15) # 60.9
OPT_GRID_LEVEL = 2
SP_GRID_LEVEL = 3
LEBEDEV_ORDER = 17
CONV_TOL_FINAL = 1e-9

ENDPOINT_FMAX_EV_A = 0.008
TS_FMAX_EV_A = 0.015

R08_DIST_PAIRS = [(0, 2), (0, 4), (4, 5), (5, 6), (6, 8), (2, 8)]
R11W1_DIST_PAIRS = [(0, 4), (0, 1), (1, 8), (8, 7), (7, 6), (6, 4), (4, 5), (5, 6), (1, 6)]

RUN_START = 0.0


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')} | +{(time.time() - RUN_START):.1f}s] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as lf:
            lf.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


def _sync_loggers() -> None:
    s4.RUN_START = RUN_START
    s4.LOG_FILE = LOG_FILE
    s4b.RUN_START = RUN_START
    s4b.LOG_FILE = LOG_FILE


def _hess_to_list(H_2d: np.ndarray) -> List[List[float]]:
    return [[round(float(x), 12) for x in row] for row in np.asarray(H_2d, dtype=float)]


def _update_output_json(section: str, data: Dict[str, Any]) -> None:
    if OUTPUT_JSON.exists():
        out = _load_json(OUTPUT_JSON)
    else:
        out = {
            "schema_version": "exp22_s2_r08taut_irc_and_r11w1_v1",
            "worker": "SME-3C_prebiotic_tar_chemist",
            "run_id": "exp22_rung4_self_copying_loop_marathon",
            "active_rung": 4,
            "sprint": "sprint2",
            "method_opt": f"DF-{XC}/{OPT_BASIS} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL})",
            "method_sp": f"DF-{XC}/{SP_BASIS} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298} & {EPS_353}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL})",
            "symmetry": False,
            "threads": 1,
            "pyscf_max_memory_mb": 3500,
            "zero_pkl_reliance": True,
            "fmax_endpoint_eV_A": ENDPOINT_FMAX_EV_A,
            "fmax_ts_eV_A": TS_FMAX_EV_A,
            "TS_R08_taut": None,
            "TS_R11_strecker_w1": None,
        }
    out[section] = data
    out["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_json(OUTPUT_JSON, out)


def _coords_to_xyz(symbols: Sequence[str], coords_ang: np.ndarray, comment: str = "") -> str:
    arr = np.asarray(coords_ang, dtype=float)
    lines = [str(len(symbols)), comment]
    for sym, xyz in zip(symbols, arr):
        lines.append(f"{sym:2s} {xyz[0]:14.8f} {xyz[1]:14.8f} {xyz[2]:14.8f}")
    return "\n".join(lines)


def _mw_mode_participation(symbols: Sequence[str], mode_mw: np.ndarray) -> Dict[str, float]:
    m = np.asarray(mode_mw, dtype=float).reshape(len(symbols), 3)
    m = m / max(float(np.linalg.norm(m)), 1e-12)
    mw2 = np.sum(m ** 2, axis=1)
    return {f"{symbols[i]}{i}": round(float(mw2[i]), 4) for i in range(len(symbols))}


def _load_v_mw_from_ckpt(ckpt: Dict[str, Any]) -> Tuple[List[str], np.ndarray, np.ndarray, float]:
    symbols = list(ckpt["symbols"])
    ts_coords = np.asarray(ckpt["coords_ang"], dtype=float)
    ts_coords = ts_coords - qc.center_of_mass_ang(symbols, ts_coords)
    masses = hr.get_masses_amu(symbols)
    v_cart = np.asarray(ckpt["imag_mode_cart"], dtype=float).reshape(len(symbols), 3)
    v_mw = (np.sqrt(masses)[:, None] * v_cart).reshape(-1)
    v_mw /= np.linalg.norm(v_mw)
    dot = 1.0
    if ckpt.get("imag_mode_mw") is not None:
        v_ref = np.asarray(ckpt["imag_mode_mw"], dtype=float).reshape(-1)
        v_ref /= np.linalg.norm(v_ref)
        dot = float(np.dot(v_mw, v_ref))
        if dot < 0.0:
            v_mw = -v_mw
            dot = -dot
    v_mw = s4b._project_internal(v_mw, ts_coords, masses)
    v_mw /= np.linalg.norm(v_mw)
    return symbols, ts_coords, v_mw, dot


def _run_exp22_mw_bfgs_irc(
    name: str,
    branch_label: str,
    sign: float,
    ts_ckpt_path: Path,
    out_path: Path,
    dist_pairs: Sequence[Tuple[int, int]],
    delta_s0: float = 0.08,
    maxstep_mw_valley: float = 0.16,
    maxstep_mw_basin: float = 0.35,
    init_hess_diag: float = 0.10,
    max_steps: int = 40,
    opt_budget_s: float = 270.0,
    run_hess_after: bool = True,
    hess_budget_gate_s: float = 340.0,
) -> Dict[str, Any]:
    """Damped mass-weighted BFGS IRC with Eckart projection + live pure-JSON checkpoints."""
    t0 = time.time()
    ckpt = _load_json(ts_ckpt_path)
    symbols, ts_coords, v_mw_unit, mode_dot = _load_v_mw_from_ckpt(ckpt)
    charge = int(ckpt["charge"])
    spin = int(ckpt["spin"])
    ts_energy_ha = float(ckpt["energy_ha"])
    ts_nu0 = float(ckpt["imag_freq_cm1"])
    masses = hr.get_masses_amu(symbols)
    dim = 3 * len(symbols)
    q_ts = s4b._q_from_x(ts_coords, masses)
    k_q = s4b._harmonic_k_q(ts_nu0)
    dE_harm_step0_kcal = -0.5 * k_q * (delta_s0 ** 2) * hr.HA_TO_KCAL_MOL

    partial_path = out_path.with_name(out_path.stem + "_partial.json")

    q_cur = q_ts + sign * delta_s0 * v_mw_unit
    x_cur = s4b._x_from_q(q_cur, masses)
    x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
    q_cur = s4b._q_from_x(x_cur, masses)

    e_cur, g_cur, dm_cur, _ = s4b._energy_grad_dm(symbols, x_cur, charge=charge, spin=spin)
    dE_step0_kcal = (e_cur - ts_energy_ha) * hr.HA_TO_KCAL_MOL
    g_int = s4b._project_internal(s4b._g_mw_from_g(g_cur, masses), x_cur, masses)
    max_f, rms_f = s4._forces_metrics(g_cur)
    grad_proj_sign = float(np.dot(g_int, sign * v_mw_unit))

    B = np.eye(dim, dtype=float) * float(init_hess_diag)
    s_arc = float(delta_s0)

    trace: List[Dict[str, Any]] = [{
        "step": 0,
        "s_bohr_amu12": round(s_arc, 4),
        "energy_ha": round(e_cur, 8),
        "dE_vs_TS_kcal_mol": round(dE_step0_kcal, 4),
        "max_force_eV_A": round(max_f, 5),
        "rms_force_eV_A": round(rms_f, 5),
        "g_mw_norm": round(float(np.linalg.norm(g_int)), 6),
        "cos_with_neg_grad": None,
        "distances_A": s4._key_distances(symbols, x_cur, dist_pairs),
        "coords_ang": [[round(float(z), 6) for z in row] for row in x_cur],
    }]
    _log(
        f"  [{name} mwIRC {branch_label} #0] dot={mode_dot:.5f} ds0={delta_s0:.2f} "
        f"dE_TS={dE_step0_kcal:+.4f} kcal (harm={dE_harm_step0_kcal:+.4f}) "
        f"maxF={max_f:.4f} dist={s4._key_distances(symbols, x_cur, dist_pairs)}"
    )

    converged = max_f <= ENDPOINT_FMAX_EV_A
    stop_reason = "converged_step0" if converged else "max_steps"
    best_e, best_x, best_g, best_f, best_rms = e_cur, x_cur.copy(), g_cur.copy(), max_f, rms_f
    trust_scale = 1.0
    n_reject = 0
    consec_reject = 0

    for step in range(1, max_steps + 1):
        if converged:
            stop_reason = "converged_fmax"
            break
        if (time.time() - t0) >= opt_budget_s:
            stop_reason = "opt_wall_clock_cap"
            break

        evals, evecs = np.linalg.eigh(0.5 * (B + B.T))
        evals = np.maximum(evals, 1e-4)
        p_mw = s4b._project_internal(-(evecs @ ((evecs.T @ g_int) / evals)), x_cur, masses)
        p_norm = float(np.linalg.norm(p_mw))
        if p_norm < 1e-8:
            stop_reason = "tiny_step"
            break

        base_cap = maxstep_mw_valley if s_arc < 2.2 else maxstep_mw_basin
        cap = max(0.02, base_cap * trust_scale)
        if step == 1:
            cap = min(cap, 0.10)
        if p_norm > cap:
            p_mw = p_mw * (cap / p_norm)
            p_norm = cap

        g_norm = float(np.linalg.norm(g_int))
        cos_neg_g = float(np.dot(p_mw / max(p_norm, 1e-12), -g_int / max(g_norm, 1e-12)))
        if cos_neg_g < 0.05:
            B = np.eye(dim, dtype=float) * float(init_hess_diag)
            p_mw = -(g_int / max(g_norm, 1e-12)) * min(0.06, cap)
            p_norm = float(np.linalg.norm(p_mw))
            cos_neg_g = 1.0

        q_cand = q_cur + p_mw
        x_cand = s4b._x_from_q(q_cand, masses)
        x_cand = x_cand - qc.center_of_mass_ang(symbols, x_cand)
        q_cand = s4b._q_from_x(x_cand, masses)

        try:
            e_cand, g_cand, dm_cand, _ = s4b._energy_grad_dm(symbols, x_cand, charge=charge, spin=spin, dm0=dm_cur)
        except RuntimeError:
            trust_scale = max(0.15, trust_scale * 0.5)
            n_reject += 1
            consec_reject += 1
            if consec_reject >= 4:
                stop_reason = "scf_stall"
                break
            continue

        g_cand_int = s4b._project_internal(s4b._g_mw_from_g(g_cand, masses), x_cand, masses)
        B = s4b._bfgs_update_hess(B, q_cand - q_cur, g_cand_int - g_int)

        dE_kcal = (e_cand - e_cur) * hr.HA_TO_KCAL_MOL
        cand_f, cand_rms = s4._forces_metrics(g_cand)

        tol_up_ha = 5e-5 if max_f < 0.03 else 2e-5
        if e_cand > e_cur + tol_up_ha:
            n_reject += 1
            consec_reject += 1
            trust_scale = max(0.15, trust_scale * 0.5)
            _log(
                f"  [{name} mwIRC {branch_label} #{step}] REJECT dE={dE_kcal:+.3f} kcal "
                f"candF={cand_f:.4f} -> trust={trust_scale:.2f} (B updated)"
            )
            if consec_reject >= 5:
                stop_reason = "stalled_noise_floor"
                break
            continue

        consec_reject = 0
        s_arc += float(np.linalg.norm(q_cand - q_cur))
        q_cur, x_cur, e_cur, g_cur, dm_cur = q_cand, x_cand, e_cand, g_cand, dm_cand
        g_int = g_cand_int
        max_f, rms_f = cand_f, cand_rms
        if e_cur <= best_e:
            best_e, best_x, best_g, best_f, best_rms = e_cur, x_cur.copy(), g_cur.copy(), max_f, rms_f
        trust_scale = min(1.0, trust_scale * 1.25)

        trace.append({
            "step": step,
            "s_bohr_amu12": round(s_arc, 4),
            "energy_ha": round(e_cur, 8),
            "dE_vs_TS_kcal_mol": round((e_cur - ts_energy_ha) * hr.HA_TO_KCAL_MOL, 4),
            "step_dE_kcal_mol": round(dE_kcal, 4),
            "max_force_eV_A": round(max_f, 5),
            "rms_force_eV_A": round(rms_f, 5),
            "g_mw_norm": round(float(np.linalg.norm(g_int)), 6),
            "cos_with_neg_grad": round(cos_neg_g, 4),
            "distances_A": s4._key_distances(symbols, x_cur, dist_pairs),
            "coords_ang": [[round(float(z), 6) for z in row] for row in x_cur],
        })
        if step <= 3 or step % 3 == 0 or max_f <= ENDPOINT_FMAX_EV_A:
            _log(
                f"  [{name} mwIRC {branch_label} #{step}] s={s_arc:.2f} E={e_cur:.6f} "
                f"dE_TS={(e_cur-ts_energy_ha)*hr.HA_TO_KCAL_MOL:+.2f} maxF={max_f:.4f} "
                f"cos={cos_neg_g:+.2f} dist={s4._key_distances(symbols, x_cur, dist_pairs)}"
            )
        if step % 3 == 0:
            _save_json(partial_path, {
                "name": name, "branch": branch_label, "step": step,
                "s_arc": round(s_arc, 4), "energy_ha": e_cur, "max_force_eV_A": max_f,
                "trace": trace,
            })
        if max_f <= ENDPOINT_FMAX_EV_A:
            converged = True
            stop_reason = "converged_fmax"
            break

    if best_e < e_cur:
        x_cur, e_cur, g_cur, max_f, rms_f = best_x, best_e, best_g, best_f, best_rms

    trace_compact = [{k: v for k, v in row.items() if k != "coords_ang"} for row in trace]
    # Keep up to 10 sampled frames with coords for compact path archive
    if len(trace) <= 10:
        path_frames = trace
    else:
        idxs = sorted(set(int(round(i)) for i in np.linspace(0, len(trace) - 1, 10)))
        path_frames = [trace[i] for i in idxs]

    payload: Dict[str, Any] = {
        "ts_name": name,
        "branch": branch_label,
        "sign": float(sign),
        "integrator": "mass_weighted_damped_BFGS_IRC_with_EckartProj",
        "delta_s0_bohr_amu12": float(delta_s0),
        "imag_mode_cart_vs_mw_dot": round(mode_dot, 8),
        "step0_dE_vs_TS_kcal_mol": round(dE_step0_kcal, 5),
        "step0_dE_harmonic_pred_kcal_mol": round(dE_harm_step0_kcal, 5),
        "step0_closure_minus_harmonic_kcal_mol": round(dE_step0_kcal - dE_harm_step0_kcal, 5),
        "step0_grad_dot_dir_ha_bohr_amu12": round(grad_proj_sign, 6),
        "stop_reason": stop_reason,
        "n_accepted_steps": len(trace) - 1,
        "n_rejected_steps": int(n_reject),
        "total_arc_bohr_amu12": round(s_arc, 4),
        "fmax_target_eV_A": ENDPOINT_FMAX_EV_A,
        "dE_endpoint_minus_TS_svp_kcal_mol": round((e_cur - ts_energy_ha) * hr.HA_TO_KCAL_MOL, 4),
        "fragments": s4._connected_fragments(symbols, x_cur),
        "bonds": s4._bond_list_str(symbols, x_cur),
        "key_distances_A": s4._key_distances(symbols, x_cur, dist_pairs),
        "stationary": {
            "label": f"exp22_s2_{name}_{branch_label}",
            "symbols": list(symbols),
            "coords_ang": [[round(float(z), 8) for z in row] for row in x_cur],
            "energy_ha": round(float(e_cur), 10),
            "charge": charge,
            "spin": spin,
            "xc": XC,
            "basis": OPT_BASIS,
            "df_auxbasis": DF_AUXBASIS,
            "solvent_model": SOLVENT_MODEL,
            "eps": float(EPS_298),
            "grid_level": int(OPT_GRID_LEVEL),
            "lebedev_order": int(LEBEDEV_ORDER),
            "symmetry": False,
            "converged": bool(max_f <= ENDPOINT_FMAX_EV_A),
            "converged_fmax_0p008": bool(max_f <= ENDPOINT_FMAX_EV_A),
            "hessian_verified": False,
            "n_steps": len(trace) - 1,
            "max_force_eV_A": round(float(max_f), 6),
            "rms_force_eV_A": round(float(rms_f), 6),
            "n_imag": None,
            "freqs_cm1": None,
        },
        "trace": trace_compact,
        "sampled_frames": path_frames,
        "wall_s": round(time.time() - t0, 2),
    }
    _save_json(out_path, payload)
    if partial_path.exists():
        partial_path.unlink(missing_ok=True)
    _log(
        f"  [{name} mwIRC {branch_label}] OPT DONE reason={stop_reason} acc={len(trace)-1} "
        f"rej={n_reject} s_arc={s_arc:.2f} E={e_cur:.6f} maxF={max_f:.4f} dist={payload['key_distances_A']}"
    )

    if run_hess_after and max_f <= ENDPOINT_FMAX_EV_A and (time.time() - t0) < hess_budget_gate_s:
        return stage_endpoint_hess(name, branch_label, ts_ckpt_path, out_path, dist_pairs)
    return payload


def stage_endpoint_finish(
    name: str,
    branch_label: str,
    ts_ckpt_path: Path,
    ep_path: Path,
    dist_pairs: Sequence[Tuple[int, int]],
    budget_s: float = 270.0,
    hess_if_converged: bool = True,
) -> Dict[str, Any]:
    """Continue optimizing an IRC endpoint strictly to fmax <= 0.008 eV/A."""
    t0 = time.time()
    ep = _load_json(ep_path)
    ts_ckpt = _load_json(ts_ckpt_path)
    ts_energy = float(ts_ckpt["energy_ha"])
    symbols = list(ep["stationary"]["symbols"])
    charge = int(ep["stationary"]["charge"])
    spin = int(ep["stationary"]["spin"])
    masses = hr.get_masses_amu(symbols)
    dim = 3 * len(symbols)
    x_cur = np.asarray(ep["stationary"]["coords_ang"], dtype=float)
    x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
    q_cur = s4b._q_from_x(x_cur, masses)

    _log(
        f"=== STAGE finish {name}_{branch_label}: E={ep['stationary']['energy_ha']:.6f} "
        f"maxF={ep['stationary']['max_force_eV_A']:.4f} -> fmax={ENDPOINT_FMAX_EV_A} ==="
    )
    e_cur, g_cur, dm_cur, _ = s4b._energy_grad_dm(symbols, x_cur, charge=charge, spin=spin)
    g_int = s4b._project_internal(s4b._g_mw_from_g(g_cur, masses), x_cur, masses)
    max_f, rms_f = s4._forces_metrics(g_cur)
    B = np.eye(dim, dtype=float) * 0.25
    trust_scale = 1.0
    n_acc = 0
    n_rej = 0
    consec_rej = 0
    stop_reason = "max_steps"

    def _flush(reason: str) -> None:
        ep["stop_reason"] = f"fin_{reason}"
        ep["finish_opt_steps"] = int(ep.get("finish_opt_steps", 0)) + n_acc
        ep["dE_endpoint_minus_TS_svp_kcal_mol"] = round((e_cur - ts_energy) * hr.HA_TO_KCAL_MOL, 4)
        ep["fragments"] = s4._connected_fragments(symbols, x_cur)
        ep["bonds"] = s4._bond_list_str(symbols, x_cur)
        ep["key_distances_A"] = s4._key_distances(symbols, x_cur, dist_pairs)
        ep["stationary"]["coords_ang"] = [[round(float(z), 8) for z in row] for row in x_cur]
        ep["stationary"]["energy_ha"] = round(float(e_cur), 10)
        ep["stationary"]["max_force_eV_A"] = round(float(max_f), 6)
        ep["stationary"]["rms_force_eV_A"] = round(float(rms_f), 6)
        ep["stationary"]["converged"] = bool(max_f <= ENDPOINT_FMAX_EV_A)
        ep["stationary"]["converged_fmax_0p008"] = bool(max_f <= ENDPOINT_FMAX_EV_A)
        ep["stationary"]["hessian_verified"] = False
        ep["wall_s"] = round(float(ep.get("wall_s", 0.0)) + (time.time() - t0), 2)
        _save_json(ep_path, ep)

    for step in range(1, 40):
        if max_f <= ENDPOINT_FMAX_EV_A:
            stop_reason = "converged_fmax"
            break
        if (time.time() - t0) >= budget_s:
            stop_reason = "wall_clock_cap"
            break
        evals, evecs = np.linalg.eigh(0.5 * (B + B.T))
        evals = np.maximum(evals, 1e-4)
        p_mw = s4b._project_internal(-(evecs @ ((evecs.T @ g_int) / evals)), x_cur, masses)
        pn = float(np.linalg.norm(p_mw))
        cap = max(0.03, 0.25 * trust_scale)
        if pn > cap:
            p_mw = p_mw * (cap / pn)
            pn = cap
        gn = float(np.linalg.norm(g_int))
        if float(np.dot(p_mw / max(pn, 1e-12), -g_int / max(gn, 1e-12))) < 0.05:
            B = np.eye(dim, dtype=float) * 0.25
            p_mw = -(g_int / max(gn, 1e-12)) * min(0.06, cap)
        q_c = q_cur + p_mw
        x_c = s4b._x_from_q(q_c, masses)
        x_c = x_c - qc.center_of_mass_ang(symbols, x_c)
        q_c = s4b._q_from_x(x_c, masses)
        e_c, g_c, dm_c, _ = s4b._energy_grad_dm(symbols, x_c, charge=charge, spin=spin, dm0=dm_cur)
        g_c_int = s4b._project_internal(s4b._g_mw_from_g(g_c, masses), x_c, masses)
        B = s4b._bfgs_update_hess(B, q_c - q_cur, g_c_int - g_int)
        tol_up = 5e-5 if max_f < 0.03 else 2e-5
        cf, crms = s4._forces_metrics(g_c)
        if e_c > e_cur + tol_up:
            n_rej += 1
            consec_rej += 1
            trust_scale = max(0.10, trust_scale * 0.5)
            _log(
                f"  [{name} fin {branch_label} #{step}] REJ dE={(e_c-e_cur)*hr.HA_TO_KCAL_MOL:+.3f} "
                f"candF={cf:.4f} trust={trust_scale:.2f}"
            )
            if consec_rej >= 5:
                stop_reason = "stalled_noise_floor"
                break
            continue
        consec_rej = 0
        n_acc += 1
        dE = (e_c - e_cur) * hr.HA_TO_KCAL_MOL
        q_cur, x_cur, e_cur, g_cur, dm_cur, g_int, max_f, rms_f = q_c, x_c, e_c, g_c, dm_c, g_c_int, cf, crms
        trust_scale = min(1.0, trust_scale * 1.25)
        if n_acc <= 3 or n_acc % 3 == 0 or max_f <= ENDPOINT_FMAX_EV_A:
            _log(
                f"  [{name} fin {branch_label} #{step}] E={e_cur:.6f} (dE={dE:+.3f}) "
                f"maxF={max_f:.4f} dist={s4._key_distances(symbols, x_cur, dist_pairs)}"
            )
            _flush("in_progress")

    _flush(stop_reason)
    _log(
        f"  [{name} fin {branch_label}] DONE reason={stop_reason} acc={n_acc} rej={n_rej} "
        f"E={e_cur:.6f} maxF={max_f:.4f} dist={ep['key_distances_A']}"
    )
    if hess_if_converged and max_f <= ENDPOINT_FMAX_EV_A and (time.time() - t0) < 340.0:
        return stage_endpoint_hess(name, branch_label, ts_ckpt_path, ep_path, dist_pairs)
    return ep


def stage_endpoint_hess(
    name: str,
    branch_label: str,
    ts_ckpt_path: Path,
    ep_path: Path,
    dist_pairs: Sequence[Tuple[int, int]],
) -> Dict[str, Any]:
    """Compute exact analytical DF-B3LYP/def2-SVP Hessian (stored in pure JSON) + TZVP SPs."""
    t0 = time.time()
    ep = _load_json(ep_path)
    ts_ckpt = _load_json(ts_ckpt_path)
    ts_energy = float(ts_ckpt["energy_ha"])
    symbols = list(ep["stationary"]["symbols"])
    charge = int(ep["stationary"]["charge"])
    spin = int(ep["stationary"]["spin"])
    x_cur = np.asarray(ep["stationary"]["coords_ang"], dtype=float)
    x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
    masses = hr.get_masses_amu(symbols)

    _log(
        f"=== STAGE hess {name}_{branch_label}: E_prev={ep['stationary']['energy_ha']:.6f} "
        f"maxF_prev={ep['stationary']['max_force_eV_A']:.4f} ==="
    )
    with s4b.pcm_env():
        e_h, g_h, hess, mf_h = hr.compute_analytical_hessian(
            symbols, x_cur, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
        )
    H_2d = qc.hess_4d_to_2d(hess)
    ha = hr.harmonic_analysis(symbols, x_cur, H_2d, masses_amu=masses)
    max_f_h, rms_f_h = s4._forces_metrics(g_h)
    dip_mag, dip_vec = qc.com_dipole_debye(mf_h, symbols, x_cur)

    opt_rec = {
        "label": f"exp22_s2_{name}_{branch_label}",
        "symbols": list(symbols),
        "coords_ang": x_cur,
        "energy_ha": float(e_h),
        "charge": charge,
        "spin": spin,
        "xc": XC,
        "basis": OPT_BASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL),
        "lebedev_order": int(LEBEDEV_ORDER),
        "converged": bool(max_f_h <= ENDPOINT_FMAX_EV_A),
        "converged_fmax_0p008": bool(max_f_h <= ENDPOINT_FMAX_EV_A),
        "n_steps": int(ep.get("n_accepted_steps", 0)),
        "max_force_eV_A": max_f_h,
        "rms_force_eV_A": rms_f_h,
        "dipole_debye": dip_mag,
        "dipole_com_debye": dip_mag,
        "dipole_com_vec_debye": dip_vec,
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": ha["freqs_cm1"],
        "n_imag": int(ha["n_imag"]),
        "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "wall_s": round(time.time() - t0, 2),
    }

    sp_78 = s4b._sp_calc(symbols, x_cur, SP_BASIS, charge, spin, eps=EPS_298)
    sp_60 = s4b._sp_calc(symbols, x_cur, SP_BASIS, charge, spin, eps=EPS_353)
    tx_298 = s4._native_thermo_crosscheck(opt_rec, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_353 = s4._native_thermo_crosscheck(opt_rec, T_K=353.15, P_atm=1.0, rot_sym=1)

    st_ser = s4._serialize_stationary(opt_rec, include_imag_mode=False)
    st_ser["hessian_verified"] = True
    st_ser["converged_fmax_0p008"] = bool(max_f_h <= ENDPOINT_FMAX_EV_A)
    st_ser["hessian_ha_bohr2"] = _hess_to_list(H_2d)

    ep["dE_endpoint_minus_TS_svp_kcal_mol"] = round((e_h - ts_energy) * hr.HA_TO_KCAL_MOL, 4)
    ep["fragments"] = s4._connected_fragments(symbols, x_cur)
    ep["bonds"] = s4._bond_list_str(symbols, x_cur)
    ep["key_distances_A"] = s4._key_distances(symbols, x_cur, dist_pairs)
    ep["sp_tzvp_78"] = sp_78
    ep["sp_tzvp_60"] = sp_60
    ep["native_thermo_crosscheck_298K"] = tx_298
    ep["native_thermo_crosscheck_353K"] = tx_353
    ep["stationary"] = st_ser
    ep["wall_s"] = round(float(ep.get("wall_s", 0.0)) + (time.time() - t0), 2)
    _save_json(ep_path, ep)
    _log(
        f"  [{name} HESS {branch_label}] SAVED E_svp={e_h:.6f} E_tzvp78={sp_78['energy_ha']:.6f} "
        f"E_tzvp60={sp_60['energy_ha']:.6f} N_imag={opt_rec['n_imag']} f0={opt_rec['freqs_cm1'][0]:.1f} "
        f"maxF={max_f_h:.4f} dip_COM={dip_mag:.3f}D frags={ep['fragments']} ({time.time()-t0:.1f}s)"
    )
    return ep


def stage_r08_ts_hess() -> None:
    """Compute exact analytical DF-B3LYP/def2-SVP Hessian of s4_ts_TS_R08_taut.json (for exact KIE & thermo)."""
    t0 = time.time()
    src = _load_json(TS_R08_SRC_CKPT)
    symbols = list(src["symbols"])
    charge = int(src["charge"])
    spin = int(src["spin"])
    coords = np.asarray(src["coords_ang"], dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    masses = hr.get_masses_amu(symbols)

    _log("=== STAGE r08_ts_hess: exact DF-B3LYP/def2-SVP Hessian for TS_R08_taut (N=9) ===")
    with s4b.pcm_env():
        e_ha, grad, hess, mf_h = hr.compute_analytical_hessian(
            symbols, coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
        )
    H_2d = qc.hess_4d_to_2d(hess)
    ha = hr.harmonic_analysis(symbols, coords, H_2d, masses_amu=masses)
    max_f, rms_f = s4._forces_metrics(grad)
    dip_mag, dip_vec = qc.com_dipole_debye(mf_h, symbols, coords)

    ts_rec = {
        "label": "exp22_s2_TS_R08_taut_hess",
        "symbols": symbols,
        "coords_ang": coords,
        "energy_ha": float(e_ha),
        "charge": charge,
        "spin": spin,
        "xc": XC,
        "basis": OPT_BASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL),
        "lebedev_order": int(LEBEDEV_ORDER),
        "converged": bool(max_f <= TS_FMAX_EV_A),
        "n_steps": int(src.get("n_steps", 0)),
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_debye": dip_mag,
        "dipole_com_debye": dip_mag,
        "dipole_com_vec_debye": dip_vec,
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": ha["freqs_cm1"],
        "n_imag": int(ha["n_imag"]),
        "imag_mode_mw": ha["modes_mw"][:, 0],
        "imag_mode_cart": ha["modes_cart"][:, 0],
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "wall_s": round(time.time() - t0, 2),
    }

    tx_298 = s4._native_thermo_crosscheck(ts_rec, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_353 = s4._native_thermo_crosscheck(ts_rec, T_K=353.15, P_atm=1.0, rot_sym=1)

    v_src = np.asarray(src["imag_mode_cart"], dtype=float).reshape(-1)
    v_src /= np.linalg.norm(v_src)
    v_new = np.asarray(ha["modes_cart"][:, 0], dtype=float).reshape(-1)
    v_new /= np.linalg.norm(v_new)
    mode_dot = abs(float(np.dot(v_src, v_new)))

    out = s4._serialize_stationary(ts_rec, include_imag_mode=True)
    out["source_checkpoint"] = str(TS_R08_SRC_CKPT.relative_to(REPO_ROOT))
    out["dE_vs_src_ha"] = round(float(e_ha - float(src["energy_ha"])), 10)
    out["mode_overlap_vs_src"] = round(mode_dot, 8)
    out["key_distances_A"] = s4._key_distances(symbols, coords, R08_DIST_PAIRS)
    out["imag_mode_participation_mw2"] = _mw_mode_participation(symbols, ha["modes_mw"][:, 0])
    out["native_thermo_crosscheck_298K"] = tx_298
    out["native_thermo_crosscheck_353K"] = tx_353
    out["sp_tzvp_78"] = src["sp_tzvp_78"]
    out["sp_tzvp_60"] = src["sp_tzvp_60"]
    out["hessian_ha_bohr2"] = _hess_to_list(H_2d)
    out["ts_verified"] = bool(max_f <= TS_FMAX_EV_A and ha["n_imag"] == 1 and float(ha["freqs_cm1"][0]) <= -50.0)
    _save_json(TS_R08_HESS_CKPT, out)
    _log(
        f"[r08_ts_hess] SAVED verified={out['ts_verified']} E={e_ha:.6f} (dE_src={out['dE_vs_src_ha']:+.2e}) "
        f"N_imag={ha['n_imag']} nu*={ha['freqs_cm1'][0]:.2f} maxF={max_f:.4f} dot_src={mode_dot:.6f} ({time.time()-t0:.1f}s)"
    )


def _diagnose_r08_identity(ep: Dict[str, Any]) -> str:
    d = ep["key_distances_A"]
    if d["O4_H5_A"] < 1.20 and d["N2_H8_A"] > 1.50 and d["O6_H8_A"] < 1.20:
        return "HN=CHOH...H2O (imidic acid complex)"
    if d["N2_H8_A"] < 1.20 and d["O4_H5_A"] > 1.50 and d["H5_O6_A"] < 1.20:
        return "HCONH2...H2O (formamide complex)"
    return (
        f"other (C-N={d['C0_N2_A']:.2f}, C-O={d['C0_O4_A']:.2f}, "
        f"O4-H5={d['O4_H5_A']:.2f}, N2-H8={d['N2_H8_A']:.2f})"
    )


def _res_dict_from_ckpt(st: Dict[str, Any]) -> Dict[str, Any]:
    symbols = list(st["symbols"])
    coords = np.asarray(st["coords_ang"], dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    H_2d = np.asarray(st["hessian_ha_bohr2"], dtype=float)
    masses = hr.get_masses_amu(symbols)
    ha = hr.harmonic_analysis(symbols, coords, H_2d, masses_amu=masses)
    return {
        "label": st["label"],
        "symbols": symbols,
        "coords_ang": coords,
        "energy_ha": float(st["energy_ha"]),
        "charge": int(st["charge"]),
        "spin": int(st["spin"]),
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": ha["freqs_cm1"],
        "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "is_linear": bool(ha["is_linear"]),
        "n_imag": int(ha["n_imag"]),
        "dipole_com_debye": float(st.get("dipole_com_debye", st.get("dipole_debye", 0.0))),
    }


def _build_full_kinetics_block(
    r_res: Dict[str, Any],
    t_res: Dict[str, Any],
    p_res: Dict[str, Any],
    e_override: Optional[Dict[str, float]],
    temps: Sequence[float],
    deuterated_indices: Sequence[int],
    single_h_indices: Sequence[int],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    kin = hr.compute_eyring_tunneling_kinetics(
        r_res, t_res, p_res,
        T_list_K=temps,
        reactant_sigma=1, ts_sigma=1, product_sigma=1,
        deuterated_indices=deuterated_indices,
        energy_override_ha=e_override,
    )
    kin = _enrich_kinetics_qc_unimol(kin, t_res)
    single_kies: Dict[str, Any] = {}
    for h_idx in single_h_indices:
        k_s = hr.compute_eyring_tunneling_kinetics(
            r_res, t_res, p_res,
            T_list_K=temps,
            reactant_sigma=1, ts_sigma=1, product_sigma=1,
            deuterated_indices=[h_idx],
            energy_override_ha=e_override,
        )
        single_kies[f"H_idx_{h_idx}"] = {
            tkey: entry.get("KIE_H_to_D") for tkey, entry in k_s["by_temperature"].items()
        }
    return kin, single_kies


def _enrich_kinetics_qc_unimol(kin: Dict[str, Any], ts_res: Dict[str, Any]) -> Dict[str, Any]:
    nu_imag = float(ts_res["freqs_cm1"][0])
    for _tkey, entry in kin["by_temperature"].items():
        T = float(entry["T_K"])
        k_w = float(entry["k_wigner_s_inv"])
        t_half_w = math.log(2.0) / k_w if k_w > 0 else float("inf")
        primary_name, kappa_use, eckart_bd, eckart_note = qc.choose_primary_tunneling(
            nu_imag, float(entry["kappa_wigner"]), float(entry["kappa_eckart"])
        )
        pref = (hr.KB_J_K * T) / hr.H_J_S
        dG_q = float(entry["dG_dag_fwd_qrrho_kcal_mol"])
        k_tst_q = pref * math.exp(-dG_q / (hr.R_KCAL_MOL_K * T))
        k_prim_q = kappa_use * k_tst_q
        t_half_prim_q = math.log(2.0) / k_prim_q if k_prim_q > 0 else float("inf")

        dG_rev = float(entry["dG_dag_rev_rrho_kcal_mol"])
        dG_rev_q = float(entry["dG_dag_rev_qrrho_kcal_mol"])
        k_rev_prim = kappa_use * pref * math.exp(-dG_rev / (hr.R_KCAL_MOL_K * T))
        k_rev_prim_q = kappa_use * pref * math.exp(-dG_rev_q / (hr.R_KCAL_MOL_K * T))
        t_half_rev_prim = math.log(2.0) / k_rev_prim if k_rev_prim > 0 else float("inf")
        t_half_rev_prim_q = math.log(2.0) / k_rev_prim_q if k_rev_prim_q > 0 else float("inf")

        entry["half_life_Wigner_s"] = t_half_w
        entry["half_life_Wigner_human"] = hr.format_clock_time(t_half_w)
        entry["eckart_parabolic_breakdown_flag"] = bool(eckart_bd)
        entry["eckart_breakdown_note"] = eckart_note
        entry["primary_tunneling_method"] = primary_name
        entry["primary_kappa"] = round(kappa_use, 4)
        entry["primary_k_fwd_rrho_s_inv"] = k_w if eckart_bd else float(entry["k_eckart_s_inv"])
        entry["primary_half_life_fwd_rrho_s"] = t_half_w if eckart_bd else float(entry["half_life_eckart_s"])
        entry["primary_half_life_fwd_rrho_human"] = entry["half_life_Wigner_human"] if eckart_bd else entry["half_life_eckart_human"]
        entry["primary_k_fwd_qrrho_s_inv"] = k_prim_q
        entry["primary_half_life_fwd_qrrho_s"] = t_half_prim_q
        entry["primary_half_life_fwd_qrrho_human"] = hr.format_clock_time(t_half_prim_q)
        entry["primary_k_rev_rrho_s_inv"] = k_rev_prim
        entry["primary_half_life_rev_rrho_human"] = hr.format_clock_time(t_half_rev_prim)
        entry["primary_k_rev_qrrho_s_inv"] = k_rev_prim_q
        entry["primary_half_life_rev_qrrho_human"] = hr.format_clock_time(t_half_rev_prim_q)
        entry["pKw_used"] = qc.water_pkw(T)
        entry["water_dielectric_ref_T"] = round(qc.water_dielectric_ref(T), 2)
    return kin


def stage_r08_combine() -> None:
    _log("=== STAGE r08_combine: assembling full verified TS_R08_taut kinetics & TS_R08_w1 comparison ===")
    ts_ckpt = _load_json(TS_R08_HESS_CKPT)
    ep_plus = _load_json(R08_PLUS_CKPT)
    ep_minus = _load_json(R08_MINUS_CKPT)

    symbols = list(ts_ckpt["symbols"])
    id_p = _diagnose_r08_identity(ep_plus)
    id_m = _diagnose_r08_identity(ep_minus)

    # Orient RC = HN=CHOH...H2O (imidic acid) and PC = HCONH2...H2O (formamide)
    if "imidic" in id_p.lower() and "formamide" in id_m.lower():
        rc_ep, pc_ep, rc_id, pc_id, swapped = ep_plus, ep_minus, id_p, id_m, False
    elif "imidic" in id_m.lower() and "formamide" in id_p.lower():
        rc_ep, pc_ep, rc_id, pc_id, swapped = ep_minus, ep_plus, id_m, id_p, True
    else:
        rc_ep, pc_ep, rc_id, pc_id, swapped = ep_plus, ep_minus, id_p, id_m, False

    rc_res = _res_dict_from_ckpt(rc_ep["stationary"])
    ts_res = _res_dict_from_ckpt(ts_ckpt)
    pc_res = _res_dict_from_ckpt(pc_ep["stationary"])

    sig_rc = hr.covalent_bond_signature(symbols, rc_res["coords_ang"])
    sig_pc = hr.covalent_bond_signature(symbols, pc_res["coords_ang"])
    rmsd = hr.sorted_element_distance_rmsd(symbols, rc_res["coords_ang"], pc_res["coords_ang"])
    both_min = (rc_res["n_imag"] == 0) and (pc_res["n_imag"] == 0)
    distinct = (sig_rc != sig_pc) or (rmsd > 0.20)
    bond_change = sig_rc != sig_pc
    ident_ok = ("imidic" in rc_id.lower()) and ("formamide" in pc_id.lower())
    irc_verified = bool(both_min and distinct and ident_ok)

    # Compute exact kinetics on SVP (eps=78.4), TZVP (eps=78.4), TZVP (eps=60.9 @ 353.15 K), and TZVP (eps=78.4 @ 353.15 K sensitivity)
    e_svp = {"reactant": rc_res["energy_ha"], "ts": ts_res["energy_ha"], "product": pc_res["energy_ha"]}
    e_tz78 = {
        "reactant": float(rc_ep["sp_tzvp_78"]["energy_ha"]),
        "ts": float(ts_ckpt["sp_tzvp_78"]["energy_ha"]),
        "product": float(pc_ep["sp_tzvp_78"]["energy_ha"]),
    }
    e_tz60 = {
        "reactant": float(rc_ep["sp_tzvp_60"]["energy_ha"]),
        "ts": float(ts_ckpt["sp_tzvp_60"]["energy_ha"]),
        "product": float(pc_ep["sp_tzvp_60"]["energy_ha"]),
    }

    kin_svp, _ = _build_full_kinetics_block(rc_res, ts_res, pc_res, e_svp, (298.15, 353.15), [5, 8], [5, 8])
    kin_tz78, single_kies_tz78 = _build_full_kinetics_block(rc_res, ts_res, pc_res, e_tz78, (298.15, 353.15), [5, 8], [5, 8])
    kin_tz60_353, single_kies_tz60_353 = _build_full_kinetics_block(rc_res, ts_res, pc_res, e_tz60, (353.15,), [5, 8], [5, 8])

    dE_fwd_svp = (e_svp["ts"] - e_svp["reactant"]) * hr.HA_TO_KCAL_MOL
    dE_fwd_tz78 = (e_tz78["ts"] - e_tz78["reactant"]) * hr.HA_TO_KCAL_MOL
    dE_rev_svp = (e_svp["ts"] - e_svp["product"]) * hr.HA_TO_KCAL_MOL
    dE_rev_tz78 = (e_tz78["ts"] - e_tz78["product"]) * hr.HA_TO_KCAL_MOL
    dE_rxn_svp = (e_svp["product"] - e_svp["reactant"]) * hr.HA_TO_KCAL_MOL
    dE_rxn_tz78 = (e_tz78["product"] - e_tz78["reactant"]) * hr.HA_TO_KCAL_MOL

    bsse_audit = {
        "note": "Complex-referenced basis-set jump def2-SVP -> def2-TZVP (proxy for intramolecular/H-bond BSSE; separated HN=CHOH & HCONH2 monomers not re-optimized in this sprint).",
        "dE_el_fwd_complex_svp_kcal_mol": round(dE_fwd_svp, 4),
        "dE_el_fwd_complex_tzvp_kcal_mol": round(dE_fwd_tz78, 4),
        "bsse_jump_fwd_complex_tzvp_minus_svp_kcal_mol": round(dE_fwd_tz78 - dE_fwd_svp, 4),
        "dE_el_rev_complex_svp_kcal_mol": round(dE_rev_svp, 4),
        "dE_el_rev_complex_tzvp_kcal_mol": round(dE_rev_tz78, 4),
        "bsse_jump_rev_complex_tzvp_minus_svp_kcal_mol": round(dE_rev_tz78 - dE_rev_svp, 4),
        "dE_el_rxn_complex_svp_kcal_mol": round(dE_rxn_svp, 4),
        "dE_el_rxn_complex_tzvp_kcal_mol": round(dE_rxn_tz78, 4),
        "bsse_jump_rxn_complex_tzvp_minus_svp_kcal_mol": round(dE_rxn_tz78 - dE_rxn_svp, 4),
    }

    t298_tz78 = kin_tz78["by_temperature"]["298.15K"]
    t353_tz78 = kin_tz78["by_temperature"]["353.15K"]
    t353_tz60 = kin_tz60_353["by_temperature"]["353.15K"]

    diel_sens = {
        "T_K": 353.15,
        "dE_fwd_eps78p4_kcal_mol": round(float(t353_tz78["dE_el_fwd_kcal_mol"]), 4),
        "dE_fwd_eps60p9_kcal_mol": round(float(t353_tz60["dE_el_fwd_kcal_mol"]), 4),
        "ddE_fwd_60p9_minus_78p4_kcal_mol": round(float(t353_tz60["dE_el_fwd_kcal_mol"] - t353_tz78["dE_el_fwd_kcal_mol"]), 4),
        "dG_fwd_rrho_eps78p4_kcal_mol": round(float(t353_tz78["dG_dag_fwd_rrho_kcal_mol"]), 4),
        "dG_fwd_rrho_eps60p9_kcal_mol": round(float(t353_tz60["dG_dag_fwd_rrho_kcal_mol"]), 4),
        "dG_rxn_rrho_eps78p4_kcal_mol": round(float(t353_tz78["dG_rxn_rrho_kcal_mol"]), 4),
        "dG_rxn_rrho_eps60p9_kcal_mol": round(float(t353_tz60["dG_rxn_rrho_kcal_mol"]), 4),
    }

    # Exact comparison vs TS_R08_w1 (HCN + 2 H2O -> HN=CHOH + H2O)
    vs_r08w1: Dict[str, Any] = {"available": False}
    if R08W1_REF_JSON.exists():
        w1 = _load_json(R08W1_REF_JSON).get("TS_R08_w1", {})
        if w1:
            e_w1_ts_78 = float(w1["sp_tzvp_eps78p4"]["ts"]["energy_ha"])
            e_w1_pc_78 = float(w1["sp_tzvp_eps78p4"]["product"]["energy_ha"])
            w1_298 = w1["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
            w1_353 = w1["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
            k_taut_298 = float(t298_tz78["primary_k_fwd_rrho_s_inv"])
            k_hyd_298 = float(w1_298["k_eckart_s_inv"])
            k_taut_353 = float(t353_tz60["primary_k_fwd_rrho_s_inv"])
            k_hyd_353 = float(w1_353["k_eckart_s_inv"])
            dE_ts_diff = (e_tz78["ts"] - e_w1_ts_78) * hr.HA_TO_KCAL_MOL
            dE_rc_vs_w1pc = (e_tz78["reactant"] - e_w1_pc_78) * hr.HA_TO_KCAL_MOL
            # Also direct PES barrier relative to PC_R08_w1 (same stoichiometry C1H5N1O2!)
            dE_ts_vs_w1pc = (e_tz78["ts"] - e_w1_pc_78) * hr.HA_TO_KCAL_MOL
            vs_r08w1 = {
                "available": True,
                "source_file": str(R08W1_REF_JSON.relative_to(REPO_ROOT)),
                "stoichiometry_identical": "C1H5N1O2 (both 9 atoms, q=0, spin=0)",
                "TS_R08_w1_E_tzvp78_ha": round(e_w1_ts_78, 8),
                "PC_R08_w1_HNCHOH_H2O_E_tzvp78_ha": round(e_w1_pc_78, 8),
                "TS_R08_taut_E_tzvp78_ha": round(e_tz78["ts"], 8),
                "RC_R08_taut_HNCHOH_H2O_E_tzvp78_ha": round(e_tz78["reactant"], 8),
                "TS_R08_taut_minus_TS_R08_w1_kcal_mol": round(dE_ts_diff, 4),
                "RC_R08_taut_minus_PC_R08_w1_conformer_diff_kcal_mol": round(dE_rc_vs_w1pc, 4),
                "TS_R08_taut_minus_PC_R08_w1_kcal_mol": round(dE_ts_vs_w1pc, 4),
                "TS_R08_w1_298K": {
                    "dE_fwd_tzvp_kcal_mol": w1_298["dE_el_fwd_kcal_mol"],
                    "dG_dag_fwd_rrho_kcal_mol": w1_298["dG_dag_fwd_rrho_kcal_mol"],
                    "dG_dag_fwd_qrrho_kcal_mol": w1_298["dG_dag_fwd_qrrho_kcal_mol"],
                    "k_eckart_s_inv": k_hyd_298,
                    "t_half_eckart_human": w1_298["half_life_eckart_human"],
                },
                "TS_R08_taut_298K": {
                    "dE_fwd_tzvp_kcal_mol": t298_tz78["dE_el_fwd_kcal_mol"],
                    "dG_dag_fwd_rrho_kcal_mol": t298_tz78["dG_dag_fwd_rrho_kcal_mol"],
                    "dG_dag_fwd_qrrho_kcal_mol": t298_tz78["dG_dag_fwd_qrrho_kcal_mol"],
                    "primary_tunneling": t298_tz78["primary_tunneling_method"],
                    "primary_k_fwd_rrho_s_inv": k_taut_298,
                    "primary_t_half_fwd_rrho_human": t298_tz78["primary_half_life_fwd_rrho_human"],
                },
                "TS_R08_w1_353K_eps60p9": {
                    "dG_dag_fwd_rrho_kcal_mol": w1_353["dG_dag_fwd_rrho_kcal_mol"],
                    "k_eckart_s_inv": k_hyd_353,
                    "t_half_eckart_human": w1_353["half_life_eckart_human"],
                },
                "TS_R08_taut_353K_eps60p9": {
                    "dG_dag_fwd_rrho_kcal_mol": t353_tz60["dG_dag_fwd_rrho_kcal_mol"],
                    "primary_k_fwd_rrho_s_inv": k_taut_353,
                    "primary_t_half_fwd_rrho_human": t353_tz60["primary_half_life_fwd_rrho_human"],
                },
                "rate_ratio_taut_over_hydration_298K": round(k_taut_298 / max(k_hyd_298, 1e-300), 3),
                "log10_rate_ratio_298K": round(math.log10(max(k_taut_298, 1e-300) / max(k_hyd_298, 1e-300)), 3),
                "rate_ratio_taut_over_hydration_353K_eps60p9": round(k_taut_353 / max(k_hyd_353, 1e-300), 3),
                "log10_rate_ratio_353K_eps60p9": round(math.log10(max(k_taut_353, 1e-300) / max(k_hyd_353, 1e-300)), 3),
                "rate_determining_step_verdict": (
                    "HCN hydration (TS_R08_w1) is overwhelmingly rate-determining; water-assisted "
                    "imidic-acid -> formamide tautomerization (TS_R08_taut) is effectively instantaneous "
                    "relative to HCN hydration (Curtin-Hammett / fast downstream sink to HCONH2)."
                    if k_taut_298 > 1e6 * k_hyd_298
                    else "Comparable timescales — evaluate coupled kinetic network."
                ),
            }

    def _strip_hess(st: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in st.items() if k != "hessian_ha_bohr2"}

    block = {
        "id": "TS_R08_taut",
        "equation": "HN=CHOH + H2O -> HCONH2 + H2O (6-ring water-assisted proton relay)",
        "category": "on_pathway_hydration_tautomerization",
        "source_ts_checkpoint": str(TS_R08_SRC_CKPT.relative_to(REPO_ROOT)),
        "ts_hess_checkpoint": str(TS_R08_HESS_CKPT.relative_to(REPO_ROOT)),
        "rc_checkpoint": str((R08_MINUS_CKPT if swapped else R08_PLUS_CKPT).relative_to(REPO_ROOT)),
        "pc_checkpoint": str((R08_PLUS_CKPT if swapped else R08_MINUS_CKPT).relative_to(REPO_ROOT)),
        "ts_verified": bool(ts_ckpt["ts_verified"]),
        "irc_verified": irc_verified,
        "both_endpoints_minima": bool(both_min),
        "endpoints_distinct": bool(distinct),
        "endpoint_identity_ok": bool(ident_ok),
        "orientation_swapped": bool(swapped),
        "rc_identity": rc_id,
        "pc_identity": pc_id,
        "bond_change_observed": bool(bond_change),
        "sorted_elem_dist_rmsd_A": round(float(rmsd), 4),
        "reactant_fragments": rc_ep["fragments"],
        "product_fragments": pc_ep["fragments"],
        "reactant_bonds": rc_ep["bonds"],
        "product_bonds": pc_ep["bonds"],
        "atom_charge_spin_balance": qc.verify_reaction_spin_balance([0, 0], 0, [0, 0]),
        "irc_closure_err_298K_eps78p4_kcal_mol": t298_tz78["thermodynamic_closure_err_kcal_mol"],
        "irc_closure_err_353K_eps78p4_kcal_mol": t353_tz78["thermodynamic_closure_err_kcal_mol"],
        "irc_closure_err_353K_eps60p9_kcal_mol": t353_tz60["thermodynamic_closure_err_kcal_mol"],
        "irc_closure_ok_le_0p001": bool(
            max(
                t298_tz78["thermodynamic_closure_err_kcal_mol"],
                t353_tz78["thermodynamic_closure_err_kcal_mol"],
                t353_tz60["thermodynamic_closure_err_kcal_mol"],
            ) <= 0.001
        ),
        "step0_closure": {
            "rc_branch_step0_dE_kcal_mol": rc_ep["step0_dE_vs_TS_kcal_mol"],
            "rc_branch_harm_pred_kcal_mol": rc_ep["step0_dE_harmonic_pred_kcal_mol"],
            "rc_branch_diff_kcal_mol": rc_ep["step0_closure_minus_harmonic_kcal_mol"],
            "pc_branch_step0_dE_kcal_mol": pc_ep["step0_dE_vs_TS_kcal_mol"],
            "pc_branch_harm_pred_kcal_mol": pc_ep["step0_dE_harmonic_pred_kcal_mol"],
            "pc_branch_diff_kcal_mol": pc_ep["step0_closure_minus_harmonic_kcal_mol"],
            "rc_branch_stop_reason": rc_ep["stop_reason"],
            "pc_branch_stop_reason": pc_ep["stop_reason"],
            "rc_branch_arc_bohr_amu12": rc_ep["total_arc_bohr_amu12"],
            "pc_branch_arc_bohr_amu12": pc_ep["total_arc_bohr_amu12"],
        },
        "key_distances_A": {
            "reactant": rc_ep["key_distances_A"],
            "ts": ts_ckpt["key_distances_A"],
            "product": pc_ep["key_distances_A"],
        },
        "imag_mode_participation_mw2": ts_ckpt["imag_mode_participation_mw2"],
        "reactant": _strip_hess(rc_ep["stationary"]),
        "ts": _strip_hess(ts_ckpt),
        "product": _strip_hess(pc_ep["stationary"]),
        "sp_tzvp_eps78p4": {
            "reactant": rc_ep["sp_tzvp_78"],
            "ts": ts_ckpt["sp_tzvp_78"],
            "product": pc_ep["sp_tzvp_78"],
        },
        "sp_tzvp_eps60p9": {
            "reactant": rc_ep["sp_tzvp_60"],
            "ts": ts_ckpt["sp_tzvp_60"],
            "product": pc_ep["sp_tzvp_60"],
        },
        "bsse_svp_to_tzvp_audit": bsse_audit,
        "dielectric_sensitivity_353K": diel_sens,
        "native_thermo_crosscheck_298K": {
            "reactant": rc_ep["native_thermo_crosscheck_298K"],
            "ts": ts_ckpt["native_thermo_crosscheck_298K"],
            "product": pc_ep["native_thermo_crosscheck_298K"],
        },
        "native_thermo_crosscheck_353K": {
            "reactant": rc_ep.get("native_thermo_crosscheck_353K"),
            "ts": ts_ckpt.get("native_thermo_crosscheck_353K"),
            "product": pc_ep.get("native_thermo_crosscheck_353K"),
        },
        "kinetics_svp_eps78p4": kin_svp,
        "kinetics_tzvp_eps78p4": kin_tz78,
        "kinetics_tzvp_eps60p9_353K": kin_tz60_353,
        "double_deuteration_H5_H8_kie_tzvp78": {
            tkey: entry.get("KIE_H_to_D") for tkey, entry in kin_tz78["by_temperature"].items()
        },
        "double_deuteration_H5_H8_kie_tzvp60_353K": {
            tkey: entry.get("KIE_H_to_D") for tkey, entry in kin_tz60_353["by_temperature"].items()
        },
        "single_deuteration_kies_tzvp78": single_kies_tz78,
        "single_deuteration_kies_tzvp60_353K": single_kies_tz60_353,
        "vs_TS_R08_w1": vs_r08w1,
        "xyz_blocks": {
            "reactant": _coords_to_xyz(symbols, rc_res["coords_ang"], f"RC_R08_taut {rc_id} E_svp={rc_res['energy_ha']:.6f}"),
            "ts": _coords_to_xyz(symbols, ts_res["coords_ang"], f"TS_R08_taut nu*={ts_res['freqs_cm1'][0]:.2f} E_svp={ts_res['energy_ha']:.6f}"),
            "product": _coords_to_xyz(symbols, pc_res["coords_ang"], f"PC_R08_taut {pc_id} E_svp={pc_res['energy_ha']:.6f}"),
        },
    }
    _update_output_json("TS_R08_taut", block)
    _log(
        f"[r08_combine] SAVED irc_verified={irc_verified} swapped={swapped} "
        f"dE_fwd_tz78={dE_fwd_tz78:.2f} dE_rxn_tz78={dE_rxn_tz78:.2f} "
        f"dG_fwd_298={t298_tz78['dG_dag_fwd_rrho_kcal_mol']:.2f} "
        f"prim={t298_tz78['primary_tunneling_method']} kappa={t298_tz78['primary_kappa']} "
        f"t1/2_298={t298_tz78['primary_half_life_fwd_rrho_human']} "
        f"KIE_H5H8_prim={t298_tz78['KIE_H_to_D'].get('KIE_Eckart')}/{t298_tz78['KIE_H_to_D'].get('KIE_Wigner')} "
        f"log10_ratio_vs_R08w1={vs_r08w1.get('log10_rate_ratio_298K')}"
    )


# ---------------------------------------------------------------------------
# Part 2: TS_R11_strecker_w1 (CH2O + HCN + H2O -> HOCH2CN + H2O, 10 atoms)
# ---------------------------------------------------------------------------

def stage_r11w1_hf_polish() -> None:
    """Polish RHF/3-21G IEF-PCM(eps=78.4) seed saddle safely with Baker P-RFO + exact Hessian."""
    t0 = time.time()
    src = _load_json(SEED_R11W1_SRC_CKPT)
    symbols = list(src["symbols"])
    charge = int(src["charge"])
    spin = int(src["spin"])
    coords = np.asarray(src["coords_ang"], dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    masses = hr.get_masses_amu(symbols)

    _log("=== STAGE r11w1_hf_polish: RHF/3-21G IEF-PCM(eps=78.4) Hessian + Baker P-RFO polish (N=10) ===")
    seed = s4._compute_hf_pcm_seed_hessian(symbols, coords, basis="3-21G", charge=charge, spin=spin, eps=EPS_298)
    cur_x = seed["coords_ang"].copy()
    cur_e = float(seed["energy_ha"])
    cur_g = seed["grad"].copy()
    H_2d = seed["hessian_ha_bohr2"].copy()
    mode_mw = seed["imag_mode_mw"]
    trust_A = 0.05
    dm0 = None
    max_f, rms_f = s4._forces_metrics(cur_g)
    best_x, best_f, best_e = cur_x.copy(), max_f, cur_e
    hist: List[Dict[str, Any]] = []

    for step in range(28):
        max_f, rms_f = s4._forces_metrics(cur_g)
        dists = s4._key_distances(symbols, cur_x, R11W1_DIST_PAIRS)
        hist.append({
            "step": step, "energy_ha": round(cur_e, 8),
            "max_force_eV_A": round(max_f, 5), "rms_force_eV_A": round(rms_f, 5),
            "trust_A": round(trust_A, 4), "distances_A": dists,
        })
        if step <= 3 or step % 3 == 0 or max_f <= 0.04:
            _log(f"  [R11w1 HF-PCM#{step}] E={cur_e:.6f} maxF={max_f:.4f} trust={trust_A:.3f} dist={dists}")
        if max_f < best_f:
            best_x, best_f, best_e = cur_x.copy(), max_f, cur_e
        if max_f <= 0.04:
            break
        if (time.time() - t0) > 280.0:
            _log("  [R11w1 HF-PCM] hit 280s cap")
            break
        dx, chosen, _k, _ov, _nneg = hr.prfo_step(
            symbols, cur_x, cur_g, H_2d, masses, prev_mode_mw=mode_mw, max_step_A=trust_A
        )
        if float(np.max(np.linalg.norm(dx, axis=1))) < 1e-5:
            break
        cand = cur_x + dx
        cand = cand - qc.center_of_mass_ang(symbols, cand)
        mol = qc.build_pyscf_mol(symbols, cand, basis="3-21G", charge=charge, spin=spin)
        mf = scf.RHF(mol).PCM()
        mf.with_solvent.method = SOLVENT_MODEL
        mf.with_solvent.eps = float(EPS_298)
        mf.with_solvent.lebedev_order = LEBEDEV_ORDER
        mf.with_solvent.verbose = 0
        mf.conv_tol = 1e-9
        mf.max_cycle = 160
        mf.verbose = 0
        mf.kernel(dm0=dm0) if dm0 is not None else mf.kernel()
        if not mf.converged:
            trust_A = max(0.01, trust_A * 0.5)
            continue
        g_new = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
        new_e = float(mf.e_tot)
        new_f, _ = s4._forces_metrics(g_new)
        if abs(new_e - cur_e) > 0.06:
            _log(f"  [R11w1 HF-PCM] REJ spike dE={new_e-cur_e:+.4f} maxF={new_f:.4f} -> halving trust")
            trust_A = max(0.008, trust_A * 0.5)
            continue
        dx_bohr = (cand - cur_x).reshape(-1) * hr.ANG_TO_BOHR
        H_2d = hr.bofill_hessian_update(H_2d, dx_bohr, (g_new - cur_g).reshape(-1))
        cur_x, cur_e, cur_g, dm0, mode_mw = cand, new_e, g_new, mf.make_rdm1(), chosen
        trust_A = min(0.10, trust_A * 1.15) if new_f < max_f else max(0.008, trust_A * 0.6)

    # Recompute exact RHF/3-21G IEF-PCM Hessian at polished saddle
    final_seed = s4._compute_hf_pcm_seed_hessian(symbols, best_x, basis="3-21G", charge=charge, spin=spin, eps=EPS_298)
    mol_f = qc.build_pyscf_mol(symbols, final_seed["coords_ang"], basis="3-21G", charge=charge, spin=spin)
    mf_f = scf.RHF(mol_f).PCM()
    mf_f.with_solvent.method = SOLVENT_MODEL
    mf_f.with_solvent.eps = float(EPS_298)
    mf_f.with_solvent.lebedev_order = LEBEDEV_ORDER
    mf_f.with_solvent.verbose = 0
    mf_f.conv_tol = 1e-9
    mf_f.verbose = 0
    mf_f.kernel()
    dip_mag, dip_vec = qc.com_dipole_debye(mf_f, symbols, final_seed["coords_ang"])

    payload = {
        "name": "TS_R11_strecker_w1",
        "method": f"RHF/3-21G + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER})",
        "symbols": symbols,
        "charge": charge,
        "spin": spin,
        "symmetry": False,
        "energy_ha": round(float(final_seed["energy_ha"]), 10),
        "coords_ang": [[round(float(z), 8) for z in row] for row in final_seed["coords_ang"]],
        "n_imag": int(final_seed["n_imag"]),
        "imag_freq_cm1": round(float(final_seed["freqs_cm1"][0]), 2),
        "freqs_cm1_low4": [round(float(x), 2) for x in final_seed["freqs_cm1"][:4]],
        "max_force_eV_A": round(float(final_seed["max_force_eV_A"]), 5),
        "rms_force_eV_A": round(float(final_seed["rms_force_eV_A"]), 5),
        "dipole_com_debye": round(dip_mag, 4),
        "dipole_com_vec_debye": dip_vec,
        "key_distances_A": s4._key_distances(symbols, final_seed["coords_ang"], R11W1_DIST_PAIRS),
        "imag_mode_cart": s4._normalize_cart_mode(final_seed["imag_mode_cart"], len(symbols)),
        "imag_mode_mw": s4._normalize_flat(final_seed["imag_mode_mw"]),
        "imag_mode_participation_mw2": _mw_mode_participation(symbols, final_seed["imag_mode_mw"]),
        "hessian_ha_bohr2": _hess_to_list(final_seed["hessian_ha_bohr2"]),
        "opt_history": hist,
        "wall_s": round(time.time() - t0, 2),
    }
    _save_json(R11W1_HF_POL_CKPT, payload)
    _log(
        f"[r11w1_hf_polish] SAVED E={payload['energy_ha']:.6f} N_imag={payload['n_imag']} "
        f"nu*={payload['imag_freq_cm1']:.2f} maxF={payload['max_force_eV_A']:.4f} "
        f"dip_COM={dip_mag:.3f}D dist={payload['key_distances_A']} ({payload['wall_s']:.1f}s)"
    )


def stage_r11w1_prfo(budget_s: float = 340.0, max_steps: int = 24) -> None:
    """Baker P-RFO + Bofill updates in DF-B3LYP/def2-SVP IEF-PCM(eps=78.4) with live Hessian checkpoint."""
    t0 = time.time()
    if R11W1_PRFO_CKPT.exists():
        prev = _load_json(R11W1_PRFO_CKPT)
        symbols = list(prev["symbols"])
        charge = int(prev["charge"])
        spin = int(prev["spin"])
        cur_x = np.asarray(prev["coords_ang"], dtype=float)
        H_2d = np.asarray(prev["hessian_ha_bohr2"], dtype=float)
        mode_mw = np.asarray(prev["mode_mw"], dtype=float)
        history = list(prev.get("opt_history", []))
        trust_A = float(prev.get("trust_A", 0.05))
        hess_src = prev.get("hessian_source", "resumed")
        _log(f"=== STAGE r11w1_prfo (RESUME): prev maxF={prev['max_force_eV_A']:.4f} steps={len(history)} hess={hess_src} ===")
    else:
        pol = _load_json(R11W1_HF_POL_CKPT)
        symbols = list(pol["symbols"])
        charge = int(pol["charge"])
        spin = int(pol["spin"])
        cur_x = np.asarray(pol["coords_ang"], dtype=float)
        H_2d = np.asarray(pol["hessian_ha_bohr2"], dtype=float)
        mode_mw = np.asarray(pol["imag_mode_mw"], dtype=float)
        history = []
        trust_A = 0.05
        hess_src = f"RHF/3-21G_PCM_polished(nu*={pol['imag_freq_cm1']:.1f})"
        _log(f"=== STAGE r11w1_prfo (START): from polished HF/3-21G seed nu*={pol['imag_freq_cm1']:.1f} maxF={pol['max_force_eV_A']:.4f} ===")

    masses = hr.get_masses_amu(symbols)
    cur_x = cur_x - qc.center_of_mass_ang(symbols, cur_x)
    e_ha, grad, dm0, _ = s4b._energy_grad_dm(symbols, cur_x, charge=charge, spin=spin)
    max_f, rms_f = s4._forces_metrics(grad)
    best_f, best_rms = max_f, rms_f
    best_state = (cur_x.copy(), e_ha, grad.copy(), H_2d.copy(), mode_mw.copy())
    start_step = len(history)
    n_rej = 0
    stop_reason = "max_steps"

    def _flush(reason: str) -> None:
        _save_json(R11W1_PRFO_CKPT, {
            "name": "TS_R11_strecker_w1",
            "symbols": symbols,
            "charge": charge,
            "spin": spin,
            "coords_ang": [[round(float(z), 8) for z in row] for row in best_state[0]],
            "energy_ha": round(float(best_state[1]), 10),
            "max_force_eV_A": round(best_f, 6),
            "rms_force_eV_A": round(best_rms, 6),
            "converged_fmax_0p015": bool(best_f <= TS_FMAX_EV_A),
            "trust_A": round(trust_A, 5),
            "mode_mw": s4._normalize_flat(best_state[4]),
            "hessian_source": hess_src,
            "hessian_ha_bohr2": _hess_to_list(best_state[3]),
            "key_distances_A": s4._key_distances(symbols, best_state[0], R11W1_DIST_PAIRS),
            "opt_history": history,
            "stop_reason": reason,
            "wall_s": round(time.time() - t0, 2),
        })

    for k in range(max_steps):
        step = start_step + k
        max_f, rms_f = s4._forces_metrics(grad)
        if max_f <= best_f:
            best_f, best_rms = max_f, rms_f
            best_state = (cur_x.copy(), e_ha, grad.copy(), H_2d.copy(), mode_mw.copy())
        dists = s4._key_distances(symbols, cur_x, R11W1_DIST_PAIRS)
        history.append({
            "step": step, "energy_ha": round(float(e_ha), 8),
            "max_force_eV_A": round(max_f, 5), "rms_force_eV_A": round(rms_f, 5),
            "trust_A": round(trust_A, 4), "distances_A": dists,
        })
        _flush("in_progress")
        _log(f"  [R11w1 prfo#{step}] E={e_ha:.6f} maxF={max_f:.4f} rmsF={rms_f:.4f} trust={trust_A:.4f} dist={dists}")
        if max_f <= TS_FMAX_EV_A:
            stop_reason = "converged_fmax_0p015"
            break
        if (time.time() - t0) >= budget_s:
            stop_reason = "wall_clock_cap"
            break

        dx_ang, chosen_mode, _idx, _ov, _nneg = hr.prfo_step(
            symbols, cur_x, grad, H_2d, masses, prev_mode_mw=mode_mw, max_step_A=trust_A
        )
        if float(np.max(np.linalg.norm(dx_ang, axis=1))) < 1e-5:
            stop_reason = "tiny_step"
            break
        cand = cur_x + dx_ang
        cand = cand - qc.center_of_mass_ang(symbols, cand)
        try:
            e_new, grad_new, dm_new, _ = s4b._energy_grad_dm(symbols, cand, charge=charge, spin=spin, dm0=dm0)
        except RuntimeError:
            trust_A = max(0.005, trust_A * 0.5)
            n_rej += 1
            if n_rej >= 6:
                stop_reason = "scf_stall"
                break
            continue
        new_max_f, _ = s4._forces_metrics(grad_new)
        if abs(e_new - e_ha) > 0.030 or (new_max_f > max(0.35, 2.5 * max_f) and trust_A > 0.01):
            _log(f"  [R11w1 prfo] REJ spike dE={e_new-e_ha:+.5f} maxF={new_max_f:.4f} -> halving trust")
            trust_A = max(0.005, trust_A * 0.5)
            n_rej += 1
            if n_rej >= 6:
                stop_reason = "too_many_rejects"
                break
            continue
        n_rej = 0
        dx_bohr = (cand - cur_x).reshape(-1) * hr.ANG_TO_BOHR
        H_2d = hr.bofill_hessian_update(H_2d, dx_bohr, (grad_new - grad).reshape(-1))
        hess_src = "bofill_updated"
        cur_x, e_ha, grad, dm0, mode_mw = cand, e_new, grad_new, dm_new, chosen_mode
        trust_A = min(0.08, trust_A * 1.15) if new_max_f < max_f else max(0.005, trust_A * 0.6)

    _flush(stop_reason)
    _log(f"[r11w1_prfo] DONE reason={stop_reason} best_maxF={best_f:.4f} E={best_state[1]:.6f} conv={best_f <= TS_FMAX_EV_A} ({time.time()-t0:.1f}s)")


def stage_r11w1_hess() -> None:
    """Exact DF-B3LYP/def2-SVP analytical Hessian on R11w1 PRFO saddle + TZVP SPs (eps=78.4, 60.9)."""
    t0 = time.time()
    prfo = _load_json(R11W1_PRFO_CKPT)
    symbols = list(prfo["symbols"])
    charge = int(prfo["charge"])
    spin = int(prfo["spin"])
    coords = np.asarray(prfo["coords_ang"], dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    masses = hr.get_masses_amu(symbols)

    _log(f"=== STAGE r11w1_hess: exact DF-B3LYP/def2-SVP Hessian for TS_R11_strecker_w1 (N=10, prev maxF={prfo['max_force_eV_A']:.4f}) ===")
    with s4b.pcm_env():
        e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
            symbols, coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
        )
    H_2d = qc.hess_4d_to_2d(hess)
    ha = hr.harmonic_analysis(symbols, coords, H_2d, masses_amu=masses)
    max_f, rms_f = s4._forces_metrics(grad)
    dip_mag, dip_vec = qc.com_dipole_debye(mf_final, symbols, coords)
    nu0 = float(ha["freqs_cm1"][0])
    ts_verified = bool(max_f <= TS_FMAX_EV_A and ha["n_imag"] == 1 and nu0 <= -50.0)

    # Refresh PRFO checkpoint Hessian if not yet verified so follow-up steps are exact!
    if not ts_verified:
        prfo["coords_ang"] = [[round(float(z), 8) for z in row] for row in coords]
        prfo["energy_ha"] = round(float(e_ha), 10)
        prfo["max_force_eV_A"] = round(max_f, 6)
        prfo["rms_force_eV_A"] = round(rms_f, 6)
        prfo["hessian_ha_bohr2"] = _hess_to_list(H_2d)
        prfo["hessian_source"] = f"exact_DFT_n_imag_{ha['n_imag']}_nu0_{nu0:.1f}"
        prfo["mode_mw"] = s4._normalize_flat(ha["modes_mw"][:, 0])
        prfo["trust_A"] = 0.04
        prfo["converged_fmax_0p015"] = bool(max_f <= TS_FMAX_EV_A)
        _save_json(R11W1_PRFO_CKPT, prfo)

    ts_res = {
        "label": "exp22_s2_TS_R11_strecker_w1",
        "symbols": symbols,
        "coords_ang": coords,
        "energy_ha": float(e_ha),
        "charge": charge,
        "spin": spin,
        "xc": XC,
        "basis": OPT_BASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL),
        "lebedev_order": int(LEBEDEV_ORDER),
        "converged": bool(max_f <= TS_FMAX_EV_A),
        "n_steps": len(prfo.get("opt_history", [])),
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_debye": dip_mag,
        "dipole_com_debye": dip_mag,
        "dipole_com_vec_debye": dip_vec,
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": ha["freqs_cm1"],
        "n_imag": int(ha["n_imag"]),
        "imag_mode_mw": ha["modes_mw"][:, 0],
        "imag_mode_cart": ha["modes_cart"][:, 0],
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "wall_s": round(time.time() - t0, 2),
    }

    tx_298 = s4._native_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_353 = s4._native_thermo_crosscheck(ts_res, T_K=353.15, P_atm=1.0, rot_sym=1)
    ts_ckpt_data = s4._serialize_stationary(ts_res, include_imag_mode=True)
    ts_ckpt_data["key_distances_A"] = s4._key_distances(symbols, coords, R11W1_DIST_PAIRS)
    ts_ckpt_data["imag_mode_participation_mw2"] = _mw_mode_participation(symbols, ha["modes_mw"][:, 0])
    ts_ckpt_data["native_thermo_crosscheck_298K"] = tx_298
    ts_ckpt_data["native_thermo_crosscheck_353K"] = tx_353
    ts_ckpt_data["spin_balance"] = qc.verify_reaction_spin_balance([0, 0, 0], 0, [0, 0])
    ts_ckpt_data["ts_verified"] = ts_verified
    ts_ckpt_data["max_force_target_eV_A"] = TS_FMAX_EV_A
    ts_ckpt_data["hessian_ha_bohr2"] = _hess_to_list(H_2d)
    _save_json(R11W1_TS_CKPT, ts_ckpt_data)

    # Run TZVP SPs (78.4 and 60.9) immediately if verified (or if time allows)
    sp_78 = None
    sp_60 = None
    if ts_verified or (time.time() - t0) < 380.0:
        sp_78 = s4b._sp_calc(symbols, coords, SP_BASIS, charge, spin, eps=EPS_298)
        sp_60 = s4b._sp_calc(symbols, coords, SP_BASIS, charge, spin, eps=EPS_353)
        ts_ckpt_data["sp_tzvp_78"] = sp_78
        ts_ckpt_data["sp_tzvp_60"] = sp_60
        _save_json(R11W1_TS_CKPT, ts_ckpt_data)

    pol_info = _load_json(R11W1_HF_POL_CKPT) if R11W1_HF_POL_CKPT.exists() else {}
    block = {
        "id": "TS_R11_strecker_w1",
        "equation": "CH2O + HCN + H2O -> HOCH2CN + H2O (+1 H2O proton-relay Strecker)",
        "category": "off_pathway_strecker_tar_sink",
        "source_seed_checkpoint": str(SEED_R11W1_SRC_CKPT.relative_to(REPO_ROOT)),
        "hf_polished_checkpoint": str(R11W1_HF_POL_CKPT.relative_to(REPO_ROOT)),
        "ts_checkpoint": str(R11W1_TS_CKPT.relative_to(REPO_ROOT)),
        "hf321g_pcm_polished_seed": {
            "energy_ha": pol_info.get("energy_ha"),
            "n_imag": pol_info.get("n_imag"),
            "imag_freq_cm1": pol_info.get("imag_freq_cm1"),
            "max_force_eV_A": pol_info.get("max_force_eV_A"),
            "dipole_com_debye": pol_info.get("dipole_com_debye"),
            "key_distances_A": pol_info.get("key_distances_A"),
        },
        "ts_verified": ts_verified,
        "ts": {k: v for k, v in ts_ckpt_data.items() if k != "hessian_ha_bohr2"},
        "ts_opt_history": prfo.get("opt_history", []),
        "sp_tzvp_eps78p4": sp_78,
        "sp_tzvp_eps60p9": sp_60,
        "irc_verified": False,
        "irc_skipped_reason": "pending optional r11w1_plus/minus IRC if marathon time permits",
        "xyz_ts": _coords_to_xyz(symbols, coords, f"TS_R11_strecker_w1 nu*={nu0:.2f} E_svp={e_ha:.6f}"),
        "wall_s": round(time.time() - t0, 2),
    }
    _update_output_json("TS_R11_strecker_w1", block)
    _log(
        f"[r11w1_hess] SAVED verified={ts_verified} N_imag={ha['n_imag']} nu*={nu0:.2f} "
        f"low4={[round(float(x),1) for x in ha['freqs_cm1'][:4]]} maxF={max_f:.4f} dip_COM={dip_mag:.3f}D "
        f"E_svp={e_ha:.6f} E_tzvp78={sp_78['energy_ha'] if sp_78 else None} ({time.time()-t0:.1f}s)"
    )


def _diagnose_r11w1_identity(ep: Dict[str, Any]) -> str:
    d = ep["key_distances_A"]
    dip = float(ep["stationary"].get("dipole_com_debye", 0.0))
    if d["C0_C4_A"] < 1.65 and d["O1_H8_A"] < 1.15:
        return f"HOCH2CN...H2O (glycolonitrile complex, C-C={d['C0_C4_A']:.2f} A, mu={dip:.2f} D)"
    if d["C0_C4_A"] < 1.65 and d["O1_H6_A"] < 1.15:
        return f"HOCH2CN...H2O (glycolonitrile complex, C-C={d['C0_C4_A']:.2f} A, mu={dip:.2f} D)"
    if d["C0_C4_A"] > 2.2 and d["C4_H6_A"] < 1.25:
        return f"CH2O...HCN...H2O (neutral encounter complex, C-C={d['C0_C4_A']:.2f} A, C-H={d['C4_H6_A']:.2f} A, mu={dip:.2f} D)"
    if d["C0_C4_A"] > 2.2 and d["C4_H6_A"] > 1.7:
        return f"CH2OH+...CN-...H2O / zwitterion pair (C-C={d['C0_C4_A']:.2f} A, mu={dip:.2f} D)"
    return f"other ({'+'.join(ep['fragments'])}, C-C={d['C0_C4_A']:.2f} A, O1-H8={d['O1_H8_A']:.2f} A, C4-H6={d['C4_H6_A']:.2f} A, mu={dip:.2f} D)"


def stage_r11w1_combine() -> None:
    _log("=== STAGE r11w1_combine ===")
    ts_ckpt = _load_json(R11W1_TS_CKPT)
    ep_plus = _load_json(R11W1_PLUS_CKPT)
    ep_minus = _load_json(R11W1_MINUS_CKPT)
    symbols = list(ts_ckpt["symbols"])
    id_p = _diagnose_r11w1_identity(ep_plus)
    id_m = _diagnose_r11w1_identity(ep_minus)

    if "neutral encounter" in id_p.lower() and "glycolonitrile" in id_m.lower():
        rc_ep, pc_ep, rc_id, pc_id, swapped = ep_plus, ep_minus, id_p, id_m, False
    elif "neutral encounter" in id_m.lower() and "glycolonitrile" in id_p.lower():
        rc_ep, pc_ep, rc_id, pc_id, swapped = ep_minus, ep_plus, id_m, id_p, True
    else:
        rc_ep, pc_ep, rc_id, pc_id, swapped = ep_plus, ep_minus, id_p, id_m, False

    rc_res = _res_dict_from_ckpt(rc_ep["stationary"])
    ts_res = _res_dict_from_ckpt(ts_ckpt)
    pc_res = _res_dict_from_ckpt(pc_ep["stationary"])

    sig_rc = hr.covalent_bond_signature(symbols, rc_res["coords_ang"])
    sig_pc = hr.covalent_bond_signature(symbols, pc_res["coords_ang"])
    rmsd = hr.sorted_element_distance_rmsd(symbols, rc_res["coords_ang"], pc_res["coords_ang"])
    both_min = (rc_res["n_imag"] == 0) and (pc_res["n_imag"] == 0)
    distinct = (sig_rc != sig_pc) or (rmsd > 0.20)
    irc_verified = bool(both_min and distinct)

    e_svp = {"reactant": rc_res["energy_ha"], "ts": ts_res["energy_ha"], "product": pc_res["energy_ha"]}
    e_tz78 = {
        "reactant": float(rc_ep["sp_tzvp_78"]["energy_ha"]),
        "ts": float(ts_ckpt["sp_tzvp_78"]["energy_ha"]),
        "product": float(pc_ep["sp_tzvp_78"]["energy_ha"]),
    }
    e_tz60 = {
        "reactant": float(rc_ep["sp_tzvp_60"]["energy_ha"]),
        "ts": float(ts_ckpt["sp_tzvp_60"]["energy_ha"]),
        "product": float(pc_ep["sp_tzvp_60"]["energy_ha"]),
    }

    kin_svp, _ = _build_full_kinetics_block(rc_res, ts_res, pc_res, e_svp, (298.15, 353.15), [6, 8], [6, 8])
    kin_tz78, single_kies_tz78 = _build_full_kinetics_block(rc_res, ts_res, pc_res, e_tz78, (298.15, 353.15), [6, 8], [6, 8])
    kin_tz60_353, _ = _build_full_kinetics_block(rc_res, ts_res, pc_res, e_tz60, (353.15,), [6, 8], [6, 8])

    out = _load_json(OUTPUT_JSON)
    block = out["TS_R11_strecker_w1"]
    block["irc_verified"] = irc_verified
    block["irc_skipped_reason"] = None
    block["both_endpoints_minima"] = bool(both_min)
    block["endpoints_distinct"] = bool(distinct)
    block["orientation_swapped"] = bool(swapped)
    block["rc_identity"] = rc_id
    block["pc_identity"] = pc_id
    block["sorted_elem_dist_rmsd_A"] = round(float(rmsd), 4)
    block["bond_change_observed"] = bool(sig_rc != sig_pc)
    block["rc_checkpoint"] = str((R11W1_MINUS_CKPT if swapped else R11W1_PLUS_CKPT).relative_to(REPO_ROOT))
    block["pc_checkpoint"] = str((R11W1_PLUS_CKPT if swapped else R11W1_MINUS_CKPT).relative_to(REPO_ROOT))
    block["reactant"] = {k: v for k, v in rc_ep["stationary"].items() if k != "hessian_ha_bohr2"}
    block["product"] = {k: v for k, v in pc_ep["stationary"].items() if k != "hessian_ha_bohr2"}
    block["key_distances_A"] = {
        "reactant": rc_ep["key_distances_A"],
        "ts": ts_ckpt["key_distances_A"],
        "product": pc_ep["key_distances_A"],
    }
    block["sp_tzvp_eps78p4"] = {"reactant": rc_ep["sp_tzvp_78"], "ts": ts_ckpt["sp_tzvp_78"], "product": pc_ep["sp_tzvp_78"]}
    block["sp_tzvp_eps60p9"] = {"reactant": rc_ep["sp_tzvp_60"], "ts": ts_ckpt["sp_tzvp_60"], "product": pc_ep["sp_tzvp_60"]}
    block["kinetics_svp_eps78p4"] = kin_svp
    block["kinetics_tzvp_eps78p4"] = kin_tz78
    block["kinetics_tzvp_eps60p9_353K"] = kin_tz60_353
    block["single_deuteration_kies_tzvp78"] = single_kies_tz78
    _update_output_json("TS_R11_strecker_w1", block)
    _log(f"[r11w1_combine] irc_verified={irc_verified} rc='{rc_id}' pc='{pc_id}'")


def main() -> None:
    global RUN_START
    RUN_START = time.time()
    _sync_loggers()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=[
            "r08_ts_hess",
            "r08_plus", "r08_plus_finish", "r08_plus_hess",
            "r08_minus", "r08_minus_finish", "r08_minus_hess",
            "r08_combine",
            "r11w1_hf_polish", "r11w1_prfo", "r11w1_hess",
            "r11w1_plus", "r11w1_plus_finish", "r11w1_plus_hess",
            "r11w1_minus", "r11w1_minus_finish", "r11w1_minus_hess",
            "r11w1_combine",
        ],
        required=True,
    )
    parser.add_argument("--no-hess", action="store_true", help="Skip automatic Hessian after finish stage")
    args = parser.parse_args()
    _log(f"START [SME-3C] stage={args.stage} (1-core, fmax_ep={ENDPOINT_FMAX_EV_A}, fmax_ts={TS_FMAX_EV_A})")

    if args.stage == "r08_ts_hess":
        stage_r08_ts_hess()
    elif args.stage == "r08_plus":
        _run_exp22_mw_bfgs_irc("TS_R08_taut", "plus", +1.0, TS_R08_SRC_CKPT, R08_PLUS_CKPT, R08_DIST_PAIRS)
    elif args.stage == "r08_plus_finish":
        stage_endpoint_finish("TS_R08_taut", "plus", TS_R08_SRC_CKPT, R08_PLUS_CKPT, R08_DIST_PAIRS, hess_if_converged=not args.no_hess)
    elif args.stage == "r08_plus_hess":
        stage_endpoint_hess("TS_R08_taut", "plus", TS_R08_SRC_CKPT, R08_PLUS_CKPT, R08_DIST_PAIRS)
    elif args.stage == "r08_minus":
        _run_exp22_mw_bfgs_irc("TS_R08_taut", "minus", -1.0, TS_R08_SRC_CKPT, R08_MINUS_CKPT, R08_DIST_PAIRS)
    elif args.stage == "r08_minus_finish":
        stage_endpoint_finish("TS_R08_taut", "minus", TS_R08_SRC_CKPT, R08_MINUS_CKPT, R08_DIST_PAIRS, hess_if_converged=not args.no_hess)
    elif args.stage == "r08_minus_hess":
        stage_endpoint_hess("TS_R08_taut", "minus", TS_R08_SRC_CKPT, R08_MINUS_CKPT, R08_DIST_PAIRS)
    elif args.stage == "r08_combine":
        stage_r08_combine()
    elif args.stage == "r11w1_hf_polish":
        stage_r11w1_hf_polish()
    elif args.stage == "r11w1_prfo":
        stage_r11w1_prfo()
    elif args.stage == "r11w1_hess":
        stage_r11w1_hess()
    elif args.stage == "r11w1_plus":
        _run_exp22_mw_bfgs_irc("TS_R11_strecker_w1", "plus", +1.0, R11W1_TS_CKPT, R11W1_PLUS_CKPT, R11W1_DIST_PAIRS, opt_budget_s=260.0)
    elif args.stage == "r11w1_plus_finish":
        stage_endpoint_finish("TS_R11_strecker_w1", "plus", R11W1_TS_CKPT, R11W1_PLUS_CKPT, R11W1_DIST_PAIRS)
    elif args.stage == "r11w1_plus_hess":
        stage_endpoint_hess("TS_R11_strecker_w1", "plus", R11W1_TS_CKPT, R11W1_PLUS_CKPT, R11W1_DIST_PAIRS)
    elif args.stage == "r11w1_minus":
        _run_exp22_mw_bfgs_irc("TS_R11_strecker_w1", "minus", -1.0, R11W1_TS_CKPT, R11W1_MINUS_CKPT, R11W1_DIST_PAIRS, opt_budget_s=260.0)
    elif args.stage == "r11w1_minus_finish":
        stage_endpoint_finish("TS_R11_strecker_w1", "minus", R11W1_TS_CKPT, R11W1_MINUS_CKPT, R11W1_DIST_PAIRS)
    elif args.stage == "r11w1_minus_hess":
        stage_endpoint_hess("TS_R11_strecker_w1", "minus", R11W1_TS_CKPT, R11W1_MINUS_CKPT, R11W1_DIST_PAIRS)
    elif args.stage == "r11w1_combine":
        stage_r11w1_combine()

    _log(f"DONE stage={args.stage} wall_s={time.time()-RUN_START:.1f}s")


if __name__ == "__main__":
    main()
