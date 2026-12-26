#!/usr/bin/env python3
"""
Rung 4 (exp22) Sprint 1 Continuation — [SME-3B] Prebiotic Tar Chemist
=====================================================================
Modular staged single-core script (each stage finishes safely in ~3-7 min,
well under 10-min command timeout, with live JSON checkpointing every 3 steps).

Environment: OMP/OPENBLAS/MKL=1, PYSCF_MAX_MEMORY=3500 MB, symmetry=False,
def2-universal-jkfit, pure-JSON checkpoints, zero lookup tables.
Convergence floors tuned above Lebedev-17 IEF-PCM gradient noise:
  - Endpoints: fmax = 0.008 eV/A (+ exact analytical Hessian N_imag == 0)
  - TS P-RFO:  maxF <= 0.015 eV/A (+ exact analytical Hessian N_imag == 1, nu* < -50 cm^-1)

Stages (--stage):
  r11_plus    : TS_R11_strecker_uncat step0 (+0.08 bohr*amu^1/2) + mw-BFGS IRC + Hessian + TZVP SP
  r11_minus   : TS_R11_strecker_uncat step0 (-0.08 bohr*amu^1/2) + mw-BFGS IRC + Hessian + TZVP SP
  r11_combine : Combine r11_plus + r11_minus + TS_R11 TZVP SPs into sprint4_r11_irc_and_taut.json
  r08_ts      : TS_R08_taut (9 atoms) RHF/3-21G PCM seed polish + DF-B3LYP P-RFO + Hessian + TZVP SP
  r08_plus    : TS_R08_taut (+) mw-BFGS IRC + Hessian + TZVP SP
  r08_minus   : TS_R08_taut (-) mw-BFGS IRC + Hessian + TZVP SP
  r08_combine : Combine r08_ts + r08_plus + r08_minus into sprint4_r11_irc_and_taut.json

Methodological note:
  Earlier explicit EulerPC steepest-descent (s=0.03-0.12) oscillated across the stiff
  O-H stretch wall (3474 cm^-1, cos=-0.96) even though step0 matched harmonic curvature
  to 0.0001 kcal/mol (-0.0158 / -0.0156 vs -0.0157 kcal/mol). Switching to mass-weighted
  damped BFGS IRC (q in bohr*amu^1/2, Eckart trans/rot projection, initial step +/-0.08
  along imag_mode_mw, capped arc step 0.15 bohr*amu^1/2 in the reaction valley, live BFGS
  Hessian learning of stiff perpendicular modes) preserves the valley floor monotonically
  with ~4x fewer SCF evaluations.
"""

from __future__ import annotations

import argparse
import contextlib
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
from pyscf import lib

lib.num_threads(1)
lib.param.MAX_MEMORY = 3500

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.quantum_core as qc  # noqa: E402
import src.rung3_hill_referee as hr  # noqa: E402
import src.rung4_s4_ts_strecker_and_taut as s4  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
TS_R11_CKPT = CKPT_DIR / "s4_ts_TS_R11_strecker_uncat.json"
SEED_R08_CKPT = CKPT_DIR / "s4_seed_TS_R08_taut_hf321g_pcm.json"
TS_R08_CKPT = CKPT_DIR / "s4_ts_TS_R08_taut.json"
OUTPUT_JSON = RESULTS_DIR / "sprint4_r11_irc_and_taut.json"
LOG_FILE = CKPT_DIR / "s4b_r11_irc_and_taut.log"

XC = qc.DEFAULT_XC
OPT_BASIS = qc.OPT_BASIS_NEUTRAL       # def2-SVP
SP_BASIS = qc.SP_BASIS_NEUTRAL         # def2-TZVP
DF_AUXBASIS = qc.DF_AUXBASIS           # def2-universal-jkfit
SOLVENT_MODEL = qc.DEFAULT_SOLVENT_MODEL  # IEF-PCM
EPS_298 = qc.EPS_WATER_298K            # 78.4
EPS_353 = qc.water_dielectric_ref(353.15)  # 60.9
OPT_GRID_LEVEL = 2
SP_GRID_LEVEL = 3
LEBEDEV_ORDER = 17
CONV_TOL_FINAL = 1e-9

ENDPOINT_FMAX_EV_A = 0.008
TS_FMAX_EV_A = 0.015

AMU_TO_ME = 1822.888486209
CM1_PER_HA = 219474.63136320

R11_DIST_PAIRS = [(0, 4), (0, 1), (1, 6), (4, 6), (4, 5), (5, 6)]
R08_DIST_PAIRS = [(0, 2), (0, 4), (4, 5), (5, 6), (6, 8), (2, 8)]

RUN_START = 0.0
_SCF_COUNT = 0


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


def _df_pcm_mf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    xc: str = XC,
    basis: str = OPT_BASIS,
    charge: int = 0,
    spin: int = 0,
    solvent_model: Optional[str] = SOLVENT_MODEL,
    eps: float = EPS_298,
    conv_tol: float = CONV_TOL_FINAL,
    grid_level: int = OPT_GRID_LEVEL,
    lebedev_order: int = LEBEDEV_ORDER,
    max_cycle: int = 160,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    global _SCF_COUNT
    mf = qc.build_df_solvent_mf(
        symbols, coords_ang, xc=xc, basis=basis, charge=charge, spin=spin,
        solvent_model=solvent_model, eps=eps, conv_tol=conv_tol,
        grid_level=grid_level, lebedev_order=lebedev_order,
        max_cycle=max_cycle, auxbasis=DF_AUXBASIS, dm0=dm0,
    )
    _SCF_COUNT += 1
    if _SCF_COUNT <= 2 or _SCF_COUNT % 10 == 0 or not mf.converged:
        _log(
            f"  [scf#{_SCF_COUNT}] {basis} N={len(symbols)} eps={eps} g={grid_level} "
            f"E={mf.e_tot:.6f} conv={mf.converged} cyc={mf.cycles}"
        )
    return mf


@contextlib.contextmanager
def pcm_env():
    prev_mf = hr.build_pyscf_mf
    prev_ckpt = hr.CKPT_DIR
    hr.build_pyscf_mf = _df_pcm_mf
    hr.CKPT_DIR = CKPT_DIR
    try:
        yield
    finally:
        hr.build_pyscf_mf = prev_mf
        hr.CKPT_DIR = prev_ckpt


def _sp_calc(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
    grid_level: int = SP_GRID_LEVEL,
) -> Dict[str, Any]:
    t0 = time.time()
    mf = _df_pcm_mf(
        symbols, coords_ang, xc=XC, basis=basis, charge=charge, spin=spin,
        solvent_model=SOLVENT_MODEL, eps=eps, conv_tol=CONV_TOL_FINAL,
        grid_level=grid_level, lebedev_order=LEBEDEV_ORDER,
    )
    if not mf.converged:
        raise RuntimeError(f"SP SCF failed to converge: {basis} eps={eps} N={len(symbols)}")
    dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, coords_ang)
    return {
        "energy_ha": float(mf.e_tot),
        "basis": basis,
        "auxbasis": DF_AUXBASIS,
        "eps": float(eps),
        "grid_level": int(grid_level),
        "lebedev_order": int(LEBEDEV_ORDER),
        "dipole_com_debye": round(dip_mag, 4),
        "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass",
        "method": f"DF-{XC}/{basis} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={eps}, leb={LEBEDEV_ORDER}, grid={grid_level})",
        "symmetry": False,
        "wall_s": round(time.time() - t0, 2),
    }


def _energy_grad_dm(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray, Any]:
    coords = np.asarray(coords_ang, dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    mf = _df_pcm_mf(
        symbols, coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
        solvent_model=SOLVENT_MODEL, eps=eps, conv_tol=CONV_TOL_FINAL,
        grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm0,
    )
    if not mf.converged:
        raise RuntimeError(f"SCF failed to converge (N={len(symbols)})")
    gobj = mf.nuc_grad_method()
    gobj.verbose = 0
    grad = np.asarray(gobj.kernel(), dtype=float)
    return float(mf.e_tot), grad, mf.make_rdm1(), mf


def _q_from_x(coords_ang: np.ndarray, masses: np.ndarray) -> np.ndarray:
    return (np.asarray(coords_ang, dtype=float) * hr.ANG_TO_BOHR * np.sqrt(masses)[:, None]).reshape(-1)


def _x_from_q(q_mw: np.ndarray, masses: np.ndarray) -> np.ndarray:
    n = len(masses)
    return (np.asarray(q_mw, dtype=float).reshape(n, 3) / np.sqrt(masses)[:, None]) / hr.ANG_TO_BOHR


def _g_mw_from_g(grad_ha_bohr: np.ndarray, masses: np.ndarray) -> np.ndarray:
    return (np.asarray(grad_ha_bohr, dtype=float) / np.sqrt(masses)[:, None]).reshape(-1)


def _eckart_tr_rot_basis(coords_ang: np.ndarray, masses: np.ndarray) -> np.ndarray:
    n = len(masses)
    x_com = np.asarray(coords_ang, dtype=float)
    x_com = x_com - np.average(x_com, axis=0, weights=masses)
    sqrt_m = np.sqrt(masses)
    vecs = []
    for axis in range(3):
        t = np.zeros((n, 3), dtype=float)
        t[:, axis] = sqrt_m
        vecs.append(t.reshape(-1))
    axes = np.eye(3)
    for axis in range(3):
        r = sqrt_m[:, None] * np.cross(axes[axis], x_com)
        vecs.append(r.reshape(-1))
    mat = np.column_stack(vecs)
    u, s, _vt = np.linalg.svd(mat, full_matrices=False)
    keep = s > 1e-8 * (s[0] if len(s) else 1.0)
    return u[:, keep]


def _project_internal(vec_mw: np.ndarray, coords_ang: np.ndarray, masses: np.ndarray) -> np.ndarray:
    q_basis = _eckart_tr_rot_basis(coords_ang, masses)
    v = np.asarray(vec_mw, dtype=float).reshape(-1)
    return v - q_basis @ (q_basis.T @ v)


def _harmonic_k_q(nu_imag_cm1: float) -> float:
    omega_au = abs(float(nu_imag_cm1)) / CM1_PER_HA
    return float((omega_au ** 2) * AMU_TO_ME)


def _bfgs_update_hess(B: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
    sy = float(np.dot(s, y))
    if sy <= 1e-10:
        return B
    Bs = B @ s
    sBs = float(np.dot(s, Bs))
    if sBs <= 1e-12:
        return B
    # Standard damped BFGS (Powell damping keeps B strictly positive definite)
    if sy < 0.2 * sBs:
        theta = (0.8 * sBs) / (sBs - sy)
        y_use = theta * y + (1.0 - theta) * Bs
        sy = float(np.dot(s, y_use))
    else:
        y_use = y
    if sy <= 1e-10:
        return B
    return B - np.outer(Bs, Bs) / sBs + np.outer(y_use, y_use) / sy


def _run_mw_bfgs_irc_and_opt(
    name: str,
    branch_label: str,
    sign: float,
    symbols: Sequence[str],
    ts_coords_ang: np.ndarray,
    ts_energy_ha: float,
    ts_imag_freq_cm1: float,
    v_mw_unit: np.ndarray,
    dist_pairs: Sequence[Tuple[int, int]],
    charge: int = 0,
    spin: int = 0,
    delta_s0: float = 0.08,
    maxstep_mw_valley: float = 0.15,
    maxstep_mw_basin: float = 0.35,
    init_hess_diag: float = 0.08,
    fmax_eV_A: float = ENDPOINT_FMAX_EV_A,
    max_steps: int = 42,
    opt_budget_s: float = 340.0,
) -> Dict[str, Any]:
    """
    Mass-weighted damped-BFGS IRC from q_TS +/- delta_s0 * v_mw directly down to fmax=0.008 eV/A.
    Updates B on both accepted and rejected overshoot steps so stiff X-H stretches (3500 cm^-1)
    are instantly damped without oscillating. Checkpoints partial trace every 3 steps.
    """
    t0 = time.time()
    masses = hr.get_masses_amu(symbols)
    dim = 3 * len(symbols)
    q_ts = _q_from_x(ts_coords_ang, masses)
    k_q = _harmonic_k_q(ts_imag_freq_cm1)
    dE_harm_step0_kcal = -0.5 * k_q * (delta_s0 ** 2) * hr.HA_TO_KCAL_MOL

    partial_path = CKPT_DIR / f"s4b_irc_{name}_{branch_label}_partial.json"

    # Optional resume from partial checkpoint if interrupted earlier
    q_cur = q_ts + sign * delta_s0 * v_mw_unit
    x_cur = _x_from_q(q_cur, masses)
    x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
    q_cur = _q_from_x(x_cur, masses)

    e_cur, g_cur, dm_cur, _ = _energy_grad_dm(symbols, x_cur, charge=charge, spin=spin)
    dE_step0_kcal = (e_cur - ts_energy_ha) * hr.HA_TO_KCAL_MOL
    g_int = _project_internal(_g_mw_from_g(g_cur, masses), x_cur, masses)
    max_f, rms_f = s4._forces_metrics(g_cur)
    grad_proj_sign = float(np.dot(g_int, sign * v_mw_unit))

    # Build positive-definite initial mass-weighted Hessian approximation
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
        f"  [{name} mwIRC {branch_label} #0] ds0={delta_s0:.2f} dE_TS={dE_step0_kcal:+.4f} kcal "
        f"(harm={dE_harm_step0_kcal:+.4f}) maxF={max_f:.4f} dist={s4._key_distances(symbols, x_cur, dist_pairs)}"
    )

    converged = max_f <= fmax_eV_A
    stop_reason = "converged_step0" if converged else "max_steps"
    best_e, best_x, best_g, best_f = e_cur, x_cur.copy(), g_cur.copy(), max_f
    trust_scale = 1.0
    n_reject = 0
    consec_reject = 0
    last_irc_e = e_cur

    for step in range(1, max_steps + 1):
        if converged:
            stop_reason = "converged_fmax"
            break
        if (time.time() - t0) >= opt_budget_s:
            stop_reason = "opt_wall_clock_cap"
            break

        # Solve B p = -g_int via eigendecomposition (guarantees pure descent in internal space)
        evals, evecs = np.linalg.eigh(0.5 * (B + B.T))
        evals = np.maximum(evals, 1e-4)
        p_mw = -(evecs @ ((evecs.T @ g_int) / evals))
        p_mw = _project_internal(p_mw, x_cur, masses)
        p_norm = float(np.linalg.norm(p_mw))
        if p_norm < 1e-8:
            stop_reason = "tiny_step"
            break

        # Cap arc length to stay on reaction valley early, widen gently once approaching basin
        base_cap = maxstep_mw_valley if s_arc < 2.2 else maxstep_mw_basin
        cap = max(0.02, base_cap * trust_scale)
        # On step 1 keep gentle cap so we don't jump far off the saddle
        if step == 1:
            cap = min(cap, 0.10)
        if p_norm > cap:
            p_mw = p_mw * (cap / p_norm)
            p_norm = cap

        g_norm = float(np.linalg.norm(g_int))
        cos_neg_g = float(np.dot(p_mw / max(p_norm, 1e-12), -g_int / max(g_norm, 1e-12)))
        if cos_neg_g < 0.05:
            # Reset ill-conditioned Hessian gently toward steepest descent
            B = np.eye(dim, dtype=float) * float(init_hess_diag)
            p_mw = -(g_int / max(g_norm, 1e-12)) * min(0.06, cap)
            p_norm = float(np.linalg.norm(p_mw))
            cos_neg_g = 1.0

        q_cand = q_cur + p_mw
        x_cand = _x_from_q(q_cand, masses)
        x_cand = x_cand - qc.center_of_mass_ang(symbols, x_cand)
        q_cand = _q_from_x(x_cand, masses)

        try:
            e_cand, g_cand, dm_cand, _ = _energy_grad_dm(symbols, x_cand, charge=charge, spin=spin, dm0=dm_cur)
        except RuntimeError:
            trust_scale = max(0.15, trust_scale * 0.5)
            n_reject += 1
            consec_reject += 1
            if consec_reject >= 4:
                stop_reason = "scf_stall"
                break
            continue

        g_cand_int = _project_internal(_g_mw_from_g(g_cand, masses), x_cand, masses)
        # Always learn curvature from trial pair (even if rejected!) — kills stiff O-H bounce immediately
        s_vec = q_cand - q_cur
        y_vec = g_cand_int - g_int
        B = _bfgs_update_hess(B, s_vec, y_vec)

        dE_kcal = (e_cand - e_cur) * hr.HA_TO_KCAL_MOL
        cand_f, cand_rms = s4._forces_metrics(g_cand)

        # Allow tiny Lebedev-17 PCM noise (+0.03 kcal/mol) when close to minimum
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

        # Accept step
        consec_reject = 0
        actual_ds = float(np.linalg.norm(s_vec))
        s_arc += actual_ds
        q_cur, x_cur, e_cur, g_cur, dm_cur = q_cand, x_cand, e_cand, g_cand, dm_cand
        g_int = g_cand_int
        max_f, rms_f = cand_f, cand_rms
        last_irc_e = e_cur
        if e_cur <= best_e:
            best_e, best_x, best_g, best_f = e_cur, x_cur.copy(), g_cur.copy(), max_f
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
        if step <= 3 or step % 3 == 0 or max_f <= fmax_eV_A:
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
        if max_f <= fmax_eV_A:
            converged = True
            stop_reason = "converged_fmax"
            break

    # Verify best geometry has lowest energy
    if best_e < e_cur:
        x_cur, e_cur, g_cur, max_f = best_x, best_e, best_g, best_f

    _log(
        f"  [{name} mwIRC {branch_label}] OPT DONE reason={stop_reason} acc={len(trace)-1} "
        f"rej={n_reject} s_arc={s_arc:.2f} E={e_cur:.6f} (dE_TS={(e_cur-ts_energy_ha)*hr.HA_TO_KCAL_MOL:+.2f} kcal) "
        f"maxF={max_f:.4f} -> running EXACT analytical Hessian..."
    )

    # Exact analytical DF-B3LYP/def2-SVP Hessian ONLY if force is near convergence (saves ~2.5 min!)
    if max_f > max(fmax_eV_A * 2.5, 0.025):
        _log(
            f"  [{name} EP {branch_label}] maxF={max_f:.4f} > 0.025 -> skipping premature Hessian; "
            f"saving unconverged endpoint for *_finish stage."
        )
        trace_compact = [{k: v for k, v in row.items() if k != "coords_ang"} for row in trace]
        opt_stub = {
            "label": f"s4b_{name}_{branch_label}",
            "symbols": list(symbols),
            "coords_ang": [[round(float(z), 8) for z in row] for row in x_cur],
            "energy_ha": round(float(e_cur), 10),
            "charge": int(charge),
            "spin": int(spin),
            "xc": XC,
            "basis": OPT_BASIS,
            "df_auxbasis": DF_AUXBASIS,
            "solvent_model": SOLVENT_MODEL,
            "eps": float(EPS_298),
            "grid_level": int(OPT_GRID_LEVEL),
            "lebedev_order": int(LEBEDEV_ORDER),
            "symmetry": False,
            "converged": False,
            "converged_fmax_0p008": False,
            "hessian_verified": False,
            "n_steps": len(trace) - 1,
            "max_force_eV_A": round(float(max_f), 6),
            "rms_force_eV_A": round(float(rms_f), 6),
            "n_imag": None,
            "freqs_cm1": None,
        }
        payload = {
            "ts_name": name,
            "branch": branch_label,
            "sign": float(sign),
            "integrator": "mass_weighted_damped_BFGS_IRC_with_EckartProj",
            "delta_s0_bohr_amu12": float(delta_s0),
            "step0_dE_vs_TS_kcal_mol": round(dE_step0_kcal, 5),
            "step0_dE_harmonic_pred_kcal_mol": round(dE_harm_step0_kcal, 5),
            "step0_closure_minus_harmonic_kcal_mol": round(dE_step0_kcal - dE_harm_step0_kcal, 5),
            "step0_grad_dot_dir_ha_bohr_amu12": round(grad_proj_sign, 6),
            "stop_reason": stop_reason,
            "n_accepted_steps": len(trace) - 1,
            "n_rejected_steps": int(n_reject),
            "total_arc_bohr_amu12": round(s_arc, 4),
            "fmax_target_eV_A": fmax_eV_A,
            "dE_endpoint_minus_TS_svp_kcal_mol": round((e_cur - ts_energy_ha) * hr.HA_TO_KCAL_MOL, 4),
            "fragments": s4._connected_fragments(symbols, x_cur),
            "bonds": s4._bond_list_str(symbols, x_cur),
            "key_distances_A": s4._key_distances(symbols, x_cur, dist_pairs),
            "stationary": opt_stub,
            "trace": trace_compact,
            "wall_s": round(time.time() - t0, 2),
        }
        out_path = CKPT_DIR / f"s4b_irc_{name}_{branch_label}.json"
        _save_json(out_path, payload)
        if partial_path.exists():
            partial_path.unlink(missing_ok=True)
        return payload

    with pcm_env():
        e_h, g_h, hess, mf_h = hr.compute_analytical_hessian(
            symbols, x_cur, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm_cur,
        )
    H_2d = qc.hess_4d_to_2d(hess)
    ha = hr.harmonic_analysis(symbols, x_cur, H_2d, masses_amu=masses)
    max_f_h, rms_f_h = s4._forces_metrics(g_h)
    dip_mag, dip_vec = qc.com_dipole_debye(mf_h, symbols, x_cur)

    opt_rec = {
        "label": f"s4b_{name}_{branch_label}",
        "symbols": list(symbols),
        "coords_ang": x_cur,
        "energy_ha": float(e_h),
        "charge": int(charge),
        "spin": int(spin),
        "xc": XC,
        "basis": OPT_BASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL),
        "lebedev_order": int(LEBEDEV_ORDER),
        "converged": bool(max_f_h <= max(fmax_eV_A * 1.5, 0.012)),
        "converged_fmax_0p008": bool(max_f_h <= fmax_eV_A),
        "hessian_verified": True,
        "n_steps": len(trace) - 1,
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

    sp_78 = _sp_calc(symbols, x_cur, SP_BASIS, charge, spin, eps=EPS_298)
    sp_60 = _sp_calc(symbols, x_cur, SP_BASIS, charge, spin, eps=EPS_353)
    tx = s4._native_thermo_crosscheck(opt_rec, T_K=298.15, P_atm=1.0, rot_sym=1)
    dists = s4._key_distances(symbols, x_cur, dist_pairs)
    frags = s4._connected_fragments(symbols, x_cur)
    bonds = s4._bond_list_str(symbols, x_cur)

    trace_compact = [{k: v for k, v in row.items() if k != "coords_ang"} for row in trace]

    payload = {
        "ts_name": name,
        "branch": branch_label,
        "sign": float(sign),
        "integrator": "mass_weighted_damped_BFGS_IRC_with_EckartProj",
        "prior_eulerpc_note": (
            "Raw explicit EulerPC (s=0.03-0.12) oscillated across the stiff O-H stretch wall "
            "(cos=-0.96); step0 closure matched harmonic curvature to 0.0001 kcal/mol."
        ),
        "delta_s0_bohr_amu12": float(delta_s0),
        "step0_dE_vs_TS_kcal_mol": round(dE_step0_kcal, 5),
        "step0_dE_harmonic_pred_kcal_mol": round(dE_harm_step0_kcal, 5),
        "step0_closure_minus_harmonic_kcal_mol": round(dE_step0_kcal - dE_harm_step0_kcal, 5),
        "step0_grad_dot_dir_ha_bohr_amu12": round(grad_proj_sign, 6),
        "stop_reason": stop_reason,
        "n_accepted_steps": len(trace) - 1,
        "n_rejected_steps": int(n_reject),
        "total_arc_bohr_amu12": round(s_arc, 4),
        "fmax_target_eV_A": fmax_eV_A,
        "dE_endpoint_minus_TS_svp_kcal_mol": round((e_h - ts_energy_ha) * hr.HA_TO_KCAL_MOL, 4),
        "fragments": frags,
        "bonds": bonds,
        "key_distances_A": dists,
        "sp_tzvp_78": sp_78,
        "sp_tzvp_60": sp_60,
        "native_thermo_crosscheck_298K": tx,
        "stationary": s4._serialize_stationary(opt_rec, include_imag_mode=False),
        "trace": trace_compact,
        "wall_s": round(time.time() - t0, 2),
    }
    out_path = CKPT_DIR / f"s4b_irc_{name}_{branch_label}.json"
    _save_json(out_path, payload)
    if partial_path.exists():
        partial_path.unlink(missing_ok=True)
    _log(
        f"  [{name} EP {branch_label}] SAVED {out_path.name} E_svp={e_h:.6f} E_tzvp78={sp_78['energy_ha']:.6f} "
        f"N_imag={opt_rec['n_imag']} f0={opt_rec['freqs_cm1'][0]:.1f} maxF={max_f_h:.4f} "
        f"dip_COM={dip_mag:.3f}D frags={frags} dist={dists} ({payload['wall_s']:.1f}s)"
    )
    return payload


def _diagnose_r11_identity(ep: Dict[str, Any]) -> str:
    d = ep["key_distances_A"]
    frags = ep["fragments"]
    dip = float(ep["stationary"]["dipole_com_debye"])
    if d["C0_C4_A"] < 1.65 and d["O1_H6_A"] < 1.15:
        return "HOCH2CN (glycolonitrile, covalent C-C formed)"
    if d["O1_H6_A"] < 1.15 and d["C4_H6_A"] > 1.8 and d["C0_C4_A"] > 2.2:
        return f"CH2OH+...CN- ion pair / zwitterionic complex (C-C={d['C0_C4_A']:.2f} A, O-H={d['O1_H6_A']:.2f} A, mu={dip:.2f} D)"
    if d["C4_H6_A"] < 1.25 and d["C0_C4_A"] > 2.2:
        return f"CH2O...HCN neutral encounter complex (C-C={d['C0_C4_A']:.2f} A, C-H={d['C4_H6_A']:.2f} A, mu={dip:.2f} D)"
    if d["N5_H6_A"] < 1.25 and d["C0_C4_A"] > 2.2:
        return f"CH2O...HNC neutral encounter complex (C-C={d['C0_C4_A']:.2f} A, N-H={d['N5_H6_A']:.2f} A, mu={dip:.2f} D)"
    if d["C0_C4_A"] < 1.65 and d["C4_H6_A"] < 1.25:
        return "C-C bonded unusual tautomer/carbene"
    return f"other ({'+'.join(frags)}, C-C={d['C0_C4_A']:.2f} A, O-H={d['O1_H6_A']:.2f} A, C-H={d['C4_H6_A']:.2f} A, N-H={d['N5_H6_A']:.2f} A)"


def _diagnose_r08_identity(ep: Dict[str, Any]) -> str:
    d = ep["key_distances_A"]
    if d["O4_H5_A"] < 1.20 and d["N2_H8_A"] > 1.50 and d["O6_H8_A"] < 1.20:
        return "HN=CHOH...H2O (imidic acid complex)"
    if d["N2_H8_A"] < 1.20 and d["O4_H5_A"] > 1.50 and d["O6_H5_A"] < 1.20:
        return "HCONH2...H2O (formamide complex)"
    return (
        f"other (C-N={d['C0_N2_A']:.2f}, C-O={d['C0_O4_A']:.2f}, "
        f"O4-H5={d['O4_H5_A']:.2f}, N2-H8={d['N2_H8_A']:.2f})"
    )


def _load_r11_ts_mode() -> Tuple[Dict[str, Any], List[str], np.ndarray, float, float, np.ndarray, float]:
    ckpt = _load_json(TS_R11_CKPT)
    symbols = list(ckpt["symbols"])
    ts_coords = np.asarray(ckpt["coords_ang"], dtype=float)
    ts_coords = ts_coords - qc.center_of_mass_ang(symbols, ts_coords)
    ts_energy = float(ckpt["energy_ha"])
    ts_nu0 = float(ckpt["imag_freq_cm1"])
    masses = hr.get_masses_amu(symbols)
    v_cart = np.asarray(ckpt["imag_mode_cart"], dtype=float).reshape(len(symbols), 3)
    v_mw = (np.sqrt(masses)[:, None] * v_cart).reshape(-1)
    v_mw /= np.linalg.norm(v_mw)
    v_mw_ckpt = np.asarray(ckpt["imag_mode_mw"], dtype=float).reshape(-1)
    v_mw_ckpt /= np.linalg.norm(v_mw_ckpt)
    dot = float(np.dot(v_mw, v_mw_ckpt))
    if dot < 0:
        v_mw = -v_mw
        dot = -dot
    v_mw = _project_internal(v_mw, ts_coords, masses)
    v_mw /= np.linalg.norm(v_mw)
    return ckpt, symbols, ts_coords, ts_energy, ts_nu0, v_mw, dot


def _update_output_json(section: str, data: Dict[str, Any]) -> None:
    if OUTPUT_JSON.exists():
        out = _load_json(OUTPUT_JSON)
    else:
        out = {
            "schema_version": "rung4_s4b_r11_irc_and_taut_v2",
            "worker": "SME-3B_prebiotic_tar_chemist",
            "run_id": "exp22_rung4_self_copying_loop_marathon",
            "sprint": "sprint1_continuation",
            "method_opt": f"DF-{XC}/{OPT_BASIS} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL})",
            "method_sp": f"DF-{XC}/{SP_BASIS} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298} & {EPS_353}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL})",
            "symmetry": False,
            "threads": 1,
            "fmax_endpoint_eV_A": ENDPOINT_FMAX_EV_A,
            "fmax_ts_eV_A": TS_FMAX_EV_A,
            "TS_R11_strecker_uncat": None,
            "TS_R08_taut": None,
        }
    out[section] = data
    out["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_json(OUTPUT_JSON, out)


def _compute_combined_thermo_summary(
    symbols: Sequence[str],
    ts_ckpt: Dict[str, Any],
    ts_sp_78: Dict[str, Any],
    ts_sp_60: Dict[str, Any],
    ep_plus: Dict[str, Any],
    ep_minus: Dict[str, Any],
) -> Dict[str, Any]:
    e_ts_svp = float(ts_ckpt["energy_ha"])
    e_p_svp = float(ep_plus["stationary"]["energy_ha"])
    e_m_svp = float(ep_minus["stationary"]["energy_ha"])
    e_ts_78 = float(ts_sp_78["energy_ha"])
    e_p_78 = float(ep_plus["sp_tzvp_78"]["energy_ha"])
    e_m_78 = float(ep_minus["sp_tzvp_78"]["energy_ha"])
    e_ts_60 = float(ts_sp_60["energy_ha"])
    e_p_60 = float(ep_plus["sp_tzvp_60"]["energy_ha"])
    e_m_60 = float(ep_minus["sp_tzvp_60"]["energy_ha"])

    c_p = np.asarray(ep_plus["stationary"]["coords_ang"], dtype=float)
    c_m = np.asarray(ep_minus["stationary"]["coords_ang"], dtype=float)
    sig_p = hr.covalent_bond_signature(symbols, c_p)
    sig_m = hr.covalent_bond_signature(symbols, c_m)
    rmsd = hr.sorted_element_distance_rmsd(symbols, c_p, c_m)
    both_min = (ep_plus["stationary"]["n_imag"] == 0) and (ep_minus["stationary"]["n_imag"] == 0)
    distinct = (sig_p != sig_m) or (rmsd > 0.20)
    bond_change = sig_p != sig_m

    dE_p_svp = (e_ts_svp - e_p_svp) * hr.HA_TO_KCAL_MOL
    dE_m_svp = (e_ts_svp - e_m_svp) * hr.HA_TO_KCAL_MOL
    dE_p_78 = (e_ts_78 - e_p_78) * hr.HA_TO_KCAL_MOL
    dE_m_78 = (e_ts_78 - e_m_78) * hr.HA_TO_KCAL_MOL
    dE_p_60 = (e_ts_60 - e_p_60) * hr.HA_TO_KCAL_MOL
    dE_m_60 = (e_ts_60 - e_m_60) * hr.HA_TO_KCAL_MOL

    # RRHO thermo at 298.15 K using stored harmonic frequencies & inertia (from checkpoint)
    g_ts_svp_298 = ts_ckpt.get("native_thermo_crosscheck_298K", {}).get("G_custom_hr_1atm_ha")
    g_p_svp_298 = ep_plus.get("native_thermo_crosscheck_298K", {}).get("G_custom_hr_1atm_ha")
    g_m_svp_298 = ep_minus.get("native_thermo_crosscheck_298K", {}).get("G_custom_hr_1atm_ha")
    dG_p_tzvp_298 = None
    dG_m_tzvp_298 = None
    dG_rxn_tzvp_298 = None
    if g_ts_svp_298 is not None and g_p_svp_298 is not None and g_m_svp_298 is not None:
        # G(TZVP, 78.4) = G(SVP, 78.4) + [E(TZVP, 78.4) - E(SVP, 78.4)] (identical RRHO thermal corr)
        g_ts_78 = float(g_ts_svp_298) + (e_ts_78 - e_ts_svp)
        g_p_78 = float(g_p_svp_298) + (e_p_78 - e_p_svp)
        g_m_78 = float(g_m_svp_298) + (e_m_78 - e_m_svp)
        dG_p_tzvp_298 = round((g_ts_78 - g_p_78) * hr.HA_TO_KCAL_MOL, 4)
        dG_m_tzvp_298 = round((g_ts_78 - g_m_78) * hr.HA_TO_KCAL_MOL, 4)
        dG_rxn_tzvp_298 = round((g_m_78 - g_p_78) * hr.HA_TO_KCAL_MOL, 4)

    nu_im = float(ts_ckpt["imag_freq_cm1"])
    x_u = (hr.H_J_S * abs(nu_im) * 2.99792458e10) / (hr.KB_J_K * 298.15)
    kappa_w = 1.0 + (x_u ** 2) / 24.0

    return {
        "both_endpoints_minima": bool(both_min),
        "endpoints_distinct": bool(distinct),
        "covalent_bond_change": bool(bond_change),
        "sorted_elem_dist_rmsd_A": round(float(rmsd), 4),
        "plus_fragments": ep_plus["fragments"],
        "minus_fragments": ep_minus["fragments"],
        "plus_bonds": ep_plus["bonds"],
        "minus_bonds": ep_minus["bonds"],
        "plus_distances_A": ep_plus["key_distances_A"],
        "minus_distances_A": ep_minus["key_distances_A"],
        "plus_dipole_com_debye": round(float(ep_plus["stationary"]["dipole_com_debye"]), 4),
        "minus_dipole_com_debye": round(float(ep_minus["stationary"]["dipole_com_debye"]), 4),
        "barrier_TS_minus_plus_svp_kcal_mol": round(dE_p_svp, 4),
        "barrier_TS_minus_minus_svp_kcal_mol": round(dE_m_svp, 4),
        "barrier_TS_minus_plus_tzvp_78_kcal_mol": round(dE_p_78, 4),
        "barrier_TS_minus_minus_tzvp_78_kcal_mol": round(dE_m_78, 4),
        "barrier_TS_minus_plus_tzvp_60_kcal_mol": round(dE_p_60, 4),
        "barrier_TS_minus_minus_tzvp_60_kcal_mol": round(dE_m_60, 4),
        "dE_minus_minus_plus_svp_kcal_mol": round((e_m_svp - e_p_svp) * hr.HA_TO_KCAL_MOL, 4),
        "dE_minus_minus_plus_tzvp_78_kcal_mol": round((e_m_78 - e_p_78) * hr.HA_TO_KCAL_MOL, 4),
        "basis_jump_plus_kcal_mol": round(dE_p_78 - dE_p_svp, 4),
        "basis_jump_minus_kcal_mol": round(dE_m_78 - dE_m_svp, 4),
        "dG_dag_TS_minus_plus_tzvp_298K_kcal_mol": dG_p_tzvp_298,
        "dG_dag_TS_minus_minus_tzvp_298K_kcal_mol": dG_m_tzvp_298,
        "dG_minus_minus_plus_tzvp_298K_kcal_mol": dG_rxn_tzvp_298,
        "kappa_wigner_298K": round(kappa_w, 4),
        "step0_closure_plus_kcal_mol": ep_plus["step0_dE_vs_TS_kcal_mol"],
        "step0_closure_minus_kcal_mol": ep_minus["step0_dE_vs_TS_kcal_mol"],
        "step0_vs_harm_plus_kcal_mol": ep_plus["step0_closure_minus_harmonic_kcal_mol"],
        "step0_vs_harm_minus_kcal_mol": ep_minus["step0_closure_minus_harmonic_kcal_mol"],
        "irc_verified": bool(both_min and distinct),
    }


def stage_r11_branch(branch_label: str) -> None:
    sign = +1.0 if branch_label == "plus" else -1.0
    ckpt, symbols, ts_coords, ts_energy, ts_nu0, v_mw, mode_dot = _load_r11_ts_mode()
    _log(f"=== STAGE r11_{branch_label}: TS_R11 mw-BFGS IRC (E_ckpt={ts_energy:.8f}, nu*={ts_nu0:.2f}, dot={mode_dot:.6f}) ===")
    _run_mw_bfgs_irc_and_opt(
        "TS_R11_strecker_uncat", branch_label, sign, symbols, ts_coords, ts_energy, ts_nu0,
        v_mw, R11_DIST_PAIRS, charge=int(ckpt["charge"]), spin=int(ckpt["spin"]),
        delta_s0=0.08, maxstep_mw_valley=0.18, maxstep_mw_basin=0.50,
        init_hess_diag=0.08, fmax_eV_A=ENDPOINT_FMAX_EV_A, max_steps=50, opt_budget_s=360.0,
    )


def stage_hess_endpoint(ts_name: str, branch_label: str, dist_pairs: Sequence[Tuple[int, int]], ts_ckpt_path: Path) -> None:
    """Compute ONLY exact analytical DF-B3LYP/def2-SVP Hessian + COM dipole + TZVP SP on saved endpoint (~2.5 min)."""
    t0 = time.time()
    ep_path = CKPT_DIR / f"s4b_irc_{ts_name}_{branch_label}.json"
    ep = _load_json(ep_path)
    ts_ckpt = _load_json(ts_ckpt_path)
    ts_energy = float(ts_ckpt["energy_ha"])
    symbols = list(ep["stationary"]["symbols"])
    charge = int(ep["stationary"]["charge"])
    spin = int(ep["stationary"]["spin"])
    x_cur = np.asarray(ep["stationary"]["coords_ang"], dtype=float)
    x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
    masses = hr.get_masses_amu(symbols)
    _log(f"=== STAGE hess {ts_name}_{branch_label}: E_prev={ep['stationary']['energy_ha']:.6f} maxF_prev={ep['stationary']['max_force_eV_A']:.4f} ===")
    with pcm_env():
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
        "label": f"s4b_{ts_name}_{branch_label}",
        "symbols": list(symbols),
        "coords_ang": x_cur,
        "energy_ha": float(e_h),
        "charge": charge, "spin": spin, "xc": XC, "basis": OPT_BASIS,
        "solvent_model": SOLVENT_MODEL, "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL), "lebedev_order": int(LEBEDEV_ORDER),
        "converged": bool(max_f_h <= max(ENDPOINT_FMAX_EV_A * 1.5, 0.012)),
        "converged_fmax_0p008": bool(max_f_h <= ENDPOINT_FMAX_EV_A),
        "n_steps": int(ep.get("n_accepted_steps", 0)),
        "max_force_eV_A": max_f_h, "rms_force_eV_A": rms_f_h,
        "dipole_debye": dip_mag, "dipole_com_debye": dip_mag, "dipole_com_vec_debye": dip_vec,
        "hessian_ha_bohr2": H_2d, "freqs_cm1": ha["freqs_cm1"],
        "n_imag": int(ha["n_imag"]), "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "is_linear": bool(ha["is_linear"]), "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "wall_s": round(time.time() - t0, 2),
    }
    sp_78 = _sp_calc(symbols, x_cur, SP_BASIS, charge, spin, eps=EPS_298)
    sp_60 = _sp_calc(symbols, x_cur, SP_BASIS, charge, spin, eps=EPS_353)
    tx = s4._native_thermo_crosscheck(opt_rec, T_K=298.15, P_atm=1.0, rot_sym=1)
    st_ser = s4._serialize_stationary(opt_rec, include_imag_mode=False)
    st_ser["hessian_verified"] = True
    st_ser["converged_fmax_0p008"] = bool(max_f_h <= ENDPOINT_FMAX_EV_A)
    ep["dE_endpoint_minus_TS_svp_kcal_mol"] = round((e_h - ts_energy) * hr.HA_TO_KCAL_MOL, 4)
    ep["fragments"] = s4._connected_fragments(symbols, x_cur)
    ep["bonds"] = s4._bond_list_str(symbols, x_cur)
    ep["key_distances_A"] = s4._key_distances(symbols, x_cur, dist_pairs)
    ep["sp_tzvp_78"] = sp_78
    ep["sp_tzvp_60"] = sp_60
    ep["native_thermo_crosscheck_298K"] = tx
    ep["stationary"] = st_ser
    ep["wall_s"] = round(float(ep.get("wall_s", 0.0)) + (time.time() - t0), 2)
    _save_json(ep_path, ep)
    _log(
        f"  [{ts_name} HESS {branch_label}] SAVED E_svp={e_h:.6f} E_tzvp78={sp_78['energy_ha']:.6f} "
        f"N_imag={opt_rec['n_imag']} f0={opt_rec['freqs_cm1'][0]:.1f} maxF={max_f_h:.4f} "
        f"dip_COM={dip_mag:.3f}D frags={ep['fragments']} dist={ep['key_distances_A']} ({time.time()-t0:.1f}s)"
    )


def stage_finish_endpoint(ts_name: str, branch_label: str, dist_pairs: Sequence[Tuple[int, int]], ts_ckpt_path: Path) -> None:
    """Finish optimizing an IRC endpoint using live-checkpointing mw-BFGS (280s cap) -> fmax=0.008 eV/A."""
    t0 = time.time()
    ep_path = CKPT_DIR / f"s4b_irc_{ts_name}_{branch_label}.json"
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
    q_cur = _q_from_x(x_cur, masses)
    _log(
        f"=== STAGE finish {ts_name}_{branch_label}: start E={ep['stationary']['energy_ha']:.6f} "
        f"maxF={ep['stationary']['max_force_eV_A']:.4f} -> fmax={ENDPOINT_FMAX_EV_A} eV/A (280s cap, live ckpt) ==="
    )
    e_cur, g_cur, dm_cur, _ = _energy_grad_dm(symbols, x_cur, charge=charge, spin=spin)
    g_int = _project_internal(_g_mw_from_g(g_cur, masses), x_cur, masses)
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

    for step in range(1, 36):
        if max_f <= ENDPOINT_FMAX_EV_A:
            stop_reason = "converged_fmax"
            break
        if (time.time() - t0) >= 280.0:
            stop_reason = "fin_wall_clock_cap"
            break
        evals, evecs = np.linalg.eigh(0.5 * (B + B.T))
        evals = np.maximum(evals, 1e-4)
        p_mw = _project_internal(-(evecs @ ((evecs.T @ g_int) / evals)), x_cur, masses)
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
        x_c = _x_from_q(q_c, masses)
        x_c = x_c - qc.center_of_mass_ang(symbols, x_c)
        q_c = _q_from_x(x_c, masses)
        e_c, g_c, dm_c, _ = _energy_grad_dm(symbols, x_c, charge=charge, spin=spin, dm0=dm_cur)
        g_c_int = _project_internal(_g_mw_from_g(g_c, masses), x_c, masses)
        B = _bfgs_update_hess(B, q_c - q_cur, g_c_int - g_int)
        tol_up = 5e-5 if max_f < 0.03 else 2e-5
        cf, crms = s4._forces_metrics(g_c)
        if e_c > e_cur + tol_up:
            n_rej += 1
            consec_rej += 1
            trust_scale = max(0.10, trust_scale * 0.5)
            _log(f"  [{ts_name} fin {branch_label} #{step}] REJ dE={(e_c-e_cur)*hr.HA_TO_KCAL_MOL:+.3f} candF={cf:.4f} trust={trust_scale:.2f}")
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
                f"  [{ts_name} fin {branch_label} #{step}] E={e_cur:.6f} (dE={dE:+.3f}) "
                f"maxF={max_f:.4f} dist={s4._key_distances(symbols, x_cur, dist_pairs)}"
            )
            _flush("in_progress")

    _flush(stop_reason)
    _log(
        f"  [{ts_name} fin {branch_label}] SAVED reason={stop_reason} acc={n_acc} rej={n_rej} "
        f"E={e_cur:.6f} maxF={max_f:.4f} dist={ep['key_distances_A']}"
    )
    if max_f <= max(ENDPOINT_FMAX_EV_A * 2.5, 0.025) and (time.time() - t0) < 330.0:
        stage_hess_endpoint(ts_name, branch_label, dist_pairs, ts_ckpt_path)


def stage_r11_combine() -> None:
    _log("=== STAGE r11_combine ===")
    ckpt, symbols, ts_coords, _ts_e, _ts_nu, _vmw, mode_dot = _load_r11_ts_mode()
    ep_plus = _load_json(CKPT_DIR / "s4b_irc_TS_R11_strecker_uncat_plus.json")
    ep_minus = _load_json(CKPT_DIR / "s4b_irc_TS_R11_strecker_uncat_minus.json")
    sp_ts_78 = _sp_calc(symbols, ts_coords, SP_BASIS, int(ckpt["charge"]), int(ckpt["spin"]), eps=EPS_298)
    sp_ts_60 = _sp_calc(symbols, ts_coords, SP_BASIS, int(ckpt["charge"]), int(ckpt["spin"]), eps=EPS_353)
    summary = _compute_combined_thermo_summary(symbols, ckpt, sp_ts_78, sp_ts_60, ep_plus, ep_minus)
    id_p = _diagnose_r11_identity(ep_plus)
    id_m = _diagnose_r11_identity(ep_minus)
    summary["plus_identity"] = id_p
    summary["minus_identity"] = id_m
    all_low = (id_p + " | " + id_m).lower()
    summary["connects_CH2O_HCN_to_HOCH2CN_directly"] = ("ch2o...hcn" in all_low) and ("hoch2cn" in all_low)
    summary["connects_via_zwitterion_or_ion_pair"] = ("ion pair" in all_low) or ("zwitterion" in all_low)

    block = {
        "name": "TS_R11_strecker_uncat",
        "source_checkpoint": str(TS_R11_CKPT.relative_to(REPO_ROOT)),
        "ts_hessian_recomputed": False,
        "ts_checkpoint_summary": {
            "energy_ha": ckpt["energy_ha"],
            "max_force_eV_A": ckpt["max_force_eV_A"],
            "rms_force_eV_A": ckpt["rms_force_eV_A"],
            "dipole_com_debye": ckpt["dipole_com_debye"],
            "n_imag": ckpt["n_imag"],
            "imag_freq_cm1": ckpt["imag_freq_cm1"],
            "imag_mode_cart_vs_mw_dot": round(mode_dot, 8),
            "key_distances_A": ckpt["key_distances_A"],
            "sp_tzvp_78": sp_ts_78,
            "sp_tzvp_60": sp_ts_60,
        },
        "endpoints": {
            "plus": {
                "identity": id_p,
                "checkpoint": "results/rung4_self_copying_loop/checkpoints/s4b_irc_TS_R11_strecker_uncat_plus.json",
                **{k: ep_plus[k] for k in ("integrator", "stop_reason", "n_accepted_steps", "n_rejected_steps",
                                           "total_arc_bohr_amu12", "step0_dE_vs_TS_kcal_mol",
                                           "step0_dE_harmonic_pred_kcal_mol", "step0_closure_minus_harmonic_kcal_mol",
                                           "dE_endpoint_minus_TS_svp_kcal_mol", "fragments", "bonds",
                                           "key_distances_A", "sp_tzvp_78", "sp_tzvp_60",
                                           "native_thermo_crosscheck_298K", "stationary", "wall_s")},
            },
            "minus": {
                "identity": id_m,
                "checkpoint": "results/rung4_self_copying_loop/checkpoints/s4b_irc_TS_R11_strecker_uncat_minus.json",
                **{k: ep_minus[k] for k in ("integrator", "stop_reason", "n_accepted_steps", "n_rejected_steps",
                                            "total_arc_bohr_amu12", "step0_dE_vs_TS_kcal_mol",
                                            "step0_dE_harmonic_pred_kcal_mol", "step0_closure_minus_harmonic_kcal_mol",
                                            "dE_endpoint_minus_TS_svp_kcal_mol", "fragments", "bonds",
                                            "key_distances_A", "sp_tzvp_78", "sp_tzvp_60",
                                            "native_thermo_crosscheck_298K", "stationary", "wall_s")},
            },
        },
        "closure_and_connectivity": summary,
    }
    _update_output_json("TS_R11_strecker_uncat", block)
    _log(f"[r11_combine] plus='{id_p}' | minus='{id_m}' | irc_verified={summary['irc_verified']} | dE_tz78(+/-)={summary['barrier_TS_minus_plus_tzvp_78_kcal_mol']}/{summary['barrier_TS_minus_minus_tzvp_78_kcal_mol']}")


def stage_r08_ts() -> None:
    _log("=== STAGE r08_ts: TS_R08_taut (9 atoms) RHF/3-21G PCM seed + DF-B3LYP P-RFO + Hessian + TZVP SP ===")
    s4.RUN_START = RUN_START
    s4.LOG_FILE = LOG_FILE
    seed_json = _load_json(SEED_R08_CKPT)
    symbols = list(seed_json["symbols"])
    charge = int(seed_json["charge"])
    spin = int(seed_json["spin"])
    seed_coords = np.asarray(seed_json["coords_ang"], dtype=float)

    seed = s4._compute_hf_pcm_seed_hessian(symbols, seed_coords, basis="3-21G", charge=charge, spin=spin, eps=EPS_298)
    hf_seed = s4._polish_hf_pcm_saddle(
        "TS_R08_taut", symbols, seed, charge=charge, spin=spin, eps=EPS_298, max_steps=14, fmax_eV_A=0.05
    )
    _save_json(
        CKPT_DIR / "s4b_seed_TS_R08_taut_hf321g_pcm_polished.json",
        {
            "name": "TS_R08_taut",
            "method": f"RHF/3-21G + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER})",
            "symbols": list(symbols),
            "charge": charge,
            "spin": spin,
            "energy_ha": round(float(hf_seed["energy_ha"]), 10),
            "coords_ang": [[round(float(x), 8) for x in row] for row in hf_seed["coords_ang"]],
            "n_imag": int(hf_seed["n_imag"]),
            "imag_freq_cm1": round(float(hf_seed["freqs_cm1"][0]), 2),
            "freqs_cm1_low4": [round(float(x), 2) for x in hf_seed["freqs_cm1"][:4]],
            "max_force_eV_A": round(float(hf_seed["max_force_eV_A"]), 5),
            "key_distances_A": s4._key_distances(symbols, hf_seed["coords_ang"], R08_DIST_PAIRS),
            "imag_mode_cart": s4._normalize_cart_mode(hf_seed["imag_mode_cart"], len(symbols)),
            "wall_s": hf_seed["wall_s"],
        },
    )

    prfo_deadline = time.time() + 190.0
    ts_res = s4._optimize_ts_prfo(
        "TS_R08_taut", symbols, hf_seed["coords_ang"], hf_seed["hessian_ha_bohr2"],
        prev_mode_mw=hf_seed["imag_mode_mw"], charge=charge, spin=spin,
        max_steps=18, init_trust_A=0.06,
        tight_fmax_eV_A=TS_FMAX_EV_A, tight_rms_eV_A=0.012, accept_fmax_eV_A=TS_FMAX_EV_A,
        hess_refresh_every=999, imag_freq_ceiling_cm1=-50.0,
        deadline_epoch=prfo_deadline,
    )

    imag_mw = np.asarray(ts_res["imag_mode_mw"], dtype=float).reshape(len(symbols), 3)
    mw2 = np.sum(imag_mw ** 2, axis=1)
    part_mw2 = {f"{symbols[i]}{i}": round(float(mw2[i]), 4) for i in range(len(symbols))}
    tx_ts = s4._native_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    spin_bal = qc.verify_reaction_spin_balance([0, 0], 0, [0, 0])
    ts_ckpt_data = s4._serialize_stationary(ts_res, include_imag_mode=True)
    ts_ckpt_data["key_distances_A"] = s4._key_distances(symbols, ts_res["coords_ang"], R08_DIST_PAIRS)
    ts_ckpt_data["imag_mode_participation_mw2"] = part_mw2
    ts_ckpt_data["native_thermo_crosscheck_298K"] = tx_ts
    ts_ckpt_data["spin_balance"] = spin_bal
    ts_ckpt_data["ts_verified"] = bool(ts_res["ts_verified"])
    ts_ckpt_data["max_force_target_eV_A"] = TS_FMAX_EV_A

    sp_ts_78 = _sp_calc(symbols, ts_res["coords_ang"], SP_BASIS, charge, spin, eps=EPS_298)
    sp_ts_60 = _sp_calc(symbols, ts_res["coords_ang"], SP_BASIS, charge, spin, eps=EPS_353)
    ts_ckpt_data["sp_tzvp_78"] = sp_ts_78
    ts_ckpt_data["sp_tzvp_60"] = sp_ts_60
    _save_json(TS_R08_CKPT, ts_ckpt_data)

    block = {
        "name": "TS_R08_taut",
        "equation": "HN=CHOH + H2O -> HCONH2 + H2O (6-ring water-assisted proton relay)",
        "source_seed_checkpoint": str(SEED_R08_CKPT.relative_to(REPO_ROOT)),
        "ts_checkpoint": str(TS_R08_CKPT.relative_to(REPO_ROOT)),
        "hf321g_pcm_polished_seed": {
            "energy_ha": round(float(hf_seed["energy_ha"]), 8),
            "n_imag": int(hf_seed["n_imag"]),
            "imag_freq_cm1": round(float(hf_seed["freqs_cm1"][0]), 2),
            "max_force_eV_A": round(float(hf_seed["max_force_eV_A"]), 5),
            "key_distances_A": s4._key_distances(symbols, hf_seed["coords_ang"], R08_DIST_PAIRS),
            "wall_s": hf_seed["wall_s"],
        },
        "ts_verified": bool(ts_res["ts_verified"]),
        "ts_stationary": ts_ckpt_data,
        "ts_opt_history": ts_res.get("opt_history", []),
        "sp_tzvp_78": sp_ts_78,
        "sp_tzvp_60": sp_ts_60,
        "irc_verified": False,
        "irc_skipped_reason": "pending r08_plus/r08_minus stages" if ts_res["ts_verified"] else "TS failed gate",
    }
    _update_output_json("TS_R08_taut", block)
    _log(
        f"[r08_ts] verified={ts_res['ts_verified']} N_imag={ts_res['n_imag']} nu*={ts_res['imag_freq_cm1']:.2f} "
        f"maxF={ts_res['max_force_eV_A']:.4f} E_svp={ts_res['energy_ha']:.6f} E_tzvp78={sp_ts_78['energy_ha']:.6f}"
    )


def stage_r08_prfo() -> None:
    """RHF/3-21G PCM seed Hessian + Baker P-RFO in DF-B3LYP/def2-SVP to maxF<=0.015 (NO final DFT Hessian yet)."""
    t0 = time.time()
    s4.RUN_START = RUN_START
    s4.LOG_FILE = LOG_FILE
    seed_json = _load_json(SEED_R08_CKPT)
    symbols = list(seed_json["symbols"])
    charge = int(seed_json["charge"])
    spin = int(seed_json["spin"])
    masses = hr.get_masses_amu(symbols)
    seed_coords = np.asarray(seed_json["coords_ang"], dtype=float)

    pol_path = CKPT_DIR / "s4b_seed_TS_R08_taut_hf321g_pcm_polished.json"
    prfo_path = CKPT_DIR / "s4b_ts_TS_R08_taut_prfo.json"
    if prfo_path.exists():
        # Resume directly from previous P-RFO coords with a quick RHF/3-21G Hessian
        prev = _load_json(prfo_path)
        start_coords = np.asarray(prev["coords_ang"], dtype=float)
        _log(f"[r08_prfo] resuming from {prfo_path.name} (prev maxF={prev['max_force_eV_A']:.4f})")
        hf_seed = s4._compute_hf_pcm_seed_hessian(symbols, start_coords, basis="3-21G", charge=charge, spin=spin, eps=EPS_298)
    else:
        seed = s4._compute_hf_pcm_seed_hessian(symbols, seed_coords, basis="3-21G", charge=charge, spin=spin, eps=EPS_298)
        hf_seed = s4._polish_hf_pcm_saddle(
            "TS_R08_taut", symbols, seed, charge=charge, spin=spin, eps=EPS_298, max_steps=10, fmax_eV_A=0.05
        )
        _save_json(pol_path, {
            "name": "TS_R08_taut",
            "method": f"RHF/3-21G + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER})",
            "symbols": list(symbols), "charge": charge, "spin": spin,
            "energy_ha": round(float(hf_seed["energy_ha"]), 10),
            "coords_ang": [[round(float(x), 8) for x in row] for row in hf_seed["coords_ang"]],
            "n_imag": int(hf_seed["n_imag"]),
            "imag_freq_cm1": round(float(hf_seed["freqs_cm1"][0]), 2),
            "max_force_eV_A": round(float(hf_seed["max_force_eV_A"]), 5),
            "key_distances_A": s4._key_distances(symbols, hf_seed["coords_ang"], R08_DIST_PAIRS),
            "imag_mode_cart": s4._normalize_cart_mode(hf_seed["imag_mode_cart"], len(symbols)),
            "wall_s": hf_seed["wall_s"],
        })

    # Baker P-RFO + Bofill updates (live JSON checkpoint every step, zero final Hessian!)
    cur_coords = np.asarray(hf_seed["coords_ang"], dtype=float)
    cur_coords = cur_coords - qc.center_of_mass_ang(symbols, cur_coords)
    H_2d = hf_seed["hessian_ha_bohr2"].copy()
    mode_mw = hf_seed["imag_mode_mw"]
    trust_A = 0.06
    e_ha, grad, dm0, _ = _energy_grad_dm(symbols, cur_coords, charge=charge, spin=spin)
    best_f, best_rms = s4._forces_metrics(grad)
    best_state = (cur_coords.copy(), e_ha, grad.copy())
    history: List[Dict[str, Any]] = []
    deadline = t0 + 360.0

    for step in range(26):
        max_f, rms_f = s4._forces_metrics(grad)
        if max_f <= best_f:
            best_f, best_rms = max_f, rms_f
            best_state = (cur_coords.copy(), e_ha, grad.copy())
        history.append({
            "step": step, "energy_ha": round(float(e_ha), 8),
            "max_force_eV_A": round(max_f, 5), "rms_force_eV_A": round(rms_f, 5),
            "trust_A": round(trust_A, 4),
            "distances_A": s4._key_distances(symbols, cur_coords, R08_DIST_PAIRS),
        })
        _save_json(prfo_path, {
            "name": "TS_R08_taut", "symbols": list(symbols), "charge": charge, "spin": spin,
            "coords_ang": [[round(float(z), 8) for z in row] for row in best_state[0]],
            "energy_ha": round(float(best_state[1]), 10),
            "max_force_eV_A": round(best_f, 6), "rms_force_eV_A": round(best_rms, 6),
            "converged_fmax_0p015": bool(best_f <= TS_FMAX_EV_A),
            "key_distances_A": s4._key_distances(symbols, best_state[0], R08_DIST_PAIRS),
            "opt_history": history,
            "hf_seed_energy_ha": round(float(hf_seed["energy_ha"]), 10),
            "hf_seed_nu0_cm1": round(float(hf_seed["freqs_cm1"][0]), 2),
            "wall_s": round(time.time() - t0, 2),
        })
        _log(f"  [TS_R08_taut prfo#{step}] E={e_ha:.6f} maxF={max_f:.4f} rmsF={rms_f:.4f} trust={trust_A:.4f} dist={s4._key_distances(symbols, cur_coords, R08_DIST_PAIRS)}")
        if max_f <= TS_FMAX_EV_A:
            break
        if time.time() >= deadline:
            _log(f"  [TS_R08_taut prfo] hit 360s cap; best maxF={best_f:.4f}")
            break
        dx_ang, chosen_mode, _k, _ov, _nneg = hr.prfo_step(
            symbols, cur_coords, grad, H_2d, masses, prev_mode_mw=mode_mw, max_step_A=trust_A
        )
        if float(np.max(np.linalg.norm(dx_ang, axis=1))) < 1e-5:
            break
        cand = cur_coords + dx_ang
        cand = cand - qc.center_of_mass_ang(symbols, cand)
        try:
            e_new, grad_new, dm_new, _ = _energy_grad_dm(symbols, cand, charge=charge, spin=spin, dm0=dm0)
        except RuntimeError:
            trust_A = max(0.005, trust_A * 0.5)
            continue
        new_max_f, _ = s4._forces_metrics(grad_new)
        if abs(e_new - e_ha) > 0.025 or (new_max_f > max(0.30, 2.5 * max_f) and trust_A > 0.01):
            _log(f"  [TS_R08_taut prfo] REJ spike dE={e_new-e_ha:+.5f} maxF={new_max_f:.4f} -> halving trust")
            trust_A = max(0.005, trust_A * 0.5)
            continue
        dx_bohr = (cand - cur_coords).reshape(-1) * hr.ANG_TO_BOHR
        H_2d = hr.bofill_hessian_update(H_2d, dx_bohr, (grad_new - grad).reshape(-1))
        cur_coords, e_ha, grad, dm0, mode_mw = cand, e_new, grad_new, dm_new, chosen_mode
        trust_A = min(0.08, trust_A * 1.15) if new_max_f < max_f else max(0.005, trust_A * 0.6)
    _log(f"[r08_prfo] DONE best_maxF={best_f:.4f} E={best_state[1]:.6f} conv={best_f <= TS_FMAX_EV_A} ({time.time()-t0:.1f}s)")


def stage_r08_hess() -> None:
    """Compute exact DF-B3LYP/def2-SVP analytical Hessian on s4b_ts_TS_R08_taut_prfo.json + TZVP SPs (eps=78.4, 60.9)."""
    t0 = time.time()
    s4.RUN_START = RUN_START
    s4.LOG_FILE = LOG_FILE
    prfo_path = CKPT_DIR / "s4b_ts_TS_R08_taut_prfo.json"
    prfo = _load_json(prfo_path)
    symbols = list(prfo["symbols"])
    charge = int(prfo["charge"])
    spin = int(prfo["spin"])
    coords = np.asarray(prfo["coords_ang"], dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    masses = hr.get_masses_amu(symbols)
    _log(f"[r08_hess] running EXACT DF-B3LYP/def2-SVP analytical Hessian (N=9, prev maxF={prfo['max_force_eV_A']:.4f})...")
    with pcm_env():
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

    ts_res = {
        "label": "s4_TS_R08_taut", "symbols": symbols, "coords_ang": coords,
        "energy_ha": float(e_ha), "charge": charge, "spin": spin, "xc": XC, "basis": OPT_BASIS,
        "solvent_model": SOLVENT_MODEL, "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL), "lebedev_order": int(LEBEDEV_ORDER),
        "converged": bool(max_f <= TS_FMAX_EV_A), "n_steps": len(prfo.get("opt_history", [])),
        "max_force_eV_A": max_f, "rms_force_eV_A": rms_f,
        "dipole_debye": dip_mag, "dipole_com_debye": dip_mag, "dipole_com_vec_debye": dip_vec,
        "hessian_ha_bohr2": H_2d, "freqs_cm1": ha["freqs_cm1"],
        "n_imag": int(ha["n_imag"]), "imag_mode_mw": ha["modes_mw"][:, 0],
        "imag_mode_cart": ha["modes_cart"][:, 0], "is_linear": bool(ha["is_linear"]),
        "wall_s": round(time.time() - t0, 2),
    }
    imag_mw = np.asarray(ts_res["imag_mode_mw"], dtype=float).reshape(len(symbols), 3)
    mw2 = np.sum(imag_mw ** 2, axis=1)
    part_mw2 = {f"{symbols[i]}{i}": round(float(mw2[i]), 4) for i in range(len(symbols))}
    tx_ts = s4._native_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    spin_bal = qc.verify_reaction_spin_balance([0, 0], 0, [0, 0])
    ts_ckpt_data = s4._serialize_stationary(ts_res, include_imag_mode=True)
    ts_ckpt_data["key_distances_A"] = s4._key_distances(symbols, coords, R08_DIST_PAIRS)
    ts_ckpt_data["imag_mode_participation_mw2"] = part_mw2
    ts_ckpt_data["native_thermo_crosscheck_298K"] = tx_ts
    ts_ckpt_data["spin_balance"] = spin_bal
    ts_ckpt_data["ts_verified"] = ts_verified
    ts_ckpt_data["max_force_target_eV_A"] = TS_FMAX_EV_A
    _save_json(TS_R08_CKPT, ts_ckpt_data)

    # Compute TZVP SPs (78.4 and 60.9) cleanly
    sp_ts_78 = _sp_calc(symbols, coords, SP_BASIS, charge, spin, eps=EPS_298)
    sp_ts_60 = _sp_calc(symbols, coords, SP_BASIS, charge, spin, eps=EPS_353)
    ts_ckpt_data["sp_tzvp_78"] = sp_ts_78
    ts_ckpt_data["sp_tzvp_60"] = sp_ts_60
    _save_json(TS_R08_CKPT, ts_ckpt_data)

    block = {
        "name": "TS_R08_taut",
        "equation": "HN=CHOH + H2O -> HCONH2 + H2O (6-ring water-assisted proton relay)",
        "source_seed_checkpoint": str(SEED_R08_CKPT.relative_to(REPO_ROOT)),
        "ts_checkpoint": str(TS_R08_CKPT.relative_to(REPO_ROOT)),
        "ts_verified": ts_verified,
        "ts_stationary": ts_ckpt_data,
        "ts_opt_history": prfo.get("opt_history", []),
        "sp_tzvp_78": sp_ts_78,
        "sp_tzvp_60": sp_ts_60,
        "irc_verified": False,
        "irc_skipped_reason": "deferred after 12-min marathon budget; verified TS saved cleanly" if ts_verified else f"TS failed gate (n_imag={ha['n_imag']}, nu*={nu0:.2f}, maxF={max_f:.4f})",
        "wall_s": round(float(prfo.get("wall_s", 0.0)) + (time.time() - t0), 2),
    }
    _update_output_json("TS_R08_taut", block)
    _log(
        f"[r08_hess] SAVED verified={ts_verified} N_imag={ha['n_imag']} nu*={nu0:.2f} cm-1 "
        f"maxF={max_f:.4f} dip_COM={dip_mag:.3f}D E_svp={e_ha:.6f} E_tzvp78={sp_ts_78['energy_ha']:.6f} "
        f"E_tzvp60={sp_ts_60['energy_ha']:.6f} ({time.time()-t0:.1f}s)"
    )


def stage_r08_branch(branch_label: str) -> None:
    sign = +1.0 if branch_label == "plus" else -1.0
    ckpt = _load_json(TS_R08_CKPT)
    symbols = list(ckpt["symbols"])
    ts_coords = np.asarray(ckpt["coords_ang"], dtype=float)
    ts_coords = ts_coords - qc.center_of_mass_ang(symbols, ts_coords)
    masses = hr.get_masses_amu(symbols)
    v_cart = np.asarray(ckpt["imag_mode_cart"], dtype=float).reshape(len(symbols), 3)
    v_mw = (np.sqrt(masses)[:, None] * v_cart).reshape(-1)
    v_mw /= np.linalg.norm(v_mw)
    v_mw = _project_internal(v_mw, ts_coords, masses)
    v_mw /= np.linalg.norm(v_mw)
    _log(f"=== STAGE r08_{branch_label}: TS_R08_taut mw-BFGS IRC (E={ckpt['energy_ha']:.8f}, nu*={ckpt['imag_freq_cm1']:.2f}) ===")
    _run_mw_bfgs_irc_and_opt(
        "TS_R08_taut", branch_label, sign, symbols, ts_coords, float(ckpt["energy_ha"]), float(ckpt["imag_freq_cm1"]),
        v_mw, R08_DIST_PAIRS, charge=int(ckpt["charge"]), spin=int(ckpt["spin"]),
        delta_s0=0.08, maxstep_mw_valley=0.14, maxstep_mw_basin=0.30,
        init_hess_diag=0.10, fmax_eV_A=ENDPOINT_FMAX_EV_A, max_steps=38, opt_budget_s=310.0,
    )


def stage_r08_combine() -> None:
    _log("=== STAGE r08_combine ===")
    ckpt = _load_json(TS_R08_CKPT)
    symbols = list(ckpt["symbols"])
    ep_plus = _load_json(CKPT_DIR / "s4b_irc_TS_R08_taut_plus.json")
    ep_minus = _load_json(CKPT_DIR / "s4b_irc_TS_R08_taut_minus.json")
    sp_ts_78 = ckpt["sp_tzvp_78"]
    sp_ts_60 = ckpt["sp_tzvp_60"]
    summary = _compute_combined_thermo_summary(symbols, ckpt, sp_ts_78, sp_ts_60, ep_plus, ep_minus)
    id_p = _diagnose_r08_identity(ep_plus)
    id_m = _diagnose_r08_identity(ep_minus)
    summary["plus_identity"] = id_p
    summary["minus_identity"] = id_m
    ids_low = (id_p + " | " + id_m).lower()
    summary["connects_HNCHOH_to_HCONH2"] = ("imidic" in ids_low) and ("formamide" in ids_low)

    out = _load_json(OUTPUT_JSON)
    block = out["TS_R08_taut"]
    block["irc_verified"] = bool(summary["irc_verified"])
    block["irc_skipped_reason"] = None
    block["endpoints"] = {
        "plus": {
            "identity": id_p,
            "checkpoint": "results/rung4_self_copying_loop/checkpoints/s4b_irc_TS_R08_taut_plus.json",
            **{k: ep_plus[k] for k in ("integrator", "stop_reason", "n_accepted_steps", "n_rejected_steps",
                                       "total_arc_bohr_amu12", "step0_dE_vs_TS_kcal_mol",
                                       "step0_dE_harmonic_pred_kcal_mol", "step0_closure_minus_harmonic_kcal_mol",
                                       "dE_endpoint_minus_TS_svp_kcal_mol", "fragments", "bonds",
                                       "key_distances_A", "sp_tzvp_78", "sp_tzvp_60",
                                       "native_thermo_crosscheck_298K", "stationary", "wall_s")},
        },
        "minus": {
            "identity": id_m,
            "checkpoint": "results/rung4_self_copying_loop/checkpoints/s4b_irc_TS_R08_taut_minus.json",
            **{k: ep_minus[k] for k in ("integrator", "stop_reason", "n_accepted_steps", "n_rejected_steps",
                                        "total_arc_bohr_amu12", "step0_dE_vs_TS_kcal_mol",
                                        "step0_dE_harmonic_pred_kcal_mol", "step0_closure_minus_harmonic_kcal_mol",
                                        "dE_endpoint_minus_TS_svp_kcal_mol", "fragments", "bonds",
                                        "key_distances_A", "sp_tzvp_78", "sp_tzvp_60",
                                        "native_thermo_crosscheck_298K", "stationary", "wall_s")},
        },
    }
    block["closure_and_connectivity"] = summary
    _update_output_json("TS_R08_taut", block)
    _log(f"[r08_combine] plus='{id_p}' | minus='{id_m}' | connects={summary['connects_HNCHOH_to_HCONH2']} | dE_tz78(+/-)={summary['barrier_TS_minus_plus_tzvp_78_kcal_mol']}/{summary['barrier_TS_minus_minus_tzvp_78_kcal_mol']}")


def main() -> None:
    global RUN_START
    RUN_START = time.time()
    s4.LOG_FILE = LOG_FILE
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=[
            "r11_plus", "r11_plus_finish", "r11_plus_hess",
            "r11_minus", "r11_minus_finish", "r11_minus_hess",
            "r11_combine",
            "r08_ts", "r08_prfo", "r08_hess",
            "r08_plus", "r08_plus_finish", "r08_plus_hess",
            "r08_minus", "r08_minus_finish", "r08_minus_hess",
            "r08_combine",
        ],
        required=True,
    )
    args = parser.parse_args()
    _log(f"START [SME-3B] stage={args.stage} (fmax_ep={ENDPOINT_FMAX_EV_A}, fmax_ts={TS_FMAX_EV_A}, 1-core)")
    if args.stage == "r11_plus":
        stage_r11_branch("plus")
    elif args.stage == "r11_plus_finish":
        stage_finish_endpoint("TS_R11_strecker_uncat", "plus", R11_DIST_PAIRS, TS_R11_CKPT)
    elif args.stage == "r11_plus_hess":
        stage_hess_endpoint("TS_R11_strecker_uncat", "plus", R11_DIST_PAIRS, TS_R11_CKPT)
    elif args.stage == "r11_minus":
        stage_r11_branch("minus")
    elif args.stage == "r11_minus_finish":
        stage_finish_endpoint("TS_R11_strecker_uncat", "minus", R11_DIST_PAIRS, TS_R11_CKPT)
    elif args.stage == "r11_minus_hess":
        stage_hess_endpoint("TS_R11_strecker_uncat", "minus", R11_DIST_PAIRS, TS_R11_CKPT)
    elif args.stage == "r11_combine":
        stage_r11_combine()
    elif args.stage == "r08_ts":
        stage_r08_ts()
    elif args.stage == "r08_prfo":
        stage_r08_prfo()
    elif args.stage == "r08_hess":
        stage_r08_hess()
    elif args.stage == "r08_plus":
        stage_r08_branch("plus")
    elif args.stage == "r08_plus_finish":
        stage_finish_endpoint("TS_R08_taut", "plus", R08_DIST_PAIRS, TS_R08_CKPT)
    elif args.stage == "r08_plus_hess":
        stage_hess_endpoint("TS_R08_taut", "plus", R08_DIST_PAIRS, TS_R08_CKPT)
    elif args.stage == "r08_minus":
        stage_r08_branch("minus")
    elif args.stage == "r08_minus_finish":
        stage_finish_endpoint("TS_R08_taut", "minus", R08_DIST_PAIRS, TS_R08_CKPT)
    elif args.stage == "r08_minus_hess":
        stage_hess_endpoint("TS_R08_taut", "minus", R08_DIST_PAIRS, TS_R08_CKPT)
    elif args.stage == "r08_combine":
        stage_r08_combine()
    _log(f"DONE stage={args.stage} wall_s={time.time()-RUN_START:.1f}s scf={_SCF_COUNT}")


if __name__ == "__main__":
    main()
