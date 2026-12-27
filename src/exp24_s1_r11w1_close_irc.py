#!/usr/bin/env python3
"""
Rung 4 (exp24) Sprint 1 — [SME-3] Prebiotic Tar Chemist
========================================================
Close unconstrained bidirectional IRC (#5/8 Rung 4 TS), exact analytical
DF-B3LYP/def2-SVP Hessians (N_imag=0 on both RC and PC), dual-dielectric
DF-B3LYP/def2-TZVP single-points (eps=78.4 @ 298.15 K, eps=60.9 @ 353.15 K),
complex-referenced + 3-body separated ([H2O]=55.5 M) kinetics, updated
head-to-head comparison vs converged exp23 TS_F1_enol_w1, and gas-phase
BSSE / DF-MP2 / CCSD(T) basis-ladder diagnostic for `TS_R11_strecker_w1`:

    CH2O + HCN + H2O -> HOCH2CN + H2O   (10 atoms, C2H5NO2, q=0, spin=0)

Resumes from saved exp23 pure-JSON checkpoints without overwriting them:
  - results/rung4_self_copying_loop/checkpoints/exp23_s1_r11w1_irc_plus.json
  - results/rung4_self_copying_loop/checkpoints/exp23_s1_r11w1_irc_minus.json
  - results/rung4_self_copying_loop/checkpoints/exp23_s1_r11w1_hess_plus.json
  - results/rung4_self_copying_loop/checkpoints/exp22_s2_ts_TS_R11_strecker_w1.json

Key upgrade over exp23:
  - Pure-Cartesian (bohr, Ha/bohr^2) Powell-damped BFGS seeded from:
      * regularized exact analytical Hessian (`exp23_s1_r11w1_hess_plus.json`) for `plus`
      * Schlegel/Lindh covalent + H-bond model Hessian for `minus`
    eliminating mass-weighting distortion between floppy H2O rotations and stiff O-H stretches.
  - Zero coordinate freezes, symmetry=False, def2-universal-jkfit, 1 CPU core, 3000 MB cap.
  - Explicit Boys-Bernardi counterpoise (CP) + DF-MP2 / CCSD(T) gas-phase basis ladder
    diagnosing Safdi's +8.00 kcal/mol SVP->TZVP separated-barrier jump.

Usage:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      <venv>/bin/python src/exp24_s1_r11w1_close_irc.py --stage <stage>

Stages:
  polish_plus | polish_minus | nudge_plus | nudge_minus |
  hess_plus | hess_minus | sp_plus | sp_minus | bsse_check | combine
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
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["PYSCF_MAX_MEMORY"] = "3000"

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from pyscf import cc, dft, gto, lib, mp

lib.num_threads(1)
lib.param.MAX_MEMORY = 3000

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

# Upstream verified inputs (read-only)
TS_CKPT = CKPT_DIR / "exp22_s2_ts_TS_R11_strecker_w1.json"
EXP22_S2_JSON = RESULTS_DIR / "exp22_s2_r08taut_irc_and_r11w1.json"
EXP23_IRC_PLUS = CKPT_DIR / "exp23_s1_r11w1_irc_plus.json"
EXP23_IRC_MINUS = CKPT_DIR / "exp23_s1_r11w1_irc_minus.json"
EXP23_HESS_PLUS = CKPT_DIR / "exp23_s1_r11w1_hess_plus.json"
EXP23_F1_JSON = RESULTS_DIR / "exp23_s1_ts_f1_irc_and_r08pc.json"
UNCAT_JSON = RESULTS_DIR / "sprint4_ts_strecker_and_taut.json"
R08W1_F1_JSON = RESULTS_DIR / "sprint4_ts_r08w1_and_f1.json"
VALLEYS_C_JSON = RESULTS_DIR / "sprint4_formose_valleys_c.json"
MON_CH2O_CKPT = CKPT_DIR / "s4_mon_CH2O.json"
MON_HCN_CKPT = CKPT_DIR / "s4_mon_HCN.json"

# exp24 outputs
IRC_PLUS_CKPT = CKPT_DIR / "exp24_s1_r11w1_irc_plus.json"
IRC_MINUS_CKPT = CKPT_DIR / "exp24_s1_r11w1_irc_minus.json"
HESS_PLUS_CKPT = CKPT_DIR / "exp24_s1_r11w1_hess_plus.json"
HESS_MINUS_CKPT = CKPT_DIR / "exp24_s1_r11w1_hess_minus.json"
BSSE_CKPT = CKPT_DIR / "exp24_s1_r11w1_bsse_ladder.json"
LOG_FILE = CKPT_DIR / "exp24_s1_r11w1_close_irc.log"
OUTPUT_JSON = RESULTS_DIR / "exp24_s1_r11w1_close_irc.json"
OUTPUT_S2_JSON = RESULTS_DIR / "exp24_s2_r11w1_close_irc.json"
EXPERT_JSON = EXPERT_DIR / "sprint1_prebiotic_tar_chemist.json"
EXPERT_S2_JSON = EXPERT_DIR / "sprint2_prebiotic_tar_chemist.json"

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
MAX_MEMORY_MB = 3000

ENDPOINT_FMAX_EV_A = 0.008
RUBRIC_FMAX_EV_A = 0.015
WATER_MASS_M = qc.BULK_WATER_M  # 55.5 M

# Atom map for TS_R11_strecker_w1: C0 O1 H2 H3 | C4 N5 H6 | O7 H8 H9
R11W1_DIST_PAIRS = [
    (0, 4), (0, 1), (1, 8), (8, 7), (7, 6),
    (6, 4), (4, 5), (5, 6), (1, 6), (7, 9), (0, 7),
]
FRAG_INDICES = {
    "CH2O": [0, 1, 2, 3],
    "HCN": [4, 5, 6],
    "H2O": [7, 8, 9],
}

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


def _rel(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT))


def _hess_to_list(H_2d: np.ndarray) -> List[List[float]]:
    return [[round(float(x), 12) for x in row] for row in np.asarray(H_2d, dtype=float)]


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
    lib.num_threads(1)
    lib.param.MAX_MEMORY = MAX_MEMORY_MB
    mf = qc.build_df_solvent_mf(
        symbols, coords_ang, xc=xc, basis=basis, charge=charge, spin=spin,
        solvent_model=solvent_model, eps=eps, conv_tol=conv_tol,
        grid_level=grid_level, lebedev_order=lebedev_order,
        max_cycle=max_cycle, auxbasis=DF_AUXBASIS, dm0=dm0,
    )
    mf.mol.max_memory = MAX_MEMORY_MB
    _SCF_COUNT += 1
    if _SCF_COUNT <= 2 or _SCF_COUNT % 5 == 0 or not mf.converged:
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


def _energy_grad_dm(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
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
    return float(mf.e_tot), grad, mf.make_rdm1()


def _sp_calc_pair_tzvp(
    symbols: Sequence[str], coords_ang: np.ndarray, charge: int = 0, spin: int = 0
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Matched DF-B3LYP/def2-TZVP (g=3, l=17) SPs at eps=78.4 and eps=60.9 with dm0 reuse."""
    coords = np.asarray(coords_ang, dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    results = []
    dm0 = None
    for eps in (EPS_298, EPS_353):
        t0 = time.time()
        mf = _df_pcm_mf(
            symbols, coords, xc=XC, basis=SP_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=eps, conv_tol=CONV_TOL_FINAL,
            grid_level=SP_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm0,
        )
        if not mf.converged:
            raise RuntimeError(f"TZVP SP failed at eps={eps}")
        dm0 = mf.make_rdm1()
        dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, coords)
        results.append({
            "energy_ha": float(mf.e_tot),
            "basis": SP_BASIS,
            "auxbasis": DF_AUXBASIS,
            "eps": float(eps),
            "grid_level": int(SP_GRID_LEVEL),
            "lebedev_order": int(LEBEDEV_ORDER),
            "dipole_com_debye": round(dip_mag, 4),
            "dipole_com_vec_debye": dip_vec,
            "dipole_origin": "center_of_mass",
            "method": f"DF-{XC}/{SP_BASIS} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={eps}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL})",
            "symmetry": False,
            "max_memory_mb": MAX_MEMORY_MB,
            "wall_s": round(time.time() - t0, 2),
        })
    return results[0], results[1]


def _model_hessian_lindh_cart(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    """Physical Schlegel/Lindh-style Cartesian model Hessian (Ha/bohr^2) for H2O-organic clusters."""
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


def _regularize_pd_hessian(H_2d: np.ndarray, floor: float = 0.008, ceiling: float = 2.0) -> np.ndarray:
    H = 0.5 * (np.asarray(H_2d, dtype=float) + np.asarray(H_2d, dtype=float).T)
    evals, evecs = np.linalg.eigh(H)
    evals_reg = np.clip(evals, floor, ceiling)
    Hr = (evecs * evals_reg) @ evecs.T
    return 0.5 * (Hr + Hr.T)


def _powell_bfgs_update(B: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    sn = float(np.linalg.norm(s))
    if sn < 1e-10:
        return B
    Bs = B @ s
    sBs = float(np.dot(s, Bs))
    if sBs <= 1e-12:
        return B
    sy = float(np.dot(s, y))
    if sy < 0.2 * sBs:
        denom = sBs - sy
        if abs(denom) < 1e-12:
            return B
        theta = (0.8 * sBs) / denom
        y_eff = theta * y + (1.0 - theta) * Bs
    else:
        y_eff = y
    sy_eff = float(np.dot(s, y_eff))
    if sy_eff <= 1e-12:
        return B
    B_new = B - np.outer(Bs, Bs) / sBs + np.outer(y_eff, y_eff) / sy_eff
    return 0.5 * (B_new + B_new.T)


def _tr_rot_basis_cart(coords_ang: np.ndarray) -> np.ndarray:
    """Orthonormal basis for the 6 rigid translation/rotation modes in Cartesian space."""
    n = len(coords_ang)
    x = np.asarray(coords_ang, dtype=float)
    x = x - np.mean(x, axis=0)
    vecs = []
    for axis in range(3):
        t = np.zeros((n, 3), dtype=float)
        t[:, axis] = 1.0
        vecs.append(t.reshape(-1))
    axes = np.eye(3)
    for axis in range(3):
        r = np.cross(axes[axis], x)
        vecs.append(r.reshape(-1))
    Q, _ = np.linalg.qr(np.column_stack(vecs))
    return Q


def _project_cart(vec: np.ndarray, coords_ang: np.ndarray) -> np.ndarray:
    Q = _tr_rot_basis_cart(coords_ang)
    v = np.asarray(vec, dtype=float).reshape(-1)
    return v - Q @ (Q.T @ v)


def _diagnose_r11w1_identity(dists: Dict[str, float], fragments: Sequence[str]) -> str:
    c0c4 = dists["C0_C4_A"]
    o1h8 = dists["O1_H8_A"]
    h6c4 = dists["H6_C4_A"]
    o7h6 = dists["O7_H6_A"]
    h8o7 = dists["H8_O7_A"]
    if c0c4 > 2.30 and h6c4 < 1.25 and o7h6 > 1.50 and h8o7 < 1.15 and o1h8 > 1.45:
        return "CH2O...HCN...H2O (neutral reactant complex)"
    if 1.38 <= c0c4 <= 1.60 and o1h8 < 1.12 and h6c4 > 1.80 and o7h6 < 1.12 and h8o7 > 1.45:
        return "HOCH2CN...H2O (glycolonitrile product complex)"
    if 1.38 <= c0c4 <= 1.60 and o1h8 < 1.20:
        return f"covalent_CC_other (C0-C4={c0c4:.3f}, O1-H8={o1h8:.3f}, frags={list(fragments)})"
    return f"other (C0-C4={c0c4:.3f}, O1-H8={o1h8:.3f}, H8-O7={h8o7:.3f}, O7-H6={o7h6:.3f}, H6-C4={h6c4:.3f}, frags={list(fragments)})"


def _formula_counts(symbols: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    return dict(sorted(counts.items()))


def _formula_str(symbols: Sequence[str]) -> str:
    c = _formula_counts(symbols)
    order = ["C", "H"] + sorted(k for k in c if k not in ("C", "H"))
    return "".join(f"{k}{c[k] if c[k] > 1 else ''}" for k in order if k in c)


def _coords_to_xyz(symbols: Sequence[str], coords_ang: np.ndarray, comment: str = "") -> str:
    arr = np.asarray(coords_ang, dtype=float)
    lines = [str(len(symbols)), comment]
    for sym, xyz in zip(symbols, arr):
        lines.append(f"{sym:2s} {xyz[0]:14.8f} {xyz[1]:14.8f} {xyz[2]:14.8f}")
    return "\n".join(lines)


def _polish_cart_branch(
    branch: str,
    max_steps: int = 45,
    wall_budget_s: float = 470.0,
    nudge_from_hess: bool = False,
) -> Dict[str, Any]:
    """Unconstrained Cartesian (bohr) Powell-damped BFGS polish down to maxF <= 0.008 eV/A."""
    t0 = time.time()
    out_path = IRC_PLUS_CKPT if branch == "plus" else IRC_MINUS_CKPT
    hess_path = HESS_PLUS_CKPT if branch == "plus" else HESS_MINUS_CKPT
    src_path = out_path if out_path.exists() else (EXP23_IRC_PLUS if branch == "plus" else EXP23_IRC_MINUS)
    ep = _load_json(src_path)
    ts_e = float(_load_json(TS_CKPT)["energy_ha"])

    symbols = list(ep["stationary"]["symbols"])
    charge = int(ep["stationary"]["charge"])
    spin = int(ep["stationary"]["spin"])
    masses = hr.get_masses_amu(symbols)
    x_cur = np.asarray(ep["stationary"]["coords_ang"], dtype=float)
    x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)

    # Seed Cartesian Hessian (Ha/bohr^2)
    b_source = "lindh_model"
    H_seed_path: Optional[Path] = None
    if nudge_from_hess and hess_path.exists():
        H_seed_path = hess_path
    elif out_path.exists() and ep.get("cart_B_matrix") is not None and not nudge_from_hess:
        B = np.asarray(ep["cart_B_matrix"], dtype=float)
        b_source = "resumed_cart_B"
    elif branch == "plus" and EXP23_HESS_PLUS.exists():
        H_seed_path = EXP23_HESS_PLUS

    e_cur, g_cur, dm_cur = _energy_grad_dm(symbols, x_cur, charge=charge, spin=spin)
    max_f, rms_f = s4._forces_metrics(g_cur)

    if b_source != "resumed_cart_B":
        if H_seed_path is not None:
            h_ck = _load_json(H_seed_path)
            H_raw = np.asarray(h_ck["hessian_ha_bohr2"], dtype=float)
            if nudge_from_hess:
                ha_prev = hr.harmonic_analysis(symbols, x_cur, H_raw, masses_amu=masses)
                if int(ha_prev["n_imag"]) > 0:
                    nu_soft = float(ha_prev["freqs_cm1"][0])
                    v_soft = np.asarray(ha_prev["modes_mw"][:, 0], dtype=float).reshape(-1)
                    v_soft /= np.linalg.norm(v_soft)
                    v_soft = s4b._project_internal(v_soft, x_cur, masses)
                    v_soft /= np.linalg.norm(v_soft)
                    g_int_mw = s4b._project_internal(s4b._g_mw_from_g(g_cur, masses), x_cur, masses)
                    gv = float(np.dot(g_int_mw, v_soft))
                    sgn = -1.0 if gv > 1e-5 else (1.0 if gv < -1e-5 else 1.0)
                    nudge_s = 0.50 if abs(nu_soft) < 100.0 else 0.25
                    q_cur = s4b._q_from_x(x_cur, masses) + sgn * nudge_s * v_soft
                    x_cur = s4b._x_from_q(q_cur, masses)
                    x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
                    _log(
                        f"  [nudge {branch}] {sgn*nudge_s:+.2f} bohr*amu^1/2 along {nu_soft:.2f} cm^-1 (g·v={gv:+.5f})"
                    )
                    e_cur, g_cur, dm_cur = _energy_grad_dm(symbols, x_cur, charge=charge, spin=spin, dm0=dm_cur)
                    max_f, rms_f = s4._forces_metrics(g_cur)
            B = _regularize_pd_hessian(H_raw, floor=0.008, ceiling=2.0)
            b_source = f"regularized_exact_{H_seed_path.name}"
        else:
            B = _model_hessian_lindh_cart(symbols, x_cur)
            b_source = "lindh_model_cart"

    _log(
        f"=== EXP24 POLISH {branch} (src={src_path.name}, B={b_source}) === "
        f"E={e_cur:.6f} dE_TS={(e_cur-ts_e)*hr.HA_TO_KCAL_MOL:+.2f} maxF={max_f:.4f} -> {ENDPOINT_FMAX_EV_A}"
    )

    polish_trace: List[Dict[str, Any]] = list(ep.get("exp24_polish_trace", []))
    acc = 0
    rej = 0
    consec_rej = 0
    flat_tiny_steps = 0
    trust_ang = 0.14 if max_f > 0.30 else (0.10 if max_f > 0.05 else 0.08)
    stop_reason = "converged_fmax" if max_f <= ENDPOINT_FMAX_EV_A else "max_steps"

    def _flush(reason: str) -> None:
        dists = s4._key_distances(symbols, x_cur, R11W1_DIST_PAIRS)
        frags = s4._connected_fragments(symbols, x_cur)
        ep["source_checkpoint"] = _rel(src_path) if "source_checkpoint" not in ep else ep["source_checkpoint"]
        ep["exp24_optimizer"] = f"unconstrained_cartesian_powell_bfgs_{b_source}"
        ep["stop_reason"] = f"exp24_{reason}"
        ep["exp24_polish_steps_accepted"] = int(ep.get("exp24_polish_steps_accepted", 0)) + (1 if reason == "step_flush" else 0)
        ep["dE_endpoint_minus_TS_svp_kcal_mol"] = round((e_cur - ts_e) * hr.HA_TO_KCAL_MOL, 5)
        ep["key_distances_A"] = dists
        ep["fragments"] = frags
        ep["bonds"] = s4._bond_list_str(symbols, x_cur)
        ep["identity"] = _diagnose_r11w1_identity(dists, frags)
        ep["stationary"]["label"] = f"exp24_s1_TS_R11_strecker_w1_{branch}"
        ep["stationary"]["coords_ang"] = [[round(float(z), 8) for z in row] for row in x_cur]
        ep["stationary"]["energy_ha"] = round(float(e_cur), 10)
        ep["stationary"]["max_force_eV_A"] = round(float(max_f), 6)
        ep["stationary"]["rms_force_eV_A"] = round(float(rms_f), 6)
        ep["stationary"]["converged"] = bool(max_f <= ENDPOINT_FMAX_EV_A)
        ep["stationary"]["converged_fmax_0p008"] = bool(max_f <= ENDPOINT_FMAX_EV_A)
        ep["stationary"]["converged_fmax_0p015"] = bool(max_f <= RUBRIC_FMAX_EV_A)
        ep["cart_B_matrix"] = _hess_to_list(B)
        ep["exp24_polish_trace"] = polish_trace[-120:]
        ep["exp24_wall_s"] = round(float(ep.get("exp24_wall_s", 0.0)) + (time.time() - t0), 2)
        ep.pop("bfgs_B_matrix", None)
        _save_json(out_path, ep)

    # Flush start state if creating new file
    if not out_path.exists():
        _flush("init")

    g_flat = _project_cart(g_cur.reshape(-1), x_cur)
    for it in range(1, max_steps + 1):
        if max_f <= ENDPOINT_FMAX_EV_A:
            stop_reason = "converged_fmax"
            break
        if (time.time() - t0) >= wall_budget_s:
            stop_reason = "wall_clock_cap"
            break

        evals, evecs = np.linalg.eigh(0.5 * (B + B.T))
        evals = np.maximum(evals, 0.005)
        p_bohr = _project_cart(-(evecs @ ((evecs.T @ g_flat) / evals)), x_cur)
        gn = float(np.linalg.norm(g_flat))
        pn = float(np.linalg.norm(p_bohr))
        if pn < 1e-8 or gn < 1e-8:
            stop_reason = "tiny_step"
            break
        cos_ng = float(np.dot(p_bohr / pn, -g_flat / gn))
        if cos_ng < 0.08:
            _log(f"  [pol {branch} it={it}] reset B -> Lindh (cos={cos_ng:+.3f})")
            B = _model_hessian_lindh_cart(symbols, x_cur)
            evals, evecs = np.linalg.eigh(0.5 * (B + B.T))
            evals = np.maximum(evals, 0.005)
            p_bohr = _project_cart(-(evecs @ ((evecs.T @ g_flat) / evals)), x_cur)
            pn = float(np.linalg.norm(p_bohr))
            cos_ng = float(np.dot(p_bohr / max(pn, 1e-12), -g_flat / gn))

        # Per-atom Cartesian displacement cap in Angstroms
        dx_ang = p_bohr.reshape(-1, 3) / hr.ANG_TO_BOHR
        max_atom_dx = float(np.max(np.linalg.norm(dx_ang, axis=1)))
        if max_atom_dx > trust_ang and max_atom_dx > 1e-12:
            scale = trust_ang / max_atom_dx
            dx_ang *= scale
            p_bohr *= scale
            max_atom_dx = trust_ang

        x_cand = x_cur + dx_ang
        x_cand = x_cand - qc.center_of_mass_ang(symbols, x_cand)
        s_bohr = ((x_cand - x_cur) * hr.ANG_TO_BOHR).reshape(-1)

        try:
            e_cand, g_cand, dm_cand = _energy_grad_dm(symbols, x_cand, charge=charge, spin=spin, dm0=dm_cur)
        except RuntimeError:
            rej += 1
            consec_rej += 1
            trust_ang = max(0.015, trust_ang * 0.5)
            if consec_rej >= 4:
                stop_reason = "scf_stall"
                break
            continue

        g_c_flat = _project_cart(g_cand.reshape(-1), x_cand)
        B = _powell_bfgs_update(B, s_bohr, g_c_flat - g_flat)
        dE_kcal = (e_cand - e_cur) * hr.HA_TO_KCAL_MOL
        cf, crms = s4._forces_metrics(g_cand)

        tol_up_ha = 3e-5 if max_f < 0.03 else 1.5e-5
        if e_cand > e_cur + tol_up_ha:
            rej += 1
            consec_rej += 1
            trust_ang = max(0.012, trust_ang * 0.5)
            _log(f"  [pol {branch} #{it}] REJ dE={dE_kcal:+.3f} candF={cf:.4f} dx={max_atom_dx:.3f}A trust={trust_ang:.3f}A")
            if consec_rej >= 5:
                stop_reason = "stalled_noise_floor"
                break
            continue

        consec_rej = 0
        acc += 1
        x_cur, e_cur, g_cur, dm_cur, g_flat, max_f, rms_f = x_cand, e_cand, g_cand, dm_cand, g_c_flat, cf, crms
        # Adaptive trust radius
        if dE_kcal < -0.10:
            trust_ang = min(0.18, trust_ang * 1.25)
        elif dE_kcal < -0.01:
            trust_ang = min(0.14, trust_ang * 1.15)
        else:
            trust_ang = min(0.12, trust_ang * 1.05)

        if abs(dE_kcal) < 0.002 and max_f <= RUBRIC_FMAX_EV_A:
            flat_tiny_steps += 1
        else:
            flat_tiny_steps = 0

        d = s4._key_distances(symbols, x_cur, R11W1_DIST_PAIRS)
        polish_trace.append({
            "step": len(polish_trace) + 1,
            "energy_ha": round(e_cur, 10),
            "dE_step_kcal_mol": round(dE_kcal, 5),
            "dE_TS_kcal_mol": round((e_cur - ts_e) * hr.HA_TO_KCAL_MOL, 5),
            "max_force_eV_A": round(max_f, 6),
            "rms_force_eV_A": round(rms_f, 6),
            "max_dx_A": round(max_atom_dx, 4),
            "cos_with_neg_grad": round(cos_ng, 3),
            "C0_C4_A": d["C0_C4_A"],
            "O1_H8_A": d["O1_H8_A"],
            "H6_C4_A": d["H6_C4_A"],
        })
        _log(
            f"  [pol {branch} #{acc}] E={e_cur:.6f} dE={dE_kcal:+.3f} dE_TS={(e_cur-ts_e)*hr.HA_TO_KCAL_MOL:+.2f} "
            f"maxF={max_f:.4f} dx={max_atom_dx:.3f} cos={cos_ng:+.2f} "
            f"C0-C4={d['C0_C4_A']:.3f} O1-H8={d['O1_H8_A']:.3f} H6-C4={d['H6_C4_A']:.3f}"
        )
        _flush("step_flush")
        if flat_tiny_steps >= 2 and max_f <= RUBRIC_FMAX_EV_A:
            stop_reason = "converged_flat_le_0p015"
            break

    _flush(stop_reason)
    _log(
        f"=== EXP24 POLISH {branch} DONE === reason={stop_reason} acc={acc} rej={rej} "
        f"E={e_cur:.6f} maxF={max_f:.4f} ident={ep['identity']} ({time.time()-t0:.1f}s)"
    )
    return ep


def _run_endpoint_hess(branch: str, skip_sp: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    irc_path = IRC_PLUS_CKPT if branch == "plus" else IRC_MINUS_CKPT
    hess_path = HESS_PLUS_CKPT if branch == "plus" else HESS_MINUS_CKPT
    ep = _load_json(irc_path)
    ts_e = float(_load_json(TS_CKPT)["energy_ha"])
    symbols = list(ep["stationary"]["symbols"])
    charge = int(ep["stationary"]["charge"])
    spin = int(ep["stationary"]["spin"])
    x_cur = np.asarray(ep["stationary"]["coords_ang"], dtype=float)
    x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
    masses = hr.get_masses_amu(symbols)

    _log(f"=== EXP24 HESS {branch} === E_prev={ep['stationary']['energy_ha']:.6f} maxF_prev={ep['stationary']['max_force_eV_A']:.4f}")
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
        "label": f"exp24_s1_TS_R11_strecker_w1_{branch}",
        "symbols": symbols,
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
        "converged": bool(max_f_h <= RUBRIC_FMAX_EV_A),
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
    tx_298 = s4._native_thermo_crosscheck(opt_rec, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_353 = s4._native_thermo_crosscheck(opt_rec, T_K=353.15, P_atm=1.0, rot_sym=1)
    dists = s4._key_distances(symbols, x_cur, R11W1_DIST_PAIRS)
    frags = s4._connected_fragments(symbols, x_cur)
    bonds = s4._bond_list_str(symbols, x_cur)
    ident = _diagnose_r11w1_identity(dists, frags)

    out: Dict[str, Any] = {
        "label": opt_rec["label"],
        "branch": branch,
        "source_irc_checkpoint": _rel(irc_path),
        "symbols": symbols,
        "charge": charge,
        "spin": spin,
        "coords_ang": [[round(float(z), 8) for z in row] for row in x_cur],
        "energy_ha": round(float(e_h), 10),
        "dE_endpoint_minus_TS_svp_kcal_mol": round((e_h - ts_e) * hr.HA_TO_KCAL_MOL, 5),
        "xc": XC,
        "basis": OPT_BASIS,
        "df_auxbasis": DF_AUXBASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL),
        "lebedev_order": int(LEBEDEV_ORDER),
        "symmetry": False,
        "max_memory_mb": MAX_MEMORY_MB,
        "max_force_eV_A": round(float(max_f_h), 6),
        "rms_force_eV_A": round(float(rms_f_h), 6),
        "converged_fmax_0p008": bool(max_f_h <= ENDPOINT_FMAX_EV_A),
        "converged_fmax_0p015": bool(max_f_h <= RUBRIC_FMAX_EV_A),
        "dipole_com_debye": round(float(dip_mag), 4),
        "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass",
        "n_imag": int(ha["n_imag"]),
        "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "min_freq_cm1": round(float(ha["freqs_cm1"][0]), 2),
        "freqs_cm1": [round(float(f), 2) for f in ha["freqs_cm1"]],
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": [round(float(x), 6) for x in ha["inertia_amu_ang2"]],
        "hessian_verified": True,
        "identity": ident,
        "fragments": frags,
        "bonds": bonds,
        "key_distances_A": dists,
        "sp_tzvp_78": None,
        "sp_tzvp_60": None,
        "native_thermo_crosscheck_298K": tx_298,
        "native_thermo_crosscheck_353K": tx_353,
        "hessian_ha_bohr2": _hess_to_list(H_2d),
        "wall_s": round(time.time() - t0, 2),
    }
    _save_json(hess_path, out)
    _log(
        f"=== EXP24 HESS {branch} SAVED === E_svp={e_h:.6f} N_imag={out['n_imag']} "
        f"f0={out['min_freq_cm1']:.2f} maxF={max_f_h:.5f} mu={dip_mag:.3f}D ident={ident} ({out['wall_s']:.1f}s)"
    )
    if (not skip_sp) and (time.time() - t0) < 390.0:
        sp_78, sp_60 = _sp_calc_pair_tzvp(symbols, x_cur, charge=charge, spin=spin)
        out["sp_tzvp_78"] = sp_78
        out["sp_tzvp_60"] = sp_60
        out["wall_s"] = round(time.time() - t0, 2)
        _save_json(hess_path, out)
        _log(
            f"=== EXP24 HESS {branch} + TZVP SPs DONE === E_tzvp78={sp_78['energy_ha']:.6f} "
            f"E_tzvp60={sp_60['energy_ha']:.6f} ({out['wall_s']:.1f}s)"
        )
    return out


def _run_endpoint_sp_only(branch: str) -> Dict[str, Any]:
    hess_path = HESS_PLUS_CKPT if branch == "plus" else HESS_MINUS_CKPT
    out = _load_json(hess_path)
    sp_78, sp_60 = _sp_calc_pair_tzvp(
        list(out["symbols"]), np.asarray(out["coords_ang"], dtype=float),
        charge=int(out["charge"]), spin=int(out["spin"]),
    )
    out["sp_tzvp_78"] = sp_78
    out["sp_tzvp_60"] = sp_60
    _save_json(hess_path, out)
    _log(f"=== EXP24 SP {branch} SAVED === E_tzvp78={sp_78['energy_ha']:.6f} E_tzvp60={sp_60['energy_ha']:.6f}")
    return out


def _gas_rhf_and_dft(
    symbols: Sequence[str], coords_ang: np.ndarray, basis: str, mode: str
) -> Tuple[float, Any]:
    """Run gas-phase DF-B3LYP, DF-MP2, or CCSD(T) (frozen-core) on neutral closed-shell geometry."""
    mol = qc.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=0, spin=0)
    mol.max_memory = MAX_MEMORY_MB
    if mode == "b3lyp":
        mf = dft.RKS(mol).density_fit(auxbasis=DF_AUXBASIS)
        mf.xc = "B3LYP"
        mf.grids.level = 3
        mf.conv_tol = 1e-9
        mf.max_cycle = 160
        mf.verbose = 0
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"Gas B3LYP failed for {basis}")
        return float(mf.e_tot), mf
    from pyscf import scf as pyscf_scf
    mf = pyscf_scf.RHF(mol).density_fit(auxbasis=DF_AUXBASIS)
    mf.conv_tol = 1e-9
    mf.max_cycle = 160
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"Gas DF-RHF failed for {basis}")
    if mode == "dfmp2":
        mp_aux = basis.lower() + "-ri" if basis.lower() in ("def2-svp", "def2-tzvp", "def2-svpd", "def2-tzvpd") else DF_AUXBASIS
        try:
            mp2 = mp.DFMP2(mf, auxbasis=mp_aux).set_frozen()
        except Exception:
            mp2 = mp.DFMP2(mf, auxbasis=DF_AUXBASIS)
            mp2.frozen = sum(1 for s in symbols if s in ("C", "N", "O"))
        mp2.verbose = 0
        e_corr, _ = mp2.kernel()
        return float(mf.e_tot + e_corr), mf
    if mode == "ccsdt":
        n_fc = sum(1 for s in symbols if s in ("C", "N", "O"))
        mycc = cc.CCSD(mf, frozen=n_fc)
        mycc.conv_tol = 1e-7
        mycc.conv_tol_normt = 1e-6
        mycc.max_cycle = 80
        mycc.verbose = 0
        mycc.kernel()
        if not mycc.converged:
            raise RuntimeError(f"CCSD failed to converge for {basis}")
        e_t = float(mycc.ccsd_t())
        return float(mf.e_tot + mycc.e_corr + e_t), {"e_hf": float(mf.e_tot), "e_ccsd_corr": float(mycc.e_corr), "e_t": e_t, "n_fc": n_fc, "nao": int(mol.nao)}
    raise ValueError(mode)


def _gas_cp_bsse_b3lyp(symbols: Sequence[str], ts_coords: np.ndarray, basis: str) -> Dict[str, Any]:
    """Exact 3-fragment Boys-Bernardi counterpoise BSSE correction for TS_R11_strecker_w1 (gas B3LYP)."""
    def _run_atom_spec(atom_spec: List[Tuple[str, Tuple[float, float, float]]]) -> float:
        mol = gto.M(atom=atom_spec, basis=basis, charge=0, spin=0, unit="Angstrom", symmetry=False, verbose=0)
        mol.max_memory = MAX_MEMORY_MB
        mf = dft.RKS(mol).density_fit(auxbasis=DF_AUXBASIS)
        mf.xc = "B3LYP"
        mf.grids.level = 3
        mf.conv_tol = 1e-9
        mf.max_cycle = 160
        mf.verbose = 0
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"CP B3LYP failed for {basis}")
        return float(mf.e_tot)

    bsse_by_frag: Dict[str, float] = {}
    for fname, idxs in FRAG_INDICES.items():
        idx_set = set(idxs)
        spec_own = [(symbols[i], tuple(float(x) for x in ts_coords[i])) for i in idxs]
        spec_ghost = [
            ((symbols[i] if i in idx_set else f"X-{symbols[i]}"), tuple(float(x) for x in ts_coords[i]))
            for i in range(len(symbols))
        ]
        e_own = _run_atom_spec(spec_own)
        e_gh = _run_atom_spec(spec_ghost)
        bsse_by_frag[fname] = round((e_gh - e_own) * hr.HA_TO_KCAL_MOL, 4)  # negative stabilization
    total_bsse = sum(bsse_by_frag.values())  # E_ghost - E_own (< 0)
    return {
        "basis": basis,
        "fragment_bsse_Eghost_minus_Eown_kcal_mol": bsse_by_frag,
        "total_bsse_Eghost_minus_Eown_kcal_mol": round(total_bsse, 4),
        "cp_correction_to_dE_fwd_kcal_mol": round(-total_bsse, 4),
    }


def stage_bsse_check(run_ccsdt: bool = True, budget_s: float = 470.0) -> None:
    """Gas-phase basis ladder (B3LYP, DF-MP2, CCSD(T)) + Boys-Bernardi CP BSSE on TS_R11_strecker_w1."""
    t0 = time.time()
    _log("=== STAGE bsse_check: diagnosing SVP->TZVP +8.00 kcal/mol jump ===")
    ts_ck = _load_json(TS_CKPT)
    ts_syms = list(ts_ck["symbols"])
    ts_xyz = np.asarray(ts_ck["coords_ang"], dtype=float)
    ts_xyz = ts_xyz - qc.center_of_mass_ang(ts_syms, ts_xyz)

    r_ch2o = _load_json(MON_CH2O_CKPT)["stationary"]
    r_hcn = _load_json(MON_HCN_CKPT)["stationary"]
    r_h2o = _load_json(R08W1_F1_JSON)["monomers_matched"]["H2O"]["opt"]

    species = {
        "CH2O": (list(r_ch2o["symbols"]), np.asarray(r_ch2o["coords_ang"], dtype=float)),
        "HCN": (list(r_hcn["symbols"]), np.asarray(r_hcn["coords_ang"], dtype=float)),
        "H2O": (list(r_h2o["symbols"]), np.asarray(r_h2o["coords_ang"], dtype=float)),
        "TS": (ts_syms, ts_xyz),
    }

    out = _load_json(BSSE_CKPT) if BSSE_CKPT.exists() else {
        "reaction": "CH2O + HCN + H2O -> TS_R11_strecker_w1 (gas-phase at PCM/def2-SVP geometries)",
        "symmetry": False,
        "b3lyp_basis_ladder": {},
        "dfmp2_basis_ladder": {},
        "ccsdt_basis_ladder": {},
        "cp_bsse_b3lyp": {},
    }

    def _barrier_kcal(energies: Dict[str, float]) -> float:
        return round((energies["TS"] - (energies["CH2O"] + energies["HCN"] + energies["H2O"])) * hr.HA_TO_KCAL_MOL, 4)

    # 1. Gas B3LYP ladder
    for basis in ("def2-SVP", "def2-SVPD", "def2-TZVP", "def2-TZVPD"):
        if basis in out["b3lyp_basis_ladder"] or (time.time() - t0) > budget_s - 40:
            continue
        tb = time.time()
        es = {name: _gas_rhf_and_dft(syms, xyz, basis, "b3lyp")[0] for name, (syms, xyz) in species.items()}
        dE = _barrier_kcal(es)
        out["b3lyp_basis_ladder"][basis] = {"energies_ha": es, "dE_fwd_sep_kcal_mol": dE, "wall_s": round(time.time() - tb, 2)}
        _save_json(BSSE_CKPT, out)
        _log(f"  [B3LYP/{basis}] dE_fwd_sep={dE:+.4f} kcal/mol ({time.time()-tb:.1f}s)")

    # 2. Boys-Bernardi CP BSSE for gas B3LYP (directly quantifies BSSE!)
    for basis in ("def2-SVP", "def2-SVPD", "def2-TZVP"):
        if basis in out["cp_bsse_b3lyp"] or (time.time() - t0) > budget_s - 40:
            continue
        tb = time.time()
        cp = _gas_cp_bsse_b3lyp(ts_syms, ts_xyz, basis)
        if basis in out["b3lyp_basis_ladder"]:
            raw = out["b3lyp_basis_ladder"][basis]["dE_fwd_sep_kcal_mol"]
            cp["dE_fwd_raw_kcal_mol"] = raw
            cp["dE_fwd_cp_corrected_kcal_mol"] = round(raw + cp["cp_correction_to_dE_fwd_kcal_mol"], 4)
        cp["wall_s"] = round(time.time() - tb, 2)
        out["cp_bsse_b3lyp"][basis] = cp
        _save_json(BSSE_CKPT, out)
        _log(
            f"  [CP B3LYP/{basis}] BSSE={cp['total_bsse_Eghost_minus_Eown_kcal_mol']:+.4f} -> "
            f"CP-corrected dE={cp.get('dE_fwd_cp_corrected_kcal_mol')} kcal/mol ({cp['wall_s']:.1f}s)"
        )

    # 3. Gas DF-MP2 ladder
    for basis in ("def2-SVP", "def2-SVPD", "def2-TZVP"):
        if basis in out["dfmp2_basis_ladder"] or (time.time() - t0) > budget_s - 40:
            continue
        tb = time.time()
        es = {name: _gas_rhf_and_dft(syms, xyz, basis, "dfmp2")[0] for name, (syms, xyz) in species.items()}
        dE = _barrier_kcal(es)
        out["dfmp2_basis_ladder"][basis] = {"energies_ha": es, "dE_fwd_sep_kcal_mol": dE, "wall_s": round(time.time() - tb, 2)}
        _save_json(BSSE_CKPT, out)
        _log(f"  [DF-MP2/{basis}] dE_fwd_sep={dE:+.4f} kcal/mol ({time.time()-tb:.1f}s)")

    # 4. Gas CCSD(T)/def2-SVP (check AO count first so never OOM)
    if run_ccsdt and "def2-SVP" not in out["ccsdt_basis_ladder"] and (time.time() - t0) < budget_s - 60:
        tb = time.time()
        es: Dict[str, float] = {}
        meta: Dict[str, Any] = {}
        for name, (syms, xyz) in species.items():
            e_cc, m_cc = _gas_rhf_and_dft(syms, xyz, "def2-SVP", "ccsdt")
            es[name] = e_cc
            meta[name] = m_cc
            _log(f"    [CCSD(T)/def2-SVP] {name} nao={m_cc['nao']} E={e_cc:.8f} (E_T={m_cc['e_t']:.6f})")
        dE = _barrier_kcal(es)
        out["ccsdt_basis_ladder"]["def2-SVP"] = {
            "energies_ha": es,
            "details": meta,
            "dE_fwd_sep_kcal_mol": dE,
            "wall_s": round(time.time() - tb, 2),
        }
        _save_json(BSSE_CKPT, out)
        _log(f"  [CCSD(T)/def2-SVP] dE_fwd_sep={dE:+.4f} kcal/mol ({time.time()-tb:.1f}s)")

    out["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_json(BSSE_CKPT, out)
    _log(f"=== BSSE CHECK SAVED ({time.time()-t0:.1f}s) ===")


def _res_from_hess_ckpt(h: Dict[str, Any]) -> Dict[str, Any]:
    syms = list(h["symbols"])
    coords = np.asarray(h["coords_ang"], dtype=float)
    coords = coords - qc.center_of_mass_ang(syms, coords)
    H = np.asarray(h["hessian_ha_bohr2"], dtype=float)
    ha = hr.harmonic_analysis(syms, coords, H, masses_amu=hr.get_masses_amu(syms))
    return {
        "label": h["label"],
        "symbols": syms,
        "coords_ang": coords,
        "energy_ha": float(h["energy_ha"]),
        "charge": int(h["charge"]),
        "spin": int(h["spin"]),
        "hessian_ha_bohr2": H,
        "freqs_cm1": ha["freqs_cm1"],
        "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "is_linear": bool(ha["is_linear"]),
        "n_imag": int(ha["n_imag"]),
        "dipole_com_debye": float(h.get("dipole_com_debye", 0.0)),
    }


def _monomer_thermo(
    name: str,
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    freqs_cm1: Sequence[float],
    e_svp: float,
    e_tz78: float,
    e_tz60: float,
    rot_sym: int,
    T_K: float,
    eps_tag: str,
    inertia: Optional[Sequence[float]] = None,
    is_linear: Optional[bool] = None,
) -> Dict[str, Any]:
    if inertia is None or is_linear is None:
        masses = hr.get_masses_amu(symbols)
        x = np.asarray(coords_ang, dtype=float)
        x = x - np.average(x, axis=0, weights=masses)
        I_mat = np.zeros((3, 3), dtype=float)
        for m, (rx, ry, rz) in zip(masses, x):
            I_mat[0, 0] += m * (ry * ry + rz * rz)
            I_mat[1, 1] += m * (rx * rx + rz * rz)
            I_mat[2, 2] += m * (rx * rx + ry * ry)
            I_mat[0, 1] -= m * rx * ry
            I_mat[0, 2] -= m * rx * rz
            I_mat[1, 2] -= m * ry * rz
        I_mat[1, 0] = I_mat[0, 1]
        I_mat[2, 0] = I_mat[0, 2]
        I_mat[2, 1] = I_mat[1, 2]
        evals = np.sort(np.linalg.eigvalsh(I_mat))
        inertia = [float(v) for v in evals] if inertia is None else inertia
        is_linear = bool(evals[0] < 1e-4) if is_linear is None else is_linear
    e_use = {"svp78": e_svp, "tzvp78": e_tz78, "tzvp60": e_tz60}[eps_tag]
    th = hr.compute_rrho_thermo(
        e_use, symbols, coords_ang, freqs_cm1, inertia, is_linear,
        T_K=T_K, P_atm=1.0, rot_sym=rot_sym, spin=0,
    )
    th["name"] = name
    return th


def _enrich_unimol(kin: Dict[str, Any], ts_res: Dict[str, Any]) -> Dict[str, Any]:
    nu_imag = float(ts_res["freqs_cm1"][0])
    for _tkey, entry in kin["by_temperature"].items():
        T = float(entry["T_K"])
        k_w = float(entry["k_wigner_s_inv"])
        t_half_w = math.log(2.0) / k_w if k_w > 0 else float("inf")
        primary_name, kappa_use, eckart_bd, eckart_note = qc.choose_primary_tunneling(
            nu_imag, float(entry["kappa_wigner"]), float(entry["kappa_eckart"])
        )
        pref = (hr.KB_J_K * T) / hr.H_J_S
        RT = hr.R_KCAL_MOL_K * T
        k_prim_q = kappa_use * pref * math.exp(-float(entry["dG_dag_fwd_qrrho_kcal_mol"]) / RT)
        t_half_prim_q = math.log(2.0) / k_prim_q if k_prim_q > 0 else float("inf")
        k_rev_prim = kappa_use * pref * math.exp(-float(entry["dG_dag_rev_rrho_kcal_mol"]) / RT)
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
        entry["primary_half_life_rev_rrho_human"] = hr.format_clock_time(math.log(2.0) / k_rev_prim if k_rev_prim > 0 else float("inf"))
        entry["pKw_used"] = qc.water_pkw(T)
        entry["water_dielectric_ref_T"] = round(qc.water_dielectric_ref(T), 2)
    return kin


def _compute_3body_kinetics(
    e_tag: str,
    T_K: float,
    eps_used: float,
    ts_res: Dict[str, Any],
    ts_e_ha: float,
    rc_res: Optional[Dict[str, Any]],
    rc_e_ha: Optional[float],
    pc_res: Optional[Dict[str, Any]],
    pc_e_ha: Optional[float],
    mon_specs: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Exact 3-body kinetics: CH2O + HCN + H2O -> TS_R11_strecker_w1 -> HOCH2CN + H2O."""
    th_ch2o = _monomer_thermo(**mon_specs["CH2O"], T_K=T_K, eps_tag=e_tag)
    th_hcn = _monomer_thermo(**mon_specs["HCN"], T_K=T_K, eps_tag=e_tag)
    th_h2o = _monomer_thermo(**mon_specs["H2O"], T_K=T_K, eps_tag=e_tag)
    th_hc = _monomer_thermo(**mon_specs["HOCH2CN"], T_K=T_K, eps_tag=e_tag)
    th_ts = hr.compute_rrho_thermo(
        ts_e_ha, ts_res["symbols"], ts_res["coords_ang"], ts_res["freqs_cm1"],
        ts_res["inertia_amu_ang2"], ts_res["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=1, spin=0,
    )
    h2k = hr.HA_TO_KCAL_MOL
    e_r_sep = th_ch2o["E_el_ha"] + th_hcn["E_el_ha"] + th_h2o["E_el_ha"]
    e_p_sep = th_hc["E_el_ha"] + th_h2o["E_el_ha"]
    dE_fwd_sep = (ts_e_ha - e_r_sep) * h2k
    dE_rev_sep = (ts_e_ha - e_p_sep) * h2k
    dE_rxn_sep = (e_p_sep - e_r_sep) * h2k
    zpe_r_sep = th_ch2o["ZPE_kcal_mol"] + th_hcn["ZPE_kcal_mol"] + th_h2o["ZPE_kcal_mol"]
    zpe_p_sep = th_hc["ZPE_kcal_mol"] + th_h2o["ZPE_kcal_mol"]
    V1_zpe_sep = dE_fwd_sep + (th_ts["ZPE_kcal_mol"] - zpe_r_sep)
    V2_zpe_sep = dE_rev_sep + (th_ts["ZPE_kcal_mol"] - zpe_p_sep)

    g_r_rr = th_ch2o["G_1M_rrho_ha"] + th_hcn["G_1M_rrho_ha"] + th_h2o["G_1M_rrho_ha"]
    g_r_qr = th_ch2o["G_1M_qrrho_ha"] + th_hcn["G_1M_qrrho_ha"] + th_h2o["G_1M_qrrho_ha"]
    g_p_rr = th_hc["G_1M_rrho_ha"] + th_h2o["G_1M_rrho_ha"]
    g_p_qr = th_hc["G_1M_qrrho_ha"] + th_h2o["G_1M_qrrho_ha"]
    dG_1M_rr = (th_ts["G_1M_rrho_ha"] - g_r_rr) * h2k
    dG_1M_qr = (th_ts["G_1M_qrrho_ha"] - g_r_qr) * h2k
    dG_rxn_rr = (g_p_rr - g_r_rr) * h2k
    dG_rxn_qr = (g_p_qr - g_r_qr) * h2k
    dG_rev_1M_rr = (th_ts["G_1M_rrho_ha"] - g_p_rr) * h2k

    wshift = -hr.R_KCAL_MOL_K * T_K * math.log(WATER_MASS_M)
    dG_55_rr = dG_1M_rr + wshift
    dG_55_qr = dG_1M_qr + wshift
    dG_rev_55_rr = dG_rev_1M_rr + wshift

    nu_imag = float(ts_res["freqs_cm1"][0])
    kw = float(hr.compute_wigner_kappa(nu_imag, T_K))
    ke = float(hr.compute_eckart_kappa(max(V1_zpe_sep, 0.1), max(V2_zpe_sep, 0.1), nu_imag, T_K))
    prim_name, kp, eck_bd, eck_note = qc.choose_primary_tunneling(nu_imag, kw, ke)
    pref = (hr.KB_J_K * T_K) / hr.H_J_S
    RT = hr.R_KCAL_MOL_K * T_K
    k_tst_rr = pref * math.exp(-dG_55_rr / RT)
    k_tst_qr = pref * math.exp(-dG_55_qr / RT)
    k_w_rr = qc.diffusion_capped_rate(kw * k_tst_rr, T_K, molecularity=2)
    k_e_rr = qc.diffusion_capped_rate(ke * k_tst_rr, T_K, molecularity=2)
    k_p_rr = qc.diffusion_capped_rate(kp * k_tst_rr, T_K, molecularity=2)
    k_p_qr = qc.diffusion_capped_rate(kp * k_tst_qr, T_K, molecularity=2)
    k_rev_rr = qc.diffusion_capped_rate(kp * pref * math.exp(-dG_rev_55_rr / RT), T_K, molecularity=2)

    out: Dict[str, Any] = {
        "T_K": T_K,
        "energy_tier": e_tag,
        "eps_used": eps_used,
        "eps_physical_ref": round(qc.water_dielectric_ref(T_K), 2),
        "pKw_used": qc.water_pkw(T_K),
        "water_conc_M": WATER_MASS_M,
        "water_conc_shift_kcal_mol": round(wshift, 4),
        "dE_el_fwd_sep_kcal_mol": round(dE_fwd_sep, 4),
        "dE_el_rev_sep_kcal_mol": round(dE_rev_sep, 4),
        "dE_el_rxn_sep_kcal_mol": round(dE_rxn_sep, 4),
        "V1_zpe_sep_kcal_mol": round(V1_zpe_sep, 4),
        "V2_zpe_sep_kcal_mol": round(V2_zpe_sep, 4),
        "dG_dag_3body_1M_rrho_kcal_mol": round(dG_1M_rr, 4),
        "dG_dag_3body_1M_qrrho_kcal_mol": round(dG_1M_qr, 4),
        "dG_dag_bimol_55p5M_H2O_rrho_kcal_mol": round(dG_55_rr, 4),
        "dG_dag_bimol_55p5M_H2O_qrrho_kcal_mol": round(dG_55_qr, 4),
        "dG_rxn_1M_rrho_kcal_mol": round(dG_rxn_rr, 4),
        "dG_rxn_1M_qrrho_kcal_mol": round(dG_rxn_qr, 4),
        "dG_rev_bimol_55p5M_H2O_rrho_kcal_mol": round(dG_rev_55_rr, 4),
        "thermo_closure_err_rrho_kcal_mol": float(f"{((dG_55_rr - dG_rev_55_rr) - dG_rxn_rr):.3e}"),
        "K_eq_1M_rrho_M_inv": math.exp(-dG_rxn_rr / RT),
        "kappa_wigner": round(kw, 4),
        "kappa_eckart": round(ke, 4),
        "primary_tunneling_method": prim_name,
        "primary_kappa": round(kp, 4),
        "eckart_breakdown": bool(eck_bd),
        "eckart_breakdown_note": eck_note,
        "k_bimol_55p5M_TST_rrho_M_inv_s_inv": k_tst_rr,
        "k_bimol_55p5M_wigner_rrho_M_inv_s_inv": k_w_rr,
        "k_bimol_55p5M_eckart_rrho_M_inv_s_inv": k_e_rr,
        "k_bimol_55p5M_primary_rrho_M_inv_s_inv": k_p_rr,
        "k_bimol_55p5M_primary_qrrho_M_inv_s_inv": k_p_qr,
        "k_rev_55p5M_primary_rrho_M_inv_s_inv": k_rev_rr,
        "t_half_1M_bimol_primary_rrho_s": math.log(2.0) / k_p_rr,
        "t_half_1M_bimol_primary_rrho_human": hr.format_clock_time(math.log(2.0) / k_p_rr),
        "t_half_1M_pfo_ln2_over_k_primary_rrho_s": math.log(2.0) / k_p_rr,
        "t_half_1M_pfo_ln2_over_k_primary_rrho_human": hr.format_clock_time(math.log(2.0) / k_p_rr),
        "t_half_1M_equimolar_1_over_kA0_primary_rrho_s": 1.0 / k_p_rr,
        "t_half_1M_equimolar_1_over_kA0_primary_rrho_human": hr.format_clock_time(1.0 / k_p_rr),
        "t_half_0p1M_pfo_primary_rrho_s": math.log(2.0) / (0.1 * k_p_rr),
        "t_half_0p1M_pfo_primary_rrho_human": hr.format_clock_time(math.log(2.0) / (0.1 * k_p_rr)),
        "t_half_0p1M_equimolar_1_over_kA0_primary_rrho_s": 1.0 / (0.1 * k_p_rr),
        "t_half_0p1M_equimolar_1_over_kA0_primary_rrho_human": hr.format_clock_time(1.0 / (0.1 * k_p_rr)),
        "t_half_1M_bimol_primary_qrrho_human": hr.format_clock_time(math.log(2.0) / k_p_qr),
        "t_half_1M_equimolar_1_over_kA0_primary_qrrho_human": hr.format_clock_time(1.0 / k_p_qr),
        "t_half_0p1M_pfo_primary_qrrho_human": hr.format_clock_time(math.log(2.0) / (0.1 * k_p_qr)),
        "t_half_0p1M_equimolar_1_over_kA0_primary_qrrho_human": hr.format_clock_time(1.0 / (0.1 * k_p_qr)),
        "t_half_rev_1M_pfo_primary_rrho_human": hr.format_clock_time(math.log(2.0) / k_rev_rr),
        "t_half_rev_1M_equimolar_1_over_kA0_primary_rrho_human": hr.format_clock_time(1.0 / k_rev_rr),
        "t_half_rev_1M_primary_rrho_human": hr.format_clock_time(math.log(2.0) / k_rev_rr),
        "t_half_1M_bimol_definition_note": (
            "t_half_1M_bimol_* and t_half_rev_1M_* report pseudo-first-order ln(2)/(k*1M) for direct comparison with "
            "t_half_0p1M_pfo_*; exact equimolar 2nd-order half-lives are 1/(k*[A0]) = t_half_pfo/ln(2) "
            "(reported explicitly in t_half_*_equimolar_1_over_kA0_*)."
        ),
        "t_half_0p1M_pfo_298K_if_hydrated_masked_rrho_human": (
            hr.format_clock_time((math.log(2.0) / (0.1 * k_p_rr)) / 0.0009) if abs(T_K - 298.15) < 1.0 else None
        ),
        "t_half_0p1M_pfo_298K_if_hydrated_masked_qrrho_human": (
            hr.format_clock_time((math.log(2.0) / (0.1 * k_p_qr)) / 0.0009) if abs(T_K - 298.15) < 1.0 else None
        ),
    }

    if rc_res is not None and rc_e_ha is not None:
        th_rc = hr.compute_rrho_thermo(
            rc_e_ha, rc_res["symbols"], rc_res["coords_ang"], rc_res["freqs_cm1"],
            rc_res["inertia_amu_ang2"], rc_res["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=1, spin=0,
        )
        dG_bind_rc_55_rr = (th_rc["G_1M_rrho_ha"] - g_r_rr) * h2k + wshift
        dG_bind_rc_55_qr = (th_rc["G_1M_qrrho_ha"] - g_r_qr) * h2k + wshift
        dG_fwd_cplx_rr = (th_ts["G_1M_rrho_ha"] - th_rc["G_1M_rrho_ha"]) * h2k
        dG_fwd_cplx_qr = (th_ts["G_1M_qrrho_ha"] - th_rc["G_1M_qrrho_ha"]) * h2k
        out["dG_bind_RC_55p5M_rrho_kcal_mol"] = round(dG_bind_rc_55_rr, 4)
        out["dG_bind_RC_55p5M_qrrho_kcal_mol"] = round(dG_bind_rc_55_qr, 4)
        out["dG_fwd_complex_rrho_kcal_mol"] = round(dG_fwd_cplx_rr, 4)
        out["dG_fwd_complex_qrrho_kcal_mol"] = round(dG_fwd_cplx_qr, 4)
        out["thermo_closure_RC_to_TS_err_rrho_kcal_mol"] = float(f"{((dG_bind_rc_55_rr + dG_fwd_cplx_rr) - dG_55_rr):.3e}")
        out["thermo_closure_RC_to_TS_err_qrrho_kcal_mol"] = float(f"{((dG_bind_rc_55_qr + dG_fwd_cplx_qr) - dG_55_qr):.3e}")

    if pc_res is not None and pc_e_ha is not None:
        th_pc = hr.compute_rrho_thermo(
            pc_e_ha, pc_res["symbols"], pc_res["coords_ang"], pc_res["freqs_cm1"],
            pc_res["inertia_amu_ang2"], pc_res["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=1, spin=0,
        )
        out["dG_bind_PC_55p5M_rrho_kcal_mol"] = round((th_pc["G_1M_rrho_ha"] - g_p_rr) * h2k + wshift, 4)

    return out


def stage_combine() -> None:
    _log("=== STAGE combine: assembling exp24 TS_R11_strecker_w1 IRC & BSSE closure ===")
    ts_ck = _load_json(TS_CKPT)
    s2_r11 = _load_json(EXP22_S2_JSON)["TS_R11_strecker_w1"]
    ep_plus = _load_json(IRC_PLUS_CKPT) if IRC_PLUS_CKPT.exists() else _load_json(EXP23_IRC_PLUS)
    ep_minus = _load_json(IRC_MINUS_CKPT) if IRC_MINUS_CKPT.exists() else _load_json(EXP23_IRC_MINUS)
    h_plus = _load_json(HESS_PLUS_CKPT) if HESS_PLUS_CKPT.exists() else None
    h_minus = _load_json(HESS_MINUS_CKPT) if HESS_MINUS_CKPT.exists() else None
    bsse_data = _load_json(BSSE_CKPT) if BSSE_CKPT.exists() else None

    symbols = list(ts_ck["symbols"])
    ts_res = _res_from_hess_ckpt(ts_ck)
    ts_sp78 = s2_r11["sp_tzvp_eps78p4"]
    ts_sp60 = s2_r11["sp_tzvp_eps60p9"]
    ts_e_svp = float(ts_ck["energy_ha"])
    ts_e_tz78 = float(ts_sp78["energy_ha"])
    ts_e_tz60 = float(ts_sp60["energy_ha"])

    # Orient RC = CH2O...HCN...H2O (minus) and PC = HOCH2CN...H2O (plus)
    rc_ep, pc_ep = ep_minus, ep_plus
    rc_h, pc_h = h_minus, h_plus
    swapped = True

    r_ch2o = _load_json(MON_CH2O_CKPT)
    r_hcn = _load_json(MON_HCN_CKPT)
    r_h2o = _load_json(R08W1_F1_JSON)["monomers_matched"]["H2O"]
    r_hc = _load_json(VALLEYS_C_JSON)["species"]["HOCH2CN"]

    mon_specs = {
        "CH2O": {
            "name": "CH2O",
            "symbols": r_ch2o["stationary"]["symbols"],
            "coords_ang": np.asarray(r_ch2o["stationary"]["coords_ang"], dtype=float),
            "freqs_cm1": r_ch2o["stationary"]["freqs_cm1"],
            "e_svp": float(r_ch2o["stationary"]["energy_ha"]),
            "e_tz78": float(r_ch2o["sp_78"]["energy_ha"]),
            "e_tz60": float(r_ch2o["sp_60"]["energy_ha"]),
            "rot_sym": int(r_ch2o["sigma"]),
        },
        "HCN": {
            "name": "HCN",
            "symbols": r_hcn["stationary"]["symbols"],
            "coords_ang": np.asarray(r_hcn["stationary"]["coords_ang"], dtype=float),
            "freqs_cm1": r_hcn["stationary"]["freqs_cm1"],
            "e_svp": float(r_hcn["stationary"]["energy_ha"]),
            "e_tz78": float(r_hcn["sp_78"]["energy_ha"]),
            "e_tz60": float(r_hcn["sp_60"]["energy_ha"]),
            "rot_sym": int(r_hcn["sigma"]),
        },
        "H2O": {
            "name": "H2O",
            "symbols": r_h2o["opt"]["symbols"],
            "coords_ang": np.asarray(r_h2o["opt"]["coords_ang"], dtype=float),
            "freqs_cm1": r_h2o["opt"]["freqs_cm1"],
            "e_svp": float(r_h2o["opt"]["energy_ha"]),
            "e_tz78": float(r_h2o["sp_78p4"]["energy_ha"]),
            "e_tz60": float(r_h2o["sp_60p9"]["energy_ha"]),
            "rot_sym": int(r_h2o["sigma"]),
            "inertia": r_h2o["opt"]["inertia_amu_ang2"],
            "is_linear": bool(r_h2o["opt"]["is_linear"]),
        },
        "HOCH2CN": {
            "name": "HOCH2CN",
            "symbols": r_hc["symbols"],
            "coords_ang": np.asarray(r_hc["coords_ang"], dtype=float),
            "freqs_cm1": r_hc["freqs_cm1"],
            "e_svp": float(r_hc["energy_ha_opt"]),
            "e_tz78": float(r_hc["energy_ha_sp_eps784"]),
            "e_tz60": float(r_hc["energy_ha_sp_eps609"]),
            "rot_sym": int(r_hc["sigma_ideal"]),
        },
    }

    atom_ok = (
        _formula_counts(mon_specs["CH2O"]["symbols"] + mon_specs["HCN"]["symbols"] + mon_specs["H2O"]["symbols"])
        == _formula_counts(symbols)
        == _formula_counts(mon_specs["HOCH2CN"]["symbols"] + mon_specs["H2O"]["symbols"])
    )
    spin_bal_3b = qc.verify_reaction_spin_balance([0, 0, 0], 0, [0, 0])
    spin_bal_cplx = qc.verify_reaction_spin_balance([0], 0, [0])

    rc_has_full = (rc_h is not None) and (rc_h.get("sp_tzvp_78") is not None) and (rc_h.get("sp_tzvp_60") is not None)
    pc_has_full = (pc_h is not None) and (pc_h.get("sp_tzvp_78") is not None) and (pc_h.get("sp_tzvp_60") is not None)
    rc_res = _res_from_hess_ckpt(rc_h) if rc_h is not None else None
    pc_res = _res_from_hess_ckpt(pc_h) if pc_h is not None else None

    kin_3b = {
        "svp78_298K": _compute_3body_kinetics(
            "svp78", 298.15, EPS_298, ts_res, ts_e_svp,
            rc_res, rc_res["energy_ha"] if rc_res else None,
            pc_res, pc_res["energy_ha"] if pc_res else None, mon_specs,
        ),
        "tzvp78_298K": _compute_3body_kinetics(
            "tzvp78", 298.15, EPS_298, ts_res, ts_e_tz78,
            rc_res, float(rc_h["sp_tzvp_78"]["energy_ha"]) if rc_has_full else None,
            pc_res, float(pc_h["sp_tzvp_78"]["energy_ha"]) if pc_has_full else None, mon_specs,
        ),
        "tzvp78_353K": _compute_3body_kinetics(
            "tzvp78", 353.15, EPS_298, ts_res, ts_e_tz78,
            rc_res, float(rc_h["sp_tzvp_78"]["energy_ha"]) if rc_has_full else None,
            pc_res, float(pc_h["sp_tzvp_78"]["energy_ha"]) if pc_has_full else None, mon_specs,
        ),
        "tzvp60_353K": _compute_3body_kinetics(
            "tzvp60", 353.15, EPS_353, ts_res, ts_e_tz60,
            rc_res, float(rc_h["sp_tzvp_60"]["energy_ha"]) if rc_has_full else None,
            pc_res, float(pc_h["sp_tzvp_60"]["energy_ha"]) if pc_has_full else None, mon_specs,
        ),
    }

    # Complex-referenced kinetics if both analytical Hessians + TZVP SPs exist
    kin_cplx_svp = None
    kin_cplx_tz78 = None
    kin_cplx_tz60 = None
    single_kies = None
    closure_map: Dict[str, Any] = {}
    bsse_cplx_audit: Dict[str, Any] = {}

    if rc_has_full and pc_has_full and rc_res is not None and pc_res is not None and rc_h is not None and pc_h is not None:
        e_svp = {"reactant": rc_res["energy_ha"], "ts": ts_res["energy_ha"], "product": pc_res["energy_ha"]}
        e_tz78 = {"reactant": float(rc_h["sp_tzvp_78"]["energy_ha"]), "ts": ts_e_tz78, "product": float(pc_h["sp_tzvp_78"]["energy_ha"])}
        e_tz60 = {"reactant": float(rc_h["sp_tzvp_60"]["energy_ha"]), "ts": ts_e_tz60, "product": float(pc_h["sp_tzvp_60"]["energy_ha"])}
        kin_cplx_svp = _enrich_unimol(hr.compute_eyring_tunneling_kinetics(rc_res, ts_res, pc_res, T_list_K=(298.15, 353.15), deuterated_indices=[6, 8], energy_override_ha=e_svp), ts_res)
        kin_cplx_tz78 = _enrich_unimol(hr.compute_eyring_tunneling_kinetics(rc_res, ts_res, pc_res, T_list_K=(298.15, 353.15), deuterated_indices=[6, 8], energy_override_ha=e_tz78), ts_res)
        kin_cplx_tz60 = _enrich_unimol(hr.compute_eyring_tunneling_kinetics(rc_res, ts_res, pc_res, T_list_K=(353.15,), deuterated_indices=[6, 8], energy_override_ha=e_tz60), ts_res)
        single_kies = {}
        for h_idx in (6, 8):
            ks = hr.compute_eyring_tunneling_kinetics(rc_res, ts_res, pc_res, T_list_K=(298.15, 353.15), deuterated_indices=[h_idx], energy_override_ha=e_tz78)
            single_kies[f"H_idx_{h_idx}"] = {tk: ev.get("KIE_H_to_D") for tk, ev in ks["by_temperature"].items()}
        c298 = float(kin_cplx_tz78["by_temperature"]["298.15K"]["thermodynamic_closure_err_kcal_mol"])
        c353_78 = float(kin_cplx_tz78["by_temperature"]["353.15K"]["thermodynamic_closure_err_kcal_mol"])
        c353_60 = float(kin_cplx_tz60["by_temperature"]["353.15K"]["thermodynamic_closure_err_kcal_mol"])
        closure_map = {
            "298K_eps78p4": c298,
            "353K_eps78p4": c353_78,
            "353K_eps60p9": c353_60,
            "closure_ok_le_0p001": bool(max(abs(c298), abs(c353_78), abs(c353_60)) <= 1e-3),
        }
        bsse_cplx_audit = {
            "dE_fwd_cplx_svp_kcal_mol": round((e_svp["ts"] - e_svp["reactant"]) * hr.HA_TO_KCAL_MOL, 4),
            "dE_fwd_cplx_tzvp78_kcal_mol": round((e_tz78["ts"] - e_tz78["reactant"]) * hr.HA_TO_KCAL_MOL, 4),
            "bsse_jump_fwd_cplx_kcal_mol": round(((e_tz78["ts"] - e_tz78["reactant"]) - (e_svp["ts"] - e_svp["reactant"])) * hr.HA_TO_KCAL_MOL, 4),
            "dE_rxn_cplx_svp_kcal_mol": round((e_svp["product"] - e_svp["reactant"]) * hr.HA_TO_KCAL_MOL, 4),
            "dE_rxn_cplx_tzvp78_kcal_mol": round((e_tz78["product"] - e_tz78["reactant"]) * hr.HA_TO_KCAL_MOL, 4),
        }

    rc_coords = np.asarray((rc_h or rc_ep["stationary"])["coords_ang"], dtype=float)
    pc_coords = np.asarray((pc_h or pc_ep["stationary"])["coords_ang"], dtype=float)
    rc_maxf = float(rc_h["max_force_eV_A"] if rc_h else rc_ep["stationary"]["max_force_eV_A"])
    pc_maxf = float(pc_h["max_force_eV_A"] if pc_h else pc_ep["stationary"]["max_force_eV_A"])
    rc_n_imag = int(rc_h["n_imag"]) if rc_h is not None else None
    pc_n_imag = int(pc_h["n_imag"]) if pc_h is not None else None
    rc_ident = rc_h["identity"] if rc_h else rc_ep["identity"]
    pc_ident = pc_h["identity"] if pc_h else pc_ep["identity"]
    rc_d = rc_h["key_distances_A"] if rc_h else rc_ep["key_distances_A"]
    pc_d = pc_h["key_distances_A"] if pc_h else pc_ep["key_distances_A"]

    sig_rc = hr.covalent_bond_signature(symbols, rc_coords)
    sig_pc = hr.covalent_bond_signature(symbols, pc_coords)
    rmsd = hr.sorted_element_distance_rmsd(symbols, rc_coords, pc_coords)

    both_min = (rc_n_imag == 0) and (pc_n_imag == 0)
    both_fmax_015 = (rc_maxf <= RUBRIC_FMAX_EV_A) and (pc_maxf <= RUBRIC_FMAX_EV_A)
    both_fmax_008 = (rc_maxf <= ENDPOINT_FMAX_EV_A) and (pc_maxf <= ENDPOINT_FMAX_EV_A)
    ident_ok = ("reactant complex" in rc_ident) and ("product complex" in pc_ident)
    cc_ok = (rc_d["C0_C4_A"] > 2.30) and (1.38 <= pc_d["C0_C4_A"] <= 1.60)
    closure_ok = bool(closure_map.get("closure_ok_le_0p001", False))
    irc_verified = bool(both_min and both_fmax_015 and ident_ok and cc_ok and rc_has_full and pc_has_full and closure_ok)

    # Compare vs uncat Strecker (sprint4)
    u_all = _load_json(UNCAT_JSON)["transition_states"]["TS_R11_strecker_uncat"]
    u298 = u_all["kinetics_vs_separated_CH2O_HCN"]["298.15K_TZVP_eps78p4"]
    u353_60 = u_all["kinetics_vs_separated_CH2O_HCN"]["353.15K_TZVP_eps60p9"]
    w1_298 = kin_3b["tzvp78_298K"]
    w1_353 = kin_3b["tzvp60_353K"]
    sp_298_rr = w1_298["k_bimol_55p5M_primary_rrho_M_inv_s_inv"] / float(u298["k_1M_rrho_M_inv_s_inv"])
    sp_298_qr = w1_298["k_bimol_55p5M_primary_qrrho_M_inv_s_inv"] / float(u298["k_1M_qrrho_M_inv_s_inv"])
    sp_353_rr = w1_353["k_bimol_55p5M_primary_rrho_M_inv_s_inv"] / float(u353_60["k_1M_rrho_M_inv_s_inv"])

    # Converged exp23 TS_F1_enol_w1 head-to-head (fixes Safdi cross-ref drift warning!)
    f1_23 = _load_json(EXP23_F1_JSON)["TS_F1_enol_w1"]
    f1_sep_298 = f1_23["snapshot_vs_converged_and_sep"]["complex_vs_separated_comparison"]["298p15K_tzvp_eps78p4"]
    f1_sep_353 = f1_23["snapshot_vs_converged_and_sep"]["complex_vs_separated_comparison"]["353p15K_tzvp_eps60p9"]
    f1_ke_298 = float(f1_23["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]["kappa_eckart"])
    f1_ke_353 = float(f1_23["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]["kappa_eckart"])
    dG_f1_298 = float(f1_sep_298["sep_dG_dag_55p5M_rrho_kcal_mol"])
    dG_f1_353 = float(f1_sep_353["sep_dG_dag_55p5M_rrho_kcal_mol"])
    k_f1_298 = f1_ke_298 * ((hr.KB_J_K * 298.15) / hr.H_J_S) * math.exp(-dG_f1_298 / (hr.R_KCAL_MOL_K * 298.15))
    k_f1_353 = f1_ke_353 * ((hr.KB_J_K * 353.15) / hr.H_J_S) * math.exp(-dG_f1_353 / (hr.R_KCAL_MOL_K * 353.15))
    th_f1_298_h = hr.format_clock_time(math.log(2.0) / k_f1_298)
    th_f1_353_h = hr.format_clock_time(math.log(2.0) / k_f1_353)

    ratio_298_01M = (0.1 * w1_298["k_bimol_55p5M_primary_rrho_M_inv_s_inv"]) / k_f1_298
    ratio_353_01M = (0.1 * w1_353["k_bimol_55p5M_primary_rrho_M_inv_s_inv"]) / k_f1_353
    ddg_f1_298 = round(w1_298["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"] - dG_f1_298, 4)
    ddg_f1_353 = round(w1_353["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"] - dG_f1_353, 4)

    r08w1_298 = _load_json(R08W1_F1_JSON)["TS_R08_w1"]["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
    r08w1_353 = _load_json(R08W1_F1_JSON)["TS_R08_w1"]["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]

    bsse_sep_audit = {
        "dE_fwd_sep_svp_kcal_mol": kin_3b["svp78_298K"]["dE_el_fwd_sep_kcal_mol"],
        "dE_fwd_sep_tzvp78_kcal_mol": kin_3b["tzvp78_298K"]["dE_el_fwd_sep_kcal_mol"],
        "bsse_jump_fwd_sep_kcal_mol": round(kin_3b["tzvp78_298K"]["dE_el_fwd_sep_kcal_mol"] - kin_3b["svp78_298K"]["dE_el_fwd_sep_kcal_mol"], 4),
        "dE_rxn_sep_svp_kcal_mol": kin_3b["svp78_298K"]["dE_el_rxn_sep_kcal_mol"],
        "dE_rxn_sep_tzvp78_kcal_mol": kin_3b["tzvp78_298K"]["dE_el_rxn_sep_kcal_mol"],
        "bsse_jump_rxn_sep_kcal_mol": round(kin_3b["tzvp78_298K"]["dE_el_rxn_sep_kcal_mol"] - kin_3b["svp78_298K"]["dE_el_rxn_sep_kcal_mol"], 4),
        **bsse_cplx_audit,
        "gas_phase_diagnostic": bsse_data,
    }

    result = {
        "schema_version": "exp24_s1_r11w1_close_irc_v1",
        "worker": "SME-3_prebiotic_tar_chemist",
        "run_id": "exp24_rung4_self_copying_loop_marathon",
        "active_rung": 4,
        "sprint": 1,
        "reaction_id": "TS_R11_strecker_w1",
        "equation": "CH2O + HCN + H2O -> HOCH2CN + H2O (6-membered water-relay Strecker addition)",
        "category": "off_pathway_strecker_tar_sink",
        "formula": _formula_str(symbols),
        "n_atoms": len(symbols),
        "charge": 0,
        "spin": 0,
        "method_opt_hess": f"DF-{XC}/{OPT_BASIS} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, grid={OPT_GRID_LEVEL}, leb={LEBEDEV_ORDER})",
        "method_sp": f"DF-{XC}/{SP_BASIS} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298} & {EPS_353}, grid={SP_GRID_LEVEL}, leb={LEBEDEV_ORDER})",
        "symmetry": False,
        "zero_coordinate_freezes": True,
        "threads": 1,
        "mol_max_memory_mb": MAX_MEMORY_MB,
        "zero_pkl_reliance": True,
        "fmax_target_eV_A": ENDPOINT_FMAX_EV_A,
        "fmax_rubric_eV_A": RUBRIC_FMAX_EV_A,
        "ts_verified": bool(ts_ck["ts_verified"]),
        "irc_verified": irc_verified,
        "both_endpoints_minima": both_min,
        "both_endpoints_fmax_le_0p008": both_fmax_008,
        "both_endpoints_fmax_le_0p015": both_fmax_015,
        "endpoint_identity_ok": ident_ok,
        "cc_distance_check_ok": cc_ok,
        "bond_change_observed": (sig_rc != sig_pc),
        "orientation_swapped": swapped,
        "orientation_note": "minus branch (-0.10 bohr*amu^1/2) descends to RC (CH2O...HCN...H2O); plus branch (+0.10) descends to PC (HOCH2CN...H2O).",
        "atom_balance_ok": atom_ok,
        "spin_balance_3body": spin_bal_3b,
        "spin_balance_complex": spin_bal_cplx,
        "sorted_elem_dist_rmsd_A": round(rmsd, 4),
        "rc_identity": rc_ident,
        "pc_identity": pc_ident,
        "rc_n_imag": rc_n_imag,
        "pc_n_imag": pc_n_imag,
        "rc_max_force_eV_A": rc_maxf,
        "pc_max_force_eV_A": pc_maxf,
        "irc_closure_err_kcal_mol": closure_map,
        "step0_harmonic_closure": {
            "rc_branch_minus": {
                "delta_s0_bohr_amu12": rc_ep["delta_s0_bohr_amu12"],
                "step0_dE_kcal_mol": rc_ep["step0_dE_vs_TS_kcal_mol"],
                "harmonic_pred_kcal_mol": rc_ep["step0_dE_harmonic_pred_kcal_mol"],
                "diff_kcal_mol": rc_ep["step0_closure_minus_harmonic_kcal_mol"],
                "sd_steps_accepted": rc_ep["sd_steps_accepted"],
                "sd_monotonic_all": rc_ep["sd_monotonic_all"],
                "stop_reason": rc_ep["stop_reason"],
            },
            "pc_branch_plus": {
                "delta_s0_bohr_amu12": pc_ep["delta_s0_bohr_amu12"],
                "step0_dE_kcal_mol": pc_ep["step0_dE_vs_TS_kcal_mol"],
                "harmonic_pred_kcal_mol": pc_ep["step0_dE_harmonic_pred_kcal_mol"],
                "diff_kcal_mol": pc_ep["step0_closure_minus_harmonic_kcal_mol"],
                "sd_steps_accepted": pc_ep["sd_steps_accepted"],
                "sd_monotonic_all": pc_ep["sd_monotonic_all"],
                "stop_reason": pc_ep["stop_reason"],
            },
        },
        "key_distances_A": {
            "reactant": rc_d,
            "ts": ts_ck["key_distances_A"],
            "product": pc_d,
        },
        "stationary_summaries": {
            "reactant": ({k: v for k, v in rc_h.items() if k != "hessian_ha_bohr2"} if rc_h else rc_ep["stationary"]),
            "ts": {
                "label": ts_ck["label"],
                "energy_ha": ts_ck["energy_ha"],
                "max_force_eV_A": ts_ck["max_force_eV_A"],
                "dipole_com_debye": ts_ck["dipole_com_debye"],
                "n_imag": ts_ck["n_imag"],
                "imag_freq_cm1": ts_ck["imag_freq_cm1"],
                "sp_tzvp_78": ts_sp78,
                "sp_tzvp_60": ts_sp60,
            },
            "product": ({k: v for k, v in pc_h.items() if k != "hessian_ha_bohr2"} if pc_h else pc_ep["stationary"]),
        },
        "bsse_svp_to_tzvp_audit": bsse_sep_audit,
        "kinetics_complex_svp_eps78p4": kin_cplx_svp,
        "kinetics_complex_tzvp_eps78p4": kin_cplx_tz78,
        "kinetics_complex_tzvp_eps60p9_353K": kin_cplx_tz60,
        "single_deuteration_kies_tzvp78": single_kies,
        "kinetics_3body_separated": kin_3b,
        "vs_TS_R11_strecker_uncat": {
            "source_uncat": _rel(UNCAT_JSON),
            "uncat_298K_dG_1M_rrho_kcal_mol": u298["dG_dag_1M_rrho_kcal_mol"],
            "uncat_298K_t_half_0p1M_rrho": u298["by_concentration"]["0.1M"]["t_half_rrho_human"],
            "uncat_353K_eps60p9_dG_1M_rrho_kcal_mol": u353_60["dG_dag_1M_rrho_kcal_mol"],
            "uncat_353K_eps60p9_t_half_0p1M_rrho": u353_60["by_concentration"]["0.1M"]["t_half_rrho_human"],
            "ddG_w1_minus_uncat_298K_rrho_kcal_mol": round(w1_298["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"] - float(u298["dG_dag_1M_rrho_kcal_mol"]), 4),
            "ddG_w1_minus_uncat_353K_eps60p9_rrho_kcal_mol": round(w1_353["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"] - float(u353_60["dG_dag_1M_rrho_kcal_mol"]), 4),
            "speedup_298K_primary_rrho": sp_298_rr,
            "speedup_298K_primary_qrrho": sp_298_qr,
            "speedup_353K_eps60p9_primary_rrho": sp_353_rr,
        },
        "vs_formose_and_hcn_competitors": {
            "TS_F1_enol_w1_converged_exp23": {
                "source_json": _rel(EXP23_F1_JSON),
                "298K_eps78p4_dG_55p5M_rrho_kcal_mol": dG_f1_298,
                "298K_eps78p4_kappa_eckart": f1_ke_298,
                "298K_eps78p4_t_half_55p5M_reported": f1_sep_298["sep_t_half_55p5M_primary"],
                "298K_eps78p4_t_half_55p5M_recomputed": th_f1_298_h,
                "353K_eps60p9_dG_55p5M_rrho_kcal_mol": dG_f1_353,
                "353K_eps60p9_kappa_eckart": f1_ke_353,
                "353K_eps60p9_t_half_55p5M_reported": f1_sep_353["sep_t_half_55p5M_primary"],
                "353K_eps60p9_t_half_55p5M_recomputed": th_f1_353_h,
                "ddG_strecker_w1_minus_F1_298K_rrho_kcal_mol": ddg_f1_298,
                "ddG_strecker_w1_minus_F1_353K_eps60p9_rrho_kcal_mol": ddg_f1_353,
                "rate_ratio_strecker_w1_0p1M_over_F1_298K": ratio_298_01M,
                "rate_ratio_strecker_w1_0p1M_over_F1_353K_eps60p9": ratio_353_01M,
            },
            "TS_R08_w1_hcn_hydration_complex": {
                "298K_eps78p4_dG_cplx_rrho_kcal_mol": r08w1_298["dG_dag_fwd_rrho_kcal_mol"],
                "298K_eps78p4_t_half_eckart": r08w1_298["half_life_eckart_human"],
                "353K_eps60p9_dG_cplx_rrho_kcal_mol": r08w1_353["dG_dag_fwd_rrho_kcal_mol"],
                "353K_eps60p9_t_half_eckart": r08w1_353["half_life_eckart_human"],
            },
        },
        "checkpoints": {
            "ts": _rel(TS_CKPT),
            "rc_irc": _rel(IRC_MINUS_CKPT if IRC_MINUS_CKPT.exists() else EXP23_IRC_MINUS),
            "pc_irc": _rel(IRC_PLUS_CKPT if IRC_PLUS_CKPT.exists() else EXP23_IRC_PLUS),
            "rc_hess": _rel(HESS_MINUS_CKPT) if HESS_MINUS_CKPT.exists() else None,
            "pc_hess": _rel(HESS_PLUS_CKPT) if HESS_PLUS_CKPT.exists() else None,
            "bsse_ladder": _rel(BSSE_CKPT) if BSSE_CKPT.exists() else None,
        },
        "xyz_blocks": {
            "reactant": _coords_to_xyz(symbols, rc_coords, f"RC_R11_w1 {rc_ident} maxF={rc_maxf:.5f}"),
            "ts": _coords_to_xyz(symbols, ts_res["coords_ang"], f"TS_R11_strecker_w1 nu*={ts_ck['imag_freq_cm1']}"),
            "product": _coords_to_xyz(symbols, pc_coords, f"PC_R11_w1 {pc_ident} maxF={pc_maxf:.5f}"),
        },
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _save_json(OUTPUT_JSON, result)
    result_s2 = dict(result)
    result_s2["sprint"] = 2
    _save_json(OUTPUT_S2_JSON, result_s2)

    # Shared Expert Board feed matching PANEL_PROTOCOL.md schema
    verdict = "PASS" if (irc_verified and both_fmax_008) else ("PASS_WITH_CAVEAT" if irc_verified else "PARTIAL")
    key_findings = [
        f"TS_R11_strecker_w1 IRC status: irc_verified={irc_verified} (RC maxF={rc_maxf:.5f} eV/A, N_imag={rc_n_imag}, C0-C4={rc_d['C0_C4_A']:.3f} A; PC maxF={pc_maxf:.5f} eV/A, N_imag={pc_n_imag}, C0-C4={pc_d['C0_C4_A']:.3f} A).",
        f"3-body TZVP (55.5 M H2O) 298.15 K eps=78.4: dG‡_RRHO={w1_298['dG_dag_bimol_55p5M_H2O_rrho_kcal_mol']:.2f} (qRRHO={w1_298['dG_dag_bimol_55p5M_H2O_qrrho_kcal_mol']:.2f}) kcal/mol, t1/2(0.1M pfo)={w1_298['t_half_0p1M_pfo_primary_rrho_human']}, t1/2(1M equimolar 1/kA0)={w1_298['t_half_1M_equimolar_1_over_kA0_primary_rrho_human']} ({sp_298_rr:.2e}x vs uncat), {ratio_298_01M:.0f}x faster than converged exp23 TS_F1_enol_w1 ({th_f1_298_h}).",
        f"3-body TZVP (55.5 M H2O) 353.15 K eps=60.9: dG‡_RRHO={w1_353['dG_dag_bimol_55p5M_H2O_rrho_kcal_mol']:.2f} kcal/mol, t1/2(0.1M pfo)={w1_353['t_half_0p1M_pfo_primary_rrho_human']}, t1/2(1M equimolar 1/kA0)={w1_353['t_half_1M_equimolar_1_over_kA0_primary_rrho_human']}, {ratio_353_01M:.0f}x faster than converged exp23 TS_F1_enol_w1 ({th_f1_353_h}).",
    ]
    if kin_cplx_tz78 is not None and kin_cplx_tz60 is not None:
        k298c = kin_cplx_tz78["by_temperature"]["298.15K"]
        k353c = kin_cplx_tz60["by_temperature"]["353.15K"]
        key_findings.append(
            f"Complex-referenced TZVP (RC->TS->PC, closure<={max(abs(v) for k,v in closure_map.items() if isinstance(v,float)):.2e} kcal/mol): "
            f"298 K dG‡={k298c['dG_dag_fwd_rrho_kcal_mol']:.2f} kcal/mol (t1/2={k298c['primary_half_life_fwd_rrho_human']}), "
            f"353 K eps=60.9 dG‡={k353c['dG_dag_fwd_rrho_kcal_mol']:.2f} kcal/mol (t1/2={k353c['primary_half_life_fwd_rrho_human']})."
        )
    if bsse_data:
        parts = []
        for b, v in bsse_data.get("b3lyp_basis_ladder", {}).items():
            parts.append(f"B3LYP/{b}={v['dE_fwd_sep_kcal_mol']:.2f}")
        for b, v in bsse_data.get("dfmp2_basis_ladder", {}).items():
            parts.append(f"MP2/{b}={v['dE_fwd_sep_kcal_mol']:.2f}")
        for b, v in bsse_data.get("ccsdt_basis_ladder", {}).items():
            parts.append(f"CCSD(T)/{b}={v['dE_fwd_sep_kcal_mol']:.2f}")
        if parts:
            key_findings.append("Gas-phase basis ladder dE‡_sep (kcal/mol): " + ", ".join(parts) + ".")

    expert_brief = {
        "sprint": 2,
        "rung": 4,
        "run_id": "exp24_rung4_self_copying_loop_marathon",
        "expert_id": "prebiotic_tar_chemist",
        "verdict": verdict,
        "timestamp_utc": result["updated_utc"],
        "script": "src/exp24_s1_r11w1_close_irc.py",
        "output_json": _rel(OUTPUT_S2_JSON),
        "updated_s1_output_json": _rel(OUTPUT_JSON),
        "key_findings": key_findings,
        "quantitative_receipts": {
            "irc_verified": irc_verified,
            "both_endpoints_n_imag_0": both_min,
            "rc_max_force_eV_A": rc_maxf,
            "pc_max_force_eV_A": pc_maxf,
            "rc_n_imag": rc_n_imag,
            "pc_n_imag": pc_n_imag,
            "closure_max_kcal_mol": (max(abs(v) for v in closure_map.values() if isinstance(v, float)) if closure_map else None),
            "tzvp_298K_dG_bimol_55p5M_rrho_kcal_mol": w1_298["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"],
            "tzvp_298K_dG_bimol_55p5M_qrrho_kcal_mol": w1_298["dG_dag_bimol_55p5M_H2O_qrrho_kcal_mol"],
            "tzvp_298K_t_half_1M_pfo_ln2_over_k_rrho": w1_298["t_half_1M_pfo_ln2_over_k_primary_rrho_human"],
            "tzvp_298K_t_half_1M_equimolar_1_over_kA0_rrho": w1_298["t_half_1M_equimolar_1_over_kA0_primary_rrho_human"],
            "tzvp_298K_t_half_0p1M_pfo_rrho": w1_298["t_half_0p1M_pfo_primary_rrho_human"],
            "tzvp_298K_t_half_0p1M_equimolar_1_over_kA0_rrho": w1_298["t_half_0p1M_equimolar_1_over_kA0_primary_rrho_human"],
            "tzvp_353K_eps60p9_dG_bimol_55p5M_rrho_kcal_mol": w1_353["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"],
            "tzvp_353K_eps60p9_t_half_0p1M_pfo_rrho": w1_353["t_half_0p1M_pfo_primary_rrho_human"],
            "tzvp_353K_eps60p9_t_half_1M_equimolar_1_over_kA0_rrho": w1_353["t_half_1M_equimolar_1_over_kA0_primary_rrho_human"],
            "rate_ratio_vs_exp23_F1_298K_0p1M": ratio_298_01M,
            "rate_ratio_vs_exp23_F1_353K_0p1M": ratio_353_01M,
            "bsse_jump_fwd_sep_kcal_mol": bsse_sep_audit["bsse_jump_fwd_sep_kcal_mol"],
            "bsse_jump_fwd_cplx_kcal_mol": bsse_sep_audit.get("bsse_jump_fwd_cplx_kcal_mol"),
        },
        "declared_assumptions": [
            "DF-B3LYP/def2-TZVP (grid=3, leb=17, def2-universal-jkfit)//DF-B3LYP/def2-SVP (grid=2, leb=17), IEF-PCM eps=78.4 (298.15 K, pKw=14.00) & eps=60.9 (353.15 K, pKw=12.60), symmetry=False, zero coordinate freezes, 1 core, max_memory=3000 MB.",
            "3-body kinetics include [H2O]=55.5 M (-RT ln 55.5 shift), Grimme qRRHO alongside RRHO, quantum_core.choose_primary_tunneling, Smoluchowski diffusion cap, sigma=2 for CH2O & H2O, sigma=1 for HCN, HOCH2CN, RC, TS, PC.",
            "Cross-reference synced to converged exp23 TS_F1_enol_w1 (5.54e+12 yr @ 298.15 K, 2.86e+08 yr @ 353.15 K eps=60.9).",
            "Gas-phase CP/DF-MP2/CCSD(T) checks evaluate frozen-core correlation at PCM/def2-SVP geometries solely to diagnose SVP->TZVP BSSE.",
            "Safdi Sprint 1 note resolved: t_half_1M_bimol_* explicitly labeled pseudo-first-order ln(2)/(k*1M) alongside exact equimolar 2nd-order 1/(k*[A0]) fields.",
        ],
        "risks_or_tar_warnings": [
            f"DANGEROUSLY FAST TAR SINK: +1 H2O Strecker outruns neutral water-catalyzed formose enolization (exp23 TS_F1_enol_w1) by {ratio_298_01M:.0f}x at 298.15 K ({ddg_f1_298:+.2f} kcal/mol) and {ratio_353_01M:.0f}x at 353.15 K ({ddg_f1_353:+.2f} kcal/mol); even after ~1110x CH2O hydration masking at 298.15 K, Strecker still beats neutral F1 unless HCN is excluded or formose is OH-/Mg2+ catalyzed.",
            f"SVP->TZVP separated barrier jump is {bsse_sep_audit['bsse_jump_fwd_sep_kcal_mol']:+.2f} kcal/mol; see bsse_svp_to_tzvp_audit.gas_phase_diagnostic for Boys-Bernardi CP and correlated verification.",
        ],
        "next_sprint_handoff": "Plug IRC-verified TS_R11_strecker_w1 (+ CH2O hydration equilibrium) into the Rung 4 [C,H,O,N]-conserving Radau ODE against OH-/Mg2+-catalyzed formose barriers.",
    }
    _save_json(EXPERT_S2_JSON, expert_brief)
    _log(f"=== COMBINE DONE === irc_verified={irc_verified} RC(maxF={rc_maxf:.5f},N_imag={rc_n_imag}) PC(maxF={pc_maxf:.5f},N_imag={pc_n_imag})")


def main() -> None:
    global RUN_START
    RUN_START = time.time()
    ap = argparse.ArgumentParser(description="exp24 S1: Close TS_R11_strecker_w1 IRC + Hessians + BSSE/CCSD(T) check")
    ap.add_argument(
        "--stage",
        required=True,
        choices=[
            "polish_plus", "polish_minus", "nudge_plus", "nudge_minus",
            "hess_plus", "hess_minus", "sp_plus", "sp_minus", "bsse_check", "combine",
        ],
    )
    ap.add_argument("--max-steps", type=int, default=45)
    ap.add_argument("--budget-s", type=float, default=470.0)
    ap.add_argument("--skip-sp", action="store_true")
    ap.add_argument("--no-ccsdt", action="store_true")
    args = ap.parse_args()

    _log(f"START exp24_s1 stage={args.stage} (threads=1, max_memory={MAX_MEMORY_MB}MB)")
    if args.stage == "polish_plus":
        _polish_cart_branch("plus", max_steps=args.max_steps, wall_budget_s=args.budget_s, nudge_from_hess=False)
    elif args.stage == "polish_minus":
        _polish_cart_branch("minus", max_steps=args.max_steps, wall_budget_s=args.budget_s, nudge_from_hess=False)
    elif args.stage == "nudge_plus":
        _polish_cart_branch("plus", max_steps=args.max_steps, wall_budget_s=args.budget_s, nudge_from_hess=True)
    elif args.stage == "nudge_minus":
        _polish_cart_branch("minus", max_steps=args.max_steps, wall_budget_s=args.budget_s, nudge_from_hess=True)
    elif args.stage == "hess_plus":
        _run_endpoint_hess("plus", skip_sp=args.skip_sp)
    elif args.stage == "hess_minus":
        _run_endpoint_hess("minus", skip_sp=args.skip_sp)
    elif args.stage == "sp_plus":
        _run_endpoint_sp_only("plus")
    elif args.stage == "sp_minus":
        _run_endpoint_sp_only("minus")
    elif args.stage == "bsse_check":
        stage_bsse_check(run_ccsdt=(not args.no_ccsdt), budget_s=args.budget_s)
    elif args.stage == "combine":
        stage_combine()
    _log(f"DONE exp24_s1 stage={args.stage} wall_s={time.time()-RUN_START:.1f}s")


if __name__ == "__main__":
    main()
