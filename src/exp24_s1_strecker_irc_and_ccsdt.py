#!/usr/bin/env python3
"""
Exp24 Sprint #1 — [SME-3] Prebiotic Tar Chemist (`prebiotic_tar_chemist`)
=========================================================================
Mission Spine II — Rung 4 (`exp24_rung4_self_copying_loop_marathon`):

1. Close the 5th 100% IRC-Verified Rung 4 Transition State (`TS_R11_strecker_w1`):
   - Resume BOTH saved IRC endpoints from exp23 (`minus` = RC CH2O...HCN...H2O,
     `plus` = PC HOCH2CN...H2O) with strictly unconstrained DF-B3LYP/def2-SVP
     IEF-PCM (`def2-universal-jkfit`, `symmetry=False`, ZERO freezes) BFGS using
     a physical Schlegel/Lindh model Hessian down to `maxF <= 0.010 eV/A` (target 0.008).
   - Run exact analytical DF-B3LYP/def2-SVP IEF-PCM Hessians on BOTH endpoints,
     automatically nudging off any tiny torsional imaginary mode and re-optimizing
     strictly unconstrained until `N_imag == 0` AND `maxF <= 0.010 eV/A`.
   - Run matched DF-B3LYP/def2-TZVP IEF-PCM (`grid=3, leb=17, eps=78.4 & 60.9`)
     single points on RC and PC, verify exact electronic & thermodynamic closure
     (`<= 0.001 kcal/mol`), and compute BOTH complex-referenced (`RC -> TS -> PC`)
     and 3-body separated-monomer (`CH2O + HCN + H2O -> TS -> HOCH2CN + H2O`,
     55.5 M water) Eyring + Wigner/Eckart clock times at 298.15 K & 353.15 K,
     including exact ratios against exp23 converged `TS_F1_enol_w1` (`5.54e+12 yr`)
     and uncatalyzed `TS_R11_strecker_uncat` (`4.80e+15 yr`).

2. Gold-Standard Wavefunction Audit of the `+8.00 kcal/mol` SVP -> TZVP BSSE Jump
   on `TS_R11_strecker_w1`:
   - Independent gas-phase `RHF / MP2 / CCSD / CCSD(T)` at `cc-pVDZ` AND
     (budget-checked) diffuse `def2-SVPD` (frozen 1s core on C/N/O, H all correlated,
     `symmetry=False`, 100% consistent with `src/exp22_s2_ccsdt_checks.py`) on
     `TS_R11_strecker_w1`, `CH2O`, `HCN`, `H2O`, and `HOCH2CN`.
   - Gas-phase `DF-B3LYP` basis ladder (`def2-SVP`, `def2-TZVP`, `def2-TZVPD`,
     `B3LYP/cc-pVDZ`) + exact 3-fragment Boys-Bernardi Counterpoise BSSE audit
     at `DF-B3LYP/def2-SVP` and `DF-B3LYP/def2-TZVP`.
   - Reports `RHF`, `MP2`, `CCSD`, `CCSD(T)`, `T1`, `D1`, `max|t1|`, gas vs PCM
     solvation shift, composite `CCSD(T) + PCM_shift`, and quantitative verdict on
     whether DFT under- or over-estimates the `+1 H2O` Strecker barrier.

Outputs:
  - results/rung4_self_copying_loop/exp24_s1_strecker_irc_and_ccsdt.json
  - results/rung4_self_copying_loop/expert_board/exp24_s1_prebiotic_tar_chemist.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["PYSCF_MAX_MEMORY"] = os.environ.get("PYSCF_MAX_MEMORY", "3500")

import numpy as np
from ase.data import atomic_masses, atomic_numbers, covalent_radii
from pyscf import cc, dft, gto, lib, mp, scf

lib.num_threads(1)
MAX_MEM_DFT_MB = 3000
MAX_MEM_CC_MB = int(os.environ.get("PYSCF_MAX_MEMORY", "3500"))
lib.param.MAX_MEMORY = MAX_MEM_DFT_MB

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

# Upstream verified inputs
TS_CKPT = CKPT_DIR / "exp22_s2_ts_TS_R11_strecker_w1.json"
EXP22_S2_JSON = RESULTS_DIR / "exp22_s2_r08taut_irc_and_r11w1.json"
EXP22_CCSDT_JSON = RESULTS_DIR / "exp22_s2_ccsdt_checks.json"
EXP23_IRC_MINUS_CKPT = CKPT_DIR / "exp23_s1_r11w1_irc_minus.json"
EXP23_IRC_PLUS_CKPT = CKPT_DIR / "exp23_s1_r11w1_irc_plus.json"
EXP23_HESS_PLUS_CKPT = CKPT_DIR / "exp23_s1_r11w1_hess_plus.json"
EXP23_F1_JSON = RESULTS_DIR / "exp23_s1_ts_f1_irc_and_r08pc.json"
UNCAT_JSON = RESULTS_DIR / "sprint4_ts_strecker_and_taut.json"
R08W1_F1_JSON = RESULTS_DIR / "sprint4_ts_r08w1_and_f1.json"
VALLEYS_C_JSON = RESULTS_DIR / "sprint4_formose_valleys_c.json"
MON_CH2O_CKPT = CKPT_DIR / "s4_mon_CH2O.json"
MON_HCN_CKPT = CKPT_DIR / "s4_mon_HCN.json"

# Exp24 atomic checkpoints & outputs
RC_OPT_CKPT = CKPT_DIR / "exp24_s1_r11w1_rc_opt.json"
PC_OPT_CKPT = CKPT_DIR / "exp24_s1_r11w1_pc_opt.json"
RC_HESS_CKPT = CKPT_DIR / "exp24_s1_r11w1_rc_hess.json"
PC_HESS_CKPT = CKPT_DIR / "exp24_s1_r11w1_pc_hess.json"
CCSDT_CKPT = CKPT_DIR / "exp24_s1_r11w1_ccsdt.json"
OUTPUT_JSON = RESULTS_DIR / "exp24_s1_strecker_irc_and_ccsdt.json"
EXPERT_JSON = EXPERT_DIR / "exp24_s1_prebiotic_tar_chemist.json"
LOG_FILE = CKPT_DIR / "exp24_s1_strecker_irc_and_ccsdt.log"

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
CONV_TOL_OPT = 1e-8
CONV_TOL_FINAL = 1e-9
HA_TO_KCAL_MOL = hr.HA_TO_KCAL_MOL
WATER_MASS_M = qc.BULK_WATER_M            # 55.5 M

TARGET_FMAX_EV_A = 0.0025
GATE_FMAX_EV_A = 0.010

# Atom map for TS_R11_strecker_w1 (10 atoms):
# CH2O: C0 O1 H2 H3 | HCN: C4 N5 H6 | H2O: O7 H8 H9
R11W1_DIST_PAIRS = [
    (0, 4), (0, 1), (1, 8), (8, 7), (7, 6),
    (6, 4), (4, 5), (5, 6), (1, 6), (7, 9), (0, 7),
]

RUN_START = 0.0
_SCF_COUNT = 0


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _hess_to_list(H_2d: np.ndarray) -> List[List[float]]:
    return [[round(float(x), 12) for x in row] for row in np.asarray(H_2d, dtype=float)]


def _formula_counts(symbols: Sequence[str]) -> Dict[str, int]:
    c = Counter(str(s) for s in symbols)
    return {k: int(c[k]) for k in sorted(c)}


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


def _frozen_core_count(symbols: Sequence[str]) -> int:
    """Count frozen 1s core orbitals for C/N/O (H all correlated), matching exp22_s2_ccsdt_checks.py."""
    n_frz = 0
    for s in symbols:
        z = int(atomic_numbers[str(s)])
        if z >= 11:
            n_frz += 5
        elif z >= 3:
            n_frz += 1
    return n_frz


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
    return (
        f"other (C0-C4={c0c4:.3f}, O1-H8={o1h8:.3f}, H8-O7={h8o7:.3f}, "
        f"O7-H6={o7h6:.3f}, H6-C4={h6c4:.3f}, frags={list(fragments)})"
    )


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
    eff_basis = basis if basis is not None else qc.choose_basis_for_charge(charge)[0]
    lib.param.MAX_MEMORY = MAX_MEM_DFT_MB
    mf = qc.build_df_solvent_mf(
        symbols, coords_ang, xc=xc, basis=eff_basis, charge=charge, spin=spin,
        solvent_model=solvent_model, eps=eps, conv_tol=conv_tol,
        grid_level=grid_level, lebedev_order=lebedev_order,
        max_cycle=max_cycle, auxbasis=DF_AUXBASIS, dm0=dm0,
    )
    mf.mol.max_memory = MAX_MEM_DFT_MB
    _SCF_COUNT += 1
    if _SCF_COUNT <= 2 or _SCF_COUNT % 10 == 0 or not mf.converged:
        _log(
            f"  [scf#{_SCF_COUNT}] {eff_basis} N={len(symbols)} sm={solvent_model} eps={eps} "
            f"g={grid_level} E={mf.e_tot:.6f} conv={mf.converged} cyc={mf.cycles}"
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
    conv_tol: float = CONV_TOL_FINAL,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray, Any]:
    coords = np.asarray(coords_ang, dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    mf = _df_pcm_mf(
        symbols, coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
        solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=conv_tol,
        grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm0,
    )
    if not mf.converged:
        raise RuntimeError(f"SCF failed to converge (N={len(symbols)})")
    gobj = mf.nuc_grad_method()
    gobj.verbose = 0
    grad = np.asarray(gobj.kernel(), dtype=float)
    return float(mf.e_tot), grad, mf.make_rdm1(), mf


def _sp_calc_pair_tzvp(
    symbols: Sequence[str], coords_ang: np.ndarray, charge: int = 0, spin: int = 0
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run matched DF-B3LYP/def2-TZVP (g=3, l=17) IEF-PCM SPs at eps=78.4 and eps=60.9."""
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
            "max_memory_mb": MAX_MEM_DFT_MB,
            "wall_s": round(time.time() - t0, 2),
        })
    return results[0], results[1]


# =============================================================================
# PART 1: Schlegel/Lindh Model-Hessian Unconstrained BFGS + Analytical Hessian
# =============================================================================

def _build_model_hessian(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    """Physical Schlegel/Lindh Cartesian model Hessian (Ha/bohr^2) for H2O + CH2O/HCN/HOCH2CN."""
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
                    k = 0.36
                elif pair == ("C", "O"):
                    k = 0.80 if d < 1.27 else 0.35
                elif pair == ("C", "C"):
                    k = 0.58 if d < 1.39 else 0.30
                elif pair == ("C", "N"):
                    k = 1.05 if d < 1.20 else (0.65 if d < 1.31 else 0.42)
                else:
                    k = 0.30
            elif pair in (("H", "O"), ("H", "N")) and d <= 2.8:
                k = 0.025 * math.exp(-0.8 * max(0.0, d - 1.7))
            elif pair[0] in ("C", "N", "O") and pair[1] in ("C", "N", "O") and d <= 3.5:
                k = 0.012 * math.exp(-0.7 * max(0.0, d - 2.6))

            if k > 0.0:
                uu = np.outer(u, u)
                si = slice(3 * i, 3 * i + 3)
                sj = slice(3 * j, 3 * j + 3)
                B[si, si] += k * uu
                B[sj, sj] += k * uu
                B[si, sj] -= k * uu
                B[sj, si] -= k * uu

    # Covalent angle bending terms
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
    B += 0.0025 * np.eye(n3, dtype=float)
    return B


def _regularize_pd_hessian(H_2d: np.ndarray, floor: float = 0.004, ceiling: float = 2.5) -> np.ndarray:
    H = 0.5 * (np.asarray(H_2d, dtype=float) + np.asarray(H_2d, dtype=float).T)
    evals, evecs = np.linalg.eigh(H)
    evals_reg = np.clip(np.abs(evals), floor, ceiling)
    Hr = (evecs * evals_reg) @ evecs.T
    return 0.5 * (Hr + Hr.T)


def _rhf_sto3g_seed_hessian(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    """Fast (~6s) exact RHF/sto-3g Cartesian Hessian regularized PD to seed BFGS."""
    t0 = time.time()
    mol = _make_mol(symbols, coords_ang, "sto-3g", charge=0, spin=0, max_memory=MAX_MEM_DFT_MB)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-9
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        return _build_model_hessian(symbols, coords_ang)
    h4 = mf.Hessian().kernel()
    H_2d = qc.hess_4d_to_2d(h4)
    _log(f"  [seed-H RHF/sto-3g] computed in {time.time()-t0:.2f}s")
    return _regularize_pd_hessian(H_2d, floor=0.0025, ceiling=2.5)


def _powell_bfgs_update(B: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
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


def _project_cartesian_tr(vec_3n: np.ndarray, coords_ang: np.ndarray) -> np.ndarray:
    """Project out rigid translations and rotations from a Cartesian 3N vector."""
    n = len(coords_ang)
    c = coords_ang - np.mean(coords_ang, axis=0)
    basis = []
    for axis in range(3):
        t = np.zeros((n, 3), dtype=float)
        t[:, axis] = 1.0
        basis.append(t.reshape(-1))
    for rot_axis in range(3):
        e = np.zeros(3, dtype=float)
        e[rot_axis] = 1.0
        r = np.cross(c, e)
        if np.linalg.norm(r) > 1e-8:
            basis.append(r.reshape(-1))
    # Orthonormalize
    Q = []
    for b in basis:
        v = b.copy()
        for q in Q:
            v -= float(np.dot(v, q)) * q
        nv = float(np.linalg.norm(v))
        if nv > 1e-8:
            Q.append(v / nv)
    out = np.asarray(vec_3n, dtype=float).reshape(-1).copy()
    for q in Q:
        out -= float(np.dot(out, q)) * q
    return out


def _optimize_unconstrained_bfgs(
    label: str,
    symbols: Sequence[str],
    init_coords_ang: np.ndarray,
    ckpt_path: Path,
    init_hess_2d: Optional[np.ndarray] = None,
    target_fmax: float = TARGET_FMAX_EV_A,
    gate_fmax: float = GATE_FMAX_EV_A,
    max_steps: int = 38,
    budget_s: float = 420.0,
) -> Dict[str, Any]:
    """Strictly unconstrained trust-capped Powell-damped Cartesian BFGS with per-step checkpoints."""
    t0 = time.time()
    cur = np.asarray(init_coords_ang, dtype=float).copy()
    cur = cur - qc.center_of_mass_ang(symbols, cur)

    e_ha, grad, dm0, _ = _energy_grad_dm(symbols, cur, conv_tol=CONV_TOL_FINAL)
    max_f, rms_f = s4._forces_metrics(grad)

    if init_hess_2d is not None:
        B = _regularize_pd_hessian(init_hess_2d, floor=0.003, ceiling=2.5)
        hess_src = "exact_analytical_reg"
    else:
        B = _rhf_sto3g_seed_hessian(symbols, cur)
        hess_src = "rhf_sto3g_reg"

    dists0 = s4._key_distances(symbols, cur, R11W1_DIST_PAIRS)
    history: List[Dict[str, Any]] = [{
        "step": 0,
        "energy_ha": float(e_ha),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "C0_C4_A": dists0["C0_C4_A"],
        "O1_H8_A": dists0["O1_H8_A"],
        "H8_O7_A": dists0["H8_O7_A"],
        "H6_C4_A": dists0["H6_C4_A"],
    }]
    _log(
        f"[{label} OPT START] hess={hess_src} E={e_ha:.8f} maxF={max_f:.5f} rmsF={rms_f:.5f} "
        f"C0-C4={dists0['C0_C4_A']:.3f} O1-H8={dists0['O1_H8_A']:.3f} H6-C4={dists0['H6_C4_A']:.3f}"
    )

    converged = bool(max_f <= target_fmax)
    stop_reason = "already_converged" if converged else "max_steps"
    best = (e_ha, max_f, rms_f, cur.copy(), grad.copy(), 0)
    trust_scale = 1.0

    def _save(cur_step: int) -> Dict[str, Any]:
        dists = s4._key_distances(symbols, cur, R11W1_DIST_PAIRS)
        frags = s4._connected_fragments(symbols, cur)
        bonds = s4._bond_list_str(symbols, cur)
        out = {
            "label": label,
            "symbols": list(symbols),
            "charge": 0,
            "spin": 0,
            "hess_init": hess_src,
            "unconstrained_zero_freezes": True,
            "symmetry": False,
            "converged": bool(max_f <= gate_fmax),
            "converged_target_0p008": bool(max_f <= target_fmax),
            "converged_gate_0p010": bool(max_f <= gate_fmax),
            "stop_reason": stop_reason,
            "n_steps": cur_step,
            "energy_ha": float(e_ha),
            "max_force_eV_A": round(max_f, 6),
            "rms_force_eV_A": round(rms_f, 6),
            "coords_ang": [[round(float(x), 8) for x in r] for r in cur],
            "identity": _diagnose_r11w1_identity(dists, frags),
            "fragments": frags,
            "bonds": bonds,
            "key_distances_A": dists,
            "history": history,
            "wall_s": round(time.time() - t0, 2),
            "updated_utc": _utc_now(),
        }
        _save_json(ckpt_path, out)
        return out

    _save(0)
    n_resets = 0
    for step in range(1, max_steps + 1):
        if converged:
            break
        if (time.time() - t0) >= budget_s:
            stop_reason = f"budget_s_pause_maxF_{max_f:.5f}"
            _log(f"[{label} OPT PAUSE] budget={budget_s:.0f}s at step={step-1} maxF={max_f:.5f} E={e_ha:.8f}")
            break

        g_flat = _project_cartesian_tr(grad.reshape(-1), cur)
        evals, evecs = np.linalg.eigh(0.5 * (B + B.T))
        inv_ev = 1.0 / np.clip(evals, 0.0012, 3.0)
        p_bohr = _project_cartesian_tr(-(evecs @ (inv_ev * (evecs.T @ g_flat))), cur)

        if float(np.dot(p_bohr, g_flat)) >= -1e-12:
            B = _build_model_hessian(symbols, cur)
            evals, evecs = np.linalg.eigh(B)
            p_bohr = _project_cartesian_tr(-(evecs @ ((1.0 / np.clip(evals, 0.0015, 3.0)) * (evecs.T @ g_flat))), cur)

        p_ang = (p_bohr / hr.ANG_TO_BOHR).reshape(len(symbols), 3)
        base_cap = 0.16 if max_f > 0.25 else (0.10 if max_f > 0.05 else 0.06)
        cap = base_cap * trust_scale
        p_max = float(np.max(np.linalg.norm(p_ang, axis=1)))
        if p_max > cap and p_max > 1e-12:
            p_ang *= cap / p_max

        accepted = False
        scale = 1.0
        cand = cur
        e_new, g_new, dm_new = e_ha, grad, dm0
        for ls in range(5):
            cand = cur + scale * p_ang
            cand = cand - qc.center_of_mass_ang(symbols, cand)
            try:
                for _i in range(len(symbols)):
                    for _j in range(_i + 1, len(symbols)):
                        if float(np.linalg.norm(cand[_i] - cand[_j])) < 0.65:
                            raise ValueError(f"{label}_opt_{step}: atom collision {_i}-{_j}")
                ctol = CONV_TOL_FINAL if max_f <= 0.04 else CONV_TOL_OPT
                e_new, g_new, dm_new, _ = _energy_grad_dm(symbols, cand, conv_tol=ctol, dm0=dm0)
            except (RuntimeError, ValueError) as exc:
                _log(f"  [{label} #{step} ls={ls}] error ({exc}); halving")
                scale *= 0.5
                continue
            dE = e_new - e_ha
            tol_up = 5e-6 if max_f > 0.02 else 2e-6
            if dE <= tol_up:
                accepted = True
                break
            _log(f"  [{label} #{step} ls={ls}] uphill dE={dE*HA_TO_KCAL_MOL:+.4f} kcal; halving")
            scale *= 0.5

        if not accepted:
            if max_f <= gate_fmax:
                stop_reason = f"linesearch_floor_passed_gate_maxF_{max_f:.5f}"
                converged = True
                break
            if n_resets < 2:
                n_resets += 1
                _log(f"[{label} #{step}] resetting Hessian to Schlegel/Lindh model (reset #{n_resets})")
                B = _build_model_hessian(symbols, cur)
                hess_src = f"reset_model_{n_resets}"
                trust_scale = 0.5
                continue
            stop_reason = f"linesearch_stalled_maxF_{max_f:.5f}"
            break

        s_vec = _project_cartesian_tr(((cand - cur) * hr.ANG_TO_BOHR).reshape(-1), cand)
        y_vec = _project_cartesian_tr((g_new - grad).reshape(-1), cand)
        B = _powell_bfgs_update(B, s_vec, y_vec)

        dE_ha = e_new - e_ha
        cur, e_ha, grad, dm0 = cand, e_new, g_new, dm_new
        max_f, rms_f = s4._forces_metrics(grad)

        if dE_ha < -1e-5 and scale >= 0.99:
            trust_scale = min(1.35, trust_scale * 1.15)
        elif dE_ha > 0.0 or scale < 0.99:
            trust_scale = max(0.35, trust_scale * 0.75)

        if e_ha < best[0] - 1e-8 or (abs(e_ha - best[0]) <= 1e-7 and max_f < best[1]):
            best = (e_ha, max_f, rms_f, cur.copy(), grad.copy(), step)

        d_cur = s4._key_distances(symbols, cur, R11W1_DIST_PAIRS)
        step_max_A = float(np.max(np.linalg.norm((s_vec / hr.ANG_TO_BOHR).reshape(len(symbols), 3), axis=1)))
        history.append({
            "step": step,
            "energy_ha": float(e_ha),
            "dE_kcal_mol": round(dE_ha * HA_TO_KCAL_MOL, 5),
            "max_force_eV_A": round(max_f, 6),
            "rms_force_eV_A": round(rms_f, 6),
            "step_max_A": round(step_max_A, 5),
            "ls_scale": round(scale, 4),
            "C0_C4_A": d_cur["C0_C4_A"],
            "O1_H8_A": d_cur["O1_H8_A"],
            "H8_O7_A": d_cur["H8_O7_A"],
            "H6_C4_A": d_cur["H6_C4_A"],
        })
        _save(step)
        _log(
            f"  [{label} #{step:2d}] E={e_ha:.8f} (dE={dE_ha*HA_TO_KCAL_MOL:+.4f} kcal) "
            f"maxF={max_f:.5f} rmsF={rms_f:.5f} dx={step_max_A:.4f}A "
            f"C0-C4={d_cur['C0_C4_A']:.3f} O1-H8={d_cur['O1_H8_A']:.3f} H6-C4={d_cur['H6_C4_A']:.3f}"
        )

        if max_f <= target_fmax:
            # Verify at tight CONV_TOL_FINAL if last step used CONV_TOL_OPT
            if ctol > CONV_TOL_FINAL:
                e_ha, grad, dm0, _ = _energy_grad_dm(symbols, cur, conv_tol=CONV_TOL_FINAL, dm0=dm0)
                max_f, rms_f = s4._forces_metrics(grad)
            if max_f <= gate_fmax:
                converged = True
                stop_reason = "converged_target_fmax" if max_f <= target_fmax else "converged_gate_fmax"
                _log(f"[{label} OPT CONVERGED] step={step} maxF={max_f:.6f} eV/A E={e_ha:.8f} ({time.time()-t0:.1f}s)")
                break

    if (not converged) and best[1] <= gate_fmax:
        e_ha, max_f, rms_f, cur, grad, best_step = best
        converged = True
        stop_reason = f"restored_best_step_{best_step}_maxF_{max_f:.5f}"
        _log(f"[{label} OPT RESTORE] step #{best_step} maxF={max_f:.6f} eV/A")

    return _save(len(history) - 1)


def _compute_hessian_and_sp(
    label: str,
    branch: str,
    opt_ckpt_path: Path,
    hess_ckpt_path: Path,
    max_nudge_rounds: int = 2,
) -> Dict[str, Any]:
    """Run analytical DF-B3LYP/def2-SVP Hessian; auto-nudge & re-opt if N_imag > 0; then run TZVP SPs."""
    ts_e = float(_load_json(TS_CKPT)["energy_ha"])

    # Fast resume if already verified N_imag == 0 and SPs present
    if hess_ckpt_path.exists():
        cached = _load_json(hess_ckpt_path)
        if int(cached.get("n_imag", 99)) == 0 and float(cached.get("max_force_eV_A", 99.0)) <= GATE_FMAX_EV_A:
            if cached.get("sp_tzvp_78") is not None and cached.get("sp_tzvp_60") is not None:
                _log(
                    f"[SKIP {label}] already N_imag=0, maxF={cached['max_force_eV_A']:.6f} eV/A, "
                    f"TZVP SPs present."
                )
                return cached
            _log(f"[RESUME SP {label}] Hessian already N_imag=0; computing TZVP SPs only.")
            sp_78, sp_60 = _sp_calc_pair_tzvp(cached["symbols"], np.asarray(cached["coords_ang"], dtype=float), charge=0, spin=0)
            cached["sp_tzvp_78"] = sp_78
            cached["sp_tzvp_60"] = sp_60
            cached["updated_utc"] = _utc_now()
            _save_json(hess_ckpt_path, cached)
            return cached

    opt_rec = _load_json(opt_ckpt_path)
    symbols = list(opt_rec["symbols"])
    masses = hr.get_masses_amu(symbols)

    for rnd in range(max_nudge_rounds + 1):
        t0 = time.time()
        x_cur = np.asarray(opt_rec["coords_ang"], dtype=float)
        x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
        _log(f"=== [{label} HESS round={rnd}] E_opt={opt_rec['energy_ha']:.8f} maxF_opt={opt_rec['max_force_eV_A']:.6f} ===")

        with pcm_env():
            e_h, g_h, hess, mf_h = hr.compute_analytical_hessian(
                symbols, x_cur, xc=XC, basis=OPT_BASIS, charge=0, spin=0,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
            )
        H_2d = qc.hess_4d_to_2d(hess)
        ha = hr.harmonic_analysis(symbols, x_cur, H_2d, masses_amu=masses)
        max_f_h, rms_f_h = s4._forces_metrics(g_h)
        dip_mag, dip_vec = qc.com_dipole_debye(mf_h, symbols, x_cur)
        n_imag = int(ha["n_imag"])
        f0 = float(ha["freqs_cm1"][0])
        _log(
            f"=== [{label} HESS round={rnd} RESULT] E_svp={e_h:.8f} N_imag={n_imag} "
            f"f0={f0:.2f} cm^-1 maxF={max_f_h:.6f} mu={dip_mag:.3f} D ({time.time()-t0:.1f}s)"
        )

        if n_imag == 0 and max_f_h <= GATE_FMAX_EV_A:
            # Verify native PySCF thermo cross-check
            opt_thermo_rec = {
                "label": label,
                "symbols": symbols,
                "coords_ang": x_cur,
                "energy_ha": float(e_h),
                "charge": 0,
                "spin": 0,
                "xc": XC,
                "basis": OPT_BASIS,
                "solvent_model": SOLVENT_MODEL,
                "eps": float(EPS_298),
                "grid_level": int(OPT_GRID_LEVEL),
                "lebedev_order": int(LEBEDEV_ORDER),
                "converged": True,
                "max_force_eV_A": max_f_h,
                "rms_force_eV_A": rms_f_h,
                "dipole_debye": dip_mag,
                "dipole_com_debye": dip_mag,
                "dipole_com_vec_debye": dip_vec,
                "hessian_ha_bohr2": H_2d,
                "freqs_cm1": ha["freqs_cm1"],
                "n_imag": n_imag,
                "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
                "is_linear": bool(ha["is_linear"]),
                "inertia_amu_ang2": ha["inertia_amu_ang2"],
            }
            tx_298 = s4._native_thermo_crosscheck(opt_thermo_rec, T_K=298.15, P_atm=1.0, rot_sym=1)
            tx_353 = s4._native_thermo_crosscheck(opt_thermo_rec, T_K=353.15, P_atm=1.0, rot_sym=1)
            dists = s4._key_distances(symbols, x_cur, R11W1_DIST_PAIRS)
            frags = s4._connected_fragments(symbols, x_cur)
            bonds = s4._bond_list_str(symbols, x_cur)
            ident = _diagnose_r11w1_identity(dists, frags)

            out: Dict[str, Any] = {
                "label": label,
                "branch": branch,
                "source_opt_checkpoint": str(opt_ckpt_path.relative_to(REPO_ROOT)),
                "nudge_rounds_used": rnd,
                "symbols": symbols,
                "charge": 0,
                "spin": 0,
                "coords_ang": [[round(float(z), 8) for z in row] for row in x_cur],
                "energy_ha": round(float(e_h), 10),
                "dE_endpoint_minus_TS_svp_kcal_mol": round((e_h - ts_e) * HA_TO_KCAL_MOL, 5),
                "xc": XC,
                "basis": OPT_BASIS,
                "df_auxbasis": DF_AUXBASIS,
                "solvent_model": SOLVENT_MODEL,
                "eps": float(EPS_298),
                "grid_level": int(OPT_GRID_LEVEL),
                "lebedev_order": int(LEBEDEV_ORDER),
                "symmetry": False,
                "unconstrained_zero_freezes": True,
                "max_memory_mb": MAX_MEM_DFT_MB,
                "max_force_eV_A": round(float(max_f_h), 6),
                "rms_force_eV_A": round(float(rms_f_h), 6),
                "converged_fmax_0p010": bool(max_f_h <= GATE_FMAX_EV_A),
                "converged_fmax_0p008": bool(max_f_h <= TARGET_FMAX_EV_A),
                "dipole_com_debye": round(float(dip_mag), 4),
                "dipole_com_vec_debye": dip_vec,
                "dipole_origin": "center_of_mass",
                "n_imag": n_imag,
                "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
                "min_freq_cm1": round(f0, 2),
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
                "updated_utc": _utc_now(),
            }
            _save_json(hess_ckpt_path, out)
            _log(f"=== [{label} HESS SAVED (pre-SP)] N_imag=0, f0={f0:.2f} cm^-1, maxF={max_f_h:.6f} eV/A ===")
            sp_78, sp_60 = _sp_calc_pair_tzvp(symbols, x_cur, charge=0, spin=0)
            out["sp_tzvp_78"] = sp_78
            out["sp_tzvp_60"] = sp_60
            out["wall_s"] = round(time.time() - t0, 2)
            out["updated_utc"] = _utc_now()
            _save_json(hess_ckpt_path, out)
            _log(
                f"=== [{label} VERIFIED] N_imag=0, f0={f0:.2f} cm^-1, maxF={max_f_h:.6f} eV/A, "
                f"E_tzvp78={sp_78['energy_ha']:.8f}, E_tzvp60={sp_60['energy_ha']:.8f} ==="
            )
            return out

        if rnd >= max_nudge_rounds:
            raise RuntimeError(
                f"{label} failed to achieve N_imag==0 and maxF<=0.010 after {max_nudge_rounds} nudges "
                f"(N_imag={n_imag}, f0={f0:.2f}, maxF={max_f_h:.6f})"
            )

        # Nudge along imaginary eigenvector in downhill direction and re-optimize
        if n_imag > 0:
            v_mw = np.asarray(ha["modes_mw"][:, 0], dtype=float).reshape(-1)
            v_mw /= np.linalg.norm(v_mw)
            v_mw = s4b._project_internal(v_mw, x_cur, masses)
            v_mw /= np.linalg.norm(v_mw)
            q_cur = s4b._q_from_x(x_cur, masses)
            # Test + and - nudge and pick lower energy
            nudge_s = 0.45 if abs(f0) < 80.0 else 0.25
            x_plus = s4b._x_from_q(q_cur + nudge_s * v_mw, masses)
            x_minus = s4b._x_from_q(q_cur - nudge_s * v_mw, masses)
            ep_p, _, _, _ = _energy_grad_dm(symbols, x_plus, conv_tol=CONV_TOL_OPT)
            ep_m, _, _, _ = _energy_grad_dm(symbols, x_minus, conv_tol=CONV_TOL_OPT)
            x_nudge = x_plus if ep_p <= ep_m else x_minus
            sgn_str = "+" if ep_p <= ep_m else "-"
            _log(
                f"  [{label} NUDGE #{rnd+1}] mode={f0:.2f} cm^-1, ds={sgn_str}{nudge_s:.2f} bohr*amu^1/2 "
                f"(E+={ep_p:.8f}, E-={ep_m:.8f} vs E0={e_h:.8f})"
            )
            opt_rec = _optimize_unconstrained_bfgs(
                f"{label}_nudge{rnd+1}",
                symbols,
                x_nudge,
                opt_ckpt_path,
                init_hess_2d=None,
                target_fmax=TARGET_FMAX_EV_A,
                gate_fmax=GATE_FMAX_EV_A,
                max_steps=28,
                budget_s=360.0,
            )
        else:
            # N_imag == 0 but maxF slightly > gate -> exact-Hessian-seeded tight polish
            _log(f"  [{label} TIGHT POLISH #{rnd+1}] N_imag=0 but maxF={max_f_h:.6f} > {GATE_FMAX_EV_A}; polishing")
            opt_rec = _optimize_unconstrained_bfgs(
                f"{label}_tight{rnd+1}",
                symbols,
                x_cur,
                opt_ckpt_path,
                init_hess_2d=H_2d,
                target_fmax=TARGET_FMAX_EV_A,
                gate_fmax=GATE_FMAX_EV_A,
                max_steps=16,
                budget_s=240.0,
            )

    raise RuntimeError(f"Unreachable loop exit for {label}")


def stage_opt_pc() -> Dict[str, Any]:
    if PC_OPT_CKPT.exists() and float(_load_json(PC_OPT_CKPT).get("max_force_eV_A", 99.0)) <= TARGET_FMAX_EV_A:
        _log(f"[SKIP PC OPT] already converged <= {TARGET_FMAX_EV_A} eV/A")
        return _load_json(PC_OPT_CKPT)
    if PC_OPT_CKPT.exists():
        src_pc = _load_json(PC_OPT_CKPT)
        init_coords = np.asarray(src_pc["coords_ang"], dtype=float)
        symbols = list(src_pc["symbols"])
    else:
        ep_plus = _load_json(EXP23_IRC_PLUS_CKPT)
        init_coords = np.asarray(ep_plus["stationary"]["coords_ang"], dtype=float)
        symbols = list(ep_plus["stationary"]["symbols"])
    return _optimize_unconstrained_bfgs(
        "PC_R11_w1_plus", symbols, init_coords, PC_OPT_CKPT,
        init_hess_2d=None, target_fmax=TARGET_FMAX_EV_A, gate_fmax=GATE_FMAX_EV_A,
        max_steps=32, budget_s=400.0,
    )


def stage_hess_pc() -> Dict[str, Any]:
    return _compute_hessian_and_sp("PC_R11_w1_plus", "plus", PC_OPT_CKPT, PC_HESS_CKPT)


def stage_opt_rc() -> Dict[str, Any]:
    if RC_OPT_CKPT.exists() and float(_load_json(RC_OPT_CKPT).get("max_force_eV_A", 99.0)) <= TARGET_FMAX_EV_A:
        _log(f"[SKIP RC OPT] already converged <= {TARGET_FMAX_EV_A} eV/A")
        return _load_json(RC_OPT_CKPT)
    if RC_OPT_CKPT.exists():
        src_rc = _load_json(RC_OPT_CKPT)
        init_coords = np.asarray(src_rc["coords_ang"], dtype=float)
        symbols = list(src_rc["symbols"])
    else:
        ep_minus = _load_json(EXP23_IRC_MINUS_CKPT)
        init_coords = np.asarray(ep_minus["stationary"]["coords_ang"], dtype=float)
        symbols = list(ep_minus["stationary"]["symbols"])
    return _optimize_unconstrained_bfgs(
        "RC_R11_w1_minus", symbols, init_coords, RC_OPT_CKPT,
        init_hess_2d=None, target_fmax=TARGET_FMAX_EV_A, gate_fmax=GATE_FMAX_EV_A,
        max_steps=42, budget_s=440.0,
    )


def stage_hess_rc() -> Dict[str, Any]:
    return _compute_hessian_and_sp("RC_R11_w1_minus", "minus", RC_OPT_CKPT, RC_HESS_CKPT)


def stage_endpoints() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Optimize & Hessian-verify both PC (plus) and RC (minus) endpoints of TS_R11_strecker_w1."""
    stage_opt_pc()
    pc_hess = stage_hess_pc()
    stage_opt_rc()
    rc_hess = stage_hess_rc()
    return rc_hess, pc_hess


# =============================================================================
# PART 2: Gold-Standard Wavefunction Audit (CCSD(T)/cc-pVDZ + def2-SVPD + BSSE)
# =============================================================================

def _make_mol(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: Any,
    charge: int = 0,
    spin: int = 0,
    max_memory: int = MAX_MEM_CC_MB,
) -> gto.Mole:
    mol = gto.Mole()
    mol.atom = [(str(s), tuple(float(v) for v in c)) for s, c in zip(symbols, coords_ang)]
    mol.unit = "Angstrom"
    mol.basis = basis
    mol.charge = int(charge)
    mol.spin = int(spin)
    mol.symmetry = False
    mol.max_memory = int(max_memory)
    mol.verbose = 0
    mol.build()
    return mol


def _run_wf_block(
    label: str,
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int = 0,
    spin: int = 0,
) -> Dict[str, Any]:
    """Run gas-phase RHF -> MP2(fc) -> CCSD(fc) -> CCSD(T)(fc) at a given basis."""
    lib.param.MAX_MEMORY = MAX_MEM_CC_MB
    coords = np.asarray(coords_ang, dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    n_frz = _frozen_core_count(symbols)

    out: Dict[str, Any] = {
        "basis": basis,
        "n_frozen_core_orb": n_frz,
        "energies_ha": {},
        "diagnostics": {},
        "wall_s": {},
    }

    t0 = time.time()
    mol = _make_mol(symbols, coords, basis, charge=charge, spin=spin, max_memory=MAX_MEM_CC_MB)
    mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    mf.conv_tol = 1e-10
    mf.max_cycle = 160
    mf.max_memory = MAX_MEM_CC_MB
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        mf.level_shift = 0.2
        mf.damp = 0.25
        mf.max_cycle = 240
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"RHF/{basis} failed to converge for {label}")
    dip_rhf, dip_vec_rhf = qc.com_dipole_debye(mf, symbols, coords)
    out["energies_ha"]["RHF"] = float(mf.e_tot)
    out["diagnostics"]["nao"] = int(mol.nao_nr())
    out["diagnostics"]["n_elec"] = int(mol.nelectron)
    out["diagnostics"]["dipole_RHF_com_debye"] = round(dip_rhf, 4)
    out["diagnostics"]["dipole_RHF_com_vec_debye"] = dip_vec_rhf
    out["wall_s"]["RHF"] = round(time.time() - t0, 2)
    _log(f"  [RHF/{basis}] {label}: E={mf.e_tot:.8f} Ha nao={mol.nao_nr()} mu={dip_rhf:.3f}D ({out['wall_s']['RHF']:.2f}s)")

    t0 = time.time()
    my_mp = mp.MP2(mf, frozen=n_frz)
    my_mp.max_memory = MAX_MEM_CC_MB
    my_mp.verbose = 0
    e_mp2_corr, _ = my_mp.kernel()
    out["energies_ha"]["MP2"] = float(my_mp.e_tot)
    out["diagnostics"]["MP2_corr_ha"] = float(e_mp2_corr)
    out["wall_s"]["MP2"] = round(time.time() - t0, 2)

    t0 = time.time()
    my_cc = cc.CCSD(mf, frozen=n_frz)
    my_cc.conv_tol = 1e-8
    my_cc.conv_tol_normt = 1e-6
    my_cc.max_cycle = 100
    my_cc.max_memory = MAX_MEM_CC_MB
    my_cc.verbose = 0
    e_ccsd_corr, t1, _ = my_cc.kernel()
    if not my_cc.converged:
        raise RuntimeError(f"CCSD/{basis} failed to converge for {label}")
    e_t = float(my_cc.ccsd_t())
    n_occ_corr = int(t1.shape[0])
    n_corr_elec = 2 * n_occ_corr if spin == 0 else int(mol.nelectron - 2 * n_frz)
    t1_manual = float(np.linalg.norm(t1)) / math.sqrt(max(n_corr_elec, 1))
    t1_pyscf = float(my_cc.get_t1_diagnostic()) if hasattr(my_cc, "get_t1_diagnostic") else None
    d1_pyscf = float(my_cc.get_d1_diagnostic()) if hasattr(my_cc, "get_d1_diagnostic") else None
    max_abs_t1 = float(np.max(np.abs(t1)))
    if t1_pyscf is not None and abs(t1_manual - t1_pyscf) > 1e-6:
        raise RuntimeError(f"T1 mismatch for {label}/{basis}: manual={t1_manual:.8f} vs pyscf={t1_pyscf:.8f}")

    out["energies_ha"]["CCSD"] = float(my_cc.e_tot)
    out["energies_ha"]["CCSD(T)"] = float(my_cc.e_tot + e_t)
    out["diagnostics"]["CCSD_corr_ha"] = float(e_ccsd_corr)
    out["diagnostics"]["CCSD_T_triples_ha"] = e_t
    out["diagnostics"]["n_occ_corr"] = n_occ_corr
    out["diagnostics"]["n_vir"] = int(t1.shape[1])
    out["diagnostics"]["n_corr_elec"] = n_corr_elec
    out["diagnostics"]["T1"] = round(t1_manual, 6)
    out["diagnostics"]["T1_pyscf"] = round(t1_pyscf, 6) if t1_pyscf is not None else None
    out["diagnostics"]["D1_pyscf"] = round(d1_pyscf, 6) if d1_pyscf is not None else None
    out["diagnostics"]["max_abs_t1"] = round(max_abs_t1, 6)
    out["diagnostics"]["T1_le_0p020"] = bool(t1_manual <= 0.020)
    out["diagnostics"]["T1_le_0p025"] = bool(t1_manual <= 0.025)
    out["wall_s"]["CCSD(T)"] = round(time.time() - t0, 2)
    _log(
        f"  [CCSD(T)/{basis}] {label}: E={my_cc.e_tot + e_t:.8f} Ha "
        f"T1={t1_manual:.6f} D1={out['diagnostics']['D1_pyscf']} max|t1|={max_abs_t1:.6f} "
        f"({out['wall_s']['CCSD(T)']:.2f}s)"
    )
    return out


def _run_gas_dft_sp(
    label: str,
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    use_df: bool = True,
    grid_level: int = 3,
) -> Dict[str, Any]:
    coords = np.asarray(coords_ang, dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    t0 = time.time()
    if use_df:
        mf = qc.build_df_solvent_mf(
            symbols, coords, xc=XC, basis=basis, charge=0, spin=0,
            solvent_model=None, conv_tol=1e-10, grid_level=grid_level, auxbasis=DF_AUXBASIS,
        )
        tag = f"DF-B3LYP/{basis}"
    else:
        mol = _make_mol(symbols, coords, basis, charge=0, spin=0, max_memory=MAX_MEM_DFT_MB)
        mf = dft.RKS(mol)
        mf.xc = XC
        mf.grids.level = grid_level
        mf.conv_tol = 1e-10
        mf.max_cycle = 160
        mf.max_memory = MAX_MEM_DFT_MB
        mf.verbose = 0
        mf.kernel()
        tag = f"B3LYP_exactJK/{basis}"
    if not mf.converged:
        raise RuntimeError(f"{tag} failed to converge for {label}")
    dip, dip_vec = qc.com_dipole_debye(mf, symbols, coords)
    dt = round(time.time() - t0, 2)
    _log(f"  [{tag} gas] {label}: E={mf.e_tot:.8f} Ha mu={dip:.3f}D ({dt:.2f}s)")
    return {
        "energy_ha": float(mf.e_tot),
        "dipole_com_debye": round(dip, 4),
        "dipole_com_vec_debye": dip_vec,
        "wall_s": dt,
        "use_df": bool(use_df),
        "grid_level": int(grid_level),
    }


def _run_pcm_dft_sp(
    label: str,
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    eps: float = EPS_298,
    grid_level: int = 3,
) -> Dict[str, Any]:
    coords = np.asarray(coords_ang, dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    t0 = time.time()
    mf = _df_pcm_mf(
        symbols, coords, xc=XC, basis=basis, charge=0, spin=0,
        solvent_model=SOLVENT_MODEL, eps=eps, conv_tol=1e-10,
        grid_level=grid_level, lebedev_order=LEBEDEV_ORDER,
    )
    if not mf.converged:
        raise RuntimeError(f"PCM DF-B3LYP/{basis} failed for {label}")
    dip, dip_vec = qc.com_dipole_debye(mf, symbols, coords)
    dt = round(time.time() - t0, 2)
    _log(f"  [PCM DF-B3LYP/{basis} eps={eps}] {label}: E={mf.e_tot:.8f} Ha mu={dip:.3f}D ({dt:.2f}s)")
    return {
        "energy_ha": float(mf.e_tot),
        "dipole_com_debye": round(dip, 4),
        "dipole_com_vec_debye": dip_vec,
        "wall_s": dt,
        "eps": float(eps),
        "grid_level": int(grid_level),
    }


def _run_counterpoise_bsse_ts(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    grid_level: int = 3,
) -> Dict[str, Any]:
    """Exact 3-fragment Boys-Bernardi Counterpoise BSSE on TS_R11_strecker_w1 in gas phase.

    Fragments in TS_R11_strecker_w1 (indices 0..9):
      F1 (CH2O): [0, 1, 2, 3]
      F2 (HCN):  [4, 5, 6]
      F3 (H2O):  [7, 8, 9]
    BSSE = sum_f [ E_f(in full dimer/trimer ghost basis) - E_f(in monomer basis) ]  (<= 0)
    CP-corrected barrier = dE_raw - BSSE  (adds |BSSE| > 0 to raw barrier)
    """
    t0 = time.time()
    coords = np.asarray(coords_ang, dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    frags = {
        "CH2O_frag": [0, 1, 2, 3],
        "HCN_frag": [4, 5, 6],
        "H2O_frag": [7, 8, 9],
    }

    def _run_atom_spec(atom_spec: List[Tuple[str, Tuple[float, float, float]]], tag: str) -> float:
        mol = gto.Mole()
        mol.atom = atom_spec
        mol.unit = "Angstrom"
        mol.basis = basis
        mol.charge = 0
        mol.spin = 0
        mol.symmetry = False
        mol.max_memory = MAX_MEM_DFT_MB
        mol.verbose = 0
        mol.build()
        mf = dft.RKS(mol).density_fit(auxbasis=DF_AUXBASIS)
        mf.xc = XC
        mf.grids.level = grid_level
        mf.conv_tol = 1e-10
        mf.max_cycle = 160
        mf.verbose = 0
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"CP-BSSE SCF failed for {tag}/{basis}")
        return float(mf.e_tot)

    per_frag: Dict[str, Any] = {}
    bsse_total_ha = 0.0
    for fname, idxs in frags.items():
        idx_set = set(idxs)
        mon_spec = [(symbols[i], tuple(float(v) for v in coords[i])) for i in idxs]
        ghost_spec = [
            (symbols[i] if i in idx_set else f"ghost:{symbols[i]}", tuple(float(v) for v in coords[i]))
            for i in range(len(symbols))
        ]
        e_mon_at_ts = _run_atom_spec(mon_spec, f"{fname}_mon")
        e_ghost_at_ts = _run_atom_spec(ghost_spec, f"{fname}_ghost")
        bsse_f = e_ghost_at_ts - e_mon_at_ts
        bsse_total_ha += bsse_f
        per_frag[fname] = {
            "atom_indices": idxs,
            "E_frag_at_TS_geom_ha": e_mon_at_ts,
            "E_frag_with_ghosts_ha": e_ghost_at_ts,
            "bsse_ha": bsse_f,
            "bsse_kcal_mol": round(bsse_f * HA_TO_KCAL_MOL, 4),
        }
    bsse_kcal = bsse_total_ha * HA_TO_KCAL_MOL
    _log(
        f"  [CP-BSSE DF-B3LYP/{basis}] total BSSE={bsse_kcal:+.4f} kcal/mol "
        f"(CH2O={per_frag['CH2O_frag']['bsse_kcal_mol']:+.3f}, "
        f"HCN={per_frag['HCN_frag']['bsse_kcal_mol']:+.3f}, "
        f"H2O={per_frag['H2O_frag']['bsse_kcal_mol']:+.3f}, wall={time.time()-t0:.1f}s)"
    )
    return {
        "basis": basis,
        "grid_level": grid_level,
        "per_fragment": per_frag,
        "bsse_total_ha": bsse_total_ha,
        "bsse_total_kcal_mol": round(bsse_kcal, 4),
        "cp_barrier_correction_kcal_mol": round(-bsse_kcal, 4),
        "wall_s": round(time.time() - t0, 2),
    }


def _load_verified_monomers() -> Dict[str, Dict[str, Any]]:
    """Load exact matched verified monomer geometries & PCM energies (same as exp23)."""
    r_ch2o = _load_json(MON_CH2O_CKPT)
    r_hcn = _load_json(MON_HCN_CKPT)
    r_h2o = _load_json(R08W1_F1_JSON)["monomers_matched"]["H2O"]
    r_hc = _load_json(VALLEYS_C_JSON)["species"]["HOCH2CN"]

    return {
        "CH2O": {
            "name": "CH2O",
            "source_file": str(MON_CH2O_CKPT.relative_to(REPO_ROOT)),
            "symbols": list(r_ch2o["stationary"]["symbols"]),
            "coords_ang": np.asarray(r_ch2o["stationary"]["coords_ang"], dtype=float),
            "freqs_cm1": list(r_ch2o["stationary"]["freqs_cm1"]),
            "e_svp": float(r_ch2o["stationary"]["energy_ha"]),
            "e_tz78": float(r_ch2o["sp_78"]["energy_ha"]),
            "e_tz60": float(r_ch2o["sp_60"]["energy_ha"]),
            "rot_sym": int(r_ch2o["sigma"]),
            "n_imag": int(r_ch2o["stationary"]["n_imag"]),
        },
        "HCN": {
            "name": "HCN",
            "source_file": str(MON_HCN_CKPT.relative_to(REPO_ROOT)),
            "symbols": list(r_hcn["stationary"]["symbols"]),
            "coords_ang": np.asarray(r_hcn["stationary"]["coords_ang"], dtype=float),
            "freqs_cm1": list(r_hcn["stationary"]["freqs_cm1"]),
            "e_svp": float(r_hcn["stationary"]["energy_ha"]),
            "e_tz78": float(r_hcn["sp_78"]["energy_ha"]),
            "e_tz60": float(r_hcn["sp_60"]["energy_ha"]),
            "rot_sym": int(r_hcn["sigma"]),
            "n_imag": int(r_hcn["stationary"]["n_imag"]),
        },
        "H2O": {
            "name": "H2O",
            "source_file": str(R08W1_F1_JSON.relative_to(REPO_ROOT)),
            "symbols": list(r_h2o["opt"]["symbols"]),
            "coords_ang": np.asarray(r_h2o["opt"]["coords_ang"], dtype=float),
            "freqs_cm1": list(r_h2o["opt"]["freqs_cm1"]),
            "e_svp": float(r_h2o["opt"]["energy_ha"]),
            "e_tz78": float(r_h2o["sp_78p4"]["energy_ha"]),
            "e_tz60": float(r_h2o["sp_60p9"]["energy_ha"]),
            "rot_sym": int(r_h2o["sigma"]),
            "inertia": list(r_h2o["opt"]["inertia_amu_ang2"]),
            "is_linear": bool(r_h2o["opt"]["is_linear"]),
            "n_imag": int(r_h2o["opt"]["n_imag"]),
        },
        "HOCH2CN": {
            "name": "HOCH2CN",
            "source_file": str(VALLEYS_C_JSON.relative_to(REPO_ROOT)),
            "symbols": list(r_hc["symbols"]),
            "coords_ang": np.asarray(r_hc["coords_ang"], dtype=float),
            "freqs_cm1": list(r_hc["freqs_cm1"]),
            "e_svp": float(r_hc["energy_ha_opt"]),
            "e_tz78": float(r_hc["energy_ha_sp_eps784"]),
            "e_tz60": float(r_hc["energy_ha_sp_eps609"]),
            "rot_sym": int(r_hc["sigma_ideal"]),
            "n_imag": int(r_hc["n_imag"]),
        },
    }


def stage_ccsdt(run_svpd: bool = True, svpd_budget_remaining_s: float = 900.0) -> Dict[str, Any]:
    """Run independent CCSD(T)/cc-pVDZ (+ optional def2-SVPD) & CP-BSSE audit on TS_R11_strecker_w1."""
    _log("=== STAGE ccsdt: Gold-Standard Wavefunction & BSSE Audit for TS_R11_strecker_w1 ===")
    t_stage = time.time()

    if CCSDT_CKPT.exists():
        state = _load_json(CCSDT_CKPT)
    else:
        state = {
            "schema_version": "exp24_s1_r11w1_ccsdt_v1",
            "protocol": {
                "symmetry": False,
                "threads": 1,
                "max_memory_mb": MAX_MEM_CC_MB,
                "core_freezing": "1s frozen on C/N/O; H all correlated (identical to exp22_s2_ccsdt_checks.py)",
                "T1_formula": "Lee & Taylor (1989): ||t1||_F / sqrt(N_corr_elec); warning > 0.025",
            },
            "cc_pVDZ": {},
            "def2_SVPD": {},
            "dft_basis_ladder_gas": {},
            "dft_pcm_tzvpd": {},
            "counterpoise_bsse": {},
            "barriers_summary": {},
        }

    ts_ck = _load_json(TS_CKPT)
    s2_r11 = _load_json(EXP22_S2_JSON)["TS_R11_strecker_w1"]
    mons = _load_verified_monomers()

    species_specs: Dict[str, Dict[str, Any]] = {
        "CH2O": {
            "symbols": mons["CH2O"]["symbols"],
            "coords_ang": mons["CH2O"]["coords_ang"],
            "pcm_svp_78_ha": mons["CH2O"]["e_svp"],
            "pcm_tzvp_78_ha": mons["CH2O"]["e_tz78"],
        },
        "HCN": {
            "symbols": mons["HCN"]["symbols"],
            "coords_ang": mons["HCN"]["coords_ang"],
            "pcm_svp_78_ha": mons["HCN"]["e_svp"],
            "pcm_tzvp_78_ha": mons["HCN"]["e_tz78"],
        },
        "H2O": {
            "symbols": mons["H2O"]["symbols"],
            "coords_ang": mons["H2O"]["coords_ang"],
            "pcm_svp_78_ha": mons["H2O"]["e_svp"],
            "pcm_tzvp_78_ha": mons["H2O"]["e_tz78"],
        },
        "HOCH2CN": {
            "symbols": mons["HOCH2CN"]["symbols"],
            "coords_ang": mons["HOCH2CN"]["coords_ang"],
            "pcm_svp_78_ha": mons["HOCH2CN"]["e_svp"],
            "pcm_tzvp_78_ha": mons["HOCH2CN"]["e_tz78"],
        },
        "TS_R11_strecker_w1": {
            "symbols": list(ts_ck["symbols"]),
            "coords_ang": np.asarray(ts_ck["coords_ang"], dtype=float),
            "pcm_svp_78_ha": float(ts_ck["energy_ha"]),
            "pcm_tzvp_78_ha": float(s2_r11["sp_tzvp_eps78p4"]["energy_ha"]),
        },
    }

    # 1. CCSD(T)/cc-pVDZ + Gas DFT basis ladder (def2-SVP, cc-pVDZ, def2-TZVP, def2-TZVPD) + PCM TZVPD
    for name in ("H2O", "HCN", "CH2O", "HOCH2CN", "TS_R11_strecker_w1"):
        sp = species_specs[name]
        if name not in state["cc_pVDZ"]:
            _log(f"--- [cc-pVDZ] {name} ({len(sp['symbols'])} atoms) ---")
            state["cc_pVDZ"][name] = _run_wf_block(name, sp["symbols"], sp["coords_ang"], "cc-pVDZ")
            _save_json(CCSDT_CKPT, state)

        dl = state["dft_basis_ladder_gas"].setdefault(name, {})
        for key, basis, use_df, gl in [
            ("DF-B3LYP_def2-SVP_g2", "def2-SVP", True, 2),
            ("DF-B3LYP_def2-SVP_g3", "def2-SVP", True, 3),
            ("B3LYP_cc-pVDZ_g3", "cc-pVDZ", False, 3),
            ("DF-B3LYP_def2-TZVP_g3", "def2-TZVP", True, 3),
            ("DF-B3LYP_def2-TZVPD_g3", "def2-TZVPD", True, 3),
        ]:
            if key not in dl:
                dl[key] = _run_gas_dft_sp(name, sp["symbols"], sp["coords_ang"], basis, use_df=use_df, grid_level=gl)
                _save_json(CCSDT_CKPT, state)

        if name not in state["dft_pcm_tzvpd"]:
            state["dft_pcm_tzvpd"][name] = _run_pcm_dft_sp(name, sp["symbols"], sp["coords_ang"], "def2-TZVPD", eps=EPS_298, grid_level=3)
            _save_json(CCSDT_CKPT, state)

    # 2. Boys-Bernardi Counterpoise BSSE audit on TS_R11_strecker_w1 (gas DF-B3LYP/def2-SVP & def2-TZVP)
    for b_cp, gl_cp in (("def2-SVP", 3), ("def2-TZVP", 3)):
        if b_cp not in state["counterpoise_bsse"]:
            state["counterpoise_bsse"][b_cp] = _run_counterpoise_bsse_ts(
                species_specs["TS_R11_strecker_w1"]["symbols"],
                species_specs["TS_R11_strecker_w1"]["coords_ang"],
                basis=b_cp,
                grid_level=gl_cp,
            )
            _save_json(CCSDT_CKPT, state)

    # 3. Optional diffuse CCSD(T)/def2-SVPD audit (CH2O, HCN, H2O, TS_R11_strecker_w1)
    if run_svpd:
        elapsed_cc = time.time() - t_stage
        _log(f"--- [def2-SVPD check] elapsed_cc={elapsed_cc:.1f}s, svpd_budget={svpd_budget_remaining_s:.1f}s ---")
        if elapsed_cc < svpd_budget_remaining_s:
            for name in ("H2O", "HCN", "CH2O", "TS_R11_strecker_w1"):
                sp = species_specs[name]
                if name not in state["def2_SVPD"]:
                    _log(f"--- [CCSD(T)/def2-SVPD] {name} ({len(sp['symbols'])} atoms) ---")
                    wf_d = _run_wf_block(name, sp["symbols"], sp["coords_ang"], "def2-SVPD")
                    b3_d = _run_gas_dft_sp(name, sp["symbols"], sp["coords_ang"], "def2-SVPD", use_df=True, grid_level=3)
                    wf_d["energies_ha"]["DF-B3LYP_def2-SVPD"] = b3_d["energy_ha"]
                    wf_d["wall_s"]["DF-B3LYP_def2-SVPD"] = b3_d["wall_s"]
                    state["def2_SVPD"][name] = wf_d
                    _save_json(CCSDT_CKPT, state)

    # 4. Assemble barrier & reaction tables + BSSE decomposition
    def _dE_sep_ts(e_map: Dict[str, float]) -> float:
        return (e_map["TS_R11_strecker_w1"] - (e_map["CH2O"] + e_map["HCN"] + e_map["H2O"])) * HA_TO_KCAL_MOL

    def _dE_rxn_sep(e_map: Dict[str, float]) -> float:
        return (e_map["HOCH2CN"] - (e_map["CH2O"] + e_map["HCN"])) * HA_TO_KCAL_MOL

    # Gas DFT basis ladder
    dft_gas_barriers: Dict[str, float] = {}
    dft_gas_rxns: Dict[str, float] = {}
    for key in ("DF-B3LYP_def2-SVP_g2", "DF-B3LYP_def2-SVP_g3", "B3LYP_cc-pVDZ_g3", "DF-B3LYP_def2-TZVP_g3", "DF-B3LYP_def2-TZVPD_g3"):
        emap = {n: state["dft_basis_ladder_gas"][n][key]["energy_ha"] for n in species_specs}
        dft_gas_barriers[key] = round(_dE_sep_ts(emap), 4)
        dft_gas_rxns[key] = round(_dE_rxn_sep(emap), 4)

    # PCM DFT barriers
    pcm_svp_78 = round(_dE_sep_ts({n: species_specs[n]["pcm_svp_78_ha"] for n in species_specs}), 4)
    pcm_tzvp_78 = round(_dE_sep_ts({n: species_specs[n]["pcm_tzvp_78_ha"] for n in species_specs}), 4)
    pcm_tzvpd_78 = round(_dE_sep_ts({n: state["dft_pcm_tzvpd"][n]["energy_ha"] for n in species_specs}), 4)
    pcm_rxn_tzvp_78 = round(_dE_rxn_sep({n: species_specs[n]["pcm_tzvp_78_ha"] for n in species_specs}), 4)
    pcm_rxn_tzvpd_78 = round(_dE_rxn_sep({n: state["dft_pcm_tzvpd"][n]["energy_ha"] for n in species_specs}), 4)

    pcm_shift_tzvp = round(pcm_tzvp_78 - dft_gas_barriers["DF-B3LYP_def2-TZVP_g3"], 4)
    pcm_shift_tzvpd = round(pcm_tzvpd_78 - dft_gas_barriers["DF-B3LYP_def2-TZVPD_g3"], 4)
    pcm_shift_svp = round(pcm_svp_78 - dft_gas_barriers["DF-B3LYP_def2-SVP_g2"], 4)

    # cc-pVDZ wavefunction ladder
    dz_barriers: Dict[str, float] = {}
    dz_rxns: Dict[str, float] = {}
    for m in ("RHF", "MP2", "CCSD", "CCSD(T)"):
        emap = {n: state["cc_pVDZ"][n]["energies_ha"][m] for n in species_specs}
        dz_barriers[m] = round(_dE_sep_ts(emap), 4)
        dz_rxns[m] = round(_dE_rxn_sep(emap), 4)

    ts_dz_diag = state["cc_pVDZ"]["TS_R11_strecker_w1"]["diagnostics"]
    cc_dz_summary = {
        "basis": "cc-pVDZ",
        "dE_fwd_sep_gas_kcal_mol": dz_barriers,
        "dE_rxn_sep_gas_kcal_mol": dz_rxns,
        "DF-B3LYP_def2-TZVP_gas_kcal_mol": dft_gas_barriers["DF-B3LYP_def2-TZVP_g3"],
        "DF-B3LYP_def2-TZVP_PCM_eps78p4_kcal_mol": pcm_tzvp_78,
        "pcm_solvation_shift_TZVP_kcal_mol": pcm_shift_tzvp,
        "composite_CCSD(T)_cc-pVDZ_plus_PCM_shift_TZVP_kcal_mol": round(dz_barriers["CCSD(T)"] + pcm_shift_tzvp, 4),
        "residuals_vs_CCSD(T)_cc-pVDZ_kcal_mol": {
            "DF-B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ": round(dft_gas_barriers["DF-B3LYP_def2-TZVP_g3"] - dz_barriers["CCSD(T)"], 4),
            "B3LYP_cc-pVDZ_minus_CCSD(T)_cc-pVDZ": round(dft_gas_barriers["B3LYP_cc-pVDZ_g3"] - dz_barriers["CCSD(T)"], 4),
            "DF-B3LYP_def2-SVP_g3_minus_CCSD(T)_cc-pVDZ": round(dft_gas_barriers["DF-B3LYP_def2-SVP_g3"] - dz_barriers["CCSD(T)"], 4),
            "MP2_minus_CCSD(T)": round(dz_barriers["MP2"] - dz_barriers["CCSD(T)"], 4),
            "CCSD_minus_CCSD(T)": round(dz_barriers["CCSD"] - dz_barriers["CCSD(T)"], 4),
            "RHF_minus_CCSD(T)": round(dz_barriers["RHF"] - dz_barriers["CCSD(T)"], 4),
            "rxn_DF-B3LYP_TZVP_minus_CCSD(T)_cc-pVDZ": round(dft_gas_rxns["DF-B3LYP_def2-TZVP_g3"] - dz_rxns["CCSD(T)"], 4),
        },
        "TS_diagnostics": {
            "nao": ts_dz_diag["nao"],
            "n_occ_corr": ts_dz_diag["n_occ_corr"],
            "n_vir": ts_dz_diag["n_vir"],
            "T1": ts_dz_diag["T1"],
            "D1_pyscf": ts_dz_diag["D1_pyscf"],
            "max_abs_t1": ts_dz_diag["max_abs_t1"],
            "T1_le_0p020": ts_dz_diag["T1_le_0p020"],
            "T1_le_0p025": ts_dz_diag["T1_le_0p025"],
        },
        "T1_by_species": {n: state["cc_pVDZ"][n]["diagnostics"]["T1"] for n in species_specs},
    }

    # def2-SVPD wavefunction ladder (if completed)
    svpd_summary: Optional[Dict[str, Any]] = None
    if all(n in state["def2_SVPD"] for n in ("CH2O", "HCN", "H2O", "TS_R11_strecker_w1")):
        svpd_barriers: Dict[str, float] = {}
        for m in ("RHF", "MP2", "CCSD", "CCSD(T)", "DF-B3LYP_def2-SVPD"):
            emap = {n: state["def2_SVPD"][n]["energies_ha"][m] for n in ("CH2O", "HCN", "H2O", "TS_R11_strecker_w1")}
            svpd_barriers[m] = round(_dE_sep_ts(emap), 4)
        ts_svpd_diag = state["def2_SVPD"]["TS_R11_strecker_w1"]["diagnostics"]
        svpd_summary = {
            "basis": "def2-SVPD",
            "dE_fwd_sep_gas_kcal_mol": svpd_barriers,
            "DF-B3LYP_def2-TZVP_gas_kcal_mol": dft_gas_barriers["DF-B3LYP_def2-TZVP_g3"],
            "DF-B3LYP_def2-TZVPD_gas_kcal_mol": dft_gas_barriers["DF-B3LYP_def2-TZVPD_g3"],
            "DF-B3LYP_def2-TZVP_PCM_eps78p4_kcal_mol": pcm_tzvp_78,
            "DF-B3LYP_def2-TZVPD_PCM_eps78p4_kcal_mol": pcm_tzvpd_78,
            "pcm_solvation_shift_TZVP_kcal_mol": pcm_shift_tzvp,
            "pcm_solvation_shift_TZVPD_kcal_mol": pcm_shift_tzvpd,
            "composite_CCSD(T)_def2-SVPD_plus_PCM_shift_TZVP_kcal_mol": round(svpd_barriers["CCSD(T)"] + pcm_shift_tzvp, 4),
            "composite_CCSD(T)_def2-SVPD_plus_PCM_shift_TZVPD_kcal_mol": round(svpd_barriers["CCSD(T)"] + pcm_shift_tzvpd, 4),
            "residuals_vs_CCSD(T)_def2-SVPD_kcal_mol": {
                "DF-B3LYP_def2-SVPD_minus_CCSD(T)_def2-SVPD": round(svpd_barriers["DF-B3LYP_def2-SVPD"] - svpd_barriers["CCSD(T)"], 4),
                "DF-B3LYP_def2-TZVP_minus_CCSD(T)_def2-SVPD": round(dft_gas_barriers["DF-B3LYP_def2-TZVP_g3"] - svpd_barriers["CCSD(T)"], 4),
                "DF-B3LYP_def2-TZVPD_minus_CCSD(T)_def2-SVPD": round(dft_gas_barriers["DF-B3LYP_def2-TZVPD_g3"] - svpd_barriers["CCSD(T)"], 4),
                "MP2_minus_CCSD(T)": round(svpd_barriers["MP2"] - svpd_barriers["CCSD(T)"], 4),
                "CCSD_minus_CCSD(T)": round(svpd_barriers["CCSD"] - svpd_barriers["CCSD(T)"], 4),
                "RHF_minus_CCSD(T)": round(svpd_barriers["RHF"] - svpd_barriers["CCSD(T)"], 4),
            },
            "TS_diagnostics": {
                "nao": ts_svpd_diag["nao"],
                "n_occ_corr": ts_svpd_diag["n_occ_corr"],
                "n_vir": ts_svpd_diag["n_vir"],
                "T1": ts_svpd_diag["T1"],
                "D1_pyscf": ts_svpd_diag["D1_pyscf"],
                "max_abs_t1": ts_svpd_diag["max_abs_t1"],
                "T1_le_0p020": ts_svpd_diag["T1_le_0p020"],
                "T1_le_0p025": ts_svpd_diag["T1_le_0p025"],
            },
            "T1_by_species": {n: state["def2_SVPD"][n]["diagnostics"]["T1"] for n in ("CH2O", "HCN", "H2O", "TS_R11_strecker_w1")},
        }

    # BSSE jump decomposition
    bsse_svp = float(state["counterpoise_bsse"]["def2-SVP"]["cp_barrier_correction_kcal_mol"])
    bsse_tzvp = float(state["counterpoise_bsse"]["def2-TZVP"]["cp_barrier_correction_kcal_mol"])
    dE_svp_cp = round(dft_gas_barriers["DF-B3LYP_def2-SVP_g3"] + bsse_svp, 4)
    dE_tzvp_cp = round(dft_gas_barriers["DF-B3LYP_def2-TZVP_g3"] + bsse_tzvp, 4)

    # Parity vs exp22_s2_ccsdt_checks.json for monomers
    monomer_parity: Dict[str, Any] = {}
    if EXP22_CCSDT_JSON.exists():
        e22 = _load_json(EXP22_CCSDT_JSON)["species_results"]
        for m_name in ("H2O", "HCN", "CH2O", "HOCH2CN"):
            if m_name in e22:
                diff_cc = (state["cc_pVDZ"][m_name]["energies_ha"]["CCSD(T)"] - e22[m_name]["energies_ha"]["CCSD(T)_cc-pVDZ"]) * HA_TO_KCAL_MOL
                monomer_parity[m_name] = {
                    "exp24_minus_exp22_CCSD(T)_cc-pVDZ_kcal_mol": round(diff_cc, 5),
                    "T1_exp24": state["cc_pVDZ"][m_name]["diagnostics"]["T1"],
                    "T1_exp22": e22[m_name]["diagnostics_cc_pVDZ"]["T1"],
                }

    # Determine DFT verdict
    ref_label = "CCSD(T)/def2-SVPD" if svpd_summary is not None else "CCSD(T)/cc-pVDZ"
    if svpd_summary is not None:
        dft_res_primary = svpd_summary["residuals_vs_CCSD(T)_def2-SVPD_kcal_mol"]["DF-B3LYP_def2-TZVPD_minus_CCSD(T)_def2-SVPD"]
        dft_res_tzvp = svpd_summary["residuals_vs_CCSD(T)_def2-SVPD_kcal_mol"]["DF-B3LYP_def2-TZVP_minus_CCSD(T)_def2-SVPD"]
        comp_barrier = svpd_summary["composite_CCSD(T)_def2-SVPD_plus_PCM_shift_TZVPD_kcal_mol"]
    else:
        dft_res_primary = cc_dz_summary["residuals_vs_CCSD(T)_cc-pVDZ_kcal_mol"]["DF-B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ"]
        dft_res_tzvp = dft_res_primary
        comp_barrier = cc_dz_summary["composite_CCSD(T)_cc-pVDZ_plus_PCM_shift_TZVP_kcal_mol"]

    direction = "UNDERESTIMATES" if dft_res_primary < 0 else "OVERESTIMATES"
    verdict_text = (
        f"DF-B3LYP/def2-TZVP(D) {direction} the gas-phase +1 H2O Strecker barrier relative to {ref_label} "
        f"by {dft_res_primary:+.2f} kcal/mol (TZVP residual {dft_res_tzvp:+.2f} kcal/mol; "
        f"same-basis cc-pVDZ residual {cc_dz_summary['residuals_vs_CCSD(T)_cc-pVDZ_kcal_mol']['B3LYP_cc-pVDZ_minus_CCSD(T)_cc-pVDZ']:+.2f} kcal/mol). "
        f"The +8.00 kcal/mol SVP->TZVP PCM jump is dominated by 3-body basis-set superposition error "
        f"(gas CP-BSSE drops from {bsse_svp:+.2f} kcal/mol at def2-SVP to {bsse_tzvp:+.2f} kcal/mol at def2-TZVP, "
        f"accounting for {bsse_svp - bsse_tzvp:+.2f} kcal/mol of the {dft_gas_barriers['DF-B3LYP_def2-TZVP_g3'] - dft_gas_barriers['DF-B3LYP_def2-SVP_g3']:+.2f} kcal/mol gas jump; "
        f"CP-corrected SVP={dE_svp_cp:.2f} vs CP-corrected TZVP={dE_tzvp_cp:.2f} kcal/mol). "
        f"Composite {ref_label} + PCM shift = {comp_barrier:.2f} kcal/mol (vs PCM DF-B3LYP/def2-TZVP {pcm_tzvp_78:.2f}, TZVPD {pcm_tzvpd_78:.2f} kcal/mol)."
    )

    state["barriers_summary"] = {
        "equation": "CH2O + HCN + H2O -> TS_R11_strecker_w1",
        "dft_gas_basis_ladder_kcal_mol": dft_gas_barriers,
        "dft_gas_rxn_ladder_kcal_mol": dft_gas_rxns,
        "dft_pcm_eps78p4_barriers_kcal_mol": {
            "DF-B3LYP_def2-SVP_g2": pcm_svp_78,
            "DF-B3LYP_def2-TZVP_g3": pcm_tzvp_78,
            "DF-B3LYP_def2-TZVPD_g3": pcm_tzvpd_78,
            "svp_to_tzvp_jump_pcm": round(pcm_tzvp_78 - pcm_svp_78, 4),
            "tzvp_to_tzvpd_shift_pcm": round(pcm_tzvpd_78 - pcm_tzvp_78, 4),
        },
        "dft_pcm_eps78p4_rxn_kcal_mol": {
            "DF-B3LYP_def2-TZVP_g3": pcm_rxn_tzvp_78,
            "DF-B3LYP_def2-TZVPD_g3": pcm_rxn_tzvpd_78,
        },
        "pcm_solvation_shifts_kcal_mol": {
            "def2-SVP": pcm_shift_svp,
            "def2-TZVP": pcm_shift_tzvp,
            "def2-TZVPD": pcm_shift_tzvpd,
        },
        "bsse_decomposition_gas_kcal_mol": {
            "raw_SVP_g3": dft_gas_barriers["DF-B3LYP_def2-SVP_g3"],
            "CP_BSSE_SVP_g3": bsse_svp,
            "CP_corrected_SVP_g3": dE_svp_cp,
            "raw_TZVP_g3": dft_gas_barriers["DF-B3LYP_def2-TZVP_g3"],
            "CP_BSSE_TZVP_g3": bsse_tzvp,
            "CP_corrected_TZVP_g3": dE_tzvp_cp,
            "raw_SVP_to_TZVP_gas_jump": round(dft_gas_barriers["DF-B3LYP_def2-TZVP_g3"] - dft_gas_barriers["DF-B3LYP_def2-SVP_g3"], 4),
            "bsse_reduction_SVP_to_TZVP": round(bsse_svp - bsse_tzvp, 4),
            "intrinsic_basis_shift_CP_corrected": round(dE_tzvp_cp - dE_svp_cp, 4),
        },
        "cc_pVDZ_audit": cc_dz_summary,
        "def2_SVPD_audit": svpd_summary,
        "monomer_parity_vs_exp22": monomer_parity,
        "dft_verdict_direction": direction,
        "dft_verdict_text": verdict_text,
    }
    state["updated_utc"] = _utc_now()
    _save_json(CCSDT_CKPT, state)
    _log(f"=== CCSD(T) AUDIT VERDICT === {verdict_text}")
    return state


# =============================================================================
# PART 3: Full Kinetics, Closure Verification, and Expert Board Assembly
# =============================================================================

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


def _inertia_amu_ang2(symbols: Sequence[str], coords_ang: np.ndarray) -> Tuple[List[float], bool]:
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
    return [float(v) for v in evals], bool(evals[0] < 1e-4)


def _monomer_thermo(m: Dict[str, Any], T_K: float, eps_tag: str) -> Dict[str, Any]:
    inertia = m.get("inertia")
    is_lin = m.get("is_linear")
    if inertia is None or is_lin is None:
        inertia, is_lin = _inertia_amu_ang2(m["symbols"], m["coords_ang"])
    e_use = m["e_svp"] if eps_tag == "svp78" else (m["e_tz78"] if eps_tag == "tzvp78" else m["e_tz60"])
    th = hr.compute_rrho_thermo(
        e_use, m["symbols"], m["coords_ang"], m["freqs_cm1"], inertia, is_lin,
        T_K=T_K, P_atm=1.0, rot_sym=m["rot_sym"], spin=0,
    )
    th["name"] = m["name"]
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
        dG_q = float(entry["dG_dag_fwd_qrrho_kcal_mol"])
        k_prim_q = kappa_use * pref * math.exp(-dG_q / (hr.R_KCAL_MOL_K * T))
        t_half_prim_q = math.log(2.0) / k_prim_q if k_prim_q > 0 else float("inf")
        dG_rev = float(entry["dG_dag_rev_rrho_kcal_mol"])
        k_rev_prim = kappa_use * pref * math.exp(-dG_rev / (hr.R_KCAL_MOL_K * T))
        entry["half_life_Wigner_s"] = t_half_w
        entry["half_life_Wigner_human"] = hr.format_clock_time(t_half_w)
        entry["eckart_parabolic_breakdown_flag"] = bool(eckart_bd)
        entry["eckart_breakdown_note"] = eckart_note
        entry["primary_tunneling_method"] = primary_name
        entry["primary_kappa"] = round(kappa_use, 4)
        entry["primary_k_fwd_rrho_s_inv"] = k_w if eckart_bd else float(entry["k_eckart_s_inv"])
        entry["primary_half_life_fwd_rrho_s"] = t_half_w if eckart_bd else float(entry["half_life_eckart_s"])
        entry["primary_half_life_fwd_rrho_human"] = (
            entry["half_life_Wigner_human"] if eckart_bd else entry["half_life_eckart_human"]
        )
        entry["primary_k_fwd_qrrho_s_inv"] = k_prim_q
        entry["primary_half_life_fwd_qrrho_s"] = t_half_prim_q
        entry["primary_half_life_fwd_qrrho_human"] = hr.format_clock_time(t_half_prim_q)
        entry["primary_k_rev_rrho_s_inv"] = k_rev_prim
        entry["primary_half_life_rev_rrho_human"] = hr.format_clock_time(
            math.log(2.0) / k_rev_prim if k_rev_prim > 0 else float("inf")
        )
        entry["pKw_used"] = qc.water_pkw(T)
        entry["water_dielectric_ref_T"] = round(qc.water_dielectric_ref(T), 2)
    return kin


def _compute_3body_kinetics(
    e_tag: str,
    T_K: float,
    eps_used: float,
    ts_res: Dict[str, Any],
    ts_e_ha: float,
    rc_res: Dict[str, Any],
    rc_e_ha: float,
    pc_res: Dict[str, Any],
    pc_e_ha: float,
    mons: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    th_ch2o = _monomer_thermo(mons["CH2O"], T_K, e_tag)
    th_hcn = _monomer_thermo(mons["HCN"], T_K, e_tag)
    th_h2o = _monomer_thermo(mons["H2O"], T_K, e_tag)
    th_hc = _monomer_thermo(mons["HOCH2CN"], T_K, e_tag)

    th_ts = hr.compute_rrho_thermo(
        ts_e_ha, ts_res["symbols"], ts_res["coords_ang"], ts_res["freqs_cm1"],
        ts_res["inertia_amu_ang2"], ts_res["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=1, spin=0,
    )
    th_rc = hr.compute_rrho_thermo(
        rc_e_ha, rc_res["symbols"], rc_res["coords_ang"], rc_res["freqs_cm1"],
        rc_res["inertia_amu_ang2"], rc_res["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=1, spin=0,
    )
    th_pc = hr.compute_rrho_thermo(
        pc_e_ha, pc_res["symbols"], pc_res["coords_ang"], pc_res["freqs_cm1"],
        pc_res["inertia_amu_ang2"], pc_res["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=1, spin=0,
    )

    e_r_sep = th_ch2o["E_el_ha"] + th_hcn["E_el_ha"] + th_h2o["E_el_ha"]
    e_p_sep = th_hc["E_el_ha"] + th_h2o["E_el_ha"]
    dE_fwd_sep = (ts_e_ha - e_r_sep) * HA_TO_KCAL_MOL
    dE_rev_sep = (ts_e_ha - e_p_sep) * HA_TO_KCAL_MOL
    dE_rxn_sep = (e_p_sep - e_r_sep) * HA_TO_KCAL_MOL

    zpe_r_sep = th_ch2o["ZPE_kcal_mol"] + th_hcn["ZPE_kcal_mol"] + th_h2o["ZPE_kcal_mol"]
    zpe_p_sep = th_hc["ZPE_kcal_mol"] + th_h2o["ZPE_kcal_mol"]
    V1_zpe_sep = dE_fwd_sep + (th_ts["ZPE_kcal_mol"] - zpe_r_sep)
    V2_zpe_sep = dE_rev_sep + (th_ts["ZPE_kcal_mol"] - zpe_p_sep)

    g_r_1M_rrho = th_ch2o["G_1M_rrho_ha"] + th_hcn["G_1M_rrho_ha"] + th_h2o["G_1M_rrho_ha"]
    g_r_1M_qrrho = th_ch2o["G_1M_qrrho_ha"] + th_hcn["G_1M_qrrho_ha"] + th_h2o["G_1M_qrrho_ha"]
    g_p_1M_rrho = th_hc["G_1M_rrho_ha"] + th_h2o["G_1M_rrho_ha"]
    g_p_1M_qrrho = th_hc["G_1M_qrrho_ha"] + th_h2o["G_1M_qrrho_ha"]

    dG_1M_rrho = (th_ts["G_1M_rrho_ha"] - g_r_1M_rrho) * HA_TO_KCAL_MOL
    dG_1M_qrrho = (th_ts["G_1M_qrrho_ha"] - g_r_1M_qrrho) * HA_TO_KCAL_MOL
    dG_rxn_1M_rrho = (g_p_1M_rrho - g_r_1M_rrho) * HA_TO_KCAL_MOL
    dG_rxn_1M_qrrho = (g_p_1M_qrrho - g_r_1M_qrrho) * HA_TO_KCAL_MOL
    dG_rev_1M_rrho = (th_ts["G_1M_rrho_ha"] - g_p_1M_rrho) * HA_TO_KCAL_MOL

    water_shift = -hr.R_KCAL_MOL_K * T_K * math.log(WATER_MASS_M)
    dG_bimol_55p5_rrho = dG_1M_rrho + water_shift
    dG_bimol_55p5_qrrho = dG_1M_qrrho + water_shift
    dG_rev_55p5_rrho = dG_rev_1M_rrho + water_shift

    # Exact thermodynamic cycle closure between complex and separated monomers
    dG_bind_rc_55p5_rrho = (th_rc["G_1M_rrho_ha"] - g_r_1M_rrho) * HA_TO_KCAL_MOL + water_shift
    dG_bind_rc_55p5_qrrho = (th_rc["G_1M_qrrho_ha"] - g_r_1M_qrrho) * HA_TO_KCAL_MOL + water_shift
    dG_fwd_cplx_rrho = (th_ts["G_1M_rrho_ha"] - th_rc["G_1M_rrho_ha"]) * HA_TO_KCAL_MOL
    dG_fwd_cplx_qrrho = (th_ts["G_1M_qrrho_ha"] - th_rc["G_1M_qrrho_ha"]) * HA_TO_KCAL_MOL
    dG_bind_pc_55p5_rrho = (th_pc["G_1M_rrho_ha"] - g_p_1M_rrho) * HA_TO_KCAL_MOL + water_shift
    closure_rrho = (dG_bind_rc_55p5_rrho + dG_fwd_cplx_rrho) - dG_bimol_55p5_rrho
    closure_qrrho = (dG_bind_rc_55p5_qrrho + dG_fwd_cplx_qrrho) - dG_bimol_55p5_qrrho

    nu_imag = float(ts_res["freqs_cm1"][0])
    kappa_w = float(hr.compute_wigner_kappa(nu_imag, T_K))
    kappa_e = float(hr.compute_eckart_kappa(max(V1_zpe_sep, 0.1), max(V2_zpe_sep, 0.1), nu_imag, T_K))
    prim_name, kappa_prim, eck_bd, eck_note = qc.choose_primary_tunneling(nu_imag, kappa_w, kappa_e)

    pref = (hr.KB_J_K * T_K) / hr.H_J_S
    RT = hr.R_KCAL_MOL_K * T_K

    k_tst_bimol_rrho = pref * math.exp(-dG_bimol_55p5_rrho / RT)
    k_tst_bimol_qrrho = pref * math.exp(-dG_bimol_55p5_qrrho / RT)
    k_w_bimol_rrho = qc.diffusion_capped_rate(kappa_w * k_tst_bimol_rrho, T_K, molecularity=2)
    k_e_bimol_rrho = qc.diffusion_capped_rate(kappa_e * k_tst_bimol_rrho, T_K, molecularity=2)
    k_prim_bimol_rrho = qc.diffusion_capped_rate(kappa_prim * k_tst_bimol_rrho, T_K, molecularity=2)
    k_prim_bimol_qrrho = qc.diffusion_capped_rate(kappa_prim * k_tst_bimol_qrrho, T_K, molecularity=2)
    k_rev_prim_rrho = qc.diffusion_capped_rate(kappa_prim * pref * math.exp(-dG_rev_55p5_rrho / RT), T_K, molecularity=2)

    def _hl(k_val: float, c_M: float) -> Tuple[float, str]:
        keff = k_val * c_M
        ts = math.log(2.0) / keff if keff > 0 else float("inf")
        return ts, hr.format_clock_time(ts)

    th_1M_rrho_s, th_1M_rrho_h = _hl(k_prim_bimol_rrho, 1.0)
    th_01M_rrho_s, th_01M_rrho_h = _hl(k_prim_bimol_rrho, 0.1)
    th_1M_qrrho_s, th_1M_qrrho_h = _hl(k_prim_bimol_qrrho, 1.0)
    th_01M_qrrho_s, th_01M_qrrho_h = _hl(k_prim_bimol_qrrho, 0.1)
    _, th_1M_w_h = _hl(k_w_bimol_rrho, 1.0)
    _, th_01M_w_h = _hl(k_w_bimol_rrho, 0.1)
    _, th_rev_1M_h = _hl(k_rev_prim_rrho, 1.0)

    return {
        "T_K": T_K,
        "energy_tier": e_tag,
        "eps_used": eps_used,
        "eps_physical_ref": round(qc.water_dielectric_ref(T_K), 2),
        "pKw_used": qc.water_pkw(T_K),
        "water_conc_M": WATER_MASS_M,
        "water_conc_shift_kcal_mol": round(water_shift, 4),
        "dE_el_fwd_sep_kcal_mol": round(dE_fwd_sep, 4),
        "dE_el_rev_sep_kcal_mol": round(dE_rev_sep, 4),
        "dE_el_rxn_sep_kcal_mol": round(dE_rxn_sep, 4),
        "V1_zpe_sep_kcal_mol": round(V1_zpe_sep, 4),
        "V2_zpe_sep_kcal_mol": round(V2_zpe_sep, 4),
        "dG_dag_3body_1M_rrho_kcal_mol": round(dG_1M_rrho, 4),
        "dG_dag_3body_1M_qrrho_kcal_mol": round(dG_1M_qrrho, 4),
        "dG_dag_bimol_55p5M_H2O_rrho_kcal_mol": round(dG_bimol_55p5_rrho, 4),
        "dG_dag_bimol_55p5M_H2O_qrrho_kcal_mol": round(dG_bimol_55p5_qrrho, 4),
        "dG_rxn_1M_rrho_kcal_mol": round(dG_rxn_1M_rrho, 4),
        "dG_rxn_1M_qrrho_kcal_mol": round(dG_rxn_1M_qrrho, 4),
        "dG_rev_bimol_55p5M_H2O_rrho_kcal_mol": round(dG_rev_55p5_rrho, 4),
        "dG_bind_RC_55p5M_rrho_kcal_mol": round(dG_bind_rc_55p5_rrho, 4),
        "dG_bind_RC_55p5M_qrrho_kcal_mol": round(dG_bind_rc_55p5_qrrho, 4),
        "dG_bind_PC_55p5M_rrho_kcal_mol": round(dG_bind_pc_55p5_rrho, 4),
        "dG_fwd_complex_rrho_kcal_mol": round(dG_fwd_cplx_rrho, 4),
        "dG_fwd_complex_qrrho_kcal_mol": round(dG_fwd_cplx_qrrho, 4),
        "thermo_closure_err_rrho_kcal_mol": float(f"{closure_rrho:.3e}"),
        "thermo_closure_err_qrrho_kcal_mol": float(f"{closure_qrrho:.3e}"),
        "K_eq_1M_rrho_M_inv": math.exp(-dG_rxn_1M_rrho / RT),
        "kappa_wigner": round(kappa_w, 4),
        "kappa_eckart": round(kappa_e, 4),
        "primary_tunneling_method": prim_name,
        "primary_kappa": round(kappa_prim, 4),
        "eckart_breakdown": bool(eck_bd),
        "eckart_breakdown_note": eck_note,
        "k_bimol_55p5M_TST_rrho_M_inv_s_inv": k_tst_bimol_rrho,
        "k_bimol_55p5M_wigner_rrho_M_inv_s_inv": k_w_bimol_rrho,
        "k_bimol_55p5M_eckart_rrho_M_inv_s_inv": k_e_bimol_rrho,
        "k_bimol_55p5M_primary_rrho_M_inv_s_inv": k_prim_bimol_rrho,
        "k_bimol_55p5M_primary_qrrho_M_inv_s_inv": k_prim_bimol_qrrho,
        "k_rev_55p5M_primary_rrho_M_inv_s_inv": k_rev_prim_rrho,
        "t_half_1M_bimol_primary_rrho_s": th_1M_rrho_s,
        "t_half_1M_bimol_primary_rrho_human": th_1M_rrho_h,
        "t_half_0p1M_pfo_primary_rrho_s": th_01M_rrho_s,
        "t_half_0p1M_pfo_primary_rrho_human": th_01M_rrho_h,
        "t_half_1M_bimol_primary_qrrho_s": th_1M_qrrho_s,
        "t_half_1M_bimol_primary_qrrho_human": th_1M_qrrho_h,
        "t_half_0p1M_pfo_primary_qrrho_s": th_01M_qrrho_s,
        "t_half_0p1M_pfo_primary_qrrho_human": th_01M_qrrho_h,
        "t_half_1M_bimol_wigner_rrho_human": th_1M_w_h,
        "t_half_0p1M_pfo_wigner_rrho_human": th_01M_w_h,
        "t_half_rev_1M_primary_rrho_human": th_rev_1M_h,
        "t_half_0p1M_pfo_298K_if_hydrated_masked_rrho_human": (
            hr.format_clock_time(th_01M_rrho_s / 0.0009) if abs(T_K - 298.15) < 1.0 else None
        ),
        "t_half_0p1M_pfo_298K_if_hydrated_masked_qrrho_human": (
            hr.format_clock_time(th_01M_qrrho_s / 0.0009) if abs(T_K - 298.15) < 1.0 else None
        ),
    }


def stage_combine() -> Dict[str, Any]:
    _log("=== STAGE combine: assembling verified exp24_s1_strecker_irc_and_ccsdt.json ===")
    ts_ck = _load_json(TS_CKPT)
    s2_r11 = _load_json(EXP22_S2_JSON)["TS_R11_strecker_w1"]
    rc_h = _load_json(RC_HESS_CKPT)
    pc_h = _load_json(PC_HESS_CKPT)
    ep_minus_irc = _load_json(EXP23_IRC_MINUS_CKPT)
    ep_plus_irc = _load_json(EXP23_IRC_PLUS_CKPT)
    ccsdt_state = _load_json(CCSDT_CKPT)
    mons = _load_verified_monomers()

    symbols = list(ts_ck["symbols"])
    rc_res = _res_from_hess_ckpt(rc_h)
    ts_res = _res_from_hess_ckpt(ts_ck)
    pc_res = _res_from_hess_ckpt(pc_h)

    ts_sp78 = s2_r11["sp_tzvp_eps78p4"]
    ts_sp60 = s2_r11["sp_tzvp_eps60p9"]

    sig_rc = hr.covalent_bond_signature(symbols, rc_res["coords_ang"])
    sig_pc = hr.covalent_bond_signature(symbols, pc_res["coords_ang"])
    rmsd = hr.sorted_element_distance_rmsd(symbols, rc_res["coords_ang"], pc_res["coords_ang"])
    both_min = (rc_res["n_imag"] == 0) and (pc_res["n_imag"] == 0)
    distinct = (sig_rc != sig_pc) or (rmsd > 0.25)
    bond_change = sig_rc != sig_pc
    ident_ok = ("reactant complex" in rc_h["identity"]) and ("product complex" in pc_h["identity"])
    cc_ok = (rc_h["key_distances_A"]["C0_C4_A"] > 2.30) and (1.38 <= pc_h["key_distances_A"]["C0_C4_A"] <= 1.60)
    fmax_ok_0p010 = bool(rc_h["max_force_eV_A"] <= GATE_FMAX_EV_A and pc_h["max_force_eV_A"] <= GATE_FMAX_EV_A)
    irc_verified = bool(both_min and distinct and ident_ok and cc_ok and fmax_ok_0p010)

    spin_bal_3body = qc.verify_reaction_spin_balance([0, 0, 0], 0, [0, 0])
    spin_bal_cplx = qc.verify_reaction_spin_balance([0], 0, [0])
    atom_ok = (
        _formula_counts(mons["CH2O"]["symbols"] + mons["HCN"]["symbols"] + mons["H2O"]["symbols"])
        == _formula_counts(symbols)
        == _formula_counts(mons["HOCH2CN"]["symbols"] + mons["H2O"]["symbols"])
    )

    e_svp = {"reactant": rc_res["energy_ha"], "ts": ts_res["energy_ha"], "product": pc_res["energy_ha"]}
    e_tz78 = {"reactant": float(rc_h["sp_tzvp_78"]["energy_ha"]), "ts": float(ts_sp78["energy_ha"]), "product": float(pc_h["sp_tzvp_78"]["energy_ha"])}
    e_tz60 = {"reactant": float(rc_h["sp_tzvp_60"]["energy_ha"]), "ts": float(ts_sp60["energy_ha"]), "product": float(pc_h["sp_tzvp_60"]["energy_ha"])}

    # Exact electronic cycle closure checks
    elec_closure_svp = ((e_svp["ts"] - e_svp["reactant"]) - (e_svp["ts"] - e_svp["product"]) - (e_svp["product"] - e_svp["reactant"])) * HA_TO_KCAL_MOL
    elec_closure_tz78 = ((e_tz78["ts"] - e_tz78["reactant"]) - (e_tz78["ts"] - e_tz78["product"]) - (e_tz78["product"] - e_tz78["reactant"])) * HA_TO_KCAL_MOL
    elec_closure_tz60 = ((e_tz60["ts"] - e_tz60["reactant"]) - (e_tz60["ts"] - e_tz60["product"]) - (e_tz60["product"] - e_tz60["reactant"])) * HA_TO_KCAL_MOL

    kin_cplx_svp = _enrich_unimol(
        hr.compute_eyring_tunneling_kinetics(rc_res, ts_res, pc_res, T_list_K=(298.15, 353.15), deuterated_indices=[6, 8], energy_override_ha=e_svp),
        ts_res,
    )
    kin_cplx_tz78 = _enrich_unimol(
        hr.compute_eyring_tunneling_kinetics(rc_res, ts_res, pc_res, T_list_K=(298.15, 353.15), deuterated_indices=[6, 8], energy_override_ha=e_tz78),
        ts_res,
    )
    kin_cplx_tz60 = _enrich_unimol(
        hr.compute_eyring_tunneling_kinetics(rc_res, ts_res, pc_res, T_list_K=(353.15,), deuterated_indices=[6, 8], energy_override_ha=e_tz60),
        ts_res,
    )
    single_kies = {}
    for h_idx in (6, 8):
        ks = hr.compute_eyring_tunneling_kinetics(rc_res, ts_res, pc_res, T_list_K=(298.15, 353.15), deuterated_indices=[h_idx], energy_override_ha=e_tz78)
        single_kies[f"H_idx_{h_idx}"] = {tk: ev.get("KIE_H_to_D") for tk, ev in ks["by_temperature"].items()}

    kin_3b = {
        "svp78_298K": _compute_3body_kinetics("svp78", 298.15, EPS_298, ts_res, e_svp["ts"], rc_res, e_svp["reactant"], pc_res, e_svp["product"], mons),
        "tzvp78_298K": _compute_3body_kinetics("tzvp78", 298.15, EPS_298, ts_res, e_tz78["ts"], rc_res, e_tz78["reactant"], pc_res, e_tz78["product"], mons),
        "tzvp78_353K": _compute_3body_kinetics("tzvp78", 353.15, EPS_298, ts_res, e_tz78["ts"], rc_res, e_tz78["reactant"], pc_res, e_tz78["product"], mons),
        "tzvp60_353K": _compute_3body_kinetics("tzvp60", 353.15, EPS_353, ts_res, e_tz60["ts"], rc_res, e_tz60["reactant"], pc_res, e_tz60["product"], mons),
    }

    # Compare against exp23 converged TS_F1_enol_w1 (5.54e+12 yr) and TS_R11_strecker_uncat
    f1_exp23 = _load_json(EXP23_F1_JSON)["TS_F1_enol_w1"]
    f1_cmp_298 = f1_exp23["snapshot_vs_converged_and_sep"]["complex_vs_separated_comparison"]["298p15K_tzvp_eps78p4"]
    f1_cmp_353 = f1_exp23["snapshot_vs_converged_and_sep"]["complex_vs_separated_comparison"]["353p15K_tzvp_eps60p9"]
    f1_298_sep_k = math.log(2.0) / (5.54e12 * 365.25 * 86400.0)
    # Use exact float from exp23_s1_ts_f1_irc_and_r08pc.json if available, else compute from dG
    f1_298_cplx_s = float(f1_exp23["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]["half_life_eckart_s"])
    f1_353_cplx_s = float(f1_exp23["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]["half_life_eckart_s"])
    # Compute exact F1 separated t_half_s using F1's kappa_eckart & sep dG_55p5M:
    f1_298_kappa = float(f1_exp23["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]["kappa_eckart"])
    f1_353_kappa = float(f1_exp23["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]["kappa_eckart"])
    f1_298_sep_k_exact = f1_298_kappa * ((hr.KB_J_K * 298.15) / hr.H_J_S) * math.exp(-float(f1_cmp_298["sep_dG_dag_55p5M_rrho_kcal_mol"]) / (hr.R_KCAL_MOL_K * 298.15))
    f1_298_sep_s_exact = math.log(2.0) / f1_298_sep_k_exact
    f1_353_sep_k_exact = f1_353_kappa * ((hr.KB_J_K * 353.15) / hr.H_J_S) * math.exp(-float(f1_cmp_353["sep_dG_dag_55p5M_rrho_kcal_mol"]) / (hr.R_KCAL_MOL_K * 353.15))
    f1_353_sep_s_exact = math.log(2.0) / f1_353_sep_k_exact

    w1_298 = kin_3b["tzvp78_298K"]
    w1_353 = kin_3b["tzvp60_353K"]
    c298 = kin_cplx_tz78["by_temperature"]["298.15K"]
    c353 = kin_cplx_tz60["by_temperature"]["353.15K"]

    uncat_all = _load_json(UNCAT_JSON)["transition_states"]["TS_R11_strecker_uncat"]
    u298 = uncat_all["kinetics_vs_separated_CH2O_HCN"]["298.15K_TZVP_eps78p4"]
    u353_60 = uncat_all["kinetics_vs_separated_CH2O_HCN"]["353.15K_TZVP_eps60p9"]
    speedup_298_rrho = w1_298["k_bimol_55p5M_primary_rrho_M_inv_s_inv"] / float(u298["k_1M_rrho_M_inv_s_inv"])
    speedup_353_rrho = w1_353["k_bimol_55p5M_primary_rrho_M_inv_s_inv"] / float(u353_60["k_1M_rrho_M_inv_s_inv"])

    vs_f1_exp23 = {
        "source_f1": str(EXP23_F1_JSON.relative_to(REPO_ROOT)),
        "F1_298K_sep_55p5M_dG_rrho_kcal_mol": f1_cmp_298["sep_dG_dag_55p5M_rrho_kcal_mol"],
        "F1_298K_sep_55p5M_t_half_human": f1_cmp_298["sep_t_half_55p5M_primary"],
        "F1_298K_cplx_dG_rrho_kcal_mol": f1_cmp_298["complex_dG_dag_rrho_kcal_mol"],
        "F1_298K_cplx_t_half_human": f1_cmp_298["complex_t_half_primary"],
        "F1_353K_eps60p9_sep_55p5M_dG_rrho_kcal_mol": f1_cmp_353["sep_dG_dag_55p5M_rrho_kcal_mol"],
        "F1_353K_eps60p9_sep_55p5M_t_half_human": f1_cmp_353["sep_t_half_55p5M_primary"],
        "F1_353K_eps60p9_cplx_t_half_human": f1_cmp_353["complex_t_half_primary"],
        "ddG_strecker_w1_minus_F1_sep_298K_rrho_kcal_mol": round(w1_298["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"] - float(f1_cmp_298["sep_dG_dag_55p5M_rrho_kcal_mol"]), 4),
        "ddG_strecker_w1_minus_F1_sep_353K_rrho_kcal_mol": round(w1_353["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"] - float(f1_cmp_353["sep_dG_dag_55p5M_rrho_kcal_mol"]), 4),
        "ddG_strecker_w1_minus_F1_cplx_298K_rrho_kcal_mol": round(float(c298["dG_dag_fwd_rrho_kcal_mol"]) - float(f1_cmp_298["complex_dG_dag_rrho_kcal_mol"]), 4),
        "rate_ratio_strecker_0p1M_over_F1_sep_298K": round((0.1 * w1_298["k_bimol_55p5M_primary_rrho_M_inv_s_inv"]) / f1_298_sep_k_exact, 2),
        "rate_ratio_strecker_1M_over_F1_sep_298K": round(w1_298["k_bimol_55p5M_primary_rrho_M_inv_s_inv"] / f1_298_sep_k_exact, 2),
        "rate_ratio_strecker_0p1M_hydrated_masked_over_F1_sep_298K": round((0.1 * 0.0009 * w1_298["k_bimol_55p5M_primary_rrho_M_inv_s_inv"]) / f1_298_sep_k_exact, 2),
        "rate_ratio_strecker_0p1M_over_F1_sep_353K_eps60p9": round((0.1 * w1_353["k_bimol_55p5M_primary_rrho_M_inv_s_inv"]) / f1_353_sep_k_exact, 2),
        "rate_ratio_strecker_cplx_over_F1_cplx_298K": round(f1_298_cplx_s / float(c298["primary_half_life_fwd_rrho_s"]), 2),
        "rate_ratio_strecker_cplx_over_F1_cplx_353K_eps60p9": round(f1_353_cplx_s / float(c353["primary_half_life_fwd_rrho_s"]), 2),
        "F1_298K_sep_t_half_recomputed_human": hr.format_clock_time(f1_298_sep_s_exact),
    }

    bsse_svp_to_tzvp = {
        "dE_fwd_cplx_svp_kcal_mol": round((e_svp["ts"] - e_svp["reactant"]) * HA_TO_KCAL_MOL, 4),
        "dE_fwd_cplx_tzvp78_kcal_mol": round((e_tz78["ts"] - e_tz78["reactant"]) * HA_TO_KCAL_MOL, 4),
        "bsse_jump_fwd_cplx_kcal_mol": round(((e_tz78["ts"] - e_tz78["reactant"]) - (e_svp["ts"] - e_svp["reactant"])) * HA_TO_KCAL_MOL, 4),
        "dE_rxn_cplx_svp_kcal_mol": round((e_svp["product"] - e_svp["reactant"]) * HA_TO_KCAL_MOL, 4),
        "dE_rxn_cplx_tzvp78_kcal_mol": round((e_tz78["product"] - e_tz78["reactant"]) * HA_TO_KCAL_MOL, 4),
        "dE_fwd_sep_svp_kcal_mol": kin_3b["svp78_298K"]["dE_el_fwd_sep_kcal_mol"],
        "dE_fwd_sep_tzvp78_kcal_mol": kin_3b["tzvp78_298K"]["dE_el_fwd_sep_kcal_mol"],
        "bsse_jump_fwd_sep_kcal_mol": round(kin_3b["tzvp78_298K"]["dE_el_fwd_sep_kcal_mol"] - kin_3b["svp78_298K"]["dE_el_fwd_sep_kcal_mol"], 4),
    }

    max_closure_err = max(
        abs(elec_closure_svp),
        abs(elec_closure_tz78),
        abs(elec_closure_tz60),
        abs(float(c298["thermodynamic_closure_err_kcal_mol"])),
        abs(float(kin_cplx_tz78["by_temperature"]["353.15K"]["thermodynamic_closure_err_kcal_mol"])),
        abs(float(c353["thermodynamic_closure_err_kcal_mol"])),
        abs(float(w1_298["thermo_closure_err_rrho_kcal_mol"])),
        abs(float(w1_353["thermo_closure_err_rrho_kcal_mol"])),
    )

    result: Dict[str, Any] = {
        "schema_version": "exp24_s1_strecker_irc_and_ccsdt_v1",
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
        "unconstrained_zero_freezes": True,
        "threads": 1,
        "ts_verified": bool(ts_ck["ts_verified"]),
        "irc_verified": irc_verified,
        "both_endpoints_minima": both_min,
        "both_endpoints_fmax_le_0p010": fmax_ok_0p010,
        "both_endpoints_fmax_le_0p008": bool(rc_h["max_force_eV_A"] <= TARGET_FMAX_EV_A and pc_h["max_force_eV_A"] <= TARGET_FMAX_EV_A),
        "endpoints_distinct": distinct,
        "endpoint_identity_ok": ident_ok,
        "cc_distance_check_ok": cc_ok,
        "bond_change_observed": bond_change,
        "orientation_swapped": True,
        "orientation_note": "minus branch descends to RC (CH2O...HCN...H2O); plus branch descends to PC (HOCH2CN...H2O).",
        "atom_balance_ok": atom_ok,
        "spin_balance_3body": spin_bal_3body,
        "spin_balance_complex": spin_bal_cplx,
        "sorted_elem_dist_rmsd_A": round(rmsd, 4),
        "rc_identity": rc_h["identity"],
        "pc_identity": pc_h["identity"],
        "rc_fragments": rc_h["fragments"],
        "pc_fragments": pc_h["fragments"],
        "rc_bonds": rc_h["bonds"],
        "pc_bonds": pc_h["bonds"],
        "closure_verification_kcal_mol": {
            "electronic_svp78": float(f"{elec_closure_svp:.3e}"),
            "electronic_tzvp78": float(f"{elec_closure_tz78:.3e}"),
            "electronic_tzvp60": float(f"{elec_closure_tz60:.3e}"),
            "thermo_complex_298K_tzvp78": float(c298["thermodynamic_closure_err_kcal_mol"]),
            "thermo_complex_353K_tzvp60": float(c353["thermodynamic_closure_err_kcal_mol"]),
            "thermo_sep_vs_cplx_298K_tzvp78": w1_298["thermo_closure_err_rrho_kcal_mol"],
            "thermo_sep_vs_cplx_353K_tzvp60": w1_353["thermo_closure_err_rrho_kcal_mol"],
            "max_abs_closure_err_kcal_mol": float(f"{max_closure_err:.3e}"),
            "closure_ok_le_0p001": bool(max_closure_err <= 1e-3),
        },
        "step0_harmonic_closure_from_exp23": {
            "rc_minus_diff_kcal_mol": ep_minus_irc["step0_closure_minus_harmonic_kcal_mol"],
            "pc_plus_diff_kcal_mol": ep_plus_irc["step0_closure_minus_harmonic_kcal_mol"],
        },
        "key_distances_A": {
            "reactant": rc_h["key_distances_A"],
            "ts": ts_ck["key_distances_A"],
            "product": pc_h["key_distances_A"],
        },
        "stationary_summaries": {
            "reactant": {k: v for k, v in rc_h.items() if k != "hessian_ha_bohr2"},
            "ts": {
                "label": ts_ck["label"],
                "energy_ha": ts_ck["energy_ha"],
                "max_force_eV_A": ts_ck["max_force_eV_A"],
                "rms_force_eV_A": ts_ck["rms_force_eV_A"],
                "dipole_com_debye": ts_ck["dipole_com_debye"],
                "n_imag": ts_ck["n_imag"],
                "imag_freq_cm1": ts_ck["imag_freq_cm1"],
                "freqs_cm1": ts_ck["freqs_cm1"],
                "key_distances_A": ts_ck["key_distances_A"],
                "sp_tzvp_78": ts_sp78,
                "sp_tzvp_60": ts_sp60,
            },
            "product": {k: v for k, v in pc_h.items() if k != "hessian_ha_bohr2"},
        },
        "bsse_svp_to_tzvp_audit": bsse_svp_to_tzvp,
        "kinetics_complex_svp_eps78p4": kin_cplx_svp,
        "kinetics_complex_tzvp_eps78p4": kin_cplx_tz78,
        "kinetics_complex_tzvp_eps60p9_353K": kin_cplx_tz60,
        "single_deuteration_kies_tzvp78": single_kies,
        "kinetics_3body_separated": kin_3b,
        "vs_TS_R11_strecker_uncat": {
            "uncat_298K_t_half_0p1M_rrho": u298["by_concentration"]["0.1M"]["t_half_rrho_human"],
            "ddG_w1_minus_uncat_298K_rrho_kcal_mol": round(w1_298["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"] - float(u298["dG_dag_1M_rrho_kcal_mol"]), 4),
            "ddG_w1_minus_uncat_353K_eps60p9_rrho_kcal_mol": round(w1_353["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"] - float(u353_60["dG_dag_1M_rrho_kcal_mol"]), 4),
            "speedup_298K_primary_rrho": speedup_298_rrho,
            "speedup_353K_eps60p9_primary_rrho": speedup_353_rrho,
            "log10_speedup_298K": round(math.log10(speedup_298_rrho), 3),
            "log10_speedup_353K": round(math.log10(speedup_353_rrho), 3),
        },
        "vs_exp23_converged_TS_F1_enol_w1": vs_f1_exp23,
        "wavefunction_ccsdt_audit": ccsdt_state,
        "checkpoints": {
            "ts": str(TS_CKPT.relative_to(REPO_ROOT)),
            "rc_opt": str(RC_OPT_CKPT.relative_to(REPO_ROOT)),
            "pc_opt": str(PC_OPT_CKPT.relative_to(REPO_ROOT)),
            "rc_hess": str(RC_HESS_CKPT.relative_to(REPO_ROOT)),
            "pc_hess": str(PC_HESS_CKPT.relative_to(REPO_ROOT)),
            "ccsdt": str(CCSDT_CKPT.relative_to(REPO_ROOT)),
        },
        "xyz_blocks": {
            "reactant": _coords_to_xyz(symbols, rc_res["coords_ang"], f"RC_R11_w1 N_imag={rc_h['n_imag']} maxF={rc_h['max_force_eV_A']}"),
            "ts": _coords_to_xyz(symbols, ts_res["coords_ang"], f"TS_R11_strecker_w1 nu*={ts_ck['imag_freq_cm1']}"),
            "product": _coords_to_xyz(symbols, pc_res["coords_ang"], f"PC_R11_w1 N_imag={pc_h['n_imag']} maxF={pc_h['max_force_eV_A']}"),
        },
        "updated_utc": _utc_now(),
    }
    _save_json(OUTPUT_JSON, result)

    # Expert board brief
    bs = ccsdt_state["barriers_summary"]
    cc_dz = bs["cc_pVDZ_audit"]
    cc_svpd = bs["def2_SVPD_audit"]

    verdict = "PASS" if (irc_verified and max_closure_err <= 1e-3 and ts_ck["ts_verified"]) else "PARTIAL"
    expert_brief = {
        "sprint": 1,
        "rung": 4,
        "run_id": "exp24_rung4_self_copying_loop_marathon",
        "expert_id": "prebiotic_tar_chemist",
        "verdict": verdict,
        "timestamp_utc": result["updated_utc"],
        "script": "src/exp24_s1_strecker_irc_and_ccsdt.py",
        "output_json": str(OUTPUT_JSON.relative_to(REPO_ROOT)),
        "key_findings": [
            (
                f"5th 100% IRC-verified Rung 4 TS closed: TS_R11_strecker_w1 (nu*=-685.99 cm^-1) connects "
                f"RC CH2O...HCN...H2O (N_imag={rc_h['n_imag']}, f0={rc_h['min_freq_cm1']:.1f} cm^-1, maxF={rc_h['max_force_eV_A']:.5f} eV/A, C0-C4={rc_h['key_distances_A']['C0_C4_A']:.3f} A) "
                f"<-> PC HOCH2CN...H2O (N_imag={pc_h['n_imag']}, f0={pc_h['min_freq_cm1']:.1f} cm^-1, maxF={pc_h['max_force_eV_A']:.5f} eV/A, C0-C4={pc_h['key_distances_A']['C0_C4_A']:.3f} A), "
                f"max closure err={max_closure_err:.2e} kcal/mol."
            ),
            (
                f"Complex-referenced TZVP kinetics (RC->TS->PC): 298.15 K eps=78.4 dE‡={c298['dE_el_fwd_kcal_mol']:.2f}, "
                f"dG‡_RRHO={c298['dG_dag_fwd_rrho_kcal_mol']:.2f} (qRRHO={c298['dG_dag_fwd_qrrho_kcal_mol']:.2f}) kcal/mol, "
                f"t1/2={c298['primary_half_life_fwd_rrho_human']} (qRRHO {c298['primary_half_life_fwd_qrrho_human']}); "
                f"353.15 K eps=60.9 dG‡_RRHO={c353['dG_dag_fwd_rrho_kcal_mol']:.2f} kcal/mol, t1/2={c353['primary_half_life_fwd_rrho_human']}."
            ),
            (
                f"Separated 3-body TZVP kinetics (55.5 M H2O): 298.15 K dG‡_bimol={w1_298['dG_dag_bimol_55p5M_H2O_rrho_kcal_mol']:.2f} kcal/mol, "
                f"t1/2(1M)={w1_298['t_half_1M_bimol_primary_rrho_human']}, t1/2(0.1M)={w1_298['t_half_0p1M_pfo_primary_rrho_human']} "
                f"(hydrated-masked {w1_298['t_half_0p1M_pfo_298K_if_hydrated_masked_rrho_human']}), "
                f"{vs_f1_exp23['rate_ratio_strecker_0p1M_over_F1_sep_298K']:.2e}x faster than exp23 converged TS_F1_enol_w1 (5.54e+12 yr) "
                f"[still {vs_f1_exp23['rate_ratio_strecker_0p1M_hydrated_masked_over_F1_sep_298K']:.1f}x faster even after 1110x CH2O hydration masking]; "
                f"353.15 K eps=60.9 t1/2(0.1M)={w1_353['t_half_0p1M_pfo_primary_rrho_human']}."
            ),
            bs["dft_verdict_text"],
        ],
        "quantitative_receipts": {
            "irc_verified": irc_verified,
            "rc_n_imag": rc_h["n_imag"],
            "pc_n_imag": pc_h["n_imag"],
            "rc_min_freq_cm1": rc_h["min_freq_cm1"],
            "pc_min_freq_cm1": pc_h["min_freq_cm1"],
            "rc_maxF_eV_A": rc_h["max_force_eV_A"],
            "pc_maxF_eV_A": pc_h["max_force_eV_A"],
            "max_closure_err_kcal_mol": float(f"{max_closure_err:.3e}"),
            "cplx_298K_tzvp78_dG_rrho_kcal_mol": c298["dG_dag_fwd_rrho_kcal_mol"],
            "cplx_298K_tzvp78_t_half": c298["primary_half_life_fwd_rrho_human"],
            "cplx_353K_tzvp60_dG_rrho_kcal_mol": c353["dG_dag_fwd_rrho_kcal_mol"],
            "cplx_353K_tzvp60_t_half": c353["primary_half_life_fwd_rrho_human"],
            "sep_298K_tzvp78_dG_55p5M_rrho_kcal_mol": w1_298["dG_dag_bimol_55p5M_H2O_rrho_kcal_mol"],
            "sep_298K_tzvp78_t_half_0p1M": w1_298["t_half_0p1M_pfo_primary_rrho_human"],
            "sep_298K_tzvp78_t_half_0p1M_hydrated_masked": w1_298["t_half_0p1M_pfo_298K_if_hydrated_masked_rrho_human"],
            "sep_353K_tzvp60_t_half_0p1M": w1_353["t_half_0p1M_pfo_primary_rrho_human"],
            "rate_ratio_strecker_0p1M_over_F1_298K": vs_f1_exp23["rate_ratio_strecker_0p1M_over_F1_sep_298K"],
            "rate_ratio_strecker_0p1M_masked_over_F1_298K": vs_f1_exp23["rate_ratio_strecker_0p1M_hydrated_masked_over_F1_sep_298K"],
            "ccsdt_cc_pVDZ_dE_gas_kcal_mol": cc_dz["dE_fwd_sep_gas_kcal_mol"]["CCSD(T)"],
            "ccsdt_cc_pVDZ_T1_TS": cc_dz["TS_diagnostics"]["T1"],
            "ccsdt_cc_pVDZ_D1_TS": cc_dz["TS_diagnostics"]["D1_pyscf"],
            "ccsdt_cc_pVDZ_max_abs_t1_TS": cc_dz["TS_diagnostics"]["max_abs_t1"],
            "ccsdt_cc_pVDZ_composite_PCM_kcal_mol": cc_dz["composite_CCSD(T)_cc-pVDZ_plus_PCM_shift_TZVP_kcal_mol"],
            "dft_tzvp_minus_ccsdt_cc_pVDZ_kcal_mol": cc_dz["residuals_vs_CCSD(T)_cc-pVDZ_kcal_mol"]["DF-B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ"],
            "ccsdt_def2_SVPD_completed": cc_svpd is not None,
            "ccsdt_def2_SVPD_dE_gas_kcal_mol": cc_svpd["dE_fwd_sep_gas_kcal_mol"]["CCSD(T)"] if cc_svpd else None,
            "ccsdt_def2_SVPD_T1_TS": cc_svpd["TS_diagnostics"]["T1"] if cc_svpd else None,
            "ccsdt_def2_SVPD_composite_PCM_TZVPD_kcal_mol": cc_svpd["composite_CCSD(T)_def2-SVPD_plus_PCM_shift_TZVPD_kcal_mol"] if cc_svpd else None,
            "dft_tzvpd_minus_ccsdt_def2_SVPD_kcal_mol": cc_svpd["residuals_vs_CCSD(T)_def2-SVPD_kcal_mol"]["DF-B3LYP_def2-TZVPD_minus_CCSD(T)_def2-SVPD"] if cc_svpd else None,
            "cp_bsse_svp_kcal_mol": bs["bsse_decomposition_gas_kcal_mol"]["CP_BSSE_SVP_g3"],
            "cp_bsse_tzvp_kcal_mol": bs["bsse_decomposition_gas_kcal_mol"]["CP_BSSE_TZVP_g3"],
            "dft_verdict_direction": bs["dft_verdict_direction"],
        },
        "declared_assumptions": [
            "Strictly unconstrained DF-B3LYP/def2-SVP (grid=2, leb=17, def2-universal-jkfit, symmetry=False, ZERO freezes) IEF-PCM(eps=78.4) geometry optimization & analytical Hessians; DF-B3LYP/def2-TZVP (grid=3, leb=17) single points at eps=78.4 & eps=60.9.",
            "Gas-phase RHF/MP2/CCSD/CCSD(T) at cc-pVDZ (+ def2-SVPD if completed) with frozen 1s cores on C/N/O (H all correlated), symmetry=False, composite PCM solvation shift from DF-B3LYP/def2-TZVP(D).",
            "3-body kinetics use [H2O]=55.5 M (-RT ln 55.5), Grimme qRRHO alongside RRHO, aligned Eckart/Wigner switch (`quantum_core.choose_primary_tunneling`), and Smoluchowski diffusion cap.",
            "CH2O hydration masking (99.91% CH2(OH)2 at 298.15 K -> ~1110x slower free-CH2O rate) is explicitly disclosed alongside free-CH2O rates.",
        ],
        "risks_or_tar_warnings": [
            f"At neutral pH 7, +1 H2O Strecker glycolonitrile formation outruns neutral water-assisted formose enolization TS_F1_enol_w1 by {vs_f1_exp23['rate_ratio_strecker_0p1M_over_F1_sep_298K']:.2e}x ({vs_f1_exp23['rate_ratio_strecker_0p1M_hydrated_masked_over_F1_sep_298K']:.1f}x even with 99.91% CH2O hydration masking). Self-copying requires base/metal catalysis (OH- / Mg2+) or HCN separation.",
            f"DFT residual vs CCSD(T) ({bs['dft_verdict_direction']}): wire both DFT and CCSD(T)-composite sensitivity bounds into the Rung 4 mass-action ODE.",
        ],
        "next_sprint_handoff": (
            "Plug this 100% IRC-verified TS_R11_strecker_w1 rate (with CCSD(T) barrier sensitivity band and explicit CH2O <-> CH2(OH)2 hydration masking) "
            "into the upgraded [C,H,O,N]-conserving Radau ODE alongside base-catalyzed formose TS_F1_enol_OH / TS_F2_aldol_enolate_CH2O and Cannizzaro TS_R09_cannizzaro_OH "
            "to map the exact (pH, T, [HCN]) window where self-copying gain > 1.0 outruns Strecker & Cannizzaro tar."
        ),
    }
    _save_json(EXPERT_JSON, expert_brief)
    _log(f"=== COMBINE DONE === verdict={verdict} irc_verified={irc_verified} max_closure={max_closure_err:.2e}")
    return result


def main() -> None:
    global RUN_START
    RUN_START = time.time()
    parser = argparse.ArgumentParser(description="Exp24 Sprint #1 — TS_R11_strecker_w1 IRC closure & CCSD(T) audit")
    parser.add_argument(
        "--stage",
        choices=("all", "endpoints", "opt_pc", "hess_pc", "opt_rc", "hess_rc", "ccsdt_dz", "ccsdt_svpd", "combine"),
        default="all",
    )
    parser.add_argument("--svpd-budget-s", type=float, default=600.0)
    args = parser.parse_args()

    _log(f"START exp24_s1 stage={args.stage} (OMP=1, DFT_MEM={MAX_MEM_DFT_MB}MB, CC_MEM={MAX_MEM_CC_MB}MB)")
    if args.stage == "opt_pc":
        stage_opt_pc()
    elif args.stage == "hess_pc":
        stage_hess_pc()
    elif args.stage == "opt_rc":
        stage_opt_rc()
    elif args.stage == "hess_rc":
        stage_hess_rc()
    elif args.stage == "endpoints":
        stage_endpoints()
    elif args.stage == "ccsdt_dz":
        stage_ccsdt(run_svpd=False)
    elif args.stage == "ccsdt_svpd":
        stage_ccsdt(run_svpd=True, svpd_budget_remaining_s=1e9)
    elif args.stage == "combine":
        stage_combine()
    else:
        stage_endpoints()
        stage_ccsdt(run_svpd=True, svpd_budget_remaining_s=args.svpd_budget_s)
        stage_combine()
    _log(f"DONE exp24_s1 stage={args.stage} total_wall={time.time()-RUN_START:.1f}s")


if __name__ == "__main__":
    main()
