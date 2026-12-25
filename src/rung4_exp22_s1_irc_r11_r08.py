#!/usr/bin/env python3
"""Mission Spine II — Rung 4, Exp 22, Marathon Sprint #1 (Global Sprint 4).

[SME-2] water_kinetics_physicist
Full bidirectional IRC + RC/PC endpoint Hessians + Eyring/Wigner/Eckart kinetics
on the two already-converged Rung 4 DF-B3LYP/def2-SVP/IEF-PCM transition states:
  - Worker A (1 core): TS_R11_strecker_uncat  (CH2O + HCN -> HOCH2CN, 7 atoms)
  - Worker B (1 core): TS_R08_w1              (HCN + 2 H2O -> HN=CHOH + H2O, 9 atoms)

CPU budget: strictly 2 CPU cores total (ProcessPoolExecutor(max_workers=2, spawn)
with OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS=1 and pyscf.lib.num_threads(1)).
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"

import concurrent.futures
import json
import math
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Physical constants (CODATA 2018 exact / derived)
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
HA_TO_EV = 27.211386245988
HA_TO_KCAL_MOL = 627.5094740631
HA_TO_J = 4.3597447222071e-18
FORCE_HA_BOHR_TO_EV_A = HA_TO_EV / BOHR_TO_ANG
KB_J_K = 1.380649e-23
H_J_S = 6.62607015e-34
NA = 6.02214076e23
R_KCAL_MOL_K = (KB_J_K * NA) / 4184.0
R_L_ATM_MOL_K = 0.082057366080960
C_CM_S = 2.99792458e10
AMU_TO_KG = 1.66053906660e-27
BOHR_TO_M = BOHR_TO_ANG * 1.0e-10
HBAR_J_S = H_J_S / (2.0 * math.pi)
# Conversion: sqrt(Ha / (Bohr^2 * amu)) -> cm^-1
FREQ_AU_AMU_TO_CM1 = (
    math.sqrt(HA_TO_J / (BOHR_TO_M**2 * AMU_TO_KG)) / (2.0 * math.pi * C_CM_S)
)

# Covalent radii (Angstrom, Cordero et al. / Pyykko) for neutral/ionic connectivity graph
COV_RADII_A = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66}

# Method settings matching sprint3_ts_r08w1.json and s2_ts_TS_R11_strecker_uncat.json
OPT_BASIS = "def2-SVP"
SP_BASIS = "def2-TZVP"
DF_AUX = "def2-universal-jkfit"
SOLVENT_MODEL = "IEF-PCM"
EPS_298 = 78.4
EPS_353_REF = 60.9
OPT_GRID = 2
SP_GRID = 3
LEBEDEV_ORDER = 17
OPT_CONV_TOL = 1e-9
IRC_CONV_TOL = 1e-8

# Locked rubric thresholds
MAX_FORCE_THRESHOLD_EV_A = 0.025
TARGET_MIN_FORCE_EV_A = 0.020
TARGET_TS_FORCE_EV_A = 0.020
TS_IMAG_MAX_CM1 = -50.0
IRC_CLOSURE_MAX_KCAL = 0.001

# Paths relative to REPO_ROOT (zero hardcoded absolute paths)
SEED_R11_PATH = (
    REPO_ROOT
    / "results"
    / "rung4_self_copying_loop"
    / "checkpoints"
    / "s2_ts_TS_R11_strecker_uncat.json"
)
SEED_R08_PATH = (
    REPO_ROOT / "results" / "rung4_self_copying_loop" / "sprint3_ts_r08w1.json"
)
OUT_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = OUT_DIR / "checkpoints"
BOARD_DIR = OUT_DIR / "expert_board"
MAIN_OUT_PATH = OUT_DIR / "exp22_s1_irc_r11_r08.json"
BOARD_OUT_PATH = BOARD_DIR / "sprint4_water_kinetics_physicist.json"


def _set_single_thread_env() -> None:
    for env_k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_k] = "1"
    import pyscf

    pyscf.lib.num_threads(1)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _human_time(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "inf"
    if seconds < 1e-6:
        return f"{seconds*1e9:.2f} ns"
    if seconds < 1e-3:
        return f"{seconds*1e6:.2f} us"
    if seconds < 1.0:
        return f"{seconds*1e3:.2f} ms"
    if seconds < 120.0:
        return f"{seconds:.2f} s"
    if seconds < 7200.0:
        return f"{seconds/60.0:.2f} min"
    if seconds < 172800.0:
        return f"{seconds/3600.0:.2f} hr"
    days = seconds / 86400.0
    if days < 730.0:
        return f"{days:.2f} d"
    yr = seconds / (365.25 * 86400.0)
    if yr < 1e4:
        return f"{yr:.2f} yr"
    return f"{yr:.2e} yr"


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _make_xyz_block(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    lines = [str(len(symbols)), comment]
    for s, (x, y, z) in zip(symbols, coords_ang):
        lines.append(f"{s:<2s} {x:13.6f} {y:13.6f} {z:13.6f}")
    return "\n".join(lines)


def _dist_matrix_ang(coords_ang: np.ndarray) -> np.ndarray:
    diff = coords_ang[:, None, :] - coords_ang[None, :, :]
    return np.linalg.norm(diff, axis=2)


def _connectivity_report(
    symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.28
) -> Dict[str, Any]:
    n = len(symbols)
    dmat = _dist_matrix_ang(coords_ang)
    adj: List[List[int]] = [[] for _ in range(n)]
    bonds: List[Dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            cutoff = scale * (COV_RADII_A[symbols[i]] + COV_RADII_A[symbols[j]])
            if dmat[i, j] <= cutoff:
                adj[i].append(j)
                adj[j].append(i)
                bonds.append(
                    {
                        "pair": f"{symbols[i]}{i}-{symbols[j]}{j}",
                        "i": i,
                        "j": j,
                        "dist_A": round(float(dmat[i, j]), 4),
                    }
                )
    visited = [False] * n
    fragments: List[Dict[str, Any]] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        comp: List[int] = []
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comp.sort()
        counts: Dict[str, int] = {}
        for idx in comp:
            counts[symbols[idx]] = counts.get(symbols[idx], 0) + 1
        # Hill order formula
        parts = []
        if "C" in counts:
            parts.append("C" + (str(counts["C"]) if counts["C"] > 1 else ""))
        if "H" in counts:
            parts.append("H" + (str(counts["H"]) if counts["H"] > 1 else ""))
        for el in sorted(k for k in counts if k not in ("C", "H")):
            parts.append(el + (str(counts[el]) if counts[el] > 1 else ""))
        comp_set = set(comp)
        frag_bonds = [
            f"{symbols[b['i']]}-{symbols[b['j']]}"
            for b in bonds
            if b["i"] in comp_set and b["j"] in comp_set
        ]
        fragments.append(
            {
                "indices": comp,
                "formula": "".join(parts),
                "counts": counts,
                "bond_types": sorted(frag_bonds),
                "species_guess": _classify_fragment(counts, frag_bonds),
            }
        )
    fragments.sort(key=lambda x: (-len(x["indices"]), x["formula"]))
    return {
        "scale_factor": scale,
        "n_fragments": len(fragments),
        "fragments": fragments,
        "fragment_summary": " + ".join(f["species_guess"] for f in fragments),
        "bonds": bonds,
    }


def _classify_fragment(counts: Dict[str, int], bond_types: List[str]) -> str:
    def _bt(a: str, b: str) -> int:
        k1, k2 = f"{a}-{b}", f"{b}-{a}"
        return sum(1 for x in bond_types if x == k1 or x == k2)

    c = counts.get("C", 0)
    h = counts.get("H", 0)
    n = counts.get("N", 0)
    o = counts.get("O", 0)
    if (c, h, n, o) == (0, 2, 0, 1):
        return "H2O"
    if (c, h, n, o) == (1, 2, 0, 1):
        return "CH2O"
    if (c, h, n, o) == (1, 3, 0, 1):
        return "[CH2OH]+" if _bt("O", "H") >= 1 else "CH3O"
    if (c, h, n, o) == (1, 0, 1, 0):
        return "[CN]-"
    if (c, h, n, o) == (1, 1, 1, 0):
        if _bt("C", "H") == 1 and _bt("N", "H") == 0:
            return "HCN"
        if _bt("N", "H") == 1 and _bt("C", "H") == 0:
            return "HNC"
        return "CHN_other"
    if (c, h, n, o) == (2, 3, 1, 1):
        if _bt("C", "C") >= 1 and _bt("O", "H") == 1 and _bt("C", "N") >= 1:
            return "HOCH2CN"
        return "C2H3NO_isomer"
    if (c, h, n, o) == (1, 3, 1, 1):
        if _bt("C", "O") >= 1 and _bt("O", "H") == 1 and _bt("N", "H") == 1:
            return "HN=CHOH"
        if _bt("N", "H") == 2 and _bt("C", "O") >= 1:
            return "HCONH2"
        return "CH3NO_isomer"
    return f"C{c}H{h}N{n}O{o}"


def _trans_rot_projector(coords_bohr: np.ndarray, masses_amu: np.ndarray) -> np.ndarray:
    """Build orthogonal projector P = I - sum_k u_k u_k^T removing TR modes in mass-weighted coords."""
    n = len(masses_amu)
    m_sqrt = np.sqrt(masses_amu)
    com = np.average(coords_bohr, axis=0, weights=masses_amu)
    rel = coords_bohr - com
    basis_vecs: List[np.ndarray] = []
    # 3 translations
    for ax in range(3):
        v = np.zeros((n, 3), dtype=float)
        v[:, ax] = m_sqrt
        basis_vecs.append(v.reshape(-1))
    # 3 rotations
    for ax in range(3):
        axis_vec = np.zeros(3, dtype=float)
        axis_vec[ax] = 1.0
        v = np.cross(axis_vec, rel) * m_sqrt[:, None]
        basis_vecs.append(v.reshape(-1))
    # Orthonormalize with SVD to handle linear molecules cleanly (linear 6th sv ~ 1e-4 from rounding)
    B = np.vstack(basis_vecs)  # (6, 3N)
    _, s, vt = np.linalg.svd(B, full_matrices=False)
    keep = s > 1e-3 * (s[0] if len(s) > 0 and s[0] > 0 else 1.0)
    Q = vt[keep]  # (n_tr, 3N)
    return np.eye(3 * n) - Q.T @ Q


def _mw_eigenanalysis(
    hess_4d: np.ndarray, coords_ang: np.ndarray, masses_amu: np.ndarray
) -> Dict[str, Any]:
    """Mass-weighted Eckart-projected harmonic analysis matching PySCF convention."""
    from quantum_core import hess_4d_to_2d

    n = len(masses_amu)
    h2d = 0.5 * (hess_4d_to_2d(hess_4d) + hess_4d_to_2d(hess_4d).T)
    m3 = np.repeat(masses_amu, 3)
    inv_sqrt_m = 1.0 / np.sqrt(m3)
    h_mw = (inv_sqrt_m[:, None] * h2d) * inv_sqrt_m[None, :]
    P = _trans_rot_projector(coords_ang * ANG_TO_BOHR, masses_amu)
    # Count TR modes from projector trace
    n_tr = int(round(3 * n - np.trace(P)))
    h_proj = P @ h_mw @ P
    evals, evecs = np.linalg.eigh(h_proj)
    # Discard the n_tr eigenvalues closest to 0 (projected-out TR subspace)
    tr_idx = set(np.argsort(np.abs(evals))[:n_tr].tolist())
    vib_idx = [i for i in range(3 * n) if i not in tr_idx]
    vib_evals = evals[vib_idx]
    vib_evecs = evecs[:, vib_idx]
    order = np.argsort(vib_evals)
    vib_evals = vib_evals[order]
    vib_evecs = vib_evecs[:, order]
    freqs_cm1 = [
        float(math.copysign(math.sqrt(abs(ev)) * FREQ_AU_AMU_TO_CM1, ev))
        for ev in vib_evals
    ]
    n_imag = sum(1 for f in freqs_cm1 if f < 0.0)
    return {
        "n_tr": n_tr,
        "is_linear": (n_tr == 5),
        "evals_vib": vib_evals,
        "evecs_vib_mw": vib_evecs,  # shape (3N, 3N - n_tr), unit norm in MW coords
        "freqs_cm1": freqs_cm1,
        "n_imag": n_imag,
        "min_freq_cm1": freqs_cm1[0] if freqs_cm1 else 0.0,
        "h_mw_raw": h_mw,
        "P": P,
    }


def _bofill_update(H: np.ndarray, s: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bofill Hessian update (mix of PSB and SR1) preserving symmetry."""
    s = np.asarray(s, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    ss = float(s @ s)
    if ss < 1e-16:
        return H
    v = y - H @ s
    vs = float(v @ s)
    vv = float(v @ v)
    if vv < 1e-20:
        return H
    dH_psb = (np.outer(v, s) + np.outer(s, v)) / ss - (vs / (ss * ss)) * np.outer(s, s)
    if abs(vs) > 1e-10 * math.sqrt(vv * ss):
        dH_sr1 = np.outer(v, v) / vs
        phi = (vs * vs) / (vv * ss)
        phi = min(1.0, max(0.0, phi))
        H_new = H + phi * dH_sr1 + (1.0 - phi) * dH_psb
    else:
        H_new = H + dH_psb
    return 0.5 * (H_new + H_new.T)


def _prfo_step_mw(
    g_mw: np.ndarray,
    h_mw: np.ndarray,
    P: np.ndarray,
    n_tr: int,
    trust_radius: float,
    follow_vec: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Partitioned RFO step in projected mass-weighted coordinates (maximize 1 mode, min rest)."""
    dim = len(g_mw)
    hp = 0.5 * (P @ h_mw @ P + (P @ h_mw @ P).T)
    gp = P @ g_mw
    evals, evecs = np.linalg.eigh(hp)
    tr_idx = set(np.argsort(np.abs(evals))[:n_tr].tolist())
    vib_idx = [i for i in range(dim) if i not in tr_idx]
    ve = evals[vib_idx]
    vv = evecs[:, vib_idx]
    # Select mode to maximize: follow_vec if high overlap, else lowest eigenvalue
    max_pos = int(np.argmin(ve))
    if follow_vec is not None:
        overlaps = np.abs(vv.T @ follow_vec)
        # Prefer modes with negative/small eigenvalue and strong overlap
        best_ov = int(np.argmax(overlaps))
        if overlaps[best_ov] >= 0.45 and ve[best_ov] < 0.05:
            max_pos = best_ov
    e_max = ve[max_pos]
    u_max = vv[:, max_pos]
    g_proj = vv.T @ gp
    g_max = g_proj[max_pos]
    # 1D maximization augmented Hessian: solve [[e_max, g_max], [g_max, 0]] largest eigenvalue
    aug_p = np.array([[e_max, g_max], [g_max, 0.0]])
    lp_vals, lp_vecs = np.linalg.eigh(aug_p)
    v_p = lp_vecs[:, -1]
    if abs(v_p[1]) < 1e-12:
        step_p = -math.copysign(trust_radius, g_max) if g_max != 0 else 0.0
    else:
        step_p = float(v_p[0] / v_p[1])
    # Remaining modes: minimization augmented Hessian (smallest eigenvalue)
    min_mask = [i for i in range(len(ve)) if i != max_pos]
    em = ve[min_mask]
    gm = g_proj[min_mask]
    um = vv[:, min_mask]
    m_dim = len(em)
    aug_n = np.zeros((m_dim + 1, m_dim + 1), dtype=float)
    aug_n[:m_dim, :m_dim] = np.diag(em)
    aug_n[:m_dim, m_dim] = gm
    aug_n[m_dim, :m_dim] = gm
    ln_vals, ln_vecs = np.linalg.eigh(aug_n)
    v_n = ln_vecs[:, 0]
    if abs(v_n[m_dim]) < 1e-12:
        step_n = np.zeros(m_dim, dtype=float)
    else:
        step_n = v_n[:m_dim] / v_n[m_dim]
    # Reassemble full step in MW coords
    dq = step_p * u_max + um @ step_n
    norm_dq = float(np.linalg.norm(dq))
    if norm_dq > trust_radius:
        dq = dq * (trust_radius / norm_dq)
    return dq, u_max, float(e_max)


def _eval_sp_energy(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int,
    spin: int,
    basis: str = SP_BASIS,
    eps: float = EPS_298,
    grid_level: int = SP_GRID,
) -> Dict[str, Any]:
    from quantum_core import build_df_solvent_mf, com_dipole_debye

    t0 = time.perf_counter()
    mf = build_df_solvent_mf(
        symbols,
        coords_ang,
        basis=basis,
        charge=charge,
        spin=spin,
        solvent_model=SOLVENT_MODEL,
        eps=eps,
        grid_level=grid_level,
        lebedev_order=LEBEDEV_ORDER,
        conv_tol=OPT_CONV_TOL,
        auxbasis=DF_AUX,
    )
    if not mf.converged:
        raise RuntimeError(f"SP SCF failed to converge for basis={basis}, eps={eps}")
    dip_mag, dip_vec = com_dipole_debye(mf, symbols, coords_ang)
    return {
        "energy_ha": float(mf.e_tot),
        "basis": basis,
        "grid_level": int(grid_level),
        "lebedev_order": int(LEBEDEV_ORDER),
        "solvent_model": SOLVENT_MODEL,
        "eps": float(eps),
        "dipole_com_debye": round(dip_mag, 4),
        "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass",
        "method": f"DF-B3LYP/{basis} ({DF_AUX}) + {SOLVENT_MODEL}(eps={eps}, leb={LEBEDEV_ORDER}, grid={grid_level})",
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _eval_eg(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int,
    spin: int,
    dm0: Optional[np.ndarray] = None,
    conv_tol: float = OPT_CONV_TOL,
    eps: float = EPS_298,
    grid_level: int = OPT_GRID,
    compute_hess: bool = False,
) -> Dict[str, Any]:
    from quantum_core import build_df_solvent_mf, com_dipole_debye, hess_2d_to_4d

    t0 = time.perf_counter()
    mf = build_df_solvent_mf(
        symbols,
        coords_ang,
        basis=OPT_BASIS,
        charge=charge,
        spin=spin,
        solvent_model=SOLVENT_MODEL,
        eps=eps,
        grid_level=grid_level,
        lebedev_order=LEBEDEV_ORDER,
        conv_tol=conv_tol,
        auxbasis=DF_AUX,
        dm0=dm0,
    )
    if not mf.converged:
        # retry cold
        mf = build_df_solvent_mf(
            symbols,
            coords_ang,
            basis=OPT_BASIS,
            charge=charge,
            spin=spin,
            solvent_model=SOLVENT_MODEL,
            eps=eps,
            grid_level=grid_level,
            lebedev_order=LEBEDEV_ORDER,
            conv_tol=conv_tol,
            auxbasis=DF_AUX,
            dm0=None,
        )
    if not mf.converged:
        raise RuntimeError(f"SCF failed to converge at conv_tol={conv_tol}")
    g_ha_bohr = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
    f_ev_a_vec = -g_ha_bohr * FORCE_HA_BOHR_TO_EV_A
    atom_f = np.linalg.norm(f_ev_a_vec, axis=1)
    max_f_atom = float(np.max(atom_f))
    max_f_comp = float(np.max(np.abs(f_ev_a_vec)))
    rms_f = float(np.sqrt(np.mean(f_ev_a_vec**2)))
    dm = mf.make_rdm1()
    dip_mag, dip_vec = com_dipole_debye(mf, symbols, coords_ang)
    res: Dict[str, Any] = {
        "energy_ha": float(mf.e_tot),
        "grad_ha_bohr": g_ha_bohr,
        "dm": dm,
        "max_force_eV_A": max_f_atom,
        "max_force_comp_eV_A": max_f_comp,
        "rms_force_eV_A": rms_f,
        "dipole_debye": dip_mag,
        "dipole_com_vec_debye": dip_vec,
        "wall_s": time.perf_counter() - t0,
    }
    if compute_hess:
        th = time.perf_counter()
        h_raw = mf.Hessian().kernel()
        res["hess_4d"] = hess_2d_to_4d(h_raw, len(symbols))
        res["hess_wall_s"] = time.perf_counter() - th
    return res


def _polish_ts(
    symbols: Sequence[str],
    coords_init_ang: np.ndarray,
    charge: int,
    spin: int,
    masses_amu: np.ndarray,
    max_steps: int = 18,
    force_tol_ev_a: float = TARGET_TS_FORCE_EV_A,
    log_prefix: str = "",
) -> Dict[str, Any]:
    """Verify or Bofill-P-RFO polish a TS until max_force <= force_tol and exact N_imag == 1."""
    t0 = time.perf_counter()
    coords = np.array(coords_init_ang, dtype=float)
    m_sqrt = np.sqrt(masses_amu)
    inv_m_sqrt = 1.0 / m_sqrt

    print(f"[{log_prefix}] TS step 0: SCF + grad + exact Hessian...", flush=True)
    cur = _eval_eg(symbols, coords, charge, spin, conv_tol=OPT_CONV_TOL, compute_hess=True)
    mw = _mw_eigenanalysis(cur["hess_4d"], coords, masses_amu)
    print(
        f"[{log_prefix}] TS step 0: E={cur['energy_ha']:.8f} Ha, maxF={cur['max_force_eV_A']:.5f} eV/A, "
        f"N_imag={mw['n_imag']}, nu0={mw['min_freq_cm1']:.2f} cm^-1 (hess {cur['hess_wall_s']:.1f}s)",
        flush=True,
    )

    if (
        cur["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A
        and mw["n_imag"] == 1
        and mw["min_freq_cm1"] < TS_IMAG_MAX_CM1
    ):
        return _pack_stationary(
            symbols, coords, cur, mw, charge, spin, n_steps=0, wall_s=time.perf_counter() - t0
        )

    h_mw = mw["h_mw_raw"].copy()
    follow_vec = mw["evecs_vib_mw"][:, 0].copy() if mw["n_imag"] >= 1 else None
    trust_r = 0.14
    best_f = cur["max_force_eV_A"]
    best_state = (coords.copy(), cur, mw)
    n_steps_done = 0

    for step in range(1, max_steps + 1):
        n_steps_done = step
        g_mw = (cur["grad_ha_bohr"] * inv_m_sqrt[:, None]).reshape(-1)
        P = _trans_rot_projector(coords * ANG_TO_BOHR, masses_amu)
        n_tr = int(round(3 * len(symbols) - np.trace(P)))
        dq_mw, u_max, _ = _prfo_step_mw(g_mw, h_mw, P, n_tr, trust_r, follow_vec=follow_vec)
        dx_bohr = (dq_mw.reshape(-1, 3)) * inv_m_sqrt[:, None]
        new_coords = coords + dx_bohr * BOHR_TO_ANG
        try:
            nxt = _eval_eg(
                symbols, new_coords, charge, spin, dm0=cur["dm"], conv_tol=OPT_CONV_TOL
            )
        except Exception as exc:
            print(f"[{log_prefix}] TS P-RFO step {step} SCF error: {exc}; shrinking trust_r", flush=True)
            trust_r = max(0.03, trust_r * 0.5)
            continue

        # Bofill update
        g_mw_new = (nxt["grad_ha_bohr"] * inv_m_sqrt[:, None]).reshape(-1)
        y_mw = g_mw_new - g_mw
        h_mw = _bofill_update(h_mw, dq_mw, y_mw)
        dE_kcal = (nxt["energy_ha"] - cur["energy_ha"]) * HA_TO_KCAL_MOL
        # Adapt trust radius based on gradient norm reduction
        g_norm_old = float(np.linalg.norm(P @ g_mw))
        g_norm_new = float(np.linalg.norm(P @ g_mw_new))
        if g_norm_new < g_norm_old * 1.15:
            trust_r = min(0.22, trust_r * 1.15)
        else:
            trust_r = max(0.04, trust_r * 0.65)
        follow_vec = u_max.copy()
        coords = new_coords
        cur = nxt
        print(
            f"[{log_prefix}] TS P-RFO step {step}: E={cur['energy_ha']:.8f} (dE={dE_kcal:+.3f} kcal), "
            f"maxF={cur['max_force_eV_A']:.5f} eV/A, rmsF={cur['rms_force_eV_A']:.5f}, trust={trust_r:.3f}",
            flush=True,
        )
        if cur["max_force_eV_A"] < best_f:
            best_f = cur["max_force_eV_A"]
            best_state = (coords.copy(), cur, None)
        if cur["max_force_eV_A"] <= force_tol_ev_a or (
            step >= 6 and cur["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A and abs(dE_kcal) < 0.05
        ):
            print(f"[{log_prefix}] TS reached maxF={cur['max_force_eV_A']:.5f} -> exact Hessian verify", flush=True)
            ver = _eval_eg(
                symbols, coords, charge, spin, dm0=cur["dm"], conv_tol=OPT_CONV_TOL, compute_hess=True
            )
            mw_v = _mw_eigenanalysis(ver["hess_4d"], coords, masses_amu)
            print(
                f"[{log_prefix}] TS verify: maxF={ver['max_force_eV_A']:.5f}, N_imag={mw_v['n_imag']}, "
                f"freqs0..2={[round(x,2) for x in mw_v['freqs_cm1'][:3]]} (hess {ver['hess_wall_s']:.1f}s)",
                flush=True,
            )
            if (
                ver["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A
                and mw_v["n_imag"] == 1
                and mw_v["min_freq_cm1"] < TS_IMAG_MAX_CM1
            ):
                return _pack_stationary(
                    symbols, coords, ver, mw_v, charge, spin, n_steps=step, wall_s=time.perf_counter() - t0
                )
            # Refresh exact Hessian for continued P-RFO
            cur = ver
            h_mw = mw_v["h_mw_raw"].copy()
            if mw_v["n_imag"] >= 1:
                follow_vec = mw_v["evecs_vib_mw"][:, 0].copy()
            trust_r = 0.08
            best_state = (coords.copy(), ver, mw_v)

    # Final fallback exact Hessian on best point
    bc, bcur, bmw = best_state
    if bmw is None:
        bcur = _eval_eg(symbols, bc, charge, spin, dm0=bcur["dm"], conv_tol=OPT_CONV_TOL, compute_hess=True)
        bmw = _mw_eigenanalysis(bcur["hess_4d"], bc, masses_amu)
    return _pack_stationary(
        symbols, bc, bcur, bmw, charge, spin, n_steps=n_steps_done, wall_s=time.perf_counter() - t0
    )


def _regularized_cart_inv_hess(
    h_mw: np.ndarray, masses_amu: np.ndarray, min_eig: float = 0.015, max_eig: float = 2.0
) -> np.ndarray:
    """Convert mass-weighted Hessian to positive-definite regularized Cartesian inverse Hessian."""
    m_sqrt = np.sqrt(np.repeat(masses_amu, 3))
    h_cart = (m_sqrt[:, None] * h_mw) * m_sqrt[None, :]
    h_cart = 0.5 * (h_cart + h_cart.T)
    evals, evecs = np.linalg.eigh(h_cart)
    evals_clamped = np.clip(evals, min_eig, max_eig)
    return evecs @ np.diag(1.0 / evals_clamped) @ evecs.T


def _optimize_minimum(
    symbols: Sequence[str],
    coords_init_ang: np.ndarray,
    charge: int,
    spin: int,
    masses_amu: np.ndarray,
    max_steps: int = 45,
    force_tol_ev_a: float = TARGET_MIN_FORCE_EV_A,
    label: str = "min",
    log_prefix: str = "",
    allow_imag_nudge: bool = True,
    init_dm: Optional[np.ndarray] = None,
    init_h_mw: Optional[np.ndarray] = None,
    hess_cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Damped Cartesian BFGS optimizer with dm0 & Hessian warm-start + exact Hessian verification."""
    t0 = time.perf_counter()
    n = len(symbols)
    coords = np.array(coords_init_ang, dtype=float)
    dim = 3 * n
    cur = _eval_eg(symbols, coords, charge, spin, dm0=init_dm, conv_tol=OPT_CONV_TOL)
    if init_h_mw is not None:
        H_inv = _regularized_cart_inv_hess(init_h_mw, masses_amu)
    else:
        H_inv = np.eye(dim, dtype=float) * (1.0 / 0.25)  # Ha/Bohr^2 inverse
    max_disp_bohr = 0.25
    n_steps_total = 0

    for attempt in range(2 if allow_imag_nudge else 1):
        for step in range(1, max_steps + 1):
            if cur["max_force_eV_A"] <= force_tol_ev_a:
                break
            n_steps_total += 1
            g = cur["grad_ha_bohr"].reshape(-1)
            # BFGS direction
            p = -(H_inv @ g).reshape(n, 3)
            # Remove net translation from step
            p -= np.mean(p, axis=0, keepdims=True)
            max_atom_step = float(np.max(np.linalg.norm(p, axis=1)))
            if max_atom_step > max_disp_bohr:
                p *= max_disp_bohr / max_atom_step
            # Line search (backtracking) to ensure energy drops
            accepted = False
            step_scale = 1.0
            for _ls in range(4):
                cand_bohr = coords * ANG_TO_BOHR + step_scale * p
                cand_ang = cand_bohr * BOHR_TO_ANG
                nxt = _eval_eg(
                    symbols, cand_ang, charge, spin, dm0=cur["dm"], conv_tol=OPT_CONV_TOL
                )
                dE = nxt["energy_ha"] - cur["energy_ha"]
                if dE <= 2e-5 or nxt["max_force_eV_A"] < 0.7 * cur["max_force_eV_A"]:
                    s = (step_scale * p).reshape(-1)
                    y = nxt["grad_ha_bohr"].reshape(-1) - g
                    sy = float(s @ y)
                    if sy > 1e-10:
                        rho = 1.0 / sy
                        I = np.eye(dim)
                        V = I - rho * np.outer(s, y)
                        H_inv = V @ H_inv @ V.T + rho * np.outer(s, s)
                    elif sy < -1e-6:
                        H_inv = np.eye(dim) * (1.0 / 0.30)
                    coords = cand_ang
                    cur = nxt
                    accepted = True
                    if step == 1 or step % 5 == 0 or cur["max_force_eV_A"] <= force_tol_ev_a:
                        print(
                            f"[{log_prefix}] {label} opt step {n_steps_total}: "
                            f"E={cur['energy_ha']:.8f}, dE={dE*HA_TO_KCAL_MOL:+.3f} kcal, "
                            f"maxF={cur['max_force_eV_A']:.5f} eV/A",
                            flush=True,
                        )
                    break
                step_scale *= 0.45
            if not accepted:
                # Steepest-descent reset
                H_inv = np.eye(dim) * (1.0 / 0.45)
                sd = -g.reshape(n, 3)
                sd -= np.mean(sd, axis=0, keepdims=True)
                mx = float(np.max(np.linalg.norm(sd, axis=1)))
                if mx > 0.08:
                    sd *= 0.08 / mx
                coords = (coords * ANG_TO_BOHR + sd) * BOHR_TO_ANG
                cur = _eval_eg(symbols, coords, charge, spin, dm0=cur["dm"], conv_tol=OPT_CONV_TOL)
                print(
                    f"[{log_prefix}] {label} opt step {n_steps_total} (SD reset): "
                    f"E={cur['energy_ha']:.8f}, maxF={cur['max_force_eV_A']:.5f} eV/A",
                    flush=True,
                )

        # Verify exact analytical Hessian
        print(f"[{log_prefix}] {label}: computing exact analytical Hessian...", flush=True)
        ver = _eval_eg(
            symbols, coords, charge, spin, dm0=cur["dm"], conv_tol=OPT_CONV_TOL, compute_hess=True
        )
        mw = _mw_eigenanalysis(ver["hess_4d"], coords, masses_amu)
        print(
            f"[{log_prefix}] {label} Hess: E={ver['energy_ha']:.8f}, maxF={ver['max_force_eV_A']:.5f}, "
            f"N_imag={mw['n_imag']}, freqs0..2={[round(x,2) for x in mw['freqs_cm1'][:3]]} "
            f"(hess {ver['hess_wall_s']:.1f}s)",
            flush=True,
        )
        cur = ver
        if mw["n_imag"] == 0 and ver["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A:
            break
        if attempt == 0 and allow_imag_nudge and mw["n_imag"] > 0:
            # Displace along softest imaginary mode and re-optimize
            v0 = mw["evecs_vib_mw"][:, 0]
            inv_m_sqrt = 1.0 / np.sqrt(masses_amu)
            disp_ang = (v0.reshape(n, 3) * inv_m_sqrt[:, None]) * 0.25 * BOHR_TO_ANG
            c_plus = coords + disp_ang
            c_minus = coords - disp_ang
            e_p = _eval_eg(symbols, c_plus, charge, spin, dm0=cur["dm"], conv_tol=OPT_CONV_TOL)
            e_m = _eval_eg(symbols, c_minus, charge, spin, dm0=cur["dm"], conv_tol=OPT_CONV_TOL)
            if e_p["energy_ha"] <= e_m["energy_ha"]:
                coords, cur = c_plus, e_p
            else:
                coords, cur = c_minus, e_m
            H_inv = np.eye(dim, dtype=float) * (1.0 / 0.25)
            force_tol_ev_a = min(force_tol_ev_a, 0.010)
            print(f"[{log_prefix}] {label}: nudged along imag mode ({mw['min_freq_cm1']:.2f} cm^-1), re-opt!", flush=True)

    return _pack_stationary(
        symbols, coords, cur, mw, charge, spin, n_steps=n_steps_total, wall_s=time.perf_counter() - t0
    )


def _pack_stationary(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    eg_res: Dict[str, Any],
    mw: Dict[str, Any],
    charge: int,
    spin: int,
    n_steps: int,
    wall_s: float,
) -> Dict[str, Any]:
    freqs = [round(float(f), 2) for f in mw["freqs_cm1"]]
    pos_freqs = [f for f in freqs if f > 0.0]
    return {
        "symbols": list(symbols),
        "charge": int(charge),
        "spin": int(spin),
        "coords_ang": [[round(float(v), 6) for v in row] for row in coords_ang],
        "energy_ha": float(eg_res["energy_ha"]),
        "xc": "B3LYP",
        "basis": OPT_BASIS,
        "df_auxbasis": DF_AUX,
        "solvent_model": SOLVENT_MODEL,
        "eps": EPS_298,
        "grid_level": OPT_GRID,
        "lebedev_order": LEBEDEV_ORDER,
        "n_steps": int(n_steps),
        "max_force_eV_A": round(float(eg_res["max_force_eV_A"]), 6),
        "max_force_comp_eV_A": round(float(eg_res["max_force_comp_eV_A"]), 6),
        "rms_force_eV_A": round(float(eg_res["rms_force_eV_A"]), 6),
        "converged": bool(eg_res["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A),
        "dipole_debye": round(float(eg_res["dipole_debye"]), 4),
        "dipole_com_vec_debye": eg_res["dipole_com_vec_debye"],
        "dipole_origin": "center_of_mass",
        "n_imag": int(mw["n_imag"]),
        "imag_freq_cm1": freqs[0] if freqs else None,
        "min_real_freq_cm1": min(pos_freqs) if pos_freqs else None,
        "freqs_cm1": freqs,
        "is_linear": bool(mw["is_linear"]),
        "hess_4d": eg_res["hess_4d"],  # stripped before JSON serialization
        "evecs_vib_mw": mw["evecs_vib_mw"],  # stripped before JSON serialization
        "evals_vib": mw["evals_vib"],  # stripped before JSON serialization
        "h_mw_raw": mw["h_mw_raw"],  # stripped before JSON serialization
        "dm": eg_res["dm"],  # stripped before JSON serialization
        "wall_s": round(float(wall_s), 2),
    }


def _strip_arrays(stat: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: v
        for k, v in stat.items()
        if k not in ("hess_4d", "evecs_vib_mw", "evals_vib", "h_mw_raw", "dm")
    }


def _lqa_step_mw(
    g_mw: np.ndarray,
    h_mw: np.ndarray,
    P: np.ndarray,
    n_tr: int,
    ds: float,
) -> np.ndarray:
    """Page-McIver (1988) Local Quadratic Approximation step of exact MW arc length ds.

    Analytically integrates the stiff perpendicular vibrational modes (e.g. 3500 cm^-1 O-H
    stretches) to the curved valley floor so the path never zigzags across canyon walls.
    """
    dim = len(g_mw)
    hp = 0.5 * (P @ h_mw @ P + (P @ h_mw @ P).T)
    gp = P @ g_mw
    evals, evecs = np.linalg.eigh(hp)
    tr_idx = set(np.argsort(np.abs(evals))[:n_tr].tolist())
    vib_idx = [i for i in range(dim) if i not in tr_idx]
    lam = evals[vib_idx]
    V = evecs[:, vib_idx]
    c = V.T @ gp

    def _disp(t: float) -> np.ndarray:
        out = np.empty_like(c)
        for j, (lj, cj) in enumerate(zip(lam, c)):
            lt = lj * t
            if abs(lt) < 1e-5:
                out[j] = -cj * t * (1.0 - 0.5 * lt)
            else:
                # Cap positive exponent for numerical safety; t is kept tiny by norm constraint
                expo = math.exp(min(-lt, 25.0))
                out[j] = cj * (expo - 1.0) / lj
        return out

    if float(np.linalg.norm(c)) < 1e-12:
        return np.zeros(dim, dtype=float)

    t_lo = 0.0
    t_hi = 0.25
    while float(np.linalg.norm(_disp(t_hi))) < ds and t_hi < 1e5:
        t_hi *= 2.5
    for _ in range(44):
        t_mid = 0.5 * (t_lo + t_hi)
        if float(np.linalg.norm(_disp(t_mid))) < ds:
            t_lo = t_mid
        else:
            t_hi = t_mid
    d_eig = _disp(0.5 * (t_lo + t_hi))
    dq = V @ d_eig
    # Ensure exact arc-length cap
    nrm = float(np.linalg.norm(dq))
    if nrm > ds * 1.01 and nrm > 0:
        dq *= ds / nrm
    return dq


def _run_irc_branch(
    symbols: Sequence[str],
    ts_coords_ang: np.ndarray,
    ts_energy_ha: float,
    ts_dm: np.ndarray,
    ts_h_mw: np.ndarray,
    v_imag_mw: np.ndarray,
    eigval_imag: float,
    direction: int,
    charge: int,
    spin: int,
    masses_amu: np.ndarray,
    max_steps: int = 20,
    ds_init: float = 0.18,
    ds_max: float = 0.36,
    ds_min: float = 0.05,
    log_prefix: str = "",
) -> Dict[str, Any]:
    """Mass-weighted Page-McIver LQA-IRC branch with Bofill Hessian updates & probe check."""
    branch = "plus" if direction > 0 else "minus"
    m_sqrt = np.sqrt(masses_amu)
    inv_m_sqrt = 1.0 / m_sqrt
    n = len(symbols)
    q_ts = (ts_coords_ang * ANG_TO_BOHR * m_sqrt[:, None]).reshape(-1)
    u0 = direction * v_imag_mw / np.linalg.norm(v_imag_mw)

    # Exact tiny probe step along +/- v_imag to verify strictly downhill quadratic curvature
    ds_probe = 0.04
    q_probe = q_ts + ds_probe * u0
    x_probe_ang = (q_probe.reshape(n, 3) * inv_m_sqrt[:, None]) * BOHR_TO_ANG
    probe = _eval_eg(symbols, x_probe_ang, charge, spin, dm0=ts_dm, conv_tol=OPT_CONV_TOL)
    dE_probe_ha = probe["energy_ha"] - ts_energy_ha
    dE_pred_ha = 0.5 * eigval_imag * (ds_probe**2)

    g_probe_mw = (probe["grad_ha_bohr"] * inv_m_sqrt[:, None]).reshape(-1)
    frames: List[Dict[str, Any]] = [
        {
            "step": 0,
            "s_mw": 0.0,
            "energy_ha": float(ts_energy_ha),
            "rel_TS_kcal_mol": 0.0,
            "max_force_eV_A": None,
            "g_mw_norm": 0.0,
        },
        {
            "step": 1,
            "s_mw": round(ds_probe, 5),
            "energy_ha": float(probe["energy_ha"]),
            "rel_TS_kcal_mol": round(dE_probe_ha * HA_TO_KCAL_MOL, 5),
            "max_force_eV_A": round(probe["max_force_eV_A"], 5),
            "g_mw_norm": round(float(np.linalg.norm(g_probe_mw)), 6),
        },
    ]

    q = q_probe.copy()
    s_arc = ds_probe
    cur = probe
    g_mw = g_probe_mw.copy()
    # Initialize LQA Hessian from exact analytical TS Hessian (zero stiff-mode oscillation!)
    h_mw = ts_h_mw.copy()
    ds = ds_init
    low_drop_count = 0
    stop_reason = "max_steps"
    print(
        f"[{log_prefix}] LQA-IRC({branch}) probe s={ds_probe:.2f}: dE={dE_probe_ha*HA_TO_KCAL_MOL:+.4f} kcal "
        f"(quad pred {dE_pred_ha*HA_TO_KCAL_MOL:+.4f}), maxF={probe['max_force_eV_A']:.4f}",
        flush=True,
    )

    for step in range(2, max_steps + 1):
        x_cur_bohr = q.reshape(n, 3) * inv_m_sqrt[:, None]
        P = _trans_rot_projector(x_cur_bohr, masses_amu)
        n_tr = int(round(3 * n - np.trace(P)))
        g_norm = float(np.linalg.norm(P @ g_mw))
        if g_norm < 1e-8:
            stop_reason = "zero_grad"
            break

        accepted = False
        try_ds = ds
        for bt in range(4):
            dq_mw = _lqa_step_mw(g_mw, h_mw, P, n_tr, try_ds)
            if float(np.linalg.norm(dq_mw)) < 1e-6:
                break
            q_cand = q + dq_mw
            x_cand_ang = (q_cand.reshape(n, 3) * inv_m_sqrt[:, None]) * BOHR_TO_ANG
            nxt = _eval_eg(
                symbols, x_cand_ang, charge, spin, dm0=cur["dm"], conv_tol=IRC_CONV_TOL
            )
            dE_ha = nxt["energy_ha"] - cur["energy_ha"]
            if dE_ha < -1e-7 or (dE_ha < 5e-5 and nxt["max_force_eV_A"] < 0.75 * cur["max_force_eV_A"]):
                g_mw_new = (nxt["grad_ha_bohr"] * inv_m_sqrt[:, None]).reshape(-1)
                h_mw = _bofill_update(h_mw, dq_mw, g_mw_new - g_mw)
                dE_kcal = dE_ha * HA_TO_KCAL_MOL
                step_arc = float(np.linalg.norm(dq_mw))
                s_arc += step_arc
                q = q_cand
                cur = nxt
                g_mw = g_mw_new
                if bt == 0 and dE_ha < 0:
                    ds = min(ds_max, try_ds * 1.25)
                else:
                    ds = max(ds_min, try_ds)
                accepted = True
                rel_ts = (cur["energy_ha"] - ts_energy_ha) * HA_TO_KCAL_MOL
                frames.append(
                    {
                        "step": step,
                        "s_mw": round(s_arc, 5),
                        "energy_ha": float(cur["energy_ha"]),
                        "rel_TS_kcal_mol": round(rel_ts, 5),
                        "max_force_eV_A": round(cur["max_force_eV_A"], 5),
                        "g_mw_norm": round(float(np.linalg.norm(g_mw)), 6),
                    }
                )
                print(
                    f"[{log_prefix}] LQA-IRC({branch}) step {step:2d} s={s_arc:.2f}: "
                    f"relTS={rel_ts:+.2f} kcal, dE={dE_kcal:+.3f}, maxF={cur['max_force_eV_A']:.4f}, ds={step_arc:.3f}",
                    flush=True,
                )
                if abs(dE_kcal) < 0.25 and rel_ts < -0.5:
                    low_drop_count += 1
                else:
                    low_drop_count = 0
                break
            try_ds *= 0.45
            if try_ds < 0.015:
                break

        if not accepted:
            stop_reason = "basin_floor_lqa_converged"
            break
        if cur["max_force_eV_A"] <= 0.14 and step >= 5:
            stop_reason = "low_gradient_basin_reached"
            break
        if low_drop_count >= 2 and step >= 6:
            stop_reason = "flat_basin_energy_plateau"
            break

    end_coords_ang = (q.reshape(n, 3) * inv_m_sqrt[:, None]) * BOHR_TO_ANG
    strictly_downhill = all(
        frames[i]["energy_ha"] <= frames[i - 1]["energy_ha"] + 5e-5 for i in range(1, len(frames))
    )
    return {
        "branch": branch,
        "integrator": "Page-McIver_LQA_Bofill",
        "direction": int(direction),
        "n_frames": len(frames),
        "total_s_mw": round(s_arc, 5),
        "stop_reason": stop_reason,
        "strictly_monotone_downhill": strictly_downhill,
        "probe_dE_kcal_mol": round(dE_probe_ha * HA_TO_KCAL_MOL, 5),
        "probe_quad_pred_kcal_mol": round(dE_pred_ha * HA_TO_KCAL_MOL, 5),
        "probe_downhill": bool(dE_probe_ha < 0.0),
        "frames": frames,
        "endpoint_coords_ang": end_coords_ang,
        "endpoint_dm": cur["dm"],
        "endpoint_h_mw": h_mw,
        "endpoint_energy_ha": float(cur["energy_ha"]),
        "endpoint_rel_TS_kcal_mol": round((cur["energy_ha"] - ts_energy_ha) * HA_TO_KCAL_MOL, 4),
        "endpoint_connectivity": _connectivity_report(symbols, end_coords_ang),
    }


def _rrho_thermo_1atm(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    energy_ha: float,
    freqs_cm1: Sequence[float],
    T_K: float,
    rot_sym: int = 1,
    P_atm: float = 1.0,
    is_linear: bool = False,
    qrrho_omega0_cm1: float = 100.0,
    is_ts: bool = False,
) -> Dict[str, Any]:
    """Exact ideal-gas RRHO & Grimme quasi-RRHO at (T_K, P_atm) matching PySCF native thermo."""
    from quantum_core import get_atomic_masses_amu

    masses_amu = get_atomic_masses_amu(symbols)
    total_mass_kg = float(np.sum(masses_amu)) * AMU_TO_KG
    kT_J = KB_J_K * T_K
    P_Pa = P_atm * 101325.0

    # Translation
    Lambda = H_J_S / math.sqrt(2.0 * math.pi * total_mass_kg * kT_J)
    q_trans = (kT_J / P_Pa) / (Lambda**3)
    S_trans = KB_J_K * (math.log(q_trans) + 2.5)
    U_trans = 1.5 * kT_J
    H_trans = U_trans + kT_J  # + PV = kT

    # Rotation
    com = np.average(coords_ang, axis=0, weights=masses_amu)
    rel_m = (coords_ang - com) * 1e-10
    m_kg = masses_amu * AMU_TO_KG
    I_tensor = np.zeros((3, 3), dtype=float)
    for mi, (x, y, z) in zip(m_kg, rel_m):
        I_tensor[0, 0] += mi * (y * y + z * z)
        I_tensor[1, 1] += mi * (x * x + z * z)
        I_tensor[2, 2] += mi * (x * x + y * y)
        I_tensor[0, 1] -= mi * x * y
        I_tensor[0, 2] -= mi * x * z
        I_tensor[1, 2] -= mi * y * z
    I_tensor[1, 0] = I_tensor[0, 1]
    I_tensor[2, 0] = I_tensor[0, 2]
    I_tensor[2, 1] = I_tensor[1, 2]
    I_vals = np.sort(np.linalg.eigvalsh(I_tensor))
    lin_flag = is_linear or (I_vals[0] < 1e-4 * max(I_vals[2], 1e-60))
    if lin_flag:
        I_rot = 0.5 * (I_vals[1] + I_vals[2])
        theta_r = (HBAR_J_S**2) / (2.0 * I_rot * KB_J_K)
        q_rot = T_K / (rot_sym * theta_r)
        S_rot = KB_J_K * (math.log(q_rot) + 1.0)
        U_rot = kT_J
    else:
        thetas = (HBAR_J_S**2) / (2.0 * np.maximum(I_vals, 1e-60) * KB_J_K)
        q_rot = (math.sqrt(math.pi) / rot_sym) * math.sqrt((T_K**3) / (thetas[0] * thetas[1] * thetas[2]))
        S_rot = KB_J_K * (math.log(q_rot) + 1.5)
        U_rot = 1.5 * kT_J

    # Vibration (positive real frequencies only; filter imaginary mode on TS)
    pos_freqs = [float(f) for f in freqs_cm1 if float(f) > 0.0]
    ZPE_J = 0.0
    U_vib_J = 0.0
    S_vib_rrho = 0.0
    S_vib_qrrho = 0.0
    B_av = 1.0e-44  # Grimme (2012) average moment of inertia kg*m^2
    for nu in pos_freqs:
        freq_hz = nu * C_CM_S
        h_nu = H_J_S * freq_hz
        x = h_nu / kT_J
        ZPE_J += 0.5 * h_nu
        if x < 500.0:
            ex = math.exp(-x)
            U_vib_J += h_nu * ex / (1.0 - ex)
            s_ho = KB_J_K * (x / (math.exp(x) - 1.0) - math.log(1.0 - ex))
        else:
            s_ho = 0.0
        S_vib_rrho += s_ho
        # Grimme qRRHO entropy interpolation
        mu = H_J_S / (8.0 * math.pi**2 * freq_hz)
        mu_p = (mu * B_av) / (mu + B_av)
        q_rr = math.sqrt((8.0 * math.pi**3 * mu_p * kT_J) / (H_J_S**2))
        s_rr = KB_J_K * (0.5 + math.log(q_rr))
        w = 1.0 / (1.0 + (qrrho_omega0_cm1 / nu) ** 4)
        S_vib_qrrho += w * s_ho + (1.0 - w) * s_rr

    H_corr_J = H_trans + U_rot + ZPE_J + U_vib_J
    S_tot_rrho_J = S_trans + S_rot + S_vib_rrho
    S_tot_qrrho_J = S_trans + S_rot + S_vib_qrrho
    G_corr_rrho_J = H_corr_J - T_K * S_tot_rrho_J
    G_corr_qrrho_J = H_corr_J - T_K * S_tot_qrrho_J
    return {
        "T_K": float(T_K),
        "P_atm": float(P_atm),
        "rot_sym": int(rot_sym),
        "is_linear": bool(lin_flag),
        "n_pos_modes": len(pos_freqs),
        "ZPE_ha": ZPE_J / HA_TO_J,
        "H_corr_ha": H_corr_J / HA_TO_J,
        "G_corr_rrho_ha": G_corr_rrho_J / HA_TO_J,
        "G_corr_qrrho_ha": G_corr_qrrho_J / HA_TO_J,
        "G_tot_rrho_1atm_ha": energy_ha + G_corr_rrho_J / HA_TO_J,
        "G_tot_qrrho_1atm_ha": energy_ha + G_corr_qrrho_J / HA_TO_J,
        "H_tot_1atm_ha": energy_ha + H_corr_J / HA_TO_J,
        "S_rrho_cal_mol_K": (S_tot_rrho_J * NA) / 4.184,
        "S_qrrho_cal_mol_K": (S_tot_qrrho_J * NA) / 4.184,
    }


def _std_state_shift_kcal(T_K: float) -> float:
    """RT * ln(V_m / 1 L) shift when converting 1 atm ideal gas to 1 M solution (per mole)."""
    v_m_L = R_L_ATM_MOL_K * T_K / 1.0
    return R_KCAL_MOL_K * T_K * math.log(v_m_L)


def _eckart_transmission_prob(
    e_dim: float, p1: float, p2: float, u_star: float
) -> float:
    """Numerically overflow-safe exact asymmetric 1D Eckart tunneling probability T(E).

    All energies (e_dim, p1, p2) and u_star = h*c*|nu*|/(k_B*T) are dimensionless (in units of k_B*T).
    """
    if p1 <= 0.0 or p2 <= 0.0 or u_star <= 0.0:
        return 1.0 if e_dim >= max(0.0, p1) else 0.0
    e_p = e_dim + p2 - p1
    if e_dim <= 0.0 or e_p <= 0.0:
        return 0.0
    inv_sum = (1.0 / math.sqrt(p1)) + (1.0 / math.sqrt(p2))
    pref = (4.0 * math.pi) / (u_star * inv_sum)
    a = pref * math.sqrt(e_dim)
    b = pref * math.sqrt(e_p)
    alpha1 = (2.0 * math.pi * p1) / u_star
    alpha2 = (2.0 * math.pi * p2) / u_star
    disc = 4.0 * alpha1 * alpha2 - (math.pi**2)
    # T(E) = (cosh(a+b) - cosh(a-b)) / (cosh(a+b) + cosh(d))  (if disc >= 0)
    #      = (cosh(a+b) - cosh(a-b)) / (cosh(a+b) + cos(|d|))   (if disc < 0)
    # Rewrite safely using log-sum-exp style dominance of M = max(a+b, d)
    xp = a + b
    xm = abs(a - b)
    if disc >= 0.0:
        d = math.sqrt(disc)
        M = max(xp, d)
        # Note cosh(x) = 0.5*(exp(x) + exp(-x)); multiply numerator & denom by 2*exp(-M)
        num_c = (math.exp(xp - M) + math.exp(-xp - M)) - (
            math.exp(xm - M) + math.exp(-xm - M)
        )
        den_c = (math.exp(xp - M) + math.exp(-xp - M)) + (
            math.exp(d - M) + math.exp(-d - M)
        )
        val = num_c / den_c
    else:
        d_im = math.sqrt(-disc)
        M = xp
        num_c = (math.exp(xp - M) + math.exp(-xp - M)) - (
            math.exp(xm - M) + math.exp(-xm - M)
        )
        den_c = (math.exp(xp - M) + math.exp(-xp - M)) + 2.0 * math.cos(d_im) * math.exp(-M)
        val = num_c / den_c
    return float(min(1.0, max(0.0, val)))


def _kappa_wigner(nu_imag_cm1: float, T_K: float) -> float:
    u = (H_J_S * C_CM_S * abs(nu_imag_cm1)) / (KB_J_K * T_K)
    return float(1.0 + (u * u) / 24.0)


def _kappa_eckart(
    nu_imag_cm1: float, V1_kcal_mol: float, V2_kcal_mol: float, T_K: float
) -> Optional[float]:
    """Exact thermal Boltzmann ratio kappa_Eckart(T) = exp(V1/RT) * int T(E)*exp(-E/RT) d(E/RT)."""
    if V1_kcal_mol <= 0.0 or V2_kcal_mol <= 0.0 or abs(nu_imag_cm1) <= 0.0:
        return None
    RT = R_KCAL_MOL_K * T_K
    p1 = V1_kcal_mol / RT
    p2 = V2_kcal_mol / RT
    u_star = (H_J_S * C_CM_S * abs(nu_imag_cm1)) / (KB_J_K * T_K)
    e0 = max(0.0, p1 - p2)
    # Integrate in shifted variable w = e - p1 so exp(-w) = exp(p1 - e) (never overflows exp(p1)!)
    # kappa = int_{e0 - p1}^{inf} T(w + p1) * exp(-w) dw
    w_min = e0 - p1
    w_max = max(35.0, 25.0)
    # Split integration around w = 0 (barrier top) for sharp accuracy
    val1, _ = integrate.quad(
        lambda w: _eckart_transmission_prob(w + p1, p1, p2, u_star) * math.exp(-w),
        w_min,
        0.0,
        limit=200,
        epsabs=1e-7,
        epsrel=1e-6,
    )
    val2, _ = integrate.quad(
        lambda w: _eckart_transmission_prob(w + p1, p1, p2, u_star) * math.exp(-w),
        0.0,
        w_max,
        limit=200,
        epsabs=1e-7,
        epsrel=1e-6,
    )
    return float(val1 + val2)


def _eyring_rate(dG_kcal_mol: float, T_K: float, kappa: float = 1.0) -> float:
    """Eyring rate constant (s^-1 for 1st-order / M^(1-m) s^-1 for m-th order at 1 M std state)."""
    pref = (KB_J_K * T_K) / H_J_S
    expo = -dG_kcal_mol / (R_KCAL_MOL_K * T_K)
    if expo < -700.0:
        return 0.0
    return float(kappa * pref * math.exp(min(expo, 50.0)))


def _self_test_eckart() -> None:
    """Verify exact Eckart converges to Wigner in shallow-barrier high-T limit."""
    nu = -300.0
    T = 1000.0
    u = (H_J_S * C_CM_S * abs(nu)) / (KB_J_K * T)
    kw = _kappa_wigner(nu, T)
    ke = _kappa_eckart(nu, 30.0, 30.0, T)
    assert ke is not None and abs(ke - kw) < 2e-3, f"Eckart self-test failed: {ke} vs {kw} (u={u})"


def _compute_native_thermo_check(
    stat: Dict[str, Any],
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    rot_sym: int,
    T_K: float = 298.15,
) -> Dict[str, Any]:
    from quantum_core import native_pyscf_thermo_summary

    nat = native_pyscf_thermo_summary(
        symbols,
        coords_ang,
        stat["energy_ha"],
        stat["hess_4d"],
        basis=OPT_BASIS,
        charge=stat["charge"],
        spin=stat["spin"],
        T_K=T_K,
        P_atm=1.0,
    )
    cust = _rrho_thermo_1atm(
        symbols,
        coords_ang,
        stat["energy_ha"],
        stat["freqs_cm1"],
        T_K=T_K,
        rot_sym=rot_sym,
        P_atm=1.0,
        is_linear=stat["is_linear"],
        is_ts=(stat["n_imag"] == 1),
    )
    # Note: PySCF native thermo omits rot_sym != 1 division on some versions, so compare both raw & sym-adjusted
    diff_raw = (cust["G_tot_rrho_1atm_ha"] - nat["G_tot_ha"]) * HA_TO_KCAL_MOL
    sym_adj_kcal = R_KCAL_MOL_K * T_K * math.log(rot_sym / max(nat["sym_number"], 1))
    diff_sym_aligned = diff_raw - sym_adj_kcal
    return {
        "T_K": T_K,
        "rot_sym_physical": int(rot_sym),
        "native_sym_number_reported": int(nat["sym_number"]),
        "n_modes_real_pos": int(nat["n_positive_modes"]),
        "n_imag_filtered": int(nat["n_imag_or_nonpos_filtered"]),
        "G_native_pyscf_1atm_ha": round(nat["G_tot_ha"], 8),
        "G_custom_rrho_1atm_ha": round(cust["G_tot_rrho_1atm_ha"], 8),
        "diff_custom_minus_native_kcal_mol": round(diff_raw, 5),
        "diff_sym_aligned_kcal_mol": round(diff_sym_aligned, 5),
        "within_0p05_kcal_mol": bool(abs(diff_sym_aligned) < 0.05),
    }


def _evaluate_monomer(
    name: str,
    symbols: Sequence[str],
    seed_coords_ang: np.ndarray,
    rot_sym: int,
    masses_amu: np.ndarray,
    log_prefix: str,
    force_tol: float = 0.018,
) -> Dict[str, Any]:
    stat = _optimize_minimum(
        symbols,
        seed_coords_ang,
        charge=0,
        spin=0,
        masses_amu=masses_amu,
        max_steps=35,
        force_tol_ev_a=force_tol,
        label=f"mon_{name}",
        log_prefix=log_prefix,
        allow_imag_nudge=True,
    )
    coords = np.array(stat["coords_ang"], dtype=float)
    sp_78 = _eval_sp_energy(symbols, coords, 0, 0, basis=SP_BASIS, eps=EPS_298, grid_level=SP_GRID)
    sp_61 = _eval_sp_energy(symbols, coords, 0, 0, basis=SP_BASIS, eps=EPS_353_REF, grid_level=SP_GRID)
    nat_chk = _compute_native_thermo_check(stat, symbols, coords, rot_sym=rot_sym, T_K=298.15)
    return {
        "name": name,
        "rot_sym": int(rot_sym),
        "stationary": _strip_arrays(stat),
        "sp_eps78p4": sp_78,
        "sp_eps60p9": sp_61,
        "native_thermo_crosscheck_298K": nat_chk,
        "xyz": _make_xyz_block(
            symbols, coords, f"{name} DF-B3LYP/def2-SVP E={stat['energy_ha']:.8f}"
        ),
    }


def _composite_G_1M(
    stat: Dict[str, Any],
    sp_energy_ha: float,
    T_K: float,
    rot_sym: int,
    use_qrrho: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    """Return G(1 M, T_K) in Ha using SP electronic energy + SVP RRHO/qRRHO thermal correction."""
    th = _rrho_thermo_1atm(
        stat["symbols"],
        np.array(stat["coords_ang"], dtype=float),
        stat["energy_ha"],
        stat["freqs_cm1"],
        T_K=T_K,
        rot_sym=rot_sym,
        P_atm=1.0,
        is_linear=stat["is_linear"],
        is_ts=(stat["n_imag"] == 1),
    )
    g_corr = th["G_corr_qrrho_ha"] if use_qrrho else th["G_corr_rrho_ha"]
    shift_ha = _std_state_shift_kcal(T_K) / HA_TO_KCAL_MOL
    return sp_energy_ha + g_corr + shift_ha, th


def _run_worker(task_spec: Dict[str, Any]) -> Dict[str, Any]:
    _set_single_thread_env()
    import pyscf
    from quantum_core import (
        choose_primary_tunneling,
        diffusion_capped_rate,
        get_atomic_masses_amu,
        verify_reaction_spin_balance,
        water_dielectric_ref,
        water_pkw,
    )

    assert pyscf.lib.num_threads() == 1, f"Expected 1 thread, got {pyscf.lib.num_threads()}"
    _self_test_eckart()

    t_start = time.perf_counter()
    ts_id = task_spec["ts_id"]
    ckpt_path = CKPT_DIR / f"exp22_s1_{ts_id}.json"
    symbols = task_spec["symbols"]
    masses = get_atomic_masses_amu(symbols)
    charge = task_spec["charge"]
    spin = task_spec["spin"]
    log_prefix = ts_id

    result: Dict[str, Any] = {
        "schema_version": "4.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 4,
        "exp22_sprint": 1,
        "expert_id": "water_kinetics_physicist",
        "id": ts_id,
        "equation": task_spec["equation"],
        "category": task_spec["category"],
        "seed_source": task_spec["seed_source"],
        "pyscf_threads": int(pyscf.lib.num_threads()),
        "method": {
            "opt_hess_irc": f"DF-B3LYP/{OPT_BASIS} ({DF_AUX}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={OPT_GRID}, conv_tol={OPT_CONV_TOL})",
            "sp_298K": f"DF-B3LYP/{SP_BASIS} ({DF_AUX}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={SP_GRID}, conv_tol={OPT_CONV_TOL})",
            "sp_353K_phys_eps": f"DF-B3LYP/{SP_BASIS} ({DF_AUX}) + {SOLVENT_MODEL}(eps={EPS_353_REF}, leb={LEBEDEV_ORDER}, grid={SP_GRID}, conv_tol={OPT_CONV_TOL})",
            "symmetry": False,
        },
        "atom_charge_spin_balance": verify_reaction_spin_balance(
            task_spec["r_spins"], spin, task_spec["p_spins"]
        ),
        "started_utc": _utc_now(),
        "status": "RUNNING",
        "ts_verified": False,
        "irc_verified": False,
    }
    prev_ckpt_data: Optional[Dict[str, Any]] = None
    if ckpt_path.exists():
        try:
            prev_ckpt_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except Exception:
            prev_ckpt_data = None
    _write_json_atomic(ckpt_path, result)

    # 1. Verify / Polish TS
    seed_coords = np.array(task_spec["seed_coords_ang"], dtype=float)
    ts_stat = _polish_ts(
        symbols,
        seed_coords,
        charge=charge,
        spin=spin,
        masses_amu=masses,
        max_steps=task_spec.get("ts_max_steps", 18),
        force_tol_ev_a=TARGET_TS_FORCE_EV_A,
        log_prefix=log_prefix,
    )
    ts_coords = np.array(ts_stat["coords_ang"], dtype=float)
    ts_verified = bool(
        ts_stat["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A
        and ts_stat["n_imag"] == 1
        and (ts_stat["imag_freq_cm1"] is not None and ts_stat["imag_freq_cm1"] < TS_IMAG_MAX_CM1)
    )
    # Reuse converged TS density matrix & matching checkpointed TZVP SPs if coords identical
    ts_dm = ts_stat["dm"]
    reuse_sp = False
    if prev_ckpt_data is not None:
        try:
            prev_c = np.array(prev_ckpt_data.get("ts", {}).get("coords_ang", []), dtype=float)
            reuse_sp = (
                prev_c.shape == ts_coords.shape
                and float(np.max(np.abs(prev_c - ts_coords))) < 1e-4
                and "ts_sp_eps78p4" in prev_ckpt_data
                and "ts_sp_eps60p9" in prev_ckpt_data
            )
        except Exception:
            reuse_sp = False
    if reuse_sp and prev_ckpt_data is not None:
        ts_sp_78 = prev_ckpt_data["ts_sp_eps78p4"]
        ts_sp_61 = prev_ckpt_data["ts_sp_eps60p9"]
        print(f"[{log_prefix}] Reused matching TS TZVP SPs from checkpoint.", flush=True)
    else:
        ts_sp_78 = _eval_sp_energy(symbols, ts_coords, charge, spin, basis=SP_BASIS, eps=EPS_298, grid_level=SP_GRID)
        ts_sp_61 = _eval_sp_energy(symbols, ts_coords, charge, spin, basis=SP_BASIS, eps=EPS_353_REF, grid_level=SP_GRID)
    ts_nat = _compute_native_thermo_check(ts_stat, symbols, ts_coords, rot_sym=1, T_K=298.15)
    ts_conn = _connectivity_report(symbols, ts_coords)

    result["ts_verified"] = ts_verified
    result["ts"] = _strip_arrays(ts_stat)
    result["ts_connectivity"] = ts_conn
    result["ts_sp_eps78p4"] = ts_sp_78
    result["ts_sp_eps60p9"] = ts_sp_61
    result["ts_native_thermo_298K"] = ts_nat
    result["xyz_ts"] = _make_xyz_block(
        symbols,
        ts_coords,
        f"{ts_id} TS DF-B3LYP/{OPT_BASIS} nu*={ts_stat['imag_freq_cm1']}cm-1 E={ts_stat['energy_ha']:.8f}",
    )
    result["status"] = "TS_VERIFIED_IRC_RUNNING" if ts_verified else "TS_UNVERIFIED"
    _write_json_atomic(ckpt_path, result)

    # 2. Bidirectional Page-McIver LQA-IRC from exact TS eigenvector & exact TS Hessian
    v_imag = ts_stat["evecs_vib_mw"][:, 0]
    ev_imag = float(ts_stat["evals_vib"][0])
    ts_h_mw = ts_stat["h_mw_raw"]
    _strip_irc = ("endpoint_coords_ang", "endpoint_dm", "endpoint_h_mw")
    print(f"[{log_prefix}] Launching LQA-IRC(+) branch...", flush=True)
    irc_plus = _run_irc_branch(
        symbols,
        ts_coords,
        ts_stat["energy_ha"],
        ts_dm,
        ts_h_mw,
        v_imag,
        ev_imag,
        direction=+1,
        charge=charge,
        spin=spin,
        masses_amu=masses,
        max_steps=task_spec.get("irc_max_steps", 18),
        ds_init=task_spec.get("irc_ds_init", 0.18),
        ds_max=task_spec.get("irc_ds_max", 0.38),
        log_prefix=log_prefix,
    )
    result["irc_plus"] = {k: v for k, v in irc_plus.items() if k not in _strip_irc}
    _write_json_atomic(ckpt_path, result)

    print(f"[{log_prefix}] Launching LQA-IRC(-) branch...", flush=True)
    irc_minus = _run_irc_branch(
        symbols,
        ts_coords,
        ts_stat["energy_ha"],
        ts_dm,
        ts_h_mw,
        v_imag,
        ev_imag,
        direction=-1,
        charge=charge,
        spin=spin,
        masses_amu=masses,
        max_steps=task_spec.get("irc_max_steps", 18),
        ds_init=task_spec.get("irc_ds_init", 0.18),
        ds_max=task_spec.get("irc_ds_max", 0.38),
        log_prefix=log_prefix,
    )
    result["irc_minus"] = {k: v for k, v in irc_minus.items() if k not in _strip_irc}
    irc_closure_err_kcal = (
        abs(irc_plus["frames"][0]["energy_ha"] - irc_minus["frames"][0]["energy_ha"])
        * HA_TO_KCAL_MOL
    )
    # Also compute gap from exact TS energy
    irc_ts_gap_kcal = (
        max(
            abs(irc_plus["frames"][0]["energy_ha"] - ts_stat["energy_ha"]),
            abs(irc_minus["frames"][0]["energy_ha"] - ts_stat["energy_ha"]),
        )
        * HA_TO_KCAL_MOL
    )
    result["irc_closure_err_kcal_mol"] = round(float(max(irc_closure_err_kcal, irc_ts_gap_kcal)), 8)
    _write_json_atomic(ckpt_path, result)

    # 3. Optimize + Hessian both IRC endpoints (warm-started from LQA dm0 & Bofill Hessian)
    print(f"[{log_prefix}] Optimizing IRC(+) endpoint...", flush=True)
    ep_plus_stat = _optimize_minimum(
        symbols,
        irc_plus["endpoint_coords_ang"],
        charge=charge,
        spin=spin,
        masses_amu=masses,
        max_steps=40,
        force_tol_ev_a=TARGET_MIN_FORCE_EV_A,
        label="irc_plus_end",
        log_prefix=log_prefix,
        init_dm=irc_plus["endpoint_dm"],
        init_h_mw=irc_plus["endpoint_h_mw"],
    )
    ep_plus_c = np.array(ep_plus_stat["coords_ang"], dtype=float)
    ep_plus_conn = _connectivity_report(symbols, ep_plus_c)
    ep_plus_sp78 = _eval_sp_energy(symbols, ep_plus_c, charge, spin, basis=SP_BASIS, eps=EPS_298, grid_level=SP_GRID)
    ep_plus_sp61 = _eval_sp_energy(symbols, ep_plus_c, charge, spin, basis=SP_BASIS, eps=EPS_353_REF, grid_level=SP_GRID)
    ep_plus_nat = _compute_native_thermo_check(ep_plus_stat, symbols, ep_plus_c, rot_sym=1, T_K=298.15)

    result["endpoint_plus_raw"] = {
        "stationary": _strip_arrays(ep_plus_stat),
        "connectivity": ep_plus_conn,
        "sp_eps78p4": ep_plus_sp78,
        "sp_eps60p9": ep_plus_sp61,
        "native_thermo_298K": ep_plus_nat,
    }
    _write_json_atomic(ckpt_path, result)

    print(f"[{log_prefix}] Optimizing IRC(-) endpoint...", flush=True)
    ep_minus_stat = _optimize_minimum(
        symbols,
        irc_minus["endpoint_coords_ang"],
        charge=charge,
        spin=spin,
        masses_amu=masses,
        max_steps=40,
        force_tol_ev_a=TARGET_MIN_FORCE_EV_A,
        label="irc_minus_end",
        log_prefix=log_prefix,
        init_dm=irc_minus["endpoint_dm"],
        init_h_mw=irc_minus["endpoint_h_mw"],
    )
    ep_minus_c = np.array(ep_minus_stat["coords_ang"], dtype=float)
    ep_minus_conn = _connectivity_report(symbols, ep_minus_c)
    ep_minus_sp78 = _eval_sp_energy(symbols, ep_minus_c, charge, spin, basis=SP_BASIS, eps=EPS_298, grid_level=SP_GRID)
    ep_minus_sp61 = _eval_sp_energy(symbols, ep_minus_c, charge, spin, basis=SP_BASIS, eps=EPS_353_REF, grid_level=SP_GRID)
    ep_minus_nat = _compute_native_thermo_check(ep_minus_stat, symbols, ep_minus_c, rot_sym=1, T_K=298.15)

    result["endpoint_minus_raw"] = {
        "stationary": _strip_arrays(ep_minus_stat),
        "connectivity": ep_minus_conn,
        "sp_eps78p4": ep_minus_sp78,
        "sp_eps60p9": ep_minus_sp61,
        "native_thermo_298K": ep_minus_nat,
    }
    _write_json_atomic(ckpt_path, result)

    # Identify which endpoint is RC vs PC using expected fragment signatures
    rc_label, pc_label, rc_matches_eq, pc_matches_eq, orientation_note = _assign_rc_pc(
        task_spec["ts_id"], ep_plus_conn, ep_minus_conn
    )
    if rc_label == "plus":
        rc_stat, rc_conn, rc_sp78, rc_sp61, rc_nat = (
            ep_plus_stat, ep_plus_conn, ep_plus_sp78, ep_plus_sp61, ep_plus_nat
        )
        pc_stat, pc_conn, pc_sp78, pc_sp61, pc_nat = (
            ep_minus_stat, ep_minus_conn, ep_minus_sp78, ep_minus_sp61, ep_minus_nat
        )
    else:
        rc_stat, rc_conn, rc_sp78, rc_sp61, rc_nat = (
            ep_minus_stat, ep_minus_conn, ep_minus_sp78, ep_minus_sp61, ep_minus_nat
        )
        pc_stat, pc_conn, pc_sp78, pc_sp61, pc_nat = (
            ep_plus_stat, ep_plus_conn, ep_plus_sp78, ep_plus_sp61, ep_plus_nat
        )

    result["rc_pc_assignment"] = {
        "rc_branch": rc_label,
        "pc_branch": pc_label,
        "rc_fragment_summary": rc_conn["fragment_summary"],
        "pc_fragment_summary": pc_conn["fragment_summary"],
        "rc_matches_nominal_equation": rc_matches_eq,
        "pc_matches_nominal_equation": pc_matches_eq,
        "distinct_basins": (rc_conn["fragment_summary"] != pc_conn["fragment_summary"])
        or (abs(rc_stat["energy_ha"] - pc_stat["energy_ha"]) * HA_TO_KCAL_MOL > 0.2),
        "note": orientation_note,
    }
    result["xyz_rc"] = _make_xyz_block(
        symbols,
        np.array(rc_stat["coords_ang"], dtype=float),
        f"{ts_id} RC ({rc_conn['fragment_summary']}) E={rc_stat['energy_ha']:.8f}",
    )
    result["xyz_pc"] = _make_xyz_block(
        symbols,
        np.array(pc_stat["coords_ang"], dtype=float),
        f"{ts_id} PC ({pc_conn['fragment_summary']}) E={pc_stat['energy_ha']:.8f}",
    )

    # 4. Optimize matching separated monomers
    monomers: Dict[str, Dict[str, Any]] = {}
    for mspec in task_spec["monomers"]:
        m_name = mspec["name"]
        m_syms = mspec["symbols"]
        m_masses = get_atomic_masses_amu(m_syms)
        print(f"[{log_prefix}] Evaluating separated monomer {m_name}...", flush=True)
        monomers[m_name] = _evaluate_monomer(
            m_name,
            m_syms,
            np.array(mspec["seed_coords_ang"], dtype=float),
            rot_sym=mspec["rot_sym"],
            masses_amu=m_masses,
            log_prefix=log_prefix,
        )
    result["monomers_matched_svp_tzvp"] = monomers
    _write_json_atomic(ckpt_path, result)

    # 5. Honesty gate on irc_verified
    rc_ok = (rc_stat["n_imag"] == 0) and (rc_stat["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A)
    pc_ok = (pc_stat["n_imag"] == 0) and (pc_stat["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A)
    closure_ok = result["irc_closure_err_kcal_mol"] <= IRC_CLOSURE_MAX_KCAL
    downhill_ok = bool(irc_plus["probe_downhill"] and irc_minus["probe_downhill"])
    distinct_ok = bool(result["rc_pc_assignment"]["distinct_basins"])
    eq_ok = bool(rc_matches_eq and pc_matches_eq)

    result["irc_checks"] = {
        "ts_verified": ts_verified,
        "rc_n_imag_0_and_converged": rc_ok,
        "pc_n_imag_0_and_converged": pc_ok,
        "closure_le_0p001_kcal_mol": closure_ok,
        "both_branches_probe_downhill": downhill_ok,
        "distinct_rc_pc_basins": distinct_ok,
        "matches_nominal_equation": eq_ok,
        "strict_irc_verified_all_gates": bool(
            ts_verified and rc_ok and pc_ok and closure_ok and downhill_ok and distinct_ok and eq_ok
        ),
        "basin_to_basin_irc_verified": bool(
            ts_verified and rc_ok and pc_ok and closure_ok and downhill_ok and distinct_ok
        ),
    }
    # Strict honesty: irc_verified=True ONLY if all gates incl. equation connectivity match!
    result["irc_verified"] = result["irc_checks"]["strict_irc_verified_all_gates"]

    # 6. Full thermodynamics, BSSE check, dielectric shift, Eyring + Wigner + Eckart clocks
    zpe_ts_ha = _rrho_thermo_1atm(
        symbols, ts_coords, ts_stat["energy_ha"], ts_stat["freqs_cm1"], 298.15, 1, is_ts=True
    )["ZPE_ha"]
    zpe_rc_ha = _rrho_thermo_1atm(
        symbols, np.array(rc_stat["coords_ang"]), rc_stat["energy_ha"], rc_stat["freqs_cm1"], 298.15, 1
    )["ZPE_ha"]
    zpe_pc_ha = _rrho_thermo_1atm(
        symbols, np.array(pc_stat["coords_ang"]), pc_stat["energy_ha"], pc_stat["freqs_cm1"], 298.15, 1
    )["ZPE_ha"]

    # Unimolecular complex electronic + ZPE barriers (TZVP eps=78.4)
    v1_el_svp = (ts_stat["energy_ha"] - rc_stat["energy_ha"]) * HA_TO_KCAL_MOL
    v2_el_svp = (ts_stat["energy_ha"] - pc_stat["energy_ha"]) * HA_TO_KCAL_MOL
    v1_el_tzvp_78 = (ts_sp_78["energy_ha"] - rc_sp78["energy_ha"]) * HA_TO_KCAL_MOL
    v2_el_tzvp_78 = (ts_sp_78["energy_ha"] - pc_sp78["energy_ha"]) * HA_TO_KCAL_MOL
    v1_el_tzvp_61 = (ts_sp_61["energy_ha"] - rc_sp61["energy_ha"]) * HA_TO_KCAL_MOL
    v2_el_tzvp_61 = (ts_sp_61["energy_ha"] - pc_sp61["energy_ha"]) * HA_TO_KCAL_MOL
    v1_zpe_tzvp_78 = v1_el_tzvp_78 + (zpe_ts_ha - zpe_rc_ha) * HA_TO_KCAL_MOL
    v2_zpe_tzvp_78 = v2_el_tzvp_78 + (zpe_ts_ha - zpe_pc_ha) * HA_TO_KCAL_MOL
    v1_zpe_tzvp_61 = v1_el_tzvp_61 + (zpe_ts_ha - zpe_rc_ha) * HA_TO_KCAL_MOL
    v2_zpe_tzvp_61 = v2_el_tzvp_61 + (zpe_ts_ha - zpe_pc_ha) * HA_TO_KCAL_MOL

    # Separated monomer electronic barriers
    r_stoich = task_spec["reactant_stoich"]
    p_stoich = task_spec["product_stoich"]
    e_r_svp = sum(c * monomers[m]["stationary"]["energy_ha"] for m, c in r_stoich.items())
    e_p_svp = sum(c * monomers[m]["stationary"]["energy_ha"] for m, c in p_stoich.items())
    e_r_tz78 = sum(c * monomers[m]["sp_eps78p4"]["energy_ha"] for m, c in r_stoich.items())
    e_p_tz78 = sum(c * monomers[m]["sp_eps78p4"]["energy_ha"] for m, c in p_stoich.items())
    e_r_tz61 = sum(c * monomers[m]["sp_eps60p9"]["energy_ha"] for m, c in r_stoich.items())
    e_p_tz61 = sum(c * monomers[m]["sp_eps60p9"]["energy_ha"] for m, c in p_stoich.items())

    dE_sep_svp = (ts_stat["energy_ha"] - e_r_svp) * HA_TO_KCAL_MOL
    dE_sep_tz78 = (ts_sp_78["energy_ha"] - e_r_tz78) * HA_TO_KCAL_MOL
    dE_sep_tz61 = (ts_sp_61["energy_ha"] - e_r_tz61) * HA_TO_KCAL_MOL
    dE_rxn_sep_tz78 = (e_p_tz78 - e_r_tz78) * HA_TO_KCAL_MOL
    dE_rxn_sep_tz61 = (e_p_tz61 - e_r_tz61) * HA_TO_KCAL_MOL
    bsse_jump_sep = dE_sep_tz78 - dE_sep_svp
    bsse_jump_rc = v1_el_tzvp_78 - v1_el_svp

    kinetics_out: Dict[str, Any] = {
        "barrier_diagnostics_kcal_mol": {
            "complex_dE_el_fwd_svp_eps78p4": round(v1_el_svp, 4),
            "complex_dE_el_rev_svp_eps78p4": round(v2_el_svp, 4),
            "complex_dE_el_fwd_tzvp_eps78p4": round(v1_el_tzvp_78, 4),
            "complex_dE_el_rev_tzvp_eps78p4": round(v2_el_tzvp_78, 4),
            "complex_dE_el_fwd_tzvp_eps60p9": round(v1_el_tzvp_61, 4),
            "complex_dE_el_rev_tzvp_eps60p9": round(v2_el_tzvp_61, 4),
            "complex_dE0_zpe_fwd_tzvp_eps78p4": round(v1_zpe_tzvp_78, 4),
            "complex_dE0_zpe_rev_tzvp_eps78p4": round(v2_zpe_tzvp_78, 4),
            "complex_dE0_zpe_fwd_tzvp_eps60p9": round(v1_zpe_tzvp_61, 4),
            "complex_dE0_zpe_rev_tzvp_eps60p9": round(v2_zpe_tzvp_61, 4),
            "sep_dE_el_fwd_svp_eps78p4": round(dE_sep_svp, 4),
            "sep_dE_el_fwd_tzvp_eps78p4": round(dE_sep_tz78, 4),
            "sep_dE_el_fwd_tzvp_eps60p9": round(dE_sep_tz61, 4),
            "sep_dE_el_rxn_tzvp_eps78p4": round(dE_rxn_sep_tz78, 4),
            "sep_dE_el_rxn_tzvp_eps60p9": round(dE_rxn_sep_tz61, 4),
            "dielectric_shift_eps60p9_minus_eps78p4_sep_kcal_mol": round(dE_sep_tz61 - dE_sep_tz78, 4),
            "dielectric_shift_eps60p9_minus_eps78p4_complex_kcal_mol": round(v1_el_tzvp_61 - v1_el_tzvp_78, 4),
            "bsse_jump_tzvp_minus_svp_sep_kcal_mol": round(bsse_jump_sep, 4),
            "bsse_jump_tzvp_minus_svp_complex_kcal_mol": round(bsse_jump_rc, 4),
            "rc_binding_dE_el_tzvp_eps78p4_kcal_mol": round((rc_sp78["energy_ha"] - e_r_tz78) * HA_TO_KCAL_MOL, 4),
            "pc_binding_dE_el_tzvp_eps78p4_kcal_mol": round((pc_sp78["energy_ha"] - e_p_tz78) * HA_TO_KCAL_MOL, 4),
        },
        "temperatures": {},
    }

    nu_star = float(ts_stat["imag_freq_cm1"] or 0.0)
    n_h2o_react = int(task_spec.get("n_water_reactants", 0))
    molecularity = int(sum(r_stoich.values()))
    n_nonwater = molecularity - n_h2o_react

    for T_K, eps_phys_run in ((298.15, EPS_298), (353.15, EPS_353_REF)):
        for eps_label, eps_val, ts_e, rc_e, pc_e, er_e, ep_e, v1_z, v2_z in (
            (
                f"{T_K:.2f}K_eps78p4",
                EPS_298,
                ts_sp_78["energy_ha"],
                rc_sp78["energy_ha"],
                pc_sp78["energy_ha"],
                e_r_tz78,
                e_p_tz78,
                v1_zpe_tzvp_78,
                v2_zpe_tzvp_78,
            ),
            *(
                [
                    (
                        f"{T_K:.2f}K_eps60p9_phys",
                        EPS_353_REF,
                        ts_sp_61["energy_ha"],
                        rc_sp61["energy_ha"],
                        pc_sp61["energy_ha"],
                        e_r_tz61,
                        e_p_tz61,
                        v1_zpe_tzvp_61,
                        v2_zpe_tzvp_61,
                    )
                ]
                if T_K > 300.0
                else []
            ),
        ):
            g_ts_1M, _ = _composite_G_1M(ts_stat, ts_e, T_K, rot_sym=1, use_qrrho=False)
            g_rc_1M, _ = _composite_G_1M(rc_stat, rc_e, T_K, rot_sym=1, use_qrrho=False)
            g_pc_1M, _ = _composite_G_1M(pc_stat, pc_e, T_K, rot_sym=1, use_qrrho=False)
            g_ts_q, _ = _composite_G_1M(ts_stat, ts_e, T_K, rot_sym=1, use_qrrho=True)
            g_rc_q, _ = _composite_G_1M(rc_stat, rc_e, T_K, rot_sym=1, use_qrrho=True)
            g_pc_q, _ = _composite_G_1M(pc_stat, pc_e, T_K, rot_sym=1, use_qrrho=True)

            # Separated monomers at 1 M
            sp_key = "sp_eps78p4" if abs(eps_val - EPS_298) < 0.1 else "sp_eps60p9"
            g_r_1M = sum(
                c * _composite_G_1M(monomers[m]["stationary"], monomers[m][sp_key]["energy_ha"], T_K, monomers[m]["rot_sym"])[0]
                for m, c in r_stoich.items()
            )
            g_p_1M = sum(
                c * _composite_G_1M(monomers[m]["stationary"], monomers[m][sp_key]["energy_ha"], T_K, monomers[m]["rot_sym"])[0]
                for m, c in p_stoich.items()
            )

            dG_c_fwd = (g_ts_1M - g_rc_1M) * HA_TO_KCAL_MOL
            dG_c_rev = (g_ts_1M - g_pc_1M) * HA_TO_KCAL_MOL
            dG_c_rxn = (g_pc_1M - g_rc_1M) * HA_TO_KCAL_MOL
            dG_c_fwd_q = (g_ts_q - g_rc_q) * HA_TO_KCAL_MOL
            dG_sep_1M = (g_ts_1M - g_r_1M) * HA_TO_KCAL_MOL
            dG_sep_rxn_1M = (g_p_1M - g_r_1M) * HA_TO_KCAL_MOL

            kw = _kappa_wigner(nu_star, T_K)
            ke = _kappa_eckart(nu_star, v1_z, v2_z, T_K)
            if ke is not None:
                tun_method, kappa_prim, eck_break, tun_note = choose_primary_tunneling(
                    nu_star, kw, ke
                )
            else:
                tun_method, kappa_prim, eck_break, tun_note = (
                    "Wigner_conservative",
                    kw,
                    True,
                    "Eckart skipped because ZPE-corrected forward or reverse barrier <= 0.",
                )

            # Unimolecular complex clocks
            k_c_tst = _eyring_rate(dG_c_fwd, T_K, kappa=1.0)
            k_c_wig = _eyring_rate(dG_c_fwd, T_K, kappa=kw)
            k_c_prim = _eyring_rate(dG_c_fwd, T_K, kappa=kappa_prim)
            tau_c_prim = (1.0 / k_c_prim) if k_c_prim > 0 else float("inf")

            # Separated 1 M standard state clocks (capped by Smoluchowski for bimol/termol)
            k_1M_tst = diffusion_capped_rate(_eyring_rate(dG_sep_1M, T_K, 1.0), T_K, molecularity)
            k_1M_wig = diffusion_capped_rate(_eyring_rate(dG_sep_1M, T_K, kw), T_K, molecularity)
            k_1M_prim = diffusion_capped_rate(_eyring_rate(dG_sep_1M, T_K, kappa_prim), T_K, molecularity)
            tau_1M_prim = (1.0 / k_1M_prim) if k_1M_prim > 0 else float("inf")

            # Ambient clocks
            conc_shift_55p5 = (
                -n_h2o_react * R_KCAL_MOL_K * T_K * math.log(55.5) if n_h2o_react > 0 else 0.0
            )
            dG_55p5_1Msub = dG_sep_1M + conc_shift_55p5
            k_55p5_tst = _eyring_rate(dG_55p5_1Msub, T_K, 1.0)
            k_55p5_prim = _eyring_rate(dG_55p5_1Msub, T_K, kappa_prim)
            tau_55p5_prim = (1.0 / k_55p5_prim) if k_55p5_prim > 0 else float("inf")

            # If bimolecular non-water reactants (e.g. CH2O + HCN at 0.1 M each):
            ambient_0p1M: Dict[str, Any] = {}
            if n_nonwater == 2 and n_h2o_react == 0:
                k_eff_0p1 = k_1M_prim * 0.1  # pseudo-first-order s^-1 at 0.1 M co-reactant
                tau_0p1 = (1.0 / k_eff_0p1) if k_eff_0p1 > 0 else float("inf")
                ambient_0p1M = {
                    "c_feed_M": 0.1,
                    "k_pseudo_1st_order_s_inv": k_eff_0p1,
                    "tau_clock_s": tau_0p1,
                    "tau_clock_human": _human_time(tau_0p1),
                    "t_half_pseudo_s": math.log(2.0) * tau_0p1 if math.isfinite(tau_0p1) else float("inf"),
                    "t_half_pseudo_human": _human_time(math.log(2.0) * tau_0p1) if math.isfinite(tau_0p1) else "inf",
                }

            entry: Dict[str, Any] = {
                "T_K": T_K,
                "eps_used": eps_val,
                "eps_physical_ref": round(water_dielectric_ref(T_K), 2),
                "pKw_T": round(water_pkw(T_K), 2),
                "std_state_shift_1atm_to_1M_kcal_mol": round(_std_state_shift_kcal(T_K), 4),
                "nu_imag_cm1": round(nu_star, 2),
                "kappa_wigner": round(kw, 4),
                "kappa_eckart": round(ke, 4) if ke is not None else None,
                "primary_tunneling_method": tun_method,
                "kappa_primary": round(kappa_prim, 4),
                "eckart_breakdown": bool(eck_break),
                "tunneling_note": tun_note,
                "complex_unimol_dG_dag_fwd_rrho_kcal_mol": round(dG_c_fwd, 4),
                "complex_unimol_dG_dag_fwd_qrrho_kcal_mol": round(dG_c_fwd_q, 4),
                "complex_unimol_dG_dag_rev_rrho_kcal_mol": round(dG_c_rev, 4),
                "complex_dG_rxn_rrho_kcal_mol": round(dG_c_rxn, 4),
                "k_complex_unimol_TST_s_inv": k_c_tst,
                "k_complex_unimol_Wigner_s_inv": k_c_wig,
                "k_complex_unimol_primary_s_inv": k_c_prim,
                "tau_complex_unimol_primary_s": tau_c_prim,
                "tau_complex_unimol_primary_human": _human_time(tau_c_prim),
                "t_half_complex_unimol_primary_human": _human_time(math.log(2.0) * tau_c_prim) if math.isfinite(tau_c_prim) else "inf",
                "sep_dG_dag_1M_rrho_kcal_mol": round(dG_sep_1M, 4),
                "sep_dG_rxn_1M_rrho_kcal_mol": round(dG_sep_rxn_1M, 4),
                "k_sep_1M_TST_diffcap": k_1M_tst,
                "k_sep_1M_Wigner_diffcap": k_1M_wig,
                "k_sep_1M_primary_diffcap": k_1M_prim,
                "tau_sep_1M_primary_human": _human_time(tau_1M_prim),
            }
            if n_h2o_react > 0:
                entry["conc_shift_water_55p5M_kcal_mol"] = round(conc_shift_55p5, 4)
                entry["sep_dG_dag_55p5M_rrho_kcal_mol"] = round(dG_55p5_1Msub, 4)
                entry["k_sep_55p5M_TST_s_inv"] = k_55p5_tst
                entry["k_sep_55p5M_primary_s_inv"] = k_55p5_prim
                entry["t_half_sep_55p5M_primary_s"] = (
                    math.log(2.0) * tau_55p5_prim if math.isfinite(tau_55p5_prim) else float("inf")
                )
                entry["t_half_sep_55p5M_primary_human"] = (
                    _human_time(math.log(2.0) * tau_55p5_prim) if math.isfinite(tau_55p5_prim) else "inf"
                )
            if ambient_0p1M:
                entry["ambient_0p1M"] = ambient_0p1M
            kinetics_out["temperatures"][eps_label] = entry

    result["kinetics"] = kinetics_out
    result["declared_assumptions"] = list(task_spec.get("extra_assumptions", [])) + [
        f"Liquid water pKw(T): {water_pkw(298.15):.2f} at 298.15 K, {water_pkw(353.15):.2f} at 353.15 K (Marshall & Franck 1981 via quantum_core.water_pkw).",
        f"Opt/Hess/IRC used fixed IEF-PCM eps={EPS_298}; def2-TZVP single-points evaluated at BOTH eps={EPS_298} and physical 353.15 K eps={EPS_353_REF} (exact shift disclosed).",
        "Rotational symmetry numbers enforced explicitly: H2O=2, CH2O=2, HCN=1, HN=CHOH=1, HOCH2CN=1, complexes/TS=1.",
        "Standard-state 1 atm -> 1 M conversion (+RT ln(V_m) = +1.8944 kcal/mol at 298.15 K, +2.3629 kcal/mol at 353.15 K per mole) applied cleanly; pure liquid water solvent at 55.5 M where H2O is a reactant.",
        f"BSSE disclosure: def2-SVP -> def2-TZVP separated barrier jump = {bsse_jump_sep:+.2f} kcal/mol (complex-referenced jump = {bsse_jump_rc:+.2f} kcal/mol); all headline barriers use def2-TZVP SP energies.",
        "Zero fitted rate constants, zero empirical force fields, zero biology lookup tables; symmetry=False throughout.",
    ]
    result["elapsed_wall_s"] = round(time.perf_counter() - t_start, 2)
    result["finished_utc"] = _utc_now()
    result["status"] = (
        "IRC_VERIFIED_COMPLETE"
        if result["irc_verified"]
        else (
            "BASIN_TO_BASIN_IRC_COMPLETE_CHECK_EQUATION"
            if result["irc_checks"]["basin_to_basin_irc_verified"]
            else "COMPLETED_WITH_UNVERIFIED_FLAGS"
        )
    )
    _write_json_atomic(ckpt_path, result)
    print(
        f"[{log_prefix}] DONE in {result['elapsed_wall_s']:.1f}s | status={result['status']} | "
        f"RC={rc_conn['fragment_summary']} | PC={pc_conn['fragment_summary']} | "
        f"closure={result['irc_closure_err_kcal_mol']:.6f} kcal",
        flush=True,
    )
    return result


def _assign_rc_pc(
    ts_id: str, plus_conn: Dict[str, Any], minus_conn: Dict[str, Any]
) -> Tuple[str, str, bool, bool, str]:
    pf = plus_conn["fragment_summary"]
    mf = minus_conn["fragment_summary"]
    if ts_id == "TS_R11_strecker_uncat":
        rc_targets = {"CH2O + HCN", "HCN + CH2O"}
        pc_targets = {"HOCH2CN"}
        if pf in rc_targets or mf in pc_targets:
            return (
                "plus",
                "minus",
                pf in rc_targets,
                mf in pc_targets,
                f"plus={pf}, minus={mf} (nominal: CH2O + HCN -> HOCH2CN)",
            )
        if mf in rc_targets or pf in pc_targets:
            return (
                "minus",
                "plus",
                mf in rc_targets,
                pf in pc_targets,
                f"minus={mf}, plus={pf} (nominal: CH2O + HCN -> HOCH2CN)",
            )
        return (
            "plus",
            "minus",
            False,
            False,
            f"Neither endpoint matches neutral CH2O+HCN or HOCH2CN directly: plus={pf}, minus={mf}",
        )
    if ts_id == "TS_R08_w1":
        rc_targets = {"HCN + H2O + H2O", "H2O + HCN + H2O", "H2O + H2O + HCN"}
        pc_targets = {"HN=CHOH + H2O", "H2O + HN=CHOH"}
        if pf in rc_targets or mf in pc_targets:
            return (
                "plus",
                "minus",
                pf in rc_targets,
                mf in pc_targets,
                f"plus={pf}, minus={mf} (nominal: HCN + 2 H2O -> HN=CHOH + H2O)",
            )
        if mf in rc_targets or pf in pc_targets:
            return (
                "minus",
                "plus",
                mf in rc_targets,
                pf in pc_targets,
                f"minus={mf}, plus={pf} (nominal: HCN + 2 H2O -> HN=CHOH + H2O)",
            )
        return (
            "plus",
            "minus",
            False,
            False,
            f"Neither endpoint matches nominal HCN+2H2O or HN=CHOH+H2O directly: plus={pf}, minus={mf}",
        )
    return "plus", "minus", False, False, f"Default assignment: plus={pf}, minus={mf}"


def _build_task_specs() -> List[Dict[str, Any]]:
    s_r11 = json.loads(SEED_R11_PATH.read_text(encoding="utf-8"))
    s_r08 = json.loads(SEED_R08_PATH.read_text(encoding="utf-8"))

    # Standard monomer guesses for TS_R11 (freshly optimized & Hessian-verified in worker)
    ch2o_seed = [
        [0.0000, 0.0000, -0.5260],
        [0.0000, 0.0000, 0.6780],
        [0.0000, 0.9420, -1.1160],
        [0.0000, -0.9420, -1.1160],
    ]
    hoch2cn_seed = [
        [-0.5000, 0.4500, 0.0000],   # C (CH2)
        [-1.3400, -0.6600, 0.0000],  # O
        [-0.7800, 1.0700, 0.8900],   # H
        [-0.7800, 1.0700, -0.8900],  # H
        [0.9200, 0.1400, 0.0000],    # C (CN)
        [2.0500, -0.0900, 0.0000],   # N
        [-2.2500, -0.3500, 0.0000],  # H (OH)
    ]

    hcn_seed = s_r08["monomers_matched_svp_tzvp"]["HCN"]["stationary"]["coords_ang"]
    h2o_seed = s_r08["monomers_matched_svp_tzvp"]["H2O"]["stationary"]["coords_ang"]
    hnchoh_seed = s_r08["monomers_matched_svp_tzvp"]["HN=CHOH"]["stationary"]["coords_ang"]

    r11_ckpt = CKPT_DIR / "exp22_s1_TS_R11_strecker_uncat.json"
    r11_seed_coords = s_r11["ts_partial"]["coords_ang"]
    r11_seed_src = str(SEED_R11_PATH.relative_to(REPO_ROOT))
    if r11_ckpt.exists():
        cand = json.loads(r11_ckpt.read_text(encoding="utf-8"))
        if cand.get("ts_verified") and "coords_ang" in cand.get("ts", {}):
            r11_seed_coords = cand["ts"]["coords_ang"]
            r11_seed_src = str(r11_ckpt.relative_to(REPO_ROOT)) + " (polished from s2_ts_TS_R11_strecker_uncat.json)"

    spec_r11 = {
        "ts_id": "TS_R11_strecker_uncat",
        "equation": "CH2O + HCN -> HOCH2CN",
        "category": "baseline_uncatalyzed_Strecker",
        "seed_source": r11_seed_src,
        "symbols": s_r11["ts_partial"]["symbols"],
        "charge": 0,
        "spin": 0,
        "seed_coords_ang": r11_seed_coords,
        "r_spins": [0, 0],
        "p_spins": [0],
        "n_water_reactants": 0,
        "reactant_stoich": {"CH2O": 1, "HCN": 1},
        "product_stoich": {"HOCH2CN": 1},
        "ts_max_steps": 12,
        "irc_max_steps": 18,
        "irc_ds_init": 0.18,
        "irc_ds_max": 0.38,
        "monomers": [
            {
                "name": "CH2O",
                "symbols": ["C", "O", "H", "H"],
                "seed_coords_ang": ch2o_seed,
                "rot_sym": 2,
            },
            {
                "name": "HCN",
                "symbols": ["H", "C", "N"],
                "seed_coords_ang": hcn_seed,
                "rot_sym": 1,
            },
            {
                "name": "HOCH2CN",
                "symbols": ["C", "O", "H", "H", "C", "N", "H"],
                "seed_coords_ang": hoch2cn_seed,
                "rot_sym": 1,
            },
        ],
        "extra_assumptions": [
            "TS_R11_strecker_uncat seeded from s2_ts_TS_R11_strecker_uncat.json ts_partial (charge-separated [CH2OH]+...[CN]- dipole ~12.2 D); endpoints classified strictly by covalent bond-graph connectivity.",
        ],
    }

    spec_r08 = {
        "ts_id": "TS_R08_w1",
        "equation": "HCN + 2 H2O -> HN=CHOH + H2O",
        "category": "parasitic_HCN_hydrolysis_drain",
        "seed_source": str(SEED_R08_PATH.relative_to(REPO_ROOT)) + " (read-only)",
        "symbols": s_r08["ts"]["symbols"],
        "charge": 0,
        "spin": 0,
        "seed_coords_ang": s_r08["ts"]["coords_ang"],
        "r_spins": [0, 0, 0],
        "p_spins": [0, 0],
        "n_water_reactants": 2,
        "reactant_stoich": {"HCN": 1, "H2O": 2},
        "product_stoich": {"HN=CHOH": 1, "H2O": 1},
        "ts_max_steps": 10,
        "irc_max_steps": 18,
        "irc_ds_init": 0.18,
        "irc_ds_max": 0.38,
        "monomers": [
            {
                "name": "HCN",
                "symbols": ["H", "C", "N"],
                "seed_coords_ang": hcn_seed,
                "rot_sym": 1,
            },
            {
                "name": "H2O",
                "symbols": ["O", "H", "H"],
                "seed_coords_ang": h2o_seed,
                "rot_sym": 2,
            },
            {
                "name": "HN=CHOH",
                "symbols": ["C", "H", "N", "H", "O", "H"],
                "seed_coords_ang": hnchoh_seed,
                "rot_sym": 1,
            },
        ],
        "extra_assumptions": [
            "TS_R08_w1 has 9 atoms (HCN + 2 H2O, 34 electrons); seeded read-only from sprint3_ts_r08w1.json.",
            "Explicit SVP -> TZVP BSSE jump logged from sprint3_ts_r08w1.json BUG-S3-02 (~+14.54 kcal/mol for separated HCN + 2 H2O barrier: 17.24 -> 31.77 kcal/mol); TZVP single-points used for all headline barriers.",
        ],
    }
    return [spec_r11, spec_r08]


def _build_expert_board(summary: Dict[str, Any]) -> Dict[str, Any]:
    r11 = summary["results"]["TS_R11_strecker_uncat"]
    r08 = summary["results"]["TS_R08_w1"]
    n_strict = sum(1 for x in (r11, r08) if x["irc_verified"])
    n_b2b = sum(1 for x in (r11, r08) if x["irc_checks"]["basin_to_basin_irc_verified"])

    def _brief(r: Dict[str, Any]) -> Dict[str, Any]:
        k298 = r["kinetics"]["temperatures"]["298.15K_eps78p4"]
        k353_78 = r["kinetics"]["temperatures"]["353.15K_eps78p4"]
        k353_61 = r["kinetics"]["temperatures"]["353.15K_eps60p9_phys"]
        bd = r["kinetics"]["barrier_diagnostics_kcal_mol"]
        out: Dict[str, Any] = {
            "id": r["id"],
            "equation": r["equation"],
            "status": r["status"],
            "ts_verified": r["ts_verified"],
            "irc_verified": r["irc_verified"],
            "basin_to_basin_irc_verified": r["irc_checks"]["basin_to_basin_irc_verified"],
            "nu_imag_cm1": r["ts"]["imag_freq_cm1"],
            "ts_max_force_eV_A": r["ts"]["max_force_eV_A"],
            "irc_closure_err_kcal_mol": r["irc_closure_err_kcal_mol"],
            "rc_fragments": r["rc_pc_assignment"]["rc_fragment_summary"],
            "pc_fragments": r["rc_pc_assignment"]["pc_fragment_summary"],
            "bsse_jump_sep_kcal_mol": bd["bsse_jump_tzvp_minus_svp_sep_kcal_mol"],
            "bsse_jump_complex_kcal_mol": bd["bsse_jump_tzvp_minus_svp_complex_kcal_mol"],
            "dielectric_shift_eps60p9_minus_eps78p4_sep_kcal_mol": bd["dielectric_shift_eps60p9_minus_eps78p4_sep_kcal_mol"],
            "dielectric_shift_eps60p9_minus_eps78p4_complex_kcal_mol": bd["dielectric_shift_eps60p9_minus_eps78p4_complex_kcal_mol"],
            "298K_eps78p4": {
                "dG_dag_complex_unimol_kcal_mol": k298["complex_unimol_dG_dag_fwd_rrho_kcal_mol"],
                "dG_dag_sep_1M_kcal_mol": k298["sep_dG_dag_1M_rrho_kcal_mol"],
                "kappa_wigner": k298["kappa_wigner"],
                "kappa_eckart": k298["kappa_eckart"],
                "kappa_primary": k298["kappa_primary"],
                "primary_tunneling_method": k298["primary_tunneling_method"],
                "tau_complex_unimol_human": k298["tau_complex_unimol_primary_human"],
                "t_half_55p5M_human": k298.get("t_half_sep_55p5M_primary_human"),
                "tau_0p1M_human": k298.get("ambient_0p1M", {}).get("tau_clock_human"),
            },
            "353K_eps78p4": {
                "dG_dag_complex_unimol_kcal_mol": k353_78["complex_unimol_dG_dag_fwd_rrho_kcal_mol"],
                "dG_dag_sep_1M_kcal_mol": k353_78["sep_dG_dag_1M_rrho_kcal_mol"],
                "tau_complex_unimol_human": k353_78["tau_complex_unimol_primary_human"],
                "t_half_55p5M_human": k353_78.get("t_half_sep_55p5M_primary_human"),
                "tau_0p1M_human": k353_78.get("ambient_0p1M", {}).get("tau_clock_human"),
            },
            "353K_eps60p9_phys": {
                "dG_dag_complex_unimol_kcal_mol": k353_61["complex_unimol_dG_dag_fwd_rrho_kcal_mol"],
                "dG_dag_sep_1M_kcal_mol": k353_61["sep_dG_dag_1M_rrho_kcal_mol"],
                "tau_complex_unimol_human": k353_61["tau_complex_unimol_primary_human"],
                "t_half_55p5M_human": k353_61.get("t_half_sep_55p5M_primary_human"),
                "tau_0p1M_human": k353_61.get("ambient_0p1M", {}).get("tau_clock_human"),
            },
        }
        return out

    return {
        "schema_version": "1.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 4,
        "exp22_sprint": 1,
        "rung": 4,
        "expert_id": "water_kinetics_physicist",
        "role": "[SME-2] Aqueous Solvation & Tunneling Kinetics Physicist",
        "timestamp_utc": _utc_now(),
        "status": "COMPLETE" if n_strict == 2 else ("PARTIAL_STRICT_VERIFIED" if n_strict == 1 else "NEEDS_REVIEW"),
        "verdict": {
            "strict_irc_verified_count": f"{n_strict}/2",
            "basin_to_basin_irc_verified_count": f"{n_b2b}/2",
            "rung4_irc_gate_progress": f"{n_strict}/8 strict IRC-verified (target >= 8)",
        },
        "ts_summaries": {
            "TS_R11_strecker_uncat": _brief(r11),
            "TS_R08_w1": _brief(r08),
        },
        "key_findings": [
            f"TS_R11_strecker_uncat: {r11['status']} (RC={r11['rc_pc_assignment']['rc_fragment_summary']} -> PC={r11['rc_pc_assignment']['pc_fragment_summary']}, nu*={r11['ts']['imag_freq_cm1']} cm^-1, closure={r11['irc_closure_err_kcal_mol']} kcal/mol).",
            f"TS_R08_w1: {r08['status']} (RC={r08['rc_pc_assignment']['rc_fragment_summary']} -> PC={r08['rc_pc_assignment']['pc_fragment_summary']}, nu*={r08['ts']['imag_freq_cm1']} cm^-1, closure={r08['irc_closure_err_kcal_mol']} kcal/mol).",
            f"TS_R08_w1 SVP->TZVP BSSE jump reproduced explicitly: {r08['kinetics']['barrier_diagnostics_kcal_mol']['bsse_jump_tzvp_minus_svp_sep_kcal_mol']:+.2f} kcal/mol (separated) and {r08['kinetics']['barrier_diagnostics_kcal_mol']['bsse_jump_tzvp_minus_svp_complex_kcal_mol']:+.2f} kcal/mol (complex).",
            f"Physical 353.15 K dielectric shift (eps=60.9 vs 78.4) measured directly at def2-TZVP for both TSs.",
        ],
        "declared_assumptions": r08["declared_assumptions"],
        "artifacts": [
            str(MAIN_OUT_PATH.relative_to(REPO_ROOT)),
            str((CKPT_DIR / "exp22_s1_TS_R11_strecker_uncat.json").relative_to(REPO_ROOT)),
            str((CKPT_DIR / "exp22_s1_TS_R08_w1.json").relative_to(REPO_ROOT)),
            str(Path(__file__).resolve().relative_to(REPO_ROOT)),
        ],
        "elapsed_wall_s": summary["total_wall_s"],
    }


def _stage_ts_hess(task_spec: Dict[str, Any]) -> str:
    """Compute/verify TS geometry, exact analytical Hessian, and cache to npz + checkpoint JSON."""
    _set_single_thread_env()
    import pyscf
    from quantum_core import get_atomic_masses_amu, verify_reaction_spin_balance

    assert pyscf.lib.num_threads() == 1
    ts_id = task_spec["ts_id"]
    ckpt_path = CKPT_DIR / f"exp22_s1_{ts_id}.json"
    npz_path = CKPT_DIR / f"cache_{ts_id}_ts.npz"
    symbols = task_spec["symbols"]
    masses = get_atomic_masses_amu(symbols)
    charge = task_spec["charge"]
    spin = task_spec["spin"]

    prev = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    seed_coords = np.array(task_spec["seed_coords_ang"], dtype=float)
    ts_stat = _polish_ts(
        symbols,
        seed_coords,
        charge=charge,
        spin=spin,
        masses_amu=masses,
        max_steps=task_spec.get("ts_max_steps", 12),
        force_tol_ev_a=TARGET_TS_FORCE_EV_A,
        log_prefix=ts_id,
    )
    ts_coords = np.array(ts_stat["coords_ang"], dtype=float)
    ts_verified = bool(
        ts_stat["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A
        and ts_stat["n_imag"] == 1
        and (ts_stat["imag_freq_cm1"] is not None and ts_stat["imag_freq_cm1"] < TS_IMAG_MAX_CM1)
    )
    # Reuse TZVP SPs if checkpoint already has them at identical geometry
    reuse_sp = False
    if prev:
        try:
            pc = np.array(prev.get("ts", {}).get("coords_ang", []), dtype=float)
            reuse_sp = (
                pc.shape == ts_coords.shape
                and float(np.max(np.abs(pc - ts_coords))) < 1e-4
                and "ts_sp_eps78p4" in prev
                and "ts_sp_eps60p9" in prev
            )
        except Exception:
            reuse_sp = False
    if reuse_sp:
        ts_sp_78 = prev["ts_sp_eps78p4"]
        ts_sp_61 = prev["ts_sp_eps60p9"]
        print(f"[{ts_id}] Reused matching TS TZVP SPs from checkpoint.", flush=True)
    else:
        ts_sp_78 = _eval_sp_energy(symbols, ts_coords, charge, spin, basis=SP_BASIS, eps=EPS_298, grid_level=SP_GRID)
        ts_sp_61 = _eval_sp_energy(symbols, ts_coords, charge, spin, basis=SP_BASIS, eps=EPS_353_REF, grid_level=SP_GRID)

    ts_nat = _compute_native_thermo_check(ts_stat, symbols, ts_coords, rot_sym=1, T_K=298.15)
    ts_conn = _connectivity_report(symbols, ts_coords)
    np.savez(
        npz_path,
        coords_ang=ts_coords,
        energy_ha=np.array([ts_stat["energy_ha"]], dtype=float),
        hess_4d=ts_stat["hess_4d"],
        evecs_vib_mw=ts_stat["evecs_vib_mw"],
        evals_vib=ts_stat["evals_vib"],
        h_mw_raw=ts_stat["h_mw_raw"],
        dm=ts_stat["dm"],
    )
    result = {
        "schema_version": "4.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 4,
        "exp22_sprint": 1,
        "expert_id": "water_kinetics_physicist",
        "id": ts_id,
        "equation": task_spec["equation"],
        "category": task_spec["category"],
        "seed_source": task_spec["seed_source"],
        "pyscf_threads": 1,
        "method": {
            "opt_hess_irc": f"DF-B3LYP/{OPT_BASIS} ({DF_AUX}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={OPT_GRID}, conv_tol={OPT_CONV_TOL})",
            "sp_298K": f"DF-B3LYP/{SP_BASIS} ({DF_AUX}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={SP_GRID}, conv_tol={OPT_CONV_TOL})",
            "sp_353K_phys_eps": f"DF-B3LYP/{SP_BASIS} ({DF_AUX}) + {SOLVENT_MODEL}(eps={EPS_353_REF}, leb={LEBEDEV_ORDER}, grid={SP_GRID}, conv_tol={OPT_CONV_TOL})",
            "symmetry": False,
        },
        "atom_charge_spin_balance": verify_reaction_spin_balance(
            task_spec["r_spins"], spin, task_spec["p_spins"]
        ),
        "updated_utc": _utc_now(),
        "status": "TS_CACHED_READY_FOR_IRC" if ts_verified else "TS_UNVERIFIED",
        "ts_verified": ts_verified,
        "irc_verified": False,
        "ts": _strip_arrays(ts_stat),
        "ts_connectivity": ts_conn,
        "ts_sp_eps78p4": ts_sp_78,
        "ts_sp_eps60p9": ts_sp_61,
        "ts_native_thermo_298K": ts_nat,
        "xyz_ts": _make_xyz_block(
            symbols,
            ts_coords,
            f"{ts_id} TS DF-B3LYP/{OPT_BASIS} nu*={ts_stat['imag_freq_cm1']}cm-1 E={ts_stat['energy_ha']:.8f}",
        ),
    }
    _write_json_atomic(ckpt_path, result)
    return f"{ts_id}: ts_verified={ts_verified}, maxF={ts_stat['max_force_eV_A']}, nu*={ts_stat['imag_freq_cm1']}"


def _stage_one_irc_branch(task_spec: Dict[str, Any], direction: int, max_steps: int) -> str:
    """Run one LQA-IRC branch from cached TS npz and save endpoint coords + Bofill H_mw + dm0."""
    _set_single_thread_env()
    import pyscf
    from quantum_core import get_atomic_masses_amu

    assert pyscf.lib.num_threads() == 1
    ts_id = task_spec["ts_id"]
    branch = "plus" if direction > 0 else "minus"
    ts_npz = np.load(CKPT_DIR / f"cache_{ts_id}_ts.npz")
    symbols = task_spec["symbols"]
    masses = get_atomic_masses_amu(symbols)
    irc_res = _run_irc_branch(
        symbols,
        ts_npz["coords_ang"],
        float(ts_npz["energy_ha"][0]),
        ts_npz["dm"],
        ts_npz["h_mw_raw"],
        ts_npz["evecs_vib_mw"][:, 0],
        float(ts_npz["evals_vib"][0]),
        direction=direction,
        charge=task_spec["charge"],
        spin=task_spec["spin"],
        masses_amu=masses,
        max_steps=max_steps,
        ds_init=task_spec.get("irc_ds_init", 0.18),
        ds_max=task_spec.get("irc_ds_max", 0.38),
        log_prefix=f"{ts_id}:{branch}",
    )
    np.savez(
        CKPT_DIR / f"cache_{ts_id}_irc_{branch}.npz",
        endpoint_coords_ang=irc_res["endpoint_coords_ang"],
        endpoint_dm=irc_res["endpoint_dm"],
        endpoint_h_mw=irc_res["endpoint_h_mw"],
    )
    json_res = {k: v for k, v in irc_res.items() if k not in ("endpoint_dm", "endpoint_h_mw")}
    json_res["endpoint_coords_ang"] = [
        [round(float(x), 6) for x in row] for row in irc_res["endpoint_coords_ang"]
    ]
    _write_json_atomic(CKPT_DIR / f"cache_{ts_id}_irc_{branch}.json", json_res)
    return (
        f"{ts_id}({branch}): n={irc_res['n_frames']}, s={irc_res['total_s_mw']}, "
        f"relTS={irc_res['endpoint_rel_TS_kcal_mol']} kcal, frags={irc_res['endpoint_connectivity']['fragment_summary']}"
    )


def _stage_one_endpoint(task_spec: Dict[str, Any], branch: str) -> str:
    """Optimize + exact analytical Hessian for one IRC endpoint, plus TZVP SPs (eps=78.4 & 60.9)."""
    _set_single_thread_env()
    import pyscf
    from quantum_core import get_atomic_masses_amu

    assert pyscf.lib.num_threads() == 1
    ts_id = task_spec["ts_id"]
    symbols = task_spec["symbols"]
    masses = get_atomic_masses_amu(symbols)
    charge = task_spec["charge"]
    spin = task_spec["spin"]
    irc_npz = np.load(CKPT_DIR / f"cache_{ts_id}_irc_{branch}.npz")
    stat = _optimize_minimum(
        symbols,
        irc_npz["endpoint_coords_ang"],
        charge=charge,
        spin=spin,
        masses_amu=masses,
        max_steps=45,
        force_tol_ev_a=TARGET_MIN_FORCE_EV_A,
        label=f"irc_{branch}_end",
        log_prefix=f"{ts_id}:{branch}",
        init_dm=irc_npz["endpoint_dm"],
        init_h_mw=irc_npz["endpoint_h_mw"],
    )
    coords = np.array(stat["coords_ang"], dtype=float)
    conn = _connectivity_report(symbols, coords)
    sp78 = _eval_sp_energy(symbols, coords, charge, spin, basis=SP_BASIS, eps=EPS_298, grid_level=SP_GRID)
    sp61 = _eval_sp_energy(symbols, coords, charge, spin, basis=SP_BASIS, eps=EPS_353_REF, grid_level=SP_GRID)
    nat = _compute_native_thermo_check(stat, symbols, coords, rot_sym=1, T_K=298.15)
    np.savez(
        CKPT_DIR / f"cache_{ts_id}_ep_{branch}.npz",
        coords_ang=coords,
        hess_4d=stat["hess_4d"],
    )
    out = {
        "stationary": _strip_arrays(stat),
        "connectivity": conn,
        "sp_eps78p4": sp78,
        "sp_eps60p9": sp61,
        "native_thermo_298K": nat,
    }
    _write_json_atomic(CKPT_DIR / f"cache_{ts_id}_ep_{branch}.json", out)
    return (
        f"{ts_id} ep({branch}): E={stat['energy_ha']:.6f}, maxF={stat['max_force_eV_A']}, "
        f"N_imag={stat['n_imag']}, f0={stat['freqs_cm1'][0]}, frags={conn['fragment_summary']}"
    )


def _stage_monomers_for_ts(task_spec: Dict[str, Any]) -> str:
    """Optimize + Hessian + TZVP SP (eps=78.4 & 60.9) for all separated monomers of one TS."""
    _set_single_thread_env()
    import pyscf
    from quantum_core import get_atomic_masses_amu

    assert pyscf.lib.num_threads() == 1
    ts_id = task_spec["ts_id"]
    monomers: Dict[str, Dict[str, Any]] = {}
    for mspec in task_spec["monomers"]:
        m_name = mspec["name"]
        m_syms = mspec["symbols"]
        m_masses = get_atomic_masses_amu(m_syms)
        print(f"[{ts_id}] Evaluating monomer {m_name}...", flush=True)
        monomers[m_name] = _evaluate_monomer(
            m_name,
            m_syms,
            np.array(mspec["seed_coords_ang"], dtype=float),
            rot_sym=mspec["rot_sym"],
            masses_amu=m_masses,
            log_prefix=ts_id,
        )
    _write_json_atomic(CKPT_DIR / f"cache_{ts_id}_monomers.json", monomers)
    return f"{ts_id} monomers OK: {list(monomers.keys())}"


def _stage_finalize_one(task_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble full TS checkpoint, honesty flags, and Eyring/Wigner/Eckart kinetics from caches."""
    from quantum_core import choose_primary_tunneling, diffusion_capped_rate, water_dielectric_ref, water_pkw

    _self_test_eckart()
    ts_id = task_spec["ts_id"]
    symbols = task_spec["symbols"]
    result = json.loads((CKPT_DIR / f"exp22_s1_{ts_id}.json").read_text(encoding="utf-8"))
    irc_plus = json.loads((CKPT_DIR / f"cache_{ts_id}_irc_plus.json").read_text(encoding="utf-8"))
    irc_minus = json.loads((CKPT_DIR / f"cache_{ts_id}_irc_minus.json").read_text(encoding="utf-8"))
    ep_plus = json.loads((CKPT_DIR / f"cache_{ts_id}_ep_plus.json").read_text(encoding="utf-8"))
    ep_minus = json.loads((CKPT_DIR / f"cache_{ts_id}_ep_minus.json").read_text(encoding="utf-8"))
    monomers = json.loads((CKPT_DIR / f"cache_{ts_id}_monomers.json").read_text(encoding="utf-8"))

    ts_stat = result["ts"]
    ts_coords = np.array(ts_stat["coords_ang"], dtype=float)
    ts_sp_78 = result["ts_sp_eps78p4"]
    ts_sp_61 = result["ts_sp_eps60p9"]
    ts_verified = bool(result["ts_verified"])

    irc_closure_err_kcal = (
        abs(irc_plus["frames"][0]["energy_ha"] - irc_minus["frames"][0]["energy_ha"])
        * HA_TO_KCAL_MOL
    )
    irc_ts_gap_kcal = (
        max(
            abs(irc_plus["frames"][0]["energy_ha"] - ts_stat["energy_ha"]),
            abs(irc_minus["frames"][0]["energy_ha"] - ts_stat["energy_ha"]),
        )
        * HA_TO_KCAL_MOL
    )
    result["irc_plus"] = irc_plus
    result["irc_minus"] = irc_minus
    result["irc_closure_err_kcal_mol"] = round(float(max(irc_closure_err_kcal, irc_ts_gap_kcal)), 8)
    result["endpoint_plus_raw"] = ep_plus
    result["endpoint_minus_raw"] = ep_minus
    result["monomers_matched_svp_tzvp"] = monomers

    rc_label, pc_label, rc_matches_eq, pc_matches_eq, orientation_note = _assign_rc_pc(
        ts_id, ep_plus["connectivity"], ep_minus["connectivity"]
    )
    rc_raw = ep_plus if rc_label == "plus" else ep_minus
    pc_raw = ep_minus if rc_label == "plus" else ep_plus
    rc_stat, rc_conn, rc_sp78, rc_sp61 = (
        rc_raw["stationary"], rc_raw["connectivity"], rc_raw["sp_eps78p4"], rc_raw["sp_eps60p9"]
    )
    pc_stat, pc_conn, pc_sp78, pc_sp61 = (
        pc_raw["stationary"], pc_raw["connectivity"], pc_raw["sp_eps78p4"], pc_raw["sp_eps60p9"]
    )
    result["rc_pc_assignment"] = {
        "rc_branch": rc_label,
        "pc_branch": pc_label,
        "rc_fragment_summary": rc_conn["fragment_summary"],
        "pc_fragment_summary": pc_conn["fragment_summary"],
        "rc_matches_nominal_equation": rc_matches_eq,
        "pc_matches_nominal_equation": pc_matches_eq,
        "distinct_basins": (rc_conn["fragment_summary"] != pc_conn["fragment_summary"])
        or (abs(rc_stat["energy_ha"] - pc_stat["energy_ha"]) * HA_TO_KCAL_MOL > 0.2),
        "note": orientation_note,
    }
    result["xyz_rc"] = _make_xyz_block(
        symbols, np.array(rc_stat["coords_ang"], dtype=float),
        f"{ts_id} RC ({rc_conn['fragment_summary']}) E={rc_stat['energy_ha']:.8f}",
    )
    result["xyz_pc"] = _make_xyz_block(
        symbols, np.array(pc_stat["coords_ang"], dtype=float),
        f"{ts_id} PC ({pc_conn['fragment_summary']}) E={pc_stat['energy_ha']:.8f}",
    )

    rc_ok = (rc_stat["n_imag"] == 0) and (rc_stat["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A)
    pc_ok = (pc_stat["n_imag"] == 0) and (pc_stat["max_force_eV_A"] <= MAX_FORCE_THRESHOLD_EV_A)
    closure_ok = result["irc_closure_err_kcal_mol"] <= IRC_CLOSURE_MAX_KCAL
    downhill_ok = bool(irc_plus["probe_downhill"] and irc_minus["probe_downhill"])
    distinct_ok = bool(result["rc_pc_assignment"]["distinct_basins"])
    eq_ok = bool(rc_matches_eq and pc_matches_eq)

    result["irc_checks"] = {
        "ts_verified": ts_verified,
        "rc_n_imag_0_and_converged": rc_ok,
        "pc_n_imag_0_and_converged": pc_ok,
        "closure_le_0p001_kcal_mol": closure_ok,
        "both_branches_probe_downhill": downhill_ok,
        "distinct_rc_pc_basins": distinct_ok,
        "matches_nominal_equation": eq_ok,
        "strict_irc_verified_all_gates": bool(
            ts_verified and rc_ok and pc_ok and closure_ok and downhill_ok and distinct_ok and eq_ok
        ),
        "basin_to_basin_irc_verified": bool(
            ts_verified and rc_ok and pc_ok and closure_ok and downhill_ok and distinct_ok
        ),
    }
    result["irc_verified"] = result["irc_checks"]["strict_irc_verified_all_gates"]

    # Thermodynamics & Kinetics
    zpe_ts_ha = _rrho_thermo_1atm(symbols, ts_coords, ts_stat["energy_ha"], ts_stat["freqs_cm1"], 298.15, 1, is_ts=True)["ZPE_ha"]
    zpe_rc_ha = _rrho_thermo_1atm(symbols, np.array(rc_stat["coords_ang"]), rc_stat["energy_ha"], rc_stat["freqs_cm1"], 298.15, 1)["ZPE_ha"]
    zpe_pc_ha = _rrho_thermo_1atm(symbols, np.array(pc_stat["coords_ang"]), pc_stat["energy_ha"], pc_stat["freqs_cm1"], 298.15, 1)["ZPE_ha"]

    v1_el_svp = (ts_stat["energy_ha"] - rc_stat["energy_ha"]) * HA_TO_KCAL_MOL
    v2_el_svp = (ts_stat["energy_ha"] - pc_stat["energy_ha"]) * HA_TO_KCAL_MOL
    v1_el_tzvp_78 = (ts_sp_78["energy_ha"] - rc_sp78["energy_ha"]) * HA_TO_KCAL_MOL
    v2_el_tzvp_78 = (ts_sp_78["energy_ha"] - pc_sp78["energy_ha"]) * HA_TO_KCAL_MOL
    v1_el_tzvp_61 = (ts_sp_61["energy_ha"] - rc_sp61["energy_ha"]) * HA_TO_KCAL_MOL
    v2_el_tzvp_61 = (ts_sp_61["energy_ha"] - pc_sp61["energy_ha"]) * HA_TO_KCAL_MOL
    v1_zpe_tzvp_78 = v1_el_tzvp_78 + (zpe_ts_ha - zpe_rc_ha) * HA_TO_KCAL_MOL
    v2_zpe_tzvp_78 = v2_el_tzvp_78 + (zpe_ts_ha - zpe_pc_ha) * HA_TO_KCAL_MOL
    v1_zpe_tzvp_61 = v1_el_tzvp_61 + (zpe_ts_ha - zpe_rc_ha) * HA_TO_KCAL_MOL
    v2_zpe_tzvp_61 = v2_el_tzvp_61 + (zpe_ts_ha - zpe_pc_ha) * HA_TO_KCAL_MOL

    r_stoich = task_spec["reactant_stoich"]
    p_stoich = task_spec["product_stoich"]
    e_r_svp = sum(c * monomers[m]["stationary"]["energy_ha"] for m, c in r_stoich.items())
    e_r_tz78 = sum(c * monomers[m]["sp_eps78p4"]["energy_ha"] for m, c in r_stoich.items())
    e_p_tz78 = sum(c * monomers[m]["sp_eps78p4"]["energy_ha"] for m, c in p_stoich.items())
    e_r_tz61 = sum(c * monomers[m]["sp_eps60p9"]["energy_ha"] for m, c in r_stoich.items())
    e_p_tz61 = sum(c * monomers[m]["sp_eps60p9"]["energy_ha"] for m, c in p_stoich.items())

    dE_sep_svp = (ts_stat["energy_ha"] - e_r_svp) * HA_TO_KCAL_MOL
    dE_sep_tz78 = (ts_sp_78["energy_ha"] - e_r_tz78) * HA_TO_KCAL_MOL
    dE_sep_tz61 = (ts_sp_61["energy_ha"] - e_r_tz61) * HA_TO_KCAL_MOL
    dE_rxn_sep_tz78 = (e_p_tz78 - e_r_tz78) * HA_TO_KCAL_MOL
    dE_rxn_sep_tz61 = (e_p_tz61 - e_r_tz61) * HA_TO_KCAL_MOL
    bsse_jump_sep = dE_sep_tz78 - dE_sep_svp
    bsse_jump_rc = v1_el_tzvp_78 - v1_el_svp

    kinetics_out: Dict[str, Any] = {
        "barrier_diagnostics_kcal_mol": {
            "complex_dE_el_fwd_svp_eps78p4": round(v1_el_svp, 4),
            "complex_dE_el_rev_svp_eps78p4": round(v2_el_svp, 4),
            "complex_dE_el_fwd_tzvp_eps78p4": round(v1_el_tzvp_78, 4),
            "complex_dE_el_rev_tzvp_eps78p4": round(v2_el_tzvp_78, 4),
            "complex_dE_el_fwd_tzvp_eps60p9": round(v1_el_tzvp_61, 4),
            "complex_dE_el_rev_tzvp_eps60p9": round(v2_el_tzvp_61, 4),
            "complex_dE0_zpe_fwd_tzvp_eps78p4": round(v1_zpe_tzvp_78, 4),
            "complex_dE0_zpe_rev_tzvp_eps78p4": round(v2_zpe_tzvp_78, 4),
            "complex_dE0_zpe_fwd_tzvp_eps60p9": round(v1_zpe_tzvp_61, 4),
            "complex_dE0_zpe_rev_tzvp_eps60p9": round(v2_zpe_tzvp_61, 4),
            "sep_dE_el_fwd_svp_eps78p4": round(dE_sep_svp, 4),
            "sep_dE_el_fwd_tzvp_eps78p4": round(dE_sep_tz78, 4),
            "sep_dE_el_fwd_tzvp_eps60p9": round(dE_sep_tz61, 4),
            "sep_dE_el_rxn_tzvp_eps78p4": round(dE_rxn_sep_tz78, 4),
            "sep_dE_el_rxn_tzvp_eps60p9": round(dE_rxn_sep_tz61, 4),
            "dielectric_shift_eps60p9_minus_eps78p4_sep_kcal_mol": round(dE_sep_tz61 - dE_sep_tz78, 4),
            "dielectric_shift_eps60p9_minus_eps78p4_complex_kcal_mol": round(v1_el_tzvp_61 - v1_el_tzvp_78, 4),
            "bsse_jump_tzvp_minus_svp_sep_kcal_mol": round(bsse_jump_sep, 4),
            "bsse_jump_tzvp_minus_svp_complex_kcal_mol": round(bsse_jump_rc, 4),
            "rc_binding_dE_el_tzvp_eps78p4_kcal_mol": round((rc_sp78["energy_ha"] - e_r_tz78) * HA_TO_KCAL_MOL, 4),
            "pc_binding_dE_el_tzvp_eps78p4_kcal_mol": round((pc_sp78["energy_ha"] - e_p_tz78) * HA_TO_KCAL_MOL, 4),
        },
        "temperatures": {},
    }

    nu_star = float(ts_stat["imag_freq_cm1"] or 0.0)
    n_h2o_react = int(task_spec.get("n_water_reactants", 0))
    molecularity = int(sum(r_stoich.values()))
    n_nonwater = molecularity - n_h2o_react

    for T_K in (298.15, 353.15):
        cases = [(f"{T_K:.2f}K_eps78p4", EPS_298, ts_sp_78["energy_ha"], rc_sp78["energy_ha"], pc_sp78["energy_ha"], v1_zpe_tzvp_78, v2_zpe_tzvp_78)]
        if T_K > 300.0:
            cases.append((f"{T_K:.2f}K_eps60p9_phys", EPS_353_REF, ts_sp_61["energy_ha"], rc_sp61["energy_ha"], pc_sp61["energy_ha"], v1_zpe_tzvp_61, v2_zpe_tzvp_61))
        for eps_label, eps_val, ts_e, rc_e, pc_e, v1_z, v2_z in cases:
            g_ts_1M, _ = _composite_G_1M(ts_stat, ts_e, T_K, rot_sym=1, use_qrrho=False)
            g_rc_1M, _ = _composite_G_1M(rc_stat, rc_e, T_K, rot_sym=1, use_qrrho=False)
            g_pc_1M, _ = _composite_G_1M(pc_stat, pc_e, T_K, rot_sym=1, use_qrrho=False)
            g_ts_q, _ = _composite_G_1M(ts_stat, ts_e, T_K, rot_sym=1, use_qrrho=True)
            g_rc_q, _ = _composite_G_1M(rc_stat, rc_e, T_K, rot_sym=1, use_qrrho=True)
            sp_key = "sp_eps78p4" if abs(eps_val - EPS_298) < 0.1 else "sp_eps60p9"
            g_r_1M = sum(c * _composite_G_1M(monomers[m]["stationary"], monomers[m][sp_key]["energy_ha"], T_K, monomers[m]["rot_sym"])[0] for m, c in r_stoich.items())
            g_p_1M = sum(c * _composite_G_1M(monomers[m]["stationary"], monomers[m][sp_key]["energy_ha"], T_K, monomers[m]["rot_sym"])[0] for m, c in p_stoich.items())

            dG_c_fwd = (g_ts_1M - g_rc_1M) * HA_TO_KCAL_MOL
            dG_c_rev = (g_ts_1M - g_pc_1M) * HA_TO_KCAL_MOL
            dG_c_rxn = (g_pc_1M - g_rc_1M) * HA_TO_KCAL_MOL
            dG_c_fwd_q = (g_ts_q - g_rc_q) * HA_TO_KCAL_MOL
            dG_sep_1M = (g_ts_1M - g_r_1M) * HA_TO_KCAL_MOL
            dG_sep_rxn_1M = (g_p_1M - g_r_1M) * HA_TO_KCAL_MOL

            kw = _kappa_wigner(nu_star, T_K)
            ke = _kappa_eckart(nu_star, v1_z, v2_z, T_K)
            if ke is not None:
                tun_method, kappa_prim, eck_break, tun_note = choose_primary_tunneling(nu_star, kw, ke)
            else:
                tun_method, kappa_prim, eck_break, tun_note = ("Wigner_conservative", kw, True, "Eckart skipped because ZPE-corrected forward or reverse barrier <= 0.")

            k_c_tst = _eyring_rate(dG_c_fwd, T_K, 1.0)
            k_c_wig = _eyring_rate(dG_c_fwd, T_K, kw)
            k_c_prim = _eyring_rate(dG_c_fwd, T_K, kappa_prim)
            tau_c_prim = (1.0 / k_c_prim) if k_c_prim > 0 else float("inf")

            k_1M_tst = diffusion_capped_rate(_eyring_rate(dG_sep_1M, T_K, 1.0), T_K, molecularity)
            k_1M_wig = diffusion_capped_rate(_eyring_rate(dG_sep_1M, T_K, kw), T_K, molecularity)
            k_1M_prim = diffusion_capped_rate(_eyring_rate(dG_sep_1M, T_K, kappa_prim), T_K, molecularity)
            tau_1M_prim = (1.0 / k_1M_prim) if k_1M_prim > 0 else float("inf")

            conc_shift_55p5 = -n_h2o_react * R_KCAL_MOL_K * T_K * math.log(55.5) if n_h2o_react > 0 else 0.0
            dG_55p5_1Msub = dG_sep_1M + conc_shift_55p5
            k_55p5_tst = _eyring_rate(dG_55p5_1Msub, T_K, 1.0)
            k_55p5_prim = _eyring_rate(dG_55p5_1Msub, T_K, kappa_prim)
            tau_55p5_prim = (1.0 / k_55p5_prim) if k_55p5_prim > 0 else float("inf")

            entry: Dict[str, Any] = {
                "T_K": T_K,
                "eps_used": eps_val,
                "eps_physical_ref": round(water_dielectric_ref(T_K), 2),
                "pKw_T": round(water_pkw(T_K), 2),
                "std_state_shift_1atm_to_1M_kcal_mol": round(_std_state_shift_kcal(T_K), 4),
                "nu_imag_cm1": round(nu_star, 2),
                "kappa_wigner": round(kw, 4),
                "kappa_eckart": round(ke, 4) if ke is not None else None,
                "primary_tunneling_method": tun_method,
                "kappa_primary": round(kappa_prim, 4),
                "eckart_breakdown": bool(eck_break),
                "tunneling_note": tun_note,
                "complex_unimol_dG_dag_fwd_rrho_kcal_mol": round(dG_c_fwd, 4),
                "complex_unimol_dG_dag_fwd_qrrho_kcal_mol": round(dG_c_fwd_q, 4),
                "complex_unimol_dG_dag_rev_rrho_kcal_mol": round(dG_c_rev, 4),
                "complex_dG_rxn_rrho_kcal_mol": round(dG_c_rxn, 4),
                "k_complex_unimol_TST_s_inv": k_c_tst,
                "k_complex_unimol_Wigner_s_inv": k_c_wig,
                "k_complex_unimol_primary_s_inv": k_c_prim,
                "tau_complex_unimol_primary_s": tau_c_prim,
                "tau_complex_unimol_primary_human": _human_time(tau_c_prim),
                "t_half_complex_unimol_primary_human": _human_time(math.log(2.0) * tau_c_prim) if math.isfinite(tau_c_prim) else "inf",
                "sep_dG_dag_1M_rrho_kcal_mol": round(dG_sep_1M, 4),
                "sep_dG_rxn_1M_rrho_kcal_mol": round(dG_sep_rxn_1M, 4),
                "k_sep_1M_TST_diffcap": k_1M_tst,
                "k_sep_1M_Wigner_diffcap": k_1M_wig,
                "k_sep_1M_primary_diffcap": k_1M_prim,
                "tau_sep_1M_primary_human": _human_time(tau_1M_prim),
            }
            if n_h2o_react > 0:
                entry["conc_shift_water_55p5M_kcal_mol"] = round(conc_shift_55p5, 4)
                entry["sep_dG_dag_55p5M_rrho_kcal_mol"] = round(dG_55p5_1Msub, 4)
                entry["k_sep_55p5M_TST_s_inv"] = k_55p5_tst
                entry["k_sep_55p5M_primary_s_inv"] = k_55p5_prim
                entry["t_half_sep_55p5M_primary_s"] = math.log(2.0) * tau_55p5_prim if math.isfinite(tau_55p5_prim) else float("inf")
                entry["t_half_sep_55p5M_primary_human"] = _human_time(math.log(2.0) * tau_55p5_prim) if math.isfinite(tau_55p5_prim) else "inf"
            if n_nonwater == 2 and n_h2o_react == 0:
                k_eff_0p1 = k_1M_prim * 0.1
                tau_0p1 = (1.0 / k_eff_0p1) if k_eff_0p1 > 0 else float("inf")
                entry["ambient_0p1M"] = {
                    "c_feed_M": 0.1,
                    "k_pseudo_1st_order_s_inv": k_eff_0p1,
                    "tau_clock_s": tau_0p1,
                    "tau_clock_human": _human_time(tau_0p1),
                    "t_half_pseudo_s": math.log(2.0) * tau_0p1 if math.isfinite(tau_0p1) else float("inf"),
                    "t_half_pseudo_human": _human_time(math.log(2.0) * tau_0p1) if math.isfinite(tau_0p1) else "inf",
                }
            kinetics_out["temperatures"][eps_label] = entry

    result["kinetics"] = kinetics_out
    result["declared_assumptions"] = list(task_spec.get("extra_assumptions", [])) + [
        f"Liquid water pKw(T): {water_pkw(298.15):.2f} at 298.15 K, {water_pkw(353.15):.2f} at 353.15 K (Marshall & Franck 1981 via quantum_core.water_pkw).",
        f"Opt/Hess/IRC used fixed IEF-PCM eps={EPS_298}; def2-TZVP single-points evaluated at BOTH eps={EPS_298} and physical 353.15 K eps={EPS_353_REF} (exact shift disclosed).",
        "Rotational symmetry numbers enforced explicitly: H2O=2, CH2O=2, HCN=1, HN=CHOH=1, HOCH2CN=1, complexes/TS=1.",
        "Standard-state 1 atm -> 1 M conversion (+RT ln(V_m) = +1.8944 kcal/mol at 298.15 K, +2.3629 kcal/mol at 353.15 K per mole) applied cleanly; pure liquid water solvent at 55.5 M where H2O is a reactant.",
        f"BSSE disclosure: def2-SVP -> def2-TZVP separated barrier jump = {bsse_jump_sep:+.2f} kcal/mol (complex-referenced jump = {bsse_jump_rc:+.2f} kcal/mol); all headline barriers use def2-TZVP SP energies.",
        "Zero fitted rate constants, zero empirical force fields, zero biology lookup tables; symmetry=False throughout.",
    ]
    result["finished_utc"] = _utc_now()
    result["status"] = (
        "IRC_VERIFIED_COMPLETE"
        if result["irc_verified"]
        else (
            "BASIN_TO_BASIN_IRC_COMPLETE_CHECK_EQUATION"
            if result["irc_checks"]["basin_to_basin_irc_verified"]
            else "COMPLETED_WITH_UNVERIFIED_FLAGS"
        )
    )
    _write_json_atomic(CKPT_DIR / f"exp22_s1_{ts_id}.json", result)
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Rung 4 Exp 22 S1 bidirectional LQA-IRC & kinetics")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["ts_hess", "irc_r11", "irc_r08", "endpoints_r11", "endpoints_r08", "monomers", "finalize", "all"],
    )
    args = parser.parse_args()
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)

    specs = _build_task_specs()
    spec_map = {s["ts_id"]: s for s in specs}

    def _run_pair(fn_calls: List[Tuple[Any, Tuple[Any, ...]]]) -> None:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=2, mp_context=mp.get_context("spawn")
        ) as ex:
            futs = [ex.submit(fn, *fargs) for fn, fargs in fn_calls]
            for fut in concurrent.futures.as_completed(futs):
                print("[DONE]", fut.result(), flush=True)

    if args.stage in ("ts_hess", "all"):
        _run_pair([(_stage_ts_hess, (spec_map["TS_R11_strecker_uncat"],)), (_stage_ts_hess, (spec_map["TS_R08_w1"],))])
    if args.stage in ("irc_r11", "all"):
        _run_pair([(_stage_one_irc_branch, (spec_map["TS_R11_strecker_uncat"], +1, 28)), (_stage_one_irc_branch, (spec_map["TS_R11_strecker_uncat"], -1, 28))])
    if args.stage in ("irc_r08", "all"):
        _run_pair([(_stage_one_irc_branch, (spec_map["TS_R08_w1"], +1, 24)), (_stage_one_irc_branch, (spec_map["TS_R08_w1"], -1, 24))])
    if args.stage in ("endpoints_r11", "all"):
        _run_pair([(_stage_one_endpoint, (spec_map["TS_R11_strecker_uncat"], "plus")), (_stage_one_endpoint, (spec_map["TS_R11_strecker_uncat"], "minus"))])
    if args.stage in ("endpoints_r08", "all"):
        _run_pair([(_stage_one_endpoint, (spec_map["TS_R08_w1"], "plus")), (_stage_one_endpoint, (spec_map["TS_R08_w1"], "minus"))])
    if args.stage in ("monomers", "all"):
        _run_pair([(_stage_monomers_for_ts, (spec_map["TS_R11_strecker_uncat"],)), (_stage_monomers_for_ts, (spec_map["TS_R08_w1"],))])
    if args.stage in ("finalize", "all"):
        results = {
            "TS_R11_strecker_uncat": _stage_finalize_one(spec_map["TS_R11_strecker_uncat"]),
            "TS_R08_w1": _stage_finalize_one(spec_map["TS_R08_w1"]),
        }
        summary: Dict[str, Any] = {
            "schema_version": "4.0",
            "cycle_id": "exp22_rung4_self_copying_loop_marathon",
            "sprint": 4,
            "exp22_sprint": 1,
            "expert_id": "water_kinetics_physicist",
            "timestamp_utc": _utc_now(),
            "total_wall_s": round(time.perf_counter() - t0, 2),
            "strict_irc_verified_count": sum(1 for r in results.values() if r["irc_verified"]),
            "basin_to_basin_irc_verified_count": sum(
                1 for r in results.values() if r["irc_checks"]["basin_to_basin_irc_verified"]
            ),
            "results": results,
        }
        _write_json_atomic(MAIN_OUT_PATH, summary)
        board = _build_expert_board(summary)
        _write_json_atomic(BOARD_OUT_PATH, board)
        print(
            f"[FINALIZE] strict_irc_verified={summary['strict_irc_verified_count']}/2 | "
            f"basin_to_basin={summary['basin_to_basin_irc_verified_count']}/2 | "
            f"wrote {MAIN_OUT_PATH.name} and {BOARD_OUT_PATH.name}",
            flush=True,
        )
    print(f"[STAGE {args.stage}] finished in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

