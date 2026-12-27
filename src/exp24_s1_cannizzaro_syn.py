#!/usr/bin/env python3
"""Mission Spine II — Rung 4 Sprint 1 (`exp24_rung4_self_copying_loop_marathon`).

[SME-4] Minimal-Cell Biophysicist & Origins Microbiologist (`minimal_cell_biophysicist`):
  Test the Syn/Cyclic H-Bonded Cannizzaro Tar Drain (`TS_R09_cannizzaro_OH_syn`):
    CH2(OH)O- + CH2O -> HCOOH + CH3O-   OR   HCOO- + CH3OH   (q=-1, spin=0, 10 atoms)

  Safdi rules enforced:
    - Zero coordinate freezes (`FixAtoms` / distance locks) in TS, RC, PC, or Hessians.
    - Strictly diffuse `def2-SVPD` -> `def2-TZVPD` (`def2-universal-jkfit`, `IEF-PCM`,
      `symmetry=False`) for every anionic evaluation (`q = -1`).
    - Zero RHF energies ever used in thermodynamics or barriers (`RHF/3-21++G` is
      strictly a geometry/curvature seed for `DF-B3LYP/def2-SVPD` Baker P-RFO).
    - Zero hardcoded absolute user-home paths; resumable pure-JSON checkpoints (zero `.pkl`).
    - 1 CPU core (`OMP_NUM_THREADS=1`, `mol.max_memory=3000`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pyscf import gto, lib, scf  # noqa: E402
from pyscf.hessian import thermo as pyscf_thermo  # noqa: E402

import quantum_core as qc  # noqa: E402

# Ensure 1 thread and 3000 MB memory cap inside PySCF
lib.num_threads(1)
lib.param.MAX_MEMORY = 3000

# Physical & conversion constants (CODATA / NIST, matching exp22/exp23)
HA_TO_KCAL = 627.5094740631
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
HA_BOHR_TO_EV_A = 51.42206747632595
R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.08205736608096
H_SI = 6.62607015e-34
C_CMS = 2.99792458e10
KB_SI = 1.380649e-23
NA_SI = 6.02214076e23
J_PER_HA = 4.3597447222071e-18
CAL_TO_J = 4.184
QRRHO_OMEGA0_CM1 = 100.0
COVALENT_RADII_A = {"C": 0.76, "H": 0.31, "O": 0.66, "N": 0.71}

EPS_298 = 78.4
EPS_353 = 60.9
OPT_GRID = 2
SP_GRID = 3
LEB_ORDER = 17
TARGET_FMAX_TS = 0.015
TARGET_FMAX_VALLEY = 0.015
TIGHT_FMAX_VALLEY = 0.008

RUNG_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RUNG_DIR / "checkpoints"
BOARD_DIR = RUNG_DIR / "expert_board"

ANTI_TS_META = CKPT_DIR / "exp22_s2_TS_R09_cannizzaro_OH.json"
ANTI_IRC_JSON = RUNG_DIR / "exp23_s1_cannizzaro_irc_and_c3c4_valleys.json"
REF_VALLEYS_A = RUNG_DIR / "sprint4_formose_valleys.json"
REF_VALLEYS_B = RUNG_DIR / "sprint4_formose_valleys_b.json"

SEED_CKPT = CKPT_DIR / "exp24_s1_r09syn_seed.json"
PRFO_CKPT = CKPT_DIR / "exp24_s1_r09syn_prfo.json"
TS_HESS_CKPT = CKPT_DIR / "exp24_s1_r09syn_ts_hess.json"
TS_META_CKPT = CKPT_DIR / "exp24_s1_r09syn_ts_meta.json"
TS_SP_CKPT = CKPT_DIR / "exp24_s1_r09syn_ts_sp.json"
IRC_PLUS_PARTIAL = CKPT_DIR / "exp24_s1_r09syn_irc_plus_partial.json"
IRC_MINUS_PARTIAL = CKPT_DIR / "exp24_s1_r09syn_irc_minus_partial.json"
IRC_PLUS_OPT = CKPT_DIR / "exp24_s1_r09syn_irc_plus_opt.json"
IRC_MINUS_OPT = CKPT_DIR / "exp24_s1_r09syn_irc_minus_opt.json"
IRC_PLUS_HESS = CKPT_DIR / "exp24_s1_r09syn_irc_plus_hess.json"
IRC_MINUS_HESS = CKPT_DIR / "exp24_s1_r09syn_irc_minus_hess.json"
IRC_PLUS_SP = CKPT_DIR / "exp24_s1_r09syn_irc_plus_sp.json"
IRC_MINUS_SP = CKPT_DIR / "exp24_s1_r09syn_irc_minus_sp.json"

OUT_JSON = RUNG_DIR / "exp24_s1_cannizzaro_syn.json"
BOARD_JSON = BOARD_DIR / "sprint1_minimal_cell_biophysicist.json"
LOG_FILE = CKPT_DIR / "exp24_s1_r09syn.log"

# Atom index map (same as exp22/exp23):
# 0=C1, 1=O1(alk->C=O), 2=O2(OH), 3=H1(C1-H), 4=H2(O2-H), 5=Ht, 6=C2, 7=O3(C=O->alk), 8=H3, 9=H4
SYMBOLS = ["C", "O", "O", "H", "H", "H", "C", "O", "H", "H"]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel_path(p: Path) -> str:
    return str(p.resolve().relative_to(REPO_ROOT.resolve()))


def log(msg: str) -> None:
    line = f"[{utc_now()}] {msg}"
    print(line, flush=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        return load_json(path)
    return None


def formula_counts(symbols: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for s in symbols:
        out[s] = out.get(s, 0) + 1
    return dict(sorted(out.items()))


def formula_str(symbols: Sequence[str]) -> str:
    cnt = formula_counts(symbols)
    parts = []
    for el in ["C", "H", "N", "O"]:
        if el in cnt:
            parts.append(el if cnt[el] == 1 else f"{el}{cnt[el]}")
    for el in sorted(cnt):
        if el not in ("C", "H", "N", "O"):
            parts.append(el if cnt[el] == 1 else f"{el}{cnt[el]}")
    return "".join(parts)


def format_xyz(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    lines = [str(len(symbols)), comment]
    for s, (x, y, z) in zip(symbols, coords_ang):
        lines.append(f"{s:2s} {x:13.7f} {y:13.7f} {z:13.7f}")
    return "\n".join(lines)


def dist_a(c: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(c[i] - c[j]))


def angle_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1 = p0 - p1
    v2 = p2 - p1
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_a)))


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = float(np.linalg.norm(b1))
    if b1n < 1e-12:
        return 0.0
    b1u = b1 / b1n
    v = b0 - np.dot(b0, b1u) * b1u
    w = b2 - np.dot(b2, b1u) * b1u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1u, v), w))
    return float(math.degrees(math.atan2(y, x)))


def rodrigues_rotate(points: np.ndarray, origin: np.ndarray, axis: np.ndarray, theta_rad: float) -> np.ndarray:
    k = np.asarray(axis, dtype=float)
    k = k / float(np.linalg.norm(k))
    v = np.asarray(points, dtype=float) - origin
    ct = math.cos(theta_rad)
    st = math.sin(theta_rad)
    vr = v * ct + np.cross(k, v) * st + np.outer(v @ k, k) * (1.0 - ct)
    return origin + vr


def std_1atm_to_1m_kcal(T_K: float) -> float:
    return R_KCAL_MOL_K * T_K * math.log(R_L_ATM_MOL_K * T_K)


def s_vib_ho_j(w_cm1: float, T_K: float) -> float:
    x = H_SI * C_CMS * w_cm1 / (KB_SI * T_K)
    if x > 700.0:
        return 0.0
    return NA_SI * KB_SI * (x / math.expm1(x) - math.log1p(-math.exp(-x)))


def s_vib_rr_j(w_cm1: float, T_K: float) -> float:
    nu = C_CMS * w_cm1
    mu = H_SI / (8.0 * math.pi * math.pi * nu)
    b_av = 1.0e-44
    mu_p = (mu * b_av) / (mu + b_av)
    return NA_SI * KB_SI * (0.5 + math.log(math.sqrt(8.0 * math.pi**3 * mu_p * KB_SI * T_K / (H_SI * H_SI))))


def bonded_adjacency(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25) -> List[Tuple[int, int, float]]:
    bonds = []
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            cutoff = scale * (COVALENT_RADII_A[symbols[i]] + COVALENT_RADII_A[symbols[j]])
            d = dist_a(coords_ang, i, j)
            if d <= cutoff:
                bonds.append((i, j, round(d, 4)))
    return bonds


def connected_fragments(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25) -> List[Dict[str, Any]]:
    n = len(symbols)
    adj: List[List[int]] = [[] for _ in range(n)]
    for i, j, _ in bonded_adjacency(symbols, coords_ang, scale=scale):
        adj[i].append(j)
        adj[j].append(i)
    seen = set()
    frags = []
    for i in range(n):
        if i in seen:
            continue
        stack = [i]
        comp = []
        seen.add(i)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comp.sort()
        fsyms = [symbols[k] for k in comp]
        frags.append({
            "atom_indices": comp,
            "formula": formula_str(fsyms),
            "n_atoms": len(comp),
        })
    frags.sort(key=lambda x: (x["formula"], x["atom_indices"][0]))
    return frags


def bond_type_list(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25) -> List[str]:
    return sorted("-".join(sorted((symbols[i], symbols[j]))) for i, j, _ in bonded_adjacency(symbols, coords_ang, scale=scale))


def cannizzaro_distances(c: np.ndarray) -> Dict[str, float]:
    return {
        "C1_Ht": round(dist_a(c, 0, 5), 4),
        "C2_Ht": round(dist_a(c, 6, 5), 4),
        "C1_O1": round(dist_a(c, 0, 1), 4),
        "C1_O2": round(dist_a(c, 0, 2), 4),
        "C2_O3": round(dist_a(c, 6, 7), 4),
        "O2_H2": round(dist_a(c, 2, 4), 4),
        "O3_H2": round(dist_a(c, 7, 4), 4),
        "O1_H2": round(dist_a(c, 1, 4), 4),
        "O1_O3": round(dist_a(c, 1, 7), 4),
        "O2_O3": round(dist_a(c, 2, 7), 4),
        "C1_C2": round(dist_a(c, 0, 6), 4),
        "C1_Ht_C2_deg": round(angle_deg(c[0], c[5], c[6]), 2),
        "O2_H2_O3_deg": round(angle_deg(c[2], c[4], c[7]), 2),
        "O2_C1_C2_O3_deg": round(dihedral_deg(c[2], c[0], c[6], c[7]), 2),
        "O1_C1_O2_H2_deg": round(dihedral_deg(c[1], c[0], c[2], c[4]), 2),
        "C2_O3_H2_deg": round(angle_deg(c[6], c[7], c[4]), 2),
    }


def classify_cannizzaro_endpoint(symbols: Sequence[str], coords: np.ndarray) -> Dict[str, Any]:
    frags = connected_fragments(symbols, coords, scale=1.25)
    forms = sorted(f["formula"] for f in frags)
    d = cannizzaro_distances(coords)
    if forms == ["CH2O", "CH3O2"]:
        identity = "CH2(OH)O-_dot_CH2O_reactant_complex"
    elif forms == ["CH2O2", "CH3O"]:
        identity = "HCOOH_dot_CH3O-_product_complex"
    elif forms == ["CHO2", "CH4O"]:
        identity = "HCOO-_dot_CH3OH_proton_transferred_product_complex"
    elif len(frags) == 1:
        identity = f"single_complex_{forms[0]}_C1Ht={d['C1_Ht']}_C2Ht={d['C2_Ht']}_O2H2={d['O2_H2']}_O3H2={d['O3_H2']}"
    else:
        identity = "other_" + "_plus_".join(forms)
    return {
        "identity": identity,
        "fragment_formulas": forms,
        "fragments": frags,
        "bonds": bond_type_list(symbols, coords, scale=1.25),
        "distances_A": d,
    }


def force_metrics(grad_ha_bohr: np.ndarray) -> Tuple[float, float]:
    fn = np.linalg.norm(grad_ha_bohr, axis=1) * HA_BOHR_TO_EV_A
    return float(np.max(fn)), float(np.sqrt(np.mean((grad_ha_bohr * HA_BOHR_TO_EV_A) ** 2)))


def build_tr_basis_bohr(symbols: Sequence[str], coords_bohr: np.ndarray) -> np.ndarray:
    """Unweighted Cartesian TR basis (matching Baker P-RFO in exp22)."""
    n = len(symbols)
    com = np.mean(coords_bohr, axis=0)
    r = coords_bohr - com
    vecs = []
    for k in range(3):
        v = np.zeros((n, 3), dtype=float)
        v[:, k] = 1.0
        vecs.append(v.reshape(-1))
    for k in range(3):
        e = np.zeros(3, dtype=float)
        e[k] = 1.0
        vecs.append(np.cross(e[None, :], r).reshape(-1))
    basis = []
    for v in vecs:
        u = v.copy()
        for b in basis:
            u -= float(np.dot(u, b)) * b
        nrm = float(np.linalg.norm(u))
        if nrm > 1e-10:
            basis.append(u / nrm)
    return np.column_stack(basis)


def build_tr_basis_mw(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    """Mass-weighted Eckart TR orthonormal basis for IRC."""
    masses = qc.get_atomic_masses_amu(symbols)
    sqrt_m = np.sqrt(masses)
    com = qc.center_of_mass_ang(symbols, coords_ang)
    rc = coords_ang - com
    n = len(symbols)
    vecs = []
    for k in range(3):
        v = np.zeros((n, 3), dtype=float)
        v[:, k] = sqrt_m
        vecs.append(v.reshape(-1))
    for k in range(3):
        e = np.zeros(3, dtype=float)
        e[k] = 1.0
        vecs.append((np.cross(e[None, :], rc) * sqrt_m[:, None]).reshape(-1))
    basis = []
    for v in vecs:
        u = v.copy()
        for b in basis:
            u -= float(np.dot(u, b)) * b
        nrm = float(np.linalg.norm(u))
        if nrm > 1e-8:
            basis.append(u / nrm)
    return np.column_stack(basis)


def project_internal_mw(vec_mw: np.ndarray, symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    Q = build_tr_basis_mw(symbols, coords_ang)
    return vec_mw - Q @ (Q.T @ vec_mw)


def harmonic_analysis_sorted(
    mol: gto.Mole, hess_4d: np.ndarray, imag_thresh_cm1: float = -0.5
) -> Dict[str, Any]:
    har = pyscf_thermo.harmonic_analysis(mol, hess_4d)
    freq_au_raw = np.asarray(har["freq_au"])
    freq_cm1_raw = np.asarray(har["freq_wavenumber"])
    norm_modes = np.asarray(har["norm_mode"])
    imag_items = []
    real_items = []
    for idx, (fa, fc) in enumerate(zip(freq_au_raw, freq_cm1_raw)):
        if abs(float(np.imag(fc))) > 1e-6 or float(np.real(fc)) < 0.0:
            mag = abs(float(np.imag(fc))) if abs(float(np.imag(fc))) > 1e-6 else abs(float(np.real(fc)))
            fa_v = float(np.real(fa)) if abs(float(np.imag(fa))) < 1e-9 else -abs(float(np.imag(fa)))
            imag_items.append((-mag, idx, fa_v))
        else:
            real_items.append((float(np.real(fc)), float(np.real(fa))))
    imag_items.sort(key=lambda x: x[0])
    real_items.sort(key=lambda x: x[0])
    sig_imag = [x for x in imag_items if x[0] < imag_thresh_cm1]
    all_neg = [x for x in imag_items if x[0] < 0.0]
    imag_mode_cart = None
    if all_neg:
        vec = np.real(norm_modes[all_neg[0][1]]).astype(float)
        nrm = float(np.linalg.norm(vec))
        if nrm > 0.0:
            vec = vec / nrm
        imag_mode_cart = vec
    return {
        "n_imag": len(sig_imag),
        "n_imag_all_neg": len(all_neg),
        "n_real_modes": len(real_items),
        "freqs_imag_cm1": [round(x[0], 3) for x in sig_imag],
        "freqs_all_neg_cm1": [round(x[0], 3) for x in all_neg],
        "freqs_real_cm1": [round(x[0], 3) for x in real_items],
        "freq_au_real": [round(x[1], 8) for x in real_items],
        "freq_au_pos_arr": np.array([x[1] for x in real_items if x[1] > 0.0], dtype=float),
        "freq_cm1_pos_arr": np.array([x[0] for x in real_items if x[1] > 0.0], dtype=float),
        "imag_mode_cart": imag_mode_cart,
    }


def compute_thermo_block(
    mol: gto.Mole,
    energy_opt_ha: float,
    freq_au_pos: np.ndarray,
    freq_cm1_pos: np.ndarray,
    sigma_ideal: int,
    T_K: float,
    qrrho: bool = False,
    e_tzvpd_ha: Optional[float] = None,
    e_tzvpd_eps60p9_ha: Optional[float] = None,
) -> Dict[str, Any]:
    class _MockMF:
        def __init__(self, m: gto.Mole, e: float) -> None:
            self.mol = m
            self.e_tot = float(e)
            self.spin = m.spin

    th = pyscf_thermo.thermo(_MockMF(mol, energy_opt_ha), freq_au_pos, float(T_K), 101325.0)
    sigma_pyscf = int(th["sym_number"][0]) if "sym_number" in th else 1
    zpe_ha = float(th["ZPE"][0])
    h_1atm_ha = float(th["H_tot"][0])
    g_1atm_raw_ha = float(th["G_tot"][0])
    s_tot_cal = float(th["S_tot"][0]) * HA_TO_KCAL * 1000.0
    s_rot_cal = float(th["S_rot"][0]) * HA_TO_KCAL * 1000.0 if "S_rot" in th else 0.0
    g_corr_1atm_ha = g_1atm_raw_ha - float(energy_opt_ha)
    if qrrho:
        ds_j = 0.0
        for w in freq_cm1_pos:
            if w > 0.0:
                wt = 1.0 / (1.0 + (QRRHO_OMEGA0_CM1 / float(w)) ** 4)
                ds_j += (wt * s_vib_ho_j(float(w), T_K) + (1.0 - wt) * s_vib_rr_j(float(w), T_K)) - s_vib_ho_j(float(w), T_K)
        dg_qrrho_ha = -T_K * (ds_j / NA_SI) / J_PER_HA
        g_corr_1atm_ha += dg_qrrho_ha
        g_1atm_raw_ha += dg_qrrho_ha
        s_tot_cal += ds_j / CAL_TO_J
    std_kcal = std_1atm_to_1m_kcal(T_K)
    sigma_corr_kcal = R_KCAL_MOL_K * T_K * math.log(float(sigma_ideal) / float(sigma_pyscf))
    shift_ha = (std_kcal + sigma_corr_kcal) / HA_TO_KCAL
    g_1m_raw_ha = float(energy_opt_ha) + g_corr_1atm_ha + (std_kcal / HA_TO_KCAL)
    g_1m_sig_ha = float(energy_opt_ha) + g_corr_1atm_ha + shift_ha
    return {
        "T_K": float(T_K),
        "P_atm": 1.0,
        "qrrho": bool(qrrho),
        "sigma_pyscf": sigma_pyscf,
        "sigma_ideal": int(sigma_ideal),
        "sigma_mismatch": bool(sigma_pyscf != int(sigma_ideal)),
        "sigma_corr_to_ideal_kcal_mol": round(sigma_corr_kcal, 6),
        "n_pos_modes": int(len(freq_au_pos)),
        "ZPE_kcal_mol": round(zpe_ha * HA_TO_KCAL, 6),
        "ZPE_ha": zpe_ha,
        "S_tot_cal_mol_K": round(s_tot_cal, 4),
        "S_rot_cal_mol_K": round(s_rot_cal, 4),
        "G_corr_1atm_raw_ha": g_corr_1atm_ha,
        "G_corr_1atm_raw_kcal_mol": round(g_corr_1atm_ha * HA_TO_KCAL, 6),
        "std_1atm_to_1M_kcal_mol": round(std_kcal, 6),
        "H_1atm_raw_ha": h_1atm_ha,
        "G_1atm_raw_ha": g_1atm_raw_ha,
        "G_1M_raw_ha": g_1m_raw_ha,
        "G_1M_sigma_ideal_ha": g_1m_sig_ha,
        "G_tzvpd_1M_sigma_ideal_ha": (float(e_tzvpd_ha) + g_corr_1atm_ha + shift_ha) if e_tzvpd_ha is not None else None,
        "G_tzvpd_eps60p9_1M_sigma_ideal_ha": (float(e_tzvpd_eps60p9_ha) + g_corr_1atm_ha + shift_ha) if e_tzvpd_eps60p9_ha is not None else None,
    }


def hydride_and_pt_diagnostics(
    symbols: Sequence[str], coords_ang: np.ndarray, mode_cart: Optional[np.ndarray]
) -> Dict[str, Any]:
    """Quantify both hydride transfer (`C1..Ht..C2`) and proton-transfer (`O2..H2..O3`) coupling."""
    d = cannizzaro_distances(coords_ang)
    if mode_cart is None:
        return {"is_hydride_shuttle": False, "reason": "no_imag_mode", **d}
    m = np.asarray(mode_cart, dtype=float).reshape(len(symbols), 3)
    m = m / float(np.linalg.norm(m))
    u_c1c2 = (coords_ang[6] - coords_ang[0]) / max(dist_a(coords_ang, 0, 6), 1e-12)
    h_frac = float(np.sum(m[5] ** 2))
    h_proj = float(abs(np.dot(m[5], u_c1c2)) / max(float(np.linalg.norm(m[5])), 1e-12))
    u_c1h = (coords_ang[5] - coords_ang[0]) / max(dist_a(coords_ang, 0, 5), 1e-12)
    u_c2h = (coords_ang[5] - coords_ang[6]) / max(dist_a(coords_ang, 6, 5), 1e-12)
    dq_c1h = float(np.dot(m[5] - m[0], u_c1h))
    dq_c2h = float(np.dot(m[5] - m[6], u_c2h))
    u_o2h2 = (coords_ang[4] - coords_ang[2]) / max(dist_a(coords_ang, 2, 4), 1e-12)
    u_o3h2 = (coords_ang[4] - coords_ang[7]) / max(dist_a(coords_ang, 7, 4), 1e-12)
    dq_o2h2 = float(np.dot(m[4] - m[2], u_o2h2))
    dq_o3h2 = float(np.dot(m[4] - m[7], u_o3h2))
    h2_frac = float(np.sum(m[4] ** 2))
    anti_corr = (dq_c1h * dq_c2h) < 0.0
    # Concerted PT check: O2-H2 stretches while O3-H2 contracts synchronously with hydride motion
    pt_anti_corr = (dq_o2h2 * dq_o3h2) < 0.0
    pt_in_phase = bool(pt_anti_corr and ((dq_c1h * dq_o2h2) > 0.0) and abs(dq_o2h2) >= 0.05)
    is_hydride = bool(anti_corr and h_frac >= 0.25 and h_proj >= 0.55)
    return {
        "is_hydride_shuttle": is_hydride,
        "Ht_disp_norm_sq_fraction": round(h_frac, 4),
        "Ht_alignment_with_C1_C2": round(h_proj, 4),
        "dq_C1_Ht": round(dq_c1h, 4),
        "dq_C2_Ht": round(dq_c2h, 4),
        "opposite_sign_C1H_C2H": bool(anti_corr),
        "H2_disp_norm_sq_fraction": round(h2_frac, 4),
        "dq_O2_H2": round(dq_o2h2, 4),
        "dq_O3_H2": round(dq_o3h2, 4),
        "O2_H2_stretch_amp": round(abs(dq_o2h2), 4),
        "pt_opposite_sign_O2H_O3H": bool(pt_anti_corr),
        "concerted_pt_coupled_to_hydride": pt_in_phase,
        "O2_H2_dist_A": d["O2_H2"],
        "O3_H2_dist_A": d["O3_H2"],
        "O2_O3_dist_A": d["O2_O3"],
        "O1_O3_dist_A": d["O1_O3"],
        "C1_Ht_dist_A": d["C1_Ht"],
        "C2_Ht_dist_A": d["C2_Ht"],
        "C1_Ht_C2_angle_deg": d["C1_Ht_C2_deg"],
        "O2_H2_O3_angle_deg": d["O2_H2_O3_deg"],
        "O2_C1_C2_O3_dihedral_deg": d["O2_C1_C2_O3_deg"],
        "O1_C1_O2_H2_dihedral_deg": d["O1_C1_O2_H2_deg"],
        "C1_O1_dist_A": d["C1_O1"],
        "C1_O2_dist_A": d["C1_O2"],
        "C2_O3_dist_A": d["C2_O3"],
    }


def eckart_kappa(V1_kcal: float, V2_kcal: float, nu_imag_abs_cm1: float, T_K: float) -> Tuple[float, float]:
    u = H_SI * C_CMS * abs(nu_imag_abs_cm1) / (KB_SI * T_K)
    kappa_w = 1.0 + (u * u) / 24.0
    if V1_kcal <= 0.5 or V2_kcal <= 0.5 or nu_imag_abs_cm1 <= 1.0:
        return float(kappa_w), float("nan")
    kbt_kcal = R_KCAL_MOL_K * T_K
    v1 = V1_kcal / kbt_kcal
    v2 = V2_kcal / kbt_kcal
    hnu = u
    s1 = math.sqrt(v1)
    s2 = math.sqrt(v2)
    c_scale = 2.0 * s1 * s2 / ((s1 + s2) * hnu)
    d2 = (2.0 * s1 * s2 / hnu) ** 2 - 0.25

    def log_cosh(x: float) -> float:
        ax = abs(x)
        return (ax - math.log(2.0)) if ax > 50.0 else math.log(math.cosh(ax))

    if d2 >= 0.0:
        delta = 2.0 * math.pi * math.sqrt(d2)
        delta_is_real = True
    else:
        delta = 2.0 * math.pi * math.sqrt(-d2)
        delta_is_real = False

    xi_0 = max(0.0, v1 - v2)
    xi_max = v1 + 25.0
    nodes, weights = np.polynomial.legendre.leggauss(64)

    def integrand(xi: float) -> float:
        if xi <= xi_0:
            return 0.0
        a = 2.0 * math.pi * c_scale * math.sqrt(xi)
        b = 2.0 * math.pi * c_scale * math.sqrt(max(0.0, xi - (v1 - v2)))
        apb = a + b
        amb = abs(a - b)
        if delta_is_real:
            lnum = log_cosh(apb) + math.log(max(1e-300, 1.0 - math.exp(log_cosh(amb) - log_cosh(apb))))
            mden = max(log_cosh(apb), log_cosh(delta))
            lden = mden + math.log(math.exp(log_cosh(apb) - mden) + math.exp(log_cosh(delta) - mden))
            p = math.exp(lnum - lden)
        else:
            num = math.cosh(apb) - math.cosh(amb) if apb < 50.0 else math.exp(apb - math.log(2.0))
            den = (math.cosh(apb) + math.cos(delta)) if apb < 50.0 else math.exp(apb - math.log(2.0))
            p = num / den if den > 0.0 else 0.0
        expo = v1 - xi
        if expo > 500.0:
            return 0.0
        return p * math.exp(expo)

    total = 0.0
    for lo, hi in [(xi_0, v1), (v1, xi_max)]:
        if hi <= lo:
            continue
        mid = 0.5 * (hi + lo)
        half = 0.5 * (hi - lo)
        for t, w in zip(nodes, weights):
            total += half * float(w) * integrand(mid + half * float(t))
    return float(kappa_w), float(total)


def eyring_kinetics(
    dG_act_kcal: float,
    V1_zpe_kcal: float,
    V2_zpe_kcal: float,
    nu_imag_cm1: float,
    T_K: float,
    molecularity: int,
) -> Dict[str, Any]:
    kbt_over_h = (KB_SI * T_K) / H_SI
    k_tst = kbt_over_h * math.exp(-dG_act_kcal / (R_KCAL_MOL_K * T_K))
    kw, ke = eckart_kappa(V1_zpe_kcal, V2_zpe_kcal, abs(nu_imag_cm1), T_K)
    model, kp, brk, note = qc.choose_primary_tunneling(abs(nu_imag_cm1), kw, ke)
    k_tun = kp * k_tst
    k_eff = qc.diffusion_capped_rate(k_tun, T_K=T_K, molecularity=molecularity)
    return {
        "T_K": float(T_K),
        "molecularity": int(molecularity),
        "dG_act_kcal_mol": round(float(dG_act_kcal), 4),
        "kappa_wigner": round(float(kw), 4),
        "kappa_eckart": round(float(ke), 4) if math.isfinite(ke) else None,
        "primary_tunneling_model": model,
        "kappa_primary": round(float(kp), 4),
        "eckart_breakdown": bool(brk),
        "eckart_note": note,
        "k_TST": k_tst,
        "k_tun": k_tun,
        "k_eff": k_eff,
        "units": "s^-1" if molecularity == 1 else "M^-1 s^-1",
    }


def bofill_update(H: np.ndarray, dx: np.ndarray, dg: np.ndarray) -> np.ndarray:
    dx = dx.reshape(-1)
    dg = dg.reshape(-1)
    dx2 = float(np.dot(dx, dx))
    if dx2 < 1e-12:
        return H
    y = dg - H @ dx
    y2 = float(np.dot(y, y))
    ydx = float(np.dot(y, dx))
    dH_p = (np.outer(y, dx) + np.outer(dx, y)) / dx2 - (ydx / (dx2 * dx2)) * np.outer(dx, dx)
    if y2 > 1e-16 and abs(ydx) > 1e-10:
        phi = max(0.0, min(1.0, (ydx * ydx) / (y2 * dx2)))
        dH = phi * (np.outer(y, y) / ydx) + (1.0 - phi) * dH_p
    else:
        dH = dH_p
    H_new = H + dH
    return 0.5 * (H_new + H_new.T)


def baker_prfo_step(
    symbols: Sequence[str],
    coords_bohr: np.ndarray,
    grad_bohr: np.ndarray,
    hess_bohr: np.ndarray,
    prev_follow_vec: Optional[np.ndarray] = None,
    trust_radius_bohr: float = 0.22,
    max_atom_step_bohr: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    n = coords_bohr.shape[0]
    dim = 3 * n
    Q_tr = build_tr_basis_bohr(symbols, coords_bohr)
    P = np.eye(dim) - Q_tr @ Q_tr.T
    evals_p, evecs_p = np.linalg.eigh(P)
    U_int = evecs_p[:, evals_p > 0.5]
    H_int = 0.5 * (U_int.T @ hess_bohr @ U_int + (U_int.T @ hess_bohr @ U_int).T)
    g_int = U_int.T @ grad_bohr.reshape(-1)
    evals, evecs = np.linalg.eigh(H_int)
    F = evecs.T @ g_int
    n_neg = int(np.sum(evals < -1e-4))
    if prev_follow_vec is not None:
        cart_modes = U_int @ evecs
        overlaps = np.abs(cart_modes.T @ prev_follow_vec.reshape(-1))
        follow_idx = int(np.argmax(overlaps))
        best_ov = float(overlaps[follow_idx])
        if best_ov < 0.35:
            follow_idx = 0
    else:
        follow_idx = 0
        best_ov = 1.0
    b_k = float(evals[follow_idx])
    f_k = float(F[follow_idx])
    w_max = np.linalg.eigvalsh(np.array([[b_k, f_k], [f_k, 0.0]], dtype=float))
    lam_p = float(w_max[-1])
    denom_p = b_k - lam_p
    mode_cap = max(0.10, min(0.20, trust_radius_bohr))
    dx_k = -np.sign(f_k) * min(0.05, trust_radius_bohr) if abs(denom_p) < 1e-10 and f_k != 0 else (0.0 if abs(denom_p) < 1e-10 else float(np.clip(-f_k / denom_p, -mode_cap, mode_cap)))
    other_idx = [i for i in range(len(evals)) if i != follow_idx]
    b_o = evals[other_idx]
    f_o = F[other_idx]
    m_o = len(other_idx)
    M_min = np.zeros((m_o + 1, m_o + 1), dtype=float)
    M_min[:m_o, :m_o] = np.diag(b_o)
    M_min[:m_o, m_o] = f_o
    M_min[m_o, :m_o] = f_o
    lam_n = float(np.linalg.eigvalsh(M_min)[0])
    dx_mode = np.zeros(len(evals), dtype=float)
    dx_mode[follow_idx] = dx_k
    for j_loc, j in enumerate(other_idx):
        denom = float(b_o[j_loc]) - lam_n
        dx_mode[j] = 0.0 if abs(denom) < 1e-10 else float(np.clip(-float(f_o[j_loc]) / denom, -mode_cap, mode_cap))
    dx_cart = U_int @ (evecs @ dx_mode)
    step_norm = float(np.linalg.norm(dx_cart))
    max_atom = float(np.max(np.linalg.norm(dx_cart.reshape(n, 3), axis=1)))
    scale = 1.0
    if step_norm > trust_radius_bohr:
        scale = min(scale, trust_radius_bohr / step_norm)
    if max_atom * scale > max_atom_step_bohr:
        scale = min(scale, max_atom_step_bohr / max_atom)
    dx_cart = dx_cart * scale
    dx_int_sc = U_int.T @ dx_cart
    de_pred_ha = float(np.dot(g_int, dx_int_sc) + 0.5 * np.dot(dx_int_sc, H_int @ dx_int_sc))
    follow_vec = U_int @ evecs[:, follow_idx]
    follow_vec = follow_vec / float(np.linalg.norm(follow_vec))
    info = {
        "n_neg_evals_hess": n_neg,
        "follow_idx": follow_idx,
        "follow_eval_ha_bohr2": round(b_k, 6),
        "lowest3_evals": [round(float(x), 6) for x in evals[:3]],
        "follow_overlap": round(best_ov, 4),
        "raw_step_norm_bohr": round(step_norm, 5),
        "scale": round(scale, 4),
        "max_atom_step_A": round(float(np.max(np.linalg.norm(dx_cart.reshape(n, 3), axis=1))) * BOHR_TO_ANG, 5),
        "dE_pred_ha": de_pred_ha,
    }
    return dx_cart.reshape(n, 3), follow_vec, info


def build_rhf_pcm_mf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = "3-21++G",
    charge: int = -1,
    spin: int = 0,
    eps: float = EPS_298,
    lebedev_order: int = 11,
    conv_tol: float = 1e-8,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    mol = qc.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)
    mol.max_memory = 3000
    mf = scf.RHF(mol)
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = 140
    mf.verbose = 0
    mf = mf.PCM()
    mf.with_solvent.method = "IEF-PCM"
    mf.with_solvent.eps = float(eps)
    mf.with_solvent.lebedev_order = int(lebedev_order)
    mf.with_solvent.verbose = 0
    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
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
    return mf


def dft_eval_e_g(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = "def2-SVPD",
    charge: int = -1,
    spin: int = 0,
    eps: float = EPS_298,
    grid_level: int = OPT_GRID,
    lebedev_order: int = LEB_ORDER,
    conv_tol: float = 1e-9,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray, Any, float]:
    t0 = time.time()
    mf = qc.build_df_solvent_mf(
        symbols, coords_ang, xc="B3LYP", basis=basis, charge=charge, spin=spin,
        solvent_model="IEF-PCM", eps=eps, conv_tol=conv_tol,
        grid_level=grid_level, lebedev_order=lebedev_order, dm0=dm0,
    )
    if not mf.converged and dm0 is not None:
        mf = qc.build_df_solvent_mf(
            symbols, coords_ang, xc="B3LYP", basis=basis, charge=charge, spin=spin,
            solvent_model="IEF-PCM", eps=eps, conv_tol=conv_tol,
            grid_level=grid_level, lebedev_order=lebedev_order, dm0=None,
        )
    if not mf.converged:
        raise RuntimeError(f"DF-B3LYP/{basis} SCF failed to converge (q={charge}, eps={eps})")
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
    return float(mf.e_tot), grad, mf.make_rdm1(), mf, time.time() - t0


class PySCFPCMCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        basis: str = "def2-SVPD",
        charge: int = -1,
        spin: int = 0,
        eps: float = EPS_298,
        grid_level: int = OPT_GRID,
        lebedev_order: int = LEB_ORDER,
        conv_tol: float = 1e-9,
    ) -> None:
        super().__init__()
        self.basis = basis
        self.charge = charge
        self.spin = spin
        self.eps = eps
        self.grid_level = grid_level
        self.lebedev_order = lebedev_order
        self.conv_tol = conv_tol
        self.dm0: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.eval_count = 0

    def calculate(self, atoms: Atoms = None, properties: List[str] = None, system_changes: List[str] = all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        syms = atoms.get_chemical_symbols()
        pos = np.asarray(atoms.get_positions(), dtype=float)
        e_ha, g_bohr, dm, mf, _ = dft_eval_e_g(
            syms, pos, basis=self.basis, charge=self.charge, spin=self.spin,
            eps=self.eps, grid_level=self.grid_level, lebedev_order=self.lebedev_order,
            conv_tol=self.conv_tol, dm0=self.dm0,
        )
        self.dm0 = dm
        self.last_mf = mf
        self.eval_count += 1
        self.results["energy"] = e_ha * (HA_TO_KCAL / 23.06054783061903)
        self.results["forces"] = -g_bohr * HA_BOHR_TO_EV_A


def build_syn_candidates_from_anti() -> List[Tuple[str, np.ndarray]]:
    """Rotate H2 around C1-O2 and acceptor CH2O around C1-C2 from anti TS_R09."""
    anti = load_json(ANTI_TS_META)
    base = np.asarray(anti["coords_ang"], dtype=float)
    base = base - qc.center_of_mass_ang(SYMBOLS, base)
    candidates: List[Tuple[str, np.ndarray]] = []

    def make_syn(
        label: str,
        target_o2_c1_c2_o3_deg: float,
        bend_deg: float = 0.0,
        h2_offset_deg: float = 0.0,
        pull_c1c2_A: float = 0.0,
    ) -> Optional[Tuple[str, np.ndarray]]:
        c = base.copy()
        # Rotate acceptor O3, H3, H4 around C1->C2 axis to set O2-C1-C2-O3 dihedral
        cur_dih = dihedral_deg(c[2], c[0], c[6], c[7])
        delta_rad = math.radians(target_o2_c1_c2_o3_deg - cur_dih)
        axis_c1c2 = c[6] - c[0]
        for idx in (7, 8, 9):
            c[idx] = rodrigues_rotate(c[idx], c[6], axis_c1c2, delta_rad)
        # Optional bend of acceptor (6,7,8,9) toward O2 around axis perpendicular to (C1-Ht-C2, C1-O2)
        if abs(bend_deg) > 1e-6:
            v_c1c2 = (c[6] - c[0]) / np.linalg.norm(c[6] - c[0])
            v_c1o2 = (c[2] - c[0]) / np.linalg.norm(c[2] - c[0])
            perp = np.cross(v_c1c2, v_c1o2)
            pn = float(np.linalg.norm(perp))
            if pn > 1e-6:
                perp = perp / pn
                # Move C2 slightly toward O2 side by rotating C2,O3,H3,H4 around Ht
                ang = math.radians(bend_deg)
                # Ensure rotation moves C2 closer to O2
                t_pos = rodrigues_rotate(c[6], c[5], perp, ang)
                t_neg = rodrigues_rotate(c[6], c[5], perp, -ang)
                sgn = 1.0 if np.linalg.norm(t_pos - c[2]) < np.linalg.norm(t_neg - c[2]) else -1.0
                for idx in (6, 7, 8, 9):
                    c[idx] = rodrigues_rotate(c[idx], c[5], perp, sgn * ang)
        # Optional slight shift of acceptor along C1->C2
        if abs(pull_c1c2_A) > 1e-6:
            u = (c[6] - c[0]) / np.linalg.norm(c[6] - c[0])
            for idx in (6, 7, 8, 9):
                c[idx] = c[idx] + pull_c1c2_A * u
        # Orient H2 around C1->O2 axis to minimize d(H2, O3), then add h2_offset_deg
        axis_c1o2 = c[2] - c[0]
        best_a = 0.0
        best_d = 1e9
        for deg in range(0, 360, 5):
            pt = rodrigues_rotate(c[4], c[2], axis_c1o2, math.radians(deg))
            d_o3 = float(np.linalg.norm(pt - c[7]))
            if d_o3 < best_d:
                best_d = d_o3
                best_a = float(deg)
        c[4] = rodrigues_rotate(c[4], c[2], axis_c1o2, math.radians(best_a + h2_offset_deg))
        # Reject atomic clashes
        for i in range(len(SYMBOLS)):
            for j in range(i + 1, len(SYMBOLS)):
                if dist_a(c, i, j) < 0.90:
                    return None
        c = c - qc.center_of_mass_ang(SYMBOLS, c)
        return (label, c)

    specs = [
        ("dih0_b0", 0.0, 0.0, 0.0, 0.0),
        ("dih0_b12", 0.0, 12.0, 0.0, 0.0),
        ("dih0_b20", 0.0, 20.0, 0.0, 0.0),
        ("dih25_b12", 25.0, 12.0, 0.0, 0.0),
        ("dihm25_b12", -25.0, 12.0, 0.0, 0.0),
        ("dih15_b18_p", 15.0, 18.0, 0.0, -0.08),
        ("dihm15_b18_p", -15.0, 18.0, 0.0, -0.08),
        ("dih0_b25_h10", 0.0, 25.0, 10.0, -0.05),
        ("dih40_b15", 40.0, 15.0, 0.0, 0.0),
        ("dihm40_b15", -40.0, 15.0, 0.0, 0.0),
    ]
    for sp in specs:
        res = make_syn(*sp)
        if res is not None:
            candidates.append(res)
    return candidates


def run_baker_prfo(
    label: str,
    symbols: Sequence[str],
    coords_init_ang: np.ndarray,
    eval_fn: Any,
    hess_fn: Any,
    hess_init_2d: Optional[np.ndarray] = None,
    max_steps: int = 20,
    fmax_ev_a: float = TARGET_FMAX_TS,
    trust_init: float = 0.20,
    ckpt_path: Optional[Path] = None,
    follow_vec_init: Optional[np.ndarray] = None,
    refresh_hess_every: int = 0,
    wall_budget_s: float = 420.0,
    resume_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    t_start = time.time()
    coords_bohr = np.asarray(coords_init_ang, dtype=float) * ANG_TO_BOHR
    dm0 = None
    history: List[Dict[str, Any]] = list(resume_history) if resume_history else []
    step_offset = len(history)

    e_ha, grad_2d, dm0, scf_s = eval_fn(coords_bohr * BOHR_TO_ANG, dm0)
    grad_vec = grad_2d.reshape(-1)
    maxf, rmsf = force_metrics(grad_2d)
    maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A

    if hess_init_2d is not None:
        H = 0.5 * (hess_init_2d + hess_init_2d.T)
        hess_source = "provided_init"
    else:
        log(f"[{label}] Computing exact initial Hessian...")
        H, hs = hess_fn(coords_bohr * BOHR_TO_ANG, dm0)
        hess_source = f"exact_step0_{hs:.1f}s"

    follow_vec = follow_vec_init
    trust = float(trust_init)
    converged = (maxf <= fmax_ev_a)
    d0 = cannizzaro_distances(coords_bohr * BOHR_TO_ANG)
    log(
        f"[{label}] P-RFO start: E={e_ha:.7f} maxF={maxf:.5f} eV/A (comp={maxf_comp:.5f}) "
        f"O3H2={d0['O3_H2']:.3f} O2O3={d0['O2_O3']:.3f} dCH=({d0['C1_Ht']:.3f},{d0['C2_Ht']:.3f}) "
        f"ang={d0['C1_Ht_C2_deg']:.1f} eval={scf_s:.1f}s H={hess_source}"
    )

    for loc in range(max_steps):
        if converged:
            break
        if time.time() - t_start > wall_budget_s:
            log(f"[{label}] Wall budget {wall_budget_s:.0f}s reached after {loc} steps; checkpointing.")
            break
        if loc > 0 and refresh_hess_every > 0 and (loc % refresh_hess_every == 0):
            log(f"[{label}] Step {step_offset + loc}: refreshing exact Hessian...")
            H, hs = hess_fn(coords_bohr * BOHR_TO_ANG, dm0)
            log(f"[{label}] Exact Hessian refresh done in {hs:.1f}s")

        dx_3d, follow_vec, sinfo = baker_prfo_step(
            symbols, coords_bohr, grad_vec, H,
            prev_follow_vec=follow_vec,
            trust_radius_bohr=trust,
            max_atom_step_bohr=min(0.26, trust * 1.15),
        )
        prev_coords_bohr = coords_bohr.copy()
        prev_grad_vec = grad_vec.copy()
        prev_e_ha = e_ha

        coords_bohr = coords_bohr + dx_3d
        # Recenter COM gently (zero internal deformation)
        c_ang = coords_bohr * BOHR_TO_ANG
        c_ang = c_ang - qc.center_of_mass_ang(symbols, c_ang)
        coords_bohr = c_ang * ANG_TO_BOHR

        e_ha, grad_2d, dm0, eval_s = eval_fn(c_ang, dm0)
        grad_vec = grad_2d.reshape(-1)
        maxf, rmsf = force_metrics(grad_2d)
        maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A

        dx_vec = (coords_bohr - prev_coords_bohr).reshape(-1)
        dg_vec = grad_vec - prev_grad_vec
        H = bofill_update(H, dx_vec, dg_vec)

        de_act = e_ha - prev_e_ha
        de_pred = sinfo["dE_pred_ha"]
        ratio = (de_act / de_pred) if abs(de_pred) > 1e-6 else 1.0
        if (0.5 <= ratio <= 1.8) and (sinfo["scale"] < 1.0):
            trust = min(0.28, trust * 1.25)
        elif (ratio < 0.0 or ratio > 3.0) and maxf > 0.03:
            trust = max(0.06, trust * 0.65)

        d_now = cannizzaro_distances(c_ang)
        rec = {
            "step": step_offset + loc + 1,
            "E_ha": round(e_ha, 8),
            "dE_ha": round(de_act, 8),
            "maxF_eV_A": round(maxf, 6),
            "maxF_comp_eV_A": round(maxf_comp, 6),
            "rmsF_eV_A": round(rmsf, 6),
            "trust_bohr": round(trust, 4),
            "ratio_act_pred": round(ratio, 3),
            "eval_s": round(eval_s, 2),
            **d_now,
            **sinfo,
        }
        history.append(rec)
        log(
            f"[{label}] step {rec['step']:02d}: E={e_ha:.7f} maxF={maxf:.5f} (comp={maxf_comp:.5f}) "
            f"nNeg={sinfo['n_neg_evals_hess']} eval={sinfo['follow_eval_ha_bohr2']:+.4f} "
            f"dCH=({d_now['C1_Ht']:.3f},{d_now['C2_Ht']:.3f}) O3H2={d_now['O3_H2']:.3f} O2H2={d_now['O2_H2']:.3f} "
            f"trust={trust:.3f} {eval_s:.1f}s"
        )
        converged = (maxf <= fmax_ev_a)
        if ckpt_path is not None:
            save_json(ckpt_path, {
                "label": label,
                "symbols": list(symbols),
                "coords_ang": c_ang.tolist(),
                "E_ha": e_ha,
                "maxF_eV_A": maxf,
                "maxF_comp_eV_A": maxf_comp,
                "converged": bool(converged),
                "steps": len(history),
                "trust_bohr": trust,
                "H_2d": H.tolist(),
                "follow_vec": follow_vec.tolist() if follow_vec is not None else None,
                "history": history,
            })
        if converged:
            break

    return {
        "converged": bool(converged),
        "steps": len(history),
        "coords_ang": coords_bohr * BOHR_TO_ANG,
        "E_ha": float(e_ha),
        "maxF_eV_A": float(maxf),
        "maxF_comp_eV_A": float(maxf_comp),
        "history": history,
        "H_final_2d": H,
        "follow_vec": follow_vec,
        "dm0": dm0,
        "wall_s": round(time.time() - t_start, 2),
    }


def phase_seed() -> Dict[str, Any]:
    t0 = time.time()
    cands = build_syn_candidates_from_anti()

    def rhf_eval(c_ang: np.ndarray, dm0_in: Any):
        ts = time.time()
        mf = build_rhf_pcm_mf(SYMBOLS, c_ang, basis="3-21++G", charge=-1, spin=0, eps=EPS_298, lebedev_order=11, conv_tol=1e-8, dm0=dm0_in)
        if not mf.converged:
            mf = build_rhf_pcm_mf(SYMBOLS, c_ang, basis="3-21++G", charge=-1, spin=0, eps=EPS_298, lebedev_order=11, conv_tol=1e-8, dm0=None)
        if not mf.converged:
            raise RuntimeError("RHF/3-21++G SCF failed")
        g = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
        return float(mf.e_tot), g, mf.make_rdm1(), time.time() - ts

    def rhf_hess(c_ang: np.ndarray, dm0_in: Any):
        ts = time.time()
        mf = build_rhf_pcm_mf(SYMBOLS, c_ang, basis="3-21++G", charge=-1, spin=0, eps=EPS_298, lebedev_order=11, conv_tol=1e-8, dm0=dm0_in)
        h4 = qc.hess_2d_to_4d(mf.Hessian().kernel(), len(SYMBOLS))
        return qc.hess_4d_to_2d(h4), time.time() - ts

    # Directly optimize the winning syn/cyclic basin (dih0_b25_h10) discovered in RHF screening
    cands = [c for c in cands if c[0] == "dih0_b25_h10"] or cands[:1]
    lbl, c_init = cands[0]
    log(f"[SEED-prfo] Optimizing winning syn/cyclic seed {lbl} at RHF/3-21++G IEF-PCM(eps=78.4, leb=11)...")
    h0_2d, hs0 = rhf_hess(c_init, None)
    mol_r = qc.build_pyscf_mol(SYMBOLS, c_init, basis="3-21++G", charge=-1, spin=0)
    har0 = harmonic_analysis_sorted(mol_r, qc.hess_2d_to_4d(h0_2d, len(SYMBOLS)), imag_thresh_cm1=-10.0)
    fvec0 = har0["imag_mode_cart"].reshape(-1) if har0["imag_mode_cart"] is not None else None
    hdiag0 = hydride_and_pt_diagnostics(SYMBOLS, c_init, har0["imag_mode_cart"])
    log(
        f"[SEED-prfo] {lbl} init H ({hs0:.1f}s): N_imag={har0['n_imag']} imag={har0['freqs_imag_cm1']} "
        f"hydride={hdiag0['is_hydride_shuttle']} O3H2={hdiag0['O3_H2_dist_A']} O2O3={hdiag0['O2_O3_dist_A']}"
    )
    rhf_ckpt = CKPT_DIR / "exp24_s1_r09syn_seed_rhf_prfo.json"
    res = run_baker_prfo(
        f"R09syn_RHF_{lbl}", SYMBOLS, c_init, rhf_eval, rhf_hess,
        hess_init_2d=h0_2d, max_steps=16, fmax_ev_a=0.015, trust_init=0.22,
        ckpt_path=rhf_ckpt, follow_vec_init=fvec0, refresh_hess_every=0, wall_budget_s=200.0,
    )
    c_fin = res["coords_ang"]
    # Pick the lowest-energy / lowest-force step in the nNeg=1 cyclic basin if final step slightly overshot
    hist = res["history"]
    h_fin = res["H_final_2d"]
    fvec_fin = res["follow_vec"]
    d_fin = cannizzaro_distances(c_fin)
    is_syn = bool(d_fin["O3_H2"] <= 2.95)
    payload = {
        "label": "exp24_s1_r09syn_seed",
        "note": "RHF/3-21++G diffuse seed ONLY — zero RHF energies enter thermodynamics or barriers.",
        "basis": "3-21++G",
        "selected_candidate": lbl,
        "converged_rhf": bool(res["converged"]),
        "maxF_eV_A": round(res["maxF_eV_A"], 6),
        "is_syn_hbond": is_syn,
        "steps": res["steps"],
        "init_n_imag": har0["n_imag"],
        "init_freqs_imag_cm1": har0["freqs_imag_cm1"],
        "final_distances_A": d_fin,
        "symbols": SYMBOLS,
        "coords_ang": c_fin.tolist(),
        "seed_hess_2d": (0.85 * h_fin).tolist(),
        "seed_follow_vec": fvec_fin.tolist() if fvec_fin is not None else None,
        "history": hist,
        "seed_wall_s": round(time.time() - t0, 2),
    }
    save_json(SEED_CKPT, payload)
    log(
        f"[SEED-DONE] {lbl} ({payload['seed_wall_s']:.1f}s): conv={res['converged']} steps={res['steps']} "
        f"maxF={res['maxF_eV_A']:.5f} O3H2={d_fin['O3_H2']:.3f} O2H2={d_fin['O2_H2']:.3f} "
        f"O2O3={d_fin['O2_O3']:.3f} dCH=({d_fin['C1_Ht']:.3f},{d_fin['C2_Ht']:.3f}) "
        f"ang={d_fin['C1_Ht_C2_deg']:.1f}"
    )
    return payload


def _dft_ts_eval(c_ang: np.ndarray, dm0_in: Any):
    e, g, dm, _, dt = dft_eval_e_g(
        SYMBOLS, c_ang, basis="def2-SVPD", charge=-1, spin=0,
        eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-8, dm0=dm0_in,
    )
    return e, g, dm, dt


def _dft_ts_hess(c_ang: np.ndarray, dm0_in: Any):
    t0 = time.time()
    mf = qc.build_df_solvent_mf(
        SYMBOLS, c_ang, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
        solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9, grid_level=OPT_GRID,
        lebedev_order=LEB_ORDER, dm0=dm0_in,
    )
    if not mf.converged:
        raise RuntimeError("DF-B3LYP/def2-SVPD SCF failed before Hessian")
    h4 = qc.hess_2d_to_4d(mf.Hessian().kernel(), len(SYMBOLS))
    return qc.hess_4d_to_2d(h4), time.time() - t0


def phase_prfo(max_steps: int, wall_budget_s: float, refresh_hess_0: bool, refresh_hess_every: int) -> Dict[str, Any]:
    prev = load_json_if_exists(PRFO_CKPT)
    if prev and prev.get("converged"):
        log(f"[PRFO] Already converged at maxF={prev['maxF_eV_A']:.5f} eV/A; reusing {PRFO_CKPT.name}.")
        return prev
    if prev and prev.get("coords_ang") is not None:
        log(f"[PRFO] Resuming from {PRFO_CKPT.name} (step={prev['steps']}, maxF={prev['maxF_eV_A']:.5f})...")
        c_init = np.asarray(prev["coords_ang"], dtype=float)
        h_init = None if refresh_hess_0 else (np.asarray(prev["H_2d"], dtype=float) if prev.get("H_2d") is not None else None)
        fvec = np.asarray(prev["follow_vec"], dtype=float) if prev.get("follow_vec") is not None else None
        trust0 = float(prev.get("trust_bohr", 0.16))
        hist0 = list(prev.get("history", []))
    else:
        seed = load_json(SEED_CKPT)
        c_init = np.asarray(seed["coords_ang"], dtype=float)
        h_init = None if refresh_hess_0 else np.asarray(seed["seed_hess_2d"], dtype=float)
        fvec = np.asarray(seed["seed_follow_vec"], dtype=float) if seed.get("seed_follow_vec") is not None else None
        trust0 = 0.20
        hist0 = []
    res = run_baker_prfo(
        "R09syn_SVPD", SYMBOLS, c_init, _dft_ts_eval, _dft_ts_hess,
        hess_init_2d=h_init, max_steps=max_steps, fmax_ev_a=TARGET_FMAX_TS,
        trust_init=trust0, ckpt_path=PRFO_CKPT, follow_vec_init=fvec,
        refresh_hess_every=refresh_hess_every, wall_budget_s=wall_budget_s, resume_history=hist0,
    )
    return {k: v for k, v in res.items() if k not in ("coords_ang", "H_final_2d", "follow_vec", "dm0")}


def phase_hess() -> Dict[str, Any]:
    t0 = time.time()
    prfo = load_json(PRFO_CKPT)
    c_ang = np.asarray(prfo["coords_ang"], dtype=float)
    c_ang = c_ang - qc.center_of_mass_ang(SYMBOLS, c_ang)
    opt_basis, sp_basis = qc.choose_basis_for_charge(-1)
    assert opt_basis == "def2-SVPD" and sp_basis == "def2-TZVPD"

    e_opt, g_opt, dm0, mf, ev_s = dft_eval_e_g(
        SYMBOLS, c_ang, basis=opt_basis, charge=-1, spin=0,
        eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
    )
    max_f, rms_f = force_metrics(g_opt)
    max_f_comp = float(np.max(np.abs(g_opt))) * HA_BOHR_TO_EV_A
    dip_opt, dip_vec_opt = qc.com_dipole_debye(mf, SYMBOLS, c_ang)
    log(f"[TS-HESS] SCF+grad at conv_tol=1e-9 ({ev_s:.1f}s): E={e_opt:.8f} maxF={max_f:.6f} eV/A dip={dip_opt:.3f} D")

    th0 = time.time()
    hess_4d = qc.hess_2d_to_4d(mf.Hessian().kernel(), len(SYMBOLS))
    hess_s = time.time() - th0
    mol = qc.build_pyscf_mol(SYMBOLS, c_ang, basis=opt_basis, charge=-1, spin=0)
    har = harmonic_analysis_sorted(mol, hess_4d, imag_thresh_cm1=-0.5)
    diag = hydride_and_pt_diagnostics(SYMBOLS, c_ang, har["imag_mode_cart"])
    native_298 = qc.native_pyscf_thermo_summary(SYMBOLS, c_ang, e_opt, hess_4d, basis=opt_basis, charge=-1, spin=0, T_K=298.15)

    nu_star = float(har["freqs_imag_cm1"][0]) if har["freqs_imag_cm1"] else 0.0
    ts_verified = bool(
        har["n_imag"] == 1
        and abs(nu_star) >= 50.0
        and max_f <= TARGET_FMAX_TS
        and diag["is_hydride_shuttle"]
    )
    save_json(TS_HESS_CKPT, {
        "name": "TS_R09_cannizzaro_OH_syn",
        "basis_opt": opt_basis,
        "charge": -1,
        "spin": 0,
        "symbols": SYMBOLS,
        "coords_ang": c_ang.tolist(),
        "E_opt_ha": e_opt,
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "hess_4d": hess_4d.tolist(),
        "hess_wall_s": round(hess_s, 2),
    })
    meta = {
        "name": "TS_R09_cannizzaro_OH_syn",
        "reaction": "CH2(OH)O- + CH2O -> HCOOH + CH3O- (test syn/cyclic concerted PT to HCOO- + CH3OH)",
        "conformer": "syn_cyclic_O2H2_O3",
        "formula_counts": formula_counts(SYMBOLS),
        "n_atoms": len(SYMBOLS),
        "charge": -1,
        "spin": 0,
        "symbols": SYMBOLS,
        "coords_ang": c_ang.tolist(),
        "xyz_ang": format_xyz(SYMBOLS, c_ang, f"TS_R09_cannizzaro_OH_syn q=-1 def2-SVPD N_imag={har['n_imag']} nu={nu_star:.2f}"),
        "basis_tier": "svpd_tzvpd",
        "basis_opt": opt_basis,
        "basis_sp_primary": sp_basis,
        "method_opt_hess": "DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb=17, grid=2, def2-universal-jkfit)",
        "symmetry_pyscf_flag": False,
        "dipole_origin": "center_of_mass",
        "opt_converged": bool(prfo.get("converged", False)),
        "opt_steps": int(prfo.get("steps", 0)),
        "max_force_eV_A": round(max_f, 6),
        "max_force_comp_eV_A": round(max_f_comp, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "ts_verified": ts_verified,
        "E_opt_ha": e_opt,
        "E_svpd_ha": e_opt,
        "dipole_opt_com_debye": round(dip_opt, 4),
        "dipole_opt_com_vec_debye": dip_vec_opt,
        "n_imag": har["n_imag"],
        "n_imag_all_neg": har["n_imag_all_neg"],
        "n_real_modes": har["n_real_modes"],
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "nu_imag_cm1": nu_star,
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "freqs_real_max3_cm1": har["freqs_real_cm1"][-3:],
        "freq_cm1_real": har["freqs_real_cm1"],
        "freq_au_real": har["freq_au_real"],
        "imag_mode_cart": har["imag_mode_cart"].tolist() if har["imag_mode_cart"] is not None else None,
        "hydride_and_pt_diagnostics": diag,
        "native_pyscf_thermo_check_298K": native_298,
        "hess_wall_s": round(hess_s, 2),
        "total_wall_s": round(time.time() - t0, 2),
    }
    save_json(TS_META_CKPT, meta)
    log(
        f"[TS-HESS DONE] ({hess_s:.1f}s) ts_verified={ts_verified} N_imag={har['n_imag']} nu={nu_star:.2f} "
        f"maxF={max_f:.5f} hydride={diag['is_hydride_shuttle']} (Ht_frac={diag['Ht_disp_norm_sq_fraction']}, "
        f"align={diag['Ht_alignment_with_C1_C2']}) pt_coupled={diag['concerted_pt_coupled_to_hydride']} "
        f"O3H2={diag['O3_H2_dist_A']:.3f} O2H2={diag['O2_H2_dist_A']:.3f} O2O3={diag['O2_O3_dist_A']:.3f}"
    )
    return meta


def phase_hess_split(target: str, part: str, update_prfo_h: bool = False) -> Dict[str, Any]:
    """Exact machine-precision split of PCM analytical Hessian (2.12e-10 vs kernel()).

    Part 'a': SCF + grad + de_solv + de_part + de_nuc + save MO basis.
    Part 'b': equilibrium_solvation=True make_h1 -> h1ao.
    Part 'c': equilibrium_solvation=True solve_mo1 + hess_elec contraction -> assemble hess_4d,
              verify modes, save final JSON, and delete scratch hsplit files.
    """
    t0 = time.time()
    if target == "ts":
        src = load_json(PRFO_CKPT)
        c_ang = np.asarray(src["coords_ang"], dtype=float)
    elif target == "plus":
        src = load_json(IRC_PLUS_OPT)
        c_ang = np.asarray(src["coords_ang"], dtype=float)
    elif target == "minus":
        src = load_json(IRC_MINUS_OPT)
        c_ang = np.asarray(src["coords_ang"], dtype=float)
    else:
        raise ValueError(f"Unknown target {target}")
    c_ang = c_ang - qc.center_of_mass_ang(SYMBOLS, c_ang)
    base_p = CKPT_DIR / f"exp24_s1_r09syn_hsplit_{target}"
    pa = Path(f"{base_p}_a.json")
    pb = Path(f"{base_p}_b.json")

    opt_basis, sp_basis = qc.choose_basis_for_charge(-1)
    assert opt_basis == "def2-SVPD" and sp_basis == "def2-TZVPD"

    if part == "a":
        e_opt, g_opt, dm0, mf, ev_s = dft_eval_e_g(
            SYMBOLS, c_ang, basis=opt_basis, charge=-1, spin=0,
            eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
        )
        max_f, rms_f = force_metrics(g_opt)
        max_f_comp = float(np.max(np.abs(g_opt))) * HA_BOHR_TO_EV_A
        dip_opt, dip_vec_opt = qc.com_dipole_debye(mf, SYMBOLS, c_ang)
        log(f"[HSPLIT {target}-a] SCF+grad ({ev_s:.1f}s) E={e_opt:.8f} maxF={max_f:.6f} dip={dip_opt:.3f} D")
        hobj = mf.Hessian()
        dm_ao = mf.make_rdm1(ao_repr=True)
        ts0 = time.time()
        de_solv = np.asarray(mf.with_solvent.hess(dm_ao), dtype=float)
        t_solv = time.time() - ts0
        log(f"[HSPLIT {target}-a] de_solvent done in {t_solv:.1f}s")
        tp0 = time.time()
        with lib.temporary_env(mf.with_solvent, equilibrium_solvation=True):
            de_part = np.asarray(hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ, max_memory=3000), dtype=float)
            de_nuc = np.asarray(hobj.hess_nuc(mf.mol), dtype=float)
        t_part = time.time() - tp0
        log(f"[HSPLIT {target}-a] de_part+de_nuc done in {t_part:.1f}s; saving...")
        out = {
            "target": target,
            "coords_ang": c_ang.tolist(),
            "E_opt_ha": e_opt,
            "max_force_eV_A": round(max_f, 6),
            "max_force_comp_eV_A": round(max_f_comp, 6),
            "rms_force_eV_A": round(rms_f, 6),
            "dipole_opt_com_debye": round(dip_opt, 4),
            "dipole_opt_com_vec_debye": dip_vec_opt,
            "mo_energy": np.asarray(mf.mo_energy, dtype=float).tolist(),
            "mo_coeff": np.asarray(mf.mo_coeff, dtype=float).tolist(),
            "mo_occ": np.asarray(mf.mo_occ, dtype=float).tolist(),
            "de_solv": de_solv.tolist(),
            "de_part": de_part.tolist(),
            "de_nuc": de_nuc.tolist(),
            "t_solv_s": round(t_solv, 2),
            "t_part_s": round(t_part, 2),
            "wall_s": round(time.time() - t0, 2),
        }
        save_json(pa, out)
        log(f"[HSPLIT {target}-a DONE] total={out['wall_s']:.1f}s")
        return {"part": "a", "wall_s": out["wall_s"], "t_solv_s": out["t_solv_s"], "t_part_s": out["t_part_s"], "maxF": out["max_force_eV_A"]}

    if part == "b":
        da = load_json(pa)
        c_a = np.asarray(da["coords_ang"], dtype=float)
        mol = qc.build_pyscf_mol(SYMBOLS, c_a, basis=opt_basis, charge=-1, spin=0)
        mf = qc.build_df_solvent_mf(
            SYMBOLS, c_a, xc="B3LYP", basis=opt_basis, charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9, grid_level=OPT_GRID,
            lebedev_order=LEB_ORDER,
        )
        # Use exact saved MO basis from part 'a'
        mo_energy = np.asarray(da["mo_energy"], dtype=float)
        mo_coeff = np.asarray(da["mo_coeff"], dtype=float)
        mo_occ = np.asarray(da["mo_occ"], dtype=float)
        mf.mo_energy = mo_energy
        mf.mo_coeff = mo_coeff
        mf.mo_occ = mo_occ
        hobj = mf.Hessian()
        th0 = time.time()
        with lib.temporary_env(mf.with_solvent, equilibrium_solvation=True):
            h1ao = np.asarray(hobj.make_h1(mo_coeff, mo_occ), dtype=float)
        t_h1 = time.time() - th0
        log(f"[HSPLIT {target}-b] make_h1 done in {t_h1:.1f}s; shape={h1ao.shape}")
        save_json(pb, {"target": target, "h1ao": h1ao.tolist(), "t_h1_s": round(t_h1, 2), "wall_s": round(time.time() - t0, 2)})
        log(f"[HSPLIT {target}-b DONE] total={time.time()-t0:.1f}s")
        return {"part": "b", "t_h1_s": round(t_h1, 2)}

    if part == "c":
        da = load_json(pa)
        db = load_json(pb)
        c_a = np.asarray(da["coords_ang"], dtype=float)
        mf = qc.build_df_solvent_mf(
            SYMBOLS, c_a, xc="B3LYP", basis=opt_basis, charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9, grid_level=OPT_GRID,
            lebedev_order=LEB_ORDER,
        )
        mo_energy = np.asarray(da["mo_energy"], dtype=float)
        mo_coeff = np.asarray(da["mo_coeff"], dtype=float)
        mo_occ = np.asarray(da["mo_occ"], dtype=float)
        mf.mo_energy = mo_energy
        mf.mo_coeff = mo_coeff
        mf.mo_occ = mo_occ
        h1ao = np.asarray(db["h1ao"], dtype=float)
        de_part = np.asarray(da["de_part"], dtype=float)
        de_nuc = np.asarray(da["de_nuc"], dtype=float)
        de_solv = np.asarray(da["de_solv"], dtype=float)
        hobj = mf.Hessian()
        tm0 = time.time()
        with lib.temporary_env(mf.with_solvent, equilibrium_solvation=True):
            mo1, mo_e1 = hobj.solve_mo1(mo_energy, mo_coeff, mo_occ, h1ao, max_memory=3000)
            hobj.partial_hess_elec = lambda *a, **kw: de_part.copy()
            de_elec = np.asarray(hobj.hess_elec(mo_energy, mo_coeff, mo_occ, mo1=mo1, mo_e1=mo_e1, h1ao=h1ao, max_memory=3000), dtype=float)
        t_mo1 = time.time() - tm0
        hess_4d = qc.hess_2d_to_4d(qc.hess_4d_to_2d(de_elec + de_nuc + de_solv), len(SYMBOLS))
        tot_hess_s = float(da["t_solv_s"]) + float(da["t_part_s"]) + float(db["t_h1_s"]) + t_mo1

        mol = qc.build_pyscf_mol(SYMBOLS, c_a, basis=opt_basis, charge=-1, spin=0)
        har = harmonic_analysis_sorted(mol, hess_4d, imag_thresh_cm1=-0.5)
        e_opt = float(da["E_opt_ha"])
        max_f = float(da["max_force_eV_A"])
        rms_f = float(da["rms_force_eV_A"])
        max_f_comp = float(da["max_force_comp_eV_A"])

        if target == "ts":
            diag = hydride_and_pt_diagnostics(SYMBOLS, c_a, har["imag_mode_cart"])
            native_298 = qc.native_pyscf_thermo_summary(SYMBOLS, c_a, e_opt, hess_4d, basis=opt_basis, charge=-1, spin=0, T_K=298.15)
            nu_star = float(har["freqs_imag_cm1"][0]) if har["freqs_imag_cm1"] else 0.0
            ts_verified = bool(har["n_imag"] == 1 and abs(nu_star) >= 50.0 and max_f <= TARGET_FMAX_TS and diag["is_hydride_shuttle"])
            save_json(TS_HESS_CKPT, {
                "name": "TS_R09_cannizzaro_OH_syn",
                "basis_opt": opt_basis,
                "charge": -1,
                "spin": 0,
                "symbols": SYMBOLS,
                "coords_ang": c_a.tolist(),
                "E_opt_ha": e_opt,
                "max_force_eV_A": max_f,
                "rms_force_eV_A": rms_f,
                "hess_4d": hess_4d.tolist(),
                "hess_wall_s": round(tot_hess_s, 2),
                "split_exact_note": "equilibrium_solvation=True split (verified 2.12e-10 Ha/bohr^2 vs kernel())",
            })
            meta = {
                "name": "TS_R09_cannizzaro_OH_syn",
                "reaction": "CH2(OH)O- + CH2O -> HCOOH + CH3O- (test syn/cyclic concerted PT to HCOO- + CH3OH)",
                "conformer": "syn_cyclic_O2H2_O3",
                "formula_counts": formula_counts(SYMBOLS),
                "n_atoms": len(SYMBOLS),
                "charge": -1,
                "spin": 0,
                "symbols": SYMBOLS,
                "coords_ang": c_a.tolist(),
                "xyz_ang": format_xyz(SYMBOLS, c_a, f"TS_R09_cannizzaro_OH_syn q=-1 def2-SVPD N_imag={har['n_imag']} nu={nu_star:.2f}"),
                "basis_tier": "svpd_tzvpd",
                "basis_opt": opt_basis,
                "basis_sp_primary": sp_basis,
                "method_opt_hess": "DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb=17, grid=2, def2-universal-jkfit)",
                "symmetry_pyscf_flag": False,
                "dipole_origin": "center_of_mass",
                "opt_converged": bool(src.get("converged", False)),
                "opt_steps": int(src.get("steps", 0)),
                "max_force_eV_A": max_f,
                "max_force_comp_eV_A": max_f_comp,
                "rms_force_eV_A": rms_f,
                "ts_verified": ts_verified,
                "E_opt_ha": e_opt,
                "E_svpd_ha": e_opt,
                "dipole_opt_com_debye": da["dipole_opt_com_debye"],
                "dipole_opt_com_vec_debye": da["dipole_opt_com_vec_debye"],
                "n_imag": har["n_imag"],
                "n_imag_all_neg": har["n_imag_all_neg"],
                "n_real_modes": har["n_real_modes"],
                "freqs_imag_cm1": har["freqs_imag_cm1"],
                "nu_imag_cm1": nu_star,
                "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
                "freqs_real_max3_cm1": har["freqs_real_cm1"][-3:],
                "freq_cm1_real": har["freqs_real_cm1"],
                "freq_au_real": har["freq_au_real"],
                "imag_mode_cart": har["imag_mode_cart"].tolist() if har["imag_mode_cart"] is not None else None,
                "hydride_and_pt_diagnostics": diag,
                "native_pyscf_thermo_check_298K": native_298,
                "hess_wall_s": round(tot_hess_s, 2),
                "total_wall_s": round(time.time() - t0, 2),
            }
            save_json(TS_META_CKPT, meta)
            if update_prfo_h:
                pr = load_json(PRFO_CKPT)
                pr["H_2d"] = qc.hess_4d_to_2d(hess_4d).tolist()
                if har["imag_mode_cart"] is not None:
                    pr["follow_vec"] = har["imag_mode_cart"].reshape(-1).tolist()
                pr["trust_bohr"] = 0.14
                save_json(PRFO_CKPT, pr)
                log(f"[HSPLIT ts-c] Updated {PRFO_CKPT.name} with exact analytical Hessian for polish steps.")
            log(
                f"[HSPLIT ts-c DONE] (mo1={t_mo1:.1f}s, hess_tot={tot_hess_s:.1f}s) ts_verified={ts_verified} "
                f"N_imag={har['n_imag']} imag={har['freqs_imag_cm1']} real_min3={har['freqs_real_cm1'][:3]} "
                f"maxF={max_f:.5f} hydride={diag['is_hydride_shuttle']} Ht_frac={diag['Ht_disp_norm_sq_fraction']} "
                f"pt_coupled={diag['concerted_pt_coupled_to_hydride']} O3H2={diag['O3_H2_dist_A']:.3f} O2H2={diag['O2_H2_dist_A']:.3f}"
            )
            ret = meta
        else:
            out_p = IRC_PLUS_HESS if target == "plus" else IRC_MINUS_HESS
            cls = classify_cannizzaro_endpoint(SYMBOLS, c_a)
            ret = {
                "branch": target,
                "identity": cls["identity"],
                "classification": cls,
                "basis_opt": opt_basis,
                "charge": -1,
                "spin": 0,
                "symbols": SYMBOLS,
                "coords_ang": c_a.tolist(),
                "E_opt_ha": e_opt,
                "max_force_eV_A": max_f,
                "rms_force_eV_A": rms_f,
                "dipole_opt_com_debye": da["dipole_opt_com_debye"],
                "dipole_opt_com_vec_debye": da["dipole_opt_com_vec_debye"],
                "n_imag": har["n_imag"],
                "n_imag_all_neg": har["n_imag_all_neg"],
                "freqs_imag_cm1": har["freqs_imag_cm1"],
                "freqs_all_neg_cm1": har["freqs_all_neg_cm1"],
                "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
                "freq_cm1_real": har["freqs_real_cm1"],
                "freq_au_real": har["freq_au_real"],
                "hessian_verified_n_imag_0": bool(har["n_imag"] == 0 and max_f <= TARGET_FMAX_VALLEY),
                "hess_wall_s": round(tot_hess_s, 2),
                "wall_s": round(time.time() - t0, 2),
            }
            save_json(out_p, ret)
            log(f"[HSPLIT {target}-c DONE] (mo1={t_mo1:.1f}s) id={cls['identity']} N_imag={har['n_imag']} imag={har['freqs_imag_cm1']} minReal={har['freqs_real_cm1'][:3]} maxF={max_f:.5f}")
        for fp in (pa, pb):
            if fp.exists():
                fp.unlink()
        return ret
    raise ValueError(f"Unknown part {part}")


def phase_irc(branch: str, max_bfgs_steps: int, bfgs_maxstep: float, wall_budget_s: float) -> Dict[str, Any]:
    t_start = time.time()
    sign = 1.0 if branch == "plus" else -1.0
    partial_path = IRC_PLUS_PARTIAL if branch == "plus" else IRC_MINUS_PARTIAL
    opt_done_path = IRC_PLUS_OPT if branch == "plus" else IRC_MINUS_OPT
    if opt_done_path.exists():
        rec = load_json(opt_done_path)
        log(f"[IRC {branch}] Reusing completed opt {opt_done_path.name} (maxF={rec['max_force_eV_A']:.5f})")
        return rec

    ts_meta = load_json(TS_META_CKPT)
    ts_hess = load_json(TS_HESS_CKPT)
    c_ts = np.asarray(ts_hess["coords_ang"], dtype=float)
    c_ts = c_ts - qc.center_of_mass_ang(SYMBOLS, c_ts)
    h4_ts = np.asarray(ts_hess["hess_4d"], dtype=float)
    e_ts = float(ts_hess["E_opt_ha"])

    mol_ts = qc.build_pyscf_mol(SYMBOLS, c_ts, basis="def2-SVPD", charge=-1, spin=0)
    har_ts = harmonic_analysis_sorted(mol_ts, h4_ts, imag_thresh_cm1=-0.5)
    assert har_ts["n_imag"] == 1, f"Expected N_imag=1 on syn TS, got {har_ts['n_imag']}"
    nu_ts = float(har_ts["freqs_imag_cm1"][0])
    v_cart = np.asarray(har_ts["imag_mode_cart"], dtype=float)
    v_meta = np.asarray(ts_meta["imag_mode_cart"], dtype=float)
    dot_meta = float(np.dot(v_cart.ravel(), v_meta.ravel()))
    if dot_meta < 0.0:
        v_cart = -v_cart
        dot_meta = -dot_meta

    masses = qc.get_atomic_masses_amu(SYMBOLS)
    sqrt_m = np.sqrt(masses)
    v_mw = project_internal_mw((sqrt_m[:, None] * v_cart).reshape(-1), SYMBOLS, c_ts)
    v_mw /= float(np.linalg.norm(v_mw))

    delta_s0 = 0.10
    q_ts = (c_ts * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
    omega_s = 2.0 * math.pi * C_CMS * abs(nu_ts)
    amu_kg = 1.66053906660e-27
    bohr_m = BOHR_TO_ANG * 1e-10
    k_q = (omega_s ** 2) * amu_kg * (bohr_m ** 2) / J_PER_HA
    dE_harm_step0_kcal = -0.5 * k_q * (delta_s0 ** 2) * HA_TO_KCAL

    if partial_path.exists():
        prec = load_json(partial_path)
        trace = list(prec["trace"])
        x_cur = np.asarray(prec["coords_ang"], dtype=float)
        x_cur = x_cur - qc.center_of_mass_ang(SYMBOLS, x_cur)
        q_cur = (x_cur * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
        e_cur = float(trace[-1]["E_ha"])
        max_f = float(trace[-1]["max_force_eV_A"])
        rms_f = float(trace[-1]["rms_force_eV_A"])
        s_arc = float(trace[-1]["s_bohr_amu12"])
        dE_step0_kcal = float(trace[0]["dE_vs_TS_kcal_mol"])
        sd_done = sum(1 for row in trace if row.get("phase") == "mw_sd")
        prev_bfgs = sum(1 for row in trace if row.get("phase") == "bfgs")
        saved_H = prec.get("bfgs_H")
        dm_cur = None
        log(f"[IRC {branch}] Resuming ({len(trace)} frames, sd={sd_done}, bfgs={prev_bfgs}, s={s_arc:.2f}, maxF={max_f:.4f})")
    else:
        prev_bfgs = 0
        saved_H = None
        q_cur = q_ts + sign * delta_s0 * v_mw
        x_cur = (q_cur.reshape(-1, 3) / sqrt_m[:, None]) * BOHR_TO_ANG
        x_cur = x_cur - qc.center_of_mass_ang(SYMBOLS, x_cur)
        q_cur = (x_cur * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
        e_cur, g_cur, dm_cur, _, ev_s = dft_eval_e_g(
            SYMBOLS, x_cur, basis="def2-SVPD", charge=-1, spin=0,
            eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
        )
        max_f, rms_f = force_metrics(g_cur)
        dE_step0_kcal = (e_cur - e_ts) * HA_TO_KCAL
        s_arc = delta_s0
        trace = [{
            "phase": "step0",
            "step": 0,
            "s_bohr_amu12": round(s_arc, 4),
            "E_ha": round(e_cur, 8),
            "dE_vs_TS_kcal_mol": round(dE_step0_kcal, 4),
            "max_force_eV_A": round(max_f, 5),
            "rms_force_eV_A": round(rms_f, 5),
            "distances_A": cannizzaro_distances(x_cur),
            "eval_s": round(ev_s, 1),
        }]
        log(
            f"[IRC {branch} step0] dot={dot_meta:.5f} dE_TS={dE_step0_kcal:+.4f} kcal "
            f"(harm={dE_harm_step0_kcal:+.4f}) maxF={max_f:.4f} "
            f"dCH=({trace[0]['distances_A']['C1_Ht']},{trace[0]['distances_A']['C2_Ht']}) "
            f"O3H2={trace[0]['distances_A']['O3_H2']} O2H2={trace[0]['distances_A']['O2_H2']} ({ev_s:.1f}s)"
        )
        sd_done = 0
        cap = 0.08
        for sd_i in range(1, 5):
            if max_f <= TIGHT_FMAX_VALLEY or (time.time() - t_start > wall_budget_s):
                break
            g_mw = (g_cur / sqrt_m[:, None]).reshape(-1) * BOHR_TO_ANG
            g_int = project_internal_mw(g_mw, SYMBOLS, x_cur)
            gn = float(np.linalg.norm(g_int))
            if gn < 1e-7:
                break
            direction = -g_int / gn
            accepted = False
            c_try = cap
            for _ in range(4):
                q_cand = q_cur + c_try * direction
                x_cand = (q_cand.reshape(-1, 3) / sqrt_m[:, None]) * BOHR_TO_ANG
                x_cand = x_cand - qc.center_of_mass_ang(SYMBOLS, x_cand)
                q_cand = (x_cand * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
                e_cand, g_cand, dm_cand, _, ev_s = dft_eval_e_g(
                    SYMBOLS, x_cand, basis="def2-SVPD", charge=-1, spin=0,
                    eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9, dm0=dm_cur,
                )
                if e_cand <= e_cur + 2e-5:
                    s_arc += float(np.linalg.norm(q_cand - q_cur))
                    q_cur, x_cur, e_cur, g_cur, dm_cur = q_cand, x_cand, e_cand, g_cand, dm_cand
                    max_f, rms_f = force_metrics(g_cur)
                    sd_done += 1
                    cap = min(0.14, c_try * 1.15)
                    accepted = True
                    dn = cannizzaro_distances(x_cur)
                    trace.append({
                        "phase": "mw_sd",
                        "step": sd_i,
                        "s_bohr_amu12": round(s_arc, 4),
                        "E_ha": round(e_cur, 8),
                        "dE_vs_TS_kcal_mol": round((e_cur - e_ts) * HA_TO_KCAL, 4),
                        "max_force_eV_A": round(max_f, 5),
                        "rms_force_eV_A": round(rms_f, 5),
                        "step_mw_bohr_amu12": round(c_try, 4),
                        "distances_A": dn,
                        "eval_s": round(ev_s, 1),
                    })
                    log(
                        f"[IRC {branch} SD#{sd_i}] s={s_arc:.2f} dE_TS={(e_cur-e_ts)*HA_TO_KCAL:+.2f} "
                        f"maxF={max_f:.4f} dCH=({dn['C1_Ht']},{dn['C2_Ht']}) dOH=({dn['O2_H2']},{dn['O3_H2']}) ({ev_s:.1f}s)"
                    )
                    break
                c_try *= 0.5
            save_json(partial_path, {"branch": branch, "phase": "mw_sd", "trace": trace, "coords_ang": x_cur.tolist()})
            if not accepted:
                break

    bfgs_done = prev_bfgs
    stop_reason = "converged_sd" if max_f <= TARGET_FMAX_VALLEY else "wall_budget_partial"
    if max_f > TARGET_FMAX_VALLEY and (time.time() - t_start < wall_budget_s):
        atoms = Atoms(symbols=SYMBOLS, positions=x_cur.copy())
        calc = PySCFPCMCalculator(
            basis="def2-SVPD", charge=-1, spin=0, eps=EPS_298,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
        )
        calc.dm0 = dm_cur
        atoms.calc = calc
        opt = BFGS(atoms, logfile=None, maxstep=float(bfgs_maxstep), alpha=70.0)
        if saved_H is not None:
            _hs = np.asarray(saved_H, dtype=float)
            _oi = opt.initialize
            def _init_h(_o=_oi, _h=_hs, _opt=opt) -> None:
                _o()
                _opt.H0 = _h
            opt.initialize = _init_h
        for _ in opt.irun(fmax=0.010, steps=int(max_bfgs_steps)):
            if opt.nsteps == 0:
                continue
            bfgs_done = prev_bfgs + int(opt.nsteps)
            x_new = np.asarray(atoms.get_positions(), dtype=float)
            x_new = x_new - qc.center_of_mass_ang(SYMBOLS, x_new)
            e_new = float(calc.last_mf.e_tot)
            forces_ev = np.asarray(atoms.get_forces(), dtype=float)
            fnorms = np.linalg.norm(forces_ev, axis=1)
            wi = int(np.argmax(fnorms))
            max_f = float(fnorms[wi])
            rms_f = float(np.sqrt(np.mean(forces_ev ** 2)))
            q_new = (x_new * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
            s_arc += float(np.linalg.norm(q_new - q_cur))
            q_cur, x_cur, e_cur = q_new, x_new, e_new
            dn = cannizzaro_distances(x_cur)
            trace.append({
                "phase": "bfgs",
                "step": bfgs_done,
                "s_bohr_amu12": round(s_arc, 4),
                "E_ha": round(e_cur, 8),
                "dE_vs_TS_kcal_mol": round((e_cur - e_ts) * HA_TO_KCAL, 4),
                "max_force_eV_A": round(max_f, 5),
                "rms_force_eV_A": round(rms_f, 5),
                "worst_atom": f"{SYMBOLS[wi]}{wi}",
                "distances_A": dn,
            })
            log(
                f"[IRC {branch} BFGS#{bfgs_done}] s={s_arc:.2f} dE_TS={(e_cur-e_ts)*HA_TO_KCAL:+.2f} "
                f"maxF={max_f:.4f}({SYMBOLS[wi]}{wi}) dCH=({dn['C1_Ht']},{dn['C2_Ht']}) dOH=({dn['O2_H2']},{dn['O3_H2']})"
            )
            save_json(partial_path, {
                "branch": branch,
                "phase": "bfgs",
                "trace": trace,
                "coords_ang": x_cur.tolist(),
                "bfgs_H": opt.H.tolist() if getattr(opt, "H", None) is not None else None,
            })
            if max_f <= TIGHT_FMAX_VALLEY:
                stop_reason = "converged_tight_0p008"
                break
            if max_f <= TARGET_FMAX_VALLEY and (time.time() - t_start > wall_budget_s - 60.0):
                stop_reason = "converged_0p015"
                break
            if time.time() - t_start > wall_budget_s:
                stop_reason = "wall_budget_partial"
                break
        if max_f <= TARGET_FMAX_VALLEY and stop_reason == "wall_budget_partial":
            stop_reason = "converged_0p015"

    cls = classify_cannizzaro_endpoint(SYMBOLS, x_cur)
    rec = {
        "branch": branch,
        "sign": sign,
        "ts_name": "TS_R09_cannizzaro_OH_syn",
        "basis_opt": "def2-SVPD",
        "stop_reason": stop_reason,
        "converged_0p015": bool(max_f <= TARGET_FMAX_VALLEY),
        "ts_hess_mode_vs_meta_dot": round(dot_meta, 6),
        "step0_delta_s_bohr_amu12": delta_s0,
        "step0_harmonic_pred_kcal_mol": round(dE_harm_step0_kcal, 4),
        "step0_dE_vs_TS_kcal_mol": round(dE_step0_kcal, 4),
        "sd_steps": sd_done,
        "bfgs_steps": bfgs_done,
        "n_steps_total": len(trace),
        "s_arc_bohr_amu12": round(s_arc, 4),
        "E_opt_ha": e_cur,
        "dE_svpd_vs_TS_kcal_mol": round((e_cur - e_ts) * HA_TO_KCAL, 4),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "coords_ang": x_cur.tolist(),
        "classification": cls,
        "trace": trace,
        "wall_s": round(time.time() - t_start, 2),
    }
    if max_f <= TARGET_FMAX_VALLEY:
        save_json(opt_done_path, rec)
    return rec


def phase_irc_hess(branch: str) -> Dict[str, Any]:
    opt_path = IRC_PLUS_OPT if branch == "plus" else IRC_MINUS_OPT
    out_path = IRC_PLUS_HESS if branch == "plus" else IRC_MINUS_HESS
    if not opt_path.exists():
        raise FileNotFoundError(f"IRC branch {branch} not yet converged to <=0.015 eV/A: {opt_path.name}")
    opt_rec = load_json(opt_path)
    c_ang = np.asarray(opt_rec["coords_ang"], dtype=float)
    c_ang = c_ang - qc.center_of_mass_ang(SYMBOLS, c_ang)
    t0 = time.time()
    e_opt, g_opt, _, mf, ev_s = dft_eval_e_g(
        SYMBOLS, c_ang, basis="def2-SVPD", charge=-1, spin=0,
        eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
    )
    max_f, rms_f = force_metrics(g_opt)
    dip_opt, dip_vec_opt = qc.com_dipole_debye(mf, SYMBOLS, c_ang)
    h4 = qc.hess_2d_to_4d(mf.Hessian().kernel(), len(SYMBOLS))
    mol = qc.build_pyscf_mol(SYMBOLS, c_ang, basis="def2-SVPD", charge=-1, spin=0)
    har = harmonic_analysis_sorted(mol, h4, imag_thresh_cm1=-0.5)
    cls = classify_cannizzaro_endpoint(SYMBOLS, c_ang)
    rec = {
        "branch": branch,
        "identity": cls["identity"],
        "classification": cls,
        "basis_opt": "def2-SVPD",
        "charge": -1,
        "spin": 0,
        "symbols": SYMBOLS,
        "coords_ang": c_ang.tolist(),
        "E_opt_ha": e_opt,
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "dipole_opt_com_debye": round(dip_opt, 4),
        "dipole_opt_com_vec_debye": dip_vec_opt,
        "n_imag": har["n_imag"],
        "n_imag_all_neg": har["n_imag_all_neg"],
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "freqs_all_neg_cm1": har["freqs_all_neg_cm1"],
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "freq_cm1_real": har["freqs_real_cm1"],
        "freq_au_real": har["freq_au_real"],
        "hessian_verified_n_imag_0": bool(har["n_imag"] == 0 and max_f <= TARGET_FMAX_VALLEY),
        "wall_s": round(time.time() - t0, 2),
    }
    save_json(out_path, rec)
    log(f"[IRC-HESS {branch}] ({rec['wall_s']:.1f}s) id={cls['identity']} N_imag={har['n_imag']} imag={har['freqs_imag_cm1']} minReal={har['freqs_real_cm1'][:3]} maxF={max_f:.5f}")
    return rec


def run_sp_pair(label: str, c_ang: np.ndarray, out_path: Path) -> Dict[str, Any]:
    t0 = time.time()
    mf78 = qc.build_df_solvent_mf(
        SYMBOLS, c_ang, xc="B3LYP", basis="def2-TZVPD", charge=-1, spin=0,
        solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9, grid_level=SP_GRID, lebedev_order=LEB_ORDER,
    )
    if not mf78.converged:
        raise RuntimeError(f"def2-TZVPD eps=78.4 SP failed for {label}")
    dip78, dipv78 = qc.com_dipole_debye(mf78, SYMBOLS, c_ang)
    dm78 = mf78.make_rdm1()

    mf60 = qc.build_df_solvent_mf(
        SYMBOLS, c_ang, xc="B3LYP", basis="def2-TZVPD", charge=-1, spin=0,
        solvent_model="IEF-PCM", eps=EPS_353, conv_tol=1e-9, grid_level=SP_GRID, lebedev_order=LEB_ORDER, dm0=dm78,
    )
    if not mf60.converged:
        mf60 = qc.build_df_solvent_mf(
            SYMBOLS, c_ang, xc="B3LYP", basis="def2-TZVPD", charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=EPS_353, conv_tol=1e-9, grid_level=SP_GRID, lebedev_order=LEB_ORDER,
        )
    if not mf60.converged:
        raise RuntimeError(f"def2-TZVPD eps=60.9 SP failed for {label}")
    dip60, dipv60 = qc.com_dipole_debye(mf60, SYMBOLS, c_ang)
    rec = {
        "label": label,
        "basis_sp": "def2-TZVPD",
        "method_sp": "DF-B3LYP/def2-TZVPD + IEF-PCM(grid=3, leb=17, def2-universal-jkfit)",
        "E_tzvpd_eps78p4_ha": float(mf78.e_tot),
        "E_tzvpd_eps60p9_ha": float(mf60.e_tot),
        "dipole_eps78p4_com_debye": round(dip78, 4),
        "dipole_eps78p4_com_vec_debye": dipv78,
        "dipole_eps60p9_com_debye": round(dip60, 4),
        "dipole_eps60p9_com_vec_debye": dipv60,
        "wall_s": round(time.time() - t0, 2),
    }
    save_json(out_path, rec)
    log(f"[SP {label}] ({rec['wall_s']:.1f}s) E78={mf78.e_tot:.8f} E60={mf60.e_tot:.8f} dip={dip78:.3f}/{dip60:.3f} D")
    return rec


def phase_sp() -> Dict[str, Any]:
    out = {}
    ts_src = PRFO_CKPT if PRFO_CKPT.exists() else TS_META_CKPT
    if ts_src.exists():
        meta = load_json(ts_src)
        out["ts"] = run_sp_pair("TS_R09_syn", np.asarray(meta["coords_ang"], dtype=float), TS_SP_CKPT)
    for br, opt_p, part_p, sp_p in [
        ("plus", IRC_PLUS_OPT, IRC_PLUS_PARTIAL, IRC_PLUS_SP),
        ("minus", IRC_MINUS_OPT, IRC_MINUS_PARTIAL, IRC_MINUS_SP),
    ]:
        src_p = opt_p if opt_p.exists() else part_p
        if src_p.exists():
            d = load_json(src_p)
            out[br] = run_sp_pair(f"IRC_{br}", np.asarray(d["coords_ang"], dtype=float), sp_p)
    return out


def _ref_valley_thermo(v: Dict[str, Any], key_t: str) -> Dict[str, Any]:
    return v[key_t]


def load_ref_valleys() -> Dict[str, Dict[str, Any]]:
    d1 = load_json(REF_VALLEYS_A)["valleys"]
    d2 = load_json(REF_VALLEYS_B)["valleys"]
    return {
        "CH2(OH)O_minus_SVPD": d1["CH2(OH)O_minus_SVPD"],
        "CH2O": d1["CH2O"],
        "HCOOH": d1["HCOOH"],
        "CH3O_minus_SVPD": d2["CH3O_minus_SVPD"],
        "HCOO_minus_SVPD": d1["HCOO_minus_SVPD"],
        "CH3OH": d1["CH3OH"],
    }


def _pair_energy_thermo(
    e_r78: float, e_ts78: float, e_p78: float,
    e_r60: float, e_ts60: float, e_p60: float,
    g_r_r298: float, g_ts_r298: float, g_p_r298: float,
    g_r_q298: float, g_ts_q298: float, g_p_q298: float,
    g_r_q353_60: float, g_ts_q353_60: float, g_p_q353_60: float,
    g_r_q353_78: float, g_ts_q353_78: float, g_p_q353_78: float,
    zpe_r: float, zpe_ts: float, zpe_p: float,
    nu_ts: float, molecularity: int,
) -> Dict[str, Any]:
    dE_f78 = (e_ts78 - e_r78) * HA_TO_KCAL
    dE_r78 = (e_ts78 - e_p78) * HA_TO_KCAL
    dE_rx78 = (e_p78 - e_r78) * HA_TO_KCAL
    dE_f60 = (e_ts60 - e_r60) * HA_TO_KCAL
    dE_r60 = (e_ts60 - e_p60) * HA_TO_KCAL
    dE_rx60 = (e_p60 - e_r60) * HA_TO_KCAL
    v1 = dE_f78 + (zpe_ts - zpe_r) * HA_TO_KCAL
    v2 = dE_r78 + (zpe_ts - zpe_p) * HA_TO_KCAL
    dG_f_r298 = (g_ts_r298 - g_r_r298) * HA_TO_KCAL
    dG_r_r298 = (g_ts_r298 - g_p_r298) * HA_TO_KCAL
    dG_rx_r298 = (g_p_r298 - g_r_r298) * HA_TO_KCAL
    dG_f_q298 = (g_ts_q298 - g_r_q298) * HA_TO_KCAL
    dG_r_q298 = (g_ts_q298 - g_p_q298) * HA_TO_KCAL
    dG_rx_q298 = (g_p_q298 - g_r_q298) * HA_TO_KCAL
    dG_f_q353_60 = (g_ts_q353_60 - g_r_q353_60) * HA_TO_KCAL
    dG_r_q353_60 = (g_ts_q353_60 - g_p_q353_60) * HA_TO_KCAL
    dG_rx_q353_60 = (g_p_q353_60 - g_r_q353_60) * HA_TO_KCAL
    dG_f_q353_78 = (g_ts_q353_78 - g_r_q353_78) * HA_TO_KCAL
    return {
        "dE_fwd_eps78p4_kcal_mol": round(dE_f78, 4),
        "dE_rev_eps78p4_kcal_mol": round(dE_r78, 4),
        "dE_rxn_eps78p4_kcal_mol": round(dE_rx78, 4),
        "closure_err_E78_kcal_mol": round(abs((dE_f78 - dE_r78) - dE_rx78), 8),
        "dE_fwd_eps60p9_kcal_mol": round(dE_f60, 4),
        "dE_rev_eps60p9_kcal_mol": round(dE_r60, 4),
        "dE_rxn_eps60p9_kcal_mol": round(dE_rx60, 4),
        "closure_err_E60_kcal_mol": round(abs((dE_f60 - dE_r60) - dE_rx60), 8),
        "V1_ZPE_kcal_mol": round(v1, 4),
        "V2_ZPE_kcal_mol": round(v2, 4),
        "dG_fwd_298K_rrho_kcal_mol": round(dG_f_r298, 4),
        "dG_rev_298K_rrho_kcal_mol": round(dG_r_r298, 4),
        "dG_rxn_298K_rrho_kcal_mol": round(dG_rx_r298, 4),
        "closure_err_G298_rrho_kcal_mol": round(abs((dG_f_r298 - dG_r_r298) - dG_rx_r298), 8),
        "dG_fwd_298K_qrrho_kcal_mol": round(dG_f_q298, 4),
        "dG_rev_298K_qrrho_kcal_mol": round(dG_r_q298, 4),
        "dG_rxn_298K_qrrho_kcal_mol": round(dG_rx_q298, 4),
        "closure_err_G298_qrrho_kcal_mol": round(abs((dG_f_q298 - dG_r_q298) - dG_rx_q298), 8),
        "dG_fwd_353K_eps60p9_qrrho_kcal_mol": round(dG_f_q353_60, 4),
        "dG_rev_353K_eps60p9_qrrho_kcal_mol": round(dG_r_q353_60, 4),
        "dG_rxn_353K_eps60p9_qrrho_kcal_mol": round(dG_rx_q353_60, 4),
        "dG_fwd_353K_eps78p4_qrrho_kcal_mol": round(dG_f_q353_78, 4),
        "eps_shift_353K_60p9_minus_78p4_kcal_mol": round(dG_f_q353_60 - dG_f_q353_78, 4),
        "closure_err_G353_qrrho_kcal_mol": round(abs((dG_f_q353_60 - dG_r_q353_60) - dG_rx_q353_60), 8),
        "kinetics_298K_eps78p4_qrrho": eyring_kinetics(dG_f_q298, v1, v2, nu_ts, 298.15, molecularity),
        "kinetics_353K_eps60p9_qrrho": eyring_kinetics(dG_f_q353_60, v1, v2, nu_ts, 353.15, molecularity),
    }


def _extract_ref_g(v: Dict[str, Any], field_block: str, key: str) -> float:
    return float(v[field_block][key])


def phase_analyze() -> Dict[str, Any]:
    ts_meta = load_json(TS_META_CKPT)
    ts_sp = load_json(TS_SP_CKPT)
    anti_meta = load_json(ANTI_TS_META)
    anti_irc = load_json(ANTI_IRC_JSON)["cannizzaro_irc"]
    refs = load_ref_valleys()

    c_ts = np.asarray(ts_meta["coords_ang"], dtype=float)
    mol_ts = qc.build_pyscf_mol(SYMBOLS, c_ts, basis="def2-SVPD", charge=-1, spin=0)
    fau_ts = np.array([x for x in ts_meta["freq_au_real"] if x > 0.0], dtype=float)
    fcm_ts = np.array([x for x, fa in zip(ts_meta["freq_cm1_real"], ts_meta["freq_au_real"]) if fa > 0.0], dtype=float)
    e_ts78 = float(ts_sp["E_tzvpd_eps78p4_ha"])
    e_ts60 = float(ts_sp["E_tzvpd_eps60p9_ha"])
    th_ts_r298 = compute_thermo_block(mol_ts, float(ts_meta["E_opt_ha"]), fau_ts, fcm_ts, 1, 298.15, False, e_ts78, e_ts60)
    th_ts_q298 = compute_thermo_block(mol_ts, float(ts_meta["E_opt_ha"]), fau_ts, fcm_ts, 1, 298.15, True, e_ts78, e_ts60)
    th_ts_q353 = compute_thermo_block(mol_ts, float(ts_meta["E_opt_ha"]), fau_ts, fcm_ts, 1, 353.15, True, e_ts78, e_ts60)

    # Separated references
    r1, r2 = refs["CH2(OH)O_minus_SVPD"], refs["CH2O"]
    p1a, p2a = refs["HCOOH"], refs["CH3O_minus_SVPD"]
    p1b, p2b = refs["HCOO_minus_SVPD"], refs["CH3OH"]

    def _ref_e(v: Dict[str, Any], eps_key: str) -> float:
        return float(v[eps_key])

    e_r78 = _ref_e(r1, "E_tzvpd_ha") + _ref_e(r2, "E_tzvpd_ha")
    e_r60 = _ref_e(r1, "E_tzvpd_eps60p9_ha") + _ref_e(r2, "E_tzvpd_eps60p9_ha")
    zpe_r = (float(r1["thermo_298K_qrrho"]["ZPE_kcal_mol"]) + float(r2["thermo_298K_qrrho"]["ZPE_kcal_mol"])) / HA_TO_KCAL
    nu_ts = float(ts_meta["nu_imag_cm1"])

    vs_sep_hcooh_ch3o = _pair_energy_thermo(
        e_r78, e_ts78, _ref_e(p1a, "E_tzvpd_ha") + _ref_e(p2a, "E_tzvpd_ha"),
        e_r60, e_ts60, _ref_e(p1a, "E_tzvpd_eps60p9_ha") + _ref_e(p2a, "E_tzvpd_eps60p9_ha"),
        r1["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        th_ts_r298["G_tzvpd_1M_sigma_ideal_ha"],
        p1a["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2a["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        r1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        th_ts_q298["G_tzvpd_1M_sigma_ideal_ha"],
        p1a["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2a["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        r1["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] + r2["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        th_ts_q353["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        p1a["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] + p2a["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        r1["thermo_353K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_353K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        th_ts_q353["G_tzvpd_1M_sigma_ideal_ha"],
        p1a["thermo_353K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2a["thermo_353K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        zpe_r, th_ts_q298["ZPE_ha"],
        (float(p1a["thermo_298K_qrrho"]["ZPE_kcal_mol"]) + float(p2a["thermo_298K_qrrho"]["ZPE_kcal_mol"])) / HA_TO_KCAL,
        nu_ts, 2,
    )

    vs_sep_hcoo_ch3oh = _pair_energy_thermo(
        e_r78, e_ts78, _ref_e(p1b, "E_tzvpd_ha") + _ref_e(p2b, "E_tzvpd_ha"),
        e_r60, e_ts60, _ref_e(p1b, "E_tzvpd_eps60p9_ha") + _ref_e(p2b, "E_tzvpd_eps60p9_ha"),
        r1["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        th_ts_r298["G_tzvpd_1M_sigma_ideal_ha"],
        p1b["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2b["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        r1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        th_ts_q298["G_tzvpd_1M_sigma_ideal_ha"],
        p1b["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2b["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        r1["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] + r2["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        th_ts_q353["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        p1b["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] + p2b["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        r1["thermo_353K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_353K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        th_ts_q353["G_tzvpd_1M_sigma_ideal_ha"],
        p1b["thermo_353K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2b["thermo_353K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        zpe_r, th_ts_q298["ZPE_ha"],
        (float(p1b["thermo_298K_qrrho"]["ZPE_kcal_mol"]) + float(p2b["thermo_298K_qrrho"]["ZPE_kcal_mol"])) / HA_TO_KCAL,
        nu_ts, 2,
    )

    # Load IRC branches (opt or partial + optional hess + sp)
    def _load_br(br: str, opt_p: Path, part_p: Path, hess_p: Path, sp_p: Path) -> Optional[Dict[str, Any]]:
        if not (opt_p.exists() or part_p.exists()):
            return None
        d = load_json(opt_p) if opt_p.exists() else load_json(part_p)
        c = np.asarray(d["coords_ang"], dtype=float)
        cls = classify_cannizzaro_endpoint(SYMBOLS, c)
        h = load_json_if_exists(hess_p)
        sp = load_json_if_exists(sp_p)
        rec = {
            "branch": br,
            "stop_reason": d.get("stop_reason", "partial"),
            "converged_0p015": bool(d.get("converged_0p015", False)),
            "n_steps_total": int(d.get("n_steps_total", len(d.get("trace", [])))),
            "sd_steps": int(d.get("sd_steps", sum(1 for r in d.get("trace", []) if r.get("phase") == "mw_sd"))),
            "bfgs_steps": int(d.get("bfgs_steps", sum(1 for r in d.get("trace", []) if r.get("phase") == "bfgs"))),
            "s_arc_bohr_amu12": d.get("s_arc_bohr_amu12", d["trace"][-1]["s_bohr_amu12"] if d.get("trace") else 0.0),
            "step0_harmonic_pred_kcal_mol": d.get("step0_harmonic_pred_kcal_mol"),
            "step0_dE_vs_TS_kcal_mol": d.get("step0_dE_vs_TS_kcal_mol", d["trace"][0]["dE_vs_TS_kcal_mol"] if d.get("trace") else None),
            "E_svpd_ha": float(d.get("E_opt_ha", d["trace"][-1]["E_ha"])),
            "max_force_eV_A": float(d.get("max_force_eV_A", d["trace"][-1]["max_force_eV_A"])),
            "classification": cls,
            "hessian_verified_n_imag_0": bool(h and h.get("hessian_verified_n_imag_0")),
            "n_imag": h.get("n_imag") if h else None,
            "freqs_imag_cm1": h.get("freqs_imag_cm1") if h else None,
            "freqs_real_min5_cm1": h.get("freqs_real_min5_cm1") if h else None,
            "E_tzvpd_eps78p4_ha": sp.get("E_tzvpd_eps78p4_ha") if sp else None,
            "E_tzvpd_eps60p9_ha": sp.get("E_tzvpd_eps60p9_ha") if sp else None,
            "dipole_eps78p4_com_debye": sp.get("dipole_eps78p4_com_debye") if sp else None,
            "dipole_eps60p9_com_debye": sp.get("dipole_eps60p9_com_debye") if sp else None,
            "checkpoint_opt_or_partial": rel_path(opt_p if opt_p.exists() else part_p),
            "checkpoint_hess": rel_path(hess_p) if h else None,
            "checkpoint_sp": rel_path(sp_p) if sp else None,
            "raw_hess": h,
        }
        return rec

    bp = _load_br("plus", IRC_PLUS_OPT, IRC_PLUS_PARTIAL, IRC_PLUS_HESS, IRC_PLUS_SP)
    bm = _load_br("minus", IRC_MINUS_OPT, IRC_MINUS_PARTIAL, IRC_MINUS_HESS, IRC_MINUS_SP)

    rc, pc = None, None
    if bp and bm:
        idp = bp["classification"]["identity"]
        idm = bm["classification"]["identity"]
        if "reactant" in idp and "product" in idm:
            rc, pc = bp, bm
        elif "reactant" in idm and "product" in idp:
            rc, pc = bm, bp
        else:
            # Fallback by C1-Ht distance
            if bp["classification"]["distances_A"]["C1_Ht"] < bm["classification"]["distances_A"]["C1_Ht"]:
                rc, pc = bp, bm
            else:
                rc, pc = bm, bp

    irc_verified = bool(
        rc is not None and pc is not None
        and rc["hessian_verified_n_imag_0"] and pc["hessian_verified_n_imag_0"]
        and ("reactant" in rc["classification"]["identity"])
        and ("product" in pc["classification"]["identity"])
    )
    spont_pt = bool(pc is not None and "proton_transferred" in pc["classification"]["identity"])

    on_complex = None
    if rc and pc and rc["E_tzvpd_eps78p4_ha"] is not None and pc["E_tzvpd_eps78p4_ha"] is not None:
        if rc["raw_hess"] and pc["raw_hess"]:
            def _br_thermo(br_rec: Dict[str, Any], qrrho: bool, T_K: float) -> Dict[str, Any]:
                h = br_rec["raw_hess"]
                m = qc.build_pyscf_mol(SYMBOLS, np.asarray(h["coords_ang"], dtype=float), basis="def2-SVPD", charge=-1, spin=0)
                fau = np.array([x for x in h["freq_au_real"] if x > 0.0], dtype=float)
                fcm = np.array([x for x, fa in zip(h["freq_cm1_real"], h["freq_au_real"]) if fa > 0.0], dtype=float)
                return compute_thermo_block(
                    m, float(h["E_opt_ha"]), fau, fcm, 1, T_K, qrrho,
                    br_rec["E_tzvpd_eps78p4_ha"], br_rec["E_tzvpd_eps60p9_ha"],
                )
            rc_r298, pc_r298 = _br_thermo(rc, False, 298.15), _br_thermo(pc, False, 298.15)
            rc_q298, pc_q298 = _br_thermo(rc, True, 298.15), _br_thermo(pc, True, 298.15)
            rc_q353, pc_q353 = _br_thermo(rc, True, 353.15), _br_thermo(pc, True, 353.15)
            on_complex = _pair_energy_thermo(
                rc["E_tzvpd_eps78p4_ha"], e_ts78, pc["E_tzvpd_eps78p4_ha"],
                rc["E_tzvpd_eps60p9_ha"], e_ts60, pc["E_tzvpd_eps60p9_ha"],
                rc_r298["G_tzvpd_1M_sigma_ideal_ha"], th_ts_r298["G_tzvpd_1M_sigma_ideal_ha"], pc_r298["G_tzvpd_1M_sigma_ideal_ha"],
                rc_q298["G_tzvpd_1M_sigma_ideal_ha"], th_ts_q298["G_tzvpd_1M_sigma_ideal_ha"], pc_q298["G_tzvpd_1M_sigma_ideal_ha"],
                rc_q353["G_tzvpd_eps60p9_1M_sigma_ideal_ha"], th_ts_q353["G_tzvpd_eps60p9_1M_sigma_ideal_ha"], pc_q353["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
                rc_q353["G_tzvpd_1M_sigma_ideal_ha"], th_ts_q353["G_tzvpd_1M_sigma_ideal_ha"], pc_q353["G_tzvpd_1M_sigma_ideal_ha"],
                rc_q298["ZPE_ha"], th_ts_q298["ZPE_ha"], pc_q298["ZPE_ha"],
                nu_ts, 1,
            )
            on_complex["rc_complexation_dE_eps78p4_kcal_mol"] = round((rc["E_tzvpd_eps78p4_ha"] - e_r78) * HA_TO_KCAL, 4)
            on_complex["pc_vs_HCOOH_CH3O_dE_eps78p4_kcal_mol"] = round((pc["E_tzvpd_eps78p4_ha"] - (_ref_e(p1a, "E_tzvpd_ha") + _ref_e(p2a, "E_tzvpd_ha"))) * HA_TO_KCAL, 4)
            on_complex["pc_vs_HCOO_CH3OH_dE_eps78p4_kcal_mol"] = round((pc["E_tzvpd_eps78p4_ha"] - (_ref_e(p1b, "E_tzvpd_ha") + _ref_e(p2b, "E_tzvpd_ha"))) * HA_TO_KCAL, 4)
        else:
            dE_f78 = (e_ts78 - rc["E_tzvpd_eps78p4_ha"]) * HA_TO_KCAL
            dE_r78 = (e_ts78 - pc["E_tzvpd_eps78p4_ha"]) * HA_TO_KCAL
            dE_rx78 = (pc["E_tzvpd_eps78p4_ha"] - rc["E_tzvpd_eps78p4_ha"]) * HA_TO_KCAL
            on_complex = {
                "electronic_only_pending_endpoint_hess": True,
                "dE_fwd_eps78p4_kcal_mol": round(dE_f78, 4),
                "dE_rev_eps78p4_kcal_mol": round(dE_r78, 4),
                "dE_rxn_eps78p4_kcal_mol": round(dE_rx78, 4),
                "closure_err_E78_kcal_mol": round(abs((dE_f78 - dE_r78) - dE_rx78), 8),
                "rc_complexation_dE_eps78p4_kcal_mol": round((rc["E_tzvpd_eps78p4_ha"] - e_r78) * HA_TO_KCAL, 4),
                "pc_vs_HCOOH_CH3O_dE_eps78p4_kcal_mol": round((pc["E_tzvpd_eps78p4_ha"] - (_ref_e(p1a, "E_tzvpd_ha") + _ref_e(p2a, "E_tzvpd_ha"))) * HA_TO_KCAL, 4),
                "pc_vs_HCOO_CH3OH_dE_eps78p4_kcal_mol": round((pc["E_tzvpd_eps78p4_ha"] - (_ref_e(p1b, "E_tzvpd_ha") + _ref_e(p2b, "E_tzvpd_ha"))) * HA_TO_KCAL, 4),
            }

    # Strip raw_hess arrays from output JSON
    if rc:
        rc = {k: v for k, v in rc.items() if k != "raw_hess"}
    if pc:
        pc = {k: v for k, v in pc.items() if k != "raw_hess"}

    # Compare syn vs anti
    anti_dG298 = float(anti_irc["vs_separated_HCOOH_plus_CH3O-"]["dG_fwd_298K_qrrho_kcal_mol"])
    anti_k298 = float(anti_irc["vs_separated_HCOOH_plus_CH3O-"]["kinetics_298K_eps78p4_qrrho"]["k_eff"])
    anti_dG353 = float(anti_irc["vs_separated_HCOOH_plus_CH3O-"]["dG_fwd_353K_eps60p9_qrrho_kcal_mol"])
    anti_k353 = float(anti_irc["vs_separated_HCOOH_plus_CH3O-"]["kinetics_353K_eps60p9_qrrho"]["k_eff"])

    syn_dG298 = vs_sep_hcooh_ch3o["dG_fwd_298K_qrrho_kcal_mol"]
    syn_k298 = vs_sep_hcooh_ch3o["kinetics_298K_eps78p4_qrrho"]["k_eff"]
    syn_dG353 = vs_sep_hcooh_ch3o["dG_fwd_353K_eps60p9_qrrho_kcal_mol"]
    syn_k353 = vs_sep_hcooh_ch3o["kinetics_353K_eps60p9_qrrho"]["k_eff"]
    k_total_298 = anti_k298 + syn_k298
    k_total_353 = anti_k353 + syn_k353

    # Survival half-life of 0.1 M CH2O under pH 7-10 using effective Cannizzaro bimolecular rate on [CH2(OH)O-]
    # Note: exact speciation of CH2(OH)2 <-> CH2(OH)O- + H+ depends on pKa_CH2(OH)2 computed from sprint4_formose_valleys;
    # here we report exact pseudo-first-order half-lives per unit [CH2(OH)O-] = f_anion * [CH2O] AND compare syn/anti flux ratio.
    syn_vs_anti = {
        "anti_E_tzvpd_eps78p4_ha": float(anti_meta["E_tzvpd_ha"]),
        "syn_E_tzvpd_eps78p4_ha": e_ts78,
        "dE_syn_minus_anti_eps78p4_kcal_mol": round((e_ts78 - float(anti_meta["E_tzvpd_ha"])) * HA_TO_KCAL, 4),
        "dE_syn_minus_anti_eps60p9_kcal_mol": round((e_ts60 - float(anti_meta["E_tzvpd_eps60p9_ha"])) * HA_TO_KCAL, 4),
        "anti_dG_298K_qrrho_kcal_mol": anti_dG298,
        "syn_dG_298K_qrrho_kcal_mol": syn_dG298,
        "ddG_syn_minus_anti_298K_kcal_mol": round(syn_dG298 - anti_dG298, 4),
        "anti_k_eff_298K_M1_s1": anti_k298,
        "syn_k_eff_298K_M1_s1": syn_k298,
        "k_ratio_syn_over_anti_298K": round(syn_k298 / max(anti_k298, 1e-30), 4),
        "k_total_parallel_298K_M1_s1": k_total_298,
        "anti_dG_353K_eps60p9_qrrho_kcal_mol": anti_dG353,
        "syn_dG_353K_eps60p9_qrrho_kcal_mol": syn_dG353,
        "ddG_syn_minus_anti_353K_kcal_mol": round(syn_dG353 - anti_dG353, 4),
        "anti_k_eff_353K_M1_s1": anti_k353,
        "syn_k_eff_353K_M1_s1": syn_k353,
        "k_ratio_syn_over_anti_353K": round(syn_k353 / max(anti_k353, 1e-30), 4),
        "k_total_parallel_353K_M1_s1": k_total_353,
        "anti_nu_imag_cm1": float(anti_meta["nu_imag_cm1"]),
        "syn_nu_imag_cm1": nu_ts,
        "anti_O3_H2_A": round(dist_a(np.asarray(anti_meta["coords_ang"], dtype=float), 7, 4), 4),
        "syn_O3_H2_A": ts_meta["hydride_and_pt_diagnostics"]["O3_H2_dist_A"],
    }

    # Check CH2(OH)O- pKa from sprint4_formose_valleys (list schema) for exact pH 7-10 survival window
    d_v = load_json(REF_VALLEYS_A)
    pka_list = d_v.get("pka_uniform_tzvpd", [])
    pka_ch2oh2 = None
    pka_limitation = None
    if isinstance(pka_list, list):
        for entry in pka_list:
            if isinstance(entry, dict) and entry.get("acid_key") == "CH2(OH)2":
                pka_ch2oh2 = entry.get("pKa_bare_OH_continuum_298K")
                pka_limitation = entry.get("limitation")
    ph_window = []
    if pka_ch2oh2 is not None:
        for pH in (7.0, 8.0, 9.0, 10.0):
            f_anion = 1.0 / (1.0 + 10.0 ** (float(pka_ch2oh2) - pH))
            k_app_298 = k_total_298 * f_anion * 0.1
            k_app_298_anti = anti_k298 * f_anion * 0.1
            oh_m_298 = qc.oh_molarity_from_ph(pH, 298.15)
            oh_m_353 = qc.oh_molarity_from_ph(pH, 353.15)
            ph_window.append({
                "pH": pH,
                "pKa_CH2OH2_bare_OH_continuum_298K_ref": float(pka_ch2oh2),
                "f_CH2OHO_minus_approx": f_anion,
                "OH_M_298K_pKw14p00": oh_m_298,
                "OH_M_353K_pKw12p60": oh_m_353,
                "t_half_cannizzaro_anti_0p1M_s": (math.log(2.0) / k_app_298_anti) if k_app_298_anti > 0 else None,
                "t_half_cannizzaro_anti_plus_syn_0p1M_s": (math.log(2.0) / k_app_298) if k_app_298 > 0 else None,
                "limitation": pka_limitation,
            })

    spin_bal = qc.verify_reaction_spin_balance([0, 0], 0, [0, 0])
    out = {
        "schema_version": "1.0-exp24-s1-cannizzaro-syn",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "cycle_id": "exp24_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 1,
        "expert_id": "minimal_cell_biophysicist",
        "generated_utc": utc_now(),
        "ts_name": "TS_R09_cannizzaro_OH_syn",
        "reaction": "CH2(OH)O- + CH2O -> HCOOH + CH3O- (or concerted HCOO- + CH3OH)",
        "basis_tier": "svpd_tzvpd",
        "basis_opt": "def2-SVPD",
        "basis_sp": "def2-TZVPD",
        "method_opt_hess": "DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb=17, grid=2, def2-universal-jkfit)",
        "method_sp": "DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb=17, grid=3, def2-universal-jkfit)",
        "symmetry_pyscf_flag": False,
        "zero_coordinate_freezes": True,
        "zero_non_diffuse_anion_energies": True,
        "dipole_origin": "center_of_mass",
        "pKw_298K": qc.water_pkw(298.15),
        "pKw_353K": qc.water_pkw(353.15),
        "eps_298K": qc.water_dielectric_ref(298.15),
        "eps_353K": qc.water_dielectric_ref(353.15),
        "spin_balance": spin_bal,
        "ts_verified": bool(ts_meta["ts_verified"]),
        "irc_verified": irc_verified,
        "spontaneous_proton_transfer_to_formate_methanol": spont_pt,
        "ts_summary": {
            "E_svpd_ha": float(ts_meta["E_opt_ha"]),
            "E_tzvpd_eps78p4_ha": e_ts78,
            "E_tzvpd_eps60p9_ha": e_ts60,
            "dipole_opt_com_debye": ts_meta["dipole_opt_com_debye"],
            "dipole_tzvpd_eps78p4_com_debye": ts_sp["dipole_eps78p4_com_debye"],
            "dipole_tzvpd_eps60p9_com_debye": ts_sp["dipole_eps60p9_com_debye"],
            "max_force_eV_A": ts_meta["max_force_eV_A"],
            "n_imag": ts_meta["n_imag"],
            "nu_imag_cm1": nu_ts,
            "freqs_real_min5_cm1": ts_meta["freqs_real_min5_cm1"],
            "hydride_and_pt_diagnostics": ts_meta["hydride_and_pt_diagnostics"],
            "xyz_ang": ts_meta["xyz_ang"],
        },
        "thermo_ts_298K_rrho": th_ts_r298,
        "thermo_ts_298K_qrrho": th_ts_q298,
        "thermo_ts_353K_qrrho": th_ts_q353,
        "irc_reactant_branch": rc,
        "irc_product_branch": pc,
        "on_complex_irc_thermo": on_complex,
        "vs_separated_HCOOH_plus_CH3O-": vs_sep_hcooh_ch3o,
        "vs_separated_HCOO-_plus_CH3OH_sink": vs_sep_hcoo_ch3oh,
        "syn_vs_anti_comparison": syn_vs_anti,
        "minimal_cell_ph_window_note": ph_window,
        "checkpoints": {
            "seed": rel_path(SEED_CKPT) if SEED_CKPT.exists() else None,
            "prfo": rel_path(PRFO_CKPT) if PRFO_CKPT.exists() else None,
            "ts_hess": rel_path(TS_HESS_CKPT) if TS_HESS_CKPT.exists() else None,
            "ts_meta": rel_path(TS_META_CKPT) if TS_META_CKPT.exists() else None,
            "ts_sp": rel_path(TS_SP_CKPT) if TS_SP_CKPT.exists() else None,
        },
    }
    save_json(OUT_JSON, out)
    log(
        f"[ANALYZE] Wrote {rel_path(OUT_JSON)} | ts_verified={out['ts_verified']} irc_verified={irc_verified} "
        f"spont_PT={spont_pt} | syn dG298={syn_dG298:.3f} vs anti {anti_dG298:.3f} (ddG={syn_vs_anti['ddG_syn_minus_anti_298K_kcal_mol']:+.3f}) "
        f"k_syn/k_anti={syn_vs_anti['k_ratio_syn_over_anti_298K']:.3f}"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["seed", "prfo", "hess", "hess_split", "irc_plus", "irc_minus", "irc_hess_plus", "irc_hess_minus", "sp", "analyze"])
    parser.add_argument("--target", default="ts", choices=["ts", "plus", "minus"])
    parser.add_argument("--part", default="a", choices=["a", "b", "c"])
    parser.add_argument("--update-prfo-h", action="store_true")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--wall-budget", type=float, default=420.0)
    parser.add_argument("--refresh-hess-0", action="store_true")
    parser.add_argument("--refresh-hess-every", type=int, default=0)
    parser.add_argument("--bfgs-maxstep", type=float, default=0.14)
    args = parser.parse_args()

    if args.phase == "seed":
        phase_seed()
    elif args.phase == "prfo":
        phase_prfo(args.max_steps, args.wall_budget, args.refresh_hess_0, args.refresh_hess_every)
    elif args.phase == "hess":
        phase_hess()
    elif args.phase == "hess_split":
        phase_hess_split(args.target, args.part, update_prfo_h=args.update_prfo_h)
    elif args.phase == "irc_plus":
        phase_irc("plus", args.max_steps, args.bfgs_maxstep, args.wall_budget)
    elif args.phase == "irc_minus":
        phase_irc("minus", args.max_steps, args.bfgs_maxstep, args.wall_budget)
    elif args.phase == "irc_hess_plus":
        phase_irc_hess("plus")
    elif args.phase == "irc_hess_minus":
        phase_irc_hess("minus")
    elif args.phase == "sp":
        phase_sp()
    elif args.phase == "analyze":
        phase_analyze()


if __name__ == "__main__":
    main()
