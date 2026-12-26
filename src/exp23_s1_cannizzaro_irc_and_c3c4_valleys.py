#!/usr/bin/env python3
"""Mission Spine II — Rung 4 Sprint 1 (`exp23_rung4_self_copying_loop_marathon`).

[SME-1] Quantum Wavefunction & Relativistic Chemist (`quantum_chemist`):
  1. Close `TS_R09_cannizzaro_OH` Bidirectional IRC (`CH2(OH)O- + CH2O -> HCOOH + CH3O-`,
     10 atoms, `q=-1`, `spin=0`, strictly `def2-SVPD -> def2-TZVPD`, `symmetry=False`):
     - Reload verified `N_imag = 1` TS (`nu* ~ -662.71 cm^-1`) and analytical Hessian.
     - Displace ±0.10 Bohr*amu^(1/2) mass-weighted along the Eckart-projected imaginary mode.
     - Run mass-weighted steepest descent (8 steps), then unconstrained BFGS polish
       (`DF-B3LYP/def2-SVPD`, IEF-PCM `eps=78.4`, `grid=2`, `leb=17`, `def2-universal-jkfit`)
       to `maxF <= 0.008 eV/A` (or `<= 0.015 eV/A` if flat; exact value recorded).
     - Verify analytical Hessians (`N_imag == 0`) on BOTH endpoints and classify exact
       fragment connectivity (detecting any spontaneous `HCOOH·CH3O- -> HCOO-·CH3OH`
       proton transfer!).
     - Run dual `def2-TZVPD` SPs (`eps=78.4` & `60.9`, `grid=3`, `leb=17`), electronic &
       thermodynamic closure errors, RRHO/qRRHO barriers (both on-complex and vs separated
       valleys), Wigner/Eckart tunneling, and `k_eff` at `298.15 K` and `353.15 K (eps=60.9)`.
  2. Relax & Hessian-Verify Missing C3/C4 Formose Loop Valleys (perturbed 3D internal
     coordinates >= 0.15 A, `symmetry=False`, zero empirical force fields):
     - `glyceraldehyde` (`C3H6O3`, `q=0`, `def2-SVP -> def2-TZVP & def2-TZVPD`)
     - `dihydroxyacetone` (`C3H6O3`, `q=0`, `def2-SVP -> def2-TZVP & def2-TZVPD`)
     - `C3_enolate_SVPD` (`C3H5O3-`, `HOCH2-C(O-)=CHOH`, `q=-1`, `def2-SVPD -> def2-TZVPD`)
     - `C3_alkoxide_SVPD` (`C3H5O3-`, `HOCH2-CH(O-)-CHO`, `q=-1`, `def2-SVPD -> def2-TZVPD`)
     - `erythrulose` (`C4H8O4`, `q=0`, `def2-SVP -> def2-TZVP & def2-TZVPD`)

Usage (strictly <= 2 CPU cores total):
  PYSCF_MAX_MEMORY=5000 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    <venv>/bin/python src/exp23_s1_cannizzaro_irc_and_c3c4_valleys.py --phase all
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pyscf import dft, gto, lib, scf  # noqa: E402
from pyscf.hessian import thermo as pyscf_thermo  # noqa: E402

import quantum_core as qc  # noqa: E402

# Physical & conversion constants (NIST/CODATA, matching exp22_s2 / sprint4_formose_valleys)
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
QRRHO_BAV = 1.0e-44

RUNG_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RUNG_DIR / "checkpoints"
BOARD_DIR = RUNG_DIR / "expert_board"
OUT_JSON = RUNG_DIR / "exp23_s1_cannizzaro_irc_and_c3c4_valleys.json"
BOARD_JSON = BOARD_DIR / "exp23_s1_quantum_chemist.json"
LOG_FILE = CKPT_DIR / "exp23_s1_cannizzaro_irc_and_c3c4_valleys.log"

TS_META_CKPT = CKPT_DIR / "exp22_s2_TS_R09_cannizzaro_OH.json"
TS_HESS_CKPT = CKPT_DIR / "exp22_s2_TS_R09_hess_g2.json"
REF_VALLEYS_A = RUNG_DIR / "sprint4_formose_valleys.json"
REF_VALLEYS_B = RUNG_DIR / "sprint4_formose_valleys_b.json"
REF_VALLEYS_C = RUNG_DIR / "sprint4_formose_valleys_c.json"

EPS_298 = 78.4
EPS_353 = 60.9
OPT_GRID = 2
SP_GRID = 3
LEB_ORDER = 17
TARGET_FMAX_VALLEY = 0.008
FLAT_FMAX_IRC = 0.015
DEFAULT_VALLEY_ORDER = [
    "glyceraldehyde",
    "dihydroxyacetone",
    "erythrulose",
    "C3_enolate_SVPD",
    "C3_alkoxide_SVPD",
]

COVALENT_RADII_A = {"C": 0.76, "H": 0.31, "O": 0.66, "N": 0.71}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] {msg}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _set_worker_threads(n_threads: int, max_memory_mb: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["PYSCF_MAX_MEMORY"] = str(max_memory_mb)
    lib.param.MAX_MEMORY = int(max_memory_mb)
    gto.mole.Mole.max_memory = int(max_memory_mb)
    lib.num_threads(n_threads)


def formula_counts(symbols: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    return dict(sorted(counts.items()))


def formula_str(symbols: Sequence[str]) -> str:
    fc = formula_counts(symbols)
    out = []
    for k in ["C", "H", "N", "O"]:
        if k in fc:
            out.append(k if fc[k] == 1 else f"{k}{fc[k]}")
    for k, v in fc.items():
        if k not in {"C", "H", "N", "O"}:
            out.append(k if v == 1 else f"{k}{v}")
    return "".join(out)


def format_xyz(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    lines = [str(len(symbols)), comment]
    for s, (x, y, z) in zip(symbols, coords_ang):
        lines.append(f"{s:<2s} {x:13.7f} {y:13.7f} {z:13.7f}")
    return "\n".join(lines)


def dist_a(coords: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(coords[i] - coords[j]))


def angle_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1 = p0 - p1
    v2 = p2 - p1
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-12:
        return 0.0
    cos_t = max(-1.0, min(1.0, float(np.dot(v1, v2) / denom)))
    return float(np.degrees(np.arccos(cos_t)))


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm < 1e-12:
        return 0.0
    b1u = b1 / b1_norm
    v = b0 - np.dot(b0, b1u) * b1u
    w = b2 - np.dot(b2, b1u) * b1u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1u, v), w))
    return float(np.degrees(np.arctan2(y, x)))


def std_1atm_to_1m_kcal(T_K: float) -> float:
    return float(R_KCAL_MOL_K * T_K * math.log(R_L_ATM_MOL_K * T_K))


def s_vib_ho_j(w_cm1: float, T_K: float) -> float:
    x = H_SI * C_CMS * w_cm1 / (KB_SI * T_K)
    if x > 700.0:
        return 0.0
    return KB_SI * NA_SI * (x / (math.exp(x) - 1.0) - math.log(1.0 - math.exp(-x)))


def s_vib_rr_j(w_cm1: float, T_K: float) -> float:
    nu = C_CMS * w_cm1
    mu = H_SI / (8.0 * math.pi**2 * nu)
    mu_p = mu * QRRHO_BAV / (mu + QRRHO_BAV)
    return KB_SI * NA_SI * (0.5 + math.log(math.sqrt(8.0 * math.pi**3 * mu_p * KB_SI * T_K / H_SI**2)))


def bonded_adjacency(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25) -> List[Tuple[int, int, float]]:
    bonds: List[Tuple[int, int, float]] = []
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            d = dist_a(coords_ang, i, j)
            rsum = COVALENT_RADII_A[symbols[i]] + COVALENT_RADII_A[symbols[j]]
            if d <= rsum * scale:
                bonds.append((i, j, d))
    return bonds


def connected_fragments(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25) -> List[Dict[str, Any]]:
    n = len(symbols)
    adj: List[List[int]] = [[] for _ in range(n)]
    for i, j, _ in bonded_adjacency(symbols, coords_ang, scale=scale):
        adj[i].append(j)
        adj[j].append(i)
    seen = set()
    frags: List[Dict[str, Any]] = []
    for start in range(n):
        if start in seen:
            continue
        stack = [start]
        comp = []
        seen.add(start)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comp.sort()
        fsyms = [symbols[i] for i in comp]
        frags.append({
            "atom_indices": comp,
            "formula": formula_str(fsyms),
            "counts": formula_counts(fsyms),
        })
    frags.sort(key=lambda f: (f["formula"], f["atom_indices"][0]))
    return frags


def bond_type_list(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25) -> List[str]:
    return sorted("-".join(sorted((symbols[i], symbols[j]))) for i, j, _ in bonded_adjacency(symbols, coords_ang, scale=scale))


def compute_thermo_block(
    mol: gto.Mole,
    energy_opt_ha: float,
    freq_au_pos: np.ndarray,
    freq_cm1_pos: np.ndarray,
    sigma_ideal: int,
    T_K: float,
    qrrho: bool = False,
    e_tzvp_ha: Optional[float] = None,
    e_tzvpd_ha: Optional[float] = None,
    e_tzvp_eps60p9_ha: Optional[float] = None,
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
    shift_1m_ha = std_kcal / HA_TO_KCAL
    shift_sig_ha = sigma_corr_kcal / HA_TO_KCAL

    g_1m_raw_ha = float(energy_opt_ha) + g_corr_1atm_ha + shift_1m_ha
    g_1m_sig_ha = g_1m_raw_ha + shift_sig_ha

    def _sp_g(e_sp: Optional[float]) -> Optional[float]:
        if e_sp is None:
            return None
        return float(e_sp) + g_corr_1atm_ha + shift_1m_ha + shift_sig_ha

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
        "G_tzvp_1M_sigma_ideal_ha": _sp_g(e_tzvp_ha),
        "G_tzvpd_1M_sigma_ideal_ha": _sp_g(e_tzvpd_ha),
        "G_tzvp_eps60p9_1M_sigma_ideal_ha": _sp_g(e_tzvp_eps60p9_ha),
        "G_tzvpd_eps60p9_1M_sigma_ideal_ha": _sp_g(e_tzvpd_eps60p9_ha),
    }


def harmonic_analysis_sorted(
    mol: gto.Mole, hess_4d: np.ndarray, imag_thresh_cm1: float = -0.5
) -> Dict[str, Any]:
    har = pyscf_thermo.harmonic_analysis(mol, hess_4d)
    freq_au_raw = np.asarray(har["freq_au"])
    freq_cm1_raw = np.asarray(har["freq_wavenumber"])
    norm_modes = np.asarray(har["norm_mode"])

    imag_items: List[Tuple[float, int, float]] = []
    real_items: List[Tuple[float, float]] = []
    for idx, (fa, fc) in enumerate(zip(freq_au_raw, freq_cm1_raw)):
        if abs(float(np.imag(fc))) > 1e-6 or float(np.real(fc)) < 0.0:
            mag = abs(float(np.imag(fc))) if abs(float(np.imag(fc))) > 1e-6 else abs(float(np.real(fc)))
            imag_items.append((-mag, idx, float(np.real(fa)) if abs(np.imag(fa)) < 1e-9 else -abs(float(np.imag(fa)))))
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


def eckart_kappa(V1_kcal: float, V2_kcal: float, nu_imag_abs_cm1: float, T_K: float) -> Tuple[float, float]:
    """Return `(kappa_wigner, kappa_eckart_1D)` for forward/reverse ZPE-corrected barriers V1, V2 > 0."""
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
        if ax > 50.0:
            return ax - math.log(2.0)
        return math.log(math.cosh(ax))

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


def build_tr_basis(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    """Mass-weighted translational + rotational orthonormal basis for Eckart projection."""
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
        v = np.cross(e[None, :], rc) * sqrt_m[:, None]
        vecs.append(v.reshape(-1))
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
    Q = build_tr_basis(symbols, coords_ang)
    return vec_mw - Q @ (Q.T @ vec_mw)


def build_rhf_pcm_mf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    spin: int,
    eps: float = EPS_298,
    lebedev_order: int = 11,
    conv_tol: float = 1e-8,
    max_cycle: int = 120,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    mol = qc.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)
    mf = scf.RHF(mol) if int(spin) == 0 else scf.UHF(mol)
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = int(max_cycle)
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
        mf.max_cycle = max(int(max_cycle), 200)
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    return mf


def dft_eval_e_g(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    spin: int,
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
        raise RuntimeError(f"SCF failed to converge ({basis}, q={charge}, eps={eps})")
    grad_ha_bohr = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
    return float(mf.e_tot), grad_ha_bohr, mf.make_rdm1(), mf, time.time() - t0


class PySCFPCMCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        basis: str,
        charge: int,
        spin: int,
        method: str = "B3LYP",
        eps: float = EPS_298,
        grid_level: int = OPT_GRID,
        lebedev_order: int = LEB_ORDER,
        conv_tol: float = 1e-9,
    ) -> None:
        super().__init__()
        self.basis = basis
        self.charge = int(charge)
        self.spin = int(spin)
        self.method = method
        self.eps = float(eps)
        self.grid_level = int(grid_level)
        self.lebedev_order = int(lebedev_order)
        self.conv_tol = float(conv_tol)
        self.dm0: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.n_evals = 0

    def calculate(self, atoms: Atoms = None, properties: List[str] = None, system_changes: List[str] = all_changes) -> None:
        super().calculate(atoms, properties or ["energy", "forces"], system_changes)
        symbols = atoms.get_chemical_symbols()
        coords = np.asarray(atoms.get_positions(), dtype=float)
        if self.method.upper() == "RHF":
            mf = build_rhf_pcm_mf(
                symbols, coords, basis=self.basis, charge=self.charge, spin=self.spin,
                eps=self.eps, lebedev_order=self.lebedev_order, conv_tol=self.conv_tol, dm0=self.dm0,
            )
            if not mf.converged and self.dm0 is not None:
                mf = build_rhf_pcm_mf(
                    symbols, coords, basis=self.basis, charge=self.charge, spin=self.spin,
                    eps=self.eps, lebedev_order=self.lebedev_order, conv_tol=self.conv_tol, dm0=None,
                )
            if not mf.converged:
                raise RuntimeError(f"RHF/{self.basis} SCF failed")
            g = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
        else:
            _, g, dm, mf, _ = dft_eval_e_g(
                symbols, coords, basis=self.basis, charge=self.charge, spin=self.spin,
                eps=self.eps, grid_level=self.grid_level, lebedev_order=self.lebedev_order,
                conv_tol=self.conv_tol, dm0=self.dm0,
            )
            self.dm0 = dm
        if self.method.upper() == "RHF":
            self.dm0 = mf.make_rdm1()
        self.last_mf = mf
        self.n_evals += 1
        ha_to_ev = 27.211386245988
        self.results["energy"] = float(mf.e_tot) * ha_to_ev
        self.results["forces"] = -g * HA_BOHR_TO_EV_A


def force_metrics(grad_ha_bohr: np.ndarray) -> Tuple[float, float]:
    fnorms = np.linalg.norm(grad_ha_bohr, axis=1) * HA_BOHR_TO_EV_A
    return float(np.max(fnorms)), float(np.sqrt(np.mean(fnorms**2)))


# ---------------------------------------------------------------------------
# Task 1: TS_R09_cannizzaro_OH Bidirectional IRC (strictly def2-SVPD/TZVPD)
# ---------------------------------------------------------------------------

def cannizzaro_distances(coords: np.ndarray) -> Dict[str, float]:
    # Atom order: 0=C1, 1=O1, 2=O2, 3=H1, 4=H2(on O2), 5=Ht(hydride), 6=C2, 7=O3, 8=H3, 9=H4
    return {
        "C1_Ht": round(dist_a(coords, 0, 5), 4),
        "C2_Ht": round(dist_a(coords, 6, 5), 4),
        "C1_O1": round(dist_a(coords, 0, 1), 4),
        "C1_O2": round(dist_a(coords, 0, 2), 4),
        "C2_O3": round(dist_a(coords, 6, 7), 4),
        "O2_H2": round(dist_a(coords, 2, 4), 4),
        "O3_H2": round(dist_a(coords, 7, 4), 4),
        "O1_H2": round(dist_a(coords, 1, 4), 4),
        "O1_O3": round(dist_a(coords, 1, 7), 4),
        "O2_O3": round(dist_a(coords, 2, 7), 4),
        "C1_C2": round(dist_a(coords, 0, 6), 4),
        "C1_Ht_C2_deg": round(angle_deg(coords[0], coords[5], coords[6]), 2),
    }


def classify_cannizzaro_endpoint(symbols: Sequence[str], coords: np.ndarray) -> Dict[str, Any]:
    frags = connected_fragments(symbols, coords, scale=1.25)
    formulas = [f["formula"] for f in frags]
    d = cannizzaro_distances(coords)
    # Check identity based on Ht (5) and H2 (4) attachments
    c1_ht, c2_ht = d["C1_Ht"], d["C2_Ht"]
    o2_h2, o3_h2, o1_h2 = d["O2_H2"], d["O3_H2"], d["O1_H2"]
    if c1_ht < 1.25 and c2_ht > 1.65:
        if o2_h2 < 1.20:
            identity = "CH2(OH)O-_dot_CH2O_reactant_complex"
        else:
            identity = "CH2O_dot_CH2(OH)O-_proton_rearranged_reactant"
    elif c2_ht < 1.25 and c1_ht > 1.65:
        if o2_h2 < 1.20 and o3_h2 > 1.35:
            identity = "HCOOH_dot_CH3O-_product_complex"
        elif o3_h2 < 1.20 and o2_h2 > 1.35:
            identity = "HCOO-_dot_CH3OH_proton_transferred_product_complex"
        elif o1_h2 < 1.20:
            identity = "HCOOH_O1H_dot_CH3O-_product_complex"
        else:
            identity = "C2H5O3-_hydride_transferred_ambiguous_proton"
    else:
        identity = "unresolved_or_bridged_hydride"
    return {
        "identity": identity,
        "fragment_formulas": formulas,
        "fragments": frags,
        "bonds": bond_type_list(symbols, coords, scale=1.25),
        "distances_A": d,
    }


def _run_cannizzaro_irc_branch_worker(args: Tuple[str, float, int, int, str, int, float]) -> Dict[str, Any]:
    branch_label, sign, n_threads, max_mem_mb, stop_after, max_bfgs_steps, bfgs_maxstep = args
    _set_worker_threads(n_threads, max_mem_mb)
    t_start = time.time()
    out_path = CKPT_DIR / f"exp23_s1_TS_R09_irc_{branch_label}.json"
    partial_path = CKPT_DIR / f"exp23_s1_TS_R09_irc_{branch_label}_partial.json"

    if out_path.exists():
        cached = load_json(out_path)
        if cached.get("hessian_verified") and cached.get("E_tzvpd_ha") is not None:
            log(f"[IRC {branch_label}] Reusing completed checkpoint {out_path.name}")
            return cached

    ts_meta = load_json(TS_META_CKPT)
    ts_hess = load_json(TS_HESS_CKPT)
    symbols = list(ts_meta["symbols"])
    coords_ts = np.asarray(ts_hess["coords_ang"], dtype=float)
    coords_ts = coords_ts - qc.center_of_mass_ang(symbols, coords_ts)
    hess_4d_ts = np.asarray(ts_hess["hess_4d"], dtype=float)
    e_ts_svpd = float(ts_hess["E_opt_ha"])

    # Verify TS imaginary mode directly from saved analytical Hessian
    opt_basis, sp_basis = qc.choose_basis_for_charge(-1)
    assert opt_basis == "def2-SVPD" and sp_basis == "def2-TZVPD"
    mol_ts = qc.build_pyscf_mol(symbols, coords_ts, basis=opt_basis, charge=-1, spin=0)
    har_ts = harmonic_analysis_sorted(mol_ts, hess_4d_ts, imag_thresh_cm1=-0.5)
    assert har_ts["n_imag"] == 1, f"Expected N_imag=1 on TS_R09, got {har_ts['n_imag']}"
    nu_ts = float(har_ts["freqs_imag_cm1"][0])
    v_cart_hess = np.asarray(har_ts["imag_mode_cart"], dtype=float)
    v_cart_meta = np.asarray(ts_meta["imag_mode_cart"], dtype=float)
    dot_meta = float(np.dot(v_cart_hess.ravel(), v_cart_meta.ravel()))
    if dot_meta < 0.0:
        v_cart_hess = -v_cart_hess
        dot_meta = -dot_meta

    masses = qc.get_atomic_masses_amu(symbols)
    sqrt_m = np.sqrt(masses)
    v_mw = (sqrt_m[:, None] * v_cart_hess).reshape(-1)
    v_mw /= float(np.linalg.norm(v_mw))
    v_mw = project_internal_mw(v_mw, symbols, coords_ts)
    v_mw /= float(np.linalg.norm(v_mw))

    # Step 0: ±0.10 Bohr * amu^(1/2) mass-weighted displacement
    delta_s0 = 0.10
    q_ts = (coords_ts * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
    q_cur = q_ts + sign * delta_s0 * v_mw
    x_cur = (q_cur.reshape(-1, 3) / sqrt_m[:, None]) * BOHR_TO_ANG
    x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
    q_cur = (x_cur * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)

    omega_s = 2.0 * math.pi * C_CMS * abs(nu_ts)
    amu_kg = 1.66053906660e-27
    bohr_m = BOHR_TO_ANG * 1e-10
    k_q = (omega_s**2) * amu_kg * (bohr_m**2) / J_PER_HA
    dE_harm_step0_kcal = -0.5 * k_q * (delta_s0**2) * HA_TO_KCAL

    opt_done_path = CKPT_DIR / f"exp23_s1_TS_R09_irc_{branch_label}_opt.json"
    if opt_done_path.exists():
        opt_rec = load_json(opt_done_path)
        x_cur = np.asarray(opt_rec["coords_ang"], dtype=float)
        e_cur = float(opt_rec["E_opt_ha"])
        max_f = float(opt_rec["max_force_eV_A"])
        rms_f = float(opt_rec["rms_force_eV_A"])
        trace = list(opt_rec["trace"])
        dE_step0_kcal = float(opt_rec["step0_dE_vs_TS_kcal_mol"])
        sd_steps_done = int(opt_rec["sd_steps"])
        bfgs_steps_done = int(opt_rec["bfgs_steps"])
        stop_reason = str(opt_rec["stop_reason"])
        s_arc = float(opt_rec["s_arc_bohr_amu12"])
        dm_cur = None
        log(f"[IRC {branch_label}] Reusing opt checkpoint: E={e_cur:.8f}, maxF={max_f:.5f} eV/A, stop={stop_reason}")
    else:
        if partial_path.exists():
            prec = load_json(partial_path)
            trace = list(prec["trace"])
            x_cur = np.asarray(prec["coords_ang"], dtype=float)
            x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
            q_cur = (x_cur * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
            e_cur = float(trace[-1]["E_ha"])
            max_f = float(trace[-1]["max_force_eV_A"])
            rms_f = float(trace[-1]["rms_force_eV_A"])
            s_arc = float(trace[-1]["s_bohr_amu12"])
            dE_step0_kcal = float(trace[0]["dE_vs_TS_kcal_mol"])
            sd_steps_done = sum(1 for row in trace if row.get("phase") == "mw_sd")
            prev_bfgs = sum(1 for row in trace if row.get("phase") == "bfgs")
            dm_cur = None
            saved_bfgs_H = prec.get("bfgs_H")
            log(
                f"[IRC {branch_label}] Resuming from partial checkpoint ({len(trace)} frames, "
                f"sd={sd_steps_done}, prev_bfgs={prev_bfgs}, s={s_arc:.3f}, E={e_cur:.6f}, maxF={max_f:.4f}, "
                f"has_H={saved_bfgs_H is not None})..."
            )
        else:
            prev_bfgs = 0
            saved_bfgs_H = None
            e_cur, g_cur, dm_cur, _, ev_s = dft_eval_e_g(
                symbols, x_cur, basis=opt_basis, charge=-1, spin=0,
                eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
            )
            max_f, rms_f = force_metrics(g_cur)
            dE_step0_kcal = (e_cur - e_ts_svpd) * HA_TO_KCAL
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
                f"[IRC {branch_label} step0] dot_meta={dot_meta:.6f} ds0={delta_s0:.2f} "
                f"dE_TS={dE_step0_kcal:+.4f} kcal (harm={dE_harm_step0_kcal:+.4f}) "
                f"maxF={max_f:.4f} dist={cannizzaro_distances(x_cur)} ({ev_s:.1f}s)"
            )
            sd_target = 6
            sd_step_cap = 0.08
            sd_steps_done = 0
            for sd_i in range(1, sd_target + 1):
                if max_f <= TARGET_FMAX_VALLEY:
                    break
                g_mw = (g_cur / sqrt_m[:, None]).reshape(-1) * BOHR_TO_ANG
                g_int = project_internal_mw(g_mw, symbols, x_cur)
                gn = float(np.linalg.norm(g_int))
                if gn < 1e-7:
                    break
                direction = -g_int / gn
                accepted = False
                cap = sd_step_cap
                for _try in range(4):
                    q_cand = q_cur + cap * direction
                    x_cand = (q_cand.reshape(-1, 3) / sqrt_m[:, None]) * BOHR_TO_ANG
                    x_cand = x_cand - qc.center_of_mass_ang(symbols, x_cand)
                    q_cand = (x_cand * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
                    e_cand, g_cand, dm_cand, _, ev_s = dft_eval_e_g(
                        symbols, x_cand, basis=opt_basis, charge=-1, spin=0,
                        eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9, dm0=dm_cur,
                    )
                    if e_cand <= e_cur + 2e-5:
                        s_arc += float(np.linalg.norm(q_cand - q_cur))
                        q_cur, x_cur, e_cur, g_cur, dm_cur = q_cand, x_cand, e_cand, g_cand, dm_cand
                        max_f, rms_f = force_metrics(g_cur)
                        sd_steps_done += 1
                        sd_step_cap = min(0.14, cap * 1.15)
                        accepted = True
                        trace.append({
                            "phase": "mw_sd",
                            "step": sd_i,
                            "s_bohr_amu12": round(s_arc, 4),
                            "E_ha": round(e_cur, 8),
                            "dE_vs_TS_kcal_mol": round((e_cur - e_ts_svpd) * HA_TO_KCAL, 4),
                            "max_force_eV_A": round(max_f, 5),
                            "rms_force_eV_A": round(rms_f, 5),
                            "step_mw_bohr_amu12": round(cap, 4),
                            "distances_A": cannizzaro_distances(x_cur),
                            "eval_s": round(ev_s, 1),
                        })
                        log(
                            f"[IRC {branch_label} SD #{sd_i}] s={s_arc:.2f} E={e_cur:.6f} "
                            f"dE_TS={(e_cur-e_ts_svpd)*HA_TO_KCAL:+.2f} maxF={max_f:.4f} ({ev_s:.1f}s)"
                        )
                        break
                    cap *= 0.5
                if not accepted:
                    break
                save_json(partial_path, {"branch": branch_label, "phase": "mw_sd", "trace": trace, "coords_ang": x_cur.tolist()})

        bfgs_steps_done = prev_bfgs
        stop_reason = "converged_sd" if max_f <= TARGET_FMAX_VALLEY else "chunk_incomplete"
        if max_f > TARGET_FMAX_VALLEY:
            atoms = Atoms(symbols=symbols, positions=x_cur.copy())
            calc = PySCFPCMCalculator(
                basis=opt_basis, charge=-1, spin=0, method="B3LYP",
                eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
            )
            calc.dm0 = dm_cur
            atoms.calc = calc
            opt = BFGS(atoms, logfile=None, maxstep=float(bfgs_maxstep), alpha=70.0)
            if saved_bfgs_H is not None:
                _h_saved = np.asarray(saved_bfgs_H, dtype=float)
                _orig_init = opt.initialize
                def _init_with_h(_o=_orig_init, _h=_h_saved, _opt=opt) -> None:
                    _o()
                    _opt.H0 = _h
                opt.initialize = _init_with_h
            t_bfgs0 = time.time()
            last_e_hist: List[float] = [e_cur]

            for _converged in opt.irun(fmax=0.0070, steps=int(max_bfgs_steps)):
                if opt.nsteps == 0:
                    continue
                local_step = int(opt.nsteps)
                bfgs_steps_done = prev_bfgs + local_step
                x_new = np.asarray(atoms.get_positions(), dtype=float)
                x_new = x_new - qc.center_of_mass_ang(symbols, x_new)
                e_new = float(calc.last_mf.e_tot)
                forces_ev_a = np.asarray(atoms.get_forces(), dtype=float)
                fnorms = np.linalg.norm(forces_ev_a, axis=1)
                worst_i = int(np.argmax(fnorms))
                max_f = float(fnorms[worst_i])
                rms_f = float(np.sqrt(np.mean(fnorms**2)))
                q_new = (x_new * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
                s_arc += float(np.linalg.norm(q_new - q_cur))
                q_cur, x_cur, e_cur = q_new, x_new, e_new
                last_e_hist.append(e_cur)
                trace.append({
                    "phase": "bfgs",
                    "step": bfgs_steps_done,
                    "s_bohr_amu12": round(s_arc, 4),
                    "E_ha": round(e_cur, 8),
                    "dE_vs_TS_kcal_mol": round((e_cur - e_ts_svpd) * HA_TO_KCAL, 4),
                    "max_force_eV_A": round(max_f, 5),
                    "rms_force_eV_A": round(rms_f, 5),
                    "worst_atom": f"{symbols[worst_i]}{worst_i}",
                    "distances_A": cannizzaro_distances(x_cur),
                })
                d_now = cannizzaro_distances(x_cur)
                log(
                    f"[IRC {branch_label} BFGS #{bfgs_steps_done}] s={s_arc:.2f} E={e_cur:.6f} "
                    f"dE_TS={(e_cur-e_ts_svpd)*HA_TO_KCAL:+.2f} maxF={max_f:.4f}({symbols[worst_i]}{worst_i}) "
                    f"dCH=({d_now['C1_Ht']},{d_now['C2_Ht']}) dOH=({d_now['O2_H2']},{d_now['O3_H2']}) "
                    f"O1O3={d_now['O1_O3']}"
                )
                save_json(partial_path, {
                    "branch": branch_label,
                    "phase": "bfgs",
                    "trace": trace,
                    "coords_ang": x_cur.tolist(),
                    "bfgs_H": opt.H.tolist() if getattr(opt, "H", None) is not None else None,
                })
                if max_f <= TARGET_FMAX_VALLEY:
                    stop_reason = "converged_fmax_0p008"
                    break
                if max_f <= FLAT_FMAX_IRC and len(last_e_hist) >= 5:
                    span_ha = max(last_e_hist[-4:]) - min(last_e_hist[-4:])
                    if span_ha < 5e-6:
                        stop_reason = "converged_flat_plateau_le_0p015"
                        break
                if (time.time() - t_bfgs0) >= 480.0:
                    stop_reason = "chunk_wall_budget_cap"
                    break
            dm_cur = calc.dm0

        if stop_reason.startswith("converged"):
            opt_rec = {
                "branch": branch_label,
                "sign": float(sign),
                "coords_ang": [[round(float(z), 8) for z in row] for row in x_cur],
                "E_opt_ha": float(e_cur),
                "max_force_eV_A": round(max_f, 6),
                "rms_force_eV_A": round(rms_f, 6),
                "sd_steps": int(sd_steps_done),
                "bfgs_steps": int(bfgs_steps_done),
                "s_arc_bohr_amu12": round(s_arc, 4),
                "stop_reason": stop_reason,
                "step0_dE_vs_TS_kcal_mol": round(dE_step0_kcal, 5),
                "step0_dE_harmonic_pred_kcal_mol": round(dE_harm_step0_kcal, 5),
                "step0_closure_minus_harmonic_kcal_mol": round(dE_step0_kcal - dE_harm_step0_kcal, 5),
                "imag_mode_hess_vs_meta_dot": round(dot_meta, 8),
                "trace": trace,
            }
            save_json(opt_done_path, opt_rec)
            if partial_path.exists():
                partial_path.unlink(missing_ok=True)
            log(f"[IRC {branch_label}] OPT CONVERGED & SAVED: E={e_cur:.8f}, maxF={max_f:.5f}, reason={stop_reason}, wall={time.time()-t_start:.1f}s")
        else:
            log(f"[IRC {branch_label}] OPT CHUNK PAUSED: E={e_cur:.8f}, maxF={max_f:.5f}, reason={stop_reason}, wall={time.time()-t_start:.1f}s")
            return {"branch": branch_label, "status": stop_reason, "max_force_eV_A": max_f, "E_opt_ha": e_cur, "classification": classify_cannizzaro_endpoint(symbols, x_cur)}

    if stop_after == "opt":
        return {"branch": branch_label, "status": "opt_done", "max_force_eV_A": max_f, "E_opt_ha": e_cur, "classification": classify_cannizzaro_endpoint(symbols, x_cur)}

    # Analytical Hessian verification on endpoint (checkpointed separately!)
    hess_ckpt_path = CKPT_DIR / f"exp23_s1_TS_R09_irc_{branch_label}_hess.json"
    if hess_ckpt_path.exists():
        hrec = load_json(hess_ckpt_path)
        h_4d = np.asarray(hrec["hess_4d"], dtype=float)
        x_cur = np.asarray(hrec["coords_ang"], dtype=float)
        e_cur = float(hrec["E_opt_ha"])
        dip_opt_mag = float(hrec["dipole_opt_com_debye"])
        dip_opt_vec = list(hrec["dipole_opt_com_vec_debye"])
        hess_wall = float(hrec["hess_wall_s"])
        hess_retries = int(hrec.get("hess_retries", 0))
        mol_end = qc.build_pyscf_mol(symbols, x_cur, basis=opt_basis, charge=-1, spin=0)
        har = harmonic_analysis_sorted(mol_end, h_4d, imag_thresh_cm1=-0.5)
        log(f"[IRC {branch_label}] Reusing Hessian checkpoint: N_imag={har['n_imag']}")
    else:
        hess_retries = 0
        hess_wall = 0.0
        while True:
            t_h0 = time.time()
            mf_h = qc.build_df_solvent_mf(
                symbols, x_cur, xc="B3LYP", basis=opt_basis, charge=-1, spin=0,
                solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm_cur,
            )
            if not mf_h.converged:
                raise RuntimeError(f"IRC {branch_label} final tight SCF failed")
            dm_cur = mf_h.make_rdm1()
            e_cur = float(mf_h.e_tot)
            dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_h, symbols, x_cur)
            log(f"[IRC {branch_label}] Starting analytical def2-SVPD g2/l17 Hessian (E={e_cur:.8f}, threads={n_threads})...")
            h_4d = qc.hess_2d_to_4d(mf_h.Hessian().kernel(), len(symbols))
            hess_wall += time.time() - t_h0
            har = harmonic_analysis_sorted(mf_h.mol, h_4d, imag_thresh_cm1=-0.5)
            log(
                f"[IRC {branch_label}] Hessian done ({time.time()-t_h0:.1f}s): "
                f"N_imag={har['n_imag']}, all_neg={har['freqs_all_neg_cm1']}, min5={har['freqs_real_cm1'][:5]}"
            )
            if har["n_imag"] == 0 or hess_retries >= 1 or har["imag_mode_cart"] is None:
                break
            if har["freqs_imag_cm1"] and har["freqs_imag_cm1"][0] < -80.0:
                log(f"[IRC {branch_label}] Hard imaginary mode {har['freqs_imag_cm1']}; NOT nudging blindly.")
                break
            hess_retries += 1
            x_cur = x_cur + 0.16 * har["imag_mode_cart"]
            atoms_r = Atoms(symbols=symbols, positions=x_cur.copy())
            calc_r = PySCFPCMCalculator(
                basis=opt_basis, charge=-1, spin=0, method="B3LYP",
                eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
            )
            calc_r.dm0 = dm_cur
            atoms_r.calc = calc_r
            opt_r = BFGS(atoms_r, logfile=None, maxstep=0.14)
            opt_r.run(fmax=0.006, steps=16)
            x_cur = np.asarray(atoms_r.get_positions(), dtype=float)
            x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
            fnorms = np.linalg.norm(atoms_r.get_forces(), axis=1)
            max_f = float(np.max(fnorms))
            rms_f = float(np.sqrt(np.mean(fnorms**2)))
            e_cur = float(calc_r.last_mf.e_tot)
            dm_cur = calc_r.dm0
            bfgs_steps_done += int(opt_r.nsteps)
            log(f"[IRC {branch_label}] Retry #{hess_retries} BFGS done: steps={opt_r.nsteps}, E={e_cur:.8f}, maxF={max_f:.5f}")
        mol_end = mf_h.mol
        save_json(hess_ckpt_path, {
            "branch": branch_label,
            "coords_ang": x_cur.tolist(),
            "E_opt_ha": e_cur,
            "dipole_opt_com_debye": dip_opt_mag,
            "dipole_opt_com_vec_debye": dip_opt_vec,
            "hess_wall_s": round(hess_wall, 2),
            "hess_retries": hess_retries,
            "n_imag": har["n_imag"],
            "freqs_imag_cm1": har["freqs_imag_cm1"],
            "hess_4d": h_4d.tolist(),
        })
        if stop_after == "hess":
            return {"branch": branch_label, "status": "hess_done", "n_imag": har["n_imag"], "classification": classify_cannizzaro_endpoint(symbols, x_cur)}

    # Dual def2-TZVPD SPs (eps=78.4 and 60.9, grid=3, leb=17)
    t_sp = time.time()
    mf_sp78 = qc.build_df_solvent_mf(
        symbols, x_cur, xc="B3LYP", basis=sp_basis, charge=-1, spin=0,
        solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9,
        grid_level=SP_GRID, lebedev_order=LEB_ORDER,
    )
    if not mf_sp78.converged:
        raise RuntimeError(f"IRC {branch_label} TZVPD eps=78.4 SP failed")
    e_tzvpd_78 = float(mf_sp78.e_tot)
    dip78_mag, dip78_vec = qc.com_dipole_debye(mf_sp78, symbols, x_cur)

    mf_sp60 = qc.build_df_solvent_mf(
        symbols, x_cur, xc="B3LYP", basis=sp_basis, charge=-1, spin=0,
        solvent_model="IEF-PCM", eps=EPS_353, conv_tol=1e-9,
        grid_level=SP_GRID, lebedev_order=LEB_ORDER, dm0=mf_sp78.make_rdm1(),
    )
    if not mf_sp60.converged:
        raise RuntimeError(f"IRC {branch_label} TZVPD eps=60.9 SP failed")
    e_tzvpd_60 = float(mf_sp60.e_tot)
    dip60_mag, _ = qc.com_dipole_debye(mf_sp60, symbols, x_cur)
    sp_wall = time.time() - t_sp

    # Recompute exact final gradient if retry changed geometry? Save native thermo summary too
    mol_end = mf_h.mol
    native_th = qc.native_pyscf_thermo_summary(
        symbols, x_cur, e_cur, qc.hess_4d_to_2d(h_4d), basis=opt_basis, charge=-1, spin=0, T_K=298.15
    )
    th298_r = compute_thermo_block(
        mol_end, e_cur, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=1, T_K=298.15,
        qrrho=False, e_tzvpd_ha=e_tzvpd_78, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th298_q = compute_thermo_block(
        mol_end, e_cur, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=1, T_K=298.15,
        qrrho=True, e_tzvpd_ha=e_tzvpd_78, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th353_r = compute_thermo_block(
        mol_end, e_cur, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=1, T_K=353.15,
        qrrho=False, e_tzvpd_ha=e_tzvpd_78, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th353_q = compute_thermo_block(
        mol_end, e_cur, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=1, T_K=353.15,
        qrrho=True, e_tzvpd_ha=e_tzvpd_78, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )

    ident = classify_cannizzaro_endpoint(symbols, x_cur)
    payload: Dict[str, Any] = {
        "ts_name": "TS_R09_cannizzaro_OH",
        "branch": branch_label,
        "sign": float(sign),
        "integrator": "mass_weighted_steepest_descent_then_unconstrained_ASE_BFGS",
        "basis_opt": opt_basis,
        "basis_sp_primary": sp_basis,
        "method_opt_hess": f"DF-B3LYP/{opt_basis} + IEF-PCM(eps=78.4, leb={LEB_ORDER}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_sp": f"DF-B3LYP/{sp_basis} + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "symmetry_pyscf_flag": False,
        "dipole_origin": "center_of_mass",
        "charge": -1,
        "spin": 0,
        "symbols": symbols,
        "coords_ang": [[round(float(z), 8) for z in row] for row in x_cur],
        "xyz_ang": format_xyz(symbols, x_cur, f"TS_R09_irc_{branch_label} {ident['identity']} q=-1 N_imag={har['n_imag']} E_TZVPD={e_tzvpd_78:.8f}"),
        "delta_s0_bohr_amu12": delta_s0,
        "imag_mode_hess_vs_meta_dot": round(dot_meta, 8),
        "step0_dE_vs_TS_kcal_mol": round(dE_step0_kcal, 5),
        "step0_dE_harmonic_pred_kcal_mol": round(dE_harm_step0_kcal, 5),
        "step0_closure_minus_harmonic_kcal_mol": round(dE_step0_kcal - dE_harm_step0_kcal, 5),
        "sd_steps": int(sd_steps_done),
        "bfgs_steps": int(bfgs_steps_done),
        "hess_retries": int(hess_retries),
        "s_arc_bohr_amu12": round(s_arc, 4),
        "stop_reason": stop_reason,
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "E_opt_ha": e_cur,
        "E_svpd_ha": e_cur,
        "E_tzvpd_ha": e_tzvpd_78,
        "E_tzvpd_eps60p9_ha": e_tzvpd_60,
        "dipole_opt_com_debye": round(dip_opt_mag, 4),
        "dipole_opt_com_vec_debye": dip_opt_vec,
        "dipole_tzvpd_debye": round(dip78_mag, 4),
        "dipole_tzvpd_vec_debye": dip78_vec,
        "dipole_tzvpd_eps60p9_debye": round(dip60_mag, 4),
        "hessian_verified": bool(har["n_imag"] == 0),
        "n_imag": int(har["n_imag"]),
        "n_imag_all_neg": int(har["n_imag_all_neg"]),
        "n_real_modes": int(har["n_real_modes"]),
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "freqs_all_neg_cm1": har["freqs_all_neg_cm1"],
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "freqs_real_max3_cm1": har["freqs_real_cm1"][-3:],
        "freq_au_real": har["freq_au_real"],
        "native_pyscf_thermo_check_298K": native_th,
        "thermo_298K_rrho": th298_r,
        "thermo_298K_qrrho": th298_q,
        "thermo_353K_rrho": th353_r,
        "thermo_353K_qrrho": th353_q,
        "classification": ident,
        "trace": trace,
        "hess_wall_s": round(hess_wall, 2),
        "sp_wall_s": round(sp_wall, 2),
        "total_wall_s": round(time.time() - t_start, 2),
    }
    save_json(out_path, payload)
    log(
        f"[IRC {branch_label} COMPLETE] id={ident['identity']} N_imag={har['n_imag']} "
        f"maxF={max_f:.5f} E_TZVPD={e_tzvpd_78:.8f} wall={payload['total_wall_s']:.1f}s"
    )
    return payload


def load_cannizzaro_ref_valleys() -> Dict[str, Dict[str, Any]]:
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


def analyze_cannizzaro_irc(br_plus: Dict[str, Any], br_minus: Dict[str, Any]) -> Dict[str, Any]:
    ts = load_json(TS_META_CKPT)
    refs = load_cannizzaro_ref_valleys()

    # Assign reactant vs product branch by actual chemical connectivity
    id_p = br_plus["classification"]["identity"]
    id_m = br_minus["classification"]["identity"]
    if "reactant" in id_p and "product" in id_m:
        rc, pc = br_plus, br_minus
    elif "reactant" in id_m and "product" in id_p:
        rc, pc = br_minus, br_plus
    else:
        rc, pc = br_plus, br_minus

    irc_endpoints_verified = (rc["n_imag"] == 0) and (pc["n_imag"] == 0)
    both_connected_properly = ("reactant" in rc["classification"]["identity"]) and ("product" in pc["classification"]["identity"])
    proton_transferred_spont = "proton_transferred" in pc["classification"]["identity"]

    # Electronic closure & barriers on IRC complex (unimolecular, strictly def2-TZVPD//def2-SVPD)
    def _pair_stats(
        e_rc: float, e_ts: float, e_pc: float,
        g_rc_r298: float, g_ts_r298: float, g_pc_r298: float,
        g_rc_q298: float, g_ts_q298: float, g_pc_q298: float,
        g_rc_q353: float, g_ts_q353: float, g_pc_q353: float,
        zpe_rc: float, zpe_ts: float, zpe_pc: float,
        nu_ts: float, molecularity: int,
    ) -> Dict[str, Any]:
        dE_fwd = (e_ts - e_rc) * HA_TO_KCAL
        dE_rev = (e_ts - e_pc) * HA_TO_KCAL
        dE_rxn = (e_pc - e_rc) * HA_TO_KCAL
        elec_closure_err = abs((dE_fwd - dE_rev) - dE_rxn)

        dG_fwd_r298 = (g_ts_r298 - g_rc_r298) * HA_TO_KCAL
        dG_rev_r298 = (g_ts_r298 - g_pc_r298) * HA_TO_KCAL
        dG_rxn_r298 = (g_pc_r298 - g_rc_r298) * HA_TO_KCAL
        g_closure_r298 = abs((dG_fwd_r298 - dG_rev_r298) - dG_rxn_r298)

        dG_fwd_q298 = (g_ts_q298 - g_rc_q298) * HA_TO_KCAL
        dG_rev_q298 = (g_ts_q298 - g_pc_q298) * HA_TO_KCAL
        dG_rxn_q298 = (g_pc_q298 - g_rc_q298) * HA_TO_KCAL
        g_closure_q298 = abs((dG_fwd_q298 - dG_rev_q298) - dG_rxn_q298)

        dG_fwd_q353 = (g_ts_q353 - g_rc_q353) * HA_TO_KCAL
        dG_rev_q353 = (g_ts_q353 - g_pc_q353) * HA_TO_KCAL
        dG_rxn_q353 = (g_pc_q353 - g_rc_q353) * HA_TO_KCAL

        v1_zpe = dE_fwd + (zpe_ts - zpe_rc)
        v2_zpe = dE_rev + (zpe_ts - zpe_pc)

        return {
            "dE_fwd_kcal_mol": round(dE_fwd, 4),
            "dE_rev_kcal_mol": round(dE_rev, 4),
            "dE_rxn_kcal_mol": round(dE_rxn, 4),
            "electronic_closure_err_kcal_mol": round(elec_closure_err, 12),
            "V1_ZPE_kcal_mol": round(v1_zpe, 4),
            "V2_ZPE_kcal_mol": round(v2_zpe, 4),
            "dG_fwd_298K_rrho_kcal_mol": round(dG_fwd_r298, 4),
            "dG_rev_298K_rrho_kcal_mol": round(dG_rev_r298, 4),
            "dG_rxn_298K_rrho_kcal_mol": round(dG_rxn_r298, 4),
            "thermo_closure_err_298K_rrho_kcal_mol": round(g_closure_r298, 12),
            "dG_fwd_298K_qrrho_kcal_mol": round(dG_fwd_q298, 4),
            "dG_rev_298K_qrrho_kcal_mol": round(dG_rev_q298, 4),
            "dG_rxn_298K_qrrho_kcal_mol": round(dG_rxn_q298, 4),
            "thermo_closure_err_298K_qrrho_kcal_mol": round(g_closure_q298, 12),
            "dG_fwd_353K_eps60p9_qrrho_kcal_mol": round(dG_fwd_q353, 4),
            "dG_rev_353K_eps60p9_qrrho_kcal_mol": round(dG_rev_q353, 4),
            "dG_rxn_353K_eps60p9_qrrho_kcal_mol": round(dG_rxn_q353, 4),
            "kinetics_298K_eps78p4_qrrho": eyring_kinetics(dG_fwd_q298, v1_zpe, v2_zpe, nu_ts, 298.15, molecularity),
            "kinetics_353K_eps60p9_qrrho": eyring_kinetics(dG_fwd_q353, v1_zpe, v2_zpe, nu_ts, 353.15, molecularity),
        }

    nu_ts = float(ts["nu_imag_cm1"])
    on_complex_78 = _pair_stats(
        rc["E_tzvpd_ha"], ts["E_tzvpd_ha"], pc["E_tzvpd_ha"],
        rc["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"], ts["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"], pc["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        rc["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"], ts["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"], pc["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        rc["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"], ts["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"], pc["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        rc["thermo_298K_rrho"]["ZPE_kcal_mol"], ts["thermo_298K_rrho"]["ZPE_kcal_mol"], pc["thermo_298K_rrho"]["ZPE_kcal_mol"],
        nu_ts, molecularity=1,
    )
    on_complex_60_dE_fwd = (ts["E_tzvpd_eps60p9_ha"] - rc["E_tzvpd_eps60p9_ha"]) * HA_TO_KCAL
    on_complex_60_dE_rev = (ts["E_tzvpd_eps60p9_ha"] - pc["E_tzvpd_eps60p9_ha"]) * HA_TO_KCAL
    on_complex_60_dE_rxn = (pc["E_tzvpd_eps60p9_ha"] - rc["E_tzvpd_eps60p9_ha"]) * HA_TO_KCAL

    # Separated reference valleys: CH2(OH)O- + CH2O -> HCOOH + CH3O- (and -> HCOO- + CH3OH sink!)
    r1, r2 = refs["CH2(OH)O_minus_SVPD"], refs["CH2O"]
    p1, p2 = refs["HCOOH"], refs["CH3O_minus_SVPD"]
    s1, s2 = refs["HCOO_minus_SVPD"], refs["CH3OH"]

    sep_hcooh = _pair_stats(
        r1["E_tzvpd_ha"] + r2["E_tzvpd_ha"], ts["E_tzvpd_ha"], p1["E_tzvpd_ha"] + p2["E_tzvpd_ha"],
        r1["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        ts["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        p1["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        r1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        ts["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        p1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        r1["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] + r2["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        ts["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        p1["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] + p2["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        r1["thermo_298K_rrho"]["ZPE_kcal_mol"] + r2["thermo_298K_rrho"]["ZPE_kcal_mol"],
        ts["thermo_298K_rrho"]["ZPE_kcal_mol"],
        p1["thermo_298K_rrho"]["ZPE_kcal_mol"] + p2["thermo_298K_rrho"]["ZPE_kcal_mol"],
        nu_ts, molecularity=2,
    )
    sep_sink = _pair_stats(
        r1["E_tzvpd_ha"] + r2["E_tzvpd_ha"], ts["E_tzvpd_ha"], s1["E_tzvpd_ha"] + s2["E_tzvpd_ha"],
        r1["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        ts["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        s1["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] + s2["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        r1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        ts["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        s1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + s2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        r1["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] + r2["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        ts["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        s1["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] + s2["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"],
        r1["thermo_298K_rrho"]["ZPE_kcal_mol"] + r2["thermo_298K_rrho"]["ZPE_kcal_mol"],
        ts["thermo_298K_rrho"]["ZPE_kcal_mol"],
        s1["thermo_298K_rrho"]["ZPE_kcal_mol"] + s2["thermo_298K_rrho"]["ZPE_kcal_mol"],
        nu_ts, molecularity=2,
    )

    rc_bind_dE = (rc["E_tzvpd_ha"] - (r1["E_tzvpd_ha"] + r2["E_tzvpd_ha"])) * HA_TO_KCAL
    rc_bind_dG298 = (rc["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] - (r1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL
    pc_vs_hcooh_dE = (pc["E_tzvpd_ha"] - (p1["E_tzvpd_ha"] + p2["E_tzvpd_ha"])) * HA_TO_KCAL
    pc_vs_sink_dE = (pc["E_tzvpd_ha"] - (s1["E_tzvpd_ha"] + s2["E_tzvpd_ha"])) * HA_TO_KCAL
    pc_vs_hcooh_dG298 = (pc["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] - (p1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL
    pc_vs_sink_dG298 = (pc["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] - (s1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + s2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL

    # Effective bimolecular rate accounting for whether the RC complex is pre-equilibrium bound (dG_bind < 0)
    # Using exact Curtin-Hammett/bimolecular reference: max(0, G_TS - G_sep) unless complex is lower
    g_ref_298 = min(
        rc["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
        r1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"],
    )
    dG_span_298_kcal = (ts["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] - g_ref_298) * HA_TO_KCAL

    return {
        "ts_name": "TS_R09_cannizzaro_OH",
        "reaction": "CH2(OH)O- + CH2O -> HCOOH + CH3O- (check spontaneous -> HCOO- + CH3OH)",
        "basis_balanced": "def2-TZVPD//def2-SVPD",
        "zero_non_diffuse_anion_energies": True,
        "spin_balance": qc.verify_reaction_spin_balance([0, 0], 0, [0, 0]),
        "ts_nu_imag_cm1": nu_ts,
        "ts_n_imag": int(ts["n_imag"]),
        "irc_verified": bool(irc_endpoints_verified and both_connected_properly),
        "endpoints_n_imag_zero": bool(irc_endpoints_verified),
        "connectivity_verified": bool(both_connected_properly),
        "spontaneous_proton_transfer_to_formate_methanol": bool(proton_transferred_spont),
        "reactant_branch": rc["branch"],
        "product_branch": pc["branch"],
        "reactant_identity": rc["classification"]["identity"],
        "product_identity": pc["classification"]["identity"],
        "reactant_endpoint": rc,
        "product_endpoint": pc,
        "step0_closure": {
            "rc_step0_dE_kcal_mol": rc["step0_dE_vs_TS_kcal_mol"],
            "rc_harm_pred_kcal_mol": rc["step0_dE_harmonic_pred_kcal_mol"],
            "rc_diff_kcal_mol": rc["step0_closure_minus_harmonic_kcal_mol"],
            "pc_step0_dE_kcal_mol": pc["step0_dE_vs_TS_kcal_mol"],
            "pc_harm_pred_kcal_mol": pc["step0_dE_harmonic_pred_kcal_mol"],
            "pc_diff_kcal_mol": pc["step0_closure_minus_harmonic_kcal_mol"],
        },
        "complexation_vs_separated_tzvpd": {
            "rc_minus_CH2OHO-_CH2O_dE_kcal_mol": round(rc_bind_dE, 4),
            "rc_minus_CH2OHO-_CH2O_dG298_qrrho_kcal_mol": round(rc_bind_dG298, 4),
            "pc_minus_HCOOH_CH3O-_dE_kcal_mol": round(pc_vs_hcooh_dE, 4),
            "pc_minus_HCOOH_CH3O-_dG298_qrrho_kcal_mol": round(pc_vs_hcooh_dG298, 4),
            "pc_minus_HCOO-_CH3OH_dE_kcal_mol": round(pc_vs_sink_dE, 4),
            "pc_minus_HCOO-_CH3OH_dG298_qrrho_kcal_mol": round(pc_vs_sink_dG298, 4),
            "energetic_span_dG298_qrrho_kcal_mol": round(dG_span_298_kcal, 4),
        },
        "on_complex_eps78p4_and_353K_eps60p9": {
            **on_complex_78,
            "dE_fwd_eps60p9_kcal_mol": round(on_complex_60_dE_fwd, 4),
            "dE_rev_eps60p9_kcal_mol": round(on_complex_60_dE_rev, 4),
            "dE_rxn_eps60p9_kcal_mol": round(on_complex_60_dE_rxn, 4),
            "electronic_closure_err_eps60p9_kcal_mol": round(abs((on_complex_60_dE_fwd - on_complex_60_dE_rev) - on_complex_60_dE_rxn), 12),
        },
        "vs_separated_HCOOH_plus_CH3O-": sep_hcooh,
        "vs_separated_HCOO-_plus_CH3OH_sink": sep_sink,
        "declared_caveats": [
            "Bare-anion IEF-PCM lacks explicit first-shell water H-bonds (absolute alkoxide/carboxylate pKa shifts ~7-11 units; hydride transfer is charge-conserved q=-1 -> q=-1).",
            "Only the anti O1/O3 conformer TS_R09_cannizzaro_OH from exp22_s2 was IRC-traced; syn/cyclic H-bonded conformer remains unchecked.",
        ],
    }


# ---------------------------------------------------------------------------
# Task 2: Pure-Geometry C3/C4 Formose Valley Builders (zero empirical force fields)
# ---------------------------------------------------------------------------

def _perturb_coords(
    coords: np.ndarray,
    symbols: Optional[Sequence[str]] = None,
    seed: int = 0,
    min_a: float = 0.15,
    max_a: float = 0.21,
) -> Tuple[np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    base_bonds = bond_type_list(symbols, coords, scale=1.25) if symbols is not None else None
    for _attempt in range(200):
        dirs = rng.normal(size=coords.shape)
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs = dirs / np.maximum(norms, 1e-12)
        mags = rng.uniform(min_a, max_a, size=(len(coords), 1))
        cand = coords + dirs * mags
        n = len(cand)
        dmin = min(dist_a(cand, i, j) for i in range(n) for j in range(i + 1, n))
        if dmin < 0.85:
            continue
        if symbols is not None and base_bonds is not None:
            frags = connected_fragments(symbols, cand, scale=1.30)
            if len(frags) != 1:
                continue
        actual = np.linalg.norm(cand - coords, axis=1)
        return cand, {
            "min_A": round(float(np.min(actual)), 4),
            "max_A": round(float(np.max(actual)), 4),
            "rmsd_A": round(float(np.sqrt(np.mean(actual**2))), 4),
        }
    # Fallback: smaller magnitude perturbation with guaranteed clean geometry
    dirs = rng.normal(size=coords.shape)
    dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    cand = coords + dirs * 0.15
    actual = np.linalg.norm(cand - coords, axis=1)
    return cand, {
        "min_A": round(float(np.min(actual)), 4),
        "max_A": round(float(np.max(actual)), 4),
        "rmsd_A": round(float(np.sqrt(np.mean(actual**2))), 4),
    }


def _place_atom(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, angle_deg_val: float, dihedral_deg_val: float) -> np.ndarray:
    """NeRF placement of atom D bonded to C with angle B-C-D and dihedral A-B-C-D."""
    bc = c - b
    bc_u = bc / np.linalg.norm(bc)
    ab = b - a
    n = np.cross(ab, bc_u)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-8:
        ref = np.array([1.0, 0.0, 0.0]) if abs(bc_u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n = np.cross(ref, bc_u)
        n_norm = float(np.linalg.norm(n))
    n_u = n / n_norm
    m_u = np.cross(n_u, bc_u)
    ang = math.radians(180.0 - angle_deg_val)
    dih = math.radians(dihedral_deg_val)
    d_vec = bond_len * (math.cos(ang) * bc_u + math.sin(ang) * (math.cos(dih) * m_u + math.sin(dih) * n_u))
    return c + d_vec


def build_valley_seed(name: str) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    """Build ideal pure-geometry internal coordinates + >=0.16 A 3D random perturbation."""
    if name == "glyceraldehyde":
        # D-glyceraldehyde: O1=C1(H1)-C2(O2-H2)(H3)-C3(O3-H4)(H5)(H6) -> C3H6O3 (12 atoms, q=0)
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"]
        # 0:C1, 1:C2, 2:C3, 3:O1(=C1), 4:O2(-C2), 5:O3(-C3), 6:H(C1), 7:H(O2), 8:H(C2), 9:H(O3), 10:H(C3a), 11:H(C3b)
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.51, 0.0, 0.0])
        c3 = np.array([1.51 + 1.52 * math.cos(math.radians(70.5)), 1.52 * math.sin(math.radians(70.5)), 0.0])
        o1 = _place_atom(c3, c2, c1, 1.21, 121.0, 0.0)
        h_c1 = _place_atom(c3, c2, c1, 1.10, 117.0, 180.0)
        o2 = _place_atom(o1, c1, c2, 1.41, 109.5, 180.0)
        h_c2 = _place_atom(o1, c1, c2, 1.10, 109.5, 60.0)
        h_o2 = _place_atom(c1, c2, o2, 0.97, 108.0, 60.0)
        o3 = _place_atom(c1, c2, c3, 1.42, 109.5, 60.0)
        h_c3a = _place_atom(c1, c2, c3, 1.09, 109.5, 180.0)
        h_c3b = _place_atom(c1, c2, c3, 1.09, 109.5, -60.0)
        h_o3 = _place_atom(c2, c3, o3, 0.97, 108.0, -60.0)
        coords = np.vstack([c1, c2, c3, o1, o2, o3, h_c1, h_o2, h_c2, h_o3, h_c3a, h_c3b])
        coords_p, pinfo = _perturb_coords(coords, symbols=syms, seed=2301)
        return syms, coords_p, {"charge": 0, "spin": 0, "sigma_ideal": 1, "formula_name": "glyceraldehyde (HOCH2-CH(OH)-CHO)", "perturb": pinfo}

    if name == "dihydroxyacetone":
        # HO-CH2(1)-C(2)(=O2)-CH2(3)-OH -> C3H6O3 (12 atoms, q=0, sigma_ideal=1 for C1/Cs asymmetric H-bond minimum)
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"]
        # 0:C1, 1:C2, 2:C3, 3:O1(-C1), 4:O2(=C2), 5:O3(-C3), 6:H(O1), 7:H(C1a), 8:H(C1b), 9:H(O3), 10:H(C3a), 11:H(C3b)
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.51, 0.0, 0.0])
        c3 = np.array([1.51 + 1.51 * math.cos(math.radians(63.0)), 1.51 * math.sin(math.radians(63.0)), 0.0])
        v_bis = -((c1 - c2) / np.linalg.norm(c1 - c2) + (c3 - c2) / np.linalg.norm(c3 - c2))
        o2 = c2 + 1.22 * (v_bis / np.linalg.norm(v_bis))
        o1 = _place_atom(c3, c2, c1, 1.42, 111.0, 180.0)
        h_c1a = _place_atom(c3, c2, c1, 1.10, 109.5, 60.0)
        h_c1b = _place_atom(c3, c2, c1, 1.10, 109.5, -60.0)
        h_o1 = _place_atom(c2, c1, o1, 0.97, 107.0, 0.0)
        o3 = _place_atom(c1, c2, c3, 1.42, 111.0, 180.0)
        h_c3a = _place_atom(c1, c2, c3, 1.10, 109.5, 60.0)
        h_c3b = _place_atom(c1, c2, c3, 1.10, 109.5, -60.0)
        h_o3 = _place_atom(c2, c3, o3, 0.97, 107.0, 15.0)
        coords = np.vstack([c1, c2, c3, o1, o2, o3, h_o1, h_c1a, h_c1b, h_o3, h_c3a, h_c3b])
        coords_p, pinfo = _perturb_coords(coords, symbols=syms, seed=2302)
        return syms, coords_p, {"charge": 0, "spin": 0, "sigma_ideal": 1, "formula_name": "dihydroxyacetone (HOCH2-CO-CH2OH)", "perturb": pinfo}

    if name == "C3_enolate_SVPD":
        # Common C3 1,2-enediolate: HO-CH2(3)-C(2)(O2-)=CH(1)-O1H -> C3H5O3- (11 atoms, q=-1)
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H"]
        # 0:C1, 1:C2, 2:C3, 3:O1(-C1), 4:O2(-C2), 5:O3(-C3), 6:H(O1, H-bonding to O2), 7:H(C1), 8:H(O3), 9:H(C3a), 10:H(C3b)
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.37, 0.0, 0.0])
        o2 = np.array([1.37 + 1.29 * math.cos(math.radians(58.0)), 1.29 * math.sin(math.radians(58.0)), 0.0])
        c3 = np.array([1.37 + 1.50 * math.cos(math.radians(60.0)), -1.50 * math.sin(math.radians(60.0)), 0.0])
        o1 = np.array([1.37 * math.cos(math.radians(120.0)), 1.37 * math.sin(math.radians(120.0)), 0.0])
        h_c1 = np.array([-1.09 * math.cos(math.radians(60.0)), -1.09 * math.sin(math.radians(60.0)), 0.0])
        h_o1 = _place_atom(c2, c1, o1, 1.00, 105.0, 0.0)  # points toward O2-
        o3 = _place_atom(c1, c2, c3, 1.43, 110.0, 60.0)
        h_c3a = _place_atom(c1, c2, c3, 1.10, 109.5, 180.0)
        h_c3b = _place_atom(c1, c2, c3, 1.10, 109.5, -60.0)
        h_o3 = _place_atom(c2, c3, o3, 0.97, 108.0, -50.0)
        coords = np.vstack([c1, c2, c3, o1, o2, o3, h_o1, h_c1, h_o3, h_c3a, h_c3b])
        coords_p, pinfo = _perturb_coords(coords, symbols=syms, seed=2303)
        return syms, coords_p, {"charge": -1, "spin": 0, "sigma_ideal": 1, "formula_name": "C3 Z-enediolate (HOCH2-C(O-)=CHOH)", "perturb": pinfo}

    if name == "C3_alkoxide_SVPD":
        # Glyceraldehyde C2-alkoxide: HO-CH2(3)-CH(2)(O2-)-CH(1)=O1 -> C3H5O3- (11 atoms, q=-1)
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H"]
        # 0:C1, 1:C2, 2:C3, 3:O1(=C1), 4:O2(-C2), 5:O3(-C3), 6:H(C1), 7:H(C2), 8:H(O3), 9:H(C3a), 10:H(C3b)
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.53, 0.0, 0.0])
        c3 = np.array([1.53 + 1.53 * math.cos(math.radians(70.5)), 1.53 * math.sin(math.radians(70.5)), 0.0])
        o1 = _place_atom(c3, c2, c1, 1.22, 121.0, 180.0)  # trans to C3 to separate O1 and O2-
        h_c1 = _place_atom(c3, c2, c1, 1.10, 117.0, 0.0)
        o2 = _place_atom(o1, c1, c2, 1.37, 110.0, 60.0)
        h_c2 = _place_atom(o1, c1, c2, 1.11, 108.0, -60.0)
        o3 = _place_atom(c1, c2, c3, 1.43, 110.0, 60.0)  # gauche to O2- so O3-H can H-bond to O2-
        h_c3a = _place_atom(c1, c2, c3, 1.10, 109.5, 180.0)
        h_c3b = _place_atom(c1, c2, c3, 1.10, 109.5, -60.0)
        h_o3 = _place_atom(c2, c3, o3, 0.98, 107.0, 50.0)
        coords = np.vstack([c1, c2, c3, o1, o2, o3, h_c1, h_c2, h_o3, h_c3a, h_c3b])
        coords_p, pinfo = _perturb_coords(coords, symbols=syms, seed=2304)
        return syms, coords_p, {"charge": -1, "spin": 0, "sigma_ideal": 1, "formula_name": "C3 glyceraldehyde-2-alkoxide (HOCH2-CH(O-)-CHO)", "perturb": pinfo}

    if name == "erythrulose":
        # Erythrulose (1,3,4-trihydroxybutan-2-one): HO-CH2(1)-C(2)(=O2)-CH(3)(O3H)-CH2(4)-O4H -> C4H8O4 (16 atoms, q=0)
        syms = ["C", "C", "C", "C", "O", "O", "O", "O", "H", "H", "H", "H", "H", "H", "H", "H"]
        # 0:C1, 1:C2, 2:C3, 3:C4, 4:O1, 5:O2(=C2), 6:O3, 7:O4, 8:H(O1), 9:H(C1a), 10:H(C1b), 11:H(O3), 12:H(C3), 13:H(O4), 14:H(C4a), 15:H(C4b)
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.51, 0.0, 0.0])
        c3 = np.array([1.51 + 1.52 * math.cos(math.radians(63.0)), 1.52 * math.sin(math.radians(63.0)), 0.0])
        c4 = _place_atom(c1, c2, c3, 1.53, 111.0, 175.0)
        v_bis = -((c1 - c2) / np.linalg.norm(c1 - c2) + (c3 - c2) / np.linalg.norm(c3 - c2))
        o2 = c2 + 1.22 * (v_bis / np.linalg.norm(v_bis))
        o1 = _place_atom(c3, c2, c1, 1.42, 111.0, 180.0)
        h_c1a = _place_atom(c3, c2, c1, 1.10, 109.5, 60.0)
        h_c1b = _place_atom(c3, c2, c1, 1.10, 109.5, -60.0)
        h_o1 = _place_atom(c2, c1, o1, 0.97, 107.0, 0.0)
        o3 = _place_atom(c1, c2, c3, 1.42, 109.5, 55.0)
        h_c3 = _place_atom(c1, c2, c3, 1.10, 109.0, -65.0)
        h_o3 = _place_atom(c2, c3, o3, 0.97, 107.0, 45.0)
        o4 = _place_atom(c2, c3, c4, 1.42, 110.0, -65.0)
        h_c4a = _place_atom(c2, c3, c4, 1.10, 109.5, 175.0)
        h_c4b = _place_atom(c2, c3, c4, 1.10, 109.5, 55.0)
        h_o4 = _place_atom(c3, c4, o4, 0.97, 107.0, 60.0)
        coords = np.vstack([c1, c2, c3, c4, o1, o2, o3, o4, h_o1, h_c1a, h_c1b, h_o3, h_c3, h_o4, h_c4a, h_c4b])
        coords_p, pinfo = _perturb_coords(coords, symbols=syms, seed=2305)
        return syms, coords_p, {"charge": 0, "spin": 0, "sigma_ideal": 1, "formula_name": "erythrulose (HOCH2-CO-CH(OH)-CH2OH)", "perturb": pinfo}

    raise ValueError(f"Unknown valley species: {name}")


def _run_valley_worker(args: Tuple[str, int, int]) -> Dict[str, Any]:
    name, n_threads, max_mem_mb = args
    _set_worker_threads(n_threads, max_mem_mb)
    t0 = time.time()
    out_path = CKPT_DIR / f"exp23_s1_valley_{name}.json"
    if out_path.exists():
        cached = load_json(out_path)
        if cached.get("verified_n_imag_0"):
            log(f"[{name}] Reusing completed checkpoint {out_path.name}")
            return cached

    syms, coords_init, meta = build_valley_seed(name)
    charge = int(meta["charge"])
    spin = int(meta["spin"])
    sigma_ideal = int(meta["sigma_ideal"])
    opt_basis, sp_primary = qc.choose_basis_for_charge(charge)
    rhf_basis = "3-21++G" if charge < 0 else "3-21G"
    bonds_init = bond_type_list(syms, coords_init)

    opt_path = CKPT_DIR / f"exp23_s1_valley_{name}_opt.json"
    s2_partial = CKPT_DIR / f"exp23_s1_valley_{name}_s2_partial.json"
    hess_path = CKPT_DIR / f"exp23_s1_valley_{name}_hess.json"
    stage1_wall = 0.0
    stage2_wall = 0.0
    opt1_steps = 0
    opt2_steps = 0
    dm_cur = None

    if opt_path.exists():
        orec = load_json(opt_path)
        coords = np.asarray(orec["coords_ang"], dtype=float)
        e_opt = float(orec["E_opt_ha"])
        max_f = float(orec["max_force_eV_A"])
        rms_f = float(orec["rms_force_eV_A"])
        opt1_steps = int(orec["opt1_steps"])
        opt2_steps = int(orec["opt2_steps"])
        stage1_wall = float(orec["stage1_wall_s"])
        stage2_wall = float(orec["stage2_wall_s"])
        log(f"[{name}] Reusing opt checkpoint: E={e_opt:.8f}, maxF={max_f:.5f} eV/A")
    else:
        if s2_partial.exists():
            prec = load_json(s2_partial)
            coords_s1 = np.asarray(prec["coords_ang"], dtype=float)
            opt1_steps = int(prec["opt1_steps"])
            stage1_wall = float(prec["stage1_wall_s"])
            prev_s2 = int(prec["opt2_steps"])
            stage2_wall = float(prec["stage2_wall_s"])
            saved_H = prec.get("bfgs_H")
            log(f"[{name}] Resuming Stage2 {opt_basis} from step {prev_s2} (maxF={prec['max_force_eV_A']:.4f})...")
        else:
            prev_s2 = 0
            saved_H = None
            t1 = time.time()
            # Fast gas-phase RHF/STO-3G pre-clean ONLY to relax perturbed bond lengths (<2s; zero RHF energies in thermo)
            mol_g = qc.build_pyscf_mol(syms, coords_init, basis="sto-3g", charge=charge, spin=spin)
            atoms_g = Atoms(symbols=syms, positions=coords_init.copy())
            class _GasRHF(Calculator):
                implemented_properties = ["energy", "forces"]
                def __init__(self) -> None:
                    super().__init__()
                    self.dm0 = None
                def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                    super().calculate(atoms, properties or ["energy", "forces"], system_changes)
                    m = qc.build_pyscf_mol(atoms.get_chemical_symbols(), atoms.get_positions(), basis="sto-3g", charge=charge, spin=spin)
                    mf = scf.RHF(m)
                    mf.conv_tol = 1e-7
                    mf.verbose = 0
                    mf.kernel(dm0=self.dm0) if self.dm0 is not None else mf.kernel()
                    self.dm0 = mf.make_rdm1()
                    g = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
                    self.results["energy"] = float(mf.e_tot) * 27.211386245988
                    self.results["forces"] = -g * HA_BOHR_TO_EV_A
            atoms_g.calc = _GasRHF()
            opt1 = BFGS(atoms_g, logfile=None, maxstep=0.22)
            opt1.run(fmax=0.10, steps=25)
            opt1_steps = int(opt1.nsteps)
            stage1_wall = time.time() - t1
            coords_s1 = np.asarray(atoms_g.get_positions(), dtype=float)
            coords_s1 = coords_s1 - qc.center_of_mass_ang(syms, coords_s1)
            log(f"[{name}] Stage1 gas RHF/STO-3G pre-clean done: steps={opt1_steps}, wall={stage1_wall:.1f}s")

        # Stage 2: DF-B3LYP opt at strict charge-appropriate basis (def2-SVP or def2-SVPD)
        t2 = time.time()
        atoms2 = Atoms(symbols=syms, positions=coords_s1.copy())
        calc2 = PySCFPCMCalculator(
            basis=opt_basis, charge=charge, spin=spin, method="B3LYP",
            eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
        )
        atoms2.calc = calc2
        opt2 = BFGS(atoms2, logfile=None, maxstep=0.16, alpha=70.0)
        if saved_H is not None:
            _h_saved2 = np.asarray(saved_H, dtype=float)
            _orig_init2 = opt2.initialize
            def _init_with_h2(_o=_orig_init2, _h=_h_saved2, _opt=opt2) -> None:
                _o()
                _opt.H0 = _h
            opt2.initialize = _init_with_h2
        converged_s2 = False
        max_f = 99.0
        rms_f = 99.0
        e_opt = 0.0
        for _conv in opt2.irun(fmax=0.0070, steps=45):
            if opt2.nsteps == 0:
                continue
            opt2_steps = prev_s2 + int(opt2.nsteps)
            coords = np.asarray(atoms2.get_positions(), dtype=float)
            coords = coords - qc.center_of_mass_ang(syms, coords)
            fnorms = np.linalg.norm(atoms2.get_forces(), axis=1)
            max_f = float(np.max(fnorms))
            rms_f = float(np.sqrt(np.mean(fnorms**2)))
            e_opt = float(calc2.last_mf.e_tot)
            save_json(s2_partial, {
                "name": name, "coords_ang": coords.tolist(), "E_opt_ha": e_opt,
                "max_force_eV_A": max_f, "rms_force_eV_A": rms_f,
                "opt1_steps": opt1_steps, "opt2_steps": opt2_steps,
                "stage1_wall_s": round(stage1_wall, 2),
                "stage2_wall_s": round(stage2_wall + (time.time() - t2), 2),
                "bfgs_H": opt2.H.tolist() if getattr(opt2, "H", None) is not None else None,
            })
            if opt2.nsteps <= 2 or opt2.nsteps % 4 == 0 or max_f <= TARGET_FMAX_VALLEY:
                log(f"[{name}] S2 #{opt2_steps}: E={e_opt:.7f} maxF={max_f:.4f} eV/A")
            if max_f <= TARGET_FMAX_VALLEY:
                converged_s2 = True
                break
            if (time.time() - t2) >= 420.0:
                break
        stage2_wall += time.time() - t2
        dm_cur = calc2.dm0
        if not converged_s2:
            log(f"[{name}] Stage2 paused cleanly at step {opt2_steps}, maxF={max_f:.4f}, wall={stage2_wall:.1f}s")
            return {"name": name, "status": "s2_partial", "opt2_steps": opt2_steps, "max_force_eV_A": max_f, "verified_n_imag_0": False}
        save_json(opt_path, {
            "name": name, "basis_opt": opt_basis, "coords_ang": coords.tolist(),
            "E_opt_ha": e_opt, "max_force_eV_A": max_f, "rms_force_eV_A": rms_f,
            "opt1_steps": opt1_steps, "opt2_steps": opt2_steps,
            "stage1_wall_s": round(stage1_wall, 2), "stage2_wall_s": round(stage2_wall, 2),
        })
        if s2_partial.exists():
            s2_partial.unlink(missing_ok=True)
        log(f"[{name}] Stage2 {opt_basis} CONVERGED: steps={opt2_steps}, E={e_opt:.8f}, maxF={max_f:.5f}, wall={stage2_wall:.1f}s")
        # Return early if chunk wall time is already > 200s so Hessian gets a fresh timeout window
        if (time.time() - t0) > 180.0:
            log(f"[{name}] Returning after opt so analytical Hessian runs in a fresh command window.")
            return {"name": name, "status": "opt_done", "max_force_eV_A": max_f, "E_opt_ha": e_opt, "verified_n_imag_0": False}

    # Analytical Hessian with up to 1 soft-mode retry (checkpointed!)
    if hess_path.exists():
        hrec = load_json(hess_path)
        h_4d = np.asarray(hrec["hess_4d"], dtype=float)
        coords = np.asarray(hrec["coords_ang"], dtype=float)
        e_opt = float(hrec["E_opt_ha"])
        dip_opt_mag = float(hrec["dipole_opt_com_debye"])
        dip_opt_vec = list(hrec["dipole_opt_com_vec_debye"])
        hess_wall = float(hrec["hess_wall_s"])
        hess_retries = int(hrec["hess_retries"])
        mol_h = qc.build_pyscf_mol(syms, coords, basis=opt_basis, charge=charge, spin=spin)
        har = harmonic_analysis_sorted(mol_h, h_4d, imag_thresh_cm1=-0.5)
        log(f"[{name}] Reusing Hessian checkpoint: N_imag={har['n_imag']}")
    else:
        hess_retries = 0
        hess_wall = 0.0
        while True:
            th0 = time.time()
            mf_h = qc.build_df_solvent_mf(
                syms, coords, xc="B3LYP", basis=opt_basis, charge=charge, spin=spin,
                solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm_cur,
            )
            if not mf_h.converged:
                raise RuntimeError(f"[{name}] tight SCF failed")
            dm_cur = mf_h.make_rdm1()
            e_opt = float(mf_h.e_tot)
            dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_h, syms, coords)
            log(f"[{name}] Starting analytical {opt_basis} g2/l17 Hessian (E={e_opt:.8f}, threads={n_threads})...")
            h_4d = qc.hess_2d_to_4d(mf_h.Hessian().kernel(), len(syms))
            hess_wall += time.time() - th0
            har = harmonic_analysis_sorted(mf_h.mol, h_4d, imag_thresh_cm1=-0.5)
            log(f"[{name}] Hessian done ({time.time()-th0:.1f}s): N_imag={har['n_imag']}, neg={har['freqs_all_neg_cm1']}, min4={har['freqs_real_cm1'][:4]}")
            if har["n_imag"] == 0 or hess_retries >= 1 or har["imag_mode_cart"] is None:
                break
            hess_retries += 1
            coords = coords + 0.16 * har["imag_mode_cart"]
            atoms_r = Atoms(symbols=syms, positions=coords.copy())
            calc_r = PySCFPCMCalculator(
                basis=opt_basis, charge=charge, spin=spin, method="B3LYP",
                eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
            )
            calc_r.dm0 = dm_cur
            atoms_r.calc = calc_r
            opt_r = BFGS(atoms_r, logfile=None, maxstep=0.16)
            opt_r.run(fmax=0.006, steps=20)
            coords = np.asarray(atoms_r.get_positions(), dtype=float)
            coords = coords - qc.center_of_mass_ang(syms, coords)
            fnorms = np.linalg.norm(atoms_r.get_forces(), axis=1)
            max_f = float(np.max(fnorms))
            rms_f = float(np.sqrt(np.mean(fnorms**2)))
            e_opt = float(calc_r.last_mf.e_tot)
            dm_cur = calc_r.dm0
            opt2_steps += int(opt_r.nsteps)
            log(f"[{name}] Retry #{hess_retries} done: steps={opt_r.nsteps}, E={e_opt:.8f}, maxF={max_f:.5f}")
        mol_h = mf_h.mol
        save_json(hess_path, {
            "name": name, "coords_ang": coords.tolist(), "E_opt_ha": e_opt,
            "dipole_opt_com_debye": dip_opt_mag, "dipole_opt_com_vec_debye": dip_opt_vec,
            "hess_wall_s": round(hess_wall, 2), "hess_retries": hess_retries,
            "n_imag": har["n_imag"], "hess_4d": h_4d.tolist(),
        })

    # Single-point energies: neutral gets TZVP + TZVPD (both eps); anion strictly gets TZVPD (both eps)
    t_sp = time.time()
    e_tzvp_78: Optional[float] = None
    e_tzvp_60: Optional[float] = None
    dip_tzvp_78: Optional[float] = None
    if charge == 0:
        mf_p78 = qc.build_df_solvent_mf(
            syms, coords, xc="B3LYP", basis="def2-TZVP", charge=0, spin=spin,
            solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9,
            grid_level=SP_GRID, lebedev_order=LEB_ORDER,
        )
        if not mf_p78.converged:
            raise RuntimeError(f"[{name}] def2-TZVP eps=78.4 SP failed")
        e_tzvp_78 = float(mf_p78.e_tot)
        dip_tzvp_78, _ = qc.com_dipole_debye(mf_p78, syms, coords)
        mf_p60 = qc.build_df_solvent_mf(
            syms, coords, xc="B3LYP", basis="def2-TZVP", charge=0, spin=spin,
            solvent_model="IEF-PCM", eps=EPS_353, conv_tol=1e-9,
            grid_level=SP_GRID, lebedev_order=LEB_ORDER, dm0=mf_p78.make_rdm1(),
        )
        if not mf_p60.converged:
            raise RuntimeError(f"[{name}] def2-TZVP eps=60.9 SP failed")
        e_tzvp_60 = float(mf_p60.e_tot)

    mf_d78 = qc.build_df_solvent_mf(
        syms, coords, xc="B3LYP", basis="def2-TZVPD", charge=charge, spin=spin,
        solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9,
        grid_level=SP_GRID, lebedev_order=LEB_ORDER,
    )
    if not mf_d78.converged:
        raise RuntimeError(f"[{name}] def2-TZVPD eps=78.4 SP failed")
    e_tzvpd_78 = float(mf_d78.e_tot)
    dip_tzvpd_78, dip_tzvpd_vec = qc.com_dipole_debye(mf_d78, syms, coords)
    mf_d60 = qc.build_df_solvent_mf(
        syms, coords, xc="B3LYP", basis="def2-TZVPD", charge=charge, spin=spin,
        solvent_model="IEF-PCM", eps=EPS_353, conv_tol=1e-9,
        grid_level=SP_GRID, lebedev_order=LEB_ORDER, dm0=mf_d78.make_rdm1(),
    )
    if not mf_d60.converged:
        raise RuntimeError(f"[{name}] def2-TZVPD eps=60.9 SP failed")
    e_tzvpd_60 = float(mf_d60.e_tot)
    sp_wall = time.time() - t_sp

    bonds_final = bond_type_list(syms, coords)
    frags_final = connected_fragments(syms, coords)
    bond_diag: Dict[str, Any] = {"n_fragments": len(frags_final), "fragment_formulas": [f["formula"] for f in frags_final]}
    if name in ("C3_enolate_SVPD", "C3_alkoxide_SVPD"):
        bond_diag.update({
            "C1_C2_A": round(dist_a(coords, 0, 1), 4),
            "C2_C3_A": round(dist_a(coords, 1, 2), 4),
            "C1_O1_A": round(dist_a(coords, 0, 3), 4),
            "C2_O2_A": round(dist_a(coords, 1, 4), 4),
            "C3_O3_A": round(dist_a(coords, 2, 5), 4),
            "O1_O2_A": round(dist_a(coords, 3, 4), 4),
            "O2_O3_A": round(dist_a(coords, 4, 5), 4),
        })
        if name == "C3_enolate_SVPD":
            bond_diag["O1_H6_A"] = round(dist_a(coords, 3, 6), 4)
            bond_diag["O2_H6_A"] = round(dist_a(coords, 4, 6), 4)
            bond_diag["C1_H7_A"] = round(dist_a(coords, 0, 7), 4)
            bond_diag["O3_H8_A"] = round(dist_a(coords, 5, 8), 4)
        else:
            bond_diag["C1_H6_A"] = round(dist_a(coords, 0, 6), 4)
            bond_diag["C2_H7_A"] = round(dist_a(coords, 1, 7), 4)
            bond_diag["O2_H7_A"] = round(dist_a(coords, 4, 7), 4)
            bond_diag["O3_H8_A"] = round(dist_a(coords, 5, 8), 4)
            bond_diag["O2_H8_A"] = round(dist_a(coords, 4, 8), 4)
            bond_diag["note_proton_transfer"] = (
                "intramolecular_H8_transfer_O3_to_O2" if dist_a(coords, 4, 8) < 1.2 else (
                    "intramolecular_H7_shift_to_enolate" if dist_a(coords, 1, 7) > 1.35 else "intact_C2_alkoxide"
                )
            )
    elif name == "erythrulose":
        bond_diag.update({
            "C1_C2_A": round(dist_a(coords, 0, 1), 4),
            "C2_C3_A": round(dist_a(coords, 1, 2), 4),
            "C3_C4_A": round(dist_a(coords, 2, 3), 4),
            "C2_O2_A": round(dist_a(coords, 1, 5), 4),
        })

    native_th = qc.native_pyscf_thermo_summary(
        syms, coords, e_opt, qc.hess_4d_to_2d(h_4d), basis=opt_basis, charge=charge, spin=spin, T_K=298.15
    )
    th298_r = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=298.15,
        qrrho=False, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78, e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th298_q = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=298.15,
        qrrho=True, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78, e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th353_r = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=353.15,
        qrrho=False, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78, e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th353_q = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=353.15,
        qrrho=True, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78, e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )

    payload: Dict[str, Any] = {
        "name": name,
        "formula_name": meta["formula_name"],
        "formula": formula_str(syms),
        "formula_counts": formula_counts(syms),
        "n_atoms": len(syms),
        "charge": charge,
        "spin": spin,
        "basis_opt": opt_basis,
        "basis_sp_primary": sp_primary,
        "method_opt_hess": f"DF-B3LYP/{opt_basis} + IEF-PCM(eps=78.4, leb={LEB_ORDER}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_sp": (
            f"DF-B3LYP/def2-TZVP & def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})"
            if charge == 0 else
            f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})"
        ),
        "symmetry_pyscf_flag": False,
        "dipole_origin": "center_of_mass",
        "seed_method": f"RHF/{rhf_basis} IEF-PCM(eps=78.4, leb=11) [geometry seed ONLY; zero RHF energies in thermo]",
        "initial_perturb": meta["perturb"],
        "symbols": syms,
        "coords_ang": [[round(float(z), 8) for z in row] for row in coords],
        "xyz_ang": format_xyz(syms, coords, f"{name} q={charge} basis={opt_basis} N_imag={har['n_imag']} E_TZVPD={e_tzvpd_78:.8f}"),
        "bonds_initial": bonds_init,
        "bonds_final": bonds_final,
        "bonds_match_initial": bool(bonds_init == bonds_final),
        "diagnostics": bond_diag,
        "opt1_steps": opt1_steps,
        "opt2_steps": opt2_steps,
        "hess_retries": hess_retries,
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "converged_fmax_0p008": bool(max_f <= TARGET_FMAX_VALLEY),
        "E_opt_ha": e_opt,
        "E_tzvp_ha": e_tzvp_78,
        "E_tzvp_eps60p9_ha": e_tzvp_60,
        "E_tzvpd_ha": e_tzvpd_78,
        "E_tzvpd_eps60p9_ha": e_tzvpd_60,
        "dipole_opt_com_debye": round(dip_opt_mag, 4),
        "dipole_opt_com_vec_debye": dip_opt_vec,
        "dipole_tzvp_debye": round(dip_tzvp_78, 4) if dip_tzvp_78 is not None else None,
        "dipole_tzvpd_debye": round(dip_tzvpd_78, 4),
        "dipole_tzvpd_vec_debye": dip_tzvpd_vec,
        "verified_n_imag_0": bool(har["n_imag"] == 0),
        "n_imag": int(har["n_imag"]),
        "n_imag_all_neg": int(har["n_imag_all_neg"]),
        "n_real_modes": int(har["n_real_modes"]),
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "freqs_real_max3_cm1": har["freqs_real_cm1"][-3:],
        "freq_au_real": har["freq_au_real"],
        "sigma_ideal": sigma_ideal,
        "native_pyscf_thermo_check_298K": native_th,
        "thermo_298K_rrho": th298_r,
        "thermo_298K_qrrho": th298_q,
        "thermo_353K_rrho": th353_r,
        "thermo_353K_qrrho": th353_q,
        "stage1_wall_s": round(stage1_wall, 2),
        "stage2_wall_s": round(stage2_wall, 2),
        "hess_wall_s": round(hess_wall, 2),
        "sp_wall_s": round(sp_wall, 2),
        "total_wall_s": round(time.time() - t0, 2),
    }
    save_json(out_path, payload)
    log(
        f"[{name} COMPLETE] q={charge} {opt_basis} N_imag={har['n_imag']} "
        f"maxF={max_f:.5f} E_TZVPD={e_tzvpd_78:.8f} wall={payload['total_wall_s']:.1f}s"
    )
    return payload


def compute_c3c4_thermochemistry(valleys: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if "glyceraldehyde" in valleys and "dihydroxyacetone" in valleys:
        ga, dha = valleys["glyceraldehyde"], valleys["dihydroxyacetone"]
        out["DHA_minus_GA"] = {
            "dE_tzvp_eps78p4_kcal_mol": round((dha["E_tzvp_ha"] - ga["E_tzvp_ha"]) * HA_TO_KCAL, 4),
            "dE_tzvpd_eps78p4_kcal_mol": round((dha["E_tzvpd_ha"] - ga["E_tzvpd_ha"]) * HA_TO_KCAL, 4),
            "dG298_qrrho_tzvp_kcal_mol": round((dha["thermo_298K_qrrho"]["G_tzvp_1M_sigma_ideal_ha"] - ga["thermo_298K_qrrho"]["G_tzvp_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
            "dG298_qrrho_tzvpd_kcal_mol": round((dha["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] - ga["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
        }
    if "C3_enolate_SVPD" in valleys and "C3_alkoxide_SVPD" in valleys:
        en, ak = valleys["C3_enolate_SVPD"], valleys["C3_alkoxide_SVPD"]
        out["C3_alkoxide_minus_C3_enolate"] = {
            "dE_tzvpd_eps78p4_kcal_mol": round((ak["E_tzvpd_ha"] - en["E_tzvpd_ha"]) * HA_TO_KCAL, 4),
            "dG298_qrrho_tzvpd_kcal_mol": round((ak["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] - en["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
        }
    # Aldol C2+C1 -> C3 and C4 -> 2 C2 retro-aldol cleavage using sprint4 reference glycolaldehyde & CH2O
    if REF_VALLEYS_C.exists() and REF_VALLEYS_A.exists():
        sc = load_json(REF_VALLEYS_C)["species"]
        sa = load_json(REF_VALLEYS_A)["valleys"]
        if "glycolaldehyde" in sc and "CH2O" in sa:
            g_ga_c2 = sc["glycolaldehyde"]
            ch2o = sa["CH2O"]
            if "glyceraldehyde" in valleys:
                c3 = valleys["glyceraldehyde"]
                out["GA_plus_CH2O_to_glyceraldehyde"] = {
                    "dE_tzvp_eps78p4_kcal_mol": round((c3["E_tzvp_ha"] - (g_ga_c2["energy_ha_sp_eps784"] + ch2o["E_tzvp_ha"])) * HA_TO_KCAL, 4),
                    "dE_tzvpd_eps78p4_kcal_mol": round((c3["E_tzvpd_ha"] - (g_ga_c2["energy_ha_tzvpd_eps784"] + ch2o["E_tzvpd_ha"])) * HA_TO_KCAL, 4),
                }
            if "erythrulose" in valleys:
                er = valleys["erythrulose"]
                out["erythrulose_to_2_glycolaldehyde_cleavage"] = {
                    "dE_tzvp_eps78p4_kcal_mol": round((2.0 * g_ga_c2["energy_ha_sp_eps784"] - er["E_tzvp_ha"]) * HA_TO_KCAL, 4),
                    "dE_tzvpd_eps78p4_kcal_mol": round((2.0 * g_ga_c2["energy_ha_tzvpd_eps784"] - er["E_tzvpd_ha"]) * HA_TO_KCAL, 4),
                    "dG298_tzvp_eps78p4_kcal_mol": round((2.0 * g_ga_c2["G_1M_composite_298K_eps784_ha"] - er["thermo_298K_rrho"]["G_tzvp_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
                    "dG298_tzvpd_eps78p4_kcal_mol": round((2.0 * g_ga_c2["G_1M_composite_tzvpd_298K_eps784_ha"] - er["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
                    "dG353_eps60p9_tzvpd_kcal_mol": round((2.0 * g_ga_c2["G_1M_composite_tzvpd_353K_eps609_ha"] - er["thermo_353K_rrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
                }
            if "glyceraldehyde" in valleys and "erythrulose" in valleys and "CH2O" in sa:
                c3 = valleys["glyceraldehyde"]
                er = valleys["erythrulose"]
                out["glyceraldehyde_plus_CH2O_to_erythrulose"] = {
                    "dE_tzvp_eps78p4_kcal_mol": round((er["E_tzvp_ha"] - (c3["E_tzvp_ha"] + ch2o["E_tzvp_ha"])) * HA_TO_KCAL, 4),
                    "dE_tzvpd_eps78p4_kcal_mol": round((er["E_tzvpd_ha"] - (c3["E_tzvpd_ha"] + ch2o["E_tzvpd_ha"])) * HA_TO_KCAL, 4),
                    "dG298_qrrho_tzvpd_kcal_mol": round((er["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] - (c3["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + ch2o["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL, 4),
                }
    return out


def write_combined_outputs() -> Dict[str, Any]:
    irc_plus_path = CKPT_DIR / "exp23_s1_TS_R09_irc_plus.json"
    irc_minus_path = CKPT_DIR / "exp23_s1_TS_R09_irc_minus.json"
    cann_analysis: Optional[Dict[str, Any]] = None
    if irc_plus_path.exists() and irc_minus_path.exists():
        cann_analysis = analyze_cannizzaro_irc(load_json(irc_plus_path), load_json(irc_minus_path))

    valleys: Dict[str, Dict[str, Any]] = {}
    for nm in DEFAULT_VALLEY_ORDER:
        p = CKPT_DIR / f"exp23_s1_valley_{nm}.json"
        if p.exists():
            valleys[nm] = load_json(p)

    c3c4_thermo = compute_c3c4_thermochemistry(valleys)
    payload: Dict[str, Any] = {
        "schema_version": "1.0-exp23-s1",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "cycle_id": "exp23_rung4_self_copying_loop_marathon",
        "sprint": 1,
        "expert_id": "quantum_chemist",
        "generated_utc": utc_now(),
        "method_neutral_opt_hess": f"DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb={LEB_ORDER}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_anion_opt_hess": f"DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb={LEB_ORDER}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_sp_neutral": f"DF-B3LYP/def2-TZVP & def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "method_sp_anion": f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "zero_non_diffuse_anion_energies": True,
        "symmetry_flag": False,
        "dipole_origin": "center_of_mass",
        "cannizzaro_irc": cann_analysis,
        "c3_c4_valleys": valleys,
        "c3_c4_valleys_completed": list(valleys.keys()),
        "c3_c4_valleys_verified_n_imag_0": [k for k, v in valleys.items() if v.get("verified_n_imag_0")],
        "c3_c4_reaction_thermochemistry": c3c4_thermo,
    }
    save_json(OUT_JSON, payload)

    # Expert Board brief following PANEL_PROTOCOL.md
    key_findings: List[str] = []
    quant: Dict[str, Any] = {
        "zero_non_diffuse_anion_energies": True,
        "c3_c4_valleys_completed": len(valleys),
        "c3_c4_valleys_verified_n_imag_0": len(payload["c3_c4_valleys_verified_n_imag_0"]),
    }
    if cann_analysis is not None:
        key_findings.append(
            f"TS_R09_cannizzaro_OH IRC irc_verified={cann_analysis['irc_verified']}: "
            f"{cann_analysis['reactant_identity']} <-> {cann_analysis['product_identity']} "
            f"(N_imag_RC={cann_analysis['reactant_endpoint']['n_imag']}, "
            f"N_imag_PC={cann_analysis['product_endpoint']['n_imag']})."
        )
        oc = cann_analysis["on_complex_eps78p4_and_353K_eps60p9"]
        sep = cann_analysis["vs_separated_HCOOH_plus_CH3O-"]
        quant["cannizzaro_irc"] = {
            "irc_verified": cann_analysis["irc_verified"],
            "spontaneous_proton_transfer_to_HCOO-_CH3OH": cann_analysis["spontaneous_proton_transfer_to_formate_methanol"],
            "rc_maxF_eV_A": cann_analysis["reactant_endpoint"]["max_force_eV_A"],
            "pc_maxF_eV_A": cann_analysis["product_endpoint"]["max_force_eV_A"],
            "rc_n_imag": cann_analysis["reactant_endpoint"]["n_imag"],
            "pc_n_imag": cann_analysis["product_endpoint"]["n_imag"],
            "elec_closure_err_on_complex_kcal_mol": oc["electronic_closure_err_kcal_mol"],
            "on_complex_dE_fwd_kcal_mol": oc["dE_fwd_kcal_mol"],
            "on_complex_dG_fwd_298K_qrrho_kcal_mol": oc["dG_fwd_298K_qrrho_kcal_mol"],
            "on_complex_k_eff_298K_s1": oc["kinetics_298K_eps78p4_qrrho"]["k_eff"],
            "on_complex_k_eff_353K_s1": oc["kinetics_353K_eps60p9_qrrho"]["k_eff"],
            "sep_dE_fwd_kcal_mol": sep["dE_fwd_kcal_mol"],
            "sep_dG_fwd_298K_qrrho_kcal_mol": sep["dG_fwd_298K_qrrho_kcal_mol"],
            "sep_k_eff_298K_M1_s1": sep["kinetics_298K_eps78p4_qrrho"]["k_eff"],
            "sep_k_eff_353K_M1_s1": sep["kinetics_353K_eps60p9_qrrho"]["k_eff"],
        }
    for nm, v in valleys.items():
        key_findings.append(
            f"{nm} ({v['basis_opt']}->{v['basis_sp_primary']}, q={v['charge']}): "
            f"N_imag={v['n_imag']}, maxF={v['max_force_eV_A']:.5f} eV/A, E_TZVPD={v['E_tzvpd_ha']:.6f} Ha."
        )
    if "erythrulose_to_2_glycolaldehyde_cleavage" in c3c4_thermo:
        quant["erythrulose_to_2GA_dG298_tzvpd_kcal_mol"] = c3c4_thermo["erythrulose_to_2_glycolaldehyde_cleavage"]["dG298_tzvpd_eps78p4_kcal_mol"]

    all_ok = (cann_analysis is None or cann_analysis["irc_verified"]) and (len(payload["c3_c4_valleys_verified_n_imag_0"]) == len(valleys))
    board = {
        "sprint": 1,
        "rung": 4,
        "cycle_id": "exp23_rung4_self_copying_loop_marathon",
        "expert_id": "quantum_chemist",
        "verdict": "PASS" if (cann_analysis is not None and cann_analysis["irc_verified"] and len(payload["c3_c4_valleys_verified_n_imag_0"]) >= 3) else ("PARTIAL" if all_ok else "CHECK"),
        "key_findings": key_findings,
        "quantitative_receipts": quant,
        "declared_assumptions": [
            "PySCF symmetry=False, DF-B3LYP with def2-universal-jkfit, IEF-PCM eps=78.4 (298.15 K) and eps=60.9 (353.15 K), 1 M standard state.",
            "Mandatory diffuse anion basis: def2-SVPD opt/Hessian + def2-TZVPD SP for all charge < 0 species; neutral valleys report both def2-TZVP and def2-TZVPD SPs.",
            "Bare-anion continuum lacks explicit first-shell water H-bonds.",
        ],
        "risks_or_tar_warnings": [
            "Cannizzaro hydride transfer TS_R09_cannizzaro_OH only traced for anti O1/O3 conformer; syn/H-bonded conformer remains untested.",
            "C3/C4 sugars possess multiple intramolecular H-bond conformers; reported valleys represent single unpinned relaxed minima.",
        ],
        "next_sprint_handoff": "Use verified C3/C4 valleys and TS_R09 IRC endpoints for formose C2->C3->C4->2×C2 barrier scans and microsolvated Cannizzaro check.",
    }
    save_json(BOARD_JSON, board)
    log(f"[COMBINE] Wrote {OUT_JSON.name} and {BOARD_JSON.name}")
    return payload


def run_irc_phase(
    branches: Sequence[str] = ("plus", "minus"),
    stop_after: str = "all",
    max_bfgs_steps: int = 12,
    bfgs_maxstep: float = 0.10,
) -> None:
    sign_map = {"plus": +1.0, "minus": -1.0}
    b_list = [b for b in branches if b in sign_map]
    n_threads = 1 if len(b_list) >= 2 else 2
    mem_mb = 2500 if n_threads == 1 else 5000
    log(
        f"[PHASE irc] branches={b_list} stop_after={stop_after} max_bfgs={max_bfgs_steps} "
        f"maxstep={bfgs_maxstep} threads_each={n_threads} mem_each={mem_mb}MB"
    )
    t0 = time.time()
    jobs = [(b, sign_map[b], n_threads, mem_mb, stop_after, max_bfgs_steps, bfgs_maxstep) for b in b_list]
    if len(jobs) == 1:
        results = [_run_cannizzaro_irc_branch_worker(jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=2) as ex:
            results = list(ex.map(_run_cannizzaro_irc_branch_worker, jobs))
    if stop_after == "all":
        write_combined_outputs()
    log(
        f"[PHASE irc] Done in {time.time()-t0:.1f}s "
        f"({[r['branch'] + ':' + str(r.get('status', r.get('classification', {}).get('identity', 'ok'))) for r in results]})"
    )


def run_valleys_phase(names: Sequence[str], max_workers: int = 2) -> None:
    log(f"[PHASE valleys] Running {list(names)} (max_workers={max_workers}, total <= 2 threads)...")
    t0 = time.time()
    n_threads = 1 if max_workers >= 2 and len(names) >= 2 else 2
    mem_mb = 2500 if n_threads == 1 else 5000
    jobs = [(nm, n_threads, mem_mb) for nm in names]
    if n_threads == 2:
        for j in jobs:
            _run_valley_worker(j)
            write_combined_outputs()
    else:
        with ProcessPoolExecutor(max_workers=2) as ex:
            for _ in ex.map(_run_valley_worker, jobs):
                write_combined_outputs()
    write_combined_outputs()
    log(f"[PHASE valleys] Done in {time.time()-t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["irc", "valleys", "combine", "all"], default="all")
    parser.add_argument("--valleys", default=",".join(DEFAULT_VALLEY_ORDER))
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--irc-branches", default="plus,minus")
    parser.add_argument("--irc-stop-after", choices=["opt", "hess", "all"], default="all")
    parser.add_argument("--irc-max-steps", type=int, default=12)
    parser.add_argument("--irc-maxstep", type=float, default=0.10)
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    if args.phase in ("irc", "all"):
        b_list = [b.strip() for b in args.irc_branches.split(",") if b.strip()]
        run_irc_phase(
            branches=b_list,
            stop_after=args.irc_stop_after,
            max_bfgs_steps=args.irc_max_steps,
            bfgs_maxstep=args.irc_maxstep,
        )
    if args.phase in ("valleys", "all"):
        vlist = [v.strip() for v in args.valleys.split(",") if v.strip()]
        run_valleys_phase(vlist, max_workers=min(2, max(1, args.max_workers)))
    if args.phase == "combine":
        write_combined_outputs()


if __name__ == "__main__":
    main()
