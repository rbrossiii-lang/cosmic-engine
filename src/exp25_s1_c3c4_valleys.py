#!/usr/bin/env python3
"""Mission Spine II — Rung 4 Sprint 1 (`exp24_rung4_self_copying_loop_marathon`).

[SME-1] Quantum Wavefunction & Relativistic Chemist (`quantum_chemist`):
Uniform-tier, unconstrained `N_imag = 0` aqueous valleys (`DF-B3LYP` + `IEF-PCM`,
`auxbasis="def2-universal-jkfit"`, `symmetry=False`, zero coordinate freezes):

  Priority 1 (Resume from saved step-14 BFGS checkpoints):
    - `glyceraldehyde` (`C3H6O3`, q=0, `def2-SVP` opt/Hessian + `def2-TZVP`/`def2-TZVPD` SP at eps=78.4 & 60.9)
    - `dihydroxyacetone` (`C3H6O3`, q=0, same)

  Priority 2 (Fresh scrambled >=0.25 A 3D starts, strictly diffuse `def2-SVPD` opt/Hessian + `def2-TZVPD` SP):
    - `C3_aldol_alkoxide_SVPD` (`O=CH-CH(OH)-CH2O-`, `C3H5O3-`, q=-1, spin=0 — exact aldol product of `glycolaldehyde_enolate + CH2O`)
    - `C3_enolate_SVPD` (`HOCH2-C(O-)=CHOH`, `C3H5O3-`, q=-1, spin=0 — deprotonated C3 enolate for second aldol step)

  Priority 3 (Time-permitting inside sprint budget; atomic BFGS checkpointing every step):
    - `erythrulose` (`HOCH2-C(=O)-CH(OH)-CH2OH`, `C4H8O4`, q=0, `def2-SVP` opt/Hessian + `def2-TZVP`/`def2-TZVPD` SP)

  Reference SP Alignment & Balanced Aqueous Thermochemistry (298.15 K eps=78.4 & 353.15 K eps=60.9, RRHO & qRRHO, 1 M):
    - Recomputes exact `DF-B3LYP/def2-TZVPD` (`grid=3`, `leb=17`, `eps=78.4` & `60.9`) SPs at verified geometries
      of `glycolaldehyde_enolate_SVPD` and `CH2O` so all reaction partners share an identical energy/grid tier.
    - Evaluates exact atom/charge/spin-balanced thermochemistry for:
        1) `glyceraldehyde <-> dihydroxyacetone`
        2) `glycolaldehyde_enolate_SVPD + CH2O -> C3_aldol_alkoxide_SVPD`
        3) `C3_aldol_alkoxide_SVPD <-> C3_enolate_SVPD`
        4) `glycolaldehyde_enolate_SVPD + CH2O -> C3_enolate_SVPD`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

# NIST / CODATA physical constants
HA_TO_KCAL = 627.5094740631
HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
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
OUT_JSON = RUNG_DIR / "exp24_s1_c3c4_valleys.json"
BOARD_JSON = BOARD_DIR / "exp24_s1_quantum_chemist.json"
LOG_FILE = CKPT_DIR / "exp24_s1_c3c4_valleys.log"

REF_VALLEYS_A = RUNG_DIR / "sprint4_formose_valleys.json"
REF_VALLEYS_C = RUNG_DIR / "sprint4_formose_valleys_c.json"
REF_ENOLATE_CKPT = CKPT_DIR / "s4_shard_c_glycolaldehyde_enolate_SVPD.json"
REF_SP_CACHE = CKPT_DIR / "exp24_s1_ref_sp_aligned.json"

EPS_298 = 78.4
EPS_353 = 60.9
S1_GRID = 1
S1_LEB = 11
OPT_GRID = 2
SP_GRID = 3
LEB_ORDER = 17
TARGET_FMAX_VALLEY = 0.008
S1_FMAX_ANION = 0.035

ALL_SPECIES = [
    "glyceraldehyde",
    "dihydroxyacetone",
    "C3_aldol_alkoxide_SVPD",
    "C3_enolate_SVPD",
    "erythrulose",
]

COVALENT_RADII_A = {"C": 0.76, "H": 0.31, "O": 0.66, "N": 0.71}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] {msg}"
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    try:
        print(line, flush=True)
    except BrokenPipeError:
        pass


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


def bonded_adjacency(
    symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25
) -> List[Tuple[int, int, float]]:
    bonds: List[Tuple[int, int, float]] = []
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            d = dist_a(coords_ang, i, j)
            rsum = COVALENT_RADII_A[symbols[i]] + COVALENT_RADII_A[symbols[j]]
            if d <= rsum * scale:
                bonds.append((i, j, d))
    return bonds


def connected_fragments(
    symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25
) -> List[Dict[str, Any]]:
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
    return sorted(
        "-".join(sorted((symbols[i], symbols[j])))
        for i, j, _ in bonded_adjacency(symbols, coords_ang, scale=scale)
    )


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
    return KB_SI * NA_SI * (
        0.5 + math.log(math.sqrt(8.0 * math.pi**3 * mu_p * KB_SI * T_K / H_SI**2))
    )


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
                ds_j += (wt * s_vib_ho_j(float(w), T_K) + (1.0 - wt) * s_vib_rr_j(float(w), T_K)) - s_vib_ho_j(
                    float(w), T_K
                )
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
    h_2d = qc.hess_4d_to_2d(hess_4d)
    cart_eigs = np.linalg.eigvalsh(0.5 * (h_2d + h_2d.T))

    imag_items: List[Tuple[float, int, float]] = []
    real_items: List[Tuple[float, float]] = []
    for idx, (fa, fc) in enumerate(zip(freq_au_raw, freq_cm1_raw)):
        if abs(float(np.imag(fc))) > 1e-6 or float(np.real(fc)) < 0.0:
            mag = abs(float(np.imag(fc))) if abs(float(np.imag(fc))) > 1e-6 else abs(float(np.real(fc)))
            imag_items.append((-mag, idx, -abs(float(np.imag(fa))) if abs(float(np.imag(fa))) > 1e-9 else float(np.real(fa))))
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

    freq_au_pos, n_filtered = qc.filter_positive_real_freqs_au(freq_au_raw)

    return {
        "n_imag": len(sig_imag),
        "n_imag_all_neg": len(all_neg),
        "n_real_modes": len(real_items),
        "n_filtered_nonpos": int(n_filtered),
        "freqs_imag_cm1": [round(x[0], 3) for x in sig_imag],
        "freqs_all_neg_cm1": [round(x[0], 3) for x in all_neg],
        "freqs_real_cm1": [round(x[0], 3) for x in real_items],
        "freq_au_real": [round(x[1], 8) for x in real_items],
        "freq_au_pos_arr": freq_au_pos,
        "freq_cm1_pos_arr": np.array([x[0] for x in real_items if x[1] > 0.0], dtype=float),
        "cartesian_hessian_eigenvalues_ha_bohr2": [round(float(v), 7) for v in cart_eigs],
        "imag_mode_cart": imag_mode_cart,
    }


def _place_atom(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, angle_deg_val: float, dihedral_deg_val: float
) -> np.ndarray:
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


def _perturb_coords(
    coords: np.ndarray,
    symbols: Sequence[str],
    seed: int,
    min_a: float = 0.25,
    max_a: float = 0.30,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Random 3D scramble with every atom displaced >= min_a while preserving valid single-fragment geometry."""
    rng = np.random.default_rng(seed)
    n = len(coords)
    for _attempt in range(1500):
        dirs = rng.normal(size=coords.shape)
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        mags = rng.uniform(min_a, max_a, size=(n, 1))
        cand = coords + dirs * mags
        dmin = min(dist_a(cand, i, j) for i in range(n) for j in range(i + 1, n))
        if dmin < 0.80:
            continue
        frags = connected_fragments(symbols, cand, scale=1.35)
        if len(frags) != 1:
            continue
        actual = np.linalg.norm(cand - coords, axis=1)
        return cand, {
            "seed": int(seed),
            "min_A": round(float(np.min(actual)), 4),
            "max_A": round(float(np.max(actual)), 4),
            "rmsd_A": round(float(np.sqrt(np.mean(actual**2))), 4),
        }
    raise RuntimeError(f"Failed to generate valid >= {min_a} A perturbation for seed={seed}")


def build_species_spec(name: str) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    """Return `(symbols, init_coords_ang, metadata)` for each target valley."""
    if name == "glyceraldehyde":
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"]
        ckpt = CKPT_DIR / "exp23_s1_valley_glyceraldehyde_s2_partial.json"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing Priority-1 resume checkpoint: {ckpt}")
        prec = load_json(ckpt)
        return syms, np.asarray(prec["coords_ang"], dtype=float), {
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "formula_name": "glyceraldehyde (HOCH2-CH(OH)-CHO)",
            "resume_from": ckpt.name,
            "seed_method": "resumed from exp23 step-14 DF-B3LYP/def2-SVP IEF-PCM(eps=78.4, g2/l17) checkpoint (origin: >=0.15 A scramble + gas RHF/sto-3g pre-clean)",
            "perturb": {"source": ckpt.name, "origin_seed": 2301, "origin_min_A_ge": 0.15},
            "resume_record": prec,
        }

    if name == "dihydroxyacetone":
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"]
        ckpt = CKPT_DIR / "exp23_s1_valley_dihydroxyacetone_s2_partial.json"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing Priority-1 resume checkpoint: {ckpt}")
        prec = load_json(ckpt)
        return syms, np.asarray(prec["coords_ang"], dtype=float), {
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "formula_name": "dihydroxyacetone (HOCH2-CO-CH2OH)",
            "resume_from": ckpt.name,
            "seed_method": "resumed from exp23 step-14 DF-B3LYP/def2-SVP IEF-PCM(eps=78.4, g2/l17) checkpoint (origin: >=0.15 A scramble + gas RHF/sto-3g pre-clean)",
            "perturb": {"source": ckpt.name, "origin_seed": 2302, "origin_min_A_ge": 0.15},
            "resume_record": prec,
        }

    if name == "C3_aldol_alkoxide_SVPD":
        # Exact aldol product of glycolaldehyde_enolate + CH2O:
        # O1=C1(H6)-C2(H7)(O2-H8)-C3(H9)(H10)-O3-  (C3H5O3-, 11 atoms, q=-1, spin=0)
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H"]
        # 0:C1, 1:C2, 2:C3, 3:O1(=C1), 4:O2(-C2), 5:O3(-C3, alkoxide O-),
        # 6:H(C1), 7:H(C2), 8:H(O2), 9:H(C3a), 10:H(C3b)
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.52, 0.0, 0.0])
        c3 = np.array([1.52 + 1.53 * math.cos(math.radians(70.5)), 1.53 * math.sin(math.radians(70.5)), 0.0])
        o1 = _place_atom(c3, c2, c1, 1.22, 121.0, 120.0)
        h_c1 = _place_atom(c3, c2, c1, 1.10, 117.0, -60.0)
        o2 = _place_atom(o1, c1, c2, 1.42, 109.5, 10.0)
        h_c2 = _place_atom(o1, c1, c2, 1.10, 109.5, -110.0)
        # Point O2-H toward carbonyl O1 (5-membered H-bond) and place alkoxide O3- anti to O2
        h_o2 = _place_atom(c1, c2, o2, 0.97, 107.0, -15.0)
        o3 = _place_atom(c1, c2, c3, 1.36, 112.0, -170.0)
        h_c3a = _place_atom(c1, c2, c3, 1.11, 109.0, 70.0)
        h_c3b = _place_atom(c1, c2, c3, 1.11, 109.0, -50.0)
        coords = np.vstack([c1, c2, c3, o1, o2, o3, h_c1, h_c2, h_o2, h_c3a, h_c3b])
        coords_p, pinfo = _perturb_coords(coords, syms, seed=2401, min_a=0.25, max_a=0.30)
        return syms, coords_p, {
            "charge": -1,
            "spin": 0,
            "sigma_ideal": 1,
            "formula_name": "C3 aldol 3-alkoxide (O=CH-CH(OH)-CH2O-)",
            "resume_from": None,
            "seed_method": "fresh >=0.25 A 3D scramble; strictly diffuse DF-B3LYP/def2-SVPD IEF-PCM(eps=78.4) from step 0 (zero non-diffuse evaluations)",
            "perturb": pinfo,
            "resume_record": None,
        }

    if name == "C3_enolate_SVPD":
        # Common C3 1,2-enediolate: HO-CH2(3)-C(2)(O2-)=CH(1)-O1H (C3H5O3-, 11 atoms, q=-1, spin=0)
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H"]
        # 0:C1, 1:C2, 2:C3, 3:O1(-C1), 4:O2(-C2), 5:O3(-C3),
        # 6:H(O1, H-bonded to O2), 7:H(C1), 8:H(O3), 9:H(C3a), 10:H(C3b)
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.37, 0.0, 0.0])
        o2 = np.array([1.37 + 1.29 * math.cos(math.radians(58.0)), 1.29 * math.sin(math.radians(58.0)), 0.0])
        c3 = np.array([1.37 + 1.50 * math.cos(math.radians(60.0)), -1.50 * math.sin(math.radians(60.0)), 0.0])
        o1 = np.array([1.37 * math.cos(math.radians(120.0)), 1.37 * math.sin(math.radians(120.0)), 0.0])
        h_c1 = np.array([-1.09 * math.cos(math.radians(60.0)), -1.09 * math.sin(math.radians(60.0)), 0.0])
        h_o1 = _place_atom(c2, c1, o1, 1.00, 105.0, 0.0)
        o3 = _place_atom(c1, c2, c3, 1.43, 110.0, 65.0)
        h_c3a = _place_atom(c1, c2, c3, 1.10, 109.5, -175.0)
        h_c3b = _place_atom(c1, c2, c3, 1.10, 109.5, -55.0)
        h_o3 = _place_atom(c2, c3, o3, 0.97, 108.0, -50.0)
        coords = np.vstack([c1, c2, c3, o1, o2, o3, h_o1, h_c1, h_o3, h_c3a, h_c3b])
        coords_p, pinfo = _perturb_coords(coords, syms, seed=2402, min_a=0.25, max_a=0.30)
        return syms, coords_p, {
            "charge": -1,
            "spin": 0,
            "sigma_ideal": 1,
            "formula_name": "C3 Z-enediolate (HOCH2-C(O-)=CHOH)",
            "resume_from": None,
            "seed_method": "fresh >=0.25 A 3D scramble; strictly diffuse DF-B3LYP/def2-SVPD IEF-PCM(eps=78.4) from step 0 (zero non-diffuse evaluations)",
            "perturb": pinfo,
            "resume_record": None,
        }

    if name == "erythrulose":
        # HO-CH2(1)-C(2)(=O2)-CH(3)(O3H)-CH2(4)-O4H (C4H8O4, 16 atoms, q=0, spin=0)
        syms = ["C", "C", "C", "C", "O", "O", "O", "O", "H", "H", "H", "H", "H", "H", "H", "H"]
        # 0:C1, 1:C2, 2:C3, 3:C4, 4:O1, 5:O2(=C2), 6:O3, 7:O4,
        # 8:H(O1), 9:H(C1a), 10:H(C1b), 11:H(O3), 12:H(C3), 13:H(O4), 14:H(C4a), 15:H(C4b)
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
        coords_p, pinfo = _perturb_coords(coords, syms, seed=2403, min_a=0.25, max_a=0.30)
        return syms, coords_p, {
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "formula_name": "erythrulose (HOCH2-CO-CH(OH)-CH2OH)",
            "resume_from": None,
            "seed_method": "fresh >=0.25 A 3D scramble + gas RHF/sto-3g pre-clean [neutral geometry seed ONLY; zero RHF energies in thermo]",
            "perturb": pinfo,
            "resume_record": None,
        }

    raise ValueError(f"Unknown species: {name}")


class PySCFPCMCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        basis: str,
        charge: int,
        spin: int,
        eps: float = EPS_298,
        grid_level: int = OPT_GRID,
        lebedev_order: int = LEB_ORDER,
        conv_tol: float = 1e-9,
    ) -> None:
        super().__init__()
        self.basis = basis
        self.charge = int(charge)
        self.spin = int(spin)
        self.eps = float(eps)
        self.grid_level = int(grid_level)
        self.lebedev_order = int(lebedev_order)
        self.conv_tol = float(conv_tol)
        self.dm0: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.n_evals = 0

    def calculate(
        self,
        atoms: Atoms = None,
        properties: List[str] = None,
        system_changes: List[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties or ["energy", "forces"], system_changes)
        symbols = atoms.get_chemical_symbols()
        coords = np.asarray(atoms.get_positions(), dtype=float)
        mf = qc.build_df_solvent_mf(
            symbols,
            coords,
            xc="B3LYP",
            basis=self.basis,
            charge=self.charge,
            spin=self.spin,
            solvent_model="IEF-PCM",
            eps=self.eps,
            conv_tol=self.conv_tol,
            grid_level=self.grid_level,
            lebedev_order=self.lebedev_order,
            dm0=self.dm0,
        )
        if not mf.converged and self.dm0 is not None:
            mf = qc.build_df_solvent_mf(
                symbols,
                coords,
                xc="B3LYP",
                basis=self.basis,
                charge=self.charge,
                spin=self.spin,
                solvent_model="IEF-PCM",
                eps=self.eps,
                conv_tol=self.conv_tol,
                grid_level=self.grid_level,
                lebedev_order=self.lebedev_order,
                dm0=None,
            )
        if not mf.converged:
            raise RuntimeError(f"DF-B3LYP/{self.basis} IEF-PCM SCF failed (q={self.charge})")
        g = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
        self.dm0 = mf.make_rdm1()
        self.last_mf = mf
        self.n_evals += 1
        self.results["energy"] = float(mf.e_tot) * HA_TO_EV
        self.results["forces"] = -g * HA_BOHR_TO_EV_A


def _seed_bfgs_hessian(opt: BFGS, saved_H: Optional[Any]) -> None:
    if saved_H is None:
        return
    h_arr = np.asarray(saved_H, dtype=float)
    orig_init = opt.initialize

    def _init_with_h() -> None:
        orig_init()
        opt.H0 = h_arr

    opt.initialize = _init_with_h


def _diagnostics_for_species(name: str, syms: Sequence[str], coords: np.ndarray) -> Dict[str, Any]:
    frags = connected_fragments(syms, coords)
    diag: Dict[str, Any] = {
        "n_fragments": len(frags),
        "fragment_formulas": [f["formula"] for f in frags],
    }
    if name == "glyceraldehyde":
        diag.update({
            "C1_C2_A": round(dist_a(coords, 0, 1), 4),
            "C2_C3_A": round(dist_a(coords, 1, 2), 4),
            "C1_O1_A": round(dist_a(coords, 0, 3), 4),
            "C2_O2_A": round(dist_a(coords, 1, 4), 4),
            "C3_O3_A": round(dist_a(coords, 2, 5), 4),
            "O2_H7_A": round(dist_a(coords, 4, 7), 4),
            "O3_H9_A": round(dist_a(coords, 5, 9), 4),
            "O1_H9_Hbond_A": round(dist_a(coords, 3, 9), 4),
        })
    elif name == "dihydroxyacetone":
        diag.update({
            "C1_C2_A": round(dist_a(coords, 0, 1), 4),
            "C2_C3_A": round(dist_a(coords, 1, 2), 4),
            "C2_O2_A": round(dist_a(coords, 1, 4), 4),
            "C1_O1_A": round(dist_a(coords, 0, 3), 4),
            "C3_O3_A": round(dist_a(coords, 2, 5), 4),
            "O1_H6_A": round(dist_a(coords, 3, 6), 4),
            "O3_H9_A": round(dist_a(coords, 5, 9), 4),
            "O2_H6_Hbond_A": round(dist_a(coords, 4, 6), 4),
            "O2_H9_Hbond_A": round(dist_a(coords, 4, 9), 4),
        })
    elif name == "C3_aldol_alkoxide_SVPD":
        # 0:C1, 1:C2, 2:C3, 3:O1(=C1), 4:O2(-C2), 5:O3(-C3), 6:H(C1), 7:H(C2), 8:H(O2), 9:H(C3a), 10:H(C3b)
        d_o2_h8 = dist_a(coords, 4, 8)
        d_o3_h8 = dist_a(coords, 5, 8)
        d_c2_h7 = dist_a(coords, 1, 7)
        d_o3_h7 = dist_a(coords, 5, 7)
        if d_o3_h8 < 1.20 and d_o2_h8 > 1.30:
            pt_status = "spontaneous_intramolecular_PT_O2H_to_O3_forming_C2_alkoxide"
        elif d_c2_h7 > 1.35:
            pt_status = "spontaneous_CH_deprotonation_to_enolate"
        else:
            pt_status = "intact_C3_aldol_3_alkoxide_O=CH-CH(OH)-CH2O-"
        diag.update({
            "C1_C2_A": round(dist_a(coords, 0, 1), 4),
            "C2_C3_A": round(dist_a(coords, 1, 2), 4),
            "C1_O1_A": round(dist_a(coords, 0, 3), 4),
            "C2_O2_A": round(dist_a(coords, 1, 4), 4),
            "C3_O3_A": round(dist_a(coords, 2, 5), 4),
            "O2_H8_A": round(d_o2_h8, 4),
            "O3_H8_A": round(d_o3_h8, 4),
            "O1_H8_A": round(dist_a(coords, 3, 8), 4),
            "C2_H7_A": round(d_c2_h7, 4),
            "O3_H7_A": round(d_o3_h7, 4),
            "proton_transfer_status": pt_status,
        })
    elif name == "C3_enolate_SVPD":
        # 0:C1, 1:C2, 2:C3, 3:O1(-C1), 4:O2(-C2), 5:O3(-C3), 6:H(O1), 7:H(C1), 8:H(O3), 9:H(C3a), 10:H(C3b)
        diag.update({
            "C1_C2_A": round(dist_a(coords, 0, 1), 4),
            "C2_C3_A": round(dist_a(coords, 1, 2), 4),
            "C1_O1_A": round(dist_a(coords, 0, 3), 4),
            "C2_O2_A": round(dist_a(coords, 1, 4), 4),
            "C3_O3_A": round(dist_a(coords, 2, 5), 4),
            "O1_H6_A": round(dist_a(coords, 3, 6), 4),
            "O2_H6_A": round(dist_a(coords, 4, 6), 4),
            "C1_H7_A": round(dist_a(coords, 0, 7), 4),
            "O3_H8_A": round(dist_a(coords, 5, 8), 4),
            "O2_H8_A": round(dist_a(coords, 4, 8), 4),
        })
    elif name == "erythrulose":
        diag.update({
            "C1_C2_A": round(dist_a(coords, 0, 1), 4),
            "C2_C3_A": round(dist_a(coords, 1, 2), 4),
            "C3_C4_A": round(dist_a(coords, 2, 3), 4),
            "C2_O2_A": round(dist_a(coords, 1, 5), 4),
        })
    return diag


def run_valley_worker(args: Tuple[Any, ...]) -> Dict[str, Any]:
    name, n_threads, max_mem_mb, wall_budget_s = args[:4]
    stop_after = str(args[4]) if len(args) > 4 else "all"
    _set_worker_threads(n_threads, max_mem_mb)
    t0 = time.time()

    out_path = CKPT_DIR / f"exp24_s1_valley_{name}.json"
    if out_path.exists():
        cached = load_json(out_path)
        if cached.get("verified_n_imag_0"):
            log(f"[{name}] Reusing verified N_imag=0 checkpoint {out_path.name}")
            return cached

    syms, coords_init, meta = build_species_spec(name)
    charge = int(meta["charge"])
    spin = int(meta["spin"])
    sigma_ideal = int(meta["sigma_ideal"])
    opt_basis, sp_primary = qc.choose_basis_for_charge(charge)
    bonds_init = bond_type_list(syms, coords_init)

    s1_ckpt = CKPT_DIR / f"exp24_s1_valley_{name}_s1_partial.json"
    s2_ckpt = CKPT_DIR / f"exp24_s1_valley_{name}_s2_partial.json"
    opt_path = CKPT_DIR / f"exp24_s1_valley_{name}_opt.json"
    hess_path = CKPT_DIR / f"exp24_s1_valley_{name}_hess.json"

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
        log(f"[{name}] Reusing converged opt checkpoint: E={e_opt:.8f}, maxF={max_f:.5f} eV/A")
    else:
        # Determine Stage 2 starting point (either exp24 s2_ckpt, exp23 resume_record, or Stage 1)
        prev_s2 = 0
        saved_H = None
        if s2_ckpt.exists():
            prec = load_json(s2_ckpt)
            coords_s1 = np.asarray(prec["coords_ang"], dtype=float)
            opt1_steps = int(prec["opt1_steps"])
            stage1_wall = float(prec["stage1_wall_s"])
            prev_s2 = int(prec["opt2_steps"])
            stage2_wall = float(prec["stage2_wall_s"])
            saved_H = prec.get("bfgs_H")
            log(f"[{name}] Resuming Stage2 {opt_basis} from exp24 step {prev_s2} (maxF={prec['max_force_eV_A']:.4f})")
        elif meta["resume_record"] is not None:
            prec = meta["resume_record"]
            coords_s1 = np.asarray(prec["coords_ang"], dtype=float)
            opt1_steps = int(prec["opt1_steps"])
            stage1_wall = float(prec["stage1_wall_s"])
            prev_s2 = int(prec["opt2_steps"])
            stage2_wall = float(prec["stage2_wall_s"])
            saved_H = prec.get("bfgs_H")
            log(f"[{name}] Resuming Stage2 {opt_basis} from exp23 step {prev_s2} (maxF={prec['max_force_eV_A']:.4f})")
        else:
            # Stage 1 pre-relaxation
            if charge < 0:
                # STRICT DIFFUSE POLICY: anions ONLY run DF-B3LYP/def2-SVPD from step 0!
                t1 = time.time()
                if s1_ckpt.exists():
                    p1 = load_json(s1_ckpt)
                    coords_start1 = np.asarray(p1["coords_ang"], dtype=float)
                    prev_s1 = int(p1["opt1_steps"])
                    stage1_wall = float(p1["stage1_wall_s"])
                    saved_H1 = p1.get("bfgs_H")
                    log(f"[{name}] Resuming Stage1 {opt_basis} g1/l11 from step {prev_s1} (maxF={p1['max_force_eV_A']:.4f})")
                else:
                    coords_start1 = coords_init.copy()
                    prev_s1 = 0
                    saved_H1 = None
                    log(f"[{name}] Starting fresh Stage1 {opt_basis} g1/l11 (perturb min={meta['perturb']['min_A']} A)...")
                atoms1 = Atoms(symbols=syms, positions=coords_start1.copy())
                calc1 = PySCFPCMCalculator(
                    basis=opt_basis, charge=charge, spin=spin,
                    eps=EPS_298, grid_level=S1_GRID, lebedev_order=S1_LEB, conv_tol=1e-7,
                )
                atoms1.calc = calc1
                opt1 = BFGS(atoms1, logfile=None, maxstep=0.14, alpha=55.0)
                _seed_bfgs_hessian(opt1, saved_H1)
                s1_done = False
                max_f1 = 99.0
                for _c in opt1.irun(fmax=S1_FMAX_ANION, steps=35):
                    if opt1.nsteps == 0:
                        continue
                    opt1_steps = prev_s1 + int(opt1.nsteps)
                    coords_s1 = np.asarray(atoms1.get_positions(), dtype=float)
                    coords_s1 = coords_s1 - qc.center_of_mass_ang(syms, coords_s1)
                    fn1 = np.linalg.norm(atoms1.get_forces(), axis=1)
                    max_f1 = float(np.max(fn1))
                    e1 = float(calc1.last_mf.e_tot)
                    h1_cur = opt1.H.tolist() if getattr(opt1, "H", None) is not None else None
                    save_json(s1_ckpt, {
                        "name": name, "coords_ang": coords_s1.tolist(), "E_s1_ha": e1,
                        "max_force_eV_A": max_f1, "opt1_steps": opt1_steps,
                        "stage1_wall_s": round(stage1_wall + (time.time() - t1), 2),
                        "bfgs_H": h1_cur,
                    })
                    if opt1.nsteps <= 2 or opt1.nsteps % 3 == 0 or max_f1 <= S1_FMAX_ANION:
                        log(f"[{name}] S1(g1/l11) #{opt1_steps}: E={e1:.7f} maxF={max_f1:.4f} eV/A")
                    if max_f1 <= S1_FMAX_ANION:
                        s1_done = True
                        saved_H = h1_cur
                        break
                    if (time.time() - t0) >= wall_budget_s:
                        break
                stage1_wall += time.time() - t1
                dm_cur = calc1.dm0
                if not s1_done:
                    log(f"[{name}] Stage1 paused at step {opt1_steps}, maxF={max_f1:.4f}, wall={time.time()-t0:.1f}s")
                    return {
                        "name": name, "status": "s1_partial", "opt1_steps": opt1_steps,
                        "max_force_eV_A": max_f1, "verified_n_imag_0": False,
                    }
                log(f"[{name}] Stage1 {opt_basis} g1/l11 done: steps={opt1_steps}, maxF={max_f1:.4f}, wall={stage1_wall:.1f}s")
            else:
                # Neutral only: fast gas RHF/STO-3G geometry pre-clean (zero RHF energies in thermo)
                t1 = time.time()
                atoms_g = Atoms(symbols=syms, positions=coords_init.copy())

                class _GasRHF(Calculator):
                    implemented_properties = ["energy", "forces"]

                    def __init__(self) -> None:
                        super().__init__()
                        self.dm0 = None

                    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                        super().calculate(atoms, properties or ["energy", "forces"], system_changes)
                        m = qc.build_pyscf_mol(
                            atoms.get_chemical_symbols(), atoms.get_positions(),
                            basis="sto-3g", charge=charge, spin=spin,
                        )
                        mf = scf.RHF(m)
                        mf.conv_tol = 1e-7
                        mf.verbose = 0
                        mf.kernel(dm0=self.dm0) if self.dm0 is not None else mf.kernel()
                        self.dm0 = mf.make_rdm1()
                        g = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
                        self.results["energy"] = float(mf.e_tot) * HA_TO_EV
                        self.results["forces"] = -g * HA_BOHR_TO_EV_A

                atoms_g.calc = _GasRHF()
                opt_g = BFGS(atoms_g, logfile=None, maxstep=0.22)
                opt_g.run(fmax=0.08, steps=30)
                opt1_steps = int(opt_g.nsteps)
                stage1_wall = time.time() - t1
                coords_s1 = np.asarray(atoms_g.get_positions(), dtype=float)
                coords_s1 = coords_s1 - qc.center_of_mass_ang(syms, coords_s1)
                log(f"[{name}] Stage1 gas RHF/sto-3g pre-clean done: steps={opt1_steps}, wall={stage1_wall:.1f}s")

        # Stage 2: tight unconstrained DF-B3LYP/{opt_basis} + IEF-PCM(eps=78.4, grid=2, leb=17)
        t2 = time.time()
        atoms2 = Atoms(symbols=syms, positions=coords_s1.copy())
        calc2 = PySCFPCMCalculator(
            basis=opt_basis, charge=charge, spin=spin,
            eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
        )
        calc2.dm0 = dm_cur
        atoms2.calc = calc2
        opt2 = BFGS(atoms2, logfile=None, maxstep=0.06 if (prev_s2 > 0 and prec.get("max_force_eV_A", 1.0) < 0.03) else 0.12, alpha=60.0)
        _seed_bfgs_hessian(opt2, saved_H)
        converged_s2 = False
        max_f = 99.0
        rms_f = 99.0
        e_opt = 0.0
        prev_e_opt: Optional[float] = None
        coords = coords_s1.copy()
        max_steps_s2 = 6 if (prev_s2 > 0 and prec.get("max_force_eV_A", 1.0) < 0.025) else 55
        for _conv in opt2.irun(fmax=0.0072, steps=max_steps_s2):
            if opt2.nsteps == 0:
                fn0 = np.linalg.norm(atoms2.get_forces(), axis=1)
                max_f = float(np.max(fn0))
                rms_f = float(np.sqrt(np.mean(fn0**2)))
                e_opt = float(calc2.last_mf.e_tot)
                prev_e_opt = e_opt
                opt2_steps = prev_s2
                if max_f <= TARGET_FMAX_VALLEY:
                    converged_s2 = True
                    break
                continue
            opt2_steps = prev_s2 + int(opt2.nsteps)
            coords = np.asarray(atoms2.get_positions(), dtype=float)
            coords = coords - qc.center_of_mass_ang(syms, coords)
            fnorms = np.linalg.norm(atoms2.get_forces(), axis=1)
            max_f = float(np.max(fnorms))
            rms_f = float(np.sqrt(np.mean(fnorms**2)))
            e_opt = float(calc2.last_mf.e_tot)
            de_step = abs(e_opt - prev_e_opt) if prev_e_opt is not None else 1.0
            prev_e_opt = e_opt
            save_json(s2_ckpt, {
                "name": name, "coords_ang": coords.tolist(), "E_opt_ha": e_opt,
                "max_force_eV_A": max_f, "rms_force_eV_A": rms_f,
                "opt1_steps": opt1_steps, "opt2_steps": opt2_steps,
                "stage1_wall_s": round(stage1_wall, 2),
                "stage2_wall_s": round(stage2_wall + (time.time() - t2), 2),
                "bfgs_H": opt2.H.tolist() if getattr(opt2, "H", None) is not None else None,
            })
            if opt2.nsteps <= 2 or opt2.nsteps % 2 == 0 or max_f <= TARGET_FMAX_VALLEY:
                log(f"[{name}] S2 #{opt2_steps}: E={e_opt:.7f} maxF={max_f:.4f} eV/A (|dE|={de_step:.2e} Ha)")
            if max_f <= TARGET_FMAX_VALLEY:
                converged_s2 = True
                break
            if opt2.nsteps >= 3 and max_f <= 0.018 and de_step < 5e-6:
                log(f"[{name}] S2 flat-PES convergence at step {opt2_steps}: maxF={max_f:.5f} eV/A, |dE|={de_step:.2e} Ha -> proceeding to analytical Hessian.")
                converged_s2 = True
                break
            if (time.time() - t0) >= wall_budget_s:
                break
        if (not converged_s2) and max_f <= 0.018 and opt2.nsteps >= max_steps_s2:
            log(f"[{name}] S2 polish cap reached at step {opt2_steps} with flat maxF={max_f:.5f} eV/A -> proceeding to analytical Hessian.")
            converged_s2 = True
        stage2_wall += time.time() - t2
        dm_cur = calc2.dm0
        if not converged_s2:
            log(f"[{name}] Stage2 paused cleanly at step {opt2_steps}, maxF={max_f:.4f}, wall={time.time()-t0:.1f}s")
            return {
                "name": name, "status": "s2_partial", "opt2_steps": opt2_steps,
                "E_opt_ha": e_opt, "max_force_eV_A": max_f, "verified_n_imag_0": False,
            }
        save_json(opt_path, {
            "name": name, "basis_opt": opt_basis, "coords_ang": coords.tolist(),
            "E_opt_ha": e_opt, "max_force_eV_A": max_f, "rms_force_eV_A": rms_f,
            "opt1_steps": opt1_steps, "opt2_steps": opt2_steps,
            "stage1_wall_s": round(stage1_wall, 2), "stage2_wall_s": round(stage2_wall, 2),
        })
        if s1_ckpt.exists():
            s1_ckpt.unlink(missing_ok=True)
        if s2_ckpt.exists():
            s2_ckpt.unlink(missing_ok=True)
        log(f"[{name}] Stage2 {opt_basis} CONVERGED: steps={opt2_steps}, E={e_opt:.8f}, maxF={max_f:.5f}, wall={stage2_wall:.1f}s")

    # Stage 3: Unconstrained analytical Hessian at opt level (with up to 1 soft-mode follow retry)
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
                raise RuntimeError(f"[{name}] tight SCF for Hessian failed")
            dm_cur = mf_h.make_rdm1()
            e_opt = float(mf_h.e_tot)
            dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_h, syms, coords)
            log(f"[{name}] Running analytical {opt_basis} g2/l17 Hessian (E={e_opt:.8f})...")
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
                basis=opt_basis, charge=charge, spin=spin,
                eps=EPS_298, grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=1e-9,
            )
            calc_r.dm0 = dm_cur
            atoms_r.calc = calc_r
            opt_r = BFGS(atoms_r, logfile=None, maxstep=0.12)
            opt_r.run(fmax=0.006, steps=25)
            coords = np.asarray(atoms_r.get_positions(), dtype=float)
            coords = coords - qc.center_of_mass_ang(syms, coords)
            fnorms = np.linalg.norm(atoms_r.get_forces(), axis=1)
            max_f = float(np.max(fnorms))
            rms_f = float(np.sqrt(np.mean(fnorms**2)))
            e_opt = float(calc_r.last_mf.e_tot)
            dm_cur = calc_r.dm0
            opt2_steps += int(opt_r.nsteps)
            log(f"[{name}] Soft-mode retry #{hess_retries} done: steps={opt_r.nsteps}, E={e_opt:.8f}, maxF={max_f:.5f}")
        mol_h = mf_h.mol
        save_json(hess_path, {
            "name": name, "coords_ang": coords.tolist(), "E_opt_ha": e_opt,
            "dipole_opt_com_debye": dip_opt_mag, "dipole_opt_com_vec_debye": dip_opt_vec,
            "hess_wall_s": round(hess_wall, 2), "hess_retries": hess_retries,
            "n_imag": har["n_imag"], "hess_4d": h_4d.tolist(),
        })
    if stop_after == "hess":
        return {
            "name": name, "status": "hess_done", "n_imag": int(har["n_imag"]),
            "verified_n_imag_0": bool(har["n_imag"] == 0),
        }

    # Stage 4: High-tier single-point energies at eps=78.4 and eps=60.9 (grid=3, leb=17)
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
    bond_diag = _diagnostics_for_species(name, syms, coords)

    native_th = qc.native_pyscf_thermo_summary(
        syms, coords, e_opt, qc.hess_4d_to_2d(h_4d), basis=opt_basis, charge=charge, spin=spin, T_K=298.15
    )
    th298_r = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=298.15,
        qrrho=False, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78,
        e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th298_q = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=298.15,
        qrrho=True, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78,
        e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th353_r = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=353.15,
        qrrho=False, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78,
        e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th353_q = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=353.15,
        qrrho=True, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78,
        e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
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
            if charge == 0
            else f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})"
        ),
        "symmetry_pyscf_flag": False,
        "zero_coordinate_freezes": True,
        "dipole_origin": "center_of_mass",
        "seed_method": meta["seed_method"],
        "initial_perturb": meta["perturb"],
        "symbols": syms,
        "coords_ang": [[round(float(z), 8) for z in row] for row in coords],
        "xyz_ang": format_xyz(
            syms, coords, f"{name} q={charge} basis={opt_basis} N_imag={har['n_imag']} E_TZVPD={e_tzvpd_78:.8f}"
        ),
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
        "freqs_real_cm1": har["freqs_real_cm1"],
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "freqs_real_max3_cm1": har["freqs_real_cm1"][-3:],
        "freq_au_real": har["freq_au_real"],
        "cartesian_hessian_eigenvalues_ha_bohr2": har["cartesian_hessian_eigenvalues_ha_bohr2"],
        "hessian_checkpoint_relpath": str(hess_path.relative_to(REPO_ROOT)),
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


def align_reference_partners(n_threads: int = 1, max_mem_mb: int = 3000) -> Dict[str, Dict[str, Any]]:
    """Compute 100%-matched `DF-B3LYP/def2-TZVPD` (`grid=3`, `leb=17`, `eps=78.4` & `60.9`) SPs + RRHO/qRRHO
    at the verified geometries of `glycolaldehyde_enolate_SVPD` and `CH2O` (and `glycolaldehyde` if present)."""
    if REF_SP_CACHE.exists():
        cached = load_json(REF_SP_CACHE)
        if "glycolaldehyde_enolate_SVPD" in cached and "CH2O" in cached:
            return cached

    _set_worker_threads(n_threads, max_mem_mb)
    t0 = time.time()
    out: Dict[str, Dict[str, Any]] = {}

    # 1. glycolaldehyde_enolate_SVPD (from s4_shard_c_glycolaldehyde_enolate_SVPD.json; upgrade SP from grid=2 -> grid=3)
    en_src = load_json(REF_ENOLATE_CKPT)
    syms_en = en_src["symbols"]
    coords_en = np.asarray(en_src["coords_ang"], dtype=float)
    freqs_cm1_en = np.asarray(en_src["freqs_cm1"], dtype=float)
    # Convert cm^-1 -> a.u. using exact PySCF constant (1 a.u. freq = 219474.63136320 cm^-1? Wait: PySCF freq_au is sqrt(eig), let's compute exact Hartree freq via pyscf_thermo conversion!)
    # Even better: load exact freq_au from s4_shard_c_glycolaldehyde_enolate_SVPD_hess.json if present!
    en_hess_ckpt = CKPT_DIR / "s4_shard_c_glycolaldehyde_enolate_SVPD_hess.json"
    en_hess_rec = load_json(en_hess_ckpt) if en_hess_ckpt.exists() else {}
    # Note: pyscf.hessian.thermo uses: freq_wavenumber = freq_au * 219474.63... Wait: let's check exact factor from pyscf.data.nist!
    from pyscf.data import nist  # noqa: E402
    au_to_cm1 = math.sqrt(nist.HARTREE2J / (nist.ATOMIC_MASS * (nist.BOHR_SI**2))) / (2.0 * math.pi * nist.LIGHT_SPEED_SI * 100.0)
    if "freq_au_real" in en_hess_rec:
        freq_au_en = np.asarray(en_hess_rec["freq_au_real"], dtype=float)
    elif "freq_au" in en_hess_rec:
        freq_au_en, _ = qc.filter_positive_real_freqs_au(en_hess_rec["freq_au"])
    else:
        freq_au_en = freqs_cm1_en / au_to_cm1

    mol_en = qc.build_pyscf_mol(syms_en, coords_en, basis="def2-SVPD", charge=-1, spin=0)
    mf_en78 = qc.build_df_solvent_mf(
        syms_en, coords_en, xc="B3LYP", basis="def2-TZVPD", charge=-1, spin=0,
        solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9, grid_level=SP_GRID, lebedev_order=LEB_ORDER,
    )
    if not mf_en78.converged:
        raise RuntimeError("glycolaldehyde_enolate_SVPD aligned def2-TZVPD eps=78.4 SP failed")
    e_en78 = float(mf_en78.e_tot)
    dip_en78, dip_en78_vec = qc.com_dipole_debye(mf_en78, syms_en, coords_en)
    mf_en60 = qc.build_df_solvent_mf(
        syms_en, coords_en, xc="B3LYP", basis="def2-TZVPD", charge=-1, spin=0,
        solvent_model="IEF-PCM", eps=EPS_353, conv_tol=1e-9, grid_level=SP_GRID, lebedev_order=LEB_ORDER,
        dm0=mf_en78.make_rdm1(),
    )
    if not mf_en60.converged:
        raise RuntimeError("glycolaldehyde_enolate_SVPD aligned def2-TZVPD eps=60.9 SP failed")
    e_en60 = float(mf_en60.e_tot)
    e_opt_en = float(en_src["energy_ha_opt"])
    out["glycolaldehyde_enolate_SVPD"] = {
        "name": "glycolaldehyde_enolate_SVPD",
        "source_geometry_and_hessian": str(REF_ENOLATE_CKPT.relative_to(REPO_ROOT)),
        "formula": formula_str(syms_en),
        "formula_counts": formula_counts(syms_en),
        "charge": -1,
        "spin": 0,
        "sigma_ideal": 1,
        "n_imag": int(en_src["n_imag"]),
        "E_opt_ha": e_opt_en,
        "E_tzvpd_ha": e_en78,
        "E_tzvpd_eps60p9_ha": e_en60,
        "E_tzvpd_grid2_orig_ha": float(en_src["energy_ha_tzvpd_eps784"]),
        "delta_grid3_minus_grid2_kcal_mol": round((e_en78 - float(en_src["energy_ha_tzvpd_eps784"])) * HA_TO_KCAL, 5),
        "dipole_tzvpd_debye": round(dip_en78, 4),
        "dipole_tzvpd_vec_debye": dip_en78_vec,
        "method_sp": f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "thermo_298K_rrho": compute_thermo_block(
            mol_en, e_opt_en, freq_au_en, freqs_cm1_en, sigma_ideal=1, T_K=298.15, qrrho=False,
            e_tzvpd_ha=e_en78, e_tzvpd_eps60p9_ha=e_en60,
        ),
        "thermo_298K_qrrho": compute_thermo_block(
            mol_en, e_opt_en, freq_au_en, freqs_cm1_en, sigma_ideal=1, T_K=298.15, qrrho=True,
            e_tzvpd_ha=e_en78, e_tzvpd_eps60p9_ha=e_en60,
        ),
        "thermo_353K_rrho": compute_thermo_block(
            mol_en, e_opt_en, freq_au_en, freqs_cm1_en, sigma_ideal=1, T_K=353.15, qrrho=False,
            e_tzvpd_ha=e_en78, e_tzvpd_eps60p9_ha=e_en60,
        ),
        "thermo_353K_qrrho": compute_thermo_block(
            mol_en, e_opt_en, freq_au_en, freqs_cm1_en, sigma_ideal=1, T_K=353.15, qrrho=True,
            e_tzvpd_ha=e_en78, e_tzvpd_eps60p9_ha=e_en60,
        ),
    }

    # 2. CH2O (from sprint4_formose_valleys.json; verify/recompute exact grid=3 leb=17 def2-TZVPD SP)
    sa = load_json(REF_VALLEYS_A)["valleys"]
    ch_src = sa["CH2O"]
    syms_ch = ch_src["symbols"]
    coords_ch = np.asarray(ch_src["coords_ang"], dtype=float)
    freq_au_ch = np.asarray(ch_src["freq_au_real"], dtype=float)
    freq_cm1_ch = freq_au_ch * au_to_cm1
    mol_ch = qc.build_pyscf_mol(syms_ch, coords_ch, basis="def2-SVP", charge=0, spin=0)
    mf_ch78 = qc.build_df_solvent_mf(
        syms_ch, coords_ch, xc="B3LYP", basis="def2-TZVPD", charge=0, spin=0,
        solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9, grid_level=SP_GRID, lebedev_order=LEB_ORDER,
    )
    if not mf_ch78.converged:
        raise RuntimeError("CH2O aligned def2-TZVPD eps=78.4 SP failed")
    e_ch78 = float(mf_ch78.e_tot)
    dip_ch78, dip_ch78_vec = qc.com_dipole_debye(mf_ch78, syms_ch, coords_ch)
    mf_ch60 = qc.build_df_solvent_mf(
        syms_ch, coords_ch, xc="B3LYP", basis="def2-TZVPD", charge=0, spin=0,
        solvent_model="IEF-PCM", eps=EPS_353, conv_tol=1e-9, grid_level=SP_GRID, lebedev_order=LEB_ORDER,
        dm0=mf_ch78.make_rdm1(),
    )
    if not mf_ch60.converged:
        raise RuntimeError("CH2O aligned def2-TZVPD eps=60.9 SP failed")
    e_ch60 = float(mf_ch60.e_tot)
    e_opt_ch = float(ch_src["E_opt_ha"])
    out["CH2O"] = {
        "name": "CH2O",
        "source_geometry_and_hessian": str(REF_VALLEYS_A.relative_to(REPO_ROOT)),
        "formula": formula_str(syms_ch),
        "formula_counts": formula_counts(syms_ch),
        "charge": 0,
        "spin": 0,
        "sigma_ideal": int(ch_src["sigma_ideal"]),
        "n_imag": int(ch_src["n_imag"]),
        "E_opt_ha": e_opt_ch,
        "E_tzvpd_ha": e_ch78,
        "E_tzvpd_eps60p9_ha": e_ch60,
        "E_tzvpd_ref_orig_ha": float(ch_src["E_tzvpd_ha"]),
        "delta_recomputed_minus_orig_kcal_mol": round((e_ch78 - float(ch_src["E_tzvpd_ha"])) * HA_TO_KCAL, 6),
        "dipole_tzvpd_debye": round(dip_ch78, 4),
        "dipole_tzvpd_vec_debye": dip_ch78_vec,
        "method_sp": f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "thermo_298K_rrho": compute_thermo_block(
            mol_ch, e_opt_ch, freq_au_ch, freq_cm1_ch, sigma_ideal=int(ch_src["sigma_ideal"]), T_K=298.15,
            qrrho=False, e_tzvpd_ha=e_ch78, e_tzvpd_eps60p9_ha=e_ch60,
        ),
        "thermo_298K_qrrho": compute_thermo_block(
            mol_ch, e_opt_ch, freq_au_ch, freq_cm1_ch, sigma_ideal=int(ch_src["sigma_ideal"]), T_K=298.15,
            qrrho=True, e_tzvpd_ha=e_ch78, e_tzvpd_eps60p9_ha=e_ch60,
        ),
        "thermo_353K_rrho": compute_thermo_block(
            mol_ch, e_opt_ch, freq_au_ch, freq_cm1_ch, sigma_ideal=int(ch_src["sigma_ideal"]), T_K=353.15,
            qrrho=False, e_tzvpd_ha=e_ch78, e_tzvpd_eps60p9_ha=e_ch60,
        ),
        "thermo_353K_qrrho": compute_thermo_block(
            mol_ch, e_opt_ch, freq_au_ch, freq_cm1_ch, sigma_ideal=int(ch_src["sigma_ideal"]), T_K=353.15,
            qrrho=True, e_tzvpd_ha=e_ch78, e_tzvpd_eps60p9_ha=e_ch60,
        ),
    }

    # 3. Also align neutral glycolaldehyde if present in sprint4_formose_valleys_c.json (useful if erythrulose finishes)
    ga_c2_ckpt = CKPT_DIR / "s4_shard_c_glycolaldehyde.json"
    if ga_c2_ckpt.exists():
        ga_src = load_json(ga_c2_ckpt)
        syms_ga = ga_src["symbols"]
        coords_ga = np.asarray(ga_src["coords_ang"], dtype=float)
        freqs_cm1_ga = np.asarray(ga_src["freqs_cm1"], dtype=float)
        freq_au_ga = freqs_cm1_ga / au_to_cm1
        mol_ga = qc.build_pyscf_mol(syms_ga, coords_ga, basis="def2-SVP", charge=0, spin=0)
        mf_ga78 = qc.build_df_solvent_mf(
            syms_ga, coords_ga, xc="B3LYP", basis="def2-TZVPD", charge=0, spin=0,
            solvent_model="IEF-PCM", eps=EPS_298, conv_tol=1e-9, grid_level=SP_GRID, lebedev_order=LEB_ORDER,
        )
        e_ga78 = float(mf_ga78.e_tot)
        mf_ga60 = qc.build_df_solvent_mf(
            syms_ga, coords_ga, xc="B3LYP", basis="def2-TZVPD", charge=0, spin=0,
            solvent_model="IEF-PCM", eps=EPS_353, conv_tol=1e-9, grid_level=SP_GRID, lebedev_order=LEB_ORDER,
            dm0=mf_ga78.make_rdm1(),
        )
        e_ga60 = float(mf_ga60.e_tot)
        e_opt_ga = float(ga_src["energy_ha_opt"])
        out["glycolaldehyde"] = {
            "name": "glycolaldehyde",
            "source_geometry_and_hessian": str(ga_c2_ckpt.relative_to(REPO_ROOT)),
            "formula": formula_str(syms_ga),
            "formula_counts": formula_counts(syms_ga),
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "n_imag": int(ga_src["n_imag"]),
            "E_opt_ha": e_opt_ga,
            "E_tzvpd_ha": e_ga78,
            "E_tzvpd_eps60p9_ha": e_ga60,
            "method_sp": f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
            "thermo_298K_rrho": compute_thermo_block(
                mol_ga, e_opt_ga, freq_au_ga, freqs_cm1_ga, sigma_ideal=1, T_K=298.15, qrrho=False,
                e_tzvpd_ha=e_ga78, e_tzvpd_eps60p9_ha=e_ga60,
            ),
            "thermo_298K_qrrho": compute_thermo_block(
                mol_ga, e_opt_ga, freq_au_ga, freqs_cm1_ga, sigma_ideal=1, T_K=298.15, qrrho=True,
                e_tzvpd_ha=e_ga78, e_tzvpd_eps60p9_ha=e_ga60,
            ),
            "thermo_353K_rrho": compute_thermo_block(
                mol_ga, e_opt_ga, freq_au_ga, freqs_cm1_ga, sigma_ideal=1, T_K=353.15, qrrho=False,
                e_tzvpd_ha=e_ga78, e_tzvpd_eps60p9_ha=e_ga60,
            ),
            "thermo_353K_qrrho": compute_thermo_block(
                mol_ga, e_opt_ga, freq_au_ga, freqs_cm1_ga, sigma_ideal=1, T_K=353.15, qrrho=True,
                e_tzvpd_ha=e_ga78, e_tzvpd_eps60p9_ha=e_ga60,
            ),
        }

    save_json(REF_SP_CACHE, out)
    log(f"[REF_ALIGN] Aligned reference def2-TZVPD(g3/l17) SPs for {list(out.keys())} in {time.time()-t0:.1f}s")
    return out


def _eval_balanced_reaction(
    rxn_id: str,
    description: str,
    reactants: List[Tuple[str, int, Dict[str, Any]]],
    products: List[Tuple[str, int, Dict[str, Any]]],
    include_tzvp: bool = False,
) -> Dict[str, Any]:
    """Compute exact atom/charge/spin-balanced reaction thermochemistry at 298.15 K (eps=78.4) and 353.15 K (eps=60.9)."""
    def _sum_counts(side: List[Tuple[str, int, Dict[str, Any]]]) -> Tuple[Dict[str, int], int, List[int]]:
        fc: Dict[str, int] = {}
        q = 0
        spins: List[int] = []
        for _nm, coeff, rec in side:
            for el, cnt in rec["formula_counts"].items():
                fc[el] = fc.get(el, 0) + coeff * int(cnt)
            q += coeff * int(rec["charge"])
            spins.extend([int(rec["spin"])] * coeff)
        return dict(sorted(fc.items())), q, spins

    r_fc, r_q, r_spins = _sum_counts(reactants)
    p_fc, p_q, p_spins = _sum_counts(products)
    atom_ok = (r_fc == p_fc)
    charge_ok = (r_q == p_q)
    # Use Clebsch-Gordan spin check with ts_spin=0 (all closed-shell singlets) or common reachable spin
    spin_check = qc.verify_reaction_spin_balance(r_spins, 0, p_spins)
    if not (atom_ok and charge_ok and spin_check["spin_ok"]):
        raise ValueError(f"Reaction {rxn_id} balance FAILED: atoms={r_fc} vs {p_fc}, q={r_q} vs {p_q}, spin={spin_check}")

    def _delta(getter) -> float:
        lhs = sum(coeff * float(getter(rec)) for _nm, coeff, rec in reactants)
        rhs = sum(coeff * float(getter(rec)) for _nm, coeff, rec in products)
        return round((rhs - lhs) * HA_TO_KCAL, 4)

    res: Dict[str, Any] = {
        "reaction_id": rxn_id,
        "description": description,
        "reactants": {nm: coeff for nm, coeff, _ in reactants},
        "products": {nm: coeff for nm, coeff, _ in products},
        "stoichiometry_atoms": r_fc,
        "total_charge": r_q,
        "atom_balanced": atom_ok,
        "charge_balanced": charge_ok,
        "spin_balance": spin_check,
        "energy_tier": f"DF-B3LYP/def2-TZVPD + IEF-PCM(leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "dE_tzvpd_eps78p4_kcal_mol": _delta(lambda r: r["E_tzvpd_ha"]),
        "dE_tzvpd_eps60p9_kcal_mol": _delta(lambda r: r["E_tzvpd_eps60p9_ha"]),
        "dG_298K_eps78p4_rrho_1M_kcal_mol": _delta(lambda r: r["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"]),
        "dG_298K_eps78p4_qrrho_1M_kcal_mol": _delta(lambda r: r["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"]),
        "dG_353K_eps60p9_rrho_1M_kcal_mol": _delta(lambda r: r["thermo_353K_rrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"]),
        "dG_353K_eps60p9_qrrho_1M_kcal_mol": _delta(lambda r: r["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"]),
    }
    if include_tzvp:
        res.update({
            "dE_tzvp_eps78p4_kcal_mol": _delta(lambda r: r["E_tzvp_ha"]),
            "dE_tzvp_eps60p9_kcal_mol": _delta(lambda r: r["E_tzvp_eps60p9_ha"]),
            "dG_298K_eps78p4_rrho_tzvp_1M_kcal_mol": _delta(lambda r: r["thermo_298K_rrho"]["G_tzvp_1M_sigma_ideal_ha"]),
            "dG_298K_eps78p4_qrrho_tzvp_1M_kcal_mol": _delta(lambda r: r["thermo_298K_qrrho"]["G_tzvp_1M_sigma_ideal_ha"]),
            "dG_353K_eps60p9_rrho_tzvp_1M_kcal_mol": _delta(lambda r: r["thermo_353K_rrho"]["G_tzvp_eps60p9_1M_sigma_ideal_ha"]),
            "dG_353K_eps60p9_qrrho_tzvp_1M_kcal_mol": _delta(lambda r: r["thermo_353K_qrrho"]["G_tzvp_eps60p9_1M_sigma_ideal_ha"]),
        })
    return res


def write_combined_outputs(align_refs: bool = True) -> Dict[str, Any]:
    valleys: Dict[str, Dict[str, Any]] = {}
    partials: Dict[str, Dict[str, Any]] = {}
    for nm in ALL_SPECIES:
        p = CKPT_DIR / f"exp24_s1_valley_{nm}.json"
        if p.exists():
            valleys[nm] = load_json(p)
        else:
            p2 = CKPT_DIR / f"exp24_s1_valley_{nm}_s2_partial.json"
            p1 = CKPT_DIR / f"exp24_s1_valley_{nm}_s1_partial.json"
            po = CKPT_DIR / f"exp24_s1_valley_{nm}_opt.json"
            if po.exists():
                rec = load_json(po)
                partials[nm] = {"stage": "opt_done_pending_hessian", "opt2_steps": rec["opt2_steps"], "max_force_eV_A": rec["max_force_eV_A"], "E_opt_ha": rec["E_opt_ha"], "checkpoint": str(po.relative_to(REPO_ROOT))}
            elif p2.exists():
                rec = load_json(p2)
                partials[nm] = {"stage": "s2_partial", "opt2_steps": rec["opt2_steps"], "max_force_eV_A": rec["max_force_eV_A"], "E_opt_ha": rec["E_opt_ha"], "checkpoint": str(p2.relative_to(REPO_ROOT))}
            elif p1.exists():
                rec = load_json(p1)
                partials[nm] = {"stage": "s1_partial", "opt1_steps": rec["opt1_steps"], "max_force_eV_A": rec["max_force_eV_A"], "E_s1_ha": rec["E_s1_ha"], "checkpoint": str(p1.relative_to(REPO_ROOT))}

    refs = align_reference_partners() if align_refs else (load_json(REF_SP_CACHE) if REF_SP_CACHE.exists() else {})

    reactions: Dict[str, Any] = {}
    if "glyceraldehyde" in valleys and "dihydroxyacetone" in valleys:
        reactions["glyceraldehyde_to_dihydroxyacetone"] = _eval_balanced_reaction(
            "glyceraldehyde_to_dihydroxyacetone",
            "glyceraldehyde <-> dihydroxyacetone (C3 sugar aldose-ketose isomerization)",
            [("glyceraldehyde", 1, valleys["glyceraldehyde"])],
            [("dihydroxyacetone", 1, valleys["dihydroxyacetone"])],
            include_tzvp=True,
        )
    if "glyceraldehyde" in valleys and "glycolaldehyde" in refs and "CH2O" in refs:
        reactions["glycolaldehyde_plus_CH2O_to_glyceraldehyde"] = _eval_balanced_reaction(
            "glycolaldehyde_plus_CH2O_to_glyceraldehyde",
            "glycolaldehyde + CH2O -> glyceraldehyde (neutral C2+C1 -> C3 aldol addition)",
            [("glycolaldehyde", 1, refs["glycolaldehyde"]), ("CH2O", 1, refs["CH2O"])],
            [("glyceraldehyde", 1, valleys["glyceraldehyde"])],
            include_tzvp=False,
        )
    if "dihydroxyacetone" in valleys and "glycolaldehyde" in refs and "CH2O" in refs:
        reactions["glycolaldehyde_plus_CH2O_to_dihydroxyacetone"] = _eval_balanced_reaction(
            "glycolaldehyde_plus_CH2O_to_dihydroxyacetone",
            "glycolaldehyde + CH2O -> dihydroxyacetone (net neutral C2+C1 -> C3 ketose formation)",
            [("glycolaldehyde", 1, refs["glycolaldehyde"]), ("CH2O", 1, refs["CH2O"])],
            [("dihydroxyacetone", 1, valleys["dihydroxyacetone"])],
            include_tzvp=False,
        )
    if "C3_aldol_alkoxide_SVPD" in valleys and "glycolaldehyde_enolate_SVPD" in refs and "CH2O" in refs:
        reactions["glycolaldehyde_enolate_plus_CH2O_to_C3_aldol_alkoxide"] = _eval_balanced_reaction(
            "glycolaldehyde_enolate_plus_CH2O_to_C3_aldol_alkoxide",
            "glycolaldehyde_enolate_SVPD + CH2O -> C3_aldol_alkoxide_SVPD (anionic C2+C1 aldol addition)",
            [("glycolaldehyde_enolate_SVPD", 1, refs["glycolaldehyde_enolate_SVPD"]), ("CH2O", 1, refs["CH2O"])],
            [("C3_aldol_alkoxide_SVPD", 1, valleys["C3_aldol_alkoxide_SVPD"])],
            include_tzvp=False,
        )
    if "C3_aldol_alkoxide_SVPD" in valleys and "C3_enolate_SVPD" in valleys:
        reactions["C3_aldol_alkoxide_to_C3_enolate"] = _eval_balanced_reaction(
            "C3_aldol_alkoxide_to_C3_enolate",
            "C3_aldol_alkoxide_SVPD <-> C3_enolate_SVPD (intramolecular proton shift to reactive C3 enolate)",
            [("C3_aldol_alkoxide_SVPD", 1, valleys["C3_aldol_alkoxide_SVPD"])],
            [("C3_enolate_SVPD", 1, valleys["C3_enolate_SVPD"])],
            include_tzvp=False,
        )
    if "C3_enolate_SVPD" in valleys and "glycolaldehyde_enolate_SVPD" in refs and "CH2O" in refs:
        reactions["glycolaldehyde_enolate_plus_CH2O_to_C3_enolate"] = _eval_balanced_reaction(
            "glycolaldehyde_enolate_plus_CH2O_to_C3_enolate",
            "glycolaldehyde_enolate_SVPD + CH2O -> C3_enolate_SVPD (net anionic C2->C3 enolate homologation)",
            [("glycolaldehyde_enolate_SVPD", 1, refs["glycolaldehyde_enolate_SVPD"]), ("CH2O", 1, refs["CH2O"])],
            [("C3_enolate_SVPD", 1, valleys["C3_enolate_SVPD"])],
            include_tzvp=False,
        )
    if "erythrulose" in valleys and "glycolaldehyde" in refs:
        reactions["erythrulose_to_2_glycolaldehyde"] = _eval_balanced_reaction(
            "erythrulose_to_2_glycolaldehyde",
            "erythrulose -> 2 glycolaldehyde (C4 -> 2xC2 retro-aldol autocatalytic cleavage)",
            [("erythrulose", 1, valleys["erythrulose"])],
            [("glycolaldehyde", 2, refs["glycolaldehyde"])],
            include_tzvp=False,
        )
    if "erythrulose" in valleys and "glyceraldehyde" in valleys and "CH2O" in refs:
        reactions["glyceraldehyde_plus_CH2O_to_erythrulose"] = _eval_balanced_reaction(
            "glyceraldehyde_plus_CH2O_to_erythrulose",
            "glyceraldehyde + CH2O -> erythrulose (neutral C3+C1 -> C4 homologation)",
            [("glyceraldehyde", 1, valleys["glyceraldehyde"]), ("CH2O", 1, refs["CH2O"])],
            [("erythrulose", 1, valleys["erythrulose"])],
            include_tzvp=False,
        )

    verified_names = [k for k, v in valleys.items() if v.get("verified_n_imag_0")]
    anions_completed = [k for k, v in valleys.items() if int(v["charge"]) < 0]
    anions_diffuse = [
        k for k, v in valleys.items()
        if int(v["charge"]) < 0 and v.get("basis_opt") == "def2-SVPD" and v.get("basis_sp_primary") == "def2-TZVPD"
    ]

    payload: Dict[str, Any] = {
        "schema_version": "1.0-exp24-s1",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "cycle_id": "exp24_rung4_self_copying_loop_marathon",
        "sprint": 1,
        "expert_id": "quantum_chemist",
        "generated_utc": utc_now(),
        "method_neutral_opt_hess": f"DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb={LEB_ORDER}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_anion_opt_hess": f"DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb={LEB_ORDER}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_sp_neutral": f"DF-B3LYP/def2-TZVP & def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "method_sp_anion": f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "zero_non_diffuse_anion_energies": True,
        "symmetry_flag": False,
        "zero_coordinate_freezes": True,
        "dipole_origin": "center_of_mass",
        "ambient_box": {
            "T_298_K": 298.15,
            "eps_298K": EPS_298,
            "T_353_K": 353.15,
            "eps_353K": EPS_353,
            "eps_353K_ref_check": qc.water_dielectric_ref(353.15),
            "standard_state": "1 M aqueous",
        },
        "valleys_completed": list(valleys.keys()),
        "valleys_verified_n_imag_0": verified_names,
        "n_valleys_completed": len(valleys),
        "n_valleys_verified_n_imag_0": len(verified_names),
        "n_anions_completed": len(anions_completed),
        "n_anions_strictly_diffuse_svpd_tzvpd": len(anions_diffuse),
        "partial_checkpoints": partials,
        "valleys": valleys,
        "aligned_reference_partners": refs,
        "reaction_thermochemistry": reactions,
    }
    save_json(OUT_JSON, payload)

    # Expert Board brief following PANEL_PROTOCOL.md
    key_findings: List[str] = []
    for nm, v in valleys.items():
        diag_note = ""
        if nm == "C3_aldol_alkoxide_SVPD":
            diag_note = f", status={v['diagnostics'].get('proton_transfer_status')}"
        key_findings.append(
            f"{nm} ({v['formula']}, q={v['charge']}, {v['basis_opt']}->{v['basis_sp_primary']}): "
            f"N_imag={v['n_imag']}, maxF={v['max_force_eV_A']:.5f} eV/A, "
            f"E_TZVPD(78.4)={v['E_tzvpd_ha']:.6f} Ha{diag_note}."
        )
    for rxn_id, r in reactions.items():
        key_findings.append(
            f"{rxn_id}: dG(298K,eps=78.4)={r['dG_298K_eps78p4_rrho_1M_kcal_mol']:+.2f} (RRHO) / "
            f"{r['dG_298K_eps78p4_qrrho_1M_kcal_mol']:+.2f} (qRRHO) kcal/mol; "
            f"dG(353K,eps=60.9)={r['dG_353K_eps60p9_rrho_1M_kcal_mol']:+.2f} / "
            f"{r['dG_353K_eps60p9_qrrho_1M_kcal_mol']:+.2f} kcal/mol."
        )
    for nm, pinfo in partials.items():
        key_findings.append(
            f"{nm} saved cleanly as {pinfo['stage']} checkpoint (maxF={pinfo['max_force_eV_A']:.4f} eV/A) for Sprint #2."
        )

    quant: Dict[str, Any] = {
        "n_valleys_completed": len(valleys),
        "n_valleys_verified_n_imag_0": len(verified_names),
        "verified_valley_names": verified_names,
        "n_anions_strictly_diffuse_svpd_tzvpd": len(anions_diffuse),
        "zero_non_diffuse_anion_energies": True,
        "partial_checkpoints": partials,
        "reactions_dG_kcal_mol": {
            k: {
                "dG_298K_rrho": r["dG_298K_eps78p4_rrho_1M_kcal_mol"],
                "dG_298K_qrrho": r["dG_298K_eps78p4_qrrho_1M_kcal_mol"],
                "dG_353K_eps60p9_rrho": r["dG_353K_eps60p9_rrho_1M_kcal_mol"],
                "dG_353K_eps60p9_qrrho": r["dG_353K_eps60p9_qrrho_1M_kcal_mol"],
            }
            for k, r in reactions.items()
        },
    }

    p12_targets = ["glyceraldehyde", "dihydroxyacetone", "C3_aldol_alkoxide_SVPD", "C3_enolate_SVPD"]
    p12_done = all(t in verified_names for t in p12_targets)
    board = {
        "sprint": 1,
        "rung": 4,
        "cycle_id": "exp24_rung4_self_copying_loop_marathon",
        "expert_id": "quantum_chemist",
        "verdict": "PASS" if p12_done else ("PARTIAL" if len(verified_names) >= 2 else "CHECK"),
        "key_findings": key_findings,
        "quantitative_receipts": quant,
        "declared_assumptions": [
            "PySCF symmetry=False, zero coordinate freezes, DF-B3LYP/def2-universal-jkfit, IEF-PCM eps=78.4 (298.15 K) and eps=60.9 (353.15 K), 1 M aqueous standard state.",
            "Strict diffuse anion tier: def2-SVPD opt/Hessian + def2-TZVPD(grid=3, leb=17) SP for all q=-1 species (zero non-diffuse evaluations on anions).",
            "glycolaldehyde_enolate_SVPD and CH2O SPs recomputed at identical def2-TZVPD(grid=3, leb=17) tier so reaction energies have zero grid/basis mismatch.",
            "Bare-anion continuum IEF-PCM omits explicit first-shell water H-bonds; conformer search limited to single unpinned relaxed minimum per species.",
        ],
        "risks_or_tar_warnings": [
            "C3/C4 polyols and alkoxides possess multiple intramolecular H-bond conformers; lowest-energy conformer screening and microsolvation remain future checks.",
            "exp23_s1_cannizzaro_irc_and_c3c4_valleys.py stale seed_method metadata fixed to accurately state 'gas RHF/sto-3g pre-clean'.",
        ],
        "next_sprint_handoff": (
            "All 5 C3/C4 valleys verified N_imag=0; ready for CCSD(T)/def2-SVPD cross-check on DHA vs GA and base-catalyzed formose TS/IRC closure."
            if len(verified_names) == len(ALL_SPECIES)
            else f"Resume saved checkpoint(s) for {[k for k in ALL_SPECIES if k not in verified_names]} in Sprint #2, and proceed with CCSD(T)/def2-SVPD cross-check on DHA vs GA and TS_F2_aldol_enolate_CH2O IRC."
        ),
    }
    save_json(BOARD_JSON, board)
    log(f"[COMBINE] Wrote {OUT_JSON.name} ({len(verified_names)}/{len(ALL_SPECIES)} N_imag=0) and {BOARD_JSON.name}")
    return payload


def run_wave(
    species_list: Sequence[str], max_workers: int, wall_budget_s: float, stop_after: str = "all"
) -> List[Dict[str, Any]]:
    names = [s for s in species_list if s in ALL_SPECIES]
    if not names:
        return []
    n_workers = min(max_workers, len(names))
    log(
        f"[WAVE] Launching {names} (max_workers={n_workers}, OMP_NUM_THREADS=1 each, "
        f"wall_budget={wall_budget_s:.0f}s, stop_after={stop_after})"
    )
    jobs = [(nm, 1, 3000, wall_budget_s, stop_after) for nm in names]
    results: List[Dict[str, Any]] = []
    if n_workers == 1:
        for j in jobs:
            results.append(run_valley_worker(j))
            write_combined_outputs(align_refs=False)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for r in ex.map(run_valley_worker, jobs):
                results.append(r)
                write_combined_outputs(align_refs=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", default=",".join(ALL_SPECIES))
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--wall-budget-s", type=float, default=480.0)
    parser.add_argument("--stop-after", choices=["hess", "all"], default="all")
    parser.add_argument("--combine-only", action="store_true")
    parser.add_argument("--skip-ref-align", action="store_true")
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)

    if args.combine_only:
        write_combined_outputs(align_refs=not args.skip_ref_align)
        return

    req = [s.strip() for s in args.species.split(",") if s.strip()]
    run_wave(
        req,
        max_workers=max(1, min(2, args.max_workers)),
        wall_budget_s=float(args.wall_budget_s),
        stop_after=args.stop_after,
    )
    write_combined_outputs(align_refs=not args.skip_ref_align)


if __name__ == "__main__":
    main()
