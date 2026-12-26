#!/usr/bin/env python3
"""
Rung 4 (exp22) Sprint 1 — [SME-3] Prebiotic Network & Tar-Hunter Chemist
========================================================================
Finishes & IRC-verifies:
  1) TS_R11_strecker_uncat (CH2O + HCN -> HOCH2CN, 7 atoms, q=0, spin=0)
     - Loaded from Sprint 3 verified coordinates (sprint3_ts_strecker_r08taut.json)
     - Exact DF-B3LYP/def2-SVP IEF-PCM(eps=78.4) Hessian verification (N_imag==1, maxF<=0.008 eV/A)
     - Full bidirectional mass-weighted IRC -> exact analytical Hessians on RC & PC (N_imag==0)
     - Honest endpoint identity report (CH2O+HCN vs CH2O+HNC vs CH2OH+...CN- zwitterion vs HOCH2CN)
     - def2-TZVP IEF-PCM SP upgrade at eps=78.4 (298.15 K) AND eps=60.9 (353.15 K dielectric sensitivity)
     - Matched def2-TZVPD diffuse SP check on TS_R11, RC, PC, CH2O, HCN, HOCH2CN (eps=78.4)
     - Eyring/qRRHO + Wigner/Eckart kinetics, t_half at 298.15/353.15 K & 0.1/1.0 M, H/D KIE
  2) TS_R08_taut (HN=CHOH + H2O -> HCONH2 + H2O, 9 atoms, q=0, spin=0, 6-ring proton relay)
     - Seeded with HF/3-21G IEF-PCM(eps=78.4) exact Hessian (N_imag==1)
     - Baker P-RFO refinement in DF-B3LYP/def2-SVP IEF-PCM(eps=78.4) to N_imag==1, maxF<=0.02 (target 0.008)
     - Full bidirectional mass-weighted IRC -> exact analytical Hessians on RC & PC (N_imag==0)
     - def2-TZVP IEF-PCM SP upgrade at eps=78.4 (298.15 K) & eps=60.9 (353.15 K), native thermo, KIE
     - Explicit def2-SVP -> def2-TZVP basis-jump disclosure
  3) (If >= 3 min remain) TS_R11_strecker_w1 (CH2O + HCN + H2O -> HOCH2CN + H2O, 10 atoms)
     - Neutral 6-ring proton-relay Strecker test vs 40.7 kcal/mol zwitterionic uncat hill.

All shared primitives imported from src/quantum_core.py.
Pure-JSON checkpoints (including exact coords_ang and normalized Cartesian imag_mode_cart).
Zero .pkl dependencies, zero biology lookup tables, zero fitted rates, symmetry=False everywhere.
Strictly 1 CPU core (OMP/OPENBLAS/MKL=1, PYSCF_MAX_MEMORY=3500 MB).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
from collections import Counter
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

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
SPRINT3_JSON = RESULTS_DIR / "sprint3_ts_strecker_r08taut.json"
HF321G_SEEDS_JSON = CKPT_DIR / "hf321g_preopt_seeds.json"
OUTPUT_JSON = RESULTS_DIR / "sprint4_ts_strecker_and_taut.json"
LOG_FILE = CKPT_DIR / "s4_ts_strecker_taut.log"

XC = qc.DEFAULT_XC
OPT_BASIS = qc.OPT_BASIS_NEUTRAL  # def2-SVP
SP_BASIS = qc.SP_BASIS_NEUTRAL    # def2-TZVP
DIFFUSE_SP_BASIS = qc.SP_BASIS_ANION  # def2-TZVPD
DF_AUXBASIS = qc.DF_AUXBASIS      # def2-universal-jkfit
SOLVENT_MODEL = qc.DEFAULT_SOLVENT_MODEL  # IEF-PCM
EPS_298 = qc.EPS_WATER_298K       # 78.4
EPS_353 = qc.water_dielectric_ref(353.15)  # 60.9
OPT_GRID_LEVEL = 2
SP_GRID_LEVEL = 3
LEBEDEV_ORDER = 17
CONV_TOL_FINAL = 1e-9
BULK_WATER_M = qc.BULK_WATER_M

SOFT_BUDGET_S = 11.2 * 60.0       # Target completion inside 12-14 min total wall-clock
MIN_REM_FOR_W1_S = 3.0 * 60.0

RUN_START = 0.0
_SCF_COUNT = 0

MONOMER_DEFS: Dict[str, Dict[str, Any]] = {
    "H2O": {
        "symbols": ["O", "H", "H"],
        "coords": [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]],
        "charge": 0, "spin": 0, "sigma": 2,
    },
    "CH2O": {
        "symbols": ["C", "O", "H", "H"],
        "coords": [[0.0, 0.0, 0.0], [1.205, 0.0, 0.0], [-0.585, 0.94, 0.0], [-0.585, -0.94, 0.0]],
        "charge": 0, "spin": 0, "sigma": 2,
    },
    "HCN": {
        "symbols": ["H", "C", "N"],
        "coords": [[0.0, 0.0, -1.065], [0.0, 0.0, 0.0], [0.0, 0.0, 1.155]],
        "charge": 0, "spin": 0, "sigma": 1,
    },
    "HOCH2CN": {
        "symbols": ["C", "O", "H", "H", "H", "C", "N"],
        "coords": [
            [0.0, 0.0, 0.0], [0.05, 1.40, 0.0], [-0.54, -0.54, 0.90],
            [-0.54, -0.54, -0.90], [0.97, 1.67, 0.0], [1.38, -0.56, 0.0], [2.46, -1.00, 0.0],
        ],
        "charge": 0, "spin": 0, "sigma": 1,
    },
    "HN=CHOH": {
        "symbols": ["C", "H", "N", "H", "O", "H"],
        "coords": [
            [0.0, 0.0, 0.0], [-0.96, -0.52, 0.0], [1.13, -0.57, 0.0],
            [1.12, -1.59, 0.0], [-0.07, 1.33, 0.0], [0.77, 1.82, 0.0],
        ],
        "charge": 0, "spin": 0, "sigma": 1,
    },
    "HCONH2": {
        "symbols": ["C", "H", "N", "H", "H", "O"],
        "coords": [
            [0.0, 0.0, 0.0], [-0.96, -0.55, 0.0], [1.16, -0.66, 0.0],
            [1.15, -1.67, 0.0], [2.04, -0.18, 0.0], [-0.04, 1.23, 0.0],
        ],
        "charge": 0, "spin": 0, "sigma": 1,
    },
}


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


def _qc_df_pcm_mf(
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
    if _SCF_COUNT <= 4 or _SCF_COUNT % 10 == 0 or not mf.converged:
        _log(
            f"  [scf#{_SCF_COUNT}] {basis} q={charge} N={len(symbols)} eps={eps} "
            f"g={grid_level} E={mf.e_tot:.6f} conv={mf.converged} cyc={mf.cycles}"
        )
    return mf


@contextlib.contextmanager
def qc_pcm_env():
    """Route rung3_hill_referee SCF calls through quantum_core.build_df_solvent_mf."""
    prev_mf = hr.build_pyscf_mf
    prev_ckpt = hr.CKPT_DIR
    hr.build_pyscf_mf = _qc_df_pcm_mf
    hr.CKPT_DIR = CKPT_DIR
    try:
        yield
    finally:
        hr.build_pyscf_mf = prev_mf
        hr.CKPT_DIR = prev_ckpt


def _normalize_cart_mode(vec: np.ndarray, n_atoms: int) -> List[List[float]]:
    arr = np.asarray(vec, dtype=float).reshape(n_atoms, 3)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return [[round(float(x), 8) for x in row] for row in arr]


def _normalize_flat(vec: np.ndarray) -> List[float]:
    arr = np.asarray(vec, dtype=float).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return [round(float(x), 8) for x in arr]


def _key_distances(symbols: Sequence[str], coords_ang: np.ndarray, pairs: Sequence[Tuple[int, int]]) -> Dict[str, float]:
    c = np.asarray(coords_ang, dtype=float)
    return {f"{symbols[i]}{i}_{symbols[j]}{j}_A": round(float(np.linalg.norm(c[i] - c[j])), 4) for i, j in pairs}


def _forces_metrics(grad: np.ndarray) -> Tuple[float, float]:
    fev = -np.asarray(grad, dtype=float) * hr.HA_PER_BOHR_TO_EV_PER_ANG
    return float(np.max(np.linalg.norm(fev, axis=1))), float(np.sqrt(np.mean(np.sum(fev ** 2, axis=1))))


def _bond_list_str(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.28) -> List[str]:
    return [f"{a}-{b}" for a, b in hr.covalent_bond_signature(symbols, coords_ang, scale=scale)]


def _bond_dist(c1: Counter, c2: Counter) -> int:
    return sum(abs(c1[k] - c2[k]) for k in (set(c1.keys()) | set(c2.keys())))


def _connected_fragments(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.28) -> List[str]:
    """Identify disconnected covalent fragments (e.g. ['CH2O', 'HCN'] or ['HOCH2CN'])."""
    c = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    adj: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        ri = float(hr.covalent_radii[hr.atomic_numbers[symbols[i]]])
        for j in range(i + 1, n):
            rj = float(hr.covalent_radii[hr.atomic_numbers[symbols[j]]])
            if float(np.linalg.norm(c[i] - c[j])) <= scale * (ri + rj):
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
    frags: List[str] = []
    for start in range(n):
        if seen[start]:
            continue
        stack = [start]
        comp = []
        seen[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        counts = Counter(symbols[idx] for idx in comp)
        order = ["C", "H", "N", "O"]
        formula = "".join(
            f"{el}{counts[el] if counts[el] > 1 else ''}" for el in order if counts[el] > 0
        )
        frags.append(formula)
    return sorted(frags)


def _compute_sp(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
    grid_level: int = SP_GRID_LEVEL,
) -> Dict[str, Any]:
    t0 = time.time()
    mf = _qc_df_pcm_mf(
        symbols, coords_ang, xc=XC, basis=basis, charge=charge, spin=spin,
        solvent_model=SOLVENT_MODEL, eps=eps, conv_tol=CONV_TOL_FINAL,
        grid_level=grid_level, lebedev_order=LEBEDEV_ORDER,
    )
    if not mf.converged:
        raise RuntimeError(f"SP SCF did not converge: {basis} eps={eps} N={len(symbols)}")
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


def _native_thermo_crosscheck(res: Dict[str, Any], T_K: float = 298.15, P_atm: float = 1.0, rot_sym: int = 1) -> Dict[str, Any]:
    """Cross-check custom hr.compute_rrho_thermo against quantum_core.native_pyscf_thermo_summary."""
    nat = qc.native_pyscf_thermo_summary(
        res["symbols"], res["coords_ang"], res["energy_ha"], res["hessian_ha_bohr2"],
        basis=res["basis"], charge=res["charge"], spin=res["spin"], T_K=T_K, P_atm=P_atm,
    )
    native_sym = max(1, int(nat["sym_number"]))
    g_native_ha = float(nat["G_tot_ha"])
    if native_sym != rot_sym and rot_sym > 0:
        g_native_ha += (hr.R_J_MOL_K * T_K * math.log(rot_sym / native_sym)) / (hr.HA_TO_J * hr.AVOGADRO)

    ha_hr = hr.harmonic_analysis(res["symbols"], res["coords_ang"], res["hessian_ha_bohr2"])
    th_hr = hr.compute_rrho_thermo(
        res["energy_ha"], res["symbols"], res["coords_ang"], ha_hr["freqs_cm1"],
        ha_hr["inertia_amu_ang2"], ha_hr["is_linear"], T_K=T_K, P_atm=P_atm,
        rot_sym=rot_sym, spin=res["spin"],
    )
    diff_kcal = (th_hr["G_1atm_rrho_ha"] - g_native_ha) * hr.HA_TO_KCAL_MOL
    return {
        "T_K": float(T_K),
        "rot_sym": int(rot_sym),
        "native_sym_number": native_sym,
        "n_modes_real_pos": int(nat["n_positive_modes"]),
        "n_imag_filtered": int(nat["n_imag_or_nonpos_filtered"]),
        "G_native_pyscf_1atm_ha": round(g_native_ha, 8),
        "G_custom_hr_1atm_ha": round(float(th_hr["G_1atm_rrho_ha"]), 8),
        "diff_hr_minus_native_kcal_mol": round(diff_kcal, 5),
        "within_0p05_kcal_mol": bool(abs(diff_kcal) <= 0.05),
    }


def _serialize_stationary(res: Dict[str, Any], include_imag_mode: bool = False) -> Dict[str, Any]:
    n_at = len(res["symbols"])
    out: Dict[str, Any] = {
        "label": res["label"],
        "symbols": list(res["symbols"]),
        "charge": int(res["charge"]),
        "spin": int(res["spin"]),
        "coords_ang": [[round(float(x), 8) for x in row] for row in res["coords_ang"]],
        "energy_ha": round(float(res["energy_ha"]), 10),
        "xc": res["xc"],
        "basis": res["basis"],
        "df_auxbasis": DF_AUXBASIS,
        "solvent_model": res["solvent_model"],
        "eps": res["eps"],
        "grid_level": int(res["grid_level"]),
        "lebedev_order": res.get("lebedev_order"),
        "symmetry": False,
        "converged": bool(res["converged"]),
        "n_steps": int(res.get("n_steps", 0)),
        "max_force_eV_A": round(float(res["max_force_eV_A"]), 6),
        "rms_force_eV_A": round(float(res["rms_force_eV_A"]), 6),
        "dipole_com_debye": round(float(res.get("dipole_com_debye", res["dipole_debye"])), 4),
        "dipole_com_vec_debye": res.get("dipole_com_vec_debye"),
        "dipole_origin": "center_of_mass",
        "n_imag": int(res["n_imag"]),
        "imag_freq_cm1": round(float(res["freqs_cm1"][0]), 2),
        "freqs_cm1": [round(float(f), 2) for f in res["freqs_cm1"]],
        "is_linear": bool(res["is_linear"]),
        "wall_s": res.get("wall_s", 0.0),
    }
    if include_imag_mode and "imag_mode_cart" in res:
        out["imag_mode_cart"] = _normalize_cart_mode(res["imag_mode_cart"], n_at)
        out["imag_mode_mw"] = _normalize_flat(res["imag_mode_mw"])
        out["imag_mode_cart_norm"] = round(float(np.linalg.norm(np.asarray(out["imag_mode_cart"]))), 8)
    return out


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _compute_hf_pcm_seed_hessian(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = "3-21G",
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
) -> Dict[str, Any]:
    """Analytical RHF/3-21G IEF-PCM(eps=78.4) Hessian to seed Baker P-RFO search direction."""
    t0 = time.time()
    coords = np.asarray(coords_ang, dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    mol = qc.build_pyscf_mol(symbols, coords, basis=basis, charge=charge, spin=spin)
    mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    mf = mf.PCM()
    mf.with_solvent.method = SOLVENT_MODEL
    mf.with_solvent.eps = float(eps)
    mf.with_solvent.lebedev_order = LEBEDEV_ORDER
    mf.with_solvent.verbose = 0
    mf.conv_tol = 1e-9
    mf.max_cycle = 160
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"HF/{basis} IEF-PCM SCF did not converge.")
    gobj = mf.nuc_grad_method()
    grad = np.asarray(gobj.kernel(), dtype=float)
    hobj = mf.Hessian()
    hobj.verbose = 0
    h_4d = np.asarray(hobj.kernel(), dtype=float)
    h_2d = qc.hess_4d_to_2d(h_4d)
    ha = hr.harmonic_analysis(symbols, coords, h_2d)
    max_f, rms_f = _forces_metrics(grad)
    _log(
        f"  [HF/{basis} PCM seed] E={mf.e_tot:.6f} N_imag={ha['n_imag']} "
        f"nu0={ha['freqs_cm1'][0]:.1f} nu1={ha['freqs_cm1'][1]:.1f} max_f={max_f:.4f} ({time.time()-t0:.1f}s)"
    )
    return {
        "basis": basis,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(eps),
        "energy_ha": float(mf.e_tot),
        "coords_ang": coords,
        "grad": grad,
        "hessian_ha_bohr2": h_2d,
        "freqs_cm1": ha["freqs_cm1"],
        "n_imag": int(ha["n_imag"]),
        "imag_mode_mw": ha["modes_mw"][:, 0],
        "imag_mode_cart": ha["modes_cart"][:, 0],
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "wall_s": round(time.time() - t0, 2),
    }


def _polish_hf_pcm_saddle(
    name: str,
    symbols: Sequence[str],
    seed: Dict[str, Any],
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
    max_steps: int = 18,
    fmax_eV_A: float = 0.04,
) -> Dict[str, Any]:
    """Quick Baker P-RFO polish at HF/3-21G IEF-PCM if gas->PCM shift disturbed N_imag or forces."""
    if seed["n_imag"] == 1 and seed["max_force_eV_A"] <= 0.12 and seed["freqs_cm1"][0] <= -100.0:
        return seed
    _log(f"  [{name}] polishing HF/3-21G PCM seed (max_f={seed['max_force_eV_A']:.3f}, N_imag={seed['n_imag']})...")
    masses = hr.get_masses_amu(symbols)
    coords = seed["coords_ang"].copy()
    grad = seed["grad"].copy()
    e_ha = seed["energy_ha"]
    H_2d = seed["hessian_ha_bohr2"].copy()
    mode_mw = seed["imag_mode_mw"]
    trust_A = 0.06
    dm0 = None
    for step in range(max_steps):
        mf_f, _ = _forces_metrics(grad)
        if mf_f <= fmax_eV_A:
            break
        dx, chosen, _, _, _ = hr.prfo_step(symbols, coords, grad, H_2d, masses, prev_mode_mw=mode_mw, max_step_A=trust_A)
        cand = coords + dx
        cand = cand - qc.center_of_mass_ang(symbols, cand)
        mol = qc.build_pyscf_mol(symbols, cand, basis="3-21G", charge=charge, spin=spin)
        mf = scf.RHF(mol).PCM()
        mf.with_solvent.method = SOLVENT_MODEL
        mf.with_solvent.eps = float(eps)
        mf.with_solvent.lebedev_order = LEBEDEV_ORDER
        mf.with_solvent.verbose = 0
        mf.conv_tol = 1e-9
        mf.verbose = 0
        mf.kernel(dm0=dm0) if dm0 is not None else mf.kernel()
        if not mf.converged:
            trust_A = max(0.01, trust_A * 0.5)
            continue
        g_new = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
        new_f, _ = _forces_metrics(g_new)
        dx_bohr = (cand - coords).reshape(-1) * hr.ANG_TO_BOHR
        H_2d = hr.bofill_hessian_update(H_2d, dx_bohr, (g_new - grad).reshape(-1))
        coords, e_ha, grad, dm0, mode_mw = cand, float(mf.e_tot), g_new, mf.make_rdm1(), chosen
        trust_A = min(0.10, trust_A * 1.15) if new_f < mf_f else max(0.01, trust_A * 0.6)
        if step % 4 == 0:
            _log(f"    [{name} hf-pcm#{step}] E={e_ha:.6f} max_f={new_f:.4f}")
    return _compute_hf_pcm_seed_hessian(symbols, coords, basis="3-21G", charge=charge, spin=spin, eps=eps)


def _optimize_ts_prfo(
    name: str,
    symbols: Sequence[str],
    init_coords: np.ndarray,
    init_H_2d: np.ndarray,
    prev_mode_mw: Optional[np.ndarray] = None,
    charge: int = 0,
    spin: int = 0,
    max_steps: int = 24,
    init_trust_A: float = 0.06,
    tight_fmax_eV_A: float = 0.008,
    tight_rms_eV_A: float = 0.0035,
    accept_fmax_eV_A: float = 0.020,
    hess_refresh_every: int = 12,
    imag_freq_ceiling_cm1: float = -50.0,
    deadline_epoch: Optional[float] = None,
) -> Dict[str, Any]:
    """Baker P-RFO + Bofill Hessian updates in DF-B3LYP/def2-SVP IEF-PCM(eps=78.4)."""
    t0 = time.time()
    masses = hr.get_masses_amu(symbols)
    cur_coords = np.asarray(init_coords, dtype=float).copy()
    cur_coords = cur_coords - qc.center_of_mass_ang(symbols, cur_coords)
    H_2d = qc.hess_4d_to_2d(init_H_2d) if np.asarray(init_H_2d).ndim == 4 else np.asarray(init_H_2d, dtype=float).copy()
    mode_mw = prev_mode_mw
    trust_A = float(init_trust_A)
    history: List[Dict[str, Any]] = []
    n_exact_hess = 0
    converged_tight = False

    with qc_pcm_env():
        e_ha, grad, mf_cur = hr.compute_energy_grad(
            symbols, cur_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
        )
        dm0 = mf_cur.make_rdm1()
        best_f, best_rms = _forces_metrics(grad)
        best_state = (cur_coords.copy(), e_ha, grad.copy(), H_2d.copy(), dm0, mode_mw)
        last_refresh_step = 0

        for step in range(max_steps):
            max_f, rms_f = _forces_metrics(grad)
            history.append({
                "step": step,
                "energy_ha": round(float(e_ha), 8),
                "max_force_eV_A": round(max_f, 5),
                "rms_force_eV_A": round(rms_f, 5),
                "trust_A": round(trust_A, 4),
            })
            _log(f"  [{name} prfo#{step}] E={e_ha:.6f} max_f={max_f:.4f} rms_f={rms_f:.4f} trust={trust_A:.4f}")

            if max_f <= best_f:
                best_f, best_rms = max_f, rms_f
                best_state = (cur_coords.copy(), e_ha, grad.copy(), H_2d.copy(), dm0, mode_mw)

            if max_f <= tight_fmax_eV_A and rms_f <= tight_rms_eV_A:
                converged_tight = True
                break

            if step >= 6 and best_f <= accept_fmax_eV_A and max_f > best_f * 0.98 and trust_A <= 0.009:
                _log(f"  [{name}] plateaued near Lebedev-17 noise floor; taking best (max_f={best_f:.4f})")
                break

            if deadline_epoch is not None and time.time() >= deadline_epoch:
                _log(f"  [{name}] hit step deadline at #{step}; taking best (max_f={best_f:.4f})")
                break

            if step > 0 and (step - last_refresh_step) >= hess_refresh_every and max_f > accept_fmax_eV_A:
                _log(f"  [{name}] refreshing exact {OPT_BASIS} Hessian at step #{step}...")
                e_ha, grad, hess, mf_cur = hr.compute_analytical_hessian(
                    symbols, cur_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                    grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm0,
                )
                H_2d = qc.hess_4d_to_2d(hess)
                ha_mid = hr.harmonic_analysis(symbols, cur_coords, H_2d, masses_amu=masses)
                mode_mw = ha_mid["modes_mw"][:, 0]
                n_exact_hess += 1
                last_refresh_step = step
                _log(f"  [{name}] refresh N_imag={ha_mid['n_imag']} nu0={ha_mid['freqs_cm1'][0]:.1f}")

            dx_ang, chosen_mode, _k, _ov, _n_neg = hr.prfo_step(
                symbols, cur_coords, grad, H_2d, masses, prev_mode_mw=mode_mw, max_step_A=trust_A
            )
            if float(np.max(np.linalg.norm(dx_ang, axis=1))) < 1e-5:
                break

            cand = cur_coords + dx_ang
            cand = cand - qc.center_of_mass_ang(symbols, cand)
            try:
                e_new, grad_new, mf_new = hr.compute_energy_grad(
                    symbols, cand, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                    grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm0,
                )
            except RuntimeError:
                trust_A = max(0.005, trust_A * 0.5)
                continue

            new_max_f, _ = _forces_metrics(grad_new)
            if abs(e_new - e_ha) > 0.015 or (new_max_f > max(0.25, 2.5 * max_f) and trust_A > 0.008):
                _log(f"  [{name}] REJECTED spike (dE={e_new-e_ha:+.5f}, maxF={new_max_f:.4f}); halving trust")
                trust_A = max(0.005, trust_A * 0.5)
                continue

            dx_bohr_flat = (cand - cur_coords).reshape(-1) * hr.ANG_TO_BOHR
            dg_flat = (grad_new - grad).reshape(-1)
            cur_coords, e_ha, grad, mf_cur = cand, e_new, grad_new, mf_new
            dm0 = mf_cur.make_rdm1()
            mode_mw = chosen_mode
            H_2d = hr.bofill_hessian_update(H_2d, dx_bohr_flat, dg_flat)
            trust_A = min(0.08, trust_A * 1.12) if new_max_f < max_f else max(0.005, trust_A * 0.6)

        cur_f, _ = _forces_metrics(grad)
        if best_f < cur_f:
            _log(f"  [{name}] restoring best geometry (max_f={best_f:.4f} < {cur_f:.4f})")
            cur_coords, e_ha, grad, H_2d, dm0, mode_mw = best_state

        _log(f"  [{name}] computing FINAL EXACT {OPT_BASIS} analytical Hessian...")
        e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
            symbols, cur_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm0,
        )
        H_2d = qc.hess_4d_to_2d(hess)
        n_exact_hess += 1
        ha_final = hr.harmonic_analysis(symbols, cur_coords, H_2d, masses_amu=masses)

    cur_coords = cur_coords - qc.center_of_mass_ang(symbols, cur_coords)
    dip_mag, dip_vec = qc.com_dipole_debye(mf_final, symbols, cur_coords)
    max_f, rms_f = _forces_metrics(grad)
    nu0 = float(ha_final["freqs_cm1"][0])
    ts_verified = bool(max_f <= accept_fmax_eV_A and ha_final["n_imag"] == 1 and nu0 <= imag_freq_ceiling_cm1)
    imag_vec_mw = ha_final["modes_mw"][:, 0].reshape(len(symbols), 3)
    atom_contrib = np.sum(imag_vec_mw ** 2, axis=1)
    h_contrib = {int(i): float(atom_contrib[i]) for i, s in enumerate(symbols) if s == "H"}
    heavy_contrib = {f"{s}{i}": round(float(atom_contrib[i]), 4) for i, s in enumerate(symbols) if s != "H"}

    ts_res = {
        "label": f"s4_{name}",
        "symbols": list(symbols),
        "coords_ang": cur_coords,
        "energy_ha": float(e_ha),
        "charge": int(charge),
        "spin": int(spin),
        "xc": XC,
        "basis": OPT_BASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL),
        "lebedev_order": int(LEBEDEV_ORDER),
        "converged": bool(max_f <= accept_fmax_eV_A),
        "converged_tight_0p008": bool(converged_tight and max_f <= tight_fmax_eV_A),
        "ts_verified": ts_verified,
        "n_steps": len(history),
        "n_exact_hessians": int(n_exact_hess),
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_debye": dip_mag,
        "dipole_com_debye": dip_mag,
        "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass",
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": ha_final["freqs_cm1"],
        "imag_freq_cm1": nu0,
        "n_imag": int(ha_final["n_imag"]),
        "n_imag_strict_1cm1": int(ha_final["n_imag_strict_1cm1"]),
        "imag_mode_mw": ha_final["modes_mw"][:, 0],
        "imag_mode_cart": ha_final["modes_cart"][:, 0],
        "h_imag_participation": h_contrib,
        "heavy_imag_participation": heavy_contrib,
        "is_linear": bool(ha_final["is_linear"]),
        "inertia_amu_ang2": ha_final["inertia_amu_ang2"],
        "opt_history": history,
        "wall_s": round(time.time() - t0, 2),
    }
    _save_json(CKPT_DIR / f"s4_ts_{name}.json", _serialize_stationary(ts_res, include_imag_mode=True))
    _log(
        f"[{name}] TS FINAL verified={ts_verified} tight={ts_res['converged_tight_0p008']} "
        f"E={e_ha:.6f} N_imag={ts_res['n_imag']} nu*={nu0:.2f} cm-1 "
        f"max_f={max_f:.4f} rms_f={rms_f:.4f} dip_COM={dip_mag:.3f}D ({ts_res['wall_s']:.1f}s)"
    )
    return ts_res


def _verify_ts_from_coords(
    name: str,
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int = 0,
    spin: int = 0,
    tight_fmax_eV_A: float = 0.008,
    accept_fmax_eV_A: float = 0.020,
) -> Dict[str, Any]:
    """Run exact analytical DF-B3LYP/def2-SVP IEF-PCM Hessian directly on converged coords; polish only if needed."""
    t0 = time.time()
    masses = hr.get_masses_amu(symbols)
    coords = np.asarray(coords_ang, dtype=float)
    coords = coords - qc.center_of_mass_ang(symbols, coords)
    with qc_pcm_env():
        e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
            symbols, coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
        )
    H_2d = qc.hess_4d_to_2d(hess)
    ha = hr.harmonic_analysis(symbols, coords, H_2d, masses_amu=masses)
    max_f, rms_f = _forces_metrics(grad)
    nu0 = float(ha["freqs_cm1"][0])
    if max_f > tight_fmax_eV_A or ha["n_imag"] != 1 or nu0 > -50.0:
        _log(f"[{name}] exact check max_f={max_f:.4f}, N_imag={ha['n_imag']}, nu*={nu0:.2f} -> polishing via P-RFO")
        return _optimize_ts_prfo(
            name, symbols, coords, H_2d, prev_mode_mw=ha["modes_mw"][:, 0],
            charge=charge, spin=spin, max_steps=10, init_trust_A=0.02,
            tight_fmax_eV_A=tight_fmax_eV_A, accept_fmax_eV_A=accept_fmax_eV_A,
        )
    dip_mag, dip_vec = qc.com_dipole_debye(mf_final, symbols, coords)
    imag_vec_mw = ha["modes_mw"][:, 0].reshape(len(symbols), 3)
    atom_contrib = np.sum(imag_vec_mw ** 2, axis=1)
    h_contrib = {int(i): float(atom_contrib[i]) for i, s in enumerate(symbols) if s == "H"}
    heavy_contrib = {f"{s}{i}": round(float(atom_contrib[i]), 4) for i, s in enumerate(symbols) if s != "H"}
    ts_res = {
        "label": f"s4_{name}",
        "symbols": list(symbols),
        "coords_ang": coords,
        "energy_ha": float(e_ha),
        "charge": int(charge),
        "spin": int(spin),
        "xc": XC,
        "basis": OPT_BASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL),
        "lebedev_order": int(LEBEDEV_ORDER),
        "converged": True,
        "converged_tight_0p008": bool(max_f <= tight_fmax_eV_A),
        "ts_verified": True,
        "n_steps": 0,
        "n_exact_hessians": 1,
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_debye": dip_mag,
        "dipole_com_debye": dip_mag,
        "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass",
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": ha["freqs_cm1"],
        "imag_freq_cm1": nu0,
        "n_imag": int(ha["n_imag"]),
        "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "imag_mode_mw": ha["modes_mw"][:, 0],
        "imag_mode_cart": ha["modes_cart"][:, 0],
        "h_imag_participation": h_contrib,
        "heavy_imag_participation": heavy_contrib,
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "wall_s": round(time.time() - t0, 2),
    }
    _save_json(CKPT_DIR / f"s4_ts_{name}.json", _serialize_stationary(ts_res, include_imag_mode=True))
    _log(
        f"[{name}] EXACT VERIFIED E={e_ha:.6f} N_imag=1 nu*={nu0:.2f} cm-1 "
        f"max_f={max_f:.4f} rms_f={rms_f:.4f} dip_COM={dip_mag:.3f}D ({ts_res['wall_s']:.1f}s)"
    )
    return ts_res


def _run_json_irc_bidirectional(
    name: str,
    ts_res: Dict[str, Any],
    delta_A: float = 0.08,
    irc_fmax_eV_A: float = 0.012,
    max_steps_s1: int = 18,
    max_steps_s2: int = 60,
    n_path_frames: int = 15,
) -> Dict[str, Any]:
    """Pure-JSON checkpointed bidirectional mass-weighted IRC -> exact analytical Hessians (N_imag==0)."""
    assert ts_res["n_imag"] == 1
    symbols = ts_res["symbols"]
    masses = hr.get_masses_amu(symbols)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    v_mw = np.asarray(ts_res["imag_mode_mw"], dtype=float)
    v_cart = (inv_sqrt_m * v_mw).reshape(len(symbols), 3)
    max_v = float(np.max(np.linalg.norm(v_cart, axis=1)))
    step_vec = v_cart * (delta_A / max(max_v, 1e-12))
    ts_coords = np.asarray(ts_res["coords_ang"], dtype=float)

    common_kw = dict(
        xc=XC, basis=OPT_BASIS, charge=ts_res["charge"], spin=ts_res["spin"],
        solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
        grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
    )
    endpoints: Dict[str, Dict[str, Any]] = {}
    branch_frames: Dict[str, List[Dict[str, Any]]] = {}

    with qc_pcm_env():
        for sign_label, sign in (("plus", +1.0), ("minus", -1.0)):
            t_b = time.time()
            start_coords = ts_coords + sign * step_vec
            start_coords = start_coords - qc.center_of_mass_ang(symbols, start_coords)
            s1 = hr.relax_minimum(
                symbols, start_coords, fmax_eV_A=max(irc_fmax_eV_A, 0.04),
                max_steps=max_steps_s1, maxstep_A=0.06, verify_hessian=False,
                record_trajectory=True, label=f"s4_{name}_{sign_label}_s1", **common_kw,
            )
            s2 = hr.relax_minimum(
                symbols, s1["coords_ang"], fmax_eV_A=irc_fmax_eV_A,
                max_steps=max_steps_s2, maxstep_A=0.15, verify_hessian=True,
                record_trajectory=True, retry_on_imag=True,
                label=f"s4_{name}_{sign_label}", **common_kw,
            )
            # Re-center & compute origin-independent COM dipole
            s2["coords_ang"] = s2["coords_ang"] - qc.center_of_mass_ang(symbols, s2["coords_ang"])
            mf_d = _qc_df_pcm_mf(
                symbols, s2["coords_ang"], xc=XC, basis=OPT_BASIS, charge=ts_res["charge"],
                spin=ts_res["spin"], solvent_model=SOLVENT_MODEL, eps=EPS_298,
                conv_tol=CONV_TOL_FINAL, grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
            )
            dip_mag, dip_vec = qc.com_dipole_debye(mf_d, symbols, s2["coords_ang"])
            s2["dipole_com_debye"] = dip_mag
            s2["dipole_com_vec_debye"] = dip_vec
            s2["dipole_debye"] = dip_mag

            dE_drop_kcal = (s2["energy_ha"] - ts_res["energy_ha"]) * hr.HA_TO_KCAL_MOL
            frags = _connected_fragments(symbols, s2["coords_ang"])
            _log(
                f"  [{name} IRC {sign_label}] steps={s1['n_steps']}+{s2['n_steps']} "
                f"E={s2['energy_ha']:.6f} (dE_TS={dE_drop_kcal:+.2f} kcal/mol) "
                f"N_imag={s2['n_imag']} min_f={s2['freqs_cm1'][0]:.1f} "
                f"max_f={s2['max_force_eV_A']:.4f} dip_COM={dip_mag:.3f}D frags={frags} ({time.time()-t_b:.1f}s)"
            )
            endpoints[sign_label] = s2
            frames = [{"coords_ang": ts_coords.copy(), "energy_ha": float(ts_res["energy_ha"])}]
            frames.extend(s1.get("traj_frames", []))
            frames.extend(s2.get("traj_frames", []))
            frames.append({"coords_ang": s2["coords_ang"].copy(), "energy_ha": float(s2["energy_ha"])})
            branch_frames[sign_label] = frames

            _save_json(
                CKPT_DIR / f"s4_irc_{name}_{sign_label}.json",
                {
                    "ts_name": name,
                    "branch": sign_label,
                    "delta_A": float(delta_A),
                    "dE_minus_TS_kcal_mol": round(dE_drop_kcal, 4),
                    "fragments": frags,
                    "bonds": _bond_list_str(symbols, s2["coords_ang"]),
                    "stationary": _serialize_stationary(s2, include_imag_mode=False),
                },
            )

    both_minima = (endpoints["plus"]["n_imag"] == 0) and (endpoints["minus"]["n_imag"] == 0)
    distinct = (
        hr.covalent_bond_signature(symbols, endpoints["plus"]["coords_ang"])
        != hr.covalent_bond_signature(symbols, endpoints["minus"]["coords_ang"])
        or hr.sorted_element_distance_rmsd(symbols, endpoints["plus"]["coords_ang"], endpoints["minus"]["coords_ang"]) > 0.20
    )
    return {
        "both_endpoints_minima": bool(both_minima),
        "endpoints_distinct": bool(distinct),
        "delta_A": float(delta_A),
        "endpoints": endpoints,
        "branch_frames": branch_frames,
    }


def _optimize_monomer(name: str) -> Dict[str, Any]:
    """Optimize monomer at DF-B3LYP/def2-SVP IEF-PCM(eps=78.4) + exact Hessian + TZVP SP (78.4 & 60.9)."""
    spec = MONOMER_DEFS[name]
    coords0 = np.asarray(spec["coords"], dtype=float)
    coords0 = coords0 - qc.center_of_mass_ang(spec["symbols"], coords0)
    with qc_pcm_env():
        opt = hr.relax_minimum(
            spec["symbols"], coords0, xc=XC, basis=OPT_BASIS,
            charge=spec["charge"], spin=spec["spin"],
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
            fmax_eV_A=0.006, max_steps=50, maxstep_A=0.15,
            verify_hessian=True, label=f"s4_mon_{name.replace('=','_')}",
        )
    opt["coords_ang"] = opt["coords_ang"] - qc.center_of_mass_ang(opt["symbols"], opt["coords_ang"])
    mf_d = _qc_df_pcm_mf(
        opt["symbols"], opt["coords_ang"], xc=XC, basis=OPT_BASIS, charge=spec["charge"],
        spin=spec["spin"], solvent_model=SOLVENT_MODEL, eps=EPS_298,
        conv_tol=CONV_TOL_FINAL, grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
    )
    dip_mag, dip_vec = qc.com_dipole_debye(mf_d, opt["symbols"], opt["coords_ang"])
    opt["dipole_com_debye"] = dip_mag
    opt["dipole_com_vec_debye"] = dip_vec
    opt["dipole_debye"] = dip_mag

    sp_78 = _compute_sp(opt["symbols"], opt["coords_ang"], SP_BASIS, spec["charge"], spec["spin"], eps=EPS_298)
    sp_60 = _compute_sp(opt["symbols"], opt["coords_ang"], SP_BASIS, spec["charge"], spec["spin"], eps=EPS_353)
    tx = _native_thermo_crosscheck(opt, T_K=298.15, P_atm=1.0, rot_sym=spec["sigma"])

    rec = {
        "name": name,
        "sigma": int(spec["sigma"]),
        "opt": opt,
        "sp_78": sp_78,
        "sp_60": sp_60,
        "sp_tzvpd_78": None,
        "native_thermo_crosscheck": tx,
    }
    _save_json(
        CKPT_DIR / f"s4_mon_{name.replace('=','_')}.json",
        {
            "name": name,
            "sigma": int(spec["sigma"]),
            "stationary": _serialize_stationary(opt),
            "sp_78": sp_78,
            "sp_60": sp_60,
            "native_thermo_crosscheck": tx,
        },
    )
    _log(
        f"[monomer {name}] E_svp={opt['energy_ha']:.6f} E_tzvp(78.4)={sp_78['energy_ha']:.6f} "
        f"E_tzvp(60.9)={sp_60['energy_ha']:.6f} N_imag={opt['n_imag']} min_f={opt['freqs_cm1'][0]:.1f} "
        f"dip_COM={dip_mag:.3f}D tx={tx['diff_hr_minus_native_kcal_mol']:+.4f}"
    )
    return rec


def _enrich_kinetics_qc(
    kin: Dict[str, Any],
    sep_monomers: Sequence[Dict[str, Any]],
    ts_res: Dict[str, Any],
    r_res: Dict[str, Any],
    n_solvent_partners: int,
    partner_conc_list: Sequence[float],
    e_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Use quantum_core.py for tunneling switches, pKw(T), and Smoluchowski diffusion caps."""
    nu_imag = float(ts_res["freqs_cm1"][0])
    symbols = ts_res["symbols"]
    ha_t = hr.harmonic_analysis(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])
    ha_r = hr.harmonic_analysis(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"])

    for _tkey, entry in kin["by_temperature"].items():
        T = float(entry["T_K"])
        k_w = float(entry["k_wigner_s_inv"])
        t_half_w = math.log(2.0) / k_w if k_w > 0 else float("inf")
        primary_name, kappa_use, eckart_bd, eckart_note = qc.choose_primary_tunneling(
            nu_imag, float(entry["kappa_wigner"]), float(entry["kappa_eckart"])
        )
        entry["half_life_Wigner_s"] = t_half_w
        entry["half_life_Wigner_human"] = hr.format_clock_time(t_half_w)
        entry["eckart_parabolic_breakdown_flag"] = bool(eckart_bd)
        entry["eckart_breakdown_note"] = eckart_note
        entry["primary_tunneling_method"] = primary_name
        entry["primary_kappa"] = round(kappa_use, 4)
        entry["primary_k_s_inv"] = k_w if eckart_bd else float(entry["k_eckart_s_inv"])
        entry["primary_half_life_s"] = t_half_w if eckart_bd else float(entry["half_life_eckart_s"])
        entry["primary_half_life_human"] = (
            entry["half_life_Wigner_human"] if eckart_bd else entry["half_life_eckart_human"]
        )
        entry["pKw_used"] = qc.water_pkw(T)
        entry["water_dielectric_ref_T"] = round(qc.water_dielectric_ref(T), 2)

        if sep_monomers:
            e_t = float(e_override["ts"] if e_override else ts_res["energy_ha"])
            e_r = float(e_override["reactant"] if e_override else r_res["energy_ha"])
            th_t = hr.compute_rrho_thermo(
                e_t, symbols, ts_res["coords_ang"], ha_t["freqs_cm1"],
                ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=T, rot_sym=1, spin=ts_res["spin"],
            )
            th_r = hr.compute_rrho_thermo(
                e_r, symbols, r_res["coords_ang"], ha_r["freqs_cm1"],
                ha_r["inertia_amu_ang2"], ha_r["is_linear"], T_K=T, rot_sym=1, spin=r_res["spin"],
            )
            G_sep_1M = 0.0
            G_sep_1M_q = 0.0
            E_sep = 0.0
            for idx_m, mon in enumerate(sep_monomers):
                m_opt = mon["opt"]
                e_m = float(e_override["sep"][idx_m] if (e_override and "sep" in e_override) else m_opt["energy_ha"])
                ha_m = hr.harmonic_analysis(m_opt["symbols"], m_opt["coords_ang"], m_opt["hessian_ha_bohr2"])
                th_m = hr.compute_rrho_thermo(
                    e_m, m_opt["symbols"], m_opt["coords_ang"], ha_m["freqs_cm1"],
                    ha_m["inertia_amu_ang2"], ha_m["is_linear"], T_K=T, rot_sym=mon["sigma"], spin=m_opt["spin"],
                )
                G_sep_1M += th_m["G_1M_rrho_ha"]
                G_sep_1M_q += th_m["G_1M_qrrho_ha"]
                E_sep += e_m

            dE_sep = (e_t - E_sep) * hr.HA_TO_KCAL_MOL
            dG_1M = (th_t["G_1M_rrho_ha"] - G_sep_1M) * hr.HA_TO_KCAL_MOL
            dG_1M_q = (th_t["G_1M_qrrho_ha"] - G_sep_1M_q) * hr.HA_TO_KCAL_MOL
            dG_bind_1M = (th_r["G_1M_rrho_ha"] - G_sep_1M) * hr.HA_TO_KCAL_MOL
            pref = (hr.KB_J_K * T) / hr.H_J_S
            k_1M_raw = kappa_use * pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T))
            k_1M_q_raw = kappa_use * pref * math.exp(-dG_1M_q / (hr.R_KCAL_MOL_K * T))
            mol_ord = len(sep_monomers)
            k_1M = qc.diffusion_capped_rate(k_1M_raw, T_K=T, molecularity=2) if mol_ord == 2 else k_1M_raw
            k_1M_q = qc.diffusion_capped_rate(k_1M_q_raw, T_K=T, molecularity=2) if mol_ord == 2 else k_1M_q_raw
            t_half_1M = math.log(2.0) / k_1M if k_1M > 0 else float("inf")
            t_half_1M_q = math.log(2.0) / k_1M_q if k_1M_q > 0 else float("inf")

            conc_table: Dict[str, Any] = {}
            for conc_M in partner_conc_list:
                c = float(conc_M)
                if mol_ord == 2 and n_solvent_partners == 0:
                    k_ps = k_1M * c
                    k_ps_q = k_1M_q * c
                    conc_shift = -hr.R_KCAL_MOL_K * T * math.log(max(c, 1e-30))
                elif mol_ord == 2 and n_solvent_partners == 1:
                    k_ps = k_1M * c
                    k_ps_q = k_1M_q * c
                    conc_shift = -hr.R_KCAL_MOL_K * T * math.log(max(c, 1e-30))
                else:
                    # 3-body with 1 solvent H2O -> effective bimolecular k_ps (M^-1 s^-1)
                    k_ps_raw = k_1M_raw * c
                    k_ps_q_raw = k_1M_q_raw * c
                    k_ps = qc.diffusion_capped_rate(k_ps_raw, T_K=T, molecularity=2)
                    k_ps_q = qc.diffusion_capped_rate(k_ps_q_raw, T_K=T, molecularity=2)
                    conc_shift = -hr.R_KCAL_MOL_K * T * math.log(max(c, 1e-30))
                t_h = math.log(2.0) / k_ps if k_ps > 0 else float("inf")
                t_hq = math.log(2.0) / k_ps_q if k_ps_q > 0 else float("inf")
                conc_table[f"{c:g}M"] = {
                    "partner_conc_M": c,
                    "conc_shift_kcal_mol": round(conc_shift, 4),
                    "dG_dag_eff_rrho_kcal_mol": round(dG_1M + conc_shift, 4),
                    "dG_dag_eff_qrrho_kcal_mol": round(dG_1M_q + conc_shift, 4),
                    "k_eff_primary": k_ps,
                    "t_half_rrho_s": t_h,
                    "t_half_rrho_human": hr.format_clock_time(t_h),
                    "t_half_qrrho_s": t_hq,
                    "t_half_qrrho_human": hr.format_clock_time(t_hq),
                }

            entry["separated_multimolecular"] = {
                "molecularity": mol_ord,
                "n_solvent_partners": int(n_solvent_partners),
                "dE_el_fwd_kcal_mol": round(dE_sep, 4),
                "dG_bind_complex_1M_kcal_mol": round(dG_bind_1M, 4),
                "dG_dag_1M_rrho_kcal_mol": round(dG_1M, 4),
                "dG_dag_1M_qrrho_kcal_mol": round(dG_1M_q, 4),
                "k_std_1M_primary_rrho": k_1M,
                "k_std_1M_primary_qrrho": k_1M_q,
                "k_std_1M_TST": pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T)),
                "k_std_1M_Wigner": float(entry["kappa_wigner"]) * pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T)),
                "k_std_1M_Eckart": float(entry["kappa_eckart"]) * pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T)),
                "t_half_1M_rrho_s": t_half_1M,
                "t_half_1M_rrho_human": hr.format_clock_time(t_half_1M),
                "t_half_1M_qrrho_s": t_half_1M_q,
                "t_half_1M_qrrho_human": hr.format_clock_time(t_half_1M_q),
                "k_diff_used_M_inv_s_inv": round(qc.water_diffusion_k_bimol(T), 1),
                "by_concentration": conc_table,
            }
    return kin


def _g1M_mon(mon: Dict[str, Any], e_ha: float, T_K: float) -> float:
    m_opt = mon["opt"]
    ha_m = hr.harmonic_analysis(m_opt["symbols"], m_opt["coords_ang"], m_opt["hessian_ha_bohr2"])
    th_m = hr.compute_rrho_thermo(
        e_ha, m_opt["symbols"], m_opt["coords_ang"], ha_m["freqs_cm1"],
        ha_m["inertia_amu_ang2"], ha_m["is_linear"], T_K=T_K, rot_sym=mon["sigma"], spin=m_opt["spin"],
    )
    return float(th_m["G_1M_rrho_ha"])


def _assemble_complete_ts_record(
    name: str,
    equation: str,
    category: str,
    ring_type: str,
    ts_res: Dict[str, Any],
    irc: Dict[str, Any],
    r_mon_names: Sequence[str],
    p_mon_names: Sequence[str],
    monomers: Dict[str, Dict[str, Any]],
    dist_pairs: Sequence[Tuple[int, int]],
    n_solvent_partners: int,
    partner_conc_list: Sequence[float],
    run_tzvpd_check: bool = False,
) -> Dict[str, Any]:
    """Match IRC endpoints, run TZVP(78.4/60.9) [+ optional TZVPD], thermo, kinetics, KIE, closure."""
    t0 = time.time()
    syms = ts_res["symbols"]
    q = int(ts_res["charge"])
    spn = int(ts_res["spin"])

    # Atom/charge/Clebsch-Gordan spin balance
    r_syms = [s for m in r_mon_names for s in MONOMER_DEFS[m]["symbols"]]
    p_syms = [s for m in p_mon_names for s in MONOMER_DEFS[m]["symbols"]]
    r_q = sum(MONOMER_DEFS[m]["charge"] for m in r_mon_names)
    p_q = sum(MONOMER_DEFS[m]["charge"] for m in p_mon_names)
    r_sp = [MONOMER_DEFS[m]["spin"] for m in r_mon_names]
    p_sp = [MONOMER_DEFS[m]["spin"] for m in p_mon_names]
    acb = hr.verify_atom_charge_balance(r_syms, r_q, sum(r_sp), syms, q, spn, p_syms, p_q, sum(p_sp))
    acb["spin_strict_check"] = qc.verify_reaction_spin_balance(r_sp, spn, p_sp)
    assert acb["balanced"] and acb["spin_strict_check"]["spin_ok"], f"Balance failed for {name}: {acb}"

    # Match plus/minus endpoints against reactant vs product bond signatures
    r_target = Counter()
    for m in r_mon_names:
        r_target.update(hr.covalent_bond_signature(monomers[m]["opt"]["symbols"], monomers[m]["opt"]["coords_ang"]))
    p_target = Counter()
    for m in p_mon_names:
        p_target.update(hr.covalent_bond_signature(monomers[m]["opt"]["symbols"], monomers[m]["opt"]["coords_ang"]))

    ep_p = irc["endpoints"]["plus"]
    ep_m = irc["endpoints"]["minus"]
    bp = Counter(hr.covalent_bond_signature(syms, ep_p["coords_ang"]))
    bm = Counter(hr.covalent_bond_signature(syms, ep_m["coords_ang"]))
    score_pm = _bond_dist(bp, r_target) + _bond_dist(bm, p_target)
    score_mp = _bond_dist(bm, r_target) + _bond_dist(bp, p_target)
    swapped = score_mp < score_pm
    if swapped:
        r_res, p_res = ep_m, ep_p
        r_key, p_key = "minus", "plus"
    else:
        r_res, p_res = ep_p, ep_m
        r_key, p_key = "plus", "minus"

    bond_mismatch = int(min(score_pm, score_mp))
    r_bonds = _bond_list_str(syms, r_res["coords_ang"])
    p_bonds = _bond_list_str(syms, p_res["coords_ang"])
    r_frags = _connected_fragments(syms, r_res["coords_ang"])
    p_frags = _connected_fragments(syms, p_res["coords_ang"])
    bond_change = r_bonds != p_bonds

    # Resample 15-frame Kabsch-aligned IRC path
    half_n = 7
    r_branch = list(reversed(irc["branch_frames"][r_key]))
    p_branch = irc["branch_frames"][p_key]
    r_sub = hr._resample_frames(r_branch, half_n + 1)[:-1]
    p_sub = hr._resample_frames(p_branch, half_n + 1)[1:]
    raw_path = r_sub + [{"coords_ang": ts_res["coords_ang"].copy(), "energy_ha": float(ts_res["energy_ha"])}] + p_sub
    aligned = [raw_path[0]["coords_ang"].copy()]
    for fr in raw_path[1:]:
        al, _ = hr.kabsch_align(fr["coords_ang"], aligned[-1])
        aligned.append(al)
    e_ref = float(r_res["energy_ha"])
    path_frames = [
        {
            "frame": i,
            "label": "reactant" if i == 0 else ("TS" if i == half_n else ("product" if i == 14 else f"path_{i}")),
            "energy_ha": round(float(fr["energy_ha"]), 8),
            "rel_energy_kcal_mol": round((float(fr["energy_ha"]) - e_ref) * hr.HA_TO_KCAL_MOL, 4),
            "coords_ang": [[round(float(x), 5) for x in row] for row in c_al],
        }
        for i, (fr, c_al) in enumerate(zip(raw_path, aligned))
    ]

    # Single points: def2-TZVP at eps=78.4 (298.15 K) and eps=60.9 (353.15 K)
    _log(f"[{name}] running DF-B3LYP/def2-TZVP SPs at eps=78.4 & eps=60.9...")
    sp_r_78 = _compute_sp(syms, r_res["coords_ang"], SP_BASIS, q, spn, eps=EPS_298)
    sp_t_78 = _compute_sp(syms, ts_res["coords_ang"], SP_BASIS, q, spn, eps=EPS_298)
    sp_p_78 = _compute_sp(syms, p_res["coords_ang"], SP_BASIS, q, spn, eps=EPS_298)

    sp_r_60 = _compute_sp(syms, r_res["coords_ang"], SP_BASIS, q, spn, eps=EPS_353)
    sp_t_60 = _compute_sp(syms, ts_res["coords_ang"], SP_BASIS, q, spn, eps=EPS_353)
    sp_p_60 = _compute_sp(syms, p_res["coords_ang"], SP_BASIS, q, spn, eps=EPS_353)

    # Optional matched def2-TZVPD check (eps=78.4) for strongly polar/zwitterionic TS
    tzvpd_check = None
    if run_tzvpd_check:
        _log(f"[{name}] running matched DF-B3LYP/def2-TZVPD SPs (eps=78.4)...")
        sp_r_d = _compute_sp(syms, r_res["coords_ang"], DIFFUSE_SP_BASIS, q, spn, eps=EPS_298)
        sp_t_d = _compute_sp(syms, ts_res["coords_ang"], DIFFUSE_SP_BASIS, q, spn, eps=EPS_298)
        sp_p_d = _compute_sp(syms, p_res["coords_ang"], DIFFUSE_SP_BASIS, q, spn, eps=EPS_298)
        for mname in set(list(r_mon_names) + list(p_mon_names)):
            if monomers[mname]["sp_tzvpd_78"] is None:
                mo = monomers[mname]["opt"]
                monomers[mname]["sp_tzvpd_78"] = _compute_sp(
                    mo["symbols"], mo["coords_ang"], DIFFUSE_SP_BASIS,
                    MONOMER_DEFS[mname]["charge"], MONOMER_DEFS[mname]["spin"], eps=EPS_298,
                )
        e_sep_r_tzvp = sum(monomers[m]["sp_78"]["energy_ha"] for m in r_mon_names)
        e_sep_r_tzvpd = sum(monomers[m]["sp_tzvpd_78"]["energy_ha"] for m in r_mon_names)
        e_sep_p_tzvp = sum(monomers[m]["sp_78"]["energy_ha"] for m in p_mon_names)
        e_sep_p_tzvpd = sum(monomers[m]["sp_tzvpd_78"]["energy_ha"] for m in p_mon_names)
        dE_rc_tzvp = (sp_t_78["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL
        dE_rc_tzvpd = (sp_t_d["energy_ha"] - sp_r_d["energy_ha"]) * hr.HA_TO_KCAL_MOL
        dE_sep_tzvp = (sp_t_78["energy_ha"] - e_sep_r_tzvp) * hr.HA_TO_KCAL_MOL
        dE_sep_tzvpd = (sp_t_d["energy_ha"] - e_sep_r_tzvpd) * hr.HA_TO_KCAL_MOL
        dE_rxn_tzvp = (e_sep_p_tzvp - e_sep_r_tzvp) * hr.HA_TO_KCAL_MOL
        dE_rxn_tzvpd = (e_sep_p_tzvpd - e_sep_r_tzvpd) * hr.HA_TO_KCAL_MOL
        tzvpd_check = {
            "basis": f"DF-{XC}/{DIFFUSE_SP_BASIS} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps=78.4, leb=17, grid=3)",
            "sp_energies_ha": {
                "reactant": sp_r_d["energy_ha"],
                "ts": sp_t_d["energy_ha"],
                "product": sp_p_d["energy_ha"],
                "sep_reactants": e_sep_r_tzvpd,
                "sep_products": e_sep_p_tzvpd,
            },
            "ts_dipole_com_debye_tzvpd": sp_t_d["dipole_com_debye"],
            "dE_TS_minus_RC_tzvp_kcal_mol": round(dE_rc_tzvp, 4),
            "dE_TS_minus_RC_tzvpd_kcal_mol": round(dE_rc_tzvpd, 4),
            "shift_TS_minus_RC_tzvpd_minus_tzvp_kcal_mol": round(dE_rc_tzvpd - dE_rc_tzvp, 4),
            "dE_TS_minus_sep_tzvp_kcal_mol": round(dE_sep_tzvp, 4),
            "dE_TS_minus_sep_tzvpd_kcal_mol": round(dE_sep_tzvpd, 4),
            "shift_TS_minus_sep_tzvpd_minus_tzvp_kcal_mol": round(dE_sep_tzvpd - dE_sep_tzvp, 4),
            "dE_rxn_sep_tzvpd_kcal_mol": round(dE_rxn_tzvpd, 4),
            "shift_rxn_sep_tzvpd_minus_tzvp_kcal_mol": round(dE_rxn_tzvpd - dE_rxn_tzvp, 4),
        }

    # Explicit def2-SVP -> def2-TZVP basis-jump / BSSE disclosure
    e_sep_r_svp = sum(monomers[m]["opt"]["energy_ha"] for m in r_mon_names)
    e_sep_p_svp = sum(monomers[m]["opt"]["energy_ha"] for m in p_mon_names)
    e_sep_r_78 = sum(monomers[m]["sp_78"]["energy_ha"] for m in r_mon_names)
    e_sep_p_78 = sum(monomers[m]["sp_78"]["energy_ha"] for m in p_mon_names)
    dE_rc_svp = (ts_res["energy_ha"] - r_res["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_rc_tzvp = (sp_t_78["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_sep_svp = (ts_res["energy_ha"] - e_sep_r_svp) * hr.HA_TO_KCAL_MOL
    dE_sep_tzvp = (sp_t_78["energy_ha"] - e_sep_r_78) * hr.HA_TO_KCAL_MOL
    dE_rxn_svp = (e_sep_p_svp - e_sep_r_svp) * hr.HA_TO_KCAL_MOL
    dE_rxn_tzvp = (e_sep_p_78 - e_sep_r_78) * hr.HA_TO_KCAL_MOL
    basis_jump_disclosure = {
        "dE_TS_minus_RC_svp_kcal_mol": round(dE_rc_svp, 4),
        "dE_TS_minus_RC_tzvp_kcal_mol": round(dE_rc_tzvp, 4),
        "jump_TS_minus_RC_tzvp_minus_svp_kcal_mol": round(dE_rc_tzvp - dE_rc_svp, 4),
        "dE_TS_minus_sep_svp_kcal_mol": round(dE_sep_svp, 4),
        "dE_TS_minus_sep_tzvp_kcal_mol": round(dE_sep_tzvp, 4),
        "jump_TS_minus_sep_tzvp_minus_svp_kcal_mol": round(dE_sep_tzvp - dE_sep_svp, 4),
        "dE_rxn_sep_svp_kcal_mol": round(dE_rxn_svp, 4),
        "dE_rxn_sep_tzvp_kcal_mol": round(dE_rxn_tzvp, 4),
        "jump_rxn_sep_tzvp_minus_svp_kcal_mol": round(dE_rxn_tzvp - dE_rxn_svp, 4),
    }

    # Dielectric sensitivity (eps=60.9 minus eps=78.4 at def2-TZVP)
    e_sep_r_60 = sum(monomers[m]["sp_60"]["energy_ha"] for m in r_mon_names)
    dE_rc_60 = (sp_t_60["energy_ha"] - sp_r_60["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_sep_60 = (sp_t_60["energy_ha"] - e_sep_r_60) * hr.HA_TO_KCAL_MOL
    dielectric_sensitivity = {
        "eps_298K": EPS_298,
        "eps_353K_ref": EPS_353,
        "dE_TS_minus_RC_eps78p4_kcal_mol": round(dE_rc_tzvp, 4),
        "dE_TS_minus_RC_eps60p9_kcal_mol": round(dE_rc_60, 4),
        "shift_TS_minus_RC_eps60p9_minus_78p4_kcal_mol": round(dE_rc_60 - dE_rc_tzvp, 4),
        "dE_TS_minus_sep_eps78p4_kcal_mol": round(dE_sep_tzvp, 4),
        "dE_TS_minus_sep_eps60p9_kcal_mol": round(dE_sep_60, 4),
        "shift_TS_minus_sep_eps60p9_minus_78p4_kcal_mol": round(dE_sep_60 - dE_sep_tzvp, 4),
        "note": "Single-point dielectric sensitivity on eps=78.4 SVP geometries/Hessians.",
    }

    # Native PySCF thermo cross-checks
    tx_r = _native_thermo_crosscheck(r_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_t = _native_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_p = _native_thermo_crosscheck(p_res, T_K=298.15, P_atm=1.0, rot_sym=1)

    sep_mons = [monomers[m] for m in r_mon_names]
    p_mons = [monomers[m] for m in p_mon_names]

    # Kinetics: SVP, TZVP(eps=78.4 @ 298.15 & 353.15), TZVP(eps=60.9 @ 353.15)
    kin_svp = _enrich_kinetics_qc(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(298.15, 353.15), reactant_sigma=1, ts_sigma=1, product_sigma=1),
        sep_mons, ts_res, r_res, n_solvent_partners, partner_conc_list,
    )
    e_ov_78 = {"reactant": sp_r_78["energy_ha"], "ts": sp_t_78["energy_ha"], "product": sp_p_78["energy_ha"], "sep": [m["sp_78"]["energy_ha"] for m in sep_mons]}
    kin_tzvp_78 = _enrich_kinetics_qc(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(298.15, 353.15), reactant_sigma=1, ts_sigma=1, product_sigma=1, energy_override_ha=e_ov_78),
        sep_mons, ts_res, r_res, n_solvent_partners, partner_conc_list, e_override=e_ov_78,
    )
    e_ov_60 = {"reactant": sp_r_60["energy_ha"], "ts": sp_t_60["energy_ha"], "product": sp_p_60["energy_ha"], "sep": [m["sp_60"]["energy_ha"] for m in sep_mons]}
    kin_tzvp_60_353 = _enrich_kinetics_qc(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(353.15,), reactant_sigma=1, ts_sigma=1, product_sigma=1, energy_override_ha=e_ov_60),
        sep_mons, ts_res, r_res, n_solvent_partners, partner_conc_list, e_override=e_ov_60,
    )

    # Separated-monomer dG_rxn (1 M)
    dG_rxn_sep_298 = (_g1M_mon(p_mons[0], p_mons[0]["sp_78"]["energy_ha"], 298.15)
                      + sum(_g1M_mon(m, m["sp_78"]["energy_ha"], 298.15) for m in p_mons[1:])
                      - sum(_g1M_mon(m, m["sp_78"]["energy_ha"], 298.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dG_rxn_sep_353_78 = (sum(_g1M_mon(m, m["sp_78"]["energy_ha"], 353.15) for m in p_mons)
                         - sum(_g1M_mon(m, m["sp_78"]["energy_ha"], 353.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dG_rxn_sep_353_60 = (sum(_g1M_mon(m, m["sp_60"]["energy_ha"], 353.15) for m in p_mons)
                         - sum(_g1M_mon(m, m["sp_60"]["energy_ha"], 353.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL

    # H/D KIE: top participating H AND all H atoms with participation >= 0.05
    h_part = ts_res["h_imag_participation"]
    top_h = max(h_part.items(), key=lambda kv: kv[1])[0] if h_part else None
    active_hs = sorted(int(i) for i, v in h_part.items() if v >= 0.05)
    kie_top_h = None
    kie_active_hs = None
    if top_h is not None:
        kh = hr.compute_eyring_tunneling_kinetics(
            r_res, ts_res, p_res, T_list_K=(298.15, 353.15), reactant_sigma=1, ts_sigma=1, product_sigma=1,
            deuterated_indices=[int(top_h)], energy_override_ha=e_ov_78,
        )
        kie_top_h = {
            "h_index": int(top_h),
            "imag_participation_mw2": round(float(h_part[top_h]), 4),
            "298.15K": kh["by_temperature"]["298.15K"]["KIE_H_to_D"],
            "353.15K": kh["by_temperature"]["353.15K"]["KIE_H_to_D"],
        }
    if active_hs:
        ka = hr.compute_eyring_tunneling_kinetics(
            r_res, ts_res, p_res, T_list_K=(298.15, 353.15), reactant_sigma=1, ts_sigma=1, product_sigma=1,
            deuterated_indices=active_hs, energy_override_ha=e_ov_78,
        )
        kie_active_hs = {
            "h_indices": active_hs,
            "298.15K": ka["by_temperature"]["298.15K"]["KIE_H_to_D"],
            "353.15K": ka["by_temperature"]["353.15K"]["KIE_H_to_D"],
        }

    k298 = kin_tzvp_78["by_temperature"]["298.15K"]
    k353_78 = kin_tzvp_78["by_temperature"]["353.15K"]
    k353_60 = kin_tzvp_60_353["by_temperature"]["353.15K"]
    closure_298 = float(k298["thermodynamic_closure_err_kcal_mol"])
    closure_353 = float(k353_78["thermodynamic_closure_err_kcal_mol"])

    rc_ser = _serialize_stationary(r_res)
    ts_ser = _serialize_stationary(ts_res, include_imag_mode=True)
    pc_ser = _serialize_stationary(p_res)
    rc_ser["key_distances_A"] = _key_distances(syms, r_res["coords_ang"], dist_pairs)
    ts_ser["key_distances_A"] = _key_distances(syms, ts_res["coords_ang"], dist_pairs)
    pc_ser["key_distances_A"] = _key_distances(syms, p_res["coords_ang"], dist_pairs)
    ts_ser["h_imag_participation"] = {str(k): round(float(v), 4) for k, v in h_part.items()}
    ts_ser["heavy_imag_participation"] = ts_res["heavy_imag_participation"]

    irc_verified = bool(
        irc["both_endpoints_minima"]
        and irc["endpoints_distinct"]
        and bond_change
        and closure_298 <= 0.001
        and closure_353 <= 0.001
    )
    matches_target_monomers = bool(bond_mismatch == 0)

    rec = {
        "id": name,
        "equation": equation,
        "category": category,
        "ring_type": ring_type,
        "basis_tier": "svp_tzvp",
        "opt_basis": OPT_BASIS,
        "sp_basis": SP_BASIS,
        "reactant_monomers": list(r_mon_names),
        "product_monomers": list(p_mon_names),
        "n_atoms": len(syms),
        "charge": q,
        "spin": spn,
        "ts_verified": bool(ts_res["ts_verified"]),
        "ts_converged_tight_0p008": bool(ts_res["converged_tight_0p008"]),
        "irc_verified": irc_verified,
        "irc_matches_target_monomers_exact": matches_target_monomers,
        "bond_signature_mismatch_score": bond_mismatch,
        "bond_change_observed": bool(bond_change),
        "irc_orientation_swapped": bool(swapped),
        "reactant_bonds": r_bonds,
        "product_bonds": p_bonds,
        "reactant_fragments": r_frags,
        "product_fragments": p_frags,
        "atom_charge_balance": acb,
        "reactant": rc_ser,
        "ts": ts_ser,
        "product": pc_ser,
        "sp_single_points_eps78p4": {"reactant": sp_r_78, "ts": sp_t_78, "product": sp_p_78},
        "sp_single_points_eps60p9": {"reactant": sp_r_60, "ts": sp_t_60, "product": sp_p_60},
        "def2_tzvpd_diffuse_check": tzvpd_check,
        "basis_jump_svp_to_tzvp_disclosure": basis_jump_disclosure,
        "dielectric_sensitivity_353K": dielectric_sensitivity,
        "native_thermo_crosscheck": {"reactant": tx_r, "ts": tx_t, "product": tx_p},
        "dG_rxn_separated_1M_298K_tzvp_kcal_mol": round(dG_rxn_sep_298, 4),
        "dG_rxn_separated_1M_353K_eps78p4_kcal_mol": round(dG_rxn_sep_353_78, 4),
        "dG_rxn_separated_1M_353K_eps60p9_kcal_mol": round(dG_rxn_sep_353_60, 4),
        "thermodynamic_closure_err_298K_kcal_mol": closure_298,
        "thermodynamic_closure_err_353K_kcal_mol": closure_353,
        "KIE_top_H_only": kie_top_h,
        "KIE_active_H_set": kie_active_hs,
        "kinetics_svp": kin_svp,
        "kinetics_tzvp_eps78p4": kin_tzvp_78,
        "kinetics_tzvp_353K_eps60p9": kin_tzvp_60_353,
        "irc_path_summary": {
            "both_endpoints_minima": bool(irc["both_endpoints_minima"]),
            "endpoints_distinct": bool(irc["endpoints_distinct"]),
            "delta_A": irc["delta_A"],
            "n_path_frames": len(path_frames),
            "ts_frame_index": half_n,
            "xyz_path_frames": path_frames,
        },
        "finalize_wall_s": round(time.time() - t0, 2),
    }

    _log(
        f"[{name}] COMPLETE irc_verified={irc_verified} exact_mon_match={matches_target_monomers} "
        f"r_frags={r_frags} p_frags={p_frags} | "
        f"298K dG‡(cmp)={k298['dG_dag_fwd_rrho_kcal_mol']:.3f} "
        f"dG‡(1M)={k298['separated_multimolecular']['dG_dag_1M_rrho_kcal_mol']:.3f} "
        f"dG_rxn(cmp)={k298['dG_rxn_rrho_kcal_mol']:.3f} "
        f"t1/2(cmp)={k298['primary_half_life_human']} "
        f"t1/2(1M)={k298['separated_multimolecular']['t_half_1M_rrho_human']} "
        f"353K(60.9) dG‡(1M)={k353_60['separated_multimolecular']['dG_dag_1M_rrho_kcal_mol']:.3f} "
        f"closure={closure_298:.1e} tx_ts={tx_t['diff_hr_minus_native_kcal_mol']:+.4f}"
    )
    return rec


def _save_master(
    ts_records: Dict[str, Any],
    monomers: Dict[str, Dict[str, Any]],
    w1_status: Dict[str, Any],
    notes: List[str],
) -> None:
    mon_out = {}
    max_tx = 0.0
    for k, m in monomers.items():
        tx = m["native_thermo_crosscheck"]
        max_tx = max(max_tx, abs(tx["diff_hr_minus_native_kcal_mol"]))
        mon_out[k] = {
            "sigma": m["sigma"],
            "stationary": _serialize_stationary(m["opt"]),
            "sp_tzvp_eps78p4": m["sp_78"],
            "sp_tzvp_eps60p9": m["sp_60"],
            "sp_tzvpd_eps78p4": m["sp_tzvpd_78"],
            "native_thermo_crosscheck": tx,
        }
    for v in ts_records.values():
        for part in ("reactant", "ts", "product"):
            tx = v.get("native_thermo_crosscheck", {}).get(part)
            if tx:
                max_tx = max(max_tx, abs(tx["diff_hr_minus_native_kcal_mol"]))

    payload = {
        "schema_version": "4.0",
        "rung": 4,
        "sprint": 1,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "worker": "[SME-3] Prebiotic Network & Tar-Hunter Chemist",
        "method": {
            "opt_hess_irc": f"DF-{XC}/{OPT_BASIS} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, conv_tol={CONV_TOL_FINAL})",
            "sp_upgrade_298K": f"DF-{XC}/{SP_BASIS} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, conv_tol={CONV_TOL_FINAL})",
            "sp_upgrade_353K_dielectric": f"DF-{XC}/{SP_BASIS} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_353}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, conv_tol={CONV_TOL_FINAL})",
            "diffuse_check_r11": f"DF-{XC}/{DIFFUSE_SP_BASIS} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, conv_tol={CONV_TOL_FINAL})",
            "seed_hessian_new_ts": f"RHF/3-21G + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER})",
            "shared_primitives_module": "src/quantum_core.py",
            "symmetry": False,
            "pyscf_threads": 1,
            "zero_pkl_dependencies": True,
            "zero_fitted_rate_constants": True,
        },
        "declared_assumptions": [
            f"T=298.15 K (pKw={qc.water_pkw(298.15):.2f}, eps={EPS_298}) and 353.15 K (pKw={qc.water_pkw(353.15):.2f}, eps_ref={EPS_353}).",
            "SVP geometry/Hessian optimizations run at eps=78.4; 353.15 K dielectric sensitivity uses single-point def2-TZVP at eps=60.9.",
            "RRHO primary with Grimme quasi-RRHO side-by-side; Wigner conservative fallback when |nu*|>1800 cm^-1 or kappa_eckart>1000 via quantum_core.choose_primary_tunneling.",
            "Smoluchowski diffusion cap applied to bimolecular/effective-bimolecular rate constants via quantum_core.diffusion_capped_rate.",
        ],
        "summary": {
            "ts_verified_n_imag_1": [k for k, v in ts_records.items() if v.get("ts_verified")],
            "ts_irc_verified": [k for k, v in ts_records.items() if v.get("irc_verified")],
            "ts_exact_monomer_match": [k for k, v in ts_records.items() if v.get("irc_matches_target_monomers_exact")],
            "ts_r11_w1_status": w1_status,
            "max_thermo_crosscheck_err_kcal_mol": round(max_tx, 5),
            "total_scf_calls": _SCF_COUNT,
            "elapsed_wall_s": round(time.time() - RUN_START, 2),
        },
        "notes": notes,
        "monomers": mon_out,
        "transition_states": ts_records,
    }
    _save_json(OUTPUT_JSON, payload)
    _log(f"Saved {OUTPUT_JSON.relative_to(REPO_ROOT)} (elapsed={(time.time()-RUN_START)/60.0:.2f} min)")


def main() -> None:
    global RUN_START
    RUN_START = time.time()
    deadline = RUN_START + SOFT_BUDGET_S
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    _log(f"=== exp22 Rung 4 Sprint 1 [SME-3] START | soft_budget={SOFT_BUDGET_S/60.0:.1f} min ===")

    with open(SPRINT3_JSON, "r", encoding="utf-8") as f:
        s3 = json.load(f)
    with open(HF321G_SEEDS_JSON, "r", encoding="utf-8") as f:
        hf_seeds = json.load(f)

    monomers: Dict[str, Dict[str, Any]] = {}
    ts_records: Dict[str, Any] = {}
    w1_status: Dict[str, Any] = {"status": "NOT_STARTED"}
    notes: List[str] = []

    # 1) Optimize & verify all 6 required neutral monomers in parallel-free 1-core sequence
    for mname in ("CH2O", "HCN", "HOCH2CN", "H2O", "HN=CHOH", "HCONH2"):
        monomers[mname] = _optimize_monomer(mname)

    # 2) TASK 1: TS_R11_strecker_uncat (CH2O + HCN -> HOCH2CN, 7 atoms, q=0, spin=0)
    r11_s3 = s3["transition_states"]["TS_R11_strecker_uncat"]["ts"]
    r11_syms = r11_s3["symbols"]
    r11_coords = np.asarray(r11_s3["coords_ang"], dtype=float)
    r11_pairs = [(0, 4), (0, 1), (1, 6), (4, 6), (4, 5), (5, 6)]

    ts_r11 = _verify_ts_from_coords(
        "TS_R11_strecker_uncat", r11_syms, r11_coords, charge=0, spin=0,
        tight_fmax_eV_A=0.008, accept_fmax_eV_A=0.020,
    )
    if ts_r11["ts_verified"]:
        irc_r11 = _run_json_irc_bidirectional(
            "TS_R11_strecker_uncat", ts_r11, delta_A=0.10, irc_fmax_eV_A=0.012,
            max_steps_s1=18, max_steps_s2=65, n_path_frames=15,
        )
        rec_r11 = _assemble_complete_ts_record(
            "TS_R11_strecker_uncat",
            "CH2O + HCN -> HOCH2CN",
            "baseline_uncatalyzed_Strecker",
            "Zwitterionic CH2OH+...CN- ion-pair C-C addition in IEF-PCM",
            ts_r11, irc_r11,
            r_mon_names=["CH2O", "HCN"], p_mon_names=["HOCH2CN"],
            monomers=monomers, dist_pairs=r11_pairs,
            n_solvent_partners=0, partner_conc_list=(0.1, 1.0),
            run_tzvpd_check=True,
        )
        ts_records["TS_R11_strecker_uncat"] = rec_r11
        notes.append(
            f"TS_R11_strecker_uncat IRC endpoints: RC_frags={rec_r11['reactant_fragments']}, "
            f"PC_frags={rec_r11['product_fragments']}, exact_monomer_match={rec_r11['irc_matches_target_monomers_exact']}."
        )
    else:
        ts_records["TS_R11_strecker_uncat"] = {
            "id": "TS_R11_strecker_uncat", "ts_verified": False, "irc_verified": False,
            "ts": _serialize_stationary(ts_r11, include_imag_mode=True),
        }
    _save_master(ts_records, monomers, w1_status, notes)

    # 3) TASK 2: TS_R08_taut (HN=CHOH + H2O -> HCONH2 + H2O, 9 atoms, q=0, spin=0)
    r08_seed_raw = hf_seeds["TS_R08_taut"]
    r08_syms = r08_seed_raw["symbols"]
    r08_coords0 = np.asarray(r08_seed_raw["coords_A"], dtype=float)
    r08_pairs = [(0, 2), (0, 4), (4, 5), (5, 6), (6, 8), (2, 8)]
    _log(f"[TS_R08_taut] HF/3-21G PCM seed distances: {_key_distances(r08_syms, r08_coords0, r08_pairs)}")

    hf_r08 = _compute_hf_pcm_seed_hessian(r08_syms, r08_coords0, basis="3-21G", charge=0, spin=0, eps=EPS_298)
    hf_r08 = _polish_hf_pcm_saddle("TS_R08_taut", r08_syms, hf_r08, charge=0, spin=0, eps=EPS_298)
    rem_r08 = deadline - time.time()
    _log(f"[Budget before TS_R08_taut SVP P-RFO] remaining={rem_r08/60.0:.2f} min")

    ts_r08 = _optimize_ts_prfo(
        "TS_R08_taut", r08_syms, hf_r08["coords_ang"], hf_r08["hessian_ha_bohr2"],
        prev_mode_mw=hf_r08["imag_mode_mw"], charge=0, spin=0,
        max_steps=26, init_trust_A=0.06, tight_fmax_eV_A=0.008, accept_fmax_eV_A=0.020,
        hess_refresh_every=12, imag_freq_ceiling_cm1=-50.0,
        deadline_epoch=deadline - 120.0,
    )
    if ts_r08["ts_verified"]:
        irc_r08 = _run_json_irc_bidirectional(
            "TS_R08_taut", ts_r08, delta_A=0.08, irc_fmax_eV_A=0.012,
            max_steps_s1=18, max_steps_s2=65, n_path_frames=15,
        )
        rec_r08 = _assemble_complete_ts_record(
            "TS_R08_taut",
            "HN=CHOH + H2O -> HCONH2 + H2O",
            "parasitic_HCN_hydrolysis_tautomerization",
            "6-membered cyclic proton-relay (+1 catalytic H2O)",
            ts_r08, irc_r08,
            r_mon_names=["HN=CHOH", "H2O"], p_mon_names=["HCONH2", "H2O"],
            monomers=monomers, dist_pairs=r08_pairs,
            n_solvent_partners=1, partner_conc_list=(0.1, 1.0, BULK_WATER_M),
            run_tzvpd_check=False,
        )
        ts_records["TS_R08_taut"] = rec_r08
        notes.append(
            f"TS_R08_taut IRC endpoints: RC_frags={rec_r08['reactant_fragments']}, "
            f"PC_frags={rec_r08['product_fragments']}, exact_monomer_match={rec_r08['irc_matches_target_monomers_exact']}."
        )
    else:
        ts_records["TS_R08_taut"] = {
            "id": "TS_R08_taut", "ts_verified": False, "irc_verified": False,
            "ts": _serialize_stationary(ts_r08, include_imag_mode=True),
        }
    _save_master(ts_records, monomers, w1_status, notes)

    # 4) OPTIONAL TASK 3: TS_R11_strecker_w1 (if >= 3.0 min remain)
    rem_w1 = deadline - time.time()
    _log(f"[Budget check for TS_R11_strecker_w1] remaining={rem_w1/60.0:.2f} min (need >= 3.00 min)")
    if rem_w1 >= MIN_REM_FOR_W1_S:
        w1_seed_raw = hf_seeds["TS_R11_strecker_w1"]
        w1_syms = w1_seed_raw["symbols"]
        w1_coords0 = np.asarray(w1_seed_raw["coords_A"], dtype=float)
        w1_pairs = [(0, 4), (0, 1), (1, 8), (8, 7), (7, 6), (6, 4), (4, 5)]
        _log(f"[TS_R11_strecker_w1] HF/3-21G PCM seed distances: {_key_distances(w1_syms, w1_coords0, w1_pairs)}")

        hf_w1 = _compute_hf_pcm_seed_hessian(w1_syms, w1_coords0, basis="3-21G", charge=0, spin=0, eps=EPS_298)
        hf_w1 = _polish_hf_pcm_saddle("TS_R11_strecker_w1", w1_syms, hf_w1, charge=0, spin=0, eps=EPS_298)
        ts_w1 = _optimize_ts_prfo(
            "TS_R11_strecker_w1", w1_syms, hf_w1["coords_ang"], hf_w1["hessian_ha_bohr2"],
            prev_mode_mw=hf_w1["imag_mode_mw"], charge=0, spin=0,
            max_steps=26, init_trust_A=0.06, tight_fmax_eV_A=0.008, accept_fmax_eV_A=0.020,
            hess_refresh_every=12, imag_freq_ceiling_cm1=-50.0,
            deadline_epoch=deadline - 70.0,
        )
        if ts_w1["ts_verified"]:
            rem_w1_irc = deadline - time.time()
            if rem_w1_irc >= 130.0:
                irc_w1 = _run_json_irc_bidirectional(
                    "TS_R11_strecker_w1", ts_w1, delta_A=0.08, irc_fmax_eV_A=0.015,
                    max_steps_s1=18, max_steps_s2=60, n_path_frames=15,
                )
                rec_w1 = _assemble_complete_ts_record(
                    "TS_R11_strecker_w1",
                    "CH2O + HCN + H2O -> HOCH2CN + H2O",
                    "constructive_CC_Strecker_race",
                    "6-membered cyclic proton-relay (+1 catalytic H2O)",
                    ts_w1, irc_w1,
                    r_mon_names=["CH2O", "HCN", "H2O"], p_mon_names=["HOCH2CN", "H2O"],
                    monomers=monomers, dist_pairs=w1_pairs,
                    n_solvent_partners=1, partner_conc_list=(0.1, 1.0, BULK_WATER_M),
                    run_tzvpd_check=False,
                )
                ts_records["TS_R11_strecker_w1"] = rec_w1
                w1_status = {"status": "COMPLETE_IRC_VERIFIED" if rec_w1["irc_verified"] else "COMPLETE_IRC_PARTIAL", "ts_verified": True, "irc_verified": rec_w1["irc_verified"]}
            else:
                sp_w1_78 = _compute_sp(w1_syms, ts_w1["coords_ang"], SP_BASIS, 0, 0, eps=EPS_298)
                sp_w1_60 = _compute_sp(w1_syms, ts_w1["coords_ang"], SP_BASIS, 0, 0, eps=EPS_353)
                e_sep_78 = sum(monomers[m]["sp_78"]["energy_ha"] for m in ("CH2O", "HCN", "H2O"))
                e_sep_60 = sum(monomers[m]["sp_60"]["energy_ha"] for m in ("CH2O", "HCN", "H2O"))
                dE_sep_78 = (sp_w1_78["energy_ha"] - e_sep_78) * hr.HA_TO_KCAL_MOL
                dE_sep_60 = (sp_w1_60["energy_ha"] - e_sep_60) * hr.HA_TO_KCAL_MOL
                ts_ser = _serialize_stationary(ts_w1, include_imag_mode=True)
                ts_ser["key_distances_A"] = _key_distances(w1_syms, ts_w1["coords_ang"], w1_pairs)
                ts_records["TS_R11_strecker_w1"] = {
                    "id": "TS_R11_strecker_w1",
                    "equation": "CH2O + HCN + H2O -> HOCH2CN + H2O",
                    "ts_verified": True,
                    "irc_verified": False,
                    "ts": ts_ser,
                    "sp_ts_tzvp_eps78p4": sp_w1_78,
                    "sp_ts_tzvp_eps60p9": sp_w1_60,
                    "dE_TS_minus_sep_tzvp_eps78p4_kcal_mol": round(dE_sep_78, 4),
                    "dE_TS_minus_sep_tzvp_eps60p9_kcal_mol": round(dE_sep_60, 4),
                    "note": "TS converged & N_imag=1 verified (pure JSON checkpoint with normalized imag_mode_cart); IRC deferred for budget.",
                }
                w1_status = {"status": "TS_ONLY_VERIFIED_IRC_DEFERRED", "ts_verified": True, "irc_verified": False, "dE_sep_78p4": round(dE_sep_78, 4)}
        else:
            ts_records["TS_R11_strecker_w1"] = {
                "id": "TS_R11_strecker_w1", "ts_verified": False, "irc_verified": False,
                "ts": _serialize_stationary(ts_w1, include_imag_mode=True),
            }
            w1_status = {"status": "TS_NOT_CONVERGED_CHECKPOINTED", "ts_verified": False, "max_f": round(ts_w1["max_force_eV_A"], 4)}
        _save_master(ts_records, monomers, w1_status, notes)
    else:
        w1_status = {"status": "DEFERRED_FOR_BUDGET", "remaining_min": round(rem_w1 / 60.0, 2)}
        _save_master(ts_records, monomers, w1_status, notes)

    _log(f"=== exp22 Rung 4 Sprint 1 [SME-3] DONE | elapsed={(time.time()-RUN_START)/60.0:.2f} min ===")


if __name__ == "__main__":
    main()
