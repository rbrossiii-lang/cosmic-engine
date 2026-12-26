#!/usr/bin/env python3
"""
Rung 4 (exp22_rung4_self_copying_loop_marathon) — Sprint #1 [SME-2] Water Kinetics Physicist

Tasks (strictly 1 CPU core, pure-JSON checkpoints, zero .pkl dependencies, zero lookup tables):
  1. Reproduce Rung 3 anchor TS8_CH2O_3H2O_w2 via src/quantum_core.py
     (t_half = 0.14565 s @ 298.15 K, dG_rxn = -3.5556 kcal/mol @ 353.15 K -> f_free = 0.6265%).
  2. Finish TS_R08_w1 (HCN + 2 H2O -> HN=CHOH + H2O, 9 atoms, q=0, spin=0):
     - Exact DF-B3LYP/def2-SVP IEF-PCM(eps=78.4, g2, l17) Hessian + quick P-RFO polish (<= 0.010 eV/A).
     - Full bidirectional mass-weighted steepest-descent IRC + BFGS endpoint polish + exact Hessians (N_imag=0).
     - Verify IRC closure <= 0.001 kcal/mol & molecular fragment identity (HCN·(H2O)2 <-> HN=CHOH·H2O).
     - Upgrade RC, TS, PC & matched monomers to DF-B3LYP/def2-TZVP IEF-PCM(g3, l17) at BOTH
       eps=78.4 (298.15 K) AND eps=60.9 (353.15 K dielectric sensitivity check).
     - Record def2-SVP -> def2-TZVP BSSE jump (+14.54 kcal/mol check), native pyscf_thermo cross-check,
       Eyring/qRRHO + Wigner/Eckart (quantum_core.choose_primary_tunneling), t_half (298.15 K & 353.15 K,
       55.5 M H2O), and H/D KIE (joint & single-H).
  3. Converge & (if time permits) IRC-verify TS_F1_enol_w1
     (HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O, 11 atoms, q=0, spin=0):
     - Programmatically pick best n_neg==1 min-maxF step from s3_prfo_TS_F1_enol_w1_steps.json (step 12).
     - Exact DF-B3LYP/def2-SVP IEF-PCM(eps=78.4, g2, l17) Hessian + Baker P-RFO polish (N_imag=1, nu* < -50 cm^-1).
     - Checkpoint verified TS (pure JSON w/ coords_ang, normalized imag_mode_cart, Hessian).
     - If >= 4 min remain, run bidirectional mass-weighted IRC + endpoint Hessians + def2-TZVP SPs
       (eps=78.4 & eps=60.9) + Eyring/Wigner/Eckart kinetics + H/D KIE; else checkpoint partial honestly.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import contextlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase.data import covalent_radii, atomic_numbers
from pyscf import lib

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.quantum_core as qc  # noqa: E402
import src.rung3_hill_referee as hr  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
S4_CKPT_DIR = CKPT_DIR / "s4_water_kinetics"
OUTPUT_JSON = RESULTS_DIR / "sprint4_ts_r08w1_and_f1.json"

S3_R08_JSON = RESULTS_DIR / "sprint3_ts_r08w1.json"
S3_F1_STEPS_JSON = CKPT_DIR / "s3_prfo_TS_F1_enol_w1_steps.json"
S1_GA_MON_JSON = CKPT_DIR / "monomer_glycolaldehyde.json"
RUNG3_S2_JSON = REPO_ROOT / "results" / "rung3_quantum_hill_referee" / "sprint2_water_bridges_and_ccsdt.json"

XC = qc.DEFAULT_XC
OPT_BASIS = qc.OPT_BASIS_NEUTRAL   # def2-SVP
SP_BASIS = qc.SP_BASIS_NEUTRAL     # def2-TZVP
AUXBASIS = qc.DF_AUXBASIS          # def2-universal-jkfit
SOLVENT_MODEL = qc.DEFAULT_SOLVENT_MODEL  # IEF-PCM
EPS_298 = qc.EPS_WATER_298K        # 78.4
EPS_353 = qc.water_dielectric_ref(353.15)  # 60.9
BULK_WATER_M = qc.BULK_WATER_M     # 55.5
OPT_GRID = 2
SP_GRID = 3
LEB_ORDER = 17
CONV_TOL_OPT = 1e-8
CONV_TOL_FINAL = 1e-9
IMAG_CEILING_CM1 = -50.0


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    S4_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(S4_CKPT_DIR / "s4_run.log", "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    tmp.replace(path)


def _rem_s(t0: float, budget_s: float) -> float:
    return budget_s - (time.time() - t0)


@contextlib.contextmanager
def qc_env():
    """Route all hr.build_pyscf_mf calls through src.quantum_core.build_df_solvent_mf."""
    prev = hr.build_pyscf_mf

    def _wrapper(*args, **kwargs):
        kwargs.setdefault("auxbasis", AUXBASIS)
        return qc.build_df_solvent_mf(*args, **kwargs)

    hr.build_pyscf_mf = _wrapper
    try:
        yield
    finally:
        hr.build_pyscf_mf = prev


def _sym_hess_2d(hess: np.ndarray, n_atoms: int) -> np.ndarray:
    h2 = qc.hess_4d_to_2d(hess) if np.asarray(hess).ndim == 4 else np.asarray(hess, dtype=float).copy()
    if h2.shape != (3 * n_atoms, 3 * n_atoms):
        raise ValueError(f"Expected ({3*n_atoms}, {3*n_atoms}) Hessian, got {h2.shape}")
    return 0.5 * (h2 + h2.T)


def _forces_metrics(grad_ha_bohr: np.ndarray) -> Tuple[float, float]:
    f_ev = -np.asarray(grad_ha_bohr, dtype=float) * hr.HA_PER_BOHR_TO_EV_PER_ANG
    norms = np.linalg.norm(f_ev, axis=1)
    return float(np.max(norms)), float(np.sqrt(np.mean(np.sum(f_ev ** 2, axis=1))))


def _norm_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=float).reshape(-1)
    n = float(np.linalg.norm(arr))
    if n < 1e-14:
        raise ValueError("Cannot normalize near-zero mode vector")
    return arr / n


def _check_min_dist(symbols: Sequence[str], coords_ang: np.ndarray, label: str = "") -> None:
    c = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(c[i] - c[j]))
            if d < 0.45:
                raise ValueError(f"Atom clash {symbols[i]}{i}-{symbols[j]}{j}={d:.3f} A at {label}")


def _pair_distances(coords_ang: np.ndarray, pairs: Sequence[Tuple[str, int, int]]) -> Dict[str, float]:
    c = np.asarray(coords_ang, dtype=float)
    return {lbl: round(float(np.linalg.norm(c[i] - c[j])), 4) for lbl, i, j in pairs}


def _molecular_fragments(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.28) -> List[Dict[str, Any]]:
    """Connected components from covalent radii -> exact molecular fragment formulas & atom indices."""
    c = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    adj: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        ri = float(covalent_radii[atomic_numbers[symbols[i]]])
        for j in range(i + 1, n):
            rj = float(covalent_radii[atomic_numbers[symbols[j]]])
            if float(np.linalg.norm(c[i] - c[j])) <= scale * (ri + rj):
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
    frags = []
    for i in range(n):
        if seen[i]:
            continue
        stack = [i]
        comp = []
        seen[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        comp.sort()
        counts = Counter(symbols[k] for k in comp)
        order = ["C", "H"] + sorted(k for k in counts if k not in ("C", "H"))
        formula = "".join(f"{el}{counts[el] if counts[el] > 1 else ''}" for el in order if counts.get(el, 0) > 0)
        frags.append({"formula": formula, "indices": comp, "n_atoms": len(comp), "atom_counts": dict(sorted(counts.items()))})
    frags.sort(key=lambda d: (-d["n_atoms"], d["formula"]))
    return frags


def _build_xyz(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    lines = [str(len(symbols)), comment]
    for s, (x, y, z) in zip(symbols, coords_ang):
        lines.append(f"{s:<2s} {x:13.6f} {y:13.6f} {z:13.6f}")
    return "\n".join(lines)


def _compute_sp(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = SP_BASIS,
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
    grid_level: int = SP_GRID,
) -> Dict[str, Any]:
    t0 = time.time()
    c = np.asarray(coords_ang, dtype=float)
    c = c - qc.center_of_mass_ang(symbols, c)
    mf = qc.build_df_solvent_mf(
        symbols, c, xc=XC, basis=basis, charge=charge, spin=spin,
        solvent_model=SOLVENT_MODEL, eps=eps, conv_tol=CONV_TOL_FINAL,
        grid_level=grid_level, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS,
    )
    if not mf.converged:
        raise RuntimeError(f"SP SCF failed: {basis} eps={eps}")
    dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, c)
    return {
        "energy_ha": float(mf.e_tot),
        "basis": basis,
        "xc": XC,
        "df_auxbasis": AUXBASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(eps),
        "grid_level": int(grid_level),
        "lebedev_order": int(LEB_ORDER),
        "symmetry": False,
        "dipole_com_debye": round(dip_mag, 4),
        "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass",
        "wall_s": round(time.time() - t0, 2),
    }


def _native_thermo_check(
    stat: Dict[str, Any],
    T_K: float = 298.15,
    P_atm: float = 1.0,
    rot_sym: int = 1,
) -> Dict[str, Any]:
    symbols = stat["symbols"]
    coords = np.asarray(stat["coords_ang"], dtype=float)
    hess = np.asarray(stat["hessian_ha_bohr2"], dtype=float)
    nat = qc.native_pyscf_thermo_summary(
        symbols, coords, float(stat["energy_ha"]), hess,
        basis=stat["basis"], charge=int(stat["charge"]), spin=int(stat["spin"]),
        T_K=T_K, P_atm=P_atm,
    )
    ha = hr.harmonic_analysis(symbols, coords, hess)
    th_hr = hr.compute_rrho_thermo(
        float(stat["energy_ha"]), symbols, coords, ha["freqs_cm1"],
        ha["inertia_amu_ang2"], ha["is_linear"], T_K=T_K, P_atm=P_atm,
        rot_sym=rot_sym, spin=int(stat["spin"]),
    )
    # Match native pyscf symmetry number if PySCF always uses sym_number=1 when symmetry=False
    th_hr_s1 = hr.compute_rrho_thermo(
        float(stat["energy_ha"]), symbols, coords, ha["freqs_cm1"],
        ha["inertia_amu_ang2"], ha["is_linear"], T_K=T_K, P_atm=P_atm,
        rot_sym=nat["sym_number"], spin=int(stat["spin"]),
    )
    diff_kcal = (th_hr_s1["G_1atm_rrho_ha"] - nat["G_tot_ha"]) * hr.HA_TO_KCAL_MOL
    return {
        "T_K": float(T_K),
        "rot_sym_physical": int(rot_sym),
        "native_sym_number": int(nat["sym_number"]),
        "n_positive_modes": int(nat["n_positive_modes"]),
        "n_imag_or_nonpos_filtered": int(nat["n_imag_or_nonpos_filtered"]),
        "G_native_pyscf_1atm_ha": round(nat["G_tot_ha"], 8),
        "G_custom_hr_1atm_same_sym_ha": round(th_hr_s1["G_1atm_rrho_ha"], 8),
        "G_custom_hr_1atm_phys_sym_ha": round(th_hr["G_1atm_rrho_ha"], 8),
        "diff_hr_minus_native_kcal_mol": round(diff_kcal, 5),
        "within_0p05_kcal_mol": bool(abs(diff_kcal) <= 0.05),
    }


def _serialize_stationary(stat: Dict[str, Any], include_hess: bool = False) -> Dict[str, Any]:
    out = {
        "label": stat["label"],
        "symbols": list(stat["symbols"]),
        "charge": int(stat["charge"]),
        "spin": int(stat["spin"]),
        "coords_ang": [[round(float(x), 7) for x in r] for r in stat["coords_ang"]],
        "energy_ha": float(stat["energy_ha"]),
        "xc": stat["xc"],
        "basis": stat["basis"],
        "df_auxbasis": AUXBASIS,
        "solvent_model": stat["solvent_model"],
        "eps": float(stat["eps"]),
        "grid_level": int(stat["grid_level"]),
        "lebedev_order": int(stat["lebedev_order"]),
        "symmetry": False,
        "converged": bool(stat["converged"]),
        "n_steps": int(stat.get("n_steps", 0)),
        "max_force_eV_A": round(float(stat["max_force_eV_A"]), 6),
        "rms_force_eV_A": round(float(stat["rms_force_eV_A"]), 6),
        "dipole_com_debye": round(float(stat["dipole_com_debye"]), 4),
        "dipole_com_vec_debye": stat.get("dipole_com_vec_debye"),
        "dipole_origin": "center_of_mass",
        "n_imag": int(stat["n_imag"]),
        "imag_freq_cm1": round(float(stat.get("imag_freq_cm1", stat["freqs_cm1"][0])), 3),
        "min_real_freq_cm1": round(float(next((f for f in stat["freqs_cm1"] if f > 0), 0.0)), 2),
        "freqs_cm1": [round(float(f), 2) for f in stat["freqs_cm1"]],
        "is_linear": bool(stat["is_linear"]),
        "inertia_amu_ang2": [round(float(x), 5) for x in stat["inertia_amu_ang2"]],
        "wall_s": round(float(stat.get("wall_s", 0.0)), 2),
    }
    if "imag_mode_cart" in stat and stat["imag_mode_cart"] is not None:
        v_cart = _norm_vec(stat["imag_mode_cart"])
        out["imag_mode_cart"] = [[round(float(x), 7) for x in r] for r in v_cart.reshape(len(stat["symbols"]), 3)]
        out["imag_mode_cart_norm"] = round(float(np.linalg.norm(v_cart)), 8)
    if "imag_mode_mw" in stat and stat["imag_mode_mw"] is not None:
        v_mw = _norm_vec(stat["imag_mode_mw"])
        out["imag_mode_mw"] = [[round(float(x), 7) for x in r] for r in v_mw.reshape(len(stat["symbols"]), 3)]
        out["imag_mode_mw_norm"] = round(float(np.linalg.norm(v_mw)), 8)
    if "h_imag_participation" in stat and stat["h_imag_participation"] is not None:
        out["h_imag_participation"] = {str(k): round(float(v), 5) for k, v in stat["h_imag_participation"].items()}
    if include_hess and "hessian_ha_bohr2" in stat and stat["hessian_ha_bohr2"] is not None:
        h = np.asarray(stat["hessian_ha_bohr2"], dtype=float)
        out["hessian_ha_bohr2"] = [[round(float(x), 10) for x in row] for row in h]
    return out


def _deserialize_stationary(d: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(d)
    out["coords_ang"] = np.asarray(d["coords_ang"], dtype=float)
    if "hessian_ha_bohr2" in d and d["hessian_ha_bohr2"] is not None:
        out["hessian_ha_bohr2"] = np.asarray(d["hessian_ha_bohr2"], dtype=float)
    if "imag_mode_cart" in d and d["imag_mode_cart"] is not None:
        out["imag_mode_cart"] = np.asarray(d["imag_mode_cart"], dtype=float).reshape(-1)
    if "imag_mode_mw" in d and d["imag_mode_mw"] is not None:
        out["imag_mode_mw"] = np.asarray(d["imag_mode_mw"], dtype=float).reshape(-1)
    if "h_imag_participation" in d and d["h_imag_participation"] is not None:
        out["h_imag_participation"] = {int(k): float(v) for k, v in d["h_imag_participation"].items()}
    return out


def _package_exact_stat(
    label: str,
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    e_ha: float,
    grad: np.ndarray,
    hess: np.ndarray,
    mf: Any,
    charge: int,
    spin: int,
    n_steps: int,
    converged: bool,
    wall_s: float,
) -> Dict[str, Any]:
    c = np.asarray(coords_ang, dtype=float)
    c = c - qc.center_of_mass_ang(symbols, c)
    H_2d = _sym_hess_2d(hess, len(symbols))
    masses = qc.get_atomic_masses_amu(symbols)
    ha = hr.harmonic_analysis(symbols, c, H_2d, masses_amu=masses)
    max_f, rms_f = _forces_metrics(grad)
    dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, c)
    imag_freq = float(ha["freqs_cm1"][0])
    v_mw = _norm_vec(ha["modes_mw"][:, 0])
    v_cart = _norm_vec(ha["modes_cart"][:, 0])
    atom_c = np.sum(v_mw.reshape(len(symbols), 3) ** 2, axis=1)
    h_part = {int(i): float(atom_c[i]) for i, s in enumerate(symbols) if s == "H"}
    return {
        "label": label,
        "symbols": list(symbols),
        "coords_ang": c,
        "energy_ha": float(e_ha),
        "charge": int(charge),
        "spin": int(spin),
        "xc": XC,
        "basis": OPT_BASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(OPT_GRID),
        "lebedev_order": int(LEB_ORDER),
        "converged": bool(converged),
        "n_steps": int(n_steps),
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_com_debye": dip_mag,
        "dipole_com_vec_debye": dip_vec,
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": [float(f) for f in ha["freqs_cm1"]],
        "imag_freq_cm1": imag_freq,
        "n_imag": int(ha["n_imag"]),
        "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "imag_mode_mw": v_mw,
        "imag_mode_cart": v_cart,
        "h_imag_participation": h_part,
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": [float(x) for x in ha["inertia_amu_ang2"]],
        "wall_s": round(wall_s, 2),
    }


# ---------------------------------------------------------------------------
# Task 1: Reproduce Rung 3 TS8_CH2O_3H2O_w2 Anchor via src/quantum_core.py
# ---------------------------------------------------------------------------
def reproduce_rung3_ts8_anchor() -> Dict[str, Any]:
    with open(RUNG3_S2_JSON, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    ts8 = d["transition_states"]["TS8_CH2O_3H2O_w2"]["iefpcm_water"]
    tz = ts8["tzvp_single_point"]
    k298 = tz["kinetics"]["by_temperature"]["298.15K"]
    k353 = tz["kinetics"]["by_temperature"]["353.15K"]
    nu_imag = float(ts8["ts"]["imag_freq_cm1"])

    T1 = 298.15
    dG_dag_298 = float(k298["dG_dag_fwd_rrho_kcal_mol"])
    V1 = float(k298["dE_ZPE_fwd_kcal_mol"])
    V2 = float(k298["dE_ZPE_rev_kcal_mol"])
    pref_298 = (hr.KB_J_K * T1) / hr.H_J_S
    k_tst_298 = pref_298 * math.exp(-dG_dag_298 / (hr.R_KCAL_MOL_K * T1))
    kw_298 = hr.compute_wigner_kappa(nu_imag, T_K=T1)
    ke_298 = hr.compute_eckart_kappa(V1, V2, nu_imag, T_K=T1)
    prim_name, prim_k, brk, _ = qc.choose_primary_tunneling(nu_imag, kw_298, ke_298)
    k_prim_298 = prim_k * k_tst_298
    t_half_298 = math.log(2.0) / k_prim_298
    ref_t_half_298 = float(k298["half_life_eckart_s"])
    log10_err = abs(math.log10(t_half_298 / ref_t_half_298))

    T2 = 353.15
    dG_rxn_353 = float(k353["dG_rxn_rrho_kcal_mol"])
    K_hyd_353 = math.exp(-dG_rxn_353 / (hr.R_KCAL_MOL_K * T2))
    f_free_353 = 1.0 / (1.0 + K_hyd_353)
    dG_rxn_298 = float(k298["dG_rxn_rrho_kcal_mol"])
    f_free_298 = 1.0 / (1.0 + math.exp(-dG_rxn_298 / (hr.R_KCAL_MOL_K * T1)))

    res = {
        "anchor_id": "TS8_CH2O_3H2O_w2",
        "equation": ts8["equation"],
        "source": "results/rung3_quantum_hill_referee/sprint2_water_bridges_and_ccsdt.json (TZVP//SVP IEF-PCM)",
        "nu_imag_cm1": nu_imag,
        "298.15K": {
            "pKw": qc.water_pkw(T1),
            "eps_water_ref": qc.water_dielectric_ref(T1),
            "dG_dag_fwd_rrho_kcal_mol": dG_dag_298,
            "dG_rxn_rrho_kcal_mol": dG_rxn_298,
            "f_free_pct": round(100.0 * f_free_298, 4),
            "kappa_wigner": round(kw_298, 4),
            "kappa_eckart": round(ke_298, 4),
            "primary_tunneling": prim_name,
            "eckart_breakdown": bool(brk),
            "k_TST_s_inv": k_tst_298,
            "k_primary_s_inv": k_prim_298,
            "t_half_recomp_s": round(t_half_298, 8),
            "t_half_ref_s": round(ref_t_half_298, 8),
            "abs_log10_err_dex": float(f"{log10_err:.3e}"),
            "within_0p05_dex": bool(log10_err <= 0.05),
        },
        "353.15K": {
            "pKw": qc.water_pkw(T2),
            "eps_water_ref": qc.water_dielectric_ref(T2),
            "dG_rxn_rrho_kcal_mol": dG_rxn_353,
            "K_hyd_unimol": round(K_hyd_353, 4),
            "f_free_pct": round(100.0 * f_free_353, 4),
            "matches_0p6265_pct": bool(abs(100.0 * f_free_353 - 0.6265) <= 0.01),
            "dG_dag_fwd_rrho_kcal_mol": float(k353["dG_dag_fwd_rrho_kcal_mol"]),
            "t_half_eckart_s": float(k353["half_life_eckart_s"]),
        },
    }
    _log(
        f"[ANCHOR TS8] 298.15K t1/2={t_half_298:.5f}s (ref={ref_t_half_298:.5f}s, err={log10_err:.2e} dex) | "
        f"353.15K dG_rxn={dG_rxn_353:.4f} kcal/mol -> f_free={100*f_free_353:.4f}%"
    )
    return res


# ---------------------------------------------------------------------------
# Pure-JSON Exact Hessian + Baker P-RFO TS Polish
# ---------------------------------------------------------------------------
def polish_ts_from_exact_hess(
    rid: str,
    symbols: Sequence[str],
    init_coords: np.ndarray,
    charge: int,
    spin: int,
    key_pairs: Sequence[Tuple[str, int, int]],
    t0: float,
    budget_s: float,
    tight_fmax: float = 0.008,
    accept_fmax: float = 0.020,
    max_prfo_steps: int = 12,
    max_step_A: float = 0.045,
    ckpt_path: Optional[Path] = None,
    polish_only: bool = False,
    verify_from_polished: bool = False,
) -> Dict[str, Any]:
    """Start from near-TS coords, run exact DF-B3LYP/def2-SVP IEF-PCM Hessian, polish via Baker P-RFO, re-verify exact Hessian."""
    if ckpt_path and ckpt_path.exists():
        data = json.load(open(ckpt_path, "r", encoding="utf-8"))
        if data.get("ts_verified") and data.get("hessian_ha_bohr2") is not None:
            _log(f"[{rid}] loaded pure-JSON verified TS ckpt (nu*={data['imag_freq_cm1']:.2f} cm^-1, maxF={data['max_force_eV_A']:.4f})")
            return _deserialize_stationary(data)

    t_phase = time.time()
    masses = qc.get_atomic_masses_amu(symbols)
    cur = np.asarray(init_coords, dtype=float).copy()
    cur = cur - qc.center_of_mass_ang(symbols, cur)

    init_hess_ckpt = ckpt_path.with_name(ckpt_path.stem + "_init_hess.json") if ckpt_path else None
    if init_hess_ckpt and init_hess_ckpt.exists():
        id_d = json.load(open(init_hess_ckpt, "r", encoding="utf-8"))
        cur = np.asarray(id_d["coords_ang"], dtype=float)
        e_ha = float(id_d["energy_ha"])
        grad = np.asarray(id_d["grad_ha_bohr"], dtype=float)
        H_2d = np.asarray(id_d["hessian_ha_bohr2"], dtype=float)
        ha = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
        mf = qc.build_df_solvent_mf(
            symbols, cur, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS,
        )
        t_hess = float(id_d.get("hess_wall_s", 260.0))
        _log(f"[{rid}] loaded pure-JSON init_hess ckpt (N_imag={ha['n_imag']}, nu0={ha['freqs_cm1'][0]:.1f} cm^-1, maxF={_forces_metrics(grad)[0]:.4f})")
    else:
        _log(f"[{rid}] computing initial exact DF-{XC}/{OPT_BASIS} IEF-PCM(eps={EPS_298}, g={OPT_GRID}, l={LEB_ORDER}) Hessian...")
        with qc_env():
            th = time.time()
            e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                symbols, cur, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
            )
            t_hess = time.time() - th
        H_2d = _sym_hess_2d(hess, len(symbols))
        ha = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
        if init_hess_ckpt:
            _save_json(init_hess_ckpt, {
                "rid": rid,
                "coords_ang": [[round(float(x), 7) for x in r] for r in cur],
                "energy_ha": float(e_ha),
                "grad_ha_bohr": [[round(float(x), 10) for x in r] for r in grad],
                "hessian_ha_bohr2": [[round(float(x), 10) for x in row] for row in H_2d],
                "n_imag": int(ha["n_imag"]),
                "freqs_cm1": [round(float(f), 2) for f in ha["freqs_cm1"]],
                "hess_wall_s": round(t_hess, 1),
            })
    dm0 = mf.make_rdm1()
    max_f, rms_f = _forces_metrics(grad)
    prev_mode = _norm_vec(ha["modes_mw"][:, 0])
    hess_exact = True
    n_exact = 1
    trust_A = float(max_step_A)
    history = [{
        "step": 0,
        "energy_ha": round(float(e_ha), 8),
        "max_force_eV_A": round(max_f, 5),
        "rms_force_eV_A": round(rms_f, 5),
        "exact_hess": True,
        "n_imag": int(ha["n_imag"]),
        "nu0_cm1": round(float(ha["freqs_cm1"][0]), 2),
        "key_distances_A": _pair_distances(cur, key_pairs),
        "hess_wall_s": round(t_hess, 1),
    }]
    _log(
        f"[{rid} init exact Hess] dt={t_hess:.1f}s E={e_ha:.7f} maxF={max_f:.4f} rmsF={rms_f:.4f} "
        f"N_imag={ha['n_imag']} freqs[:3]={[round(float(x),1) for x in ha['freqs_cm1'][:3]]} d={_pair_distances(cur, key_pairs)}"
    )

    # Check if already tightly converged
    need_polish = not (max_f <= tight_fmax and ha["n_imag"] == 1 and float(ha["freqs_cm1"][0]) <= IMAG_CEILING_CM1)
    # If already within accept_fmax with N_imag==1, only do up to 4 quick polish steps if budget comfortably allows
    step_limit = max_prfo_steps if max_f > accept_fmax else min(4, max_prfo_steps)
    ref_hess_s = max(t_hess, 25.0)
    steps_done = 0

    polished_ckpt = ckpt_path.with_name(ckpt_path.stem + "_polished.json") if ckpt_path else None
    if verify_from_polished and polished_ckpt and polished_ckpt.exists():
        pd = json.load(open(polished_ckpt, "r", encoding="utf-8"))
        cur = np.asarray(pd["coords_ang"], dtype=float)
        need_polish = False
        hess_exact = False
        _log(f"[{rid}] loaded polished coords (maxF={pd['max_force_eV_A']:.4f} eV/A) for exact final Hessian verification")

    if need_polish:
        # Track best n_neg==1 low-force geometry visited during P-RFO
        best_cand = (max_f, cur.copy(), e_ha, grad.copy(), H_2d.copy(), mf, dm0, hess_exact, ha)
        with qc_env():
            for step in range(1, step_limit + 1):
                if (not polish_only) and _rem_s(t0, budget_s) < ref_hess_s + 55.0:
                    _log(f"[{rid}] stopping P-RFO at step {step-1} to reserve {_rem_s(t0, budget_s):.0f}s for final exact Hessian.")
                    break
                if polish_only and _rem_s(t0, budget_s) < 40.0:
                    _log(f"[{rid}] stopping polish-only P-RFO at step {step-1} (rem={_rem_s(t0, budget_s):.0f}s).")
                    break
                dx_ang, chosen_mode, _idx, overlap, n_neg = hr.prfo_step(
                    symbols, cur, grad, H_2d, masses, prev_mode_mw=prev_mode, max_step_A=trust_A
                )
                disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
                if disp < 1e-6:
                    break
                cand = cur + dx_ang
                cand = cand - qc.center_of_mass_ang(symbols, cand)
                try:
                    _check_min_dist(symbols, cand, f"{rid}_prfo_{step}")
                    e_new, g_new, mf_new = hr.compute_energy_grad(
                        symbols, cand, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                        solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                        grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0 if disp < 0.2 else None,
                    )
                except (RuntimeError, ValueError) as exc:
                    _log(f"  [{rid} prfo#{step}] step failed ({exc}); halving trust_A")
                    trust_A = max(0.010, trust_A * 0.5)
                    continue
                new_max_f, new_rms_f = _forces_metrics(g_new)
                if (abs(e_new - e_ha) > 0.04 or new_max_f > max(max_f * 2.5, 0.4)) and trust_A > 0.015:
                    _log(f"  [{rid} prfo#{step}] guard reject dE={e_new-e_ha:+.5f} maxF={new_max_f:.4f}; halving trust_A")
                    trust_A = max(0.010, trust_A * 0.5)
                    continue

                dx_bohr = (cand - cur).reshape(-1) * hr.ANG_TO_BOHR
                dg = (g_new - grad).reshape(-1)
                H_new = hr.bofill_hessian_update(H_2d, dx_bohr, dg)
                H_new = 0.5 * (H_new + H_new.T)
                cur, e_ha, grad, H_2d, mf = cand, e_new, g_new, H_new, mf_new
                dm0 = mf.make_rdm1()
                prev_mode = _norm_vec(chosen_mode)
                hess_exact = False
                steps_done = step
                max_f, rms_f = new_max_f, new_rms_f
                history.append({
                    "step": step,
                    "energy_ha": round(float(e_ha), 8),
                    "max_force_eV_A": round(max_f, 5),
                    "rms_force_eV_A": round(rms_f, 5),
                    "exact_hess": False,
                    "n_neg_bofill": int(n_neg),
                    "overlap": round(float(overlap), 4),
                    "trust_A": round(trust_A, 4),
                    "key_distances_A": _pair_distances(cur, key_pairs),
                })
                _log(
                    f"  [{rid} prfo#{step}] E={e_ha:.7f} maxF={max_f:.4f} rmsF={rms_f:.4f} "
                    f"ov={overlap:.3f} neg={n_neg} tr={trust_A:.3f} d={_pair_distances(cur, key_pairs)}"
                )
                if n_neg == 1 and max_f < best_cand[0]:
                    best_cand = (max_f, cur.copy(), e_ha, grad.copy(), H_2d.copy(), mf, dm0, False, None)
                if max_f <= tight_fmax and rms_f <= tight_fmax * 0.6:
                    break
                if max_f < history[-2]["max_force_eV_A"]:
                    trust_A = min(max_step_A, trust_A * 1.15)
                else:
                    trust_A = max(0.012, trust_A * 0.65)

        # If final step drifted worse than initial/best n_neg==1 point, restore best!
        if max_f > best_cand[0] * 1.05:
            _log(f"[{rid}] restoring best visited n_neg==1 point (maxF={best_cand[0]:.4f} vs {max_f:.4f})")
            _, cur, e_ha, grad, H_2d, mf, dm0, hess_exact, ha_maybe = best_cand
            max_f, rms_f = _forces_metrics(grad)
            if ha_maybe is not None:
                ha = ha_maybe

        if polished_ckpt:
            _save_json(polished_ckpt, {
                "rid": rid,
                "coords_ang": [[round(float(x), 7) for x in r] for r in cur],
                "energy_ha": float(e_ha),
                "max_force_eV_A": round(max_f, 5),
                "rms_force_eV_A": round(rms_f, 5),
                "steps_done": steps_done,
                "history": history,
            })

    if polish_only:
        stat = _package_exact_stat(
            f"s4_{rid}_polished_unverified", symbols, cur, e_ha, grad, H_2d, mf, charge, spin,
            n_steps=steps_done, converged=(max_f <= accept_fmax), wall_s=time.time() - t_phase,
        )
        stat["ts_verified"] = False
        stat["convergence_tier"] = "polished_exact_hess_pending"
        stat["prfo_history"] = history
        _log(f"[{rid}] POLISH-ONLY DONE steps={steps_done} maxF={max_f:.4f} rmsF={rms_f:.4f} E={e_ha:.7f}")
        return stat

    if not hess_exact:
        _log(f"[{rid}] computing final exact DF-{XC}/{OPT_BASIS} IEF-PCM Hessian (maxF={max_f:.4f} eV/A)...")
        with qc_env():
            th = time.time()
            e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                symbols, cur, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0 if not verify_from_polished else None,
            )
            t_h2 = time.time() - th
        H_2d = _sym_hess_2d(hess, len(symbols))
        n_exact += 1
        _log(f"[{rid} final exact Hess] dt={t_h2:.1f}s")

    stat = _package_exact_stat(
        f"s4_{rid}", symbols, cur, e_ha, grad, H_2d, mf, charge, spin,
        n_steps=steps_done, converged=(max_f <= accept_fmax), wall_s=time.time() - t_phase,
    )
    max_f, rms_f = stat["max_force_eV_A"], stat["rms_force_eV_A"]
    stat["converged"] = bool(max_f <= accept_fmax)
    stat["ts_verified"] = bool(stat["n_imag"] == 1 and stat["imag_freq_cm1"] <= IMAG_CEILING_CM1 and max_f <= accept_fmax)
    stat["n_exact_hessians"] = n_exact
    stat["key_distances_A"] = _pair_distances(stat["coords_ang"], key_pairs)
    stat["prfo_history"] = history
    stat["convergence_tier"] = (
        "tight_0p008" if max_f <= 0.008 else ("tight_0p010" if max_f <= 0.010 else ("accepted_0p020" if max_f <= 0.020 else "unconverged"))
    )

    if ckpt_path:
        _save_json(ckpt_path, {**_serialize_stationary(stat, include_hess=True),
                               "ts_verified": stat["ts_verified"],
                               "convergence_tier": stat["convergence_tier"],
                               "key_distances_A": stat["key_distances_A"],
                               "n_exact_hessians": n_exact,
                               "prfo_history": history})

    _log(
        f"[{rid}] TS DONE verified={stat['ts_verified']} tier={stat['convergence_tier']} "
        f"N_imag={stat['n_imag']} nu*={stat['imag_freq_cm1']:.2f} cm^-1 maxF={max_f:.4f} eV/A "
        f"dip_COM={stat['dipole_com_debye']:.3f}D wall={stat['wall_s']:.1f}s"
    )
    return stat


# ---------------------------------------------------------------------------
# Bidirectional Mass-Weighted Steepest-Descent IRC + BFGS Endpoint + Exact Hessian
# ---------------------------------------------------------------------------
def run_mw_irc_branch(
    rid: str,
    sign_label: str,
    sign: float,
    ts_stat: Dict[str, Any],
    key_pairs: Sequence[Tuple[str, int, int]],
    t0: float,
    budget_s: float,
    delta_A: float = 0.08,
    n_mw_sd_max: int = 12,
    ds_mw_init: float = 0.22,
    bfgs_fmax: float = 0.008,
    bfgs_max_steps: int = 35,
    est_hess_s: float = 55.0,
) -> Dict[str, Any]:
    """
    Genuine mass-weighted steepest-descent (MW-SD) ridge descent followed by trust-capped BFGS
    endpoint optimization and exact analytical Hessian verification (N_imag == 0).
    Checkpointed strictly to pure JSON.
    """
    ckpt_json = S4_CKPT_DIR / f"s4_{rid}_irc_{sign_label}.json"
    resumed_data: Optional[Dict[str, Any]] = None
    if ckpt_json.exists():
        data = json.load(open(ckpt_json, "r", encoding="utf-8"))
        if data.get("hess_verified") and data.get("endpoint") is not None:
            _log(f"[{rid} IRC {sign_label}] loaded pure-JSON verified branch N_imag={data['endpoint']['n_imag']}")
            data["endpoint"] = _deserialize_stationary(data["endpoint"])
            return data
        resumed_data = data

    t_b = time.time()
    symbols = ts_stat["symbols"]
    charge = int(ts_stat["charge"])
    spin = int(ts_stat["spin"])
    masses = qc.get_atomic_masses_amu(symbols)
    sqrt_m_flat = np.repeat(np.sqrt(masses), 3)
    inv_sqrt_m_flat = 1.0 / sqrt_m_flat

    ts_coords = np.asarray(ts_stat["coords_ang"], dtype=float)
    skip_stage1 = False
    skip_stage2 = False
    mw_steps = 0
    bfgs_steps = 0
    cutoff_reason: Optional[str] = None
    converged = False

    if resumed_data is not None and resumed_data.get("last_coords_ang") is not None:
        cur = np.asarray(resumed_data["last_coords_ang"], dtype=float)
        frames = list(resumed_data.get("frames", []))
        mw_steps = int(resumed_data.get("mw_sd_steps", 0))
        bfgs_steps = int(resumed_data.get("bfgs_steps", 0))
        converged = bool(resumed_data.get("converged", False))
        skip_stage1 = bool(converged or mw_steps >= 4 or bfgs_steps > 0)
        skip_stage2 = bool(converged)
        with qc_env():
            e_ha, grad, mf = hr.compute_energy_grad(
                symbols, cur, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
            )
        dm0 = mf.make_rdm1()
        max_f, rms_f = _forces_metrics(grad)
        _log(
            f"[{rid} IRC {sign_label}] RESUMED pure-JSON (mw={mw_steps}, bfgs={bfgs_steps}, conv={converged}) "
            f"E={e_ha:.7f} maxF={max_f:.4f}"
        )
    else:
        # Kick strictly along normalized mass-weighted imaginary mode converted to Cartesian
        v_mw = _norm_vec(ts_stat["imag_mode_mw"])
        v_cart_mw = (inv_sqrt_m_flat * v_mw).reshape(len(symbols), 3)
        max_atom_disp = float(np.max(np.linalg.norm(v_cart_mw, axis=1)))
        kick_cart = v_cart_mw * (sign * delta_A / max(max_atom_disp, 1e-12))

        cur = ts_coords + kick_cart
        cur = cur - qc.center_of_mass_ang(symbols, cur)

        with qc_env():
            e_ha, grad, mf = hr.compute_energy_grad(
                symbols, cur, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_OPT,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
            )
        dm0 = mf.make_rdm1()
        max_f, rms_f = _forces_metrics(grad)
        frames = [{
            "stage": "kick",
            "step": 0,
            "energy_ha": float(e_ha),
            "rel_TS_kcal_mol": round((e_ha - ts_stat["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
            "max_force_eV_A": round(max_f, 5),
            "coords_ang": [[round(float(x), 6) for x in r] for r in cur],
        }]
        _log(
            f"[{rid} IRC {sign_label}] kick±{delta_A:.2f}A E={e_ha:.7f} "
            f"({(e_ha-ts_stat['energy_ha'])*hr.HA_TO_KCAL_MOL:+.2f} kcal vs TS) maxF={max_f:.4f} d={_pair_distances(cur, key_pairs)}"
        )

    def _save_partial() -> Dict[str, Any]:
        po = {
            "rid": rid,
            "sign": sign_label,
            "converged": converged,
            "hess_verified": False,
            "mw_sd_steps": mw_steps,
            "bfgs_steps": bfgs_steps,
            "last_energy_ha": float(e_ha),
            "last_max_force_eV_A": round(max_f, 5),
            "last_coords_ang": [[round(float(x), 7) for x in r] for r in cur],
            "cutoff_reason": cutoff_reason,
            "frames": frames,
            "endpoint": None,
            "wall_s": round(time.time() - t_b, 2),
        }
        _save_json(ckpt_json, po)
        return po

    # Stage 1: Mass-weighted steepest descent (MW-SD) along the valley floor
    if not skip_stage1:
        ds_mw = float(ds_mw_init)
        prev_dir_mw: Optional[np.ndarray] = None
        with qc_env():
            for k in range(1, n_mw_sd_max + 1):
                if _rem_s(t0, budget_s) < 35.0:
                    cutoff_reason = f"Budget low during MW-SD step {k}"
                    break
                g_mw = grad.reshape(-1) * inv_sqrt_m_flat  # Ha / (bohr * amu^1/2)
                g_norm = float(np.linalg.norm(g_mw))
                if g_norm < 1e-6 or max_f <= 0.12:
                    break
                dir_mw = -g_mw / g_norm
                if prev_dir_mw is not None:
                    cos_th = float(np.dot(dir_mw, prev_dir_mw))
                    if cos_th > 0.75:
                        ds_mw = min(0.38, ds_mw * 1.15)
                    elif cos_th < 0.25:
                        ds_mw = max(0.08, ds_mw * 0.65)
                else:
                    cos_th = 1.0

                accepted = False
                trial_ds = ds_mw
                for _ in range(4):
                    dr_mw = dir_mw * trial_ds  # amu^1/2 * bohr
                    dr_cart_ang = (dr_mw * inv_sqrt_m_flat / hr.ANG_TO_BOHR).reshape(len(symbols), 3)
                    max_a = float(np.max(np.linalg.norm(dr_cart_ang, axis=1)))
                    if max_a > 0.09:
                        dr_cart_ang *= (0.09 / max_a)
                    cand = cur + dr_cart_ang
                    cand = cand - qc.center_of_mass_ang(symbols, cand)
                    try:
                        _check_min_dist(symbols, cand, f"{rid}_{sign_label}_mwsd_{k}")
                        e_new, g_new, mf_new = hr.compute_energy_grad(
                            symbols, cand, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_OPT,
                            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
                        )
                    except (RuntimeError, ValueError):
                        trial_ds *= 0.5
                        continue
                    if e_new <= e_ha + 5e-6:
                        accepted = True
                        break
                    trial_ds *= 0.5
                if not accepted:
                    _log(f"  [{rid} {sign_label} mwsd#{k}] energy floor reached; handing off to BFGS")
                    break
                cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
                dm0 = mf.make_rdm1()
                prev_dir_mw = dir_mw
                ds_mw = trial_ds
                mw_steps = k
                max_f, rms_f = _forces_metrics(grad)
                frames.append({
                    "stage": "mw_sd",
                    "step": k,
                    "energy_ha": float(e_ha),
                    "rel_TS_kcal_mol": round((e_ha - ts_stat["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
                    "max_force_eV_A": round(max_f, 5),
                    "cos_dir": round(cos_th, 3),
                    "coords_ang": [[round(float(x), 6) for x in r] for r in cur],
                })
                if k % 2 == 0 or k == 1 or max_f <= 0.12:
                    _save_partial()
                    _log(
                        f"  [{rid} {sign_label} mwsd#{k}] E={e_ha:.7f} "
                        f"({(e_ha-ts_stat['energy_ha'])*hr.HA_TO_KCAL_MOL:+.2f} kcal) maxF={max_f:.4f} cos={cos_th:.2f} d={_pair_distances(cur, key_pairs)}"
                    )
                if abs(frames[-1]["rel_TS_kcal_mol"] - frames[-2]["rel_TS_kcal_mol"]) < 0.05 and max_f < 0.25:
                    break

    # Stage 2: Trust-capped BFGS polish directly into local minimum
    if not skip_stage2:
        n3 = 3 * len(symbols)
        H_inv = np.eye(n3, dtype=float) * 3.0
        with qc_env():
            for b in range(bfgs_steps + 1, bfgs_steps + bfgs_max_steps + 1):
                max_f, rms_f = _forces_metrics(grad)
                if max_f <= bfgs_fmax and rms_f <= bfgs_fmax * 0.65:
                    converged = True
                    break
                if _rem_s(t0, budget_s) < 30.0:
                    cutoff_reason = f"Budget low at BFGS step {b-1} (maxF={max_f:.4f})"
                    break
                maxstep_A = 0.14 if max_f > 0.08 else (0.06 if max_f > 0.03 else 0.035)
                g_flat = grad.reshape(-1)
                p_bohr = -(H_inv @ g_flat)
                if float(np.dot(p_bohr, g_flat)) >= 0.0:
                    H_inv = np.eye(n3, dtype=float) * 3.0
                    p_bohr = -(H_inv @ g_flat)
                p_ang = (p_bohr / hr.ANG_TO_BOHR).reshape(len(symbols), 3)
                p_max = float(np.max(np.linalg.norm(p_ang, axis=1)))
                if p_max > maxstep_A:
                    p_ang *= (maxstep_A / p_max)
                accepted = False
                scale = 1.0
                for _ in range(4):
                    cand = cur + scale * p_ang
                    cand = cand - qc.center_of_mass_ang(symbols, cand)
                    try:
                        _check_min_dist(symbols, cand, f"{rid}_{sign_label}_bfgs_{b}")
                        conv_use = CONV_TOL_FINAL if max_f < 0.03 else CONV_TOL_OPT
                        e_new, g_new, mf_new = hr.compute_energy_grad(
                            symbols, cand, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=conv_use,
                            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
                        )
                    except (RuntimeError, ValueError):
                        scale *= 0.5
                        continue
                    if e_new <= e_ha + 2e-4:
                        accepted = True
                        break
                    scale *= 0.5
                if not accepted:
                    cutoff_reason = f"BFGS line search stopped at step {b} (maxF={max_f:.4f})"
                    break
                s_vec = ((cand - cur) * hr.ANG_TO_BOHR).reshape(-1)
                y_vec = (g_new - grad).reshape(-1)
                sy = float(np.dot(s_vec, y_vec))
                if sy > 1e-8:
                    rho = 1.0 / sy
                    V = np.eye(n3) - rho * np.outer(s_vec, y_vec)
                    H_inv = V @ H_inv @ V.T + rho * np.outer(s_vec, s_vec)
                else:
                    H_inv = np.eye(n3, dtype=float) * 3.0
                cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
                dm0 = mf.make_rdm1()
                bfgs_steps = b
                max_f, rms_f = _forces_metrics(grad)
                frames.append({
                    "stage": "bfgs",
                    "step": b,
                    "energy_ha": float(e_ha),
                    "rel_TS_kcal_mol": round((e_ha - ts_stat["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
                    "max_force_eV_A": round(max_f, 5),
                    "coords_ang": [[round(float(x), 6) for x in r] for r in cur],
                })
                if b % 2 == 0 or max_f <= bfgs_fmax:
                    _save_partial()
                    _log(
                        f"  [{rid} {sign_label} bfgs#{b}] E={e_ha:.7f} "
                        f"({(e_ha-ts_stat['energy_ha'])*hr.HA_TO_KCAL_MOL:+.2f} kcal) maxF={max_f:.4f} rmsF={rms_f:.4f}"
                    )

    partial_out = _save_partial()

    # Stage 3: Exact analytical Hessian (N_imag == 0 check)
    endpoint_stat: Optional[Dict[str, Any]] = None
    hess_verified = False
    if converged and _rem_s(t0, budget_s) >= max(est_hess_s * 0.85, 60.0):
        _log(f"[{rid} IRC {sign_label}] running exact analytical Hessian at endpoint (maxF={max_f:.4f} eV/A, rem={_rem_s(t0, budget_s):.0f}s)...")
        with qc_env():
            th = time.time()
            e_h, g_h, hess, mf_h = hr.compute_analytical_hessian(
                symbols, cur, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
            )
            dt_h = time.time() - th
        ep = _package_exact_stat(
            f"s4_{rid}_{sign_label}", symbols, cur, e_h, g_h, hess, mf_h, charge, spin,
            n_steps=mw_steps + bfgs_steps, converged=True, wall_s=time.time() - t_b,
        )
        endpoint_stat = ep
        hess_verified = True
        _log(
            f"[{rid} IRC {sign_label}] endpoint Hessian DONE ({dt_h:.1f}s): "
            f"N_imag={ep['n_imag']} min_f={ep['freqs_cm1'][0]:.1f} cm^-1 E={ep['energy_ha']:.7f} "
            f"frags={[f['formula'] for f in _molecular_fragments(symbols, ep['coords_ang'])]}"
        )
    elif converged:
        _log(f"[{rid} IRC {sign_label}] converged (maxF={max_f:.4f}) — deferring exact Hessian cleanly (rem={_rem_s(t0, budget_s):.0f}s < {est_hess_s*0.85:.0f}s).")

    out = dict(partial_out)
    out["hess_verified"] = hess_verified
    out["wall_s"] = round(time.time() - t_b, 2)
    if endpoint_stat is not None:
        out["endpoint"] = _serialize_stationary(endpoint_stat, include_hess=True)
    _save_json(ckpt_json, out)
    if endpoint_stat is not None:
        out["endpoint"] = endpoint_stat
    return out


# ---------------------------------------------------------------------------
# Matched Monomer Verification (DF-B3LYP/def2-SVP g2 l17 -> def2-TZVP eps=78.4 & 60.9)
# ---------------------------------------------------------------------------
def get_or_opt_monomer(
    name: str,
    symbols: Sequence[str],
    seed_coords: np.ndarray,
    sigma: int,
    charge: int = 0,
    spin: int = 0,
    fmax_eV_A: float = 0.005,
) -> Dict[str, Any]:
    safe = name.replace("=", "_").replace("-", "m").replace("(", "").replace(")", "")
    ckpt = S4_CKPT_DIR / f"mon_{safe}.json"
    if ckpt.exists():
        d = json.load(open(ckpt, "r", encoding="utf-8"))
        d["opt"] = _deserialize_stationary(d["opt"])
        _log(f"[mon {name}] loaded cache E_svp={d['opt']['energy_ha']:.6f} E_tzvp78={d['sp_78p4']['energy_ha']:.6f} E_tzvp60={d['sp_60p9']['energy_ha']:.6f}")
        return d

    c0 = np.asarray(seed_coords, dtype=float)
    c0 = c0 - qc.center_of_mass_ang(symbols, c0)
    with qc_env():
        opt = hr.relax_minimum(
            symbols, c0, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, fmax_eV_A=fmax_eV_A,
            max_steps=45, maxstep_A=0.12, verify_hessian=True, label=f"s4_mon_{safe}",
        )
    opt["coords_ang"] = opt["coords_ang"] - qc.center_of_mass_ang(symbols, opt["coords_ang"])
    opt["hessian_ha_bohr2"] = _sym_hess_2d(opt["hessian_ha_bohr2"], len(symbols))
    mf_opt = qc.build_df_solvent_mf(
        symbols, opt["coords_ang"], xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
        solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
        grid_level=OPT_GRID, lebedev_order=LEB_ORDER, auxbasis=AUXBASIS,
    )
    dm, dv = qc.com_dipole_debye(mf_opt, symbols, opt["coords_ang"])
    opt["dipole_com_debye"] = dm
    opt["dipole_com_vec_debye"] = dv
    opt["imag_mode_cart"] = None
    opt["imag_mode_mw"] = None
    sp_78 = _compute_sp(symbols, opt["coords_ang"], basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298)
    sp_60 = _compute_sp(symbols, opt["coords_ang"], basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_353)
    tx = _native_thermo_check(opt, T_K=298.15, P_atm=1.0, rot_sym=sigma)
    rec = {
        "name": name,
        "sigma": int(sigma),
        "opt": _serialize_stationary(opt, include_hess=True),
        "sp_78p4": sp_78,
        "sp_60p9": sp_60,
        "native_thermo_298K": tx,
    }
    _save_json(ckpt, rec)
    rec["opt"] = opt
    _log(
        f"[mon {name}] N_imag={opt['n_imag']} min_f={opt['freqs_cm1'][0]:.1f} "
        f"E_svp={opt['energy_ha']:.6f} E_tzvp78={sp_78['energy_ha']:.6f} E_tzvp60={sp_60['energy_ha']:.6f} "
        f"tx_diff={tx['diff_hr_minus_native_kcal_mol']:+.4f} kcal/mol"
    )
    return rec


# ---------------------------------------------------------------------------
# Full Kinetics, Dielectric Sensitivity, BSSE & H/D KIE Bundle
# ---------------------------------------------------------------------------
def _enrich_with_qc(
    kin: Dict[str, Any],
    r_res: Dict[str, Any],
    ts_res: Dict[str, Any],
    p_res: Dict[str, Any],
    sep_mons: Sequence[Dict[str, Any]],
    prod_mons: Sequence[Dict[str, Any]],
    n_solvent_partners: int,
    partner_conc_M: float,
    e_override: Optional[Dict[str, Any]] = None,
    eps_label: float = EPS_298,
) -> Dict[str, Any]:
    symbols = ts_res["symbols"]
    ha_t = hr.harmonic_analysis(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])
    ha_r = hr.harmonic_analysis(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"])
    nu_imag = float(ha_t["freqs_cm1"][0])

    for T_key, entry in kin["by_temperature"].items():
        T = float(entry["T_K"])
        k_w = float(entry["k_wigner_s_inv"])
        t_half_w = math.log(2.0) / k_w if k_w > 0 else float("inf")
        prim_name, prim_kappa, brk, brk_note = qc.choose_primary_tunneling(
            nu_imag, float(entry["kappa_wigner"]), float(entry["kappa_eckart"])
        )
        entry["pKw_used"] = qc.water_pkw(T)
        entry["eps_used"] = float(eps_label)
        entry["eps_physical_ref"] = qc.water_dielectric_ref(T)
        entry["half_life_Wigner_s"] = t_half_w
        entry["half_life_Wigner_human"] = hr.format_clock_time(t_half_w)
        entry["eckart_breakdown"] = bool(brk)
        entry["eckart_breakdown_note"] = brk_note
        entry["primary_tunneling_method"] = prim_name
        entry["primary_kappa"] = round(prim_kappa, 4)
        entry["primary_k_s_inv"] = k_w if brk else float(entry["k_eckart_s_inv"])
        entry["primary_half_life_s"] = t_half_w if brk else float(entry["half_life_eckart_s"])
        entry["primary_half_life_human"] = hr.format_clock_time(entry["primary_half_life_s"])

        # Separated multimolecular barrier & pseudo-1st-order rate at 55.5 M H2O
        e_t = float(e_override["ts"] if e_override else ts_res["energy_ha"])
        e_r = float(e_override["reactant"] if e_override else r_res["energy_ha"])
        e_p = float(e_override["product"] if e_override else p_res["energy_ha"])
        th_t = hr.compute_rrho_thermo(e_t, symbols, ts_res["coords_ang"], ha_t["freqs_cm1"], ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=T, rot_sym=1, spin=ts_res["spin"])
        th_r = hr.compute_rrho_thermo(e_r, symbols, r_res["coords_ang"], ha_r["freqs_cm1"], ha_r["inertia_amu_ang2"], ha_r["is_linear"], T_K=T, rot_sym=1, spin=r_res["spin"])

        G_sep = 0.0
        G_sep_q = 0.0
        E_sep = 0.0
        for idx_m, m in enumerate(sep_mons):
            mo = m["opt"]
            em = float(e_override["sep"][idx_m] if (e_override and "sep" in e_override) else mo["energy_ha"])
            hm = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
            tm = hr.compute_rrho_thermo(em, mo["symbols"], mo["coords_ang"], hm["freqs_cm1"], hm["inertia_amu_ang2"], hm["is_linear"], T_K=T, rot_sym=m["sigma"], spin=mo["spin"])
            G_sep += tm["G_1M_rrho_ha"]
            G_sep_q += tm["G_1M_qrrho_ha"]
            E_sep += em

        G_prod = 0.0
        E_prod = 0.0
        for idx_p, m in enumerate(prod_mons):
            mo = m["opt"]
            em = float(e_override["prod"][idx_p] if (e_override and "prod" in e_override) else mo["energy_ha"])
            hm = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
            tm = hr.compute_rrho_thermo(em, mo["symbols"], mo["coords_ang"], hm["freqs_cm1"], hm["inertia_amu_ang2"], hm["is_linear"], T_K=T, rot_sym=m["sigma"], spin=mo["spin"])
            G_prod += tm["G_1M_rrho_ha"]
            E_prod += em

        dE_sep = (e_t - E_sep) * hr.HA_TO_KCAL_MOL
        dG_1M = (th_t["G_1M_rrho_ha"] - G_sep) * hr.HA_TO_KCAL_MOL
        dG_1M_q = (th_t["G_1M_qrrho_ha"] - G_sep_q) * hr.HA_TO_KCAL_MOL
        dG_bind_1M = (th_r["G_1M_rrho_ha"] - G_sep) * hr.HA_TO_KCAL_MOL
        dG_rxn_sep_1M = (G_prod - G_sep) * hr.HA_TO_KCAL_MOL
        dE_rxn_sep = (E_prod - E_sep) * hr.HA_TO_KCAL_MOL

        conc_shift = -hr.R_KCAL_MOL_K * T * math.log(float(partner_conc_M)) * max(0, n_solvent_partners)
        dG_eff = dG_1M + conc_shift
        pref = (hr.KB_J_K * T) / hr.H_J_S
        k_1M_raw = prim_kappa * pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T))
        mol_order = len(sep_mons)
        eff_order = mol_order - max(0, n_solvent_partners)
        k_1M = qc.diffusion_capped_rate(k_1M_raw, T_K=T, molecularity=2 if mol_order == 2 else 1)
        k_pseudo_raw = k_1M * (float(partner_conc_M) ** max(0, n_solvent_partners))
        k_pseudo = qc.diffusion_capped_rate(k_pseudo_raw, T_K=T, molecularity=eff_order) if eff_order >= 2 else k_pseudo_raw
        t_half_p = math.log(2.0) / k_pseudo if k_pseudo > 0 else float("inf")

        entry["separated_multimolecular"] = {
            "molecularity": mol_order,
            "n_solvent_partners": int(n_solvent_partners),
            "partner_conc_M": float(partner_conc_M),
            "dE_el_sep_kcal_mol": round(dE_sep, 4),
            "dE_el_rxn_sep_kcal_mol": round(dE_rxn_sep, 4),
            "dG_bind_RC_1M_kcal_mol": round(dG_bind_1M, 4),
            "dG_dag_1M_rrho_kcal_mol": round(dG_1M, 4),
            "dG_dag_1M_qrrho_kcal_mol": round(dG_1M_q, 4),
            "dG_rxn_sep_1M_rrho_kcal_mol": round(dG_rxn_sep_1M, 4),
            "conc_shift_55p5M_kcal_mol": round(conc_shift, 4),
            "dG_dag_55p5M_rrho_kcal_mol": round(dG_eff, 4),
            "k_pseudo_55p5M_primary_s_inv": k_pseudo,
            "t_half_55p5M_primary_s": t_half_p,
            "t_half_55p5M_primary_human": hr.format_clock_time(t_half_p),
            "k_diff_water_M_inv_s_inv": round(qc.water_diffusion_k_bimol(T), 1),
        }
    return kin


def evaluate_reaction_package(
    rid: str,
    ts_stat: Dict[str, Any],
    br_plus: Dict[str, Any],
    br_minus: Dict[str, Any],
    monomers: Dict[str, Dict[str, Any]],
    reactant_names: Sequence[str],
    product_names: Sequence[str],
    n_solvent_partners: int,
    key_pairs: Sequence[Tuple[str, int, int]],
    expected_r_frags: Sequence[str],
    expected_p_frags: Sequence[str],
    deuterated_indices: Sequence[int],
) -> Dict[str, Any]:
    symbols = ts_stat["symbols"]
    charge = int(ts_stat["charge"])
    spin = int(ts_stat["spin"])

    ep_p = br_plus["endpoint"]
    ep_m = br_minus["endpoint"]
    fp_p = sorted(f["formula"] for f in _molecular_fragments(symbols, ep_p["coords_ang"]))
    fp_m = sorted(f["formula"] for f in _molecular_fragments(symbols, ep_m["coords_ang"]))

    exp_r = sorted(expected_r_frags)
    exp_p = sorted(expected_p_frags)

    # Orient RC <-> PC by molecular fragments (or bond signature + energy if constitutional isomers)
    def _match_score(r_cand: Dict[str, Any], p_cand: Dict[str, Any]) -> int:
        rf = sorted(f["formula"] for f in _molecular_fragments(symbols, r_cand["coords_ang"]))
        pf = sorted(f["formula"] for f in _molecular_fragments(symbols, p_cand["coords_ang"]))
        score = int(rf == exp_r) + int(pf == exp_p)
        # Disambiguate isomers (like glycolaldehyde vs Z-enediol, both C2H4O2 + H2O) by C=O / C=C / key_pairs[0]
        if rf == pf == exp_r == exp_p:
            # For TS_F1_enol_w1, reactant C2-H2a (key_pairs[0]) is short (~1.09 A) while enediol C2-H2a is long (> 2.2 A)
            _, i0, j0 = key_pairs[0]
            dr = float(np.linalg.norm(r_cand["coords_ang"][i0] - r_cand["coords_ang"][j0]))
            dp = float(np.linalg.norm(p_cand["coords_ang"][i0] - p_cand["coords_ang"][j0]))
            score += 2 if dr < dp else 0
        return score

    sc_pm = _match_score(ep_p, ep_m)
    sc_mp = _match_score(ep_m, ep_p)
    swapped = sc_mp > sc_pm
    r_res, p_res = (ep_m, ep_p) if swapped else (ep_p, ep_m)
    r_br, p_br = (br_minus, br_plus) if swapped else (br_plus, br_minus)

    r_frags = _molecular_fragments(symbols, r_res["coords_ang"])
    p_frags = _molecular_fragments(symbols, p_res["coords_ang"])
    r_formulas = sorted(f["formula"] for f in r_frags)
    p_formulas = sorted(f["formula"] for f in p_frags)
    identity_ok = (r_formulas == exp_r) and (p_formulas == exp_p)
    r_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(symbols, r_res["coords_ang"])]
    p_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(symbols, p_res["coords_ang"])]
    distinct = (r_bonds != p_bonds) or (hr.sorted_element_distance_rmsd(symbols, r_res["coords_ang"], p_res["coords_ang"]) > 0.20)
    both_min = (r_res["n_imag"] == 0) and (p_res["n_imag"] == 0)

    # Atom/charge/Clebsch-Gordan spin balance
    spin_chk = qc.verify_reaction_spin_balance([r_res["spin"]], ts_stat["spin"], [p_res["spin"]])
    acb = hr.verify_atom_charge_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"],
        ts_stat["symbols"], ts_stat["charge"], ts_stat["spin"],
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )
    acb["spin_strict_check"] = spin_chk

    # TZVP single points at eps=78.4 (298.15 K) AND eps=60.9 (353.15 K dielectric sensitivity!)
    _log(f"[{rid}] computing def2-TZVP (g3, l17) SPs at eps=78.4 AND eps=60.9 on RC, TS, PC...")
    sp78 = {
        "reactant": _compute_sp(symbols, r_res["coords_ang"], basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298),
        "ts": _compute_sp(symbols, ts_stat["coords_ang"], basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298),
        "product": _compute_sp(symbols, p_res["coords_ang"], basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298),
    }
    sp60 = {
        "reactant": _compute_sp(symbols, r_res["coords_ang"], basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_353),
        "ts": _compute_sp(symbols, ts_stat["coords_ang"], basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_353),
        "product": _compute_sp(symbols, p_res["coords_ang"], basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_353),
    }

    # Native PySCF thermo cross-checks
    tx = {
        "reactant": _native_thermo_check(r_res, 298.15, 1.0, 1),
        "ts": _native_thermo_check(ts_stat, 298.15, 1.0, 1),
        "product": _native_thermo_check(p_res, 298.15, 1.0, 1),
    }

    sep_mons = [monomers[n] for n in reactant_names]
    prod_mons = [monomers[n] for n in product_names]
    e_ov_78 = {
        "reactant": sp78["reactant"]["energy_ha"],
        "ts": sp78["ts"]["energy_ha"],
        "product": sp78["product"]["energy_ha"],
        "sep": [m["sp_78p4"]["energy_ha"] for m in sep_mons],
        "prod": [m["sp_78p4"]["energy_ha"] for m in prod_mons],
    }
    e_ov_60 = {
        "reactant": sp60["reactant"]["energy_ha"],
        "ts": sp60["ts"]["energy_ha"],
        "product": sp60["product"]["energy_ha"],
        "sep": [m["sp_60p9"]["energy_ha"] for m in sep_mons],
        "prod": [m["sp_60p9"]["energy_ha"] for m in prod_mons],
    }

    kin_svp = _enrich_with_qc(
        hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=deuterated_indices,
        ),
        r_res, ts_stat, p_res, sep_mons, prod_mons, n_solvent_partners, BULK_WATER_M,
        e_override=None, eps_label=EPS_298,
    )
    kin_tzvp_78 = _enrich_with_qc(
        hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=deuterated_indices,
            energy_override_ha=e_ov_78,
        ),
        r_res, ts_stat, p_res, sep_mons, prod_mons, n_solvent_partners, BULK_WATER_M,
        e_override=e_ov_78, eps_label=EPS_298,
    )
    kin_tzvp_60 = _enrich_with_qc(
        hr.compute_eyring_tunneling_kinetics(
            r_res, ts_stat, p_res, T_list_K=(353.15,),
            reactant_sigma=1, ts_sigma=1, product_sigma=1, deuterated_indices=deuterated_indices,
            energy_override_ha=e_ov_60,
        ),
        r_res, ts_stat, p_res, sep_mons, prod_mons, n_solvent_partners, BULK_WATER_M,
        e_override=e_ov_60, eps_label=EPS_353,
    )

    # Single-H vs concerted H/D KIE breakdown
    single_kies: Dict[str, Any] = {}
    if len(deuterated_indices) > 1:
        for h_idx in deuterated_indices:
            ks = hr.compute_eyring_tunneling_kinetics(
                r_res, ts_stat, p_res, T_list_K=(298.15, 353.15),
                reactant_sigma=1, ts_sigma=1, product_sigma=1,
                deuterated_indices=[h_idx], energy_override_ha=e_ov_78,
            )
            single_kies[f"H_idx_{h_idx}"] = {
                "298.15K": ks["by_temperature"]["298.15K"]["KIE_H_to_D"],
                "353.15K": ks["by_temperature"]["353.15K"]["KIE_H_to_D"],
            }

    # Explicit def2-SVP -> def2-TZVP BSSE jump audit
    dE_sep_svp = kin_svp["by_temperature"]["298.15K"]["separated_multimolecular"]["dE_el_sep_kcal_mol"]
    dE_sep_tzvp = kin_tzvp_78["by_temperature"]["298.15K"]["separated_multimolecular"]["dE_el_sep_kcal_mol"]
    dE_cpx_svp = kin_svp["by_temperature"]["298.15K"]["dE_el_fwd_kcal_mol"]
    dE_cpx_tzvp = kin_tzvp_78["by_temperature"]["298.15K"]["dE_el_fwd_kcal_mol"]
    dE_rxn_cpx_svp = kin_svp["by_temperature"]["298.15K"]["dE_el_rxn_kcal_mol"]
    dE_rxn_cpx_tzvp = kin_tzvp_78["by_temperature"]["298.15K"]["dE_el_rxn_kcal_mol"]
    dE_rxn_sep_svp = kin_svp["by_temperature"]["298.15K"]["separated_multimolecular"]["dE_el_rxn_sep_kcal_mol"]
    dE_rxn_sep_tzvp = kin_tzvp_78["by_temperature"]["298.15K"]["separated_multimolecular"]["dE_el_rxn_sep_kcal_mol"]

    bsse_jump = {
        "dE_el_sep_svp_kcal_mol": dE_sep_svp,
        "dE_el_sep_tzvp_kcal_mol": dE_sep_tzvp,
        "bsse_jump_sep_tzvp_minus_svp_kcal_mol": round(dE_sep_tzvp - dE_sep_svp, 4),
        "dE_el_complex_TS_minus_RC_svp_kcal_mol": dE_cpx_svp,
        "dE_el_complex_TS_minus_RC_tzvp_kcal_mol": dE_cpx_tzvp,
        "bsse_jump_complex_tzvp_minus_svp_kcal_mol": round(dE_cpx_tzvp - dE_cpx_svp, 4),
        "dE_el_rxn_complex_svp_kcal_mol": dE_rxn_cpx_svp,
        "dE_el_rxn_complex_tzvp_kcal_mol": dE_rxn_cpx_tzvp,
        "dE_el_rxn_sep_svp_kcal_mol": dE_rxn_sep_svp,
        "dE_el_rxn_sep_tzvp_kcal_mol": dE_rxn_sep_tzvp,
    }

    # Dielectric sensitivity eps=78.4 -> 60.9 at 353.15 K
    k353_78 = kin_tzvp_78["by_temperature"]["353.15K"]
    k353_60 = kin_tzvp_60["by_temperature"]["353.15K"]
    diel_sens = {
        "eps_ref_298K": EPS_298,
        "eps_phys_353K": EPS_353,
        "dG_dag_unimol_353K_eps78p4": k353_78["dG_dag_fwd_rrho_kcal_mol"],
        "dG_dag_unimol_353K_eps60p9": k353_60["dG_dag_fwd_rrho_kcal_mol"],
        "ddG_dag_unimol_60p9_minus_78p4_kcal_mol": round(k353_60["dG_dag_fwd_rrho_kcal_mol"] - k353_78["dG_dag_fwd_rrho_kcal_mol"], 4),
        "dG_dag_55p5M_353K_eps78p4": k353_78["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"],
        "dG_dag_55p5M_353K_eps60p9": k353_60["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"],
        "ddG_dag_55p5M_60p9_minus_78p4_kcal_mol": round(
            k353_60["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"] - k353_78["separated_multimolecular"]["dG_dag_55p5M_rrho_kcal_mol"], 4
        ),
        "dG_rxn_complex_353K_eps78p4": k353_78["dG_rxn_rrho_kcal_mol"],
        "dG_rxn_complex_353K_eps60p9": k353_60["dG_rxn_rrho_kcal_mol"],
        "t_half_unimol_353K_eps78p4": k353_78["primary_half_life_human"],
        "t_half_unimol_353K_eps60p9": k353_60["primary_half_life_human"],
        "t_half_55p5M_353K_eps78p4": k353_78["separated_multimolecular"]["t_half_55p5M_primary_human"],
        "t_half_55p5M_353K_eps60p9": k353_60["separated_multimolecular"]["t_half_55p5M_primary_human"],
    }

    # Assemble Kabsch-aligned 15-frame reaction path
    rev_r = list(reversed(r_br["frames"]))
    ts_fr = [{"coords_ang": ts_stat["coords_ang"], "energy_ha": float(ts_stat["energy_ha"])}]
    r_sub = hr._resample_frames([{"coords_ang": np.asarray(f["coords_ang"]), "energy_ha": f["energy_ha"]} for f in rev_r] + ts_fr, 8)[:-1]
    p_sub = hr._resample_frames(ts_fr + [{"coords_ang": np.asarray(f["coords_ang"]), "energy_ha": f["energy_ha"]} for f in p_br["frames"]], 8)[1:]
    raw_path = r_sub + ts_fr + p_sub
    aligned = [raw_path[0]["coords_ang"].copy()]
    for fr in raw_path[1:]:
        al, _ = hr.kabsch_align(fr["coords_ang"], aligned[-1])
        aligned.append(al)
    e_r_ref = float(r_res["energy_ha"])
    path_frames = [
        {
            "frame": i,
            "label": "reactant" if i == 0 else ("TS" if i == 7 else ("product" if i == 14 else f"path_{i}")),
            "energy_ha": round(float(fr["energy_ha"]), 8),
            "rel_energy_kcal_mol": round((float(fr["energy_ha"]) - e_r_ref) * hr.HA_TO_KCAL_MOL, 4),
            "coords_ang": [[round(float(x), 5) for x in row] for row in c_al],
        }
        for i, (fr, c_al) in enumerate(zip(raw_path, aligned))
    ]

    closure_298 = float(kin_tzvp_78["by_temperature"]["298.15K"]["thermodynamic_closure_err_kcal_mol"])
    closure_353 = float(kin_tzvp_78["by_temperature"]["353.15K"]["thermodynamic_closure_err_kcal_mol"])
    closure_60 = float(k353_60["thermodynamic_closure_err_kcal_mol"])
    closure_ok = max(closure_298, closure_353, closure_60) <= 0.001

    irc_verified = bool(
        ts_stat["ts_verified"] and both_min and distinct and identity_ok and acb["balanced"] and spin_chk["spin_ok"] and closure_ok
    )

    k298 = kin_tzvp_78["by_temperature"]["298.15K"]
    _log(
        f"[{rid}] COMPLETE irc_verified={irc_verified} frags={r_formulas}->{p_formulas} "
        f"closure={closure_298:.2e} dG‡(cpx,298)={k298['dG_dag_fwd_rrho_kcal_mol']:.3f} "
        f"dG‡(55.5M,298)={k298['separated_multimolecular']['dG_dag_55p5M_rrho_kcal_mol']:.3f} "
        f"BSSE_sep={bsse_jump['bsse_jump_sep_tzvp_minus_svp_kcal_mol']:+.2f} "
        f"diel_dG={diel_sens['ddG_dag_unimol_60p9_minus_78p4_kcal_mol']:+.3f} "
        f"t1/2(cpx,298)={k298['primary_half_life_human']} t1/2(55.5M,298)={k298['separated_multimolecular']['t_half_55p5M_primary_human']}"
    )

    return {
        "id": rid,
        "status": "COMPLETE_VERIFIED" if irc_verified else "COMPLETE_WITH_CAVEAT",
        "ts_verified": bool(ts_stat["ts_verified"]),
        "irc_verified": irc_verified,
        "both_endpoints_minima": both_min,
        "endpoints_distinct": distinct,
        "endpoint_identity_ok": identity_ok,
        "orientation_swapped": swapped,
        "reactant_fragments": r_frags,
        "product_fragments": p_frags,
        "reactant_bonds": r_bonds,
        "product_bonds": p_bonds,
        "bond_change_observed": r_bonds != p_bonds,
        "atom_charge_spin_balance": acb,
        "irc_closure_err_298K_eps78p4_kcal_mol": closure_298,
        "irc_closure_err_353K_eps78p4_kcal_mol": closure_353,
        "irc_closure_err_353K_eps60p9_kcal_mol": closure_60,
        "irc_closure_ok_le_0p001": closure_ok,
        "irc_method_note": {
            "reactant_mw_sd_steps": int(r_br["mw_sd_steps"]),
            "reactant_bfgs_steps": int(r_br["bfgs_steps"]),
            "product_mw_sd_steps": int(p_br["mw_sd_steps"]),
            "product_bfgs_steps": int(p_br["bfgs_steps"]),
            "description": "Kick along normalized mass-weighted imag mode -> mass-weighted steepest-descent (MW-SD) -> trust-capped BFGS polish -> exact analytical Hessian (N_imag==0).",
        },
        "key_distances_A": {
            "reactant": _pair_distances(r_res["coords_ang"], key_pairs),
            "ts": _pair_distances(ts_stat["coords_ang"], key_pairs),
            "product": _pair_distances(p_res["coords_ang"], key_pairs),
        },
        "reactant": _serialize_stationary(r_res, include_hess=False),
        "ts": _serialize_stationary(ts_stat, include_hess=False),
        "product": _serialize_stationary(p_res, include_hess=False),
        "xyz_blocks": {
            "reactant": _build_xyz(symbols, r_res["coords_ang"], f"{rid} RC {OPT_BASIS} E={r_res['energy_ha']:.6f}"),
            "ts": _build_xyz(symbols, ts_stat["coords_ang"], f"{rid} TS {OPT_BASIS} nu*={ts_stat['imag_freq_cm1']:.2f}cm-1 E={ts_stat['energy_ha']:.6f}"),
            "product": _build_xyz(symbols, p_res["coords_ang"], f"{rid} PC {OPT_BASIS} E={p_res['energy_ha']:.6f}"),
        },
        "sp_tzvp_eps78p4": sp78,
        "sp_tzvp_eps60p9": sp60,
        "bsse_svp_to_tzvp_audit": bsse_jump,
        "dielectric_sensitivity_353K": diel_sens,
        "native_thermo_crosscheck_298K": tx,
        "kinetics_svp_eps78p4": kin_svp,
        "kinetics_tzvp_eps78p4": kin_tzvp_78,
        "kinetics_tzvp_eps60p9_353K": kin_tzvp_60,
        "single_deuteration_kies_tzvp78": single_kies,
        "irc_path_frames_15": path_frames,
    }


def _select_best_f1_step() -> Tuple[Dict[str, Any], int]:
    d = json.load(open(S3_F1_STEPS_JSON, "r", encoding="utf-8"))
    hist = d["history"]
    neg1 = [h for h in hist if h.get("n_neg_hess") == 1]
    if not neg1:
        raise RuntimeError("No n_neg_hess == 1 step found in s3_prfo_TS_F1_enol_w1_steps.json")
    best = min(neg1, key=lambda h: float(h["max_force_eV_A"]))
    _log(
        f"[TS_F1_enol_w1] programmatically selected step {best['step']} "
        f"(n_neg_hess=1, maxF={best['max_force_eV_A']:.6f} eV/A, E={best['energy_ha']:.7f} Ha, d={best['key_distances_A']})"
    )
    return best, int(best["step"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-budget-min", type=float, default=9.1)
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "r08_irc_plus", "r08_irc_minus", "r08_finalize", "f1_ts", "f1_irc_plus", "f1_irc_minus", "f1_finalize"],
    )
    parser.add_argument("--f1-mode", default="both", choices=["both", "polish", "verify"])
    parser.add_argument("--skip-f1-irc", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    budget_s = float(args.total_budget_min) * 60.0
    S4_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    _log(
        f"=== RUNG 4 SPRINT 1 [SME-2] stage={args.stage} | budget={args.total_budget_min:.1f} min | "
        f"DF-{XC}/{OPT_BASIS}->{SP_BASIS} IEF-PCM(eps={EPS_298}/{EPS_353}, g={OPT_GRID}/{SP_GRID}, l={LEB_ORDER}, aux={AUXBASIS}) ==="
    )

    if OUTPUT_JSON.exists():
        payload: Dict[str, Any] = json.load(open(OUTPUT_JSON, "r", encoding="utf-8"))
    else:
        payload = {
            "schema_version": "4.0",
            "cycle_id": "exp22_rung4_self_copying_loop_marathon",
            "rung": 4,
            "sprint": 1,
            "expert_id": "water_kinetics_physicist",
            "method": {
                "opt_hess_irc": f"DF-{XC}/{OPT_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, g={OPT_GRID}, l={LEB_ORDER})",
                "sp_298K": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, g={SP_GRID}, l={LEB_ORDER})",
                "sp_353K_diel_check": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_353}, g={SP_GRID}, l={LEB_ORDER})",
                "symmetry": False,
                "pyscf_threads": 1,
                "shared_primitives": "src/quantum_core.py",
                "zero_fitted_rates": True,
                "zero_pkl_dependencies": True,
            },
            "rung3_ts8_anchor_repro": None,
            "TS_R08_w1": None,
            "TS_F1_enol_w1": None,
            "monomers_matched": {},
            "elapsed_wall_s": 0.0,
        }

    if payload.get("rung3_ts8_anchor_repro") is None or args.stage == "all":
        payload["rung3_ts8_anchor_repro"] = reproduce_rung3_ts8_anchor()
        _save_json(OUTPUT_JSON, payload)

    s3_r08 = json.load(open(S3_R08_JSON, "r", encoding="utf-8"))
    r08_syms = s3_r08["ts"]["symbols"]
    r08_coords = np.asarray(s3_r08["ts"]["coords_ang"], dtype=float)
    r08_pairs = [
        ("C0_H1", 0, 1), ("C0_N2", 0, 2), ("C0_O3_w1", 0, 3),
        ("O3_H4", 3, 4), ("O3_H5_relay", 3, 5), ("H5_O6_w2", 5, 6),
        ("O6_H7", 6, 7), ("O6_H8_relay", 6, 8), ("H8_N2_relay", 8, 2),
    ]
    r08_ts_ckpt = S4_CKPT_DIR / "s4_TS_R08_w1_ts_only.json"

    f1_syms = ["C", "O", "H", "C", "O", "H", "H", "H", "O", "H", "H"]
    f1_pairs = [("C2-H2a", 3, 5), ("H2a-Ow", 5, 8), ("Ow-Hw1", 8, 9), ("Hw1-O1", 9, 1)]
    f1_ts_ckpt = S4_CKPT_DIR / "s4_TS_F1_enol_w1_ts_only.json"

    st = args.stage

    if st in ("all", "r08_irc_plus", "r08_irc_minus", "r08_finalize"):
        r08_ts = polish_ts_from_exact_hess(
            "TS_R08_w1", r08_syms, r08_coords, charge=0, spin=0, key_pairs=r08_pairs,
            t0=t0, budget_s=budget_s, tight_fmax=0.010, accept_fmax=0.020,
            max_prfo_steps=4, max_step_A=0.035, ckpt_path=r08_ts_ckpt,
        )
        if st == "r08_irc_plus":
            run_mw_irc_branch(
                "TS_R08_w1", "plus", +1.0, r08_ts, r08_pairs, t0=t0, budget_s=budget_s,
                delta_A=0.08, n_mw_sd_max=6, ds_mw_init=0.28, bfgs_fmax=0.010, bfgs_max_steps=30,
                est_hess_s=260.0,
            )
            return
        if st == "r08_irc_minus":
            run_mw_irc_branch(
                "TS_R08_w1", "minus", -1.0, r08_ts, r08_pairs, t0=t0, budget_s=budget_s,
                delta_A=0.08, n_mw_sd_max=6, ds_mw_init=0.28, bfgs_fmax=0.015, bfgs_max_steps=18,
                est_hess_s=230.0,
            )
            return
        if st == "r08_finalize" or st == "all":
            r08_br_plus = json.load(open(S4_CKPT_DIR / "s4_TS_R08_w1_irc_plus.json", "r", encoding="utf-8")) if (S4_CKPT_DIR / "s4_TS_R08_w1_irc_plus.json").exists() else run_mw_irc_branch(
                "TS_R08_w1", "plus", +1.0, r08_ts, r08_pairs, t0=t0, budget_s=budget_s,
                delta_A=0.08, n_mw_sd_max=6, ds_mw_init=0.28, bfgs_fmax=0.010, bfgs_max_steps=30, est_hess_s=260.0,
            )
            if isinstance(r08_br_plus.get("endpoint"), dict) and "coords_ang" in r08_br_plus["endpoint"] and isinstance(r08_br_plus["endpoint"]["coords_ang"], list):
                r08_br_plus["endpoint"] = _deserialize_stationary(r08_br_plus["endpoint"])
            r08_br_minus = json.load(open(S4_CKPT_DIR / "s4_TS_R08_w1_irc_minus.json", "r", encoding="utf-8")) if (S4_CKPT_DIR / "s4_TS_R08_w1_irc_minus.json").exists() else run_mw_irc_branch(
                "TS_R08_w1", "minus", -1.0, r08_ts, r08_pairs, t0=t0, budget_s=budget_s,
                delta_A=0.08, n_mw_sd_max=6, ds_mw_init=0.28, bfgs_fmax=0.010, bfgs_max_steps=30, est_hess_s=260.0,
            )
            if isinstance(r08_br_minus.get("endpoint"), dict) and "coords_ang" in r08_br_minus["endpoint"] and isinstance(r08_br_minus["endpoint"]["coords_ang"], list):
                r08_br_minus["endpoint"] = _deserialize_stationary(r08_br_minus["endpoint"])

            mons_r08 = {}
            payload.setdefault("monomers_matched", {})
            for mname, sig in (("HCN", 1), ("H2O", 2), ("HN=CHOH", 1)):
                ms = s3_r08["monomers_matched_svp_tzvp"][mname]["stationary"]
                mons_r08[mname] = get_or_opt_monomer(mname, ms["symbols"], np.asarray(ms["coords_ang"]), sigma=sig, charge=0, spin=0)
                payload["monomers_matched"][mname] = {
                    "sigma": sig,
                    "opt": _serialize_stationary(mons_r08[mname]["opt"], include_hess=False),
                    "sp_78p4": mons_r08[mname]["sp_78p4"],
                    "sp_60p9": mons_r08[mname]["sp_60p9"],
                    "native_thermo_298K": mons_r08[mname]["native_thermo_298K"],
                }

            if r08_br_plus.get("hess_verified") and r08_br_minus.get("hess_verified"):
                r08_pkg = evaluate_reaction_package(
                    rid="TS_R08_w1",
                    ts_stat=r08_ts,
                    br_plus=r08_br_plus,
                    br_minus=r08_br_minus,
                    monomers=mons_r08,
                    reactant_names=["HCN", "H2O", "H2O"],
                    product_names=["HN=CHOH", "H2O"],
                    n_solvent_partners=2,
                    key_pairs=r08_pairs,
                    expected_r_frags=["CHN", "H2O", "H2O"],
                    expected_p_frags=["CH3NO", "H2O"],
                    deuterated_indices=[5, 8],
                )
                r08_pkg["equation"] = "HCN + 2 H2O -> HN=CHOH + H2O"
                r08_pkg["category"] = "parasitic_HCN_hydrolysis_drain"
                r08_pkg["vs_rung3_bsse_note"] = (
                    f"Expected separated def2-SVP->def2-TZVP BSSE jump ~+14.54 kcal/mol; "
                    f"measured {r08_pkg['bsse_svp_to_tzvp_audit']['bsse_jump_sep_tzvp_minus_svp_kcal_mol']:+.4f} kcal/mol "
                    f"(complex TS-RC jump: {r08_pkg['bsse_svp_to_tzvp_audit']['bsse_jump_complex_tzvp_minus_svp_kcal_mol']:+.4f} kcal/mol)."
                )
                _save_json(S4_CKPT_DIR / "s4_ts_r08w1_complete.json", r08_pkg)
                payload["TS_R08_w1"] = r08_pkg
                _save_json(OUTPUT_JSON, payload)
                _log(f"=== CHECKPOINTED TS_R08_w1 COMPLETE | wall={time.time()-t0:.1f}s ===")
            if st == "r08_finalize":
                return

    if st in ("all", "f1_ts", "f1_irc_plus", "f1_irc_minus", "f1_finalize"):
        best_f1, chosen_step = _select_best_f1_step()
        f1_coords = np.asarray(best_f1["coords_ang"], dtype=float)
        f1_ts = polish_ts_from_exact_hess(
            "TS_F1_enol_w1", f1_syms, f1_coords, charge=0, spin=0, key_pairs=f1_pairs,
            t0=t0, budget_s=budget_s, tight_fmax=0.008, accept_fmax=0.020,
            max_prfo_steps=12, max_step_A=0.045, ckpt_path=f1_ts_ckpt,
            polish_only=(args.f1_mode == "polish"),
            verify_from_polished=(args.f1_mode == "verify"),
        )
        f1_ts_record = {
            "id": "TS_F1_enol_w1",
            "equation": "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O",
            "category": "neutral_water_bridged_glycolaldehyde_enolization",
            "seed_step_selected_from_s3": chosen_step,
            "seed_max_force_eV_A": best_f1["max_force_eV_A"],
            "status": "TS_VERIFIED_IRC_PENDING" if f1_ts["ts_verified"] else "TS_UNVERIFIED_CHECKPOINT",
            "ts_verified": bool(f1_ts["ts_verified"]),
            "irc_verified": False,
            "ts": _serialize_stationary(f1_ts, include_hess=False),
            "key_distances_ts_A": _pair_distances(f1_ts["coords_ang"], f1_pairs),
            "xyz_blocks": {
                "ts": _build_xyz(f1_syms, f1_ts["coords_ang"], f"TS_F1_enol_w1 TS {OPT_BASIS} nu*={f1_ts['imag_freq_cm1']:.2f}cm-1 E={f1_ts['energy_ha']:.6f}")
            },
            "pure_json_checkpoint": str(f1_ts_ckpt.relative_to(REPO_ROOT)),
        }
        if st == "f1_ts":
            payload["TS_F1_enol_w1"] = f1_ts_record
            _save_json(OUTPUT_JSON, payload)
            return
        if st == "f1_irc_plus":
            run_mw_irc_branch(
                "TS_F1_enol_w1", "plus", +1.0, f1_ts, f1_pairs, t0=t0, budget_s=budget_s,
                delta_A=0.10, n_mw_sd_max=6, ds_mw_init=0.28, bfgs_fmax=0.012, bfgs_max_steps=28,
                est_hess_s=330.0,
            )
            return
        if st == "f1_irc_minus":
            run_mw_irc_branch(
                "TS_F1_enol_w1", "minus", -1.0, f1_ts, f1_pairs, t0=t0, budget_s=budget_s,
                delta_A=0.10, n_mw_sd_max=6, ds_mw_init=0.28, bfgs_fmax=0.012, bfgs_max_steps=28,
                est_hess_s=330.0,
            )
            return
        if st == "f1_finalize":
            f1_br_plus = json.load(open(S4_CKPT_DIR / "s4_TS_F1_enol_w1_irc_plus.json", "r", encoding="utf-8"))
            f1_br_minus = json.load(open(S4_CKPT_DIR / "s4_TS_F1_enol_w1_irc_minus.json", "r", encoding="utf-8"))
            if isinstance(f1_br_plus.get("endpoint"), dict) and isinstance(f1_br_plus["endpoint"].get("coords_ang"), list):
                f1_br_plus["endpoint"] = _deserialize_stationary(f1_br_plus["endpoint"])
            if isinstance(f1_br_minus.get("endpoint"), dict) and isinstance(f1_br_minus["endpoint"].get("coords_ang"), list):
                f1_br_minus["endpoint"] = _deserialize_stationary(f1_br_minus["endpoint"])
            ga_seed = json.load(open(S1_GA_MON_JSON, "r", encoding="utf-8"))
            h2o_ms = s3_r08["monomers_matched_svp_tzvp"]["H2O"]["stationary"]
            h2o_mon = get_or_opt_monomer("H2O", h2o_ms["symbols"], np.asarray(h2o_ms["coords_ang"]), sigma=2)
            ga_mon = get_or_opt_monomer("glycolaldehyde", ga_seed["symbols"], np.asarray(ga_seed["coords_ang"]), sigma=1)
            payload.setdefault("monomers_matched", {})["glycolaldehyde"] = {
                "sigma": 1,
                "opt": _serialize_stationary(ga_mon["opt"], include_hess=False),
                "sp_78p4": ga_mon["sp_78p4"],
                "sp_60p9": ga_mon["sp_60p9"],
                "native_thermo_298K": ga_mon["native_thermo_298K"],
            }
            if f1_br_plus.get("hess_verified") and f1_br_minus.get("hess_verified"):
                f1_pkg = evaluate_reaction_package(
                    rid="TS_F1_enol_w1",
                    ts_stat=f1_ts,
                    br_plus=f1_br_plus,
                    br_minus=f1_br_minus,
                    monomers={"glycolaldehyde": ga_mon, "H2O": h2o_mon, "Z-enediol": ga_mon},
                    reactant_names=["glycolaldehyde", "H2O"],
                    product_names=["Z-enediol", "H2O"],
                    n_solvent_partners=1,
                    key_pairs=f1_pairs,
                    expected_r_frags=["C2H4O2", "H2O"],
                    expected_p_frags=["C2H4O2", "H2O"],
                    deuterated_indices=[5, 9],
                )
                f1_pkg["equation"] = "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O"
                f1_pkg["category"] = "neutral_water_bridged_glycolaldehyde_enolization"
                f1_pkg["seed_step_selected_from_s3"] = chosen_step
                f1_pkg["seed_max_force_eV_A"] = best_f1["max_force_eV_A"]
                f1_pkg["note_sep_product"] = "Separated Z-enediol monomer not yet re-opted at g2/g3 l17; use complex RC->PC dG_rxn (exact matched tier) and separated GA+H2O -> TS for bimolecular/55.5 M barrier."
                for blk_k in ("kinetics_svp_eps78p4", "kinetics_tzvp_eps78p4", "kinetics_tzvp_eps60p9_353K"):
                    for tk, tv in f1_pkg[blk_k]["by_temperature"].items():
                        tv["separated_multimolecular"]["dE_el_rxn_sep_kcal_mol"] = None
                        tv["separated_multimolecular"]["dG_rxn_sep_1M_rrho_kcal_mol"] = None
                f1_pkg["bsse_svp_to_tzvp_audit"]["dE_el_rxn_sep_svp_kcal_mol"] = None
                f1_pkg["bsse_svp_to_tzvp_audit"]["dE_el_rxn_sep_tzvp_kcal_mol"] = None
                _save_json(S4_CKPT_DIR / "s4_ts_f1_enol_w1_complete.json", f1_pkg)
                payload["TS_F1_enol_w1"] = f1_pkg
            else:
                payload["TS_F1_enol_w1"] = f1_ts_record
            _save_json(OUTPUT_JSON, payload)
            return

    _log(f"=== STAGE {st} COMPLETE | wall={time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
