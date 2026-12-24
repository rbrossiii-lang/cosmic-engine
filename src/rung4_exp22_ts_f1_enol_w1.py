#!/usr/bin/env python3
"""
Rung 4 exp22 Sprint #1 — [SME-3] prebiotic_tar_chemist

Finishes TS_F1_enol_w1 (HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O, 11 atoms, q=0, spin=0, 42 e-)
starting directly from Step 12 (maxF = 0.0698 eV/A, Bofill neg=1) of:
  results/rung4_self_copying_loop/checkpoints/s3_prfo_TS_F1_enol_w1_steps.json

Strict protocol:
- 1 dedicated CPU core (OMP/OPENBLAS/MKL/NUMEXPR=1, pyscf.lib.num_threads(1))
- symmetry=False, NO FixAtoms, NO hardcoded machine paths, explicit auxbasis='def2-universal-jkfit'
- DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, lebedev_order=17, grid_level=2)
- Exact analytical Hessian at Step 12 -> damped P-RFO (trust 0.048 A ~ 0.091 Bohr, max 0.060 A ~ 0.113 Bohr)
  -> final exact analytical Hessian verification (N_imag == 1, nu* <= -50 cm^-1, maxF <= 0.030 eV/A, aim <= 0.008)
- Post-TS single points: def2-TZVP (eps=78.4, g=3), eps=60.9 (353.15 K real water) at SVP & TZVP,
  gas-phase Boys-Bernardi counterpoise BSSE check at SVP & TZVP, separated monomer SP checks.
- If budget remains after TS + SP checks: bidirectional IRC (±0.12 A along imag_mode_cart),
  exact analytical Hessians on BOTH endpoints (N_imag == 0), TZVP/eps=60.9 SPs on RC & PC,
  15-frame Kabsch-aligned path, and full kinetics bundle (Wigner/Eckart, KIE, closure check <= 1e-3).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import dft, gto, lib

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import rung3_hill_referee as hr  # noqa: E402
import rung4_formose_barriers_s2 as s2  # noqa: E402

# ---------------------------------------------------------------------------
# Repository-relative paths (zero absolute machine paths)
# ---------------------------------------------------------------------------
RID = "TS_F1_enol_w1"
RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PKL_DIR = CKPT_DIR / "_pkl_exp22"

S3_STEPS_JSON = CKPT_DIR / "s3_prfo_TS_F1_enol_w1_steps.json"
MON_GA_JSON = CKPT_DIR / "monomer_glycolaldehyde.json"
MON_H2O_JSON = CKPT_DIR / "monomer_H2O.json"

STEPS_JSON = CKPT_DIR / "exp22_f1_enol_w1_steps.json"
STATE_PKL = PKL_DIR / "exp22_f1_enol_w1_state.pkl"
TS_ONLY_PKL = PKL_DIR / "exp22_f1_enol_w1_ts_only.pkl"
OUTPUT_JSON = RESULTS_DIR / "exp22_s1_ts_f1_enol_w1.json"
LIVE_LOG = CKPT_DIR / "exp22_f1_enol_w1_live.log"

# Convergence thresholds (honest reporting against locked_rubric.json)
TIGHT_FMAX_EV_A = 0.008
TIGHT_RMS_EV_A = 0.005
ACCEPT_FMAX_EV_A = 0.025
RUBRIC_FMAX_EV_A = 0.030
IMAG_CEILING_CM1 = -50.0

INIT_TRUST_A = 0.048   # ~0.091 Bohr
MIN_TRUST_A = 0.010    # ~0.019 Bohr
MAX_TRUST_A = 0.060    # ~0.113 Bohr

IRC_DELTA_A = 0.12
IRC_FMAX_EV_A = 0.015
IRC_RMS_EV_A = 0.008
IRC_SOFT_FMAX_EV_A = 0.025
IRC_SOFT_RMS_EV_A = 0.015

EPS_298 = 78.4
EPS_353 = 60.9
AUXBASIS = "def2-universal-jkfit"


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LIVE_LOG, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass
    try:
        sys.stdout.write(line)
        sys.stdout.flush()
    except (BrokenPipeError, OSError):
        pass


def _rem_s(t0: float, budget_s: float) -> float:
    return budget_s - (time.time() - t0)


def _forces_metrics(grad_ha_bohr: np.ndarray) -> Tuple[float, float]:
    forces_ev = -np.asarray(grad_ha_bohr, dtype=float) * hr.HA_PER_BOHR_TO_EV_PER_ANG
    max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
    rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))
    return max_f, rms_f


def _coords_list(symbols: Sequence[str], coords_ang: np.ndarray) -> List[List[float]]:
    c = s2.shift_to_com(symbols, coords_ang)
    return [[round(float(x), 6) for x in row] for row in c]


def _xyz_block(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    c = s2.shift_to_com(symbols, coords_ang)
    lines = [str(len(symbols)), comment]
    for s, row in zip(symbols, c):
        lines.append(f"{s:<2s} {row[0]:12.6f} {row[1]:12.6f} {row[2]:12.6f}")
    return "\n".join(lines)


def _get_spec() -> Dict[str, Any]:
    for sp in s2.reaction_specs():
        if sp["id"] == RID:
            return sp
    raise KeyError(f"{RID} not found in rung4_formose_barriers_s2.reaction_specs()")


def _load_s3_step12(spec: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    data = json.loads(S3_STEPS_JSON.read_text(encoding="utf-8"))
    matches = [h for h in data["history"] if int(h.get("step", -1)) == 12]
    if not matches:
        raise RuntimeError(f"Step 12 not found in {S3_STEPS_JSON}")
    st12 = matches[0]
    coords = np.asarray(st12["coords_ang"], dtype=float)
    assert coords.shape == (len(spec["symbols"]), 3)
    assert float(st12["max_force_eV_A"]) < 0.08, f"Unexpected step 12 maxF: {st12['max_force_eV_A']}"
    return s2.shift_to_com(spec["symbols"], coords), st12


def _h_participation(symbols: Sequence[str], mode_mw: np.ndarray) -> Dict[str, float]:
    vec = np.asarray(mode_mw, dtype=float).reshape(len(symbols), 3)
    contrib = np.sum(vec ** 2, axis=1)
    tot = float(np.sum(contrib)) or 1.0
    contrib = contrib / tot
    return {str(i): round(float(contrib[i]), 4) for i, s in enumerate(symbols) if s == "H"}


def _save_prfo_ckpt(
    spec: Dict[str, Any],
    cur: np.ndarray,
    e_ha: float,
    grad: np.ndarray,
    H_2d: np.ndarray,
    hess_exact: bool,
    dm0: Optional[np.ndarray],
    prev_mode: np.ndarray,
    trust_A: float,
    history: List[Dict[str, Any]],
    n_exact: int,
    avg_grad_s: float,
    t_hess_s: Optional[float],
) -> None:
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_PKL, "wb") as fh:
        pickle.dump(
            {
                "id": RID,
                "coords_ang": cur,
                "energy_ha": float(e_ha),
                "grad_ha_bohr": grad,
                "hessian_ha_bohr2": H_2d,
                "hess_exact": bool(hess_exact),
                "dm0": dm0,
                "prev_mode_mw": prev_mode,
                "trust_A": float(trust_A),
                "n_exact_hess": int(n_exact),
                "avg_grad_s": float(avg_grad_s),
                "t_hess_s": t_hess_s,
                "history": history,
            },
            fh,
        )
    s2._save_json(
        STEPS_JSON,
        {
            "id": RID,
            "source_seed": "results/rung4_self_copying_loop/checkpoints/s3_prfo_TS_F1_enol_w1_steps.json#step=12",
            "xc": s2.XC,
            "opt_basis": spec["opt_basis"],
            "auxbasis": AUXBASIS,
            "solvent_model": s2.SOLVENT_MODEL,
            "eps": EPS_298,
            "grid_level": s2.OPT_GRID_LEVEL,
            "lebedev_order": s2.LEBEDEV_ORDER,
            "symmetry": False,
            "n_exact_hess": int(n_exact),
            "last_hess_wall_s": round(float(t_hess_s), 2) if t_hess_s is not None else None,
            "latest_coords_ang": _coords_list(spec["symbols"], cur),
            "latest_key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
            "history": history,
        },
    )


def _package_stationary(
    label: str,
    symbols: Sequence[str],
    cur: np.ndarray,
    e_ha: float,
    grad: np.ndarray,
    H_2d: np.ndarray,
    mf: Any,
    spec: Dict[str, Any],
    n_steps: int,
    n_exact: int,
    converged: bool,
    wall_s: float,
    is_ts: bool = False,
) -> Dict[str, Any]:
    masses = hr.get_masses_amu(symbols)
    cur_com = s2.shift_to_com(symbols, cur)
    ha = hr.harmonic_analysis(symbols, cur_com, H_2d, masses_amu=masses)
    max_f, rms_f = _forces_metrics(grad)
    dip_com = s2.com_dipole_debye(mf, symbols, cur_com, spec["charge"])
    imag_freq = float(ha["freqs_cm1"][0])
    ts_verified = bool(
        is_ts
        and converged
        and max_f <= RUBRIC_FMAX_EV_A
        and ha["n_imag"] == 1
        and imag_freq <= IMAG_CEILING_CM1
    )
    res = {
        "label": label,
        "symbols": list(symbols),
        "coords_ang": cur_com,
        "energy_ha": float(e_ha),
        "charge": int(spec["charge"]),
        "spin": int(spec["spin"]),
        "xc": s2.XC,
        "basis": spec["opt_basis"],
        "solvent_model": s2.SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(s2.OPT_GRID_LEVEL),
        "lebedev_order": int(s2.LEBEDEV_ORDER),
        "converged": bool(converged),
        "ts_verified": ts_verified,
        "n_steps": int(n_steps),
        "n_exact_hessians": int(n_exact),
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_debye": dip_com,
        "dipole_com_debye": dip_com,
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": ha["freqs_cm1"],
        "imag_freq_cm1": imag_freq,
        "n_imag": int(ha["n_imag"]),
        "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "imag_mode_mw": ha["modes_mw"][:, 0],
        "imag_mode_cart": ha["modes_cart"][:, 0],
        "h_imag_participation": {int(k): float(v) for k, v in _h_participation(symbols, ha["modes_mw"][:, 0]).items()},
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "wall_s": round(wall_s, 2),
    }
    s2.assert_mode_count(res, label)
    return res


def _compute_sp_eps(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    spin: int,
    *,
    solvent_model: Optional[str] = s2.SOLVENT_MODEL,
    eps: float = EPS_298,
    grid_level: int = s2.SP_GRID_LEVEL,
    lebedev_order: int = s2.LEBEDEV_ORDER,
) -> Dict[str, Any]:
    t0 = time.time()
    c_com = s2.shift_to_com(symbols, coords_ang)
    mf = s2._build_pyscf_mf_s2(
        symbols, c_com, xc=s2.XC, basis=basis, charge=charge, spin=spin,
        solvent_model=solvent_model, eps=eps, conv_tol=s2.CONV_TOL,
        grid_level=grid_level, lebedev_order=lebedev_order,
    )
    if not mf.converged:
        raise RuntimeError(f"SP {s2.XC}/{basis} (sm={solvent_model}, eps={eps}) failed to converge.")
    dip_com = s2.com_dipole_debye(mf, symbols, c_com, charge)
    return {
        "energy_ha": float(mf.e_tot),
        "basis": basis,
        "xc": s2.XC,
        "grid_level": int(grid_level),
        "lebedev_order": int(lebedev_order),
        "solvent_model": solvent_model or "gas",
        "eps": float(eps) if solvent_model else None,
        "dipole_com_debye": round(dip_com, 4),
        "df_auxbasis": AUXBASIS,
        "wall_s": round(time.time() - t0, 2),
    }


def _gas_dft_energy(
    atom_spec: List[Tuple[str, Tuple[float, float, float]]],
    basis_spec: Any,
    basis_name: str,
    grid_level: int,
) -> float:
    mol = gto.Mole()
    mol.atom = atom_spec
    mol.basis = basis_spec
    mol.charge = 0
    mol.spin = 0
    mol.symmetry = False
    mol.unit = "Angstrom"
    mol.verbose = 0
    mol.build()
    mf = dft.RKS(mol).density_fit(auxbasis=AUXBASIS)
    mf.xc = s2.XC
    mf.grids.level = int(grid_level)
    mf.conv_tol = s2.CONV_TOL
    mf.max_cycle = 140
    mf.verbose = 0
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
    if not mf.converged:
        raise RuntimeError(f"Gas BSSE SCF failed at {basis_name}")
    return float(mf.e_tot)


def run_boys_bernardi_bsse(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    grid_level: int,
) -> Dict[str, Any]:
    """
    Gas-phase Boys-Bernardi counterpoise BSSE between neutral closed-shell fragments:
      Fragment A: indices 0..7 (glycolaldehyde moiety C2H4O2, 32 e-, q=0, spin=0)
      Fragment B: indices 8..10 (bridging H2O moiety, 10 e-, q=0, spin=0)
    Note: At the TS, H2a(5) is partially transferred to Ow(8) and Hw1(9) to O1(1), so
    assigning (0..7) and (8..10) preserves neutral closed-shell fragment counts strictly.
    """
    t0 = time.time()
    c = s2.shift_to_com(symbols, coords_ang)
    idx_a = list(range(8))
    idx_b = [8, 9, 10]
    atom_a = [(symbols[i], tuple(float(x) for x in c[i])) for i in idx_a]
    atom_b = [(symbols[i], tuple(float(x) for x in c[i])) for i in idx_b]
    ghost_a = [(f"X-{symbols[i]}", tuple(float(x) for x in c[i])) for i in idx_a]
    ghost_b = [(f"X-{symbols[i]}", tuple(float(x) for x in c[i])) for i in idx_b]
    bdict = {s: basis for s in ("C", "O", "H", "X-C", "X-O", "X-H")}

    e_ab = _gas_dft_energy(atom_a + atom_b, basis, f"{basis}_AB", grid_level)
    e_a_alone = _gas_dft_energy(atom_a, basis, f"{basis}_A", grid_level)
    e_b_alone = _gas_dft_energy(atom_b, basis, f"{basis}_B", grid_level)
    e_a_ghost = _gas_dft_energy(atom_a + ghost_b, bdict, f"{basis}_A_ghostB", grid_level)
    e_b_ghost = _gas_dft_energy(atom_b + ghost_a, bdict, f"{basis}_B_ghostA", grid_level)

    bsse_a_ha = e_a_alone - e_a_ghost
    bsse_b_ha = e_b_alone - e_b_ghost
    bsse_ha = bsse_a_ha + bsse_b_ha
    e_int_raw_kcal = (e_ab - e_a_alone - e_b_alone) * hr.HA_TO_KCAL_MOL
    bsse_kcal = bsse_ha * hr.HA_TO_KCAL_MOL
    e_int_cp_kcal = e_int_raw_kcal + bsse_kcal
    return {
        "basis": basis,
        "grid_level": int(grid_level),
        "phase": "gas",
        "fragment_A_indices": idx_a,
        "fragment_B_indices": idx_b,
        "E_AB_ha": round(e_ab, 9),
        "E_A_alone_ha": round(e_a_alone, 9),
        "E_B_alone_ha": round(e_b_alone, 9),
        "E_A_ghostB_ha": round(e_a_ghost, 9),
        "E_B_ghostA_ha": round(e_b_ghost, 9),
        "BSSE_A_kcal_mol": round(bsse_a_ha * hr.HA_TO_KCAL_MOL, 4),
        "BSSE_B_kcal_mol": round(bsse_b_ha * hr.HA_TO_KCAL_MOL, 4),
        "BSSE_total_kcal_mol": round(bsse_kcal, 4),
        "E_int_raw_kcal_mol": round(e_int_raw_kcal, 4),
        "E_int_CP_corrected_kcal_mol": round(e_int_cp_kcal, 4),
        "wall_s": round(time.time() - t0, 2),
    }


def _load_monomers_matched(t0: float, budget_s: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Compute matched SP energies (SVP/g2/l17, TZVP/g3/l17 at eps=78.4, eps=60.9, and gas)
    on Sprint 1 monomer_glycolaldehyde.json & monomer_H2O.json geometries.
    """
    monomers_sp: Dict[str, Any] = {}
    monomers_for_kin: Dict[str, Any] = {}
    m_specs = s2.monomer_specs()
    for nm, path in (("glycolaldehyde", MON_GA_JSON), ("H2O", MON_H2O_JSON)):
        if not path.exists() or _rem_s(t0, budget_s) < 35.0:
            continue
        jd = json.loads(path.read_text(encoding="utf-8"))
        syms = jd["symbols"]
        coords = s2.shift_to_com(syms, np.asarray(jd["coords_ang"], dtype=float))
        svp_78 = _compute_sp_eps(syms, coords, "def2-SVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=2)
        tzvp_78 = _compute_sp_eps(syms, coords, "def2-TZVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3)
        svp_60 = _compute_sp_eps(syms, coords, "def2-SVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=2)
        tzvp_60 = _compute_sp_eps(syms, coords, "def2-TZVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=3)
        svp_gas = _compute_sp_eps(syms, coords, "def2-SVP", 0, 0, solvent_model=None, grid_level=2)
        tzvp_gas = _compute_sp_eps(syms, coords, "def2-TZVP", 0, 0, solvent_model=None, grid_level=3)
        monomers_sp[nm] = {
            "source_geom": str(path.relative_to(REPO_ROOT)),
            "source_opt_note": "Sprint 1 def2-SVP g=3 leb=11 geometry/freqs reused with fresh g=2/g=3 leb=17 SPs",
            "symbols": syms,
            "sigma": int(jd.get("sigma", m_specs[nm]["sigma"])),
            "freqs_cm1_s1": jd["freqs_cm1"],
            "n_imag_s1": int(jd["n_imag"]),
            "svp_eps78p4": svp_78,
            "tzvp_eps78p4": tzvp_78,
            "svp_eps60p9": svp_60,
            "tzvp_eps60p9": tzvp_60,
            "svp_gas": svp_gas,
            "tzvp_gas": tzvp_gas,
        }
        # Build lightweight object compatible with s2.compute_kinetics_bundle if needed
        pkl_path = CKPT_DIR / "_pkl" / f"monomer_{nm}.pkl"
        if pkl_path.exists():
            with open(pkl_path, "rb") as fh:
                res_m, _, _ = pickle.load(fh)
            res_m["coords_ang"] = coords
            res_m["energy_ha"] = svp_78["energy_ha"]
            res_m["grid_level"] = 2
            res_m["lebedev_order"] = 17
            res_m["dipole_com_debye"] = svp_78["dipole_com_debye"]
            monomers_for_kin[nm] = {"res": res_m, "sp": tzvp_78, "sigma": int(m_specs[nm]["sigma"])}
    return monomers_sp, monomers_for_kin


def _sep_barriers_summary(
    ts_sp_bundle: Dict[str, Any],
    monomers_sp: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if "glycolaldehyde" not in monomers_sp or "H2O" not in monomers_sp:
        return None
    ga = monomers_sp["glycolaldehyde"]
    w = monomers_sp["H2O"]
    out: Dict[str, Any] = {}
    for key in ("svp_eps78p4", "tzvp_eps78p4", "svp_eps60p9", "tzvp_eps60p9", "svp_gas", "tzvp_gas"):
        de_ha = ts_sp_bundle[key]["energy_ha"] - ga[key]["energy_ha"] - w[key]["energy_ha"]
        out[f"dE_el_sep_{key}_kcal_mol"] = round(de_ha * hr.HA_TO_KCAL_MOL, 4)
    out["shift_tzvp_minus_svp_eps78p4_kcal_mol"] = round(
        out["dE_el_sep_tzvp_eps78p4_kcal_mol"] - out["dE_el_sep_svp_eps78p4_kcal_mol"], 4
    )
    out["shift_eps60p9_minus_eps78p4_svp_kcal_mol"] = round(
        out["dE_el_sep_svp_eps60p9_kcal_mol"] - out["dE_el_sep_svp_eps78p4_kcal_mol"], 4
    )
    out["shift_eps60p9_minus_eps78p4_tzvp_kcal_mol"] = round(
        out["dE_el_sep_tzvp_eps60p9_kcal_mol"] - out["dE_el_sep_tzvp_eps78p4_kcal_mol"], 4
    )
    out["shift_tzvp_minus_svp_gas_kcal_mol"] = round(
        out["dE_el_sep_tzvp_gas_kcal_mol"] - out["dE_el_sep_svp_gas_kcal_mol"], 4
    )
    # Also compute RRHO dG‡_1M and pseudo-55.5 M using TS freqs + S1 monomer freqs (explicitly disclosed!)
    return out


def _bfgs_downhill_branch(
    sign_label: str,
    start_coords: np.ndarray,
    spec: Dict[str, Any],
    t0: float,
    budget_s: float,
    est_hess_s: float,
    max_steps: int = 45,
) -> Dict[str, Any]:
    traj_json = CKPT_DIR / f"exp22_f1_enol_w1_irc_{sign_label}_traj.json"
    br_pkl = PKL_DIR / f"exp22_f1_enol_w1_irc_{sign_label}.pkl"
    symbols = spec["symbols"]
    t_b = time.time()
    cur = s2.shift_to_com(symbols, start_coords)
    with s2._s2_env():
        e_ha, grad, mf = hr.compute_energy_grad(
            symbols, cur, xc=s2.XC, basis=spec["opt_basis"], charge=spec["charge"], spin=spec["spin"],
            solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
            grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER,
        )
    dm0 = mf.make_rdm1()
    max_f, rms_f = _forces_metrics(grad)
    frames: List[Dict[str, Any]] = [{
        "coords_ang": cur.copy(),
        "energy_ha": float(e_ha),
        "max_force_eV_A": float(f"{max_f:.4e}"),
    }]
    n3 = 3 * len(symbols)
    H_inv = np.eye(n3, dtype=float) * 2.8
    converged = False
    cutoff_reason: Optional[str] = None
    # Leave enough headroom for endpoint Hessian
    min_step_reserve = max(est_hess_s + 20.0, 95.0)
    # Use a softer force threshold only if we run close to reserve
    stall_count = 0
    best_f = max_f

    for step in range(1, max_steps + 1):
        max_f, rms_f = _forces_metrics(grad)
        if max_f <= IRC_FMAX_EV_A and rms_f <= IRC_RMS_EV_A:
            converged = True
            break
        if _rem_s(t0, budget_s) < min_step_reserve:
            if max_f <= IRC_SOFT_FMAX_EV_A and rms_f <= IRC_SOFT_RMS_EV_A:
                _log(f"[IRC {sign_label}] near budget reserve with maxF={max_f:.4f} <= {IRC_SOFT_FMAX_EV_A}; running endpoint Hessian")
                converged = True
                break
            cutoff_reason = f"Stopped IRC {sign_label} at step {step-1} (maxF={max_f:.4f}, rmsF={rms_f:.4f}) to protect Hessian budget."
            break

        maxstep_A = 0.055 if step <= 8 else 0.14
        g_flat = grad.reshape(-1)
        p_bohr = -(H_inv @ g_flat)
        p_ang = (p_bohr / hr.ANG_TO_BOHR).reshape(len(symbols), 3)
        if float(np.dot(p_bohr, g_flat)) >= 0.0:
            H_inv = np.eye(n3, dtype=float) * 2.8
            p_bohr = -(H_inv @ g_flat)
            p_ang = (p_bohr / hr.ANG_TO_BOHR).reshape(len(symbols), 3)
        p_max = float(np.max(np.linalg.norm(p_ang, axis=1)))
        if p_max > maxstep_A:
            p_ang = p_ang * (maxstep_A / p_max)

        accepted = False
        scale = 1.0
        for _ in range(5):
            cand = s2.shift_to_com(symbols, cur + scale * p_ang)
            try:
                s2.check_min_distance(symbols, cand, f"irc_{sign_label}_{step}")
                with s2._s2_env():
                    e_new, g_new, mf_new = hr.compute_energy_grad(
                        symbols, cand, xc=s2.XC, basis=spec["opt_basis"], charge=spec["charge"], spin=spec["spin"],
                        solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                        grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, dm0=dm0,
                    )
            except (RuntimeError, ValueError):
                scale *= 0.5
                continue
            if e_new <= e_ha + 2.5e-4:
                accepted = True
                break
            scale *= 0.5
            if _rem_s(t0, budget_s) < 40.0:
                break

        if not accepted:
            if max_f <= IRC_SOFT_FMAX_EV_A and rms_f <= IRC_SOFT_RMS_EV_A:
                _log(f"[IRC {sign_label}] backtracking stalled at maxF={max_f:.4f} <= soft thresh; testing endpoint Hessian")
                converged = True
                break
            cutoff_reason = f"IRC {sign_label} backtracking stopped at step {step} (maxF={max_f:.4f})."
            break

        s_vec = ((cand - cur) * hr.ANG_TO_BOHR).reshape(-1)
        y_vec = (g_new - grad).reshape(-1)
        sy = float(np.dot(s_vec, y_vec))
        if sy > 1e-8:
            rho = 1.0 / sy
            I = np.eye(n3, dtype=float)
            V = I - rho * np.outer(s_vec, y_vec)
            H_inv = V @ H_inv @ V.T + rho * np.outer(s_vec, s_vec)
        else:
            H_inv = np.eye(n3, dtype=float) * 2.8

        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        max_f, rms_f = _forces_metrics(grad)
        if max_f < best_f - 1e-4:
            best_f = max_f
            stall_count = 0
        else:
            stall_count += 1
        if stall_count >= 6 and max_f <= IRC_SOFT_FMAX_EV_A:
            converged = True
            break
        frames.append({
            "coords_ang": cur.copy(),
            "energy_ha": float(e_ha),
            "max_force_eV_A": float(f"{max_f:.4e}"),
        })
        if step % 2 == 0 or step == 1:
            s2._save_json(
                traj_json,
                {
                    "id": RID,
                    "branch": sign_label,
                    "n_frames": len(frames),
                    "converged": converged,
                    "latest_energy_ha": round(float(e_ha), 9),
                    "latest_max_force_eV_A": float(f"{max_f:.4e}"),
                    "latest_rms_force_eV_A": float(f"{rms_f:.4e}"),
                    "latest_key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
                    "frames": [
                        {
                            "step": i,
                            "energy_ha": round(float(fr["energy_ha"]), 9),
                            "max_force_eV_A": fr["max_force_eV_A"],
                            "coords_ang": _coords_list(symbols, fr["coords_ang"]),
                        }
                        for i, fr in enumerate(frames)
                    ],
                },
            )
            _log(
                f"  [IRC {sign_label}#{step}] E={e_ha:.7f} maxF={max_f:.4f} rmsF={rms_f:.4f} "
                f"d={s2.pair_distances(cur, spec['key_pairs'])} rem={_rem_s(t0, budget_s):.0f}s"
            )

    endpoint_res: Optional[Dict[str, Any]] = None
    hess_verified = False
    if converged and _rem_s(t0, budget_s) >= max(est_hess_s * 0.70, 55.0):
        _log(f"[IRC {sign_label}] converged (maxF={_forces_metrics(grad)[0]:.4f}); running exact endpoint Hessian...")
        th = time.time()
        with s2._s2_env():
            e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                symbols, cur, xc=s2.XC, basis=spec["opt_basis"], charge=spec["charge"], spin=spec["spin"],
                solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, mf=mf, dm0=dm0,
            )
        H_2d = hr.hess_4d_to_2d(hess)
        endpoint_res = _package_stationary(
            f"exp22_{RID}_{sign_label}", symbols, cur, e_ha, grad, H_2d, mf, spec,
            n_steps=len(frames) - 1, n_exact=1, converged=True, wall_s=time.time() - t_b, is_ts=False,
        )
        hess_verified = True
        _log(
            f"[IRC {sign_label}] Hessian DONE ({time.time()-th:.1f}s) "
            f"N_imag={endpoint_res['n_imag']} min_f={endpoint_res['freqs_cm1'][0]:.1f} cm-1"
        )
    elif converged:
        cutoff_reason = (
            f"IRC {sign_label} converged (maxF={_forces_metrics(grad)[0]:.4f}) "
            f"but deferred endpoint Hessian (rem={_rem_s(t0, budget_s):.0f}s)."
        )
        _log(f"[IRC {sign_label}] {cutoff_reason}")

    s2._save_json(
        traj_json,
        {
            "id": RID,
            "branch": sign_label,
            "n_frames": len(frames),
            "converged": converged,
            "hess_verified": hess_verified,
            "latest_energy_ha": round(float(e_ha), 9),
            "latest_max_force_eV_A": float(f"{_forces_metrics(grad)[0]:.4e}"),
            "latest_rms_force_eV_A": float(f"{_forces_metrics(grad)[1]:.4e}"),
            "latest_key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
            "cutoff_reason": cutoff_reason,
            "frames": [
                {
                    "step": i,
                    "energy_ha": round(float(fr["energy_ha"]), 9),
                    "max_force_eV_A": fr["max_force_eV_A"],
                    "coords_ang": _coords_list(symbols, fr["coords_ang"]),
                }
                for i, fr in enumerate(frames)
            ],
        },
    )
    out = {
        "sign": sign_label,
        "converged": bool(converged),
        "hess_verified": bool(hess_verified),
        "endpoint": endpoint_res,
        "last_coords_ang": cur,
        "last_energy_ha": float(e_ha),
        "last_max_force_eV_A": float(f"{_forces_metrics(grad)[0]:.4e}"),
        "frames": frames,
        "cutoff_reason": cutoff_reason,
        "wall_s": round(time.time() - t_b, 2),
    }
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    with open(br_pkl, "wb") as fh:
        pickle.dump(out, fh)
    return out


def _assemble_path_frames(
    r_branch: List[Dict[str, Any]],
    ts_coords: np.ndarray,
    ts_energy_ha: float,
    p_branch: List[Dict[str, Any]],
    e_ref_ha: float,
    target_n: int = 15,
) -> List[Dict[str, Any]]:
    rev_r = list(reversed(r_branch))
    half_n = target_n // 2
    r_sub = hr._resample_frames(rev_r + [{"coords_ang": ts_coords, "energy_ha": ts_energy_ha}], half_n + 1)[:-1]
    p_sub = hr._resample_frames([{"coords_ang": ts_coords, "energy_ha": ts_energy_ha}] + p_branch, half_n + 1)[1:]
    raw_path = r_sub + [{"coords_ang": ts_coords.copy(), "energy_ha": float(ts_energy_ha)}] + p_sub
    aligned = [raw_path[0]["coords_ang"].copy()]
    for fr in raw_path[1:]:
        al, _ = hr.kabsch_align(fr["coords_ang"], aligned[-1])
        aligned.append(al)
    n_tot = len(raw_path)
    out = []
    for i, (fr, c_al) in enumerate(zip(raw_path, aligned)):
        label = "reactant" if i == 0 else ("TS" if i == half_n else ("product" if i == n_tot - 1 else f"path_{i}"))
        out.append({
            "frame": i,
            "label": label,
            "energy_ha": round(float(fr["energy_ha"]), 8),
            "rel_energy_kcal_mol": round((float(fr["energy_ha"]) - e_ref_ha) * hr.HA_TO_KCAL_MOL, 4),
            "coords_ang": [[round(float(x), 5) for x in row] for row in c_al],
        })
    return out


def _write_output(payload: Dict[str, Any]) -> None:
    s2._save_json(OUTPUT_JSON, payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-min", type=float, default=13.5, help="Internal soft wall-clock cutoff (minutes)")
    parser.add_argument("--max-prfo-steps", type=int, default=18)
    parser.add_argument("--skip-irc", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    budget_s = float(args.budget_min) * 60.0
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PKL_DIR.mkdir(parents=True, exist_ok=True)

    spec = _get_spec()
    symbols = spec["symbols"]
    masses = hr.get_masses_amu(symbols)
    n_elec = sum({"C": 6, "O": 8, "H": 1}[s] for s in symbols) - int(spec["charge"])
    assert len(symbols) == 11 and n_elec == 42 and spec["charge"] == 0 and spec["spin"] == 0

    _log(f"=== EXP22 SPRINT 1 [SME-3] START: {RID} (11 atoms, 42 e-, budget={args.budget_min:.1f} min, 1 core) ===")
    cur, st12 = _load_s3_step12(spec)
    mode_hint_mw = s2.build_mode_hint_mw(symbols, cur, spec["mode_break"], spec["mode_form"])
    _log(
        f"Loaded s3 Step 12: E_s3={st12['energy_ha']:.9f} maxF_s3={st12['max_force_eV_A']:.4f} "
        f"d={s2.pair_distances(cur, spec['key_pairs'])}"
    )

    # ------------------------------------------------------------------
    # Phase 1: Exact DF-B3LYP/def2-SVP IEF-PCM(eps=78.4) Hessian @ Step 12
    # ------------------------------------------------------------------
    t_h0 = time.time()
    _log("[PHASE 1] Running exact analytical DF-B3LYP/def2-SVP IEF-PCM(eps=78.4, g=2, leb=17) Hessian at Step 12...")
    with s2._s2_env():
        e_ha, grad, hess, mf = hr.compute_analytical_hessian(
            symbols, cur, xc=s2.XC, basis=spec["opt_basis"], charge=spec["charge"], spin=spec["spin"],
            solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
            grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER,
        )
    t_hess_s = time.time() - t_h0
    H_2d = hr.hess_4d_to_2d(hess)
    hess_exact = True
    n_exact = 1
    dm0 = mf.make_rdm1()
    ha0 = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
    overlaps0 = [abs(float(np.dot(ha0["modes_mw"][:, i], mode_hint_mw))) for i in range(min(3, ha0["modes_mw"].shape[1]))]
    best_idx0 = int(np.argmax(overlaps0))
    prev_mode = ha0["modes_mw"][:, best_idx0].copy()
    max_f0, rms_f0 = _forces_metrics(grad)
    h_part0 = _h_participation(symbols, ha0["modes_mw"][:, 0])
    avg_grad_s = max(8.0, t_hess_s / 14.0)

    history: List[Dict[str, Any]] = [{
        "step": 0,
        "label": "exact_hess_at_s3_step12",
        "energy_ha": round(float(e_ha), 9),
        "max_force_eV_A": float(f"{max_f0:.4e}"),
        "rms_force_eV_A": float(f"{rms_f0:.4e}"),
        "trust_A": round(INIT_TRUST_A, 4),
        "n_imag": int(ha0["n_imag"]),
        "freqs_low3_cm1": [round(float(f), 2) for f in ha0["freqs_cm1"][:3]],
        "mode_overlap_vs_relay_hint": [round(x, 4) for x in overlaps0],
        "h_imag_participation_mode0": h_part0,
        "exact_hess": True,
        "key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
        "coords_ang": _coords_list(symbols, cur),
        "step_wall_s": round(t_hess_s, 2),
    }]
    trust_A = INIT_TRUST_A
    _save_prfo_ckpt(spec, cur, e_ha, grad, H_2d, True, dm0, prev_mode, trust_A, history, n_exact, avg_grad_s, t_hess_s)
    _log(
        f"[PHASE 1 DONE] dt={t_hess_s:.1f}s E={e_ha:.8f} maxF={max_f0:.4f} rmsF={rms_f0:.4f} "
        f"N_imag={ha0['n_imag']} low3={[round(f,1) for f in ha0['freqs_cm1'][:3]]} "
        f"ov_hint={[round(x,3) for x in overlaps0]} H_part={h_part0}"
    )

    # ------------------------------------------------------------------
    # Phase 2: Damped P-RFO refinement with exact final Hessian check
    # ------------------------------------------------------------------
    converged = False
    conv_tier = "not_converged"
    steps_since_exact = 0
    grad_times: List[float] = []
    cutoff_reason: Optional[str] = None
    step_num = 1
    exact_at_current = True
    n_rejects_consec = 0

    while step_num <= args.max_prfo_steps:
        max_f, rms_f = _forces_metrics(grad)
        ha_cur = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses) if exact_at_current else None
        is_tight = (max_f <= TIGHT_FMAX_EV_A and rms_f <= TIGHT_RMS_EV_A)
        is_accept = (max_f <= ACCEPT_FMAX_EV_A and rms_f <= 0.015 and step_num >= 3)

        if is_tight or (is_accept and (n_rejects_consec >= 2 or steps_since_exact >= 7 or _rem_s(t0, budget_s) < t_hess_s + 180.0)):
            if not exact_at_current:
                if _rem_s(t0, budget_s) < t_hess_s * 0.75 + 25.0:
                    cutoff_reason = f"Forces reached maxF={max_f:.4f} at step {step_num-1}, but rem={_rem_s(t0, budget_s):.0f}s too tight for final Hessian."
                    break
                _log(f"[PHASE 2] Forces converged (maxF={max_f:.4f}, rmsF={rms_f:.4f}); running exact verification Hessian #{n_exact+1}...")
                th = time.time()
                with s2._s2_env():
                    e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                        symbols, cur, xc=s2.XC, basis=spec["opt_basis"], charge=spec["charge"], spin=spec["spin"],
                        solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                        grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, mf=mf, dm0=dm0,
                    )
                t_hess_s = time.time() - th
                H_2d = hr.hess_4d_to_2d(hess)
                n_exact += 1
                exact_at_current = True
                steps_since_exact = 0
                dm0 = mf.make_rdm1()
                max_f, rms_f = _forces_metrics(grad)
                ha_cur = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
                ov_h = abs(float(np.dot(ha_cur["modes_mw"][:, 0], mode_hint_mw)))
                hp = _h_participation(symbols, ha_cur["modes_mw"][:, 0])
                history.append({
                    "step": int(step_num),
                    "label": f"exact_hess_verify_{n_exact}",
                    "energy_ha": round(float(e_ha), 9),
                    "max_force_eV_A": float(f"{max_f:.4e}"),
                    "rms_force_eV_A": float(f"{rms_f:.4e}"),
                    "trust_A": round(trust_A, 4),
                    "n_imag": int(ha_cur["n_imag"]),
                    "freqs_low3_cm1": [round(float(f), 2) for f in ha_cur["freqs_cm1"][:3]],
                    "mode_overlap_vs_relay_hint": round(ov_h, 4),
                    "h_imag_participation_mode0": hp,
                    "exact_hess": True,
                    "key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
                    "coords_ang": _coords_list(symbols, cur),
                    "step_wall_s": round(t_hess_s, 2),
                })
                _save_prfo_ckpt(spec, cur, e_ha, grad, H_2d, True, dm0, ha_cur["modes_mw"][:, 0], trust_A, history, n_exact, avg_grad_s, t_hess_s)
                _log(
                    f"[EXACT HESS #{n_exact}] dt={t_hess_s:.1f}s maxF={max_f:.4f} rmsF={rms_f:.4f} "
                    f"N_imag={ha_cur['n_imag']} nu*={ha_cur['freqs_cm1'][0]:.2f} ov_hint={ov_h:.3f} H_part={hp}"
                )
                step_num += 1

            if (
                ha_cur is not None
                and ha_cur["n_imag"] == 1
                and float(ha_cur["freqs_cm1"][0]) <= IMAG_CEILING_CM1
                and max_f <= RUBRIC_FMAX_EV_A
            ):
                converged = True
                if max_f <= TIGHT_FMAX_EV_A and rms_f <= TIGHT_RMS_EV_A:
                    conv_tier = "tight_0p008"
                elif max_f <= ACCEPT_FMAX_EV_A:
                    conv_tier = "accepted_0p025"
                else:
                    conv_tier = "accepted_0p030"
                prev_mode = ha_cur["modes_mw"][:, 0].copy()
                break
            elif _rem_s(t0, budget_s) < t_hess_s + 90.0:
                cutoff_reason = f"Exact Hessian #{n_exact} gave N_imag={ha_cur['n_imag']}, maxF={max_f:.4f}; insufficient budget for another round."
                break
            else:
                prev_mode = ha_cur["modes_mw"][:, 0].copy()
                trust_A = min(trust_A, 0.030)
                n_rejects_consec = 0

        # Refresh exact Hessian if Bofill drifts (e.g. >= 5 steps and maxF > 0.025)
        if not exact_at_current and steps_since_exact >= 5 and max_f > ACCEPT_FMAX_EV_A and _rem_s(t0, budget_s) >= 2.2 * t_hess_s + 60.0:
            _log(f"[PHASE 2] Refreshing exact Hessian after {steps_since_exact} Bofill steps (maxF={max_f:.4f})...")
            th = time.time()
            with s2._s2_env():
                e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                    symbols, cur, xc=s2.XC, basis=spec["opt_basis"], charge=spec["charge"], spin=spec["spin"],
                    solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                    grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, mf=mf, dm0=dm0,
                )
            t_hess_s = time.time() - th
            H_2d = hr.hess_4d_to_2d(hess)
            n_exact += 1
            exact_at_current = True
            steps_since_exact = 0
            n_rejects_consec = 0
            dm0 = mf.make_rdm1()
            ha_r = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
            ovs_r = [abs(float(np.dot(ha_r["modes_mw"][:, i], prev_mode))) for i in range(min(3, ha_r["modes_mw"].shape[1]))]
            prev_mode = ha_r["modes_mw"][:, int(np.argmax(ovs_r))].copy()
            max_f, rms_f = _forces_metrics(grad)
            _log(
                f"[EXACT HESS REFRESH #{n_exact}] dt={t_hess_s:.1f}s maxF={max_f:.4f} rmsF={rms_f:.4f} "
                f"N_imag={ha_r['n_imag']} low3={[round(f,1) for f in ha_r['freqs_cm1'][:3]]}"
            )
            continue

        # Reserve time for mandatory final exact Hessian
        if not exact_at_current and _rem_s(t0, budget_s) <= t_hess_s + 50.0:
            cutoff_reason = f"Stopped P-RFO at step {step_num-1} (maxF={max_f:.4f}) to reserve time for final exact Hessian."
            _log(f"[PHASE 2] {cutoff_reason}")
            break

        dx_ang, chosen_mode, chosen_idx, overlap, n_neg = hr.prfo_step(
            symbols, cur, grad, H_2d, masses, prev_mode_mw=prev_mode, max_step_A=trust_A
        )
        disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
        if disp < 1e-6:
            cutoff_reason = f"P-RFO step collapsed (disp={disp:.2e} A)."
            break

        cand = s2.shift_to_com(symbols, cur + dx_ang)
        tg = time.time()
        try:
            s2.check_min_distance(symbols, cand, f"exp22_prfo_{step_num}")
            with s2._s2_env():
                e_new, g_new, mf_new = hr.compute_energy_grad(
                    symbols, cand, xc=s2.XC, basis=spec["opt_basis"], charge=spec["charge"], spin=spec["spin"],
                    solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                    grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, dm0=dm0,
                )
        except (RuntimeError, ValueError) as exc:
            _log(f"  [prfo#{step_num}] error ({exc}); halving trust_A {trust_A:.3f} -> {max(MIN_TRUST_A, trust_A*0.5):.3f}")
            trust_A = max(MIN_TRUST_A, trust_A * 0.5)
            n_rejects_consec += 1
            if n_rejects_consec >= 4:
                cutoff_reason = f"4 consecutive step failures: {exc}"
                break
            continue
        dt_g = time.time() - tg
        grad_times.append(dt_g)
        avg_grad_s = float(np.mean(grad_times[-5:]))
        new_max_f, new_rms_f = _forces_metrics(g_new)

        # Strict damping guard so P-RFO never blows up like s3 Step 13/15!
        force_spike = (max_f < 0.15 and new_max_f > max(max_f * 1.45, 0.045)) or (new_max_f > max(max_f * 2.0, 0.35))
        e_spike = abs(e_new - e_ha) > 0.02
        if (force_spike or e_spike) and trust_A > MIN_TRUST_A + 1e-4:
            new_tr = max(MIN_TRUST_A, trust_A * 0.5)
            _log(
                f"  [prfo#{step_num}] DAMP REJECT dE={e_new-e_ha:+.6f} maxF {max_f:.4f}->{new_max_f:.4f} "
                f"disp={disp:.4f}A; trust {trust_A:.3f}->{new_tr:.3f}"
            )
            trust_A = new_tr
            n_rejects_consec += 1
            if n_rejects_consec >= 3 and not exact_at_current and _rem_s(t0, budget_s) >= 2.0 * t_hess_s + 40.0:
                _log(f"  [prfo#{step_num}] 3 damp rejects -> refreshing exact Hessian")
                steps_since_exact = 99
            elif n_rejects_consec >= 4 and max_f <= RUBRIC_FMAX_EV_A:
                _log(f"  [prfo#{step_num}] stalled at maxF={max_f:.4f} <= {RUBRIC_FMAX_EV_A}; jumping to exact verify.")
                if exact_at_current:
                    break
                steps_since_exact = 0
                is_accept = True
                # force next iteration check
                break
            continue

        # Accept step & apply damped Bofill Hessian update
        dx_bohr = (cand - cur).reshape(-1) * hr.ANG_TO_BOHR
        dg = (g_new - grad).reshape(-1)
        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        prev_mode = chosen_mode
        H_2d = hr.bofill_hessian_update(H_2d, dx_bohr, dg)
        exact_at_current = False
        steps_since_exact += 1
        n_rejects_consec = 0

        if new_max_f < max_f:
            trust_A = min(MAX_TRUST_A, trust_A * 1.15)
        else:
            trust_A = max(MIN_TRUST_A, trust_A * 0.70)

        history.append({
            "step": int(step_num),
            "label": f"prfo_{step_num}",
            "energy_ha": round(float(e_ha), 9),
            "max_force_eV_A": float(f"{new_max_f:.4e}"),
            "rms_force_eV_A": float(f"{new_rms_f:.4e}"),
            "disp_max_A": round(disp, 5),
            "trust_A": round(trust_A, 4),
            "overlap": round(float(overlap), 4),
            "chosen_mode_idx": int(chosen_idx),
            "n_neg_hess": int(n_neg),
            "exact_hess": False,
            "key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
            "coords_ang": _coords_list(symbols, cur),
            "step_wall_s": round(dt_g, 2),
        })
        _save_prfo_ckpt(spec, cur, e_ha, grad, H_2d, False, dm0, prev_mode, trust_A, history, n_exact, avg_grad_s, t_hess_s)
        _log(
            f"  [prfo#{step_num}] E={e_ha:.8f} maxF={new_max_f:.4f} rmsF={new_rms_f:.4f} "
            f"disp={disp:.4f}A ov={overlap:.3f} neg={n_neg} tr={trust_A:.3f} "
            f"d={history[-1]['key_distances_A']} dt={dt_g:.1f}s rem={_rem_s(t0, budget_s):.0f}s"
        )
        step_num += 1

    # Guarantee final exact Hessian if not already exact at current geometry
    if not exact_at_current and _rem_s(t0, budget_s) >= t_hess_s * 0.70:
        _log(f"[FINAL HESS] Running exact analytical Hessian at final geometry (rem={_rem_s(t0, budget_s):.0f}s)...")
        th = time.time()
        with s2._s2_env():
            e_ha, grad, hess, mf = hr.compute_analytical_hessian(
                symbols, cur, xc=s2.XC, basis=spec["opt_basis"], charge=spec["charge"], spin=spec["spin"],
                solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                grid_level=s2.OPT_GRID_LEVEL, lebedev_order=s2.LEBEDEV_ORDER, mf=mf, dm0=dm0,
            )
        t_hess_s = time.time() - th
        H_2d = hr.hess_4d_to_2d(hess)
        n_exact += 1
        exact_at_current = True
        dm0 = mf.make_rdm1()
        max_f, rms_f = _forces_metrics(grad)
        ha_fin = hr.harmonic_analysis(symbols, cur, H_2d, masses_amu=masses)
        ov_h = abs(float(np.dot(ha_fin["modes_mw"][:, 0], mode_hint_mw)))
        hp = _h_participation(symbols, ha_fin["modes_mw"][:, 0])
        history.append({
            "step": int(step_num),
            "label": f"final_exact_hess_{n_exact}",
            "energy_ha": round(float(e_ha), 9),
            "max_force_eV_A": float(f"{max_f:.4e}"),
            "rms_force_eV_A": float(f"{rms_f:.4e}"),
            "trust_A": round(trust_A, 4),
            "n_imag": int(ha_fin["n_imag"]),
            "freqs_low3_cm1": [round(float(f), 2) for f in ha_fin["freqs_cm1"][:3]],
            "mode_overlap_vs_relay_hint": round(ov_h, 4),
            "h_imag_participation_mode0": hp,
            "exact_hess": True,
            "key_distances_A": s2.pair_distances(cur, spec["key_pairs"]),
            "coords_ang": _coords_list(symbols, cur),
            "step_wall_s": round(t_hess_s, 2),
        })
        _save_prfo_ckpt(spec, cur, e_ha, grad, H_2d, True, dm0, ha_fin["modes_mw"][:, 0], trust_A, history, n_exact, avg_grad_s, t_hess_s)
        _log(
            f"[FINAL HESS #{n_exact}] dt={t_hess_s:.1f}s maxF={max_f:.4f} rmsF={rms_f:.4f} "
            f"N_imag={ha_fin['n_imag']} nu*={ha_fin['freqs_cm1'][0]:.2f} ov_hint={ov_h:.3f} H_part={hp}"
        )

    # Package TS result honestly
    ts_res = _package_stationary(
        f"exp22_{RID}", symbols, cur, e_ha, grad, H_2d, mf, spec,
        n_steps=len(history) - n_exact, n_exact=n_exact, converged=True,
        wall_s=time.time() - t0, is_ts=True,
    )
    if not exact_at_current:
        ts_res["ts_verified"] = False
        ts_res["converged"] = False
        conv_tier = "exact_hess_missing"
    elif (
        ts_res["max_force_eV_A"] <= RUBRIC_FMAX_EV_A
        and ts_res["n_imag"] == 1
        and ts_res["imag_freq_cm1"] <= IMAG_CEILING_CM1
    ):
        ts_res["ts_verified"] = True
        ts_res["converged"] = True
        if ts_res["max_force_eV_A"] <= TIGHT_FMAX_EV_A and ts_res["rms_force_eV_A"] <= TIGHT_RMS_EV_A:
            conv_tier = "tight_0p008"
        elif ts_res["max_force_eV_A"] <= ACCEPT_FMAX_EV_A:
            conv_tier = "accepted_0p025"
        else:
            conv_tier = "accepted_0p030"
    else:
        ts_res["ts_verified"] = False
        ts_res["converged"] = False
        conv_tier = "not_verified"

    ts_verified = bool(ts_res["ts_verified"])
    ov_hint_final = abs(float(np.dot(ts_res["imag_mode_mw"], mode_hint_mw)))
    _log(
        f"[TS SUMMARY] ts_verified={ts_verified} tier={conv_tier} N_imag={ts_res['n_imag']} "
        f"nu*={ts_res['imag_freq_cm1']:.2f} maxF={ts_res['max_force_eV_A']:.4f} rmsF={ts_res['rms_force_eV_A']:.4f} "
        f"ov_hint={ov_hint_final:.4f} E_svp={ts_res['energy_ha']:.9f}"
    )

    # ------------------------------------------------------------------
    # Phase 3: SP upgrades (TZVP, eps=60.9 @ 353.15 K, gas Boys-Bernardi BSSE)
    # ------------------------------------------------------------------
    ts_sp_bundle: Dict[str, Any] = {}
    bsse_results: Dict[str, Any] = {}
    monomers_sp: Dict[str, Any] = {}
    monomers_for_kin: Dict[str, Any] = {}
    sep_summary: Optional[Dict[str, Any]] = None
    native_ts = None

    if exact_at_current:
        native_ts = s2.pyscf_native_thermo_check(
            symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"],
            ts_res["energy_ha"], spec["charge"], spec["spin"], basis=spec["opt_basis"], T_K=s2.T_STD_K,
        )
        if _rem_s(t0, budget_s) >= 25.0:
            _log("[PHASE 3] Running TS SP suite: def2-TZVP(78.4), eps=60.9(SVP/TZVP), gas(SVP/TZVP)...")
            ts_sp_bundle["svp_eps78p4"] = {
                "energy_ha": round(float(ts_res["energy_ha"]), 9),
                "basis": "def2-SVP", "grid_level": 2, "lebedev_order": 17,
                "solvent_model": s2.SOLVENT_MODEL, "eps": EPS_298,
                "dipole_com_debye": round(float(ts_res["dipole_com_debye"]), 4),
            }
            ts_sp_bundle["tzvp_eps78p4"] = _compute_sp_eps(symbols, ts_res["coords_ang"], "def2-TZVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3)
            ts_sp_bundle["svp_eps60p9"] = _compute_sp_eps(symbols, ts_res["coords_ang"], "def2-SVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=2)
            ts_sp_bundle["tzvp_eps60p9"] = _compute_sp_eps(symbols, ts_res["coords_ang"], "def2-TZVP", 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=3)
            ts_sp_bundle["svp_gas"] = _compute_sp_eps(symbols, ts_res["coords_ang"], "def2-SVP", 0, 0, solvent_model=None, grid_level=2)
            ts_sp_bundle["tzvp_gas"] = _compute_sp_eps(symbols, ts_res["coords_ang"], "def2-TZVP", 0, 0, solvent_model=None, grid_level=3)
            _log(
                f"  TS TZVP(78.4)={ts_sp_bundle['tzvp_eps78p4']['energy_ha']:.7f} "
                f"dE(60.9-78.4)_TZVP={(ts_sp_bundle['tzvp_eps60p9']['energy_ha']-ts_sp_bundle['tzvp_eps78p4']['energy_ha'])*hr.HA_TO_KCAL_MOL:+.3f} kcal/mol"
            )
        if _rem_s(t0, budget_s) >= 60.0:
            _log("[PHASE 3] Running gas Boys-Bernardi counterpoise BSSE (SVP & TZVP)...")
            bsse_results["def2-SVP_gas"] = run_boys_bernardi_bsse(symbols, ts_res["coords_ang"], "def2-SVP", grid_level=2)
            if _rem_s(t0, budget_s) >= 60.0:
                bsse_results["def2-TZVP_gas"] = run_boys_bernardi_bsse(symbols, ts_res["coords_ang"], "def2-TZVP", grid_level=3)
            _log(f"  BSSE results: { {k: v['BSSE_total_kcal_mol'] for k, v in bsse_results.items()} }")
        if _rem_s(t0, budget_s) >= 50.0:
            _log("[PHASE 3] Running matched SP checks on glycolaldehyde + H2O monomers (S1 geoms)...")
            monomers_sp, monomers_for_kin = _load_monomers_matched(t0, budget_s)
            if len(ts_sp_bundle) == 6:
                sep_summary = _sep_barriers_summary(ts_sp_bundle, monomers_sp)
                _log(f"  Sep barriers: {sep_summary}")

        # Checkpoint TS-only immediately before IRC
        with open(TS_ONLY_PKL, "wb") as fh:
            pickle.dump((ts_res, ts_sp_bundle, bsse_results, monomers_sp, sep_summary), fh)

    sp_ts = ts_sp_bundle.get("tzvp_eps78p4")
    imag_mode_cart_list = [round(float(x), 6) for x in ts_res["imag_mode_cart"]]
    imag_mode_mw_list = [round(float(x), 6) for x in ts_res["imag_mode_mw"]]
    ts_xyz = _xyz_block(
        symbols, ts_res["coords_ang"],
        f"TS_F1_enol_w1 exp22_s1 DF-B3LYP/def2-SVP IEF-PCM(78.4) nu*={ts_res['imag_freq_cm1']:.2f}cm-1 E={ts_res['energy_ha']:.8f}",
    )

    # Save partial TS output right away before spending remaining minutes on IRC
    def _build_payload(
        irc_verified: bool,
        irc_connected: bool,
        irc_block: Dict[str, Any],
        r_res: Any = None,
        p_res: Any = None,
        sp_r: Any = None,
        sp_p: Any = None,
        eps60_rc_ts_pc: Any = None,
        balance: Any = None,
        native_xcheck: Any = None,
        kinetics: Any = None,
    ) -> Dict[str, Any]:
        if ts_verified and irc_verified:
            status = "VERIFIED"
        elif ts_verified:
            status = "TS_VERIFIED_IRC_PENDING"
        elif exact_at_current:
            status = "TS_EXACT_HESS_COMPLETED_NOT_VERIFIED"
        else:
            status = "PRFO_PARTIAL_CHECKPOINT_SAVED"
        kd: Dict[str, Any] = {"ts": s2.pair_distances(ts_res["coords_ang"], spec["key_pairs"])}
        if r_res is not None:
            kd["reactant"] = s2.pair_distances(r_res["coords_ang"], spec["key_pairs"])
        if p_res is not None:
            kd["product"] = s2.pair_distances(p_res["coords_ang"], spec["key_pairs"])
        return {
            "schema_version": "4.0",
            "cycle_id": "exp22_rung4_self_copying_loop_marathon",
            "rung": 4,
            "sprint": 1,
            "expert_id": "prebiotic_tar_chemist",
            "id": RID,
            "title": spec["title"],
            "equation": spec["equation"],
            "status": status,
            "ts_verified": ts_verified,
            "ts_convergence_tier": conv_tier,
            "irc_verified": irc_verified,
            "irc_connected": irc_connected,
            "n_atoms": len(symbols),
            "n_electrons": n_elec,
            "charge": int(spec["charge"]),
            "spin": int(spec["spin"]),
            "source_seed": "results/rung4_self_copying_loop/checkpoints/s3_prfo_TS_F1_enol_w1_steps.json#step=12",
            "level_of_theory": {
                "opt_hess_irc": f"DF-{s2.XC}/{spec['opt_basis']} + {s2.SOLVENT_MODEL}(eps={EPS_298}, lebedev_order={s2.LEBEDEV_ORDER}, grid_level={s2.OPT_GRID_LEVEL})",
                "sp_upgrade": f"DF-{s2.XC}/{spec['sp_basis']} + {s2.SOLVENT_MODEL}(eps={EPS_298}, lebedev_order={s2.LEBEDEV_ORDER}, grid_level={s2.SP_GRID_LEVEL})",
                "eps_353K_check": f"DF-{s2.XC}/def2-SVP & def2-TZVP + {s2.SOLVENT_MODEL}(eps={EPS_353}, lebedev_order={s2.LEBEDEV_ORDER})",
                "bsse_check": f"Gas-phase Boys-Bernardi counterpoise DF-{s2.XC}/def2-SVP(g=2) & def2-TZVP(g=3)",
                "auxbasis": AUXBASIS,
                "symmetry": False,
                "fixed_atoms": False,
                "threads": 1,
            },
            "ts_opt_meta": {
                "n_history_entries": len(history),
                "n_exact_hessians": n_exact,
                "last_hess_wall_s": round(float(t_hess_s), 2),
                "mode_overlap_vs_relay_hint_step12": round(float(overlaps0[best_idx0]), 4),
                "mode_overlap_vs_relay_hint_final": round(float(ov_hint_final), 4),
                "h_imag_participation_final": _h_participation(symbols, ts_res["imag_mode_mw"]),
                "cutoff_reason": cutoff_reason,
                "s3_step12_ref": {
                    "energy_ha": st12["energy_ha"],
                    "max_force_eV_A": st12["max_force_eV_A"],
                    "n_neg_hess": st12["n_neg_hess"],
                },
            },
            "key_distances_A": kd,
            "ts": s2.serialize_stationary(ts_res, sp_ts, sp_label="sp", com_dipole=ts_res["dipole_com_debye"]),
            "ts_xyz": ts_xyz,
            "imag_mode_cart": imag_mode_cart_list,
            "imag_mode_mw": imag_mode_mw_list,
            "ts_single_points": ts_sp_bundle,
            "boys_bernardi_bsse_gas": bsse_results,
            "monomers_matched_sp": monomers_sp,
            "separated_monomer_dE_summary": sep_summary,
            "eps60p9_rc_ts_pc_sensitivity": eps60_rc_ts_pc,
            "reactant_complex": s2.serialize_stationary(r_res, sp_r, sp_label="sp", com_dipole=r_res["dipole_com_debye"]) if r_res is not None else None,
            "product_complex": s2.serialize_stationary(p_res, sp_p, sp_label="sp", com_dipole=p_res["dipole_com_debye"]) if p_res is not None else None,
            "irc": irc_block,
            "conservation_check": balance,
            "native_pyscf_thermo_crosscheck_298K": native_xcheck if native_xcheck is not None else {"TS": native_ts},
            "kinetics": kinetics,
            "elapsed_s": round(time.time() - t0, 2),
            "declared_assumptions": [
                "Started from Sprint 3 Step 12 (maxF=0.0698 eV/A, Bofill neg=1), NOT oscillating Step 15.",
                "All calculations run single-threaded (1 dedicated core), symmetry=False, explicit auxbasis='def2-universal-jkfit', zero FixAtoms.",
                "eps=78.4 used for optimization/Hessians/IRC (298.15 K water); eps=60.9 (353.15 K liquid water) explicitly checked via SPs.",
                "Gas-phase Boys-Bernardi CP partitions TS into neutral closed-shell C2H4O2 (0..7, 32 e-) and H2O (8..10, 10 e-); covalent partial-bond transfer at TS makes CP an upper-bound diagnostic of H-bond BSSE.",
                "Separated-monomer SP checks reuse Sprint 1 glycolaldehyde/H2O geometries (opt at g=3, leb=11) with fresh matched g=2/g=3, leb=17 SPs; RC->TS->PC kinetics (if IRC verified) are 100% matched g=2/g=3, leb=17.",
            ],
        }

    irc_block_init = {
        "irc_connected": False,
        "irc_verified": False,
        "reason": "IRC pending execution" if (ts_verified and not args.skip_irc) else (cutoff_reason or "TS not verified or IRC skipped"),
    }
    _write_output(_build_payload(False, False, irc_block_init))
    _log(f"[SAVED PARTIAL] {OUTPUT_JSON.relative_to(REPO_ROOT)} rem={_rem_s(t0, budget_s):.0f}s")

    # ------------------------------------------------------------------
    # Phase 4: Bidirectional IRC (if TS verified and budget permits)
    # ------------------------------------------------------------------
    irc_verified = False
    irc_connected = False
    irc_block: Dict[str, Any] = irc_block_init
    r_res = p_res = sp_r = sp_p = None
    eps60_rc_ts_pc = None
    balance = None
    native_xcheck = None
    kinetics = None

    if ts_verified and not args.skip_irc and _rem_s(t0, budget_s) >= max(2.2 * t_hess_s, 180.0):
        v_cart = np.asarray(ts_res["imag_mode_cart"], dtype=float).reshape(len(symbols), 3)
        max_v = float(np.max(np.linalg.norm(v_cart, axis=1)))
        step_vec = v_cart * (IRC_DELTA_A / max(max_v, 1e-12))
        ts_coords = np.asarray(ts_res["coords_ang"], dtype=float)

        _log(f"[PHASE 4] Starting bidirectional IRC (±{IRC_DELTA_A:.2f} A along imag_mode_cart, est_hess={t_hess_s:.0f}s, rem={_rem_s(t0, budget_s):.0f}s)...")
        br_plus = _bfgs_downhill_branch("plus", ts_coords + step_vec, spec, t0, budget_s, t_hess_s)
        br_minus = None
        if _rem_s(t0, budget_s) >= max(t_hess_s + 60.0, 120.0):
            br_minus = _bfgs_downhill_branch("minus", ts_coords - step_vec, spec, t0, budget_s, t_hess_s)

        if br_minus is not None:
            c_plus = br_plus["endpoint"]["coords_ang"] if br_plus["endpoint"] else br_plus["last_coords_ang"]
            c_minus = br_minus["endpoint"]["coords_ang"] if br_minus["endpoint"] else br_minus["last_coords_ang"]
            kp0 = spec["key_pairs"][0]  # C2-H2a (3, 5)
            d_plus = float(np.linalg.norm(c_plus[kp0[1]] - c_plus[kp0[2]]))
            d_minus = float(np.linalg.norm(c_minus[kp0[1]] - c_minus[kp0[2]]))
            flipped = (d_plus > d_minus) if spec["direction_rule"] == "r_lt_p" else (d_plus < d_minus)
            b_r, b_p = (br_minus, br_plus) if flipped else (br_plus, br_minus)

            r_res, p_res = b_r["endpoint"], b_p["endpoint"]
            c_r = r_res["coords_ang"] if r_res else b_r["last_coords_ang"]
            c_p = p_res["coords_ang"] if p_res else b_p["last_coords_ang"]
            e_r_ref = float(r_res["energy_ha"] if r_res else b_r["last_energy_ha"])

            path_frames = _assemble_path_frames(
                b_r["frames"], ts_coords, float(ts_res["energy_ha"]), b_p["frames"], e_r_ref, target_n=15
            )
            r_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(symbols, c_r)]
            p_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(symbols, c_p)]
            distinct = (
                hr.covalent_bond_signature(symbols, c_r) != hr.covalent_bond_signature(symbols, c_p)
                or hr.sorted_element_distance_rmsd(symbols, c_r, c_p) > 0.20
            )
            both_minima = bool(
                r_res is not None and p_res is not None
                and r_res["n_imag"] == 0 and p_res["n_imag"] == 0
            )
            irc_connected = bool(both_minima and distinct)
            irc_verified = bool(b_r["converged"] and b_p["converged"] and irc_connected)
            irc_block = {
                "irc_connected": irc_connected,
                "irc_verified": irc_verified,
                "both_endpoints_converged": bool(b_r["converged"] and b_p["converged"]),
                "both_endpoints_hess_verified": bool(r_res is not None and p_res is not None),
                "both_endpoints_minima": both_minima,
                "endpoints_distinct": bool(distinct),
                "delta_A": IRC_DELTA_A,
                "orientation_flipped_to_match_fwd": bool(flipped),
                "reactant_bonds": r_bonds,
                "product_bonds": p_bonds,
                "n_path_frames": len(path_frames),
                "ts_frame_index": len(path_frames) // 2,
                "partial_cutoff_plus": br_plus.get("cutoff_reason"),
                "partial_cutoff_minus": br_minus.get("cutoff_reason"),
                "xyz_path_frames": path_frames,
            }

            if _rem_s(t0, budget_s) >= 25.0:
                sp_r = _compute_sp_eps(symbols, c_r, spec["sp_basis"], 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3)
            if _rem_s(t0, budget_s) >= 25.0:
                sp_p = _compute_sp_eps(symbols, c_p, spec["sp_basis"], 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3)
            if _rem_s(t0, budget_s) >= 45.0 and sp_r is not None and sp_p is not None and sp_ts is not None:
                sp_r_60 = _compute_sp_eps(symbols, c_r, spec["sp_basis"], 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=3)
                sp_p_60 = _compute_sp_eps(symbols, c_p, spec["sp_basis"], 0, 0, solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=3)
                ts_60 = ts_sp_bundle["tzvp_eps60p9"]
                de_dag_78 = (sp_ts["energy_ha"] - sp_r["energy_ha"]) * hr.HA_TO_KCAL_MOL
                de_dag_60 = (ts_60["energy_ha"] - sp_r_60["energy_ha"]) * hr.HA_TO_KCAL_MOL
                de_rxn_78 = (sp_p["energy_ha"] - sp_r["energy_ha"]) * hr.HA_TO_KCAL_MOL
                de_rxn_60 = (sp_p_60["energy_ha"] - sp_r_60["energy_ha"]) * hr.HA_TO_KCAL_MOL
                eps60_rc_ts_pc = {
                    "dE_dag_tzvp_eps78p4_kcal_mol": round(de_dag_78, 4),
                    "dE_dag_tzvp_eps60p9_kcal_mol": round(de_dag_60, 4),
                    "dE_dag_shift_60p9_minus_78p4_kcal_mol": round(de_dag_60 - de_dag_78, 4),
                    "dE_rxn_tzvp_eps78p4_kcal_mol": round(de_rxn_78, 4),
                    "dE_rxn_tzvp_eps60p9_kcal_mol": round(de_rxn_60, 4),
                    "dE_rxn_shift_60p9_minus_78p4_kcal_mol": round(de_rxn_60 - de_rxn_78, 4),
                }

            if irc_verified and r_res is not None and p_res is not None:
                balance = s2.verify_strict_spin_and_balance(
                    r_res["symbols"], r_res["charge"], r_res["spin"],
                    ts_res["symbols"], ts_res["charge"], ts_res["spin"],
                    p_res["symbols"], p_res["charge"], p_res["spin"],
                )
                assert balance["balanced"], f"Conservation failed: {balance}"
                native_r = s2.pyscf_native_thermo_check(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"], r_res["energy_ha"], 0, 0, basis=spec["opt_basis"], T_K=s2.T_STD_K)
                native_p = s2.pyscf_native_thermo_check(symbols, p_res["coords_ang"], p_res["hessian_ha_bohr2"], p_res["energy_ha"], 0, 0, basis=spec["opt_basis"], T_K=s2.T_STD_K)
                ha_r = hr.harmonic_analysis(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"])
                ha_t = hr.harmonic_analysis(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])
                hr_r = hr.compute_rrho_thermo(r_res["energy_ha"], symbols, r_res["coords_ang"], ha_r["freqs_cm1"], ha_r["inertia_amu_ang2"], ha_r["is_linear"], T_K=s2.T_STD_K, rot_sym=1, spin=0)
                hr_t = hr.compute_rrho_thermo(ts_res["energy_ha"], symbols, ts_res["coords_ang"], ha_t["freqs_cm1"], ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=s2.T_STD_K, rot_sym=1, spin=0)
                dg_nat = (native_ts["G_1M_ha"] - native_r["G_1M_ha"]) * hr.HA_TO_KCAL_MOL
                dg_hr = (hr_t["G_1M_rrho_ha"] - hr_r["G_1M_rrho_ha"]) * hr.HA_TO_KCAL_MOL
                native_xcheck = {
                    "RC": native_r, "TS": native_ts, "PC": native_p,
                    "dG_dag_native_kcal_mol": round(dg_nat, 4),
                    "dG_dag_hr_kcal_mol": round(dg_hr, 4),
                    "abs_diff_kcal_mol": round(abs(dg_nat - dg_hr), 4),
                }
                if sp_r is not None and sp_p is not None and sp_ts is not None:
                    spec_for_kin = dict(spec)
                    if not all(k in monomers_for_kin for k in (spec.get("sep_reactants") or [])):
                        spec_for_kin["sep_reactants"] = None
                    kinetics = s2.compute_kinetics_bundle(
                        spec_for_kin, r_res, ts_res, p_res, sp_r, sp_ts, sp_p, monomers_for_kin
                    )
                    for lvl_name, kin in kinetics.items():
                        for tkey, entry in kin["by_temperature"].items():
                            assert entry["thermodynamic_closure_err_kcal_mol"] <= 1e-3, (
                                f"Closure err too large at {lvl_name} {tkey}: {entry['thermodynamic_closure_err_kcal_mol']}"
                            )
        else:
            irc_block = {
                "irc_connected": False,
                "irc_verified": False,
                "reason": "Wall-clock budget ended after plus branch; minus branch pending.",
                "plus_converged": bool(br_plus["converged"]),
                "plus_hess_verified": bool(br_plus["hess_verified"]),
                "plus_n_frames": len(br_plus["frames"]),
                "partial_cutoff_plus": br_plus.get("cutoff_reason"),
            }
    elif ts_verified and not args.skip_irc:
        irc_block = {
            "irc_connected": False,
            "irc_verified": False,
            "reason": f"Remaining wall-clock {_rem_s(t0, budget_s):.0f}s insufficient for bidirectional IRC; verified TS saved.",
        }

    final_payload = _build_payload(
        irc_verified, irc_connected, irc_block, r_res, p_res, sp_r, sp_p,
        eps60_rc_ts_pc, balance, native_xcheck, kinetics,
    )
    _write_output(final_payload)
    _log(
        f"=== EXP22 SPRINT 1 DONE status={final_payload['status']} ts_ok={ts_verified} "
        f"irc_ok={irc_verified} elapsed={final_payload['elapsed_s']:.1f}s ==="
    )


if __name__ == "__main__":
    main()
