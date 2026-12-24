#!/usr/bin/env python3
"""
Rung 4 Sprint 1 — [SME-3] prebiotic_tar_chemist
HCN Hydrolysis Drain, Strecker C-C Formation, and Cannizzaro Tar-Trap Races.

100% first-principles PySCF + ASE + SciPy + NumPy:
  - ZERO hardcoded machine paths (relative via Path(__file__))
  - ZERO fitted rate constants or biology lookup tables
  - symmetry=False everywhere
  - Strictly 1 single-threaded PySCF process (OMP/OPENBLAS/MKL=1, lib.num_threads(1))
  - Incremental per-monomer & per-TS checkpoints under results/rung4_self_copying_loop/checkpoints/

Level:
  - Optimization, analytical Hessian, bidirectional IRC:
      DF-B3LYP/def2-SVP (auxbasis=def2-universal-jkfit) + IEF-PCM
      (eps=78.4, lebedev_order=11, grid_level=3, conv_tol=1e-9)
  - Single-point energy upgrade (on SVP geometries):
      DF-B3LYP/def2-TZVP (auxbasis=def2-universal-jkfit) + IEF-PCM
      (eps=78.4, lebedev_order=11, grid_level=3, conv_tol=1e-9)

Target Transition States (priority order):
  1. TS_R11_strecker_w1   : CH2O + HCN + H2O -> HOCH2CN + H2O (10 atoms, neutral, 6-mem cyclic relay)
  2. TS_Cannizzaro_OH     : CH2O + CH2(OH)O- -> HCOO- + CH3OH (10 atoms, charge -1, hydride-transfer tar trap)
  3. TS_R08_w1            : HCN + 2 H2O -> HN=CHOH + H2O      (9 atoms, neutral, Rung 3 scaffold)
  4. TS_R08_taut          : HN=CHOH + H2O -> HCONH2 + H2O     (9 atoms, neutral, Rung 3 scaffold)
  Bonus (optional CLI):
  5. TS_R11_strecker_uncat: CH2O + HCN -> HOCH2CN             (7 atoms, neutral)
  6. TS_Cannizzaro_neutral: CH2O + CH2(OH)2 -> HCOOH + CH3OH  (11 atoms, neutral, pH-independent)

Note on Rung 3 handoff safety:
  - Reads ONLY `ts_scaffolds` and `reaction_pair_scaffolds` 3D coordinates from
    `results/rung3_quantum_hill_referee/sprint1_relay_scaffolds.json`.
  - Never reads stale BUG-01 nested fields (`monomers[*].hessian.rrho_298K.g_corr_1atm_kcal`
    or `TS_R01_CO2_H2.barriers`).
  - Cross-checks `hr.compute_rrho_thermo` against native `pyscf.hessian.thermo.thermo()`
    using `har["freq_au"]` (NOT `freq_wavenumber`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from pyscf import dft, lib
from pyscf.hessian import thermo as pyscf_thermo

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.rung3_hill_referee as hr  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
BOARD_DIR = RESULTS_DIR / "expert_board"
OUTPUT_JSON = RESULTS_DIR / "sprint1_hcn_and_tar_races.json"
BOARD_JSON = BOARD_DIR / "sprint1_prebiotic_tar_chemist.json"
RUNG3_SCAFFOLDS_JSON = REPO_ROOT / "results" / "rung3_quantum_hill_referee" / "sprint1_relay_scaffolds.json"
LOCKED_RUBRIC_JSON = REPO_ROOT / "state" / "locked_rubric.json"

DF_AUXBASIS = "def2-universal-jkfit"
OPT_BASIS = "def2-SVP"
SP_BASIS = "def2-TZVP"
XC = "B3LYP"
SOLVENT_MODEL = "IEF-PCM"
EPS_298 = 78.4
GRID_LEVEL = 3
LEBEDEV_ORDER = 11
CONV_TOL = 1e-9
BULK_WATER_M = 55.5
DEFAULT_FEED_M = 0.1
ECKART_BREAKDOWN_CM1 = 1800.0

# Rung 3 verified anchor (TS8_CH2O_3H2O_w2, IEF-PCM TZVP//SVP, from state/locked_rubric.json)
RUNG3_TS8_ANCHOR = {
    "id": "TS8_CH2O_3H2O_w2",
    "equation": "CH2O + 3 H2O -> CH2(OH)2 + 2 H2O",
    "source": "results/rung3_quantum_hill_referee/sprint2_water_bridges_and_ccsdt.json (TZVP//SVP IEF-PCM)",
    "dG_dag_fwd_rrho_kcal_mol": 16.9461,
    "dG_rxn_rrho_kcal_mol": -4.1356,
    "kappa_wigner_298K": 1.6212,
    "kappa_eckart_298K": 2.0220,
    "k_TST_298K_s_inv": 2.3534901564654116,
    "k_wigner_298K_s_inv": 3.815533685123176,
    "k_eckart_298K_s_inv": 4.758863830282842,
    "t_half_TST_298K_s": 0.2945188356347103,
    "t_half_wigner_298K_s": 0.18166454488816435,
    "t_half_eckart_298K_s": 0.145653921877136,
    "dG_dag_55p5M_multimol_kcal_mol": 25.0341,
    "k_pseudo_55p5M_s_inv": 5.609562473125181e-6,
    "t_half_pseudo_55p5M_s": 123565.28408066405,
}

_ORIG_BUILD_MF = hr.build_pyscf_mf
_ORIG_CKPT_DIR = hr.CKPT_DIR
_SCF_COUNT = 0


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(CKPT_DIR / "run.log", "a", encoding="utf-8") as lf:
            lf.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


def build_df_pcm_mf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    xc: str = XC,
    basis: str = OPT_BASIS,
    charge: int = 0,
    spin: int = 0,
    solvent_model: Optional[str] = SOLVENT_MODEL,
    eps: float = EPS_298,
    conv_tol: float = CONV_TOL,
    grid_level: int = GRID_LEVEL,
    lebedev_order: int = LEBEDEV_ORDER,
    max_cycle: int = 140,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    """Density-fitted B3LYP + IEF-PCM builder with symmetry=False and robust retry."""
    global _SCF_COUNT
    mol = hr.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)
    mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf = mf.density_fit(auxbasis=DF_AUXBASIS)
    mf.xc = xc
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.grids.level = int(grid_level)
    mf.verbose = 0

    if solvent_model is not None:
        sm = solvent_model.upper()
        if sm in ("IEF-PCM", "IEFPCM", "PCM"):
            mf = mf.PCM()
            mf.with_solvent.method = "IEF-PCM"
            mf.with_solvent.eps = float(eps)
            mf.with_solvent.lebedev_order = int(lebedev_order)
            mf.with_solvent.verbose = 0
        else:
            raise ValueError(f"Unsupported solvent_model: {solvent_model!r}")

    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()

    if not mf.converged:
        mf.level_shift = 0.25
        mf.damp = 0.30
        mf.max_cycle = max(max_cycle, 220)
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())

    _SCF_COUNT += 1
    if _SCF_COUNT <= 5 or _SCF_COUNT % 5 == 0 or not mf.converged:
        _log(f"  [scf#{_SCF_COUNT}] {basis} q={charge} N={len(symbols)} E={mf.e_tot:.6f} conv={mf.converged} cyc={mf.cycles} dm0={'Y' if dm0 is not None else 'N'}")
    return mf


@contextlib.contextmanager
def df_pcm_env():
    """Redirect rung3_hill_referee's builder and CKPT_DIR cleanly to Rung 4."""
    prev_mf = hr.build_pyscf_mf
    prev_ckpt = hr.CKPT_DIR
    hr.build_pyscf_mf = build_df_pcm_mf
    hr.CKPT_DIR = CKPT_DIR
    try:
        yield
    finally:
        hr.build_pyscf_mf = prev_mf
        hr.CKPT_DIR = prev_ckpt


def native_pyscf_thermo_crosscheck(
    res: Dict[str, Any],
    T_K: float = 298.15,
    P_atm: float = 1.0,
    rot_sym: int = 1,
) -> Dict[str, Any]:
    """
    Cross-check custom hr.compute_rrho_thermo against PySCF's native
    pyscf.hessian.thermo.harmonic_analysis + thermo.thermo(..., har['freq_au'], T, P).
    NOTE: passes har['freq_au'] (atomic units), NEVER freq_wavenumber (avoids Rung 3 BUG-01).
    """
    mol = hr.build_pyscf_mol(
        res["symbols"], res["coords_ang"], basis=res["basis"],
        charge=res["charge"], spin=res["spin"],
    )
    class _MockMF:
        def __init__(self, m, e):
            self.mol = m
            self.e_tot = float(e)
            self.spin = m.spin

    har = pyscf_thermo.harmonic_analysis(mol, res["hessian_ha_bohr2"])
    # Pass har['freq_au'] strictly in atomic units (NOT freq_wavenumber!)
    th_native = pyscf_thermo.thermo(
        _MockMF(mol, res["energy_ha"]), har["freq_au"], float(T_K), float(P_atm) * 101325.0
    )
    g_native_ha = float(th_native["G_tot"][0])
    native_sym = int(th_native["sym_number"][0]) if "sym_number" in th_native else 1
    if native_sym != rot_sym and native_sym > 0 and rot_sym > 0:
        # Adjust to match requested rot_sym (e.g., symmetry=False sets native_sym=1)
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
        "G_native_pyscf_1atm_ha": round(g_native_ha, 8),
        "G_custom_hr_1atm_ha": round(float(th_hr["G_1atm_rrho_ha"]), 8),
        "diff_hr_minus_native_kcal_mol": round(diff_kcal, 5),
        "within_0p05_kcal_mol": bool(abs(diff_kcal) <= 0.05),
    }


def compute_tzvp_sp(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
) -> Dict[str, Any]:
    t0 = time.time()
    mf = build_df_pcm_mf(
        symbols, coords_ang, xc=XC, basis=SP_BASIS, charge=charge, spin=spin,
        solvent_model=SOLVENT_MODEL, eps=eps, conv_tol=CONV_TOL,
        grid_level=GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
    )
    if not mf.converged:
        raise RuntimeError(f"TZVP SP SCF did not converge (q={charge}, N={len(symbols)})")
    dip = mf.dip_moment(verbose=0)
    return {
        "energy_ha": float(mf.e_tot),
        "dipole_debye": round(float(np.linalg.norm(dip)), 4),
        "method": f"DF-{XC}/{SP_BASIS} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={eps}, leb={LEBEDEV_ORDER}, grid={GRID_LEVEL})",
        "wall_s": round(time.time() - t0, 2),
    }


def _serialize_stationary(res: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "label": res["label"],
        "symbols": list(res["symbols"]),
        "charge": int(res["charge"]),
        "spin": int(res["spin"]),
        "coords_ang": [[round(float(x), 6) for x in row] for row in res["coords_ang"]],
        "energy_ha": round(float(res["energy_ha"]), 9),
        "xc": res["xc"],
        "basis": res["basis"],
        "df_auxbasis": DF_AUXBASIS,
        "solvent_model": res["solvent_model"],
        "eps": res["eps"],
        "grid_level": int(res["grid_level"]),
        "lebedev_order": res.get("lebedev_order"),
        "converged": bool(res["converged"]),
        "n_steps": int(res["n_steps"]),
        "max_force_eV_A": float(f"{res['max_force_eV_A']:.3e}"),
        "rms_force_eV_A": float(f"{res['rms_force_eV_A']:.3e}"),
        "dipole_debye": round(float(res["dipole_debye"]), 4),
        "n_imag": int(res["n_imag"]),
        "imag_freq_cm1": round(float(res["freqs_cm1"][0]), 2),
        "min_real_freq_cm1": round(float(next((f for f in res["freqs_cm1"] if f > 0), 0.0)), 2),
        "freqs_cm1": [round(float(f), 2) for f in res["freqs_cm1"]],
        "is_linear": bool(res["is_linear"]),
        "wall_s": res["wall_s"],
    }


def _build_xyz_block(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    lines = [str(len(symbols)), comment]
    for s, (x, y, z) in zip(symbols, coords_ang):
        lines.append(f"{s:2s} {x:12.6f} {y:12.6f} {z:12.6f}")
    return "\n".join(lines)


def _load_rung3_scaffold(key: str) -> Tuple[List[str], np.ndarray]:
    """Read ONLY ts_scaffolds[key] coordinates (never stale BUG-01 nested fields)."""
    with open(RUNG3_SCAFFOLDS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    sc = data["ts_scaffolds"][key]
    return list(sc["symbols"]), np.asarray(sc["coords_A"], dtype=float)


# ---------------------------------------------------------------------------
# Monomer library (optimized at exact same DF-B3LYP/def2-SVP + IEF-PCM level)
# ---------------------------------------------------------------------------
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
    "CH2(OH)O-": {
        "symbols": ["C", "O", "O", "H", "H", "H"],
        "coords": [
            [0.0, 0.0, 0.0], [0.0, 1.33, 0.0], [1.25, -0.68, 0.0],
            [-0.56, -0.42, 0.89], [-0.56, -0.42, -0.89], [1.14, -1.64, 0.0],
        ],
        "charge": -1, "spin": 0, "sigma": 1,
    },
    "HCOO-": {
        "symbols": ["C", "O", "O", "H"],
        "coords": [[0.0, 0.0, 0.0], [1.25, 0.0, 0.0], [-0.62, 1.09, 0.0], [-0.60, -0.98, 0.0]],
        "charge": -1, "spin": 0, "sigma": 2,
    },
    "CH3OH": {
        "symbols": ["C", "O", "H", "H", "H", "H"],
        "coords": [
            [0.0, 0.0, 0.0], [1.42, 0.0, 0.0], [-0.36, 1.03, 0.0],
            [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89], [1.74, 0.91, 0.0],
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
    "CH2(OH)2": {
        "symbols": ["C", "O", "O", "H", "H", "H", "H"],
        "coords": [
            [0.0, 0.0, 0.0], [0.0, 1.40, 0.0], [1.34, -0.45, 0.0],
            [-0.53, -0.41, 0.89], [-0.53, -0.41, -0.89], [0.89, 1.75, 0.15], [1.34, -1.42, 0.0],
        ],
        "charge": 0, "spin": 0, "sigma": 1,
    },
    "HCOOH": {
        "symbols": ["C", "O", "O", "H", "H"],
        "coords": [
            [0.0, 0.0, 0.0], [1.21, 0.0, 0.0], [-0.66, 1.18, 0.0],
            [-0.64, -0.89, 0.0], [0.01, 1.89, 0.0],
        ],
        "charge": 0, "spin": 0, "sigma": 1,
    },
}


def get_or_opt_monomer(name: str) -> Dict[str, Any]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    pkl_path = CKPT_DIR / f"mon_{name}.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            rec = pickle.load(f)
        _log(f"[monomer {name}] cached E_svp={rec['opt']['energy_ha']:.6f} E_tzvp={rec['tzvp_sp']['energy_ha']:.6f} N_imag={rec['opt']['n_imag']}")
        return rec

    spec = MONOMER_DEFS[name]
    with df_pcm_env():
        opt = hr.relax_minimum(
            spec["symbols"], np.asarray(spec["coords"], dtype=float),
            xc=XC, basis=OPT_BASIS, charge=spec["charge"], spin=spec["spin"],
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL,
            grid_level=GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
            fmax_eV_A=0.005, max_steps=80, maxstep_A=0.15,
            verify_hessian=True, label=f"mon_{name}",
        )
    tzvp_sp = compute_tzvp_sp(opt["symbols"], opt["coords_ang"], charge=spec["charge"], spin=spec["spin"])
    thermo_xchk = native_pyscf_thermo_crosscheck(opt, T_K=298.15, P_atm=1.0, rot_sym=spec["sigma"])
    rec = {
        "name": name,
        "sigma": spec["sigma"],
        "opt": opt,
        "tzvp_sp": tzvp_sp,
        "native_thermo_crosscheck": thermo_xchk,
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(rec, f)
    with open(CKPT_DIR / f"mon_{name}.json", "w", encoding="utf-8") as f:
        json.dump({
            "name": name, "sigma": spec["sigma"],
            "stationary": _serialize_stationary(opt),
            "tzvp_sp": tzvp_sp,
            "native_thermo_crosscheck": thermo_xchk,
        }, f, indent=2)
    _log(
        f"[monomer {name}] DONE E_svp={opt['energy_ha']:.6f} E_tzvp={tzvp_sp['energy_ha']:.6f} "
        f"N_imag={opt['n_imag']} min_f={opt['freqs_cm1'][0]:.1f} "
        f"thermo_diff={thermo_xchk['diff_hr_minus_native_kcal_mol']:+.4f} kcal/mol "
        f"({opt['wall_s'] + tzvp_sp['wall_s']:.1f}s)"
    )
    return rec


# ---------------------------------------------------------------------------
# Transition-state target definitions
# ---------------------------------------------------------------------------
def build_ts_specs() -> Dict[str, Dict[str, Any]]:
    r08w1_syms, r08w1_c = _load_rung3_scaffold("TS_R08_w1")
    r08t_syms, r08t_c = _load_rung3_scaffold("TS_R08_taut")

    return {
        "TS_R11_strecker_w1": {
            "priority": 1,
            "equation": "CH2O + HCN + H2O -> HOCH2CN + H2O",
            "category": "constructive_CC_Strecker_race",
            "ring_type": "6-membered cyclic proton-relay (+1 catalytic H2O)",
            "symbols": ["C", "O", "H", "H", "C", "N", "H", "O", "H", "H"],
            "coords_A": [
                [ 0.00,  0.00,  0.00],  # 0 C_f (CH2O)
                [-0.10,  1.30,  0.00],  # 1 O_f (CH2O)
                [-0.55, -0.55,  0.90],  # 2 H_f1
                [-0.55, -0.55, -0.90],  # 3 H_f2
                [ 2.02, -0.35,  0.00],  # 4 C_c (HCN)
                [ 2.95, -1.05,  0.00],  # 5 N_c
                [ 2.10,  0.92,  0.00],  # 6 H_t1 (C_c -> O_w)
                [ 2.05,  2.20,  0.00],  # 7 O_w (catalytic H2O)
                [ 0.92,  1.68,  0.00],  # 8 H_t2 (O_w -> O_f)
                [ 2.55,  2.75,  0.68],  # 9 H_w (spectator)
            ],
            "charge": 0, "spin": 0,
            "reactant_monomers": ["CH2O", "HCN", "H2O"],
            "product_monomers": ["HOCH2CN", "H2O"],
            "n_solvent_partners": 1,
            "partner_conc_M": BULK_WATER_M,
            "key_atoms_note": "C0-C4 forming C-C bond; H6 shuttle C4->O7; H8 shuttle O7->O1.",
        },
        "TS_Cannizzaro_OH": {
            "priority": 2,
            "equation": "CH2O + CH2(OH)O- -> HCOO- + CH3OH",
            "category": "parasitic_tar_trap_Cannizzaro_hydride_transfer",
            "ring_type": "Intermolecular hydride transfer (H-bonded OH...O-)",
            "symbols": ["C", "O", "H", "H", "H", "C", "O", "O", "H", "H"],
            "coords_A": [
                [-1.35,  0.00,  0.00],  # 0 C_a (acceptor CH2O)
                [-1.90,  1.15,  0.00],  # 1 O_a
                [-1.75, -0.58,  0.88],  # 2 H_a1
                [-1.75, -0.58, -0.88],  # 3 H_a2
                [ 0.00,  0.00,  0.00],  # 4 H_hyd (transferring hydride)
                [ 1.35,  0.00,  0.00],  # 5 C_d (donor CH2(OH)O-)
                [ 1.75, -0.68, -1.02],  # 6 O_d1 (O- -> =O)
                [ 1.78,  1.20,  0.00],  # 7 O_d2 (OH)
                [ 1.75, -0.58,  0.90],  # 8 H_d1 (formate H)
                [ 1.15,  1.78,  0.50],  # 9 H_d2 (OH proton H-bonding toward O_a)
            ],
            "charge": -1, "spin": 0,
            "reactant_monomers": ["CH2O", "CH2(OH)O-"],
            "product_monomers": ["HCOO-", "CH3OH"],
            "n_solvent_partners": 0,
            "partner_conc_M": DEFAULT_FEED_M,
            "key_atoms_note": "C5->H4->C0 hydride transfer; note downhill H9 transfer from HCOOH to CH3O- may occur during IRC yielding HCOO-·CH3OH directly.",
        },
        "TS_R08_w1": {
            "priority": 3,
            "equation": "HCN + 2 H2O -> HN=CHOH + H2O",
            "category": "parasitic_HCN_hydrolysis_drain",
            "ring_type": "6-membered cyclic proton-relay (+1 catalytic H2O)",
            "symbols": r08w1_syms,
            "coords_A": r08w1_c.tolist(),
            "charge": 0, "spin": 0,
            "reactant_monomers": ["HCN", "H2O", "H2O"],
            "product_monomers": ["HN=CHOH", "H2O"],
            "n_solvent_partners": 2,
            "partner_conc_M": BULK_WATER_M,
            "key_atoms_note": "Initial coordinates loaded directly from Rung 3 ts_scaffolds['TS_R08_w1'].",
        },
        "TS_R08_taut": {
            "priority": 4,
            "equation": "HN=CHOH + H2O -> HCONH2 + H2O",
            "category": "parasitic_HCN_hydrolysis_tautomerization",
            "ring_type": "6-membered cyclic proton-relay (+1 catalytic H2O)",
            "symbols": r08t_syms,
            "coords_A": r08t_c.tolist(),
            "charge": 0, "spin": 0,
            "reactant_monomers": ["HN=CHOH", "H2O"],
            "product_monomers": ["HCONH2", "H2O"],
            "n_solvent_partners": 1,
            "partner_conc_M": BULK_WATER_M,
            "key_atoms_note": "9 atoms (C1 H5 N1 O2); exact formula corrected from informal '(8 atoms)' note. Loaded from Rung 3 ts_scaffolds['TS_R08_taut'].",
        },
        "TS_R11_strecker_uncat": {
            "priority": 5,
            "equation": "CH2O + HCN -> HOCH2CN",
            "category": "bonus_uncatalyzed_Strecker_baseline",
            "ring_type": "4-membered concerted addition (0 catalytic H2O)",
            "symbols": ["C", "O", "H", "H", "C", "N", "H"],
            "coords_A": [
                [ 0.00,  0.00,  0.00],
                [-0.10,  1.32,  0.00],
                [-0.55, -0.55,  0.90],
                [-0.55, -0.55, -0.90],
                [ 1.85, -0.05,  0.00],
                [ 2.95, -0.45,  0.00],
                [ 1.00,  1.15,  0.00],
            ],
            "charge": 0, "spin": 0,
            "reactant_monomers": ["CH2O", "HCN"],
            "product_monomers": ["HOCH2CN"],
            "n_solvent_partners": 0,
            "partner_conc_M": DEFAULT_FEED_M,
            "key_atoms_note": "Bonus uncatalyzed baseline to quantify +1 H2O Strecker relay catalysis.",
        },
        "TS_Cannizzaro_neutral": {
            "priority": 6,
            "equation": "CH2O + CH2(OH)2 -> HCOOH + CH3OH",
            "category": "bonus_pH_independent_Cannizzaro_tar_trap",
            "ring_type": "Intermolecular hydride + proton transfer (neutral)",
            "symbols": ["C", "O", "H", "H", "H", "C", "O", "O", "H", "H", "H"],
            "coords_A": [
                [-1.35,  0.00,  0.00],  # 0 C_a
                [-1.85,  1.18,  0.00],  # 1 O_a
                [-1.78, -0.55,  0.88],  # 2 H_a1
                [-1.78, -0.55, -0.88],  # 3 H_a2
                [ 0.00,  0.00,  0.00],  # 4 H_hyd
                [ 1.35,  0.00,  0.00],  # 5 C_d
                [ 1.78, -0.68, -1.00],  # 6 O_d1 (OH -> =O)
                [ 1.78,  1.22,  0.00],  # 7 O_d2 (OH)
                [ 1.78, -0.55,  0.90],  # 8 H_d1
                [ 0.85,  1.70,  0.00],  # 9 H_d2 (OH proton bridging? or spectator)
                [ 1.25, -1.45, -1.25],  # 10 H_d3 (O_d1 H)
            ],
            "charge": 0, "spin": 0,
            "reactant_monomers": ["CH2O", "CH2(OH)2"],
            "product_monomers": ["HCOOH", "CH3OH"],
            "n_solvent_partners": 0,
            "partner_conc_M": DEFAULT_FEED_M,
            "key_atoms_note": "Bonus neutral-pH Cannizzaro baseline requiring zero pKa assumption.",
        },
    }


def _enrich_kinetics(kin: Dict[str, Any], sep_monomers: Sequence[Dict[str, Any]], ts_res: Dict[str, Any],
                     r_res: Dict[str, Any], p_res: Dict[str, Any], n_solvent_partners: int,
                     partner_conc_M: float, e_override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Add conservative Wigner half-life, Eckart breakdown flag, and exact multimolecular barrier."""
    nu_imag = float(ts_res["freqs_cm1"][0])
    eckart_breakdown = abs(nu_imag) > ECKART_BREAKDOWN_CM1
    symbols = ts_res["symbols"]
    ha_t = hr.harmonic_analysis(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])

    for T_key, entry in kin["by_temperature"].items():
        T = float(entry["T_K"])
        k_w = float(entry["k_wigner_s_inv"])
        t_half_w = math.log(2.0) / k_w if k_w > 0 else float("inf")
        entry["half_life_Wigner_s"] = t_half_w
        entry["half_life_Wigner_human"] = hr.format_clock_time(t_half_w)
        entry["eckart_parabolic_breakdown_flag"] = bool(eckart_breakdown)
        entry["primary_tunneling_method"] = "Wigner_conservative" if eckart_breakdown else "Eckart_asymmetric_1D"
        entry["primary_k_s_inv"] = k_w if eckart_breakdown else float(entry["k_eckart_s_inv"])
        entry["primary_half_life_s"] = t_half_w if eckart_breakdown else float(entry["half_life_eckart_s"])
        entry["primary_half_life_human"] = entry["half_life_Wigner_human"] if eckart_breakdown else entry["half_life_eckart_human"]

        # Separated monomers multimolecular barrier (1 atm, 1 M, and partner concentration)
        if sep_monomers:
            e_t = float(e_override["ts"] if e_override else ts_res["energy_ha"])
            e_r = float(e_override["reactant"] if e_override else r_res["energy_ha"])
            th_t = hr.compute_rrho_thermo(
                e_t, symbols, ts_res["coords_ang"], ha_t["freqs_cm1"],
                ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=T, rot_sym=1, spin=ts_res["spin"],
            )
            ha_r = hr.harmonic_analysis(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"])
            th_r = hr.compute_rrho_thermo(
                e_r, symbols, r_res["coords_ang"], ha_r["freqs_cm1"],
                ha_r["inertia_amu_ang2"], ha_r["is_linear"], T_K=T, rot_sym=1, spin=r_res["spin"],
            )
            G_sep_1M = 0.0
            G_sep_1M_q = 0.0
            G_sep_1atm = 0.0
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
                G_sep_1atm += th_m["G_1atm_rrho_ha"]
                E_sep += e_m

            dE_sep = (e_t - E_sep) * hr.HA_TO_KCAL_MOL
            dG_1atm = (th_t["G_1atm_rrho_ha"] - G_sep_1atm) * hr.HA_TO_KCAL_MOL
            dG_1M = (th_t["G_1M_rrho_ha"] - G_sep_1M) * hr.HA_TO_KCAL_MOL
            dG_1M_q = (th_t["G_1M_qrrho_ha"] - G_sep_1M_q) * hr.HA_TO_KCAL_MOL
            dG_bind_1M = (th_r["G_1M_rrho_ha"] - G_sep_1M) * hr.HA_TO_KCAL_MOL
            pref = (hr.KB_J_K * T) / hr.H_J_S
            kappa_use = float(entry["kappa_wigner"] if eckart_breakdown else entry["kappa_eckart"])
            k_1M_raw = kappa_use * pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T))
            # Diffusion ceiling applies for bimolecular collisions
            k_diff = hr.K_DIFF_WATER_298 * (T / 298.15)
            molecularity = len(sep_monomers)
            if molecularity == 2 and k_1M_raw > 0:
                k_1M = 1.0 / ((1.0 / k_1M_raw) + (1.0 / k_diff))
            else:
                k_1M = k_1M_raw
            k_pseudo = k_1M * (float(partner_conc_M) ** max(0, n_solvent_partners))
            t_half_1M = math.log(2.0) / k_1M if k_1M > 0 else float("inf")
            t_half_pseudo = math.log(2.0) / k_pseudo if k_pseudo > 0 else float("inf")
            conc_shift = -hr.R_KCAL_MOL_K * T * math.log(max(float(partner_conc_M), 1e-30)) * max(0, n_solvent_partners)

            entry["separated_multimolecular"] = {
                "molecularity": molecularity,
                "n_partner_molecules": int(n_solvent_partners),
                "partner_conc_M": float(partner_conc_M),
                "dE_el_fwd_kcal_mol": round(dE_sep, 4),
                "dG_bind_complex_1M_kcal_mol": round(dG_bind_1M, 4),
                "dG_dag_1atm_kcal_mol": round(dG_1atm, 4),
                "dG_dag_1M_rrho_kcal_mol": round(dG_1M, 4),
                "dG_dag_1M_qrrho_kcal_mol": round(dG_1M_q, 4),
                "conc_shift_kcal_mol": round(conc_shift, 4),
                "dG_dag_at_partner_conc_rrho_kcal_mol": round(dG_1M + conc_shift, 4),
                "k_std_1M_primary": k_1M,
                "k_std_1M_TST": pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T)),
                "k_std_1M_Wigner": float(entry["kappa_wigner"]) * pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T)),
                "k_std_1M_Eckart": float(entry["kappa_eckart"]) * pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T)),
                "half_life_1M_s": t_half_1M,
                "half_life_1M_human": hr.format_clock_time(t_half_1M),
                "k_pseudo_s_inv": k_pseudo,
                "half_life_pseudo_s": t_half_pseudo,
                "half_life_pseudo_human": hr.format_clock_time(t_half_pseudo),
                "note_diff_capped": bool(molecularity == 2 and k_1M_raw > 0.01 * k_diff),
            }
    return kin


def run_single_ts(name: str, spec: Dict[str, Any], monomer_cache: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    t0_all = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_ckpt_json = CKPT_DIR / f"{name}_complete.json"
    out_ckpt_pkl = CKPT_DIR / f"{name}_complete.pkl"
    if out_ckpt_json.exists() and out_ckpt_pkl.exists():
        with open(out_ckpt_json, "r", encoding="utf-8") as f:
            rec = json.load(f)
        _log(f"[{name}] LOADED complete checkpoint (ts_verified={rec['ts_verified']}, irc={rec['irc_verified']})")
        return rec

    syms = spec["symbols"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    guess = np.asarray(spec["coords_A"], dtype=float)

    # Atom & charge conservation check (MONOMER_DEFS + TS) before expensive DFT
    r_mon_syms = [s for m in spec["reactant_monomers"] for s in MONOMER_DEFS[m]["symbols"]]
    r_mon_q = sum(int(MONOMER_DEFS[m]["charge"]) for m in spec["reactant_monomers"])
    r_mon_sp = sum(int(MONOMER_DEFS[m]["spin"]) for m in spec["reactant_monomers"])
    p_mon_syms = [s for m in spec["product_monomers"] for s in MONOMER_DEFS[m]["symbols"]]
    p_mon_q = sum(int(MONOMER_DEFS[m]["charge"]) for m in spec["product_monomers"])
    p_mon_sp = sum(int(MONOMER_DEFS[m]["spin"]) for m in spec["product_monomers"])
    acb_mon = hr.verify_atom_charge_balance(
        r_mon_syms, r_mon_q, r_mon_sp,
        syms, charge, spin,
        p_mon_syms, p_mon_q, p_mon_sp,
    )
    if not acb_mon["balanced"]:
        raise ValueError(f"{name} failed atom/charge conservation: {acb_mon}")

    # Step 1: P-RFO TS optimization + exact analytical Hessian
    ts_pkl = CKPT_DIR / f"{name}_ts_only.pkl"
    if ts_pkl.exists():
        with open(ts_pkl, "rb") as f:
            ts_res = pickle.load(f)
        _log(f"[{name}] loaded TS cache N_imag={ts_res['n_imag']} nu*={ts_res['imag_freq_cm1']:.1f} cm-1")
    else:
        _log(f"[{name}] starting P-RFO TS optimization (N={len(syms)}, q={charge}, DF-{XC}/{OPT_BASIS} IEF-PCM leb={LEBEDEV_ORDER} grid={GRID_LEVEL})")
        with df_pcm_env():
            ts_res = hr.find_transition_state(
                syms, guess,
                xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL,
                grid_level=GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
                seed_hess_basis="3-21G",
                max_steps=45, max_step_A=0.10, hess_refresh_every=35,
                fmax_eV_A=0.006, rms_fmax_eV_A=0.0025,
                imag_freq_ceiling_cm1=-50.0,
                label=name,
            )
        with open(ts_pkl, "wb") as f:
            pickle.dump(ts_res, f)
        _log(
            f"[{name}] TS DONE verified={ts_res['ts_verified']} conv={ts_res['converged']} "
            f"steps={ts_res['n_steps']} n_hess={ts_res['n_exact_hessians']} "
            f"N_imag={ts_res['n_imag']} nu*={ts_res['imag_freq_cm1']:.1f} cm-1 "
            f"max_f={ts_res['max_force_eV_A']:.4f} eV/A ({ts_res['wall_s']:.1f}s)"
        )

    # Step 2: Bidirectional IRC connectivity (if N_imag == 1)
    irc_res: Optional[Dict[str, Any]] = None
    if ts_res["n_imag"] == 1:
        _log(f"[{name}] starting bidirectional IRC connectivity (±0.10 A along imag_mode_mw)...")
        with df_pcm_env():
            irc_res = hr.verify_irc_connectivity(
                syms, ts_res,
                reactant_ref=None, product_ref=None,
                delta_A=0.10, irc_fmax_eV_A=0.006,
                n_path_frames=15, max_steps_stage1=30, max_steps_stage2=100,
            )
        # Ensure monomers needed for this TS are optimized & cached lazily
        for m in spec["reactant_monomers"] + spec["product_monomers"]:
            if m not in monomer_cache:
                monomer_cache[m] = get_or_opt_monomer(m)
        if name == "TS_Cannizzaro_OH" and "CH2(OH)2" not in monomer_cache:
            monomer_cache["CH2(OH)2"] = get_or_opt_monomer("CH2(OH)2")
        # Auto-orient reactant vs product by comparing bond signatures to separated product monomers!
        p_target_bonds = Counter()
        for m in spec["product_monomers"]:
            mo = monomer_cache[m]["opt"]
            p_target_bonds.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))
        r_target_bonds = Counter()
        for m in spec["reactant_monomers"]:
            mo = monomer_cache[m]["opt"]
            r_target_bonds.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))

        ep_a = irc_res["reactant_endpoint"]
        ep_b = irc_res["product_endpoint"]
        ba = Counter(hr.covalent_bond_signature(syms, ep_a["coords_ang"]))
        bb = Counter(hr.covalent_bond_signature(syms, ep_b["coords_ang"]))

        def _bond_dist(c1: Counter, c2: Counter) -> int:
            keys = set(c1.keys()) | set(c2.keys())
            return sum(abs(c1[k] - c2[k]) for k in keys)

        score_ab = _bond_dist(ba, r_target_bonds) + _bond_dist(bb, p_target_bonds)
        score_ba = _bond_dist(bb, r_target_bonds) + _bond_dist(ba, p_target_bonds)
        swapped = score_ba < score_ab
        if swapped:
            r_res, p_res = ep_b, ep_a
            frames = []
            raw_f = list(reversed(irc_res["xyz_path_frames"]))
            e_ref = float(r_res["energy_ha"])
            for idx, fr in enumerate(raw_f):
                frames.append({
                    "frame": idx,
                    "label": "reactant" if idx == 0 else ("TS" if idx == len(raw_f) // 2 else ("product" if idx == len(raw_f) - 1 else f"path_{idx}")),
                    "energy_ha": fr["energy_ha"],
                    "rel_energy_kcal_mol": round((fr["energy_ha"] - e_ref) * hr.HA_TO_KCAL_MOL, 4),
                    "coords_ang": fr["coords_ang"],
                })
        else:
            r_res, p_res = ep_a, ep_b
            frames = irc_res["xyz_path_frames"]

        r_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(syms, r_res["coords_ang"])]
        p_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(syms, p_res["coords_ang"])]
        bond_change = r_bonds != p_bonds

        _log(
            f"[{name}] IRC DONE connected={irc_res['irc_connected']} bond_change={bond_change} "
            f"swapped={swapped} r_Nimag={r_res['n_imag']} p_Nimag={p_res['n_imag']} "
            f"score_rp={min(score_ab, score_ba)} score_pr={max(score_ab, score_ba)}"
        )
    else:
        _log(f"[{name}] WARNING: TS has N_imag={ts_res['n_imag']} (expected 1); skipping IRC.")
        record = {
            "id": name,
            "equation": spec["equation"],
            "category": spec["category"],
            "ring_type": spec["ring_type"],
            "ts_verified": False,
            "irc_verified": False,
            "atom_charge_balance": acb_mon,
            "ts": _serialize_stationary(ts_res),
            "failure_reason": f"N_imag={ts_res['n_imag']} (nu0={ts_res['imag_freq_cm1']:.2f} cm-1)",
            "wall_s": round(time.time() - t0_all, 2),
        }
        with open(out_ckpt_json, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        with open(out_ckpt_pkl, "wb") as f:
            pickle.dump({"record": record, "ts_res": ts_res}, f)
        return record

    # Step 3: Exact TZVP single-point upgrades (RC, TS, PC)
    _log(f"[{name}] running DF-{XC}/{SP_BASIS} IEF-PCM single points (RC, TS, PC)...")
    sp_r = compute_tzvp_sp(syms, r_res["coords_ang"], charge=charge, spin=spin)
    sp_t = compute_tzvp_sp(syms, ts_res["coords_ang"], charge=charge, spin=spin)
    sp_p = compute_tzvp_sp(syms, p_res["coords_ang"], charge=charge, spin=spin)

    # Step 4: Native PySCF thermo.thermo() cross-checks (using har['freq_au'])
    tx_r = native_pyscf_thermo_crosscheck(r_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_t = native_pyscf_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_p = native_pyscf_thermo_crosscheck(p_res, T_K=298.15, P_atm=1.0, rot_sym=1)

    # Step 5: Kinetics (SVP and TZVP//SVP)
    sep_mons = [monomer_cache[m] for m in spec["reactant_monomers"]]
    kin_svp = hr.compute_eyring_tunneling_kinetics(
        r_res, ts_res, p_res, T_list_K=(298.15, 353.15),
        reactant_sigma=1, ts_sigma=1, product_sigma=1,
    )
    kin_svp = _enrich_kinetics(
        kin_svp, sep_mons, ts_res, r_res, p_res,
        n_solvent_partners=spec["n_solvent_partners"],
        partner_conc_M=spec["partner_conc_M"],
    )

    e_ov_tzvp = {
        "reactant": sp_r["energy_ha"],
        "ts": sp_t["energy_ha"],
        "product": sp_p["energy_ha"],
        "sep": [m["tzvp_sp"]["energy_ha"] for m in sep_mons],
    }
    kin_tzvp = hr.compute_eyring_tunneling_kinetics(
        r_res, ts_res, p_res, T_list_K=(298.15, 353.15),
        reactant_sigma=1, ts_sigma=1, product_sigma=1,
        energy_override_ha=e_ov_tzvp,
    )
    kin_tzvp = _enrich_kinetics(
        kin_tzvp, sep_mons, ts_res, r_res, p_res,
        n_solvent_partners=spec["n_solvent_partners"],
        partner_conc_M=spec["partner_conc_M"],
        e_override=e_ov_tzvp,
    )

    # Separated monomer reaction dG_rxn (TZVP//SVP) for thermodynamic closure check
    p_mons = [monomer_cache[m] for m in spec["product_monomers"]]
    G_r_sep_298 = sum(
        hr.compute_rrho_thermo(
            m["tzvp_sp"]["energy_ha"], m["opt"]["symbols"], m["opt"]["coords_ang"],
            hr.harmonic_analysis(m["opt"]["symbols"], m["opt"]["coords_ang"], m["opt"]["hessian_ha_bohr2"])["freqs_cm1"],
            hr.harmonic_analysis(m["opt"]["symbols"], m["opt"]["coords_ang"], m["opt"]["hessian_ha_bohr2"])["inertia_amu_ang2"],
            hr.harmonic_analysis(m["opt"]["symbols"], m["opt"]["coords_ang"], m["opt"]["hessian_ha_bohr2"])["is_linear"],
            T_K=298.15, rot_sym=m["sigma"], spin=m["opt"]["spin"],
        )["G_1M_rrho_ha"]
        for m in sep_mons
    )
    G_p_sep_298 = sum(
        hr.compute_rrho_thermo(
            m["tzvp_sp"]["energy_ha"], m["opt"]["symbols"], m["opt"]["coords_ang"],
            hr.harmonic_analysis(m["opt"]["symbols"], m["opt"]["coords_ang"], m["opt"]["hessian_ha_bohr2"])["freqs_cm1"],
            hr.harmonic_analysis(m["opt"]["symbols"], m["opt"]["coords_ang"], m["opt"]["hessian_ha_bohr2"])["inertia_amu_ang2"],
            hr.harmonic_analysis(m["opt"]["symbols"], m["opt"]["coords_ang"], m["opt"]["hessian_ha_bohr2"])["is_linear"],
            T_K=298.15, rot_sym=m["sigma"], spin=m["opt"]["spin"],
        )["G_1M_rrho_ha"]
        for m in p_mons
    )
    dG_rxn_sep_tzvp = (G_p_sep_298 - G_r_sep_298) * hr.HA_TO_KCAL_MOL

    # Atom/charge check across IRC endpoints too
    acb_irc = hr.verify_atom_charge_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"],
        ts_res["symbols"], ts_res["charge"], ts_res["spin"],
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )

    k298_t = kin_tzvp["by_temperature"]["298.15K"]
    record: Dict[str, Any] = {
        "id": name,
        "equation": spec["equation"],
        "category": spec["category"],
        "ring_type": spec["ring_type"],
        "key_atoms_note": spec["key_atoms_note"],
        "reactant_monomers": spec["reactant_monomers"],
        "product_monomers": spec["product_monomers"],
        "n_atoms": len(syms),
        "charge": charge,
        "spin": spin,
        "ts_verified": bool(ts_res["ts_verified"]),
        "irc_verified": bool(irc_res["irc_connected"] and acb_irc["balanced"]),
        "bond_change_observed": bool(bond_change),
        "reactant_bonds": r_bonds,
        "product_bonds": p_bonds,
        "atom_charge_balance": acb_mon,
        "atom_charge_balance_irc": acb_irc,
        "irc_orientation_swapped": bool(swapped),
        "bond_signature_mismatch_score": int(min(score_ab, score_ba)),
        "reactant": _serialize_stationary(r_res),
        "ts": _serialize_stationary(ts_res),
        "product": _serialize_stationary(p_res),
        "xyz_blocks": {
            "reactant": _build_xyz_block(syms, r_res["coords_ang"], f"{name} RC E_svp={r_res['energy_ha']:.6f}"),
            "ts": _build_xyz_block(syms, ts_res["coords_ang"], f"{name} TS nu*={ts_res['imag_freq_cm1']:.1f}cm-1 E_svp={ts_res['energy_ha']:.6f}"),
            "product": _build_xyz_block(syms, p_res["coords_ang"], f"{name} PC E_svp={p_res['energy_ha']:.6f}"),
        },
        "tzvp_single_points": {"reactant": sp_r, "ts": sp_t, "product": sp_p},
        "native_thermo_crosscheck": {"reactant": tx_r, "ts": tx_t, "product": tx_p},
        "dG_rxn_separated_1M_298K_tzvp_kcal_mol": round(dG_rxn_sep_tzvp, 4),
        "kinetics_svp": kin_svp,
        "kinetics_tzvp_sp": kin_tzvp,
        "irc_path_summary": {
            "both_endpoints_minima": bool(irc_res["both_endpoints_minima"]),
            "endpoints_distinct": bool(irc_res["endpoints_distinct"]),
            "delta_A": irc_res["delta_A"],
            "n_path_frames": len(frames),
            "ts_frame_index": len(frames) // 2,
            "xyz_path_frames": frames,
        },
        "wall_s": round(time.time() - t0_all, 2),
    }

    with open(out_ckpt_json, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    with open(out_ckpt_pkl, "wb") as f:
        pickle.dump({"record": record, "ts_res": ts_res, "r_res": r_res, "p_res": p_res}, f)

    _log(
        f"[{name}] COMPLETE TZVP//SVP 298.15K: dG‡={k298_t['dG_dag_fwd_rrho_kcal_mol']:.4f} kcal/mol, "
        f"dG_rxn={k298_t['dG_rxn_rrho_kcal_mol']:.4f}, nu*={ts_res['imag_freq_cm1']:.1f} cm-1, "
        f"t1/2({k298_t['primary_tunneling_method']})={k298_t['primary_half_life_human']}, "
        f"closure_err={k298_t['thermodynamic_closure_err_kcal_mol']:.1e}, wall={record['wall_s']:.1f}s"
    )
    return record


def build_selectivity_and_tar_analysis(results: Dict[str, Any], monomer_cache: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compare verified TSs head-to-head vs Rung 3 TS8_CH2O_3H2O_w2 and compute Cannizzaro races."""
    analysis: Dict[str, Any] = {
        "rung3_anchor": RUNG3_TS8_ANCHOR,
        "ch2o_hydration_vs_strecker_R11": None,
        "cannizzaro_vs_strecker_and_hydration": None,
        "hcn_hydrolysis_drain_cascade": None,
    }
    RT_298 = hr.R_KCAL_MOL_K * 298.15

    # 1. Strecker vs CH2O hydration (TS8 anchor)
    if "TS_R11_strecker_w1" in results and results["TS_R11_strecker_w1"].get("kinetics_tzvp_sp"):
        st = results["TS_R11_strecker_w1"]["kinetics_tzvp_sp"]["by_temperature"]["298.15K"]
        dg_st = float(st["dG_dag_fwd_rrho_kcal_mol"])
        k_st = float(st["primary_k_s_inv"])
        ddg = dg_st - RUNG3_TS8_ANCHOR["dG_dag_fwd_rrho_kcal_mol"]
        st_mm = st.get("separated_multimolecular", {})
        ts8_k_pseudo = RUNG3_TS8_ANCHOR["k_pseudo_55p5M_s_inv"]
        # Effective CH2O-loss rate via Strecker at [HCN]=0.1 M, [H2O]=55.5 M
        k_st_eff_01M = float(st_mm.get("k_pseudo_s_inv", 0.0)) * DEFAULT_FEED_M
        analysis["ch2o_hydration_vs_strecker_R11"] = {
            "strecker_unimol_dG_dag_kcal_mol": dg_st,
            "hydration_anchor_unimol_dG_dag_kcal_mol": RUNG3_TS8_ANCHOR["dG_dag_fwd_rrho_kcal_mol"],
            "ddG_dag_strecker_minus_hydration_kcal_mol": round(ddg, 4),
            "strecker_primary_t_half_298K": st["primary_half_life_human"],
            "hydration_anchor_t_half_298K": "145.65 ms (Eckart) / 181.66 ms (Wigner)",
            "unimol_rate_ratio_strecker_over_hydration": k_st / RUNG3_TS8_ANCHOR["k_eckart_298K_s_inv"],
            "multimol_at_0p1M_HCN_55p5M_H2O": {
                "k_strecker_eff_s_inv": k_st_eff_01M,
                "k_hydration_eff_s_inv": ts8_k_pseudo,
                "branching_ratio_strecker_over_hydration": (k_st_eff_01M / ts8_k_pseudo) if ts8_k_pseudo > 0 else None,
                "strecker_dG_dag_1M_kcal_mol": st_mm.get("dG_dag_1M_rrho_kcal_mol"),
                "hydration_dG_dag_55p5M_kcal_mol": RUNG3_TS8_ANCHOR["dG_dag_55p5M_multimol_kcal_mol"],
            },
            "verdict": (
                "Strecker C-C formation outruns CH2O hydration"
                if ddg < 0 else
                f"CH2O hydration mask is {ddg:.2f} kcal/mol lower than Strecker unimolecular TS; "
                "most CH2O sits reversibly masked as methanediol CH2(OH)2."
            ),
        }

    # 2. Cannizzaro tar trap (exact PySCF bimolecular + explicitly tagged pKa speciation sweep)
    if "TS_Cannizzaro_OH" in results and results["TS_Cannizzaro_OH"].get("kinetics_tzvp_sp"):
        can = results["TS_Cannizzaro_OH"]["kinetics_tzvp_sp"]["by_temperature"]["298.15K"]
        can_mm = can.get("separated_multimolecular", {})
        k_cann_1M = float(can_mm.get("k_std_1M_primary", 0.0))

        # Hydration equilibrium from our own TZVP//SVP monomers (CH2O + H2O <-> CH2(OH)2)
        if all(m in monomer_cache for m in ("CH2O", "H2O", "CH2(OH)2")):
            def _g1M(mname: str) -> float:
                m = monomer_cache[mname]
                mo = m["opt"]
                ha = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
                return hr.compute_rrho_thermo(
                    m["tzvp_sp"]["energy_ha"], mo["symbols"], mo["coords_ang"], ha["freqs_cm1"],
                    ha["inertia_amu_ang2"], ha["is_linear"], T_K=298.15, rot_sym=m["sigma"], spin=mo["spin"],
                )["G_1M_rrho_ha"]
            dG_hyd_sep = (_g1M("CH2(OH)2") - _g1M("CH2O") - _g1M("H2O")) * hr.HA_TO_KCAL_MOL
        else:
            dG_hyd_sep = RUNG3_TS8_ANCHOR["dG_rxn_rrho_kcal_mol"]

        K_hyd_55p5 = math.exp(-dG_hyd_sep / RT_298) * BULK_WATER_M  # [CH2(OH)2] / [CH2O]_free
        frac_free = 1.0 / (1.0 + K_hyd_55p5)
        frac_hyd = K_hyd_55p5 / (1.0 + K_hyd_55p5)

        # EXPLORATORY speciation table using literature pKa(methanediol) ~ 13.3 (NOT PySCF!)
        speciation_sweep = []
        for pka in (12.5, 13.3, 14.0):
            for pH in (7.0, 8.0, 9.0, 10.0):
                ch2o_tot = DEFAULT_FEED_M
                c_free = ch2o_tot * frac_free
                c_hyd = ch2o_tot * frac_hyd
                # [CH2(OH)O-] = [CH2(OH)2] * 10^(pH - pKa) / (1 + 10^(pH - pKa))
                ratio_ion = 10.0 ** (pH - pka)
                c_anion = c_hyd * (ratio_ion / (1.0 + ratio_ion))
                # v_Cann = k_Cann_1M * [CH2O]_free * [CH2(OH)O-] (M/s); 2 CH2O consumed per turnover
                v_cann_M_s = k_cann_1M * c_free * c_anion
                k_loss_s_inv = (2.0 * v_cann_M_s) / ch2o_tot
                t_half_loss = math.log(2.0) / k_loss_s_inv if k_loss_s_inv > 0 else float("inf")
                row = {
                    "pKa_lit_estimate_NOT_pyscf": pka,
                    "pH": pH,
                    "CH2O_total_M": ch2o_tot,
                    "CH2O_free_M": c_free,
                    "CH2OH2_M": c_hyd,
                    "CH2OHO_minus_M": c_anion,
                    "v_Cannizzaro_M_s": v_cann_M_s,
                    "k_CH2O_loss_pseudo_s_inv": k_loss_s_inv,
                    "t_half_CH2O_loss_s": t_half_loss,
                    "t_half_CH2O_loss_human": hr.format_clock_time(t_half_loss),
                }
                speciation_sweep.append(row)

        analysis["cannizzaro_vs_strecker_and_hydration"] = {
            "pure_pyscf_bimolecular": {
                "dG_dag_unimol_complex_298K_kcal_mol": can["dG_dag_fwd_rrho_kcal_mol"],
                "dG_dag_1M_298K_kcal_mol": can_mm.get("dG_dag_1M_rrho_kcal_mol"),
                "dG_rxn_complex_298K_kcal_mol": can["dG_rxn_rrho_kcal_mol"],
                "dG_rxn_separated_1M_298K_kcal_mol": results["TS_Cannizzaro_OH"].get("dG_rxn_separated_1M_298K_tzvp_kcal_mol"),
                "k_Cann_1M_primary_M_inv_s_inv": k_cann_1M,
                "half_life_1M_human": can_mm.get("half_life_1M_human"),
                "half_life_complex_human": can["primary_half_life_human"],
                "warning": "Exact PySCF barrier for elementary CH2O + CH2(OH)O- step (zero pKa assumption).",
            },
            "ch2o_hydration_equilibrium_used": {
                "dG_hyd_sep_1M_298K_kcal_mol": round(dG_hyd_sep, 4),
                "K_hyd_times_55p5": round(K_hyd_55p5, 2),
                "frac_free_CH2O": round(frac_free, 6),
                "frac_methanediol": round(frac_hyd, 6),
                "note": "Computed directly from DF-B3LYP/def2-TZVP//SVP IEF-PCM monomer thermochemistry; note aqueous H-bond explicit-water corrections can shift K_hyd significantly.",
            },
            "exploratory_pH_speciation_sweep": {
                "provenance_tag": "EXPLORATORY_LITERATURE_PKA_NOT_PYSCF",
                "note": "Literature pKa(CH2(OH)2) ~ 13.3 (range 12.5-14.0) used ONLY to convert exact PySCF k_Cann(M^-1 s^-1) into pH-dependent loss rate at [CH2O]_tot = 0.1 M. Never cited as ab initio.",
                "rows": speciation_sweep,
            },
        }

    # 3. HCN hydrolysis drain cascade (TS_R08_w1 + TS_R08_taut)
    if "TS_R08_w1" in results or "TS_R08_taut" in results:
        drain = {}
        for k in ("TS_R08_w1", "TS_R08_taut"):
            if k in results and results[k].get("kinetics_tzvp_sp"):
                b = results[k]["kinetics_tzvp_sp"]["by_temperature"]["298.15K"]
                drain[k] = {
                    "dG_dag_unimol_kcal_mol": b["dG_dag_fwd_rrho_kcal_mol"],
                    "dG_rxn_unimol_kcal_mol": b["dG_rxn_rrho_kcal_mol"],
                    "primary_tunneling_method": b["primary_tunneling_method"],
                    "primary_half_life_human": b["primary_half_life_human"],
                    "dG_dag_55p5M_kcal_mol": b.get("separated_multimolecular", {}).get("dG_dag_at_partner_conc_rrho_kcal_mol"),
                    "half_life_55p5M_human": b.get("separated_multimolecular", {}).get("half_life_pseudo_human"),
                }
        analysis["hcn_hydrolysis_drain_cascade"] = drain
    return analysis


def _write_output(results: Dict[str, Any], monomer_cache: Dict[str, Dict[str, Any]], t_start: float,
                  attempted: List[str], skipped_for_budget: List[str]) -> None:
    analysis = build_selectivity_and_tar_analysis(results, monomer_cache)
    mon_summary = {}
    for mname, m in monomer_cache.items():
        mon_summary[mname] = {
            "sigma": m["sigma"],
            "stationary": _serialize_stationary(m["opt"]),
            "tzvp_sp": m["tzvp_sp"],
            "native_thermo_crosscheck": m["native_thermo_crosscheck"],
        }

    verified_ts = [k for k, v in results.items() if v.get("ts_verified")]
    verified_irc = [k for k, v in results.items() if v.get("irc_verified")]
    payload = {
        "schema_version": "1.0",
        "rung": 4,
        "sprint": 1,
        "cycle_id": "exp21_rung4_self_copying_loop_marathon",
        "expert_id": "prebiotic_tar_chemist",
        "method": {
            "opt_and_hessian": f"DF-{XC}/{OPT_BASIS} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, lebedev_order={LEBEDEV_ORDER}, grid_level={GRID_LEVEL}, conv_tol={CONV_TOL})",
            "single_point_upgrade": f"DF-{XC}/{SP_BASIS} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, lebedev_order={LEBEDEV_ORDER}, grid_level={GRID_LEVEL}, conv_tol={CONV_TOL})",
            "symmetry": False,
            "zero_fitted_rate_constants": True,
            "pyscf_threads": 1,
            "native_thermo_crosscheck": "pyscf.hessian.thermo.thermo(mf, har['freq_au'], T, 101325.0)",
            "eckart_breakdown_threshold_cm1": ECKART_BREAKDOWN_CM1,
        },
        "declared_assumptions": [
            "T=298.15 K (plus 353.15 K vent sweep), P=1 atm, eps=78.4 (IEF-PCM continuum water, lebedev_order=11, grid_level=3)",
            "Rigid-rotor harmonic-oscillator (RRHO) with Grimme quasi-RRHO reported side-by-side",
            "When |nu*| > 1800 cm^-1, conservative Wigner tunneling is reported as primary due to Eckart parabolic breakdown",
            "Single-point def2-TZVP energy upgrades evaluated on DF-B3LYP/def2-SVP geometries (TZVP//SVP)",
            "Exploratory pH 7-10 Cannizzaro speciation uses literature pKa(CH2(OH)2)~13.3 (explicitly tagged NOT PySCF); elementary bimolecular k_Cann is 100% pure PySCF",
        ],
        "rung3_scaffold_policy": "Read ONLY ts_scaffolds['TS_R08_w1'] and ts_scaffolds['TS_R08_taut'] 3D coordinates from Rung 3 sprint1_relay_scaffolds.json; zero stale BUG-01 nested fields read.",
        "summary": {
            "monomers_verified_n_imag_0": sum(1 for m in monomer_cache.values() if m["opt"]["n_imag"] == 0),
            "monomers_total": len(monomer_cache),
            "ts_attempted": attempted,
            "ts_skipped_for_budget": skipped_for_budget,
            "ts_verified_n_imag_1": verified_ts,
            "ts_irc_verified": verified_irc,
            "max_thermo_crosscheck_err_kcal_mol": max(
                [abs(m["native_thermo_crosscheck"]["diff_hr_minus_native_kcal_mol"]) for m in monomer_cache.values()] + [0.0]
            ),
            "total_scf_calls": _SCF_COUNT,
            "elapsed_wall_s": round(time.time() - t_start, 2),
        },
        "monomers": mon_summary,
        "transition_states": results,
        "selectivity_and_tar_analysis": analysis,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _log(f"Wrote {OUTPUT_JSON} ({len(verified_ts)} TS verified, {len(verified_irc)} IRC verified, elapsed={time.time()-t_start:.1f}s)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--targets", nargs="*",
        default=["TS_R11_strecker_w1", "TS_Cannizzaro_OH", "TS_R08_w1", "TS_R08_taut"],
        help="Ordered list of TS targets to compute.",
    )
    parser.add_argument(
        "--soft-budget-min", type=float, default=20.0,
        help="Soft wall-clock minutes before skipping remaining targets (always finishes current TS checkpoint).",
    )
    parser.add_argument("--monomers-only", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    ts_specs = build_ts_specs()
    # Validate targets and gather needed monomers
    targets = [t for t in args.targets if t in ts_specs]
    needed_monomers: List[str] = []
    for t in targets:
        for m in ts_specs[t]["reactant_monomers"] + ts_specs[t]["product_monomers"]:
            if m not in needed_monomers:
                needed_monomers.append(m)
    # Include CH2(OH)2 for CH2O hydration equilibrium if Cannizzaro is requested
    if "TS_Cannizzaro_OH" in targets and "CH2(OH)2" not in needed_monomers:
        needed_monomers.append("CH2(OH)2")

    _log(f"=== Rung 4 Sprint 1 [SME-3] Start | targets={targets} | needed_monomers={needed_monomers} | budget={args.soft_budget_min} min ===")
    monomer_cache: Dict[str, Dict[str, Any]] = {}
    if args.monomers_only:
        for m in needed_monomers:
            monomer_cache[m] = get_or_opt_monomer(m)
        _write_output({}, monomer_cache, t_start, [], targets)
        return
    # Preload any already-cached monomers (instant disk read)
    for m in needed_monomers:
        pkl_m = CKPT_DIR / f"mon_{m}.pkl"
        if pkl_m.exists():
            with open(pkl_m, "rb") as fm:
                monomer_cache[m] = pickle.load(fm)

    results: Dict[str, Any] = {}
    attempted: List[str] = []
    skipped: List[str] = []
    for t_name in targets:
        elapsed_min = (time.time() - t_start) / 60.0
        # Always run if a complete checkpoint already exists!
        has_ckpt = (CKPT_DIR / f"{t_name}_complete.json").exists() and (CKPT_DIR / f"{t_name}_complete.pkl").exists()
        if not has_ckpt and elapsed_min >= args.soft_budget_min and results:
            _log(f"[{t_name}] SKIPPED (elapsed {elapsed_min:.1f} min >= soft budget {args.soft_budget_min:.1f} min)")
            skipped.append(t_name)
            continue
        attempted.append(t_name)
        results[t_name] = run_single_ts(t_name, ts_specs[t_name], monomer_cache)
        _write_output(results, monomer_cache, t_start, attempted, skipped)

    _write_output(results, monomer_cache, t_start, attempted, skipped)
    _log("=== Rung 4 Sprint 1 [SME-3] Finished ===")


if __name__ == "__main__":
    main()
