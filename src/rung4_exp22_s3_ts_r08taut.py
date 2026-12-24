#!/usr/bin/env python3
"""
Rung 4 exp22 Sprint #3 — [SME-3] prebiotic_tar_chemist

Resume TS_R08_taut_w1 (HN=CHOH + H2O -> HCONH2 + H2O, 9 atoms, 34 e-, q=0, spin=0)
directly from Sprint #2 checkpoint:
  results/rung4_self_copying_loop/checkpoints/_pkl_exp22/exp22_s2_r08_taut_w1_state.pkl

Three modular CLI phases (each safely <= 420 s on 1 dedicated core):
  1. --phase prfo   : 8-14 (configurable) Bofill-updated Baker P-RFO steps with adaptive
                      trust radius in [0.08, 0.18] Bohr (NO intermediate exact Hessians!),
                      tracking mode overlap with Sprint #2 mode 0 (92.25% H5+H8 relay).
                      Checkpoints every accepted step to exp22_s3_r08_taut_w1_*.
  2. --phase verify : Single final exact analytical Hessian (~177 s) at the checkpointed
                      geometry; verifies ts_verified = (N_imag == 1, nu* <= -50 cm^-1,
                      maxF <= 0.030 eV/A). Keeps irc_verified = False.
  3. --phase post   : Runs ONLY when ts_verified == True:
                        - TS SPs: SVP(eps=60.9), TZVP(eps=78.4, 60.9), gas(SVP, TZVP)
                          + TZVP(eps=78.4, stratmann) grid-sensitivity check
                        - Gas Boys-Bernardi CP BSSE (0..5 CH3NO vs 6..8 H2O) with
                          explicit covalent-bond-sharing caveat (Safdi S1)
                        - Matched-grid SPs (original_becke) on verified N_imag=0 monomer
                          geometries from sprint2_formose_valleys.json (HN=CHOH, H2O) and
                          exp22_s1_valleys.json (HCONH2) + exact grid-shift disclosure
                        - Eyring + Wigner kinetics & half-lives (55.5 M water, 298.15 K
                          and 353.15 K, eps=78.4 and eps=60.9, qRRHO and RRHO)

Strict protocol:
  - 1 dedicated CPU core (OMP/OPENBLAS/MKL/NUMEXPR=1, pyscf.lib.num_threads(1))
  - symmetry=False, NO FixAtoms, NO hardcoded machine paths, explicit auxbasis='def2-universal-jkfit'
  - Explicit Becke grid disclosure (original_becke vs stratmann; Safdi S2 LOW #2)
  - Does NOT overwrite exp22_s1_* or exp22_s2_* outputs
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
from pyscf.dft import gen_grid

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import rung3_hill_referee as hr  # noqa: E402
import rung4_formose_barriers_s2 as s2  # noqa: E402

# ---------------------------------------------------------------------------
# Repository-relative paths (zero hardcoded machine paths)
# ---------------------------------------------------------------------------
RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PKL_DIR = CKPT_DIR / "_pkl_exp22"

S2_STATE_PKL = PKL_DIR / "exp22_s2_r08_taut_w1_state.pkl"
S2_OUTPUT_JSON = RESULTS_DIR / "exp22_s2_ts_f1_and_r08taut.json"

S3_STATE_PKL = PKL_DIR / "exp22_s3_r08_taut_w1_state.pkl"
S3_STEPS_JSON = CKPT_DIR / "exp22_s3_r08_taut_w1_steps.json"
S3_OUTPUT_JSON = RESULTS_DIR / "exp22_s3_ts_r08taut.json"
LIVE_LOG = CKPT_DIR / "exp22_s3_r08_live.log"

SP2_VALLEYS_JSON = RESULTS_DIR / "sprint2_formose_valleys.json"
S1_VALLEYS_JSON = RESULTS_DIR / "exp22_s1_valleys.json"

# ---------------------------------------------------------------------------
# Constants & rubric thresholds
# ---------------------------------------------------------------------------
AUXBASIS = "def2-universal-jkfit"
EPS_298 = 78.4
EPS_353 = 60.9
BULK_WATER_M = 55.5

RUBRIC_FMAX_EV_A = 0.030
ACCEPT_FMAX_EV_A = 0.025
ACCEPT_RMS_EV_A = 0.015
TIGHT_FMAX_EV_A = 0.008
TIGHT_RMS_EV_A = 0.005
IMAG_CEILING_CM1 = -50.0

BOHR_TO_ANG = 1.0 / hr.ANG_TO_BOHR
TR_MIN_BOHR = 0.08
TR_MAX_BOHR = 0.18
TR_INIT_BOHR = 0.14
TR_FLOOR_ON_REJECT_BOHR = 0.04  # emergency backoff only on spike reject

SYMBOLS = ["C", "H", "N", "H", "O", "H", "O", "H", "H"]
ATOMIC_Z = {"C": 6, "N": 7, "O": 8, "H": 1}
CHARGE = 0
SPIN = 0

R08_KEY_PAIRS = [
    ("O4-H5", 4, 5),
    ("H5-Ow", 5, 6),
    ("Ow-H8", 6, 8),
    ("H8-N2", 8, 2),
    ("C-N", 0, 2),
    ("C-O4", 0, 4),
]
R08_MODE_BREAK = [(4, 5), (6, 8)]
R08_MODE_FORM = [(5, 6), (8, 2)]

# Exact PySCF grid disclosure for default s2._build_pyscf_mf_s2
PRIMARY_BECKE_SCHEME = "original_becke"
PRIMARY_PRUNE = "nwchem_prune"
PRIMARY_RADI = "treutler_ahlrichs"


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


def _forces_metrics(grad_ha_bohr: np.ndarray) -> Tuple[float, float]:
    forces_ev = -np.asarray(grad_ha_bohr, dtype=float) * hr.HA_PER_BOHR_TO_EV_PER_ANG
    max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
    rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))
    return max_f, rms_f


def _per_atom_forces_dict(symbols: Sequence[str], grad_ha_bohr: np.ndarray) -> Dict[str, float]:
    forces_ev = -np.asarray(grad_ha_bohr, dtype=float) * hr.HA_PER_BOHR_TO_EV_PER_ANG
    return {f"{i}_{s}": round(float(np.linalg.norm(forces_ev[i])), 4) for i, s in enumerate(symbols)}


def _coords_list(symbols: Sequence[str], coords_ang: np.ndarray) -> List[List[float]]:
    c = s2.shift_to_com(symbols, coords_ang)
    return [[round(float(x), 6) for x in row] for row in c]


def _xyz_block(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    c = s2.shift_to_com(symbols, coords_ang)
    lines = [str(len(symbols)), comment]
    for s, row in zip(symbols, c):
        lines.append(f"{s:<2s} {row[0]:12.6f} {row[1]:12.6f} {row[2]:12.6f}")
    return "\n".join(lines)


def _h_participation(symbols: Sequence[str], mode_mw: np.ndarray) -> Dict[str, float]:
    vec = np.asarray(mode_mw, dtype=float).reshape(len(symbols), 3)
    contrib = np.sum(vec ** 2, axis=1)
    tot = float(np.sum(contrib)) or 1.0
    contrib = contrib / tot
    return {str(i): round(float(contrib[i]), 4) for i, s in enumerate(symbols) if s == "H"}


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / (np.linalg.norm(b1) + 1e-16)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.degrees(np.arctan2(y, x)))


def _hess_low_freqs_and_relay_ov(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    H_2d: np.ndarray,
    masses: np.ndarray,
    ref_mode_mw: np.ndarray,
) -> Tuple[List[float], int, int, float]:
    """Quick spectral diagnostic on current (exact or Bofill) Hessian without DFT calls."""
    ha = hr.harmonic_analysis(symbols, coords_ang, H_2d, masses_amu=masses)
    freqs = [round(float(f), 2) for f in ha["freqs_cm1"][:4]]
    n_neg = int(ha["n_imag"])
    ovs = [abs(float(np.dot(ha["modes_mw"][:, i], ref_mode_mw))) for i in range(min(4, ha["modes_mw"].shape[1]))]
    best_i = int(np.argmax(ovs))
    return freqs, n_neg, best_i, float(ovs[best_i])


def _save_s3_ckpt(state: Dict[str, Any]) -> None:
    PKL_DIR.mkdir(parents=True, exist_ok=True)
    with open(S3_STATE_PKL, "wb") as fh:
        pickle.dump(state, fh)
    cur = np.asarray(state["coords_ang"], dtype=float)
    s2._save_json(
        S3_STEPS_JSON,
        {
            "id": "TS_R08_taut_w1",
            "sprint": 3,
            "source_checkpoint": str(S2_STATE_PKL.relative_to(REPO_ROOT)),
            "xc": s2.XC,
            "opt_basis": "def2-SVP",
            "auxbasis": AUXBASIS,
            "solvent_model": s2.SOLVENT_MODEL,
            "eps": EPS_298,
            "grid_level": 2,
            "lebedev_order": 17,
            "becke_scheme": PRIMARY_BECKE_SCHEME,
            "prune": PRIMARY_PRUNE,
            "radi_method": PRIMARY_RADI,
            "symmetry": False,
            "fixed_atoms": False,
            "n_exact_hess": int(state["n_exact_hess"]),
            "hess_exact_at_latest": bool(state["hess_exact"]),
            "trust_bohr": round(float(state["trust_A"]) * hr.ANG_TO_BOHR, 4),
            "trust_A": round(float(state["trust_A"]), 5),
            "latest_energy_ha": round(float(state["energy_ha"]), 9),
            "latest_max_force_eV_A": round(float(_forces_metrics(state["grad_ha_bohr"])[0]), 6),
            "latest_rms_force_eV_A": round(float(_forces_metrics(state["grad_ha_bohr"])[1]), 6),
            "latest_key_distances_A": s2.pair_distances(cur, R08_KEY_PAIRS),
            "latest_coords_ang": _coords_list(SYMBOLS, cur),
            "history_s3": state["history_s3"],
        },
    )


def _compute_sp_grid(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    *,
    solvent_model: Optional[str] = s2.SOLVENT_MODEL,
    eps: float = EPS_298,
    grid_level: int = 3,
    lebedev_order: int = 17,
    becke_scheme: str = PRIMARY_BECKE_SCHEME,
    charge: int = 0,
    spin: int = 0,
) -> Dict[str, Any]:
    """Single-point DFT energy with explicit Becke scheme disclosure (original_becke or stratmann)."""
    t0 = time.time()
    c_com = s2.shift_to_com(symbols, coords_ang)
    mol = hr.build_pyscf_mol(symbols, c_com, basis=basis, charge=charge, spin=spin)
    mf = dft.RKS(mol).density_fit(auxbasis=AUXBASIS)
    mf.xc = s2.XC
    mf.grids.level = int(grid_level)
    if becke_scheme == "stratmann":
        mf.grids.becke_scheme = gen_grid.stratmann
    elif becke_scheme == "original_becke":
        mf.grids.becke_scheme = gen_grid.original_becke
    else:
        raise ValueError(f"Unsupported becke_scheme: {becke_scheme!r}")
    mf.conv_tol = s2.CONV_TOL
    mf.max_cycle = 140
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
        raise RuntimeError(f"SP {s2.XC}/{basis} ({solvent_model}, eps={eps}, {becke_scheme}) failed to converge.")

    dip_com = s2.com_dipole_debye(mf, symbols, c_com, charge)
    return {
        "energy_ha": float(mf.e_tot),
        "basis": basis,
        "xc": s2.XC,
        "auxbasis": AUXBASIS,
        "grid_level": int(grid_level),
        "lebedev_order": int(lebedev_order) if solvent_model else None,
        "becke_scheme": getattr(mf.grids.becke_scheme, "__name__", becke_scheme),
        "prune": getattr(mf.grids.prune, "__name__", str(mf.grids.prune)),
        "radi_method": getattr(mf.grids.radi_method, "__name__", str(mf.grids.radi_method)),
        "solvent_model": solvent_model or "gas",
        "eps": float(eps) if solvent_model else None,
        "dipole_com_debye": round(dip_com, 4),
        "cycles": int(mf.cycles),
        "wall_s": round(time.time() - t0, 2),
    }


def _gas_dft_energy(
    atom_spec: List[Tuple[str, Tuple[float, float, float]]],
    basis_spec: Any,
    basis_name: str,
    grid_level: int,
    becke_scheme: str = PRIMARY_BECKE_SCHEME,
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
    mf.grids.becke_scheme = gen_grid.original_becke if becke_scheme == "original_becke" else gen_grid.stratmann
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


def run_boys_bernardi_bsse_2frag(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    idx_a: List[int],
    idx_b: List[int],
    basis: str,
    grid_level: int,
    label_a: str,
    label_b: str,
    caveat: str,
) -> Dict[str, Any]:
    t0 = time.time()
    c = s2.shift_to_com(symbols, coords_ang)
    atom_a = [(symbols[i], tuple(float(x) for x in c[i])) for i in idx_a]
    atom_b = [(symbols[i], tuple(float(x) for x in c[i])) for i in idx_b]
    ghost_a = [(f"X-{symbols[i]}", tuple(float(x) for x in c[i])) for i in idx_a]
    ghost_b = [(f"X-{symbols[i]}", tuple(float(x) for x in c[i])) for i in idx_b]
    uniq_syms = sorted(set(symbols[i] for i in idx_a + idx_b))
    bdict: Dict[str, str] = {}
    for sym in uniq_syms:
        bdict[sym] = basis
        bdict[f"X-{sym}"] = basis

    e_ab = _gas_dft_energy(atom_a + atom_b, basis, f"{basis}_AB", grid_level, PRIMARY_BECKE_SCHEME)
    e_a_alone = _gas_dft_energy(atom_a, basis, f"{basis}_A", grid_level, PRIMARY_BECKE_SCHEME)
    e_b_alone = _gas_dft_energy(atom_b, basis, f"{basis}_B", grid_level, PRIMARY_BECKE_SCHEME)
    e_a_ghost = _gas_dft_energy(atom_a + ghost_b, bdict, f"{basis}_A_ghostB", grid_level, PRIMARY_BECKE_SCHEME)
    e_b_ghost = _gas_dft_energy(atom_b + ghost_a, bdict, f"{basis}_B_ghostA", grid_level, PRIMARY_BECKE_SCHEME)

    bsse_a_ha = e_a_alone - e_a_ghost
    bsse_b_ha = e_b_alone - e_b_ghost
    bsse_ha = bsse_a_ha + bsse_b_ha
    e_int_raw_kcal = (e_ab - e_a_alone - e_b_alone) * hr.HA_TO_KCAL_MOL
    bsse_kcal = bsse_ha * hr.HA_TO_KCAL_MOL
    e_int_cp_kcal = e_int_raw_kcal + bsse_kcal
    return {
        "basis": basis,
        "auxbasis": AUXBASIS,
        "grid_level": int(grid_level),
        "becke_scheme": PRIMARY_BECKE_SCHEME,
        "prune": PRIMARY_PRUNE,
        "radi_method": PRIMARY_RADI,
        "phase": "gas",
        "fragment_A": label_a,
        "fragment_B": label_b,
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
        "covalent_bond_sharing_caveat": caveat,
        "wall_s": round(time.time() - t0, 2),
    }


def _inertia_principal_amu_ang2(symbols: Sequence[str], coords_ang: np.ndarray) -> Tuple[List[float], bool]:
    """Principal moments of inertia (amu * A^2) matching harmonic_analysis."""
    masses = hr.get_masses_amu(symbols)
    c = s2.shift_to_com(symbols, coords_ang)
    I = np.zeros((3, 3), dtype=float)
    for m, (x, y, z) in zip(masses, c):
        I[0, 0] += m * (y * y + z * z)
        I[1, 1] += m * (x * x + z * z)
        I[2, 2] += m * (x * x + y * y)
        I[0, 1] -= m * x * y
        I[0, 2] -= m * x * z
        I[1, 2] -= m * y * z
    I[1, 0] = I[0, 1]
    I[2, 0] = I[0, 2]
    I[2, 1] = I[1, 2]
    evals = np.sort(np.linalg.eigvalsh(I))
    is_lin = bool(evals[0] < 1e-4)
    return [float(x) for x in evals], is_lin


def _load_verified_monomer(
    source_json: Path,
    species_key: str,
    expected_rot_sym: int,
) -> Dict[str, Any]:
    """Load verified N_imag=0 monomer geometry + frequencies + inertia from valley archive."""
    data = json.loads(source_json.read_text(encoding="utf-8"))
    rec = data["valleys"][species_key]
    assert int(rec["n_imag"]) == 0, f"{species_key} in {source_json.name} has n_imag={rec['n_imag']}"
    symbols = list(rec["symbols"])
    coords = s2.shift_to_com(symbols, np.asarray(rec["coords_ang"], dtype=float))
    inertia, is_lin = _inertia_principal_amu_ang2(symbols, coords)
    # freq_au_real in valley files stores freq_cm1 / HESS_MW_TO_CM1
    freqs_cm1 = [float(f) * float(hr.HESS_MW_TO_CM1) for f in rec["freq_au_real"]]
    # Sanity cross-check against freqs_real_min5_cm1
    min5_expected = [float(x) for x in rec["freqs_real_min5_cm1"]]
    max_diff = max(abs(freqs_cm1[i] - min5_expected[i]) for i in range(min(len(min5_expected), len(freqs_cm1))))
    assert max_diff < 0.05, f"Frequency conversion mismatch for {species_key}: max_diff={max_diff:.4f} cm^-1"

    return {
        "key": species_key,
        "source_file": str(source_json.relative_to(REPO_ROOT)),
        "source_method_opt_hess": rec.get("method_opt_hess"),
        "source_method_sp": rec.get("method_sp"),
        "source_E_svp_ha": float(rec["E_svp_ha"]),
        "source_E_tzvp_ha": float(rec["E_tzvp_ha"]),
        "source_sigma_pyscf": int(rec.get("sigma_pyscf", 1)),
        "source_sigma_ideal": int(rec.get("sigma_ideal", expected_rot_sym)),
        "source_ZPE_298K_kcal_mol": float(rec["thermo_298K_qrrho"]["ZPE_kcal_mol"]),
        "source_G_1M_qrrho_298K_ha": float(rec["thermo_298K_qrrho"]["G_1M_sigma_ideal_ha"]),
        "symbols": symbols,
        "coords_ang": _coords_list(symbols, coords),
        "n_imag": int(rec["n_imag"]),
        "max_force_eV_A": float(rec["max_force_eV_A"]),
        "rot_sym": int(expected_rot_sym),
        "is_linear": is_lin,
        "inertia_amu_ang2": [round(x, 6) for x in inertia],
        "freqs_cm1": [round(f, 3) for f in freqs_cm1],
    }


def _eyring_wigner_bundle(
    ts_coords: np.ndarray,
    ts_freqs_cm1: Sequence[float],
    ts_inertia: Sequence[float],
    ts_is_linear: bool,
    ts_sp: Dict[str, Any],
    reac_mono: Dict[str, Any],
    prod_mono: Dict[str, Any],
    h2o_mono: Dict[str, Any],
    nu_imag_cm1: float,
) -> Dict[str, Any]:
    """Compute Eyring + Wigner kinetics at 298.15 K and 353.15 K in bulk 55.5 M water."""
    ts_coords_arr = np.asarray(ts_coords, dtype=float)
    r_coords = np.asarray(reac_mono["coords_ang"], dtype=float)
    p_coords = np.asarray(prod_mono["coords_ang"], dtype=float)
    w_coords = np.asarray(h2o_mono["coords_ang"], dtype=float)

    results: Dict[str, Any] = {}
    for temp_label, T_K, eps_key_primary in (
        ("298.15K", 298.15, "eps78p4"),
        ("353.15K", 353.15, "eps60p9"),
    ):
        kappa_wig = float(hr.compute_wigner_kappa(nu_imag_cm1, T_K))
        kbt_h = (hr.KB_J_K * T_K) / hr.H_J_S
        RT_kcal = hr.R_KCAL_MOL_K * T_K
        ln55_corr_kcal = -RT_kcal * math.log(BULK_WATER_M)

        tier_dict: Dict[str, Any] = {}
        for tier_name in ("svp_eps78p4", "tzvp_eps78p4", "svp_eps60p9", "tzvp_eps60p9"):
            e_ts = float(ts_sp[tier_name]["energy_ha"])
            e_r = float(reac_mono["sp"][tier_name]["energy_ha"])
            e_p = float(prod_mono["sp"][tier_name]["energy_ha"])
            e_w = float(h2o_mono["sp"][tier_name]["energy_ha"])

            th_ts = hr.compute_rrho_thermo(
                e_ts, SYMBOLS, ts_coords_arr, ts_freqs_cm1, ts_inertia, ts_is_linear,
                T_K=T_K, P_atm=1.0, rot_sym=1, spin=0,
            )
            th_r = hr.compute_rrho_thermo(
                e_r, reac_mono["symbols"], r_coords, reac_mono["freqs_cm1"], reac_mono["inertia_amu_ang2"],
                reac_mono["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=reac_mono["rot_sym"], spin=0,
            )
            th_p = hr.compute_rrho_thermo(
                e_p, prod_mono["symbols"], p_coords, prod_mono["freqs_cm1"], prod_mono["inertia_amu_ang2"],
                prod_mono["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=prod_mono["rot_sym"], spin=0,
            )
            th_w = hr.compute_rrho_thermo(
                e_w, h2o_mono["symbols"], w_coords, h2o_mono["freqs_cm1"], h2o_mono["inertia_amu_ang2"],
                h2o_mono["is_linear"], T_K=T_K, P_atm=1.0, rot_sym=h2o_mono["rot_sym"], spin=0,
            )

            dE_sep_kcal = (e_ts - e_r - e_w) * hr.HA_TO_KCAL_MOL
            dG_act_1M_qrrho = (th_ts["G_1M_qrrho_ha"] - th_r["G_1M_qrrho_ha"] - th_w["G_1M_qrrho_ha"]) * hr.HA_TO_KCAL_MOL
            dG_act_1M_rrho = (th_ts["G_1M_rrho_ha"] - th_r["G_1M_rrho_ha"] - th_w["G_1M_rrho_ha"]) * hr.HA_TO_KCAL_MOL
            dG_rxn_1M_qrrho = (th_p["G_1M_qrrho_ha"] - th_r["G_1M_qrrho_ha"]) * hr.HA_TO_KCAL_MOL
            dG_act_55p5M_qrrho = dG_act_1M_qrrho + ln55_corr_kcal

            k_tst_1M = kbt_h * math.exp(-dG_act_1M_qrrho / RT_kcal)
            k_wig_1M = kappa_wig * k_tst_1M
            k_tst_55p5 = BULK_WATER_M * k_tst_1M
            k_wig_55p5 = BULK_WATER_M * k_wig_1M
            t_half_tst_s = math.log(2.0) / k_tst_55p5 if k_tst_55p5 > 0 else float("inf")
            t_half_wig_s = math.log(2.0) / k_wig_55p5 if k_wig_55p5 > 0 else float("inf")

            k_wig_55p5_rrho = BULK_WATER_M * kappa_wig * kbt_h * math.exp(-dG_act_1M_rrho / RT_kcal)
            t_half_wig_rrho_s = math.log(2.0) / k_wig_55p5_rrho if k_wig_55p5_rrho > 0 else float("inf")

            # Also reverse direction (HCONH2 + H2O -> HN=CHOH + H2O) for completeness
            dG_act_rev_1M_qrrho = dG_act_1M_qrrho - dG_rxn_1M_qrrho
            k_rev_wig_55p5 = BULK_WATER_M * kappa_wig * kbt_h * math.exp(-dG_act_rev_1M_qrrho / RT_kcal)
            t_half_rev_wig_s = math.log(2.0) / k_rev_wig_55p5 if k_rev_wig_55p5 > 0 else float("inf")

            tier_dict[tier_name] = {
                "dE_el_sep_kcal_mol": round(dE_sep_kcal, 4),
                "dG_act_1M_qrrho_kcal_mol": round(dG_act_1M_qrrho, 4),
                "dG_act_1M_rrho_kcal_mol": round(dG_act_1M_rrho, 4),
                "dG_act_eff_55p5M_qrrho_kcal_mol": round(dG_act_55p5M_qrrho, 4),
                "dG_rxn_1M_qrrho_kcal_mol": round(dG_rxn_1M_qrrho, 4),
                "dG_act_rev_1M_qrrho_kcal_mol": round(dG_act_rev_1M_qrrho, 4),
                "kappa_wigner": round(kappa_wig, 4),
                "k_TST_1M_M_inv_s": float(f"{k_tst_1M:.4e}"),
                "k_Wigner_1M_M_inv_s": float(f"{k_wig_1M:.4e}"),
                "k_TST_55p5M_s_inv": float(f"{k_tst_55p5:.4e}"),
                "k_Wigner_55p5M_s_inv": float(f"{k_wig_55p5:.4e}"),
                "t_half_TST_55p5M_s": float(f"{t_half_tst_s:.4e}"),
                "t_half_Wigner_55p5M_s": float(f"{t_half_wig_s:.4e}"),
                "t_half_Wigner_55p5M_rrho_s": float(f"{t_half_wig_rrho_s:.4e}"),
                "t_half_Wigner_55p5M_days": float(f"{t_half_wig_s / 86400.0:.4e}"),
                "t_half_Wigner_55p5M_years": float(f"{t_half_wig_s / (86400.0 * 365.25):.4e}"),
                "t_half_rev_Wigner_55p5M_s": float(f"{t_half_rev_wig_s:.4e}"),
                "t_half_rev_Wigner_55p5M_years": float(f"{t_half_rev_wig_s / (86400.0 * 365.25):.4e}"),
            }
        results[temp_label] = {
            "T_K": T_K,
            "recommended_eps_tier": f"tzvp_{eps_key_primary}",
            "kappa_wigner": round(kappa_wig, 4),
            "tiers": tier_dict,
        }
    return results


def _build_base_payload(state: Dict[str, Any], status: str) -> Dict[str, Any]:
    return {
        "schema_version": "4.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 3,
        "expert_id": "prebiotic_tar_chemist",
        "solver_script": "src/rung4_exp22_s3_ts_r08taut.py",
        "id": "TS_R08_taut_w1",
        "title": "Water-assisted 6-membered formimidic acid -> formamide tautomerization",
        "equation": "HN=CHOH + H2O -> HCONH2 + H2O",
        "status": status,
        "n_atoms": 9,
        "n_electrons": 34,
        "charge": 0,
        "spin": 0,
        "source_warm_start": str(S2_STATE_PKL.relative_to(REPO_ROOT)),
        "checkpoint_pkl": str(S3_STATE_PKL.relative_to(REPO_ROOT)),
        "checkpoint_steps_json": str(S3_STEPS_JSON.relative_to(REPO_ROOT)),
        "level_of_theory": {
            "opt_hess": f"DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, grid_level=2, lebedev_order=17, {PRIMARY_BECKE_SCHEME}, {PRIMARY_PRUNE}, {PRIMARY_RADI})",
            "sp_upgrade": f"DF-B3LYP/def2-TZVP + IEF-PCM(eps=78.4, grid_level=3, lebedev_order=17, {PRIMARY_BECKE_SCHEME}, {PRIMARY_PRUNE}, {PRIMARY_RADI})",
            "eps_353K_check": f"DF-B3LYP/def2-SVP(g=2) & def2-TZVP(g=3) + IEF-PCM(eps=60.9, lebedev_order=17, {PRIMARY_BECKE_SCHEME})",
            "becke_grid_disclosure": (
                "PySCF default used by s2._build_pyscf_mf_s2 is original_becke (nwchem_prune, treutler_ahlrichs), "
                "NOT stratmann (Safdi S2 LOW #2). All matched-grid monomer SPs and gas BSSE use original_becke; "
                "a TZVP(eps=78.4) stratmann SP cross-check is included if converged."
            ),
            "auxbasis": AUXBASIS,
            "symmetry": False,
            "fixed_atoms": False,
            "threads": 1,
        },
        "ts_verified": False,
        "irc_verified": False,
        "irc_connected": False,
        "n_exact_hessians_total": int(state["n_exact_hess"]),
        "n_prfo_steps_s3": int(sum(1 for h in state["history_s3"] if h.get("kind") == "prfo")),
    }


# ---------------------------------------------------------------------------
# Phase 1: Bofill-updated P-RFO steps (NO intermediate exact Hessians!)
# ---------------------------------------------------------------------------
def phase_prfo(max_steps: int, budget_s: float, resume_s3: bool, init_tr_bohr: float) -> None:
    t0 = time.time()
    masses = hr.get_masses_amu(SYMBOLS)

    if resume_s3 and S3_STATE_PKL.exists():
        with open(S3_STATE_PKL, "rb") as fh:
            state = pickle.load(fh)
        _log(f"=== EXP22 S3 [PRFO] RESUMING FROM {S3_STATE_PKL.name} (hist={len(state['history_s3'])}) ===")
    else:
        with open(S2_STATE_PKL, "rb") as fh:
            s2_st = pickle.load(fh)
        cur0 = s2.shift_to_com(SYMBOLS, np.asarray(s2_st["coords_ang"], dtype=float))
        H0 = np.asarray(s2_st["hessian_ha_bohr2"], dtype=float)
        ha0 = hr.harmonic_analysis(SYMBOLS, cur0, H0, masses_amu=masses)
        ref_mode0_mw = ha0["modes_mw"][:, 0].copy()
        ref_mode0_mw /= np.linalg.norm(ref_mode0_mw)
        state = {
            "id": "TS_R08_taut_w1",
            "coords_ang": cur0,
            "energy_ha": float(s2_st["energy_ha"]),
            "grad_ha_bohr": np.asarray(s2_st["grad_ha_bohr"], dtype=float),
            "hessian_ha_bohr2": H0,
            "hess_exact": bool(s2_st["hess_exact"]),
            "dm0": s2_st["dm0"],
            "prev_mode_mw": ref_mode0_mw.copy(),
            "ref_mode0_mw": ref_mode0_mw.copy(),
            "trust_A": float(init_tr_bohr) * BOHR_TO_ANG,
            "n_exact_hess": int(s2_st["n_exact_hess"]),
            "t_hess_s": float(s2_st.get("t_hess_s", 176.84)),
            "history_s2": list(s2_st.get("history", [])),
            "history_s3": [],
        }
        max_f0, rms_f0 = _forces_metrics(state["grad_ha_bohr"])
        state["history_s3"].append({
            "step": 0,
            "kind": "resume_s2_exact_hess",
            "energy_ha": round(float(state["energy_ha"]), 9),
            "max_force_eV_A": round(max_f0, 6),
            "rms_force_eV_A": round(rms_f0, 6),
            "trust_bohr": round(init_tr_bohr, 4),
            "trust_A": round(state["trust_A"], 5),
            "n_neg_hess": int(ha0["n_imag"]),
            "freqs_low4_cm1": [round(float(f), 2) for f in ha0["freqs_cm1"][:4]],
            "h_contrib_mode0": _h_participation(SYMBOLS, ref_mode0_mw),
            "key_distances_A": s2.pair_distances(cur0, R08_KEY_PAIRS),
            "exact_hess": True,
        })
        _save_s3_ckpt(state)
        _log(
            f"=== EXP22 S3 [PRFO] LOADED S2 CKPT: E={state['energy_ha']:.8f} maxF={max_f0:.4f} "
            f"rmsF={rms_f0:.4f} N_imag={ha0['n_imag']} low4={state['history_s3'][0]['freqs_low4_cm1']} "
            f"init_tr={init_tr_bohr:.3f} Bohr ({state['trust_A']:.4f} A) ==="
        )

    cur = np.asarray(state["coords_ang"], dtype=float)
    e_ha = float(state["energy_ha"])
    grad = np.asarray(state["grad_ha_bohr"], dtype=float)
    H_2d = np.asarray(state["hessian_ha_bohr2"], dtype=float)
    dm0 = state["dm0"]
    prev_mode = np.asarray(state["prev_mode_mw"], dtype=float)
    ref_mode0_mw = np.asarray(state["ref_mode0_mw"], dtype=float)
    trust_bohr = float(state["trust_A"]) * hr.ANG_TO_BOHR
    # Clamp resumed trust into adaptive range if not in emergency reject
    trust_bohr = max(TR_MIN_BOHR, min(TR_MAX_BOHR, trust_bohr))
    mode_hint_mw = s2.build_mode_hint_mw(SYMBOLS, cur, R08_MODE_BREAK, R08_MODE_FORM)

    start_step = max((int(h["step"]) for h in state["history_s3"]), default=0) + 1
    end_step = start_step + max_steps - 1
    n_rejects = 0
    stop_reason = "max_steps_reached"
    accepted_count = 0

    step_num = start_step
    while step_num <= end_step:
        max_f, rms_f = _forces_metrics(grad)
        if max_f <= ACCEPT_FMAX_EV_A and rms_f <= ACCEPT_RMS_EV_A:
            stop_reason = f"converged_maxF_le_{ACCEPT_FMAX_EV_A}"
            _log(f"  [S3 PRFO] Target reached at step {step_num-1}: maxF={max_f:.4f} <= {ACCEPT_FMAX_EV_A}, rmsF={rms_f:.4f}")
            break
        if (time.time() - t0) > budget_s:
            stop_reason = f"phase_budget_s_{budget_s:.0f}_reached"
            _log(f"  [S3 PRFO] Budget reached before step {step_num} (elapsed={time.time()-t0:.1f}s)")
            break

        trust_A = trust_bohr * BOHR_TO_ANG
        dx_ang, chosen_mode, chosen_idx, ov_prev, n_neg_in = hr.prfo_step(
            SYMBOLS, cur, grad, H_2d, masses, prev_mode_mw=prev_mode, max_step_A=trust_A
        )
        disp_A = float(np.max(np.linalg.norm(dx_ang, axis=1)))
        disp_bohr = disp_A * hr.ANG_TO_BOHR
        if disp_A < 1e-6:
            stop_reason = f"prfo_step_collapsed_{disp_A:.2e}"
            break

        cand = s2.shift_to_com(SYMBOLS, cur + dx_ang)
        tg = time.time()
        try:
            s2.check_min_distance(SYMBOLS, cand, f"r08_s3_prfo_{step_num}")
            with s2._s2_env():
                e_new, g_new, mf_new = hr.compute_energy_grad(
                    SYMBOLS, cand, xc=s2.XC, basis="def2-SVP", charge=CHARGE, spin=SPIN,
                    solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
                    grid_level=2, lebedev_order=17, dm0=dm0,
                )
        except (RuntimeError, ValueError) as exc:
            n_rejects += 1
            new_tr = max(TR_FLOOR_ON_REJECT_BOHR, trust_bohr * 0.5)
            _log(f"  [S3 prfo#{step_num}] SCF/geom FAIL ({exc}); tr {trust_bohr:.3f}->{new_tr:.3f} Bohr (rej={n_rejects})")
            trust_bohr = new_tr
            if n_rejects >= 4:
                stop_reason = f"4_consecutive_failures: {exc}"
                break
            continue

        dt_g = time.time() - tg
        new_max_f, new_rms_f = _forces_metrics(g_new)
        dE_ha = float(e_new - e_ha)

        # Spike guard (allow normal saddle-climbing uphill dE up to 0.015 Ha when force drops)
        force_spike = (max_f < 0.15 and new_max_f > max(max_f * 1.6, 0.05)) or (new_max_f > max(max_f * 2.0, 0.40))
        e_spike = abs(dE_ha) > 0.025
        if (force_spike or e_spike) and trust_bohr > TR_FLOOR_ON_REJECT_BOHR + 0.005:
            n_rejects += 1
            new_tr = max(TR_FLOOR_ON_REJECT_BOHR, trust_bohr * 0.5)
            _log(
                f"  [S3 prfo#{step_num}] DAMP REJECT dE={dE_ha:+.5f} Ha maxF {max_f:.4f}->{new_max_f:.4f} "
                f"tr {trust_bohr:.3f}->{new_tr:.3f} Bohr (rej={n_rejects})"
            )
            trust_bohr = new_tr
            if n_rejects >= 4:
                stop_reason = "4_consecutive_damp_rejects"
                break
            continue

        # Accept step + Bofill Hessian update
        dx_bohr_flat = (cand - cur).reshape(-1) * hr.ANG_TO_BOHR
        dg_flat = (g_new - grad).reshape(-1)
        H_2d = hr.bofill_hessian_update(H_2d, dx_bohr_flat, dg_flat)

        cur, e_ha, grad, mf = cand, float(e_new), g_new, mf_new
        dm0 = mf.make_rdm1()
        prev_mode = chosen_mode.copy()
        ov_ref = abs(float(np.dot(chosen_mode, ref_mode0_mw)))
        ov_hint = abs(float(np.dot(chosen_mode, mode_hint_mw)))
        low4_after, n_neg_after, _, _ = _hess_low_freqs_and_relay_ov(SYMBOLS, cur, H_2d, masses, ref_mode0_mw)
        h_contrib = _h_participation(SYMBOLS, chosen_mode)

        # Adaptive trust radius in [0.08, 0.18] Bohr
        if new_max_f < max_f * 0.92 and abs(dE_ha) < 0.010:
            next_tr_bohr = min(TR_MAX_BOHR, trust_bohr * 1.25)
        elif new_max_f < max_f:
            next_tr_bohr = min(TR_MAX_BOHR, max(TR_MIN_BOHR, trust_bohr * 1.05))
        else:
            next_tr_bohr = max(TR_MIN_BOHR, trust_bohr * 0.70)

        n_rejects = 0
        accepted_count += 1
        rec = {
            "step": int(step_num),
            "kind": "prfo",
            "energy_ha": round(e_ha, 9),
            "dE_ha": round(dE_ha, 7),
            "max_force_eV_A": round(new_max_f, 6),
            "rms_force_eV_A": round(new_rms_f, 6),
            "disp_max_A": round(disp_A, 5),
            "disp_max_bohr": round(disp_bohr, 4),
            "trust_used_bohr": round(trust_bohr, 4),
            "trust_next_bohr": round(next_tr_bohr, 4),
            "chosen_mode_idx": int(chosen_idx),
            "ov_prev": round(float(ov_prev), 4),
            "ov_ref_h5h8": round(float(ov_ref), 4),
            "ov_hint": round(float(ov_hint), 4),
            "n_neg_hess_in": int(n_neg_in),
            "n_neg_bofill_out": int(n_neg_after),
            "bofill_low4_cm1": low4_after,
            "h_contrib_chosen": h_contrib,
            "exact_hess": False,
            "key_distances_A": s2.pair_distances(cur, R08_KEY_PAIRS),
            "step_wall_s": round(dt_g, 2),
        }
        trust_bohr = next_tr_bohr

        state.update({
            "coords_ang": cur,
            "energy_ha": e_ha,
            "grad_ha_bohr": grad,
            "hessian_ha_bohr2": H_2d,
            "hess_exact": False,
            "dm0": dm0,
            "prev_mode_mw": prev_mode,
            "trust_A": trust_bohr * BOHR_TO_ANG,
        })
        state["history_s3"].append(rec)
        _save_s3_ckpt(state)

        ov_warn = " [WARN: LOW OV_REF!]" if ov_ref < 0.50 else ""
        _log(
            f"  [S3 prfo#{step_num:2d}] dt={dt_g:4.1f}s E={e_ha:.8f} ({dE_ha:+.6f}) "
            f"maxF={new_max_f:.4f} rmsF={new_rms_f:.4f} disp={disp_bohr:.3f}B "
            f"ov_p={ov_prev:.3f} ov_r={ov_ref:.3f} neg={n_neg_after} low4={low4_after[:3]}{ov_warn}"
        )
        step_num += 1

    final_max_f, final_rms_f = _forces_metrics(grad)
    payload = _build_base_payload(
        state,
        status="PRFO_READY_FOR_EXACT_HESS" if final_max_f <= RUBRIC_FMAX_EV_A else f"PRFO_PAUSED_{stop_reason.upper()}",
    )
    payload["prfo_phase_summary"] = {
        "accepted_steps_this_call": accepted_count,
        "stop_reason": stop_reason,
        "energy_ha_svp_eps78p4": round(e_ha, 9),
        "max_force_eV_A": round(final_max_f, 6),
        "rms_force_eV_A": round(final_rms_f, 6),
        "per_atom_forces_eV_A": _per_atom_forces_dict(SYMBOLS, grad),
        "key_distances_A": s2.pair_distances(cur, R08_KEY_PAIRS),
        "dihedrals_deg": {
            "O4_C0_N2_H3": round(_dihedral_deg(cur[4], cur[0], cur[2], cur[3]), 2),
            "N2_C0_O4_H5": round(_dihedral_deg(cur[2], cur[0], cur[4], cur[5]), 2),
            "N2_O6_H7_plane": round(_dihedral_deg(cur[2], cur[8], cur[6], cur[7]), 2),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    payload["history_s3"] = state["history_s3"]
    s2._save_json(S3_OUTPUT_JSON, payload)
    _log(
        f"=== EXP22 S3 [PRFO] DONE ({time.time()-t0:.1f}s): accepted={accepted_count} "
        f"stop={stop_reason} maxF={final_max_f:.4f} rmsF={final_rms_f:.4f} ==="
    )


# ---------------------------------------------------------------------------
# Phase 2: Single final exact analytical Hessian verification (~177 s)
# ---------------------------------------------------------------------------
def phase_verify() -> None:
    t0 = time.time()
    with open(S3_STATE_PKL, "rb") as fh:
        state = pickle.load(fh)
    cur = s2.shift_to_com(SYMBOLS, np.asarray(state["coords_ang"], dtype=float))
    dm0 = state["dm0"]
    ref_mode0_mw = np.asarray(state["ref_mode0_mw"], dtype=float)
    masses = hr.get_masses_amu(SYMBOLS)
    mode_hint_mw = s2.build_mode_hint_mw(SYMBOLS, cur, R08_MODE_BREAK, R08_MODE_FORM)

    _log(f"=== EXP22 S3 [VERIFY EXACT HESS] START (prior n_exact={state['n_exact_hess']}) ===")
    with s2._s2_env():
        e_ha, grad, hess, mf = hr.compute_analytical_hessian(
            SYMBOLS, cur, xc=s2.XC, basis="def2-SVP", charge=CHARGE, spin=SPIN,
            solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, conv_tol=s2.CONV_TOL,
            grid_level=2, lebedev_order=17, dm0=dm0,
        )
    dt_h = time.time() - t0
    H_2d = hr.hess_4d_to_2d(hess)
    dm0_new = mf.make_rdm1()
    ha = hr.harmonic_analysis(SYMBOLS, cur, H_2d, masses_amu=masses)
    max_f, rms_f = _forces_metrics(grad)
    nu_imag = float(ha["freqs_cm1"][0])
    n_imag = int(ha["n_imag"])
    ov_ref = abs(float(np.dot(ha["modes_mw"][:, 0], ref_mode0_mw)))
    ov_hint = abs(float(np.dot(ha["modes_mw"][:, 0], mode_hint_mw)))
    h_contrib = _h_participation(SYMBOLS, ha["modes_mw"][:, 0])
    dip_com = s2.com_dipole_debye(mf, SYMBOLS, cur, CHARGE)

    ts_verified = bool(n_imag == 1 and nu_imag <= IMAG_CEILING_CM1 and max_f <= RUBRIC_FMAX_EV_A)
    if ts_verified:
        if max_f <= TIGHT_FMAX_EV_A and rms_f <= TIGHT_RMS_EV_A:
            conv_tier = "tight_0p008"
        elif max_f <= ACCEPT_FMAX_EV_A:
            conv_tier = "accepted_0p025"
        else:
            conv_tier = "accepted_0p030"
    else:
        conv_tier = "not_converged"

    n_exact = int(state["n_exact_hess"]) + 1
    step_idx = max((int(h["step"]) for h in state["history_s3"]), default=0) + 1
    verify_rec = {
        "step": step_idx,
        "kind": "exact_hess_verify",
        "energy_ha": round(float(e_ha), 9),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "n_imag": n_imag,
        "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "freqs_low4_cm1": [round(float(f), 2) for f in ha["freqs_cm1"][:4]],
        "ov_ref_h5h8": round(ov_ref, 4),
        "ov_hint": round(ov_hint, 4),
        "h_contrib_mode0": h_contrib,
        "exact_hess": True,
        "key_distances_A": s2.pair_distances(cur, R08_KEY_PAIRS),
        "step_wall_s": round(dt_h, 2),
    }

    state.update({
        "coords_ang": cur,
        "energy_ha": float(e_ha),
        "grad_ha_bohr": grad,
        "hessian_ha_bohr2": H_2d,
        "hess_exact": True,
        "dm0": dm0_new,
        "prev_mode_mw": ha["modes_mw"][:, 0].copy(),
        "n_exact_hess": n_exact,
        "t_hess_s": float(dt_h),
        "harmonic_analysis_final": {
            "n_imag": n_imag,
            "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
            "is_linear": bool(ha["is_linear"]),
            "inertia_amu_ang2": [float(x) for x in ha["inertia_amu_ang2"]],
            "freqs_cm1": [float(f) for f in ha["freqs_cm1"]],
            "modes_cart_0": [float(x) for x in ha["modes_cart"][:, 0]],
            "modes_mw_0": [float(x) for x in ha["modes_mw"][:, 0]],
            "dipole_com_debye": round(dip_com, 4),
            "ov_ref_h5h8": round(ov_ref, 4),
            "ov_hint": round(ov_hint, 4),
            "h_contrib_mode0": h_contrib,
        },
        "ts_verified": ts_verified,
        "conv_tier": conv_tier,
    })
    state["history_s3"].append(verify_rec)
    _save_s3_ckpt(state)

    payload = _build_base_payload(
        state,
        status=f"EXACT_HESS_VERIFIED_{conv_tier.upper()}" if ts_verified else f"EXACT_HESS_UNVERIFIED_NIMAG_{n_imag}",
    )
    payload.update({
        "ts_verified": ts_verified,
        "conv_tier": conv_tier,
        "energy_ha_svp_eps78p4": round(float(e_ha), 9),
        "dipole_com_debye_svp_eps78p4": round(dip_com, 4),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "per_atom_forces_eV_A": _per_atom_forces_dict(SYMBOLS, grad),
        "n_imag": n_imag,
        "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "imag_freq_cm1": round(nu_imag, 2),
        "freqs_cm1": [round(float(f), 2) for f in ha["freqs_cm1"]],
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": [round(float(x), 6) for x in ha["inertia_amu_ang2"]],
        "ov_ref_h5h8_mode0": round(ov_ref, 4),
        "ov_hint_mode0": round(ov_hint, 4),
        "h_imag_participation_mode0": h_contrib,
        "imag_mode_cart": [round(float(x), 6) for x in ha["modes_cart"][:, 0]],
        "imag_mode_mw": [round(float(x), 6) for x in ha["modes_mw"][:, 0]],
        "key_distances_A": s2.pair_distances(cur, R08_KEY_PAIRS),
        "dihedrals_deg": {
            "O4_C0_N2_H3": round(_dihedral_deg(cur[4], cur[0], cur[2], cur[3]), 2),
            "N2_C0_O4_H5": round(_dihedral_deg(cur[2], cur[0], cur[4], cur[5]), 2),
            "N2_O6_H7_plane": round(_dihedral_deg(cur[2], cur[8], cur[6], cur[7]), 2),
        },
        "coords_ang": _coords_list(SYMBOLS, cur),
        "ts_xyz": _xyz_block(
            SYMBOLS, cur,
            f"TS_R08_taut_w1 {'VERIFIED' if ts_verified else 'UNVERIFIED'} DF-B3LYP/def2-SVP "
            f"IEF-PCM(78.4, {PRIMARY_BECKE_SCHEME}) nu*={nu_imag:.2f}cm-1 N_imag={n_imag} "
            f"maxF={max_f:.4f}eV/A E={e_ha:.8f}",
        ),
        "verify_hess_wall_s": round(dt_h, 2),
        "history_s3": state["history_s3"],
    })
    s2._save_json(S3_OUTPUT_JSON, payload)
    _log(
        f"=== EXP22 S3 [VERIFY] DONE ({dt_h:.1f}s): ts_verified={ts_verified} ({conv_tier}) "
        f"N_imag={n_imag} nu*={nu_imag:.2f} maxF={max_f:.4f} rmsF={rms_f:.4f} ov_ref={ov_ref:.4f} "
        f"H_part={h_contrib} low4={verify_rec['freqs_low4_cm1']} ==="
    )


# ---------------------------------------------------------------------------
# Phase 3: Post-convergence SPs, eps=60.9, matched-grid monomers, Eyring/Wigner, BSSE
# ---------------------------------------------------------------------------
def phase_post() -> None:
    t0 = time.time()
    with open(S3_STATE_PKL, "rb") as fh:
        state = pickle.load(fh)
    payload = json.loads(S3_OUTPUT_JSON.read_text(encoding="utf-8"))
    if not state.get("ts_verified", False):
        raise RuntimeError(
            f"Refusing to run post-TS SP/kinetics because ts_verified={state.get('ts_verified')} "
            f"(N_imag={payload.get('n_imag')}, maxF={payload.get('max_force_eV_A')})."
        )

    cur = s2.shift_to_com(SYMBOLS, np.asarray(state["coords_ang"], dtype=float))
    ha_f = state["harmonic_analysis_final"]
    e_svp_78 = float(state["energy_ha"])
    nu_imag = float(ha_f["freqs_cm1"][0])

    _log("=== EXP22 S3 [POST] Computing TS SPs (SVP/TZVP, eps=78.4/60.9, gas, stratmann check) ===")
    sp_svp_78 = {
        "energy_ha": e_svp_78,
        "basis": "def2-SVP",
        "xc": s2.XC,
        "auxbasis": AUXBASIS,
        "grid_level": 2,
        "lebedev_order": 17,
        "becke_scheme": PRIMARY_BECKE_SCHEME,
        "prune": PRIMARY_PRUNE,
        "radi_method": PRIMARY_RADI,
        "solvent_model": s2.SOLVENT_MODEL,
        "eps": EPS_298,
        "dipole_com_debye": ha_f["dipole_com_debye"],
    }
    sp_svp_60 = _compute_sp_grid(SYMBOLS, cur, "def2-SVP", solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=2)
    sp_tzvp_78 = _compute_sp_grid(SYMBOLS, cur, "def2-TZVP", solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3)
    sp_tzvp_60 = _compute_sp_grid(SYMBOLS, cur, "def2-TZVP", solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=3)
    sp_svp_gas = _compute_sp_grid(SYMBOLS, cur, "def2-SVP", solvent_model=None, grid_level=2)
    sp_tzvp_gas = _compute_sp_grid(SYMBOLS, cur, "def2-TZVP", solvent_model=None, grid_level=3)
    sp_tzvp_78_strat = _compute_sp_grid(
        SYMBOLS, cur, "def2-TZVP", solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3, becke_scheme="stratmann"
    )
    ts_sp = {
        "svp_eps78p4": sp_svp_78,
        "svp_eps60p9": sp_svp_60,
        "tzvp_eps78p4": sp_tzvp_78,
        "tzvp_eps60p9": sp_tzvp_60,
        "svp_gas": sp_svp_gas,
        "tzvp_gas": sp_tzvp_gas,
        "tzvp_eps78p4_stratmann_check": sp_tzvp_78_strat,
    }
    _log(
        f"  [TS SPs done {time.time()-t0:.1f}s] TZVP(78.4)={sp_tzvp_78['energy_ha']:.8f} "
        f"TZVP(60.9)={sp_tzvp_60['energy_ha']:.8f} "
        f"strat-orig={(sp_tzvp_78_strat['energy_ha']-sp_tzvp_78['energy_ha'])*hr.HA_TO_KCAL_MOL:+.4f} kcal/mol"
    )

    # Matched-grid SPs on verified N_imag=0 monomer geometries (zero re-opt waste!)
    _log("=== EXP22 S3 [POST] Running matched-grid (original_becke) monomer SPs ===")
    mono_r = _load_verified_monomer(SP2_VALLEYS_JSON, "HN_CHOH", expected_rot_sym=1)
    mono_p = _load_verified_monomer(S1_VALLEYS_JSON, "HCONH2", expected_rot_sym=1)
    mono_w = _load_verified_monomer(SP2_VALLEYS_JSON, "H2O", expected_rot_sym=2)

    for tag, mono in (("HN_CHOH", mono_r), ("HCONH2", mono_p), ("H2O", mono_w)):
        c_m = np.asarray(mono["coords_ang"], dtype=float)
        s_m = mono["symbols"]
        mono_sp = {
            "svp_eps78p4": _compute_sp_grid(s_m, c_m, "def2-SVP", solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=2),
            "svp_eps60p9": _compute_sp_grid(s_m, c_m, "def2-SVP", solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=2),
            "tzvp_eps78p4": _compute_sp_grid(s_m, c_m, "def2-TZVP", solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3),
            "tzvp_eps60p9": _compute_sp_grid(s_m, c_m, "def2-TZVP", solvent_model=s2.SOLVENT_MODEL, eps=EPS_353, grid_level=3),
            "svp_gas": _compute_sp_grid(s_m, c_m, "def2-SVP", solvent_model=None, grid_level=2),
            "tzvp_gas": _compute_sp_grid(s_m, c_m, "def2-TZVP", solvent_model=None, grid_level=3),
            "tzvp_eps78p4_stratmann_check": _compute_sp_grid(
                s_m, c_m, "def2-TZVP", solvent_model=s2.SOLVENT_MODEL, eps=EPS_298, grid_level=3, becke_scheme="stratmann"
            ),
        }
        mono["sp"] = mono_sp
        # Cross-check thermo ZPE & G_1M_qrrho_298K vs archive using source E_svp
        th_check = hr.compute_rrho_thermo(
            mono["source_E_svp_ha"], s_m, c_m, mono["freqs_cm1"], mono["inertia_amu_ang2"],
            mono["is_linear"], T_K=298.15, P_atm=1.0, rot_sym=mono["rot_sym"], spin=0,
        )
        mono["archive_crosscheck"] = {
            "dE_svp_matched_minus_source_kcal_mol": round((mono_sp["svp_eps78p4"]["energy_ha"] - mono["source_E_svp_ha"]) * hr.HA_TO_KCAL_MOL, 5),
            "dE_tzvp_matched_minus_source_kcal_mol": round((mono_sp["tzvp_eps78p4"]["energy_ha"] - mono["source_E_tzvp_ha"]) * hr.HA_TO_KCAL_MOL, 5),
            "dE_tzvp_stratmann_minus_orig_kcal_mol": round((mono_sp["tzvp_eps78p4_stratmann_check"]["energy_ha"] - mono_sp["tzvp_eps78p4"]["energy_ha"]) * hr.HA_TO_KCAL_MOL, 5),
            "ZPE_diff_kcal_mol": round(th_check["ZPE_kcal_mol"] - mono["source_ZPE_298K_kcal_mol"], 5),
            "G_1M_298K_diff_kcal_mol": round((th_check["G_1M_qrrho_ha"] - mono["source_G_1M_qrrho_298K_ha"]) * hr.HA_TO_KCAL_MOL, 5),
        }
        _log(f"  [MONO {tag}] cross={mono['archive_crosscheck']}")

    # Boys-Bernardi CP BSSE in gas phase (SVP, g=2, original_becke)
    _log("=== EXP22 S3 [POST] Running gas Boys-Bernardi CP BSSE (def2-SVP, g=2, original_becke) ===")
    bsse_caveat = (
        "At TS_R08_taut_w1 both transferring protons H5 (O4-H5 / H5-Ow) and H8 (Ow-H8 / H8-N2) are mid-flight "
        "between the tautomer and water moieties; assigning (0..5: CH3NO, 24 e-, q=0, s=0) and (6..8: H2O, 10 e-, q=0, s=0) "
        "preserves closed-shell neutral fragments but conflates partial covalent bond sharing/charge transfer with BSSE "
        "(Safdi S1 caveat)."
    )
    bsse_svp = run_boys_bernardi_bsse_2frag(
        SYMBOLS, cur, [0, 1, 2, 3, 4, 5], [6, 7, 8], "def2-SVP", 2,
        "0..5 (CH3NO, 24 e-, q=0, s=0)", "6..8 (H2O, 10 e-, q=0, s=0)", bsse_caveat,
    )
    _log(
        f"  [BSSE done {bsse_svp['wall_s']:.1f}s] BSSE={bsse_svp['BSSE_total_kcal_mol']:.4f} kcal/mol "
        f"(A={bsse_svp['BSSE_A_kcal_mol']:.4f}, B={bsse_svp['BSSE_B_kcal_mol']:.4f}) "
        f"E_int_raw={bsse_svp['E_int_raw_kcal_mol']:.4f} CP={bsse_svp['E_int_CP_corrected_kcal_mol']:.4f}"
    )

    kinetics = _eyring_wigner_bundle(
        cur, ha_f["freqs_cm1"], ha_f["inertia_amu_ang2"], ha_f["is_linear"],
        ts_sp, mono_r, mono_p, mono_w, nu_imag,
    )

    dE_svp_78 = kinetics["298.15K"]["tiers"]["svp_eps78p4"]["dE_el_sep_kcal_mol"]
    dE_tzvp_78 = kinetics["298.15K"]["tiers"]["tzvp_eps78p4"]["dE_el_sep_kcal_mol"]
    dE_svp_60 = kinetics["353.15K"]["tiers"]["svp_eps60p9"]["dE_el_sep_kcal_mol"]
    dE_tzvp_60 = kinetics["353.15K"]["tiers"]["tzvp_eps60p9"]["dE_el_sep_kcal_mol"]
    dE_svp_gas = (sp_svp_gas["energy_ha"] - mono_r["sp"]["svp_gas"]["energy_ha"] - mono_w["sp"]["svp_gas"]["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_tzvp_gas = (sp_tzvp_gas["energy_ha"] - mono_r["sp"]["tzvp_gas"]["energy_ha"] - mono_w["sp"]["tzvp_gas"]["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_tzvp_78_strat = (
        sp_tzvp_78_strat["energy_ha"]
        - mono_r["sp"]["tzvp_eps78p4_stratmann_check"]["energy_ha"]
        - mono_w["sp"]["tzvp_eps78p4_stratmann_check"]["energy_ha"]
    ) * hr.HA_TO_KCAL_MOL
    dE_rxn_tzvp_78_orig = (mono_p["sp"]["tzvp_eps78p4"]["energy_ha"] - mono_r["sp"]["tzvp_eps78p4"]["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_rxn_tzvp_78_strat = (
        mono_p["sp"]["tzvp_eps78p4_stratmann_check"]["energy_ha"]
        - mono_r["sp"]["tzvp_eps78p4_stratmann_check"]["energy_ha"]
    ) * hr.HA_TO_KCAL_MOL

    payload["single_points"] = ts_sp
    payload["separated_barrier_summary"] = {
        "dE_el_sep_svp_eps78p4_kcal_mol": round(dE_svp_78, 4),
        "dE_el_sep_tzvp_eps78p4_kcal_mol": round(dE_tzvp_78, 4),
        "dE_el_sep_tzvp_eps78p4_stratmann_kcal_mol": round(dE_tzvp_78_strat, 4),
        "dE_el_sep_svp_eps60p9_kcal_mol": round(dE_svp_60, 4),
        "dE_el_sep_tzvp_eps60p9_kcal_mol": round(dE_tzvp_60, 4),
        "dE_el_sep_svp_gas_kcal_mol": round(dE_svp_gas, 4),
        "dE_el_sep_tzvp_gas_kcal_mol": round(dE_tzvp_gas, 4),
        "shift_tzvp_minus_svp_eps78p4_kcal_mol": round(dE_tzvp_78 - dE_svp_78, 4),
        "shift_tzvp_minus_svp_gas_kcal_mol": round(dE_tzvp_gas - dE_svp_gas, 4),
        "shift_stratmann_minus_original_becke_tzvp_barrier_kcal_mol": round(dE_tzvp_78_strat - dE_tzvp_78, 4),
        "shift_stratmann_minus_original_becke_tzvp_dErxn_kcal_mol": round(dE_rxn_tzvp_78_strat - dE_rxn_tzvp_78_orig, 4),
        "shift_eps60p9_minus_eps78p4_tzvp_kcal_mol": round(
            kinetics["353.15K"]["tiers"]["tzvp_eps60p9"]["dE_el_sep_kcal_mol"] - dE_tzvp_78, 4
        ),
        "shift_eps60p9_minus_eps78p4_svp_kcal_mol": round(
            kinetics["353.15K"]["tiers"]["svp_eps60p9"]["dE_el_sep_kcal_mol"] - dE_svp_78, 4
        ),
        "shift_eps60p9_minus_eps78p4_ts_only_tzvp_kcal_mol": round(
            (sp_tzvp_60["energy_ha"] - sp_tzvp_78["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4
        ),
        "shift_gas_minus_eps78p4_ts_only_tzvp_kcal_mol": round(
            (sp_tzvp_gas["energy_ha"] - sp_tzvp_78["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4
        ),
    }
    payload["boys_bernardi_bsse_gas"] = {"def2-SVP_gas": bsse_svp}
    payload["matched_monomers"] = {
        "HN_CHOH": mono_r,
        "HCONH2": mono_p,
        "H2O": mono_w,
    }
    payload["eyring_wigner_kinetics_55p5M"] = kinetics
    payload["post_wall_s"] = round(time.time() - t0, 2)
    payload["declared_assumptions"] = [
        f"Opt + exact Hessian: DF-B3LYP/def2-SVP IEF-PCM(eps=78.4, g=2, leb=17, {PRIMARY_BECKE_SCHEME}, {PRIMARY_PRUNE}, {PRIMARY_RADI}), auxbasis=def2-universal-jkfit, symmetry=False, NO FixAtoms, 1 CPU core.",
        f"Matched-grid monomer SPs: Verified N_imag=0 geometries reused from sprint2_formose_valleys.json (HN_CHOH E/Z syn-OH/anti-NH conformer, H2O) and exp22_s1_valleys.json (HCONH2), with SPs recomputed on identical {PRIMARY_BECKE_SCHEME} grid (g=2/leb=17 SVP, g=3/leb=17 TZVP) plus explicit stratmann cross-check (Safdi S2 LOW #2).",
        "Gas Boys-Bernardi CP BSSE (def2-SVP, g=2, original_becke) partitions neutral closed-shell CH3NO (0..5, 24 e-) and H2O (6..8, 10 e-); covalent-bond-sharing caveat disclosed per Safdi S1.",
        "Eyring+Wigner kinetics use rot_sym=1 for HN_CHOH, HCONH2, and TS_R08_taut_w1, and rot_sym=2 for H2O (sigma_ideal), with 55.5 M bulk water; spectator H7 out-of-plane mirror degeneracy (factor 2, -0.41 kcal/mol at 298 K) is NOT applied in primary table.",
        "Post-TS SPs at def2-TZVP (g=3), eps=60.9 (353.15 K real water dielectric), and gas phase reuse the SVP(eps=78.4) stationary geometries and SVP harmonic thermo.",
        "irc_verified=false because explicit IRC branches were not run in this sprint; endpoints used for kinetics are matched separated N_imag=0 monomers.",
    ]
    s2._save_json(S3_OUTPUT_JSON, payload)
    t298 = kinetics["298.15K"]["tiers"]["tzvp_eps78p4"]
    t353 = kinetics["353.15K"]["tiers"]["tzvp_eps60p9"]
    _log(
        f"=== EXP22 S3 [POST] DONE ({time.time()-t0:.1f}s): "
        f"dE_SVP={dE_svp_78:.2f} dE_TZVP={dE_tzvp_78:.2f} (strat={dE_tzvp_78_strat:.2f}) "
        f"dG_act_298(TZVP,78.4,1M)={t298['dG_act_1M_qrrho_kcal_mol']:.2f} "
        f"t1/2_298(55.5M)={t298['t_half_Wigner_55p5M_s']:.3e}s "
        f"t1/2_353(60.9,55.5M)={t353['t_half_Wigner_55p5M_s']:.3e}s ==="
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["prfo", "verify", "post"], required=True)
    parser.add_argument("--max-steps", type=int, default=14)
    parser.add_argument("--phase-budget-s", type=float, default=340.0)
    parser.add_argument("--resume-s3", action="store_true")
    parser.add_argument("--init-tr-bohr", type=float, default=TR_INIT_BOHR)
    args = parser.parse_args()

    if args.phase == "prfo":
        phase_prfo(args.max_steps, args.phase_budget_s, args.resume_s3, args.init_tr_bohr)
    elif args.phase == "verify":
        phase_verify()
    elif args.phase == "post":
        phase_post()


if __name__ == "__main__":
    main()
