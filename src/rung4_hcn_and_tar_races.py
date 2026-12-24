#!/usr/bin/env python3
"""
Rung 4 Sprint 2 — [SME-3] prebiotic_tar_chemist
HCN Hydrolysis Drain, Strecker C-C Formation, and Cannizzaro Tar-Trap Races.

Fixes all Safdi Sprint #1 audit findings assigned to SME-3:
  - BUG-R4-02: CH2(OH)2 rotational symmetry number harmonized to sigma=2
               (gauche-gauche C2 conformer verified from relaxed dihedrals).
  - BUG-R4-03: Filter imaginary/non-positive freq_au BEFORE calling native
               pyscf.hessian.thermo.thermo() on every TS (and verify <=0.05 kcal/mol).
  - BUG-R4-04: Explicit auxbasis='def2-universal-jkfit' everywhere; center-of-mass
               (COM) origin passed to mf.dip_moment() for origin-independent anion
               dipoles; grid_level=2, lebedev_order=17 for opt/Hess/IRC and
               grid_level=3, lebedev_order=17 for SP upgrades.
  - BUG-R4-05: Strict spin conservation helper (no '% 2' shortcut).
  - BUG-R4-06: Consistent Eckart breakdown switch (|nu*| > 1800 cm^-1 OR
               kappa_eckart > 1000 OR non-finite -> Wigner primary, Eckart
               disclosed); pKw(353.15 K) = 12.60 with eps=78.4 vs ~60.9 disclosure;
               dimensionally exact diffusion capping for bimolecular & effective
               bimolecular rates (with viscosity drop disclosure at 353.15 K).
  - MANDATORY ANION BASIS GATE: def2-SVPD (opt/Hess/IRC) + def2-TZVPD (SP) for
    TS_Cannizzaro_OH (q=-1) and ALL anionic monomers (CH2(OH)O-, HCOO-, OH-),
    plus basis-matched SVPD/TZVPD neutral partners for Cannizzaro reaction &
    hydration equilibrium calculations (zero mixed-basis energy differences!).

100% first-principles PySCF + ASE + SciPy + NumPy:
  - ZERO hardcoded /home/ machine paths
  - ZERO fitted rate constants or biology lookup tables
  - symmetry=False everywhere
  - Strictly 1 single-threaded PySCF process (OMP/OPENBLAS/MKL=1, lib.num_threads(1))
  - Per-step P-RFO geometry checkpoints + per-TS JSON/PKL checkpoints under
    results/rung4_self_copying_loop/checkpoints/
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
OUTPUT_JSON = RESULTS_DIR / "sprint2_hcn_and_tar_races.json"
BOARD_JSON = BOARD_DIR / "sprint2_prebiotic_tar_chemist.json"
HF_SEEDS_JSON = CKPT_DIR / "hf321g_preopt_seeds.json"
SME1_VALLEYS_JSON = RESULTS_DIR / "sprint1_formose_valleys.json"
RUNG3_SCAFFOLDS_JSON = REPO_ROOT / "results" / "rung3_quantum_hill_referee" / "sprint1_relay_scaffolds.json"

DF_AUXBASIS = "def2-universal-jkfit"
OPT_BASIS_NEUTRAL = "def2-SVP"
SP_BASIS_NEUTRAL = "def2-TZVP"
OPT_BASIS_ANION = "def2-SVPD"
SP_BASIS_ANION = "def2-TZVPD"
XC = "B3LYP"
SOLVENT_MODEL = "IEF-PCM"
EPS_298 = 78.4
EPS_353_REF = 60.9  # Liquid water dielectric at 353.15 K (disclosed vs reused eps=78.4)
OPT_GRID_LEVEL = 2
SP_GRID_LEVEL = 3
LEBEDEV_ORDER = 17
CONV_TOL_OPT = 1e-8
CONV_TOL_FINAL = 1e-9
BULK_WATER_M = 55.5
DEFAULT_FEED_M = 0.1
PKW_298 = 14.00
PKW_353 = 12.60  # Marshall & Franck (1981) pure water pKw(353.15 K)
ECKART_BREAKDOWN_CM1 = 1800.0
ECKART_BREAKDOWN_KAPPA = 1000.0

# Rung 3 verified anchor (TS8_CH2O_3H2O_w2, IEF-PCM TZVP//SVP)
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

# Map our monomer names to SME-1 sprint1_formose_valleys.json keys (ONLY used for initial geometry seeds!)
SME1_SEED_NAME_MAP = {
    "H2O": "H2O",
    "CH2O": "CH2O",
    "HCN": "HCN",
    "HCOO-": "HCOO_minus",
    "OH-": "OH_minus",
    "HN=CHOH": "HN_CHOH",
    "CH3OH": "CH3OH",
    "HCOOH": "HCOOH",
}

_SCF_COUNT = 0
_S2_RUN_START = 0.0
_S2_DEADLINE_S = 11.5 * 60.0


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(CKPT_DIR / "s2_run.log", "a", encoding="utf-8") as lf:
            lf.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


def basis_pair_for_tier(tier: str) -> Tuple[str, str]:
    if tier == "svpd_tzvpd":
        return OPT_BASIS_ANION, SP_BASIS_ANION
    if tier == "svp_tzvp":
        return OPT_BASIS_NEUTRAL, SP_BASIS_NEUTRAL
    raise ValueError(f"Unknown basis tier: {tier!r}")


def pkw_at_temp(T_K: float) -> float:
    return PKW_298 if T_K < 320.0 else PKW_353


def center_of_mass_ang(symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    masses = hr.get_masses_amu(symbols)
    coords = np.asarray(coords_ang, dtype=float)
    return np.average(coords, axis=0, weights=masses)


def com_dipole_debye(mf: Any, symbols: Sequence[str], coords_ang: np.ndarray) -> Tuple[float, List[float]]:
    """Origin-independent center-of-mass dipole moment (Debye), fixing BUG-R4-04 for ions."""
    com_bohr = center_of_mass_ang(symbols, coords_ang) * hr.ANG_TO_BOHR
    dip_vec = mf.dip_moment(unit="Debye", origin=com_bohr, verbose=0)
    return float(np.linalg.norm(dip_vec)), [round(float(x), 4) for x in dip_vec]


def verify_reaction_spin_balance(
    r_spins: Sequence[int], ts_spin: int, p_spins: Sequence[int]
) -> Dict[str, Any]:
    """
    Strict spin conservation check (BUG-R4-05):
    no '% 2' electron-parity shortcut! For spin quantum numbers n_unpaired = 2S:
      - Computes exact Clebsch-Gordan reachable total 2S interval for reactants & products.
      - Requires ts_spin to be reachable on BOTH sides with matching spin parity AND
        checks closed-shell all-singlet exact equality when all inputs are 0.
    """
    def _reachable_twoS(spins: Sequence[int]) -> List[int]:
        states = {0}
        for s in spins:
            si = int(s)
            if si < 0:
                raise ValueError(f"Negative spin (2S) encountered: {si}")
            nxt = set()
            for st in states:
                lo = abs(st - si)
                hi = st + si
                for v in range(lo, hi + 1, 2):
                    nxt.add(v)
            states = nxt
        return sorted(states)

    r_reach = _reachable_twoS(r_spins)
    p_reach = _reachable_twoS(p_spins)
    ts_i = int(ts_spin)
    all_singlet = (all(int(s) == 0 for s in r_spins) and ts_i == 0 and all(int(s) == 0 for s in p_spins))
    exact_sum_eq = (sum(int(s) for s in r_spins) == ts_i == sum(int(s) for s in p_spins))
    cg_ok = (ts_i in r_reach) and (ts_i in p_reach)
    spin_ok = all_singlet or (exact_sum_eq and cg_ok) if all_singlet else cg_ok
    return {
        "spin_ok": bool(spin_ok),
        "all_closed_shell_singlets": bool(all_singlet),
        "reactant_spins_2S": [int(s) for s in r_spins],
        "ts_spin_2S": ts_i,
        "product_spins_2S": [int(s) for s in p_spins],
        "reactant_reachable_2S": r_reach,
        "product_reachable_2S": p_reach,
    }


def choose_primary_tunneling(
    nu_imag_cm1: float, kappa_wigner: float, kappa_eckart: float
) -> Tuple[str, float, bool, Optional[str]]:
    """Aligned Eckart breakdown switch (BUG-R4-06): |nu*| > 1800 cm^-1 OR kappa_e > 1000."""
    too_steep = abs(float(nu_imag_cm1)) > ECKART_BREAKDOWN_CM1
    too_large = (not math.isfinite(float(kappa_eckart))) or (float(kappa_eckart) > ECKART_BREAKDOWN_KAPPA)
    breakdown = bool(too_steep or too_large)
    if breakdown:
        reasons = []
        if too_steep:
            reasons.append(f"|nu*|={abs(nu_imag_cm1):.1f} cm^-1 > {ECKART_BREAKDOWN_CM1:.0f}")
        if too_large:
            reasons.append(f"kappa_eckart={kappa_eckart:.2e} > {ECKART_BREAKDOWN_KAPPA:.0f}")
        note = "Eckart 1D parabolic breakdown (" + "; ".join(reasons) + "); Wigner used as conservative primary."
        return "Wigner_conservative", float(kappa_wigner), True, note
    return "Eckart_asymmetric_1D", float(kappa_eckart), False, None


def build_df_pcm_mf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    xc: str = XC,
    basis: str = OPT_BASIS_NEUTRAL,
    charge: int = 0,
    spin: int = 0,
    solvent_model: Optional[str] = SOLVENT_MODEL,
    eps: float = EPS_298,
    conv_tol: float = CONV_TOL_FINAL,
    grid_level: int = OPT_GRID_LEVEL,
    lebedev_order: int = LEBEDEV_ORDER,
    max_cycle: int = 140,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    """Density-fitted B3LYP + IEF-PCM builder (explicit def2-universal-jkfit, symmetry=False)."""
    global _SCF_COUNT
    mol = hr.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)
    mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf = mf.density_fit(auxbasis=DF_AUXBASIS)
    mf.xc = xc
    mf.conv_tol = float(conv_tol)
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
        _log(
            f"  [scf#{_SCF_COUNT}] {basis} q={charge} N={len(symbols)} g={grid_level} l={lebedev_order} "
            f"E={mf.e_tot:.6f} conv={mf.converged} cyc={mf.cycles} dm0={'Y' if dm0 is not None else 'N'}"
        )
    return mf


@contextlib.contextmanager
def df_pcm_env():
    """Redirect rung3_hill_referee's builder and CKPT_DIR cleanly to Rung 4 Sprint 2."""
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
    pyscf.hessian.thermo.harmonic_analysis + thermo.thermo(..., freq_au_pos, T, P).
    Fixes BUG-R4-03: filters out imaginary/non-positive freq_au modes BEFORE calling thermo().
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

    h_arr = np.asarray(res["hessian_ha_bohr2"], dtype=float)
    n_at = len(res["symbols"])
    if h_arr.ndim == 2 and h_arr.shape == (3 * n_at, 3 * n_at):
        h_4d = h_arr.reshape(n_at, 3, n_at, 3).transpose(0, 2, 1, 3)
    elif h_arr.ndim == 4 and h_arr.shape == (n_at, n_at, 3, 3):
        h_4d = h_arr
    else:
        raise ValueError(f"Unexpected Hessian shape {h_arr.shape} for N={n_at}")
    har = pyscf_thermo.harmonic_analysis(mol, h_4d)
    freq_au_raw = np.asarray(har["freq_au"])
    freq_au_pos = np.array(
        [
            float(np.real(f))
            for f in freq_au_raw
            if abs(float(np.imag(f))) < 1e-12 and float(np.real(f)) > 0.0
        ],
        dtype=float,
    )
    n_imag_filtered = int(len(freq_au_raw) - len(freq_au_pos))

    th_native = pyscf_thermo.thermo(
        _MockMF(mol, res["energy_ha"]), freq_au_pos, float(T_K), float(P_atm) * 101325.0
    )
    g_native_ha = float(th_native["G_tot"][0])
    native_sym = int(th_native["sym_number"][0]) if "sym_number" in th_native else 1
    if native_sym != rot_sym and native_sym > 0 and rot_sym > 0:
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
        "n_modes_raw": int(len(freq_au_raw)),
        "n_modes_real_pos": int(len(freq_au_pos)),
        "n_imag_filtered": n_imag_filtered,
        "G_native_pyscf_1atm_ha": round(g_native_ha, 8),
        "G_custom_hr_1atm_ha": round(float(th_hr["G_1atm_rrho_ha"]), 8),
        "diff_hr_minus_native_kcal_mol": round(diff_kcal, 5),
        "within_0p05_kcal_mol": bool(abs(diff_kcal) <= 0.05),
    }


def compute_sp(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    sp_basis: str,
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_298,
) -> Dict[str, Any]:
    t0 = time.time()
    mf = build_df_pcm_mf(
        symbols, coords_ang, xc=XC, basis=sp_basis, charge=charge, spin=spin,
        solvent_model=SOLVENT_MODEL, eps=eps, conv_tol=CONV_TOL_FINAL,
        grid_level=SP_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
    )
    if not mf.converged:
        raise RuntimeError(f"{sp_basis} SP SCF did not converge (q={charge}, N={len(symbols)})")
    dip_mag, dip_vec = com_dipole_debye(mf, symbols, coords_ang)
    return {
        "energy_ha": float(mf.e_tot),
        "basis": sp_basis,
        "grid_level": SP_GRID_LEVEL,
        "lebedev_order": LEBEDEV_ORDER,
        "dipole_com_debye": round(dip_mag, 4),
        "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass",
        "method": f"DF-{XC}/{sp_basis} ({DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={eps}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL})",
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
        "dipole_debye": round(float(res.get("dipole_com_debye", res["dipole_debye"])), 4),
        "dipole_origin": res.get("dipole_origin", "center_of_mass"),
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


def _refresh_com_dipole(res: Dict[str, Any]) -> None:
    """Recompute COM-centered dipole on final stationary geometry (BUG-R4-04)."""
    mf = build_df_pcm_mf(
        res["symbols"], res["coords_ang"], xc=res["xc"], basis=res["basis"],
        charge=res["charge"], spin=res["spin"],
        solvent_model=None if res["solvent_model"] == "gas" else res["solvent_model"],
        eps=EPS_298 if res["eps"] is None else res["eps"],
        conv_tol=CONV_TOL_FINAL, grid_level=int(res["grid_level"]),
        lebedev_order=int(res.get("lebedev_order") or LEBEDEV_ORDER),
    )
    mag, vec = com_dipole_debye(mf, res["symbols"], res["coords_ang"])
    res["dipole_com_debye"] = mag
    res["dipole_com_vec_debye"] = vec
    res["dipole_debye"] = mag
    res["dipole_origin"] = "center_of_mass"


def _load_sme1_seed_coords(monomer_name: str) -> Optional[np.ndarray]:
    """Read ONLY relaxed 3D coordinates from SME-1 sprint1_formose_valleys.json as initial guesses."""
    key = SME1_SEED_NAME_MAP.get(monomer_name)
    if key is None or not SME1_VALLEYS_JSON.exists():
        return None
    with open(SME1_VALLEYS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    v = data.get("valleys", {}).get(key)
    if not v:
        return None
    if list(v["symbols"]) != list(MONOMER_DEFS[monomer_name]["symbols"]):
        return None
    return np.asarray(v["coords_ang"], dtype=float)


def _load_hf321g_seed(name: str) -> Tuple[List[str], np.ndarray, int, Dict[str, Any]]:
    with open(HF_SEEDS_JSON, "r", encoding="utf-8") as f:
        seeds = json.load(f)
    s = seeds[name]
    return list(s["symbols"]), np.asarray(s["coords_A"], dtype=float), int(s["charge"]), s


# ---------------------------------------------------------------------------
# Monomer library (BUG-R4-02: CH2(OH)2 sigma=2 harmonized with SME-1 & Rung 3)
# ---------------------------------------------------------------------------
MONOMER_DEFS: Dict[str, Dict[str, Any]] = {
    "OH-": {
        "symbols": ["O", "H"],
        "coords": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]],
        "charge": -1, "spin": 0, "sigma": 1,
    },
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
        # Gauche-gauche C2 conformer (matches src/rung4_formose_valleys.py:527 sigma_ideal=2)
        "symbols": ["C", "O", "O", "H", "H", "H", "H"],
        "coords": [
            [0.000, 0.000, 0.000],
            [1.410, 0.000, 0.000],
            [-0.505, 1.316, 0.000],
            [-0.365, -0.520, 0.892],
            [-0.365, -0.520, -0.892],
            [-0.258, 1.787, 0.808],
            [1.766, 0.440, -0.785],
        ],
        "charge": 0, "spin": 0, "sigma": 2,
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


def get_or_opt_monomer(name: str, tier: str = "svp_tzvp") -> Dict[str, Any]:
    """Optimize/verify a monomer at exact matching (tier, auxbasis, grid_level, lebedev_order)."""
    opt_basis, sp_basis = basis_pair_for_tier(tier)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    safe = name.replace("=", "_").replace("(", "").replace(")", "").replace("-", "m")
    pkl_path = CKPT_DIR / f"s2_mon_{safe}_{tier}.pkl"
    json_path = CKPT_DIR / f"s2_mon_{safe}_{tier}.json"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            rec = pickle.load(f)
        _log(
            f"[monomer {name} | {tier}] cached E_opt={rec['opt']['energy_ha']:.6f} "
            f"E_sp={rec['sp']['energy_ha']:.6f} N_imag={rec['opt']['n_imag']}"
        )
        return rec

    spec = MONOMER_DEFS[name]
    # Use SME-1 relaxed coordinates ONLY as initial starting guess (always re-optimized at exact grid/leb/basis)
    seed_coords = _load_sme1_seed_coords(name)
    init_coords = seed_coords if seed_coords is not None else np.asarray(spec["coords"], dtype=float)
    init_coords = init_coords - center_of_mass_ang(spec["symbols"], init_coords)

    with df_pcm_env():
        opt = hr.relax_minimum(
            spec["symbols"], init_coords,
            xc=XC, basis=opt_basis, charge=spec["charge"], spin=spec["spin"],
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
            fmax_eV_A=0.006, max_steps=60, maxstep_A=0.15,
            verify_hessian=True, label=f"s2_mon_{safe}_{tier}",
        )
    # Re-center coordinates at COM so dipoles are strictly origin-independent (BUG-R4-04)
    opt["coords_ang"] = opt["coords_ang"] - center_of_mass_ang(opt["symbols"], opt["coords_ang"])
    _refresh_com_dipole(opt)

    sp = compute_sp(opt["symbols"], opt["coords_ang"], sp_basis=sp_basis, charge=spec["charge"], spin=spec["spin"])
    thermo_xchk = native_pyscf_thermo_crosscheck(opt, T_K=298.15, P_atm=1.0, rot_sym=spec["sigma"])

    c2_check = None
    if name == "CH2(OH)2":
        c = opt["coords_ang"]
        d1 = hr.dihedral_deg(c, 5, 2, 0, 1)  # H5-O2-C0-O1
        d2 = hr.dihedral_deg(c, 6, 1, 0, 2)  # H6-O1-C0-O2
        c2_check = {
            "H5_O2_C0_O1_deg": round(d1, 2),
            "H6_O1_C0_O2_deg": round(d2, 2),
            "is_gauche_gauche_C2": bool(30.0 <= abs(d1) <= 100.0 and 30.0 <= abs(d2) <= 100.0 and (d1 * d2 > 0)),
        }

    rec = {
        "name": name,
        "tier": tier,
        "opt_basis": opt_basis,
        "sp_basis": sp_basis,
        "sigma": int(spec["sigma"]),
        "seed_source": "sprint1_formose_valleys.json_coords_only" if seed_coords is not None else "MONOMER_DEFS_guess",
        "opt": opt,
        "sp": sp,
        "native_thermo_crosscheck": thermo_xchk,
        "c2_symmetry_check": c2_check,
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(rec, f)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": name,
                "tier": tier,
                "sigma": int(spec["sigma"]),
                "seed_source": rec["seed_source"],
                "c2_symmetry_check": c2_check,
                "stationary": _serialize_stationary(opt),
                "sp": sp,
                "native_thermo_crosscheck": thermo_xchk,
            },
            f,
            indent=2,
        )
    _log(
        f"[monomer {name} | {tier}] DONE E_opt={opt['energy_ha']:.6f} E_sp={sp['energy_ha']:.6f} "
        f"N_imag={opt['n_imag']} min_f={opt['freqs_cm1'][0]:.1f} dip_COM={opt['dipole_com_debye']:.3f}D "
        f"thermo_diff={thermo_xchk['diff_hr_minus_native_kcal_mol']:+.4f} kcal/mol "
        f"({opt['wall_s'] + sp['wall_s']:.1f}s)"
    )
    return rec


# ---------------------------------------------------------------------------
# Transition-state specs (ordered smallest/fastest first!)
# ---------------------------------------------------------------------------
def build_ts_specs() -> Dict[str, Dict[str, Any]]:
    ordered = [
        (
            "TS_R11_strecker_uncat",
            {
                "priority": 1,
                "equation": "CH2O + HCN -> HOCH2CN",
                "category": "baseline_uncatalyzed_Strecker",
                "ring_type": "4-membered concerted addition (0 catalytic H2O)",
                "tier": "svp_tzvp",
                "reactant_monomers": ["CH2O", "HCN"],
                "product_monomers": ["HOCH2CN"],
                "n_solvent_partners": 0,
                "partner_conc_M": DEFAULT_FEED_M,
                "key_atoms_note": "Refined from HF/3-21G N_imag=1 seed (-1666.6 cm^-1). Quantifies uncatalyzed C-C cyanohydrin baseline.",
            },
        ),
        (
            "TS_R08_taut",
            {
                "priority": 2,
                "equation": "HN=CHOH + H2O -> HCONH2 + H2O",
                "category": "parasitic_HCN_hydrolysis_tautomerization",
                "ring_type": "6-membered cyclic proton-relay (+1 catalytic H2O)",
                "tier": "svp_tzvp",
                "reactant_monomers": ["HN=CHOH", "H2O"],
                "product_monomers": ["HCONH2", "H2O"],
                "n_solvent_partners": 1,
                "partner_conc_M": BULK_WATER_M,
                "key_atoms_note": "Refined from HF/3-21G N_imag=1 seed (-1709.2 cm^-1, 9 atoms C1H5N1O2).",
            },
        ),
        (
            "TS_R08_w1",
            {
                "priority": 3,
                "equation": "HCN + 2 H2O -> HN=CHOH + H2O",
                "category": "parasitic_HCN_hydrolysis_drain",
                "ring_type": "6-membered cyclic proton-relay (+1 catalytic H2O)",
                "tier": "svp_tzvp",
                "reactant_monomers": ["HCN", "H2O", "H2O"],
                "product_monomers": ["HN=CHOH", "H2O"],
                "n_solvent_partners": 2,
                "partner_conc_M": BULK_WATER_M,
                "key_atoms_note": "Refined from HF/3-21G N_imag=1 seed (-1484.2 cm^-1, 9 atoms).",
            },
        ),
        (
            "TS_Cannizzaro_OH",
            {
                "priority": 4,
                "equation": "CH2O + CH2(OH)O- -> HCOO- + CH3OH",
                "category": "parasitic_tar_trap_Cannizzaro_hydride_transfer",
                "ring_type": "Intermolecular hydride transfer (anion, def2-SVPD/TZVPD)",
                "tier": "svpd_tzvpd",
                "reactant_monomers": ["CH2O", "CH2(OH)O-"],
                "product_monomers": ["HCOO-", "CH3OH"],
                "n_solvent_partners": 0,
                "partner_conc_M": DEFAULT_FEED_M,
                "key_atoms_note": "MANDATORY ANION BASIS GATE: def2-SVPD opt/Hess/IRC + def2-TZVPD SP. Refined from HF/3-21G N_imag=1 seed (-1223.4 cm^-1).",
            },
        ),
        (
            "TS_R11_strecker_w1",
            {
                "priority": 5,
                "equation": "CH2O + HCN + H2O -> HOCH2CN + H2O",
                "category": "constructive_CC_Strecker_race",
                "ring_type": "6-membered cyclic proton-relay (+1 catalytic H2O)",
                "tier": "svp_tzvp",
                "reactant_monomers": ["CH2O", "HCN", "H2O"],
                "product_monomers": ["HOCH2CN", "H2O"],
                "n_solvent_partners": 1,
                "partner_conc_M": BULK_WATER_M,
                "key_atoms_note": "Refined from HF/3-21G N_imag=1 seed (-998.7 cm^-1, 10 atoms).",
            },
        ),
    ]
    specs: Dict[str, Dict[str, Any]] = {}
    for name, meta in ordered:
        syms, coords, q, raw_seed = _load_hf321g_seed(name)
        meta["symbols"] = syms
        meta["coords_A"] = coords.tolist()
        meta["charge"] = q
        meta["spin"] = 0
        meta["hf321g_seed_info"] = {
            "E_hf321g_ha": raw_seed["E_hf321g"],
            "freqs_hf321g_cm1": raw_seed["freqs_hf321g"],
            "n_imag_hf321g": raw_seed["n_imag"],
        }
        specs[name] = meta
    return specs


# ---------------------------------------------------------------------------
# Per-step checkpointed P-RFO TS optimizer
# ---------------------------------------------------------------------------
def find_ts_checkpointed(
    name: str,
    symbols: Sequence[str],
    guess_coords: np.ndarray,
    opt_basis: str,
    charge: int = 0,
    spin: int = 0,
    max_steps: int = 35,
    max_step_A: float = 0.06,
    hess_refresh_every: int = 20,
    fmax_eV_A: float = 0.008,
    rms_fmax_eV_A: float = 0.0035,
    imag_freq_ceiling_cm1: float = -50.0,
    deadline_epoch: Optional[float] = None,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """
    P-RFO eigenvector-following from HF/3-21G seed with:
      - Per-step geometry JSON + PKL resume checkpointing (never loses progress!)
      - conv_tol=1e-8 for intermediate steps, conv_tol=1e-9 for exact Hessian / final check
      - Respects deadline_epoch cleanly
    Returns (ts_res_or_None, hit_budget).
    """
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    steps_json = CKPT_DIR / f"s2_prfo_{name}_steps.json"
    state_pkl = CKPT_DIR / f"s2_prfo_{name}_state.pkl"

    masses = hr.get_masses_amu(symbols)
    cur_coords = np.asarray(guess_coords, dtype=float).copy()
    cur_coords = cur_coords - center_of_mass_ang(symbols, cur_coords)

    resumed = False
    if state_pkl.exists():
        with open(state_pkl, "rb") as f:
            st = pickle.load(f)
        if st.get("opt_basis") == opt_basis and st.get("grid_level") == OPT_GRID_LEVEL and st.get("lebedev_order") == LEBEDEV_ORDER:
            cur_coords = np.asarray(st["coords_ang"], dtype=float)
            e_ha = float(st["e_ha"])
            grad = np.asarray(st["grad"], dtype=float)
            H_2d = np.asarray(st["H_2d"], dtype=float)
            dm0 = st["dm0"]
            prev_mode_mw = st["prev_mode_mw"]
            steps_since_hess_reset = int(st["steps_since_hess_reset"])
            hess_is_exact_here = bool(st["hess_is_exact_here"])
            n_exact_hess = int(st["n_exact_hess"])
            trust_A = float(st["trust_A"])
            history = list(st["history"])
            start_step = int(st["next_step"])
            resumed = True
            _log(f"[{name}] RESUMED P-RFO from step={start_step}, E={e_ha:.6f}, max_f={history[-1]['max_force_eV_A']:.4f} eV/A")

    if not resumed:
        with df_pcm_env():
            e_ha, grad, mf = hr.compute_energy_grad(
                symbols, cur_coords, xc=XC, basis=opt_basis, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_OPT,
                grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
            )
            H_2d = hr.hess_4d_to_2d(
                hr.compute_seed_hessian_hf(symbols, cur_coords, basis="3-21G", charge=charge, spin=spin)
            )
        dm0 = mf.make_rdm1()
        prev_mode_mw = None
        steps_since_hess_reset = 0
        hess_is_exact_here = False
        n_exact_hess = 0
        trust_A = float(max_step_A)
        history = []
        start_step = 0

    def _save_state(next_step: int) -> None:
        with open(steps_json, "w", encoding="utf-8") as fj:
            json.dump(
                {
                    "name": name,
                    "opt_basis": opt_basis,
                    "grid_level": OPT_GRID_LEVEL,
                    "lebedev_order": LEBEDEV_ORDER,
                    "next_step": next_step,
                    "latest_coords_ang": [[round(float(x), 6) for x in r] for r in cur_coords],
                    "history": history,
                },
                fj,
                indent=2,
            )
        with open(state_pkl, "wb") as fp:
            pickle.dump(
                {
                    "opt_basis": opt_basis,
                    "grid_level": OPT_GRID_LEVEL,
                    "lebedev_order": LEBEDEV_ORDER,
                    "coords_ang": cur_coords,
                    "e_ha": e_ha,
                    "grad": grad,
                    "H_2d": H_2d,
                    "dm0": dm0,
                    "prev_mode_mw": prev_mode_mw,
                    "steps_since_hess_reset": steps_since_hess_reset,
                    "hess_is_exact_here": hess_is_exact_here,
                    "n_exact_hess": n_exact_hess,
                    "trust_A": trust_A,
                    "history": history,
                    "next_step": next_step,
                },
                fp,
            )

    converged = False
    hit_budget = False
    mf_final = None
    ha_final = None

    with df_pcm_env():
        for step in range(start_step, max_steps):
            forces_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
            max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
            rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))

            history.append(
                {
                    "step": step,
                    "energy_ha": round(float(e_ha), 8),
                    "max_force_eV_A": round(max_f, 5),
                    "rms_force_eV_A": round(rms_f, 5),
                    "trust_A": round(trust_A, 4),
                    "exact_hess": hess_is_exact_here,
                    "coords_ang": [[round(float(x), 6) for x in r] for r in cur_coords],
                    "elapsed_s": round(time.time() - t0, 1),
                }
            )
            _save_state(step + 1)
            if step == start_step or (step + 1) % 3 == 0 or (max_f <= fmax_eV_A):
                _log(f"  [{name} prfo#{step}] E={e_ha:.6f} max_f={max_f:.4f} rms_f={rms_f:.4f} trust={trust_A:.3f}")

            if max_f <= fmax_eV_A and rms_f <= rms_fmax_eV_A:
                _log(f"  [{name}] forces converged (max_f={max_f:.4f}, rms_f={rms_f:.4f}); running EXACT {opt_basis} analytical Hessian...")
                if not hess_is_exact_here:
                    e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
                        symbols, cur_coords, xc=XC, basis=opt_basis, charge=charge, spin=spin,
                        solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                        grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm0,
                    )
                    dm0 = mf_final.make_rdm1()
                    H_2d = hr.hess_4d_to_2d(hess)
                    hess_is_exact_here = True
                    steps_since_hess_reset = 0
                    n_exact_hess += 1
                    _save_state(step + 1)
                ha_final = hr.harmonic_analysis(symbols, cur_coords, H_2d, masses_amu=masses)
                forces_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
                max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
                rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))
                if ha_final["n_imag"] == 1 and float(ha_final["freqs_cm1"][0]) <= imag_freq_ceiling_cm1:
                    converged = True
                    break
                _log(f"  [{name}] exact Hessian gave N_imag={ha_final['n_imag']}, nu0={ha_final['freqs_cm1'][0]:.1f} cm^-1; continuing P-RFO")

            if deadline_epoch is not None and time.time() >= deadline_epoch:
                _log(f"  [{name}] SOFT DEADLINE reached at step {step}; saved exact P-RFO checkpoint for resume.")
                hit_budget = True
                break

            dx_ang, chosen_mode, _idx, overlap, _n_neg = hr.prfo_step(
                symbols, cur_coords, grad, H_2d, masses,
                prev_mode_mw=prev_mode_mw, max_step_A=trust_A,
            )
            step_disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
            if step_disp < 1e-6:
                break

            cand_coords = cur_coords + dx_ang
            try:
                e_new, grad_new, mf_new = hr.compute_energy_grad(
                    symbols, cand_coords, xc=XC, basis=opt_basis, charge=charge, spin=spin,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_OPT,
                    grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER,
                    dm0=dm0 if step_disp < 0.25 else None,
                )
            except RuntimeError:
                trust_A = max(0.015, trust_A * 0.5)
                continue

            if abs(e_new - e_ha) > 0.08 and trust_A > 0.02:
                trust_A = max(0.015, trust_A * 0.5)
                continue

            dx_bohr_flat = (cand_coords - cur_coords).reshape(-1) * hr.ANG_TO_BOHR
            dg_flat = (grad_new - grad).reshape(-1)
            cur_coords = cand_coords
            e_ha, grad, mf_final = e_new, grad_new, mf_new
            dm0 = mf_final.make_rdm1()
            prev_mode_mw = chosen_mode
            steps_since_hess_reset += 1
            hess_is_exact_here = False

            new_max_f = float(np.max(np.linalg.norm(-grad * hr.HA_PER_BOHR_TO_EV_PER_ANG, axis=1)))
            if steps_since_hess_reset >= hess_refresh_every and (deadline_epoch is None or time.time() + 120.0 < deadline_epoch):
                _log(f"  [{name}] refreshing exact {opt_basis} analytical Hessian at step {step + 1}...")
                e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
                    symbols, cur_coords, xc=XC, basis=opt_basis, charge=charge, spin=spin,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                    grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm0,
                )
                dm0 = mf_final.make_rdm1()
                H_2d = hr.hess_4d_to_2d(hess)
                hess_is_exact_here = True
                steps_since_hess_reset = 0
                n_exact_hess += 1
            elif step > 0 and overlap < 0.45 and new_max_f > 0.03:
                H_2d = hr.hess_4d_to_2d(
                    hr.compute_seed_hessian_hf(symbols, cur_coords, basis="3-21G", charge=charge, spin=spin)
                )
                steps_since_hess_reset = 0
            else:
                H_2d = hr.bofill_hessian_update(H_2d, dx_bohr_flat, dg_flat)

            if new_max_f < 0.05:
                trust_A = min(max_step_A, trust_A * 1.15)
            else:
                trust_A = min(max_step_A, trust_A)

    if hit_budget:
        return None, True

    # Final mandatory exact analytical Hessian verification if not already exact here
    if not hess_is_exact_here:
        with df_pcm_env():
            e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
                symbols, cur_coords, xc=XC, basis=opt_basis, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
                grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm0,
            )
        H_2d = hr.hess_4d_to_2d(hess)
        n_exact_hess += 1
        ha_final = hr.harmonic_analysis(symbols, cur_coords, H_2d, masses_amu=masses)
    elif ha_final is None:
        ha_final = hr.harmonic_analysis(symbols, cur_coords, H_2d, masses_amu=masses)

    cur_coords = cur_coords - center_of_mass_ang(symbols, cur_coords)
    if mf_final is None:
        mf_final = build_df_pcm_mf(
            symbols, cur_coords, xc=XC, basis=opt_basis, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_TOL_FINAL,
            grid_level=OPT_GRID_LEVEL, lebedev_order=LEBEDEV_ORDER, dm0=dm0,
        )
    dip_mag, dip_vec = com_dipole_debye(mf_final, symbols, cur_coords)

    forces_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
    max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
    rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))
    imag_freq = float(ha_final["freqs_cm1"][0])
    ts_verified = bool(converged and ha_final["n_imag"] == 1 and imag_freq <= imag_freq_ceiling_cm1)

    imag_vec_mw = ha_final["modes_mw"][:, 0].reshape(len(symbols), 3)
    atom_contrib = np.sum(imag_vec_mw ** 2, axis=1)
    h_contrib = {int(i): float(atom_contrib[i]) for i, s in enumerate(symbols) if s == "H"}

    ts_res = {
        "label": f"s2_{name}",
        "symbols": list(symbols),
        "coords_ang": cur_coords,
        "energy_ha": float(e_ha),
        "charge": int(charge),
        "spin": int(spin),
        "xc": XC,
        "basis": opt_basis,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(OPT_GRID_LEVEL),
        "lebedev_order": int(LEBEDEV_ORDER),
        "seed_hess_used": "HF/3-21G_on_hf321g_seed",
        "converged": bool(converged),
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
        "imag_freq_cm1": imag_freq,
        "n_imag": int(ha_final["n_imag"]),
        "n_imag_strict_1cm1": int(ha_final["n_imag_strict_1cm1"]),
        "imag_mode_mw": ha_final["modes_mw"][:, 0],
        "imag_mode_cart": ha_final["modes_cart"][:, 0],
        "h_imag_participation": h_contrib,
        "is_linear": bool(ha_final["is_linear"]),
        "inertia_amu_ang2": ha_final["inertia_amu_ang2"],
        "opt_history": history,
        "wall_s": round(time.time() - t0, 2),
    }
    return ts_res, False


def _enrich_kinetics(
    kin: Dict[str, Any],
    sep_monomers: Sequence[Dict[str, Any]],
    ts_res: Dict[str, Any],
    r_res: Dict[str, Any],
    p_res: Dict[str, Any],
    n_solvent_partners: int,
    partner_conc_M: float,
    e_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Aligned Eckart->Wigner switch, pKw(T) annotation, and dimensionally exact diffusion capping."""
    nu_imag = float(ts_res["freqs_cm1"][0])
    symbols = ts_res["symbols"]
    ha_t = hr.harmonic_analysis(symbols, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])
    ha_r = hr.harmonic_analysis(symbols, r_res["coords_ang"], r_res["hessian_ha_bohr2"])

    for T_key, entry in kin["by_temperature"].items():
        T = float(entry["T_K"])
        k_w = float(entry["k_wigner_s_inv"])
        t_half_w = math.log(2.0) / k_w if k_w > 0 else float("inf")
        primary_name, kappa_use, eckart_breakdown, eckart_note = choose_primary_tunneling(
            nu_imag, float(entry["kappa_wigner"]), float(entry["kappa_eckart"])
        )
        entry["half_life_Wigner_s"] = t_half_w
        entry["half_life_Wigner_human"] = hr.format_clock_time(t_half_w)
        entry["eckart_parabolic_breakdown_flag"] = bool(eckart_breakdown)
        entry["eckart_breakdown_note"] = eckart_note
        entry["primary_tunneling_method"] = primary_name
        entry["primary_kappa"] = round(kappa_use, 4)
        entry["primary_k_s_inv"] = k_w if eckart_breakdown else float(entry["k_eckart_s_inv"])
        entry["primary_half_life_s"] = t_half_w if eckart_breakdown else float(entry["half_life_eckart_s"])
        entry["primary_half_life_human"] = (
            entry["half_life_Wigner_human"] if eckart_breakdown else entry["half_life_eckart_human"]
        )
        entry["pKw_used"] = pkw_at_temp(T)
        if T >= 320.0:
            entry["pcm_eps_disclosure"] = f"eps={EPS_298} reused at {T:.2f} K (real liquid water ~{EPS_353_REF}); k_diff(T) linear scaling ignores ~2.5x viscosity drop (conservative floor)."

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
            k_1M_raw = kappa_use * pref * math.exp(-dG_1M / (hr.R_KCAL_MOL_K * T))
            k_diff = hr.K_DIFF_WATER_298 * (T / 298.15)
            molecularity = len(sep_monomers)
            effective_order = molecularity - max(0, n_solvent_partners)

            diff_capped = False
            if molecularity == 2 and k_1M_raw > 0:
                k_1M = 1.0 / ((1.0 / k_1M_raw) + (1.0 / k_diff))
                k_pseudo = k_1M * (float(partner_conc_M) ** max(0, n_solvent_partners))
                diff_capped = k_1M_raw > 0.01 * k_diff
            else:
                k_1M = k_1M_raw
                k_pseudo_raw = k_1M_raw * (float(partner_conc_M) ** max(0, n_solvent_partners))
                if effective_order == 2 and k_pseudo_raw > 0:
                    # Dimensionally exact cap on effective bimolecular rate (M^-1 s^-1)
                    k_pseudo = 1.0 / ((1.0 / k_pseudo_raw) + (1.0 / k_diff))
                    diff_capped = k_pseudo_raw > 0.01 * k_diff
                else:
                    k_pseudo = k_pseudo_raw

            t_half_1M = math.log(2.0) / k_1M if k_1M > 0 else float("inf")
            t_half_pseudo = math.log(2.0) / k_pseudo if k_pseudo > 0 else float("inf")
            conc_shift = -hr.R_KCAL_MOL_K * T * math.log(max(float(partner_conc_M), 1e-30)) * max(0, n_solvent_partners)

            entry["separated_multimolecular"] = {
                "molecularity": molecularity,
                "effective_order_after_solvent": effective_order,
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
                "k_diff_used_M_inv_s_inv": round(k_diff, 1),
                "note_diff_capped": bool(diff_capped),
            }
    return kin


def run_single_ts(
    name: str,
    spec: Dict[str, Any],
    monomer_caches: Dict[str, Dict[str, Dict[str, Any]]],
    deadline_epoch: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    t0_all = time.time()
    tier = spec["tier"]
    opt_basis, sp_basis = basis_pair_for_tier(tier)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_ckpt_json = CKPT_DIR / f"s2_ts_{name}.json"
    out_ckpt_pkl = CKPT_DIR / f"s2_ts_{name}.pkl"

    if out_ckpt_json.exists() and out_ckpt_pkl.exists():
        with open(out_ckpt_json, "r", encoding="utf-8") as f:
            rec = json.load(f)
        # Ensure monomers required for analysis are loaded in cache
        mc = monomer_caches.setdefault(tier, {})
        for m in spec["reactant_monomers"] + spec["product_monomers"]:
            if m not in mc:
                mc[m] = get_or_opt_monomer(m, tier=tier)
        if name == "TS_Cannizzaro_OH":
            for extra in ("CH2(OH)2", "H2O", "OH-"):
                if extra not in mc:
                    mc[extra] = get_or_opt_monomer(extra, tier=tier)
        _log(f"[{name}] LOADED complete s2 checkpoint (ts_verified={rec['ts_verified']}, irc={rec['irc_verified']})")
        return rec

    syms = spec["symbols"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    guess = np.asarray(spec["coords_A"], dtype=float)

    # Strict atom, charge, electron, and spin conservation check (BUG-R4-05)
    r_mon_syms = [s for m in spec["reactant_monomers"] for s in MONOMER_DEFS[m]["symbols"]]
    r_mon_q = sum(int(MONOMER_DEFS[m]["charge"]) for m in spec["reactant_monomers"])
    r_mon_sp = [int(MONOMER_DEFS[m]["spin"]) for m in spec["reactant_monomers"]]
    p_mon_syms = [s for m in spec["product_monomers"] for s in MONOMER_DEFS[m]["symbols"]]
    p_mon_q = sum(int(MONOMER_DEFS[m]["charge"]) for m in spec["product_monomers"])
    p_mon_sp = [int(MONOMER_DEFS[m]["spin"]) for m in spec["product_monomers"]]
    acb_mon = hr.verify_atom_charge_balance(
        r_mon_syms, r_mon_q, sum(r_mon_sp),
        syms, charge, spin,
        p_mon_syms, p_mon_q, sum(p_mon_sp),
    )
    spin_strict = verify_reaction_spin_balance(r_mon_sp, spin, p_mon_sp)
    acb_mon["spin_strict_check"] = spin_strict
    if not (acb_mon["balanced"] and spin_strict["spin_ok"]):
        raise ValueError(f"{name} failed atom/charge/spin conservation: {acb_mon}")

    # Step 1: P-RFO TS refinement directly from HF/3-21G converged N_imag=1 seed
    ts_pkl = CKPT_DIR / f"s2_{name}_ts_only.pkl"
    if ts_pkl.exists():
        with open(ts_pkl, "rb") as f:
            ts_res = pickle.load(f)
        _log(f"[{name}] loaded s2 TS cache N_imag={ts_res['n_imag']} nu*={ts_res['imag_freq_cm1']:.1f} cm-1")
    else:
        _log(
            f"[{name}] starting P-RFO from HF/3-21G seed (N={len(syms)}, q={charge}, "
            f"DF-{XC}/{opt_basis} IEF-PCM leb={LEBEDEV_ORDER} grid={OPT_GRID_LEVEL}, max_step=0.06 A)"
        )
        ts_res, hit_budget = find_ts_checkpointed(
            name, syms, guess, opt_basis=opt_basis, charge=charge, spin=spin,
            max_steps=35, max_step_A=0.06, hess_refresh_every=20,
            fmax_eV_A=0.008, rms_fmax_eV_A=0.0035, imag_freq_ceiling_cm1=-50.0,
            deadline_epoch=deadline_epoch,
        )
        if hit_budget or ts_res is None:
            return None
        with open(ts_pkl, "wb") as f:
            pickle.dump(ts_res, f)
        _log(
            f"[{name}] TS DONE verified={ts_res['ts_verified']} conv={ts_res['converged']} "
            f"steps={ts_res['n_steps']} n_hess={ts_res['n_exact_hessians']} "
            f"N_imag={ts_res['n_imag']} nu*={ts_res['imag_freq_cm1']:.1f} cm-1 "
            f"max_f={ts_res['max_force_eV_A']:.4f} eV/A dip_COM={ts_res['dipole_com_debye']:.3f}D ({ts_res['wall_s']:.1f}s)"
        )

    if not ts_res["ts_verified"]:
        _log(
            f"[{name}] WARNING: TS not yet fully verified "
            f"(converged={ts_res['converged']}, N_imag={ts_res['n_imag']}, "
            f"nu*={ts_res['imag_freq_cm1']:.1f} cm-1, max_f={ts_res['max_force_eV_A']:.4f} eV/A); skipping IRC."
        )
        record = {
            "id": name,
            "equation": spec["equation"],
            "category": spec["category"],
            "ring_type": spec["ring_type"],
            "basis_tier": tier,
            "opt_basis": opt_basis,
            "sp_basis": sp_basis,
            "ts_verified": False,
            "irc_verified": False,
            "atom_charge_balance": acb_mon,
            "hf321g_seed_info": spec["hf321g_seed_info"],
            "ts": _serialize_stationary(ts_res),
            "failure_reason": (
                f"unverified (converged={ts_res['converged']}, N_imag={ts_res['n_imag']}, "
                f"nu0={ts_res['imag_freq_cm1']:.2f} cm-1, max_f={ts_res['max_force_eV_A']:.4f} eV/A)"
            ),
            "wall_s": round(time.time() - t0_all, 2),
        }
        with open(out_ckpt_json, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        with open(out_ckpt_pkl, "wb") as f:
            pickle.dump({"record": record, "ts_res": ts_res}, f)
        return record

    # Step 2: Bidirectional IRC connectivity (both endpoints verified N_imag == 0!)
    _log(f"[{name}] starting bidirectional IRC connectivity (±0.10 A along imag_mode_mw)...")
    with df_pcm_env():
        irc_res = hr.verify_irc_connectivity(
            syms, ts_res,
            reactant_ref=None, product_ref=None,
            delta_A=0.10, irc_fmax_eV_A=0.010,
            n_path_frames=15, max_steps_stage1=18, max_steps_stage2=45,
        )

    # Step 2b: Ensure basis-matched monomers are optimized & cached lazily
    mc = monomer_caches.setdefault(tier, {})
    needed_m = list(dict.fromkeys(spec["reactant_monomers"] + spec["product_monomers"]))
    if name == "TS_Cannizzaro_OH":
        for extra in ("CH2(OH)2", "H2O", "OH-"):
            if extra not in needed_m:
                needed_m.append(extra)
    for m in needed_m:
        if m not in mc:
            mc[m] = get_or_opt_monomer(m, tier=tier)

    # Auto-orient reactant vs product by covalent bond signatures
    p_target_bonds = Counter()
    for m in spec["product_monomers"]:
        mo = mc[m]["opt"]
        p_target_bonds.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))
    r_target_bonds = Counter()
    for m in spec["reactant_monomers"]:
        mo = mc[m]["opt"]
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
        raw_f = list(reversed(irc_res["xyz_path_frames"]))
        e_ref = float(r_res["energy_ha"])
        frames = [
            {
                "frame": idx,
                "label": "reactant" if idx == 0 else ("TS" if idx == len(raw_f) // 2 else ("product" if idx == len(raw_f) - 1 else f"path_{idx}")),
                "energy_ha": fr["energy_ha"],
                "rel_energy_kcal_mol": round((fr["energy_ha"] - e_ref) * hr.HA_TO_KCAL_MOL, 4),
                "coords_ang": fr["coords_ang"],
            }
            for idx, fr in enumerate(raw_f)
        ]
    else:
        r_res, p_res = ep_a, ep_b
        frames = irc_res["xyz_path_frames"]

    # Refresh COM-centered dipoles on RC and PC (BUG-R4-04)
    _refresh_com_dipole(r_res)
    _refresh_com_dipole(p_res)

    r_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(syms, r_res["coords_ang"])]
    p_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(syms, p_res["coords_ang"])]
    bond_change = r_bonds != p_bonds
    _log(
        f"[{name}] IRC DONE connected={irc_res['irc_connected']} bond_change={bond_change} "
        f"swapped={swapped} r_Nimag={r_res['n_imag']} p_Nimag={p_res['n_imag']} "
        f"score_rp={min(score_ab, score_ba)} score_pr={max(score_ab, score_ba)}"
    )

    # Step 3: Basis-matched SP upgrades (grid_level=3, lebedev_order=17)
    _log(f"[{name}] running DF-{XC}/{sp_basis} (grid=3, leb=17) IEF-PCM single points (RC, TS, PC)...")
    sp_r = compute_sp(syms, r_res["coords_ang"], sp_basis=sp_basis, charge=charge, spin=spin)
    sp_t = compute_sp(syms, ts_res["coords_ang"], sp_basis=sp_basis, charge=charge, spin=spin)
    sp_p = compute_sp(syms, p_res["coords_ang"], sp_basis=sp_basis, charge=charge, spin=spin)

    # Step 4: Native PySCF thermo.thermo() cross-checks (BUG-R4-03 fixed!)
    tx_r = native_pyscf_thermo_crosscheck(r_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_t = native_pyscf_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_p = native_pyscf_thermo_crosscheck(p_res, T_K=298.15, P_atm=1.0, rot_sym=1)

    # Step 5: Kinetics (opt basis and SP//opt basis)
    sep_mons = [mc[m] for m in spec["reactant_monomers"]]
    kin_opt = hr.compute_eyring_tunneling_kinetics(
        r_res, ts_res, p_res, T_list_K=(298.15, 353.15),
        reactant_sigma=1, ts_sigma=1, product_sigma=1,
    )
    kin_opt = _enrich_kinetics(
        kin_opt, sep_mons, ts_res, r_res, p_res,
        n_solvent_partners=spec["n_solvent_partners"],
        partner_conc_M=spec["partner_conc_M"],
    )

    e_ov_sp = {
        "reactant": sp_r["energy_ha"],
        "ts": sp_t["energy_ha"],
        "product": sp_p["energy_ha"],
        "sep": [m["sp"]["energy_ha"] for m in sep_mons],
    }
    kin_sp = hr.compute_eyring_tunneling_kinetics(
        r_res, ts_res, p_res, T_list_K=(298.15, 353.15),
        reactant_sigma=1, ts_sigma=1, product_sigma=1,
        energy_override_ha=e_ov_sp,
    )
    kin_sp = _enrich_kinetics(
        kin_sp, sep_mons, ts_res, r_res, p_res,
        n_solvent_partners=spec["n_solvent_partners"],
        partner_conc_M=spec["partner_conc_M"],
        e_override=e_ov_sp,
    )

    # Separated-monomer reaction dG_rxn at 298.15 K and 353.15 K (SP//opt, exact matched basis!)
    p_mons = [mc[m] for m in spec["product_monomers"]]
    dG_rxn_sep = {}
    for T_K in (298.15, 353.15):
        def _sum_g(mlist):
            tot = 0.0
            for m in mlist:
                mo = m["opt"]
                ha_m = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
                tot += hr.compute_rrho_thermo(
                    m["sp"]["energy_ha"], mo["symbols"], mo["coords_ang"], ha_m["freqs_cm1"],
                    ha_m["inertia_amu_ang2"], ha_m["is_linear"], T_K=T_K, rot_sym=m["sigma"], spin=mo["spin"],
                )["G_1M_rrho_ha"]
            return tot
        dG_rxn_sep[f"{T_K:.2f}K"] = round((_sum_g(p_mons) - _sum_g(sep_mons)) * hr.HA_TO_KCAL_MOL, 4)

    acb_irc = hr.verify_atom_charge_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"],
        ts_res["symbols"], ts_res["charge"], ts_res["spin"],
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )
    acb_irc["spin_strict_check"] = verify_reaction_spin_balance([r_res["spin"]], ts_res["spin"], [p_res["spin"]])

    k298_s = kin_sp["by_temperature"]["298.15K"]
    k353_s = kin_sp["by_temperature"]["353.15K"]
    record: Dict[str, Any] = {
        "id": name,
        "equation": spec["equation"],
        "category": spec["category"],
        "ring_type": spec["ring_type"],
        "basis_tier": tier,
        "opt_basis": opt_basis,
        "sp_basis": sp_basis,
        "key_atoms_note": spec["key_atoms_note"],
        "hf321g_seed_info": spec["hf321g_seed_info"],
        "reactant_monomers": spec["reactant_monomers"],
        "product_monomers": spec["product_monomers"],
        "n_atoms": len(syms),
        "charge": charge,
        "spin": spin,
        "ts_verified": bool(ts_res["ts_verified"]),
        "irc_verified": bool(irc_res["irc_connected"] and acb_irc["balanced"] and acb_irc["spin_strict_check"]["spin_ok"]),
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
            "reactant": _build_xyz_block(syms, r_res["coords_ang"], f"{name} RC {opt_basis} E={r_res['energy_ha']:.6f}"),
            "ts": _build_xyz_block(syms, ts_res["coords_ang"], f"{name} TS {opt_basis} nu*={ts_res['imag_freq_cm1']:.1f}cm-1 E={ts_res['energy_ha']:.6f}"),
            "product": _build_xyz_block(syms, p_res["coords_ang"], f"{name} PC {opt_basis} E={p_res['energy_ha']:.6f}"),
        },
        "sp_single_points": {"reactant": sp_r, "ts": sp_t, "product": sp_p},
        "native_thermo_crosscheck": {"reactant": tx_r, "ts": tx_t, "product": tx_p},
        "dG_rxn_separated_1M_298K_sp_kcal_mol": dG_rxn_sep["298.15K"],
        "dG_rxn_separated_1M_353K_sp_kcal_mol": dG_rxn_sep["353.15K"],
        "thermodynamic_closure_err_298K_kcal_mol": k298_s["thermodynamic_closure_err_kcal_mol"],
        "thermodynamic_closure_err_353K_kcal_mol": k353_s["thermodynamic_closure_err_kcal_mol"],
        "kinetics_opt": kin_opt,
        "kinetics_sp": kin_sp,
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
        f"[{name}] COMPLETE {sp_basis}//{opt_basis} 298.15K: "
        f"dG‡={k298_s['dG_dag_fwd_rrho_kcal_mol']:.4f} kcal/mol, dG_rxn={k298_s['dG_rxn_rrho_kcal_mol']:.4f}, "
        f"nu*={ts_res['imag_freq_cm1']:.1f} cm-1, t1/2={k298_s['primary_half_life_human']} "
        f"({k298_s['primary_tunneling_method']}), closure={k298_s['thermodynamic_closure_err_kcal_mol']:.1e}, "
        f"ts_tx={tx_t['diff_hr_minus_native_kcal_mol']:+.4f}, wall={record['wall_s']:.1f}s"
    )
    return record


def _g1M_from_monomer(mon: Dict[str, Any], T_K: float) -> float:
    mo = mon["opt"]
    ha = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
    return hr.compute_rrho_thermo(
        mon["sp"]["energy_ha"], mo["symbols"], mo["coords_ang"], ha["freqs_cm1"],
        ha["inertia_amu_ang2"], ha["is_linear"], T_K=T_K, rot_sym=mon["sigma"], spin=mo["spin"],
    )["G_1M_rrho_ha"]


def build_selectivity_and_tar_analysis(
    results: Dict[str, Any],
    monomer_caches: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Head-to-head race vs Rung 3 TS8_CH2O_3H2O_w2 + Strecker/HCN/Cannizzaro comparisons."""
    analysis: Dict[str, Any] = {
        "rung3_anchor": RUNG3_TS8_ANCHOR,
        "head_to_head_vs_TS8_CH2O_3H2O_w2": {},
        "strecker_water_catalysis": None,
        "cannizzaro_vs_strecker_and_hydration": None,
        "hcn_hydrolysis_drain_cascade": None,
    }

    for k, v in results.items():
        if not v.get("kinetics_sp"):
            continue
        b298 = v["kinetics_sp"]["by_temperature"]["298.15K"]
        b353 = v["kinetics_sp"]["by_temperature"]["353.15K"]
        dg = float(b298["dG_dag_fwd_rrho_kcal_mol"])
        k_p = float(b298["primary_k_s_inv"])
        analysis["head_to_head_vs_TS8_CH2O_3H2O_w2"][k] = {
            "basis": f"{v['sp_basis']}//{v['opt_basis']}",
            "dG_dag_unimol_298K_kcal_mol": dg,
            "ddG_dag_minus_TS8_kcal_mol": round(dg - RUNG3_TS8_ANCHOR["dG_dag_fwd_rrho_kcal_mol"], 4),
            "primary_tunneling_298K": b298["primary_tunneling_method"],
            "t_half_298K_human": b298["primary_half_life_human"],
            "t_half_298K_s": b298["primary_half_life_s"],
            "t_half_353K_human": b353["primary_half_life_human"],
            "unimol_rate_ratio_over_TS8_eckart": k_p / RUNG3_TS8_ANCHOR["k_eckart_298K_s_inv"],
            "dG_dag_partner_conc_298K_kcal_mol": b298.get("separated_multimolecular", {}).get("dG_dag_at_partner_conc_rrho_kcal_mol"),
            "t_half_partner_conc_298K_human": b298.get("separated_multimolecular", {}).get("half_life_pseudo_human"),
        }

    # Strecker water catalysis (+1 H2O vs uncatalyzed)
    if "TS_R11_strecker_uncat" in results and "TS_R11_strecker_w1" in results:
        u = results["TS_R11_strecker_uncat"].get("kinetics_sp", {}).get("by_temperature", {}).get("298.15K")
        w = results["TS_R11_strecker_w1"].get("kinetics_sp", {}).get("by_temperature", {}).get("298.15K")
        if u and w:
            analysis["strecker_water_catalysis"] = {
                "uncat_dG_dag_298K_kcal_mol": u["dG_dag_fwd_rrho_kcal_mol"],
                "w1_dG_dag_298K_kcal_mol": w["dG_dag_fwd_rrho_kcal_mol"],
                "barrier_drop_w1_kcal_mol": round(w["dG_dag_fwd_rrho_kcal_mol"] - u["dG_dag_fwd_rrho_kcal_mol"], 4),
                "speedup_unimol_298K": w["primary_k_s_inv"] / max(u["primary_k_s_inv"], 1e-300),
            }

    # HCN hydrolysis drain cascade
    drain = {}
    for k in ("TS_R08_w1", "TS_R08_taut"):
        if k in results and results[k].get("kinetics_sp"):
            b298 = results[k]["kinetics_sp"]["by_temperature"]["298.15K"]
            b353 = results[k]["kinetics_sp"]["by_temperature"]["353.15K"]
            drain[k] = {
                "dG_dag_unimol_298K_kcal_mol": b298["dG_dag_fwd_rrho_kcal_mol"],
                "dG_rxn_unimol_298K_kcal_mol": b298["dG_rxn_rrho_kcal_mol"],
                "primary_tunneling_method": b298["primary_tunneling_method"],
                "t_half_298K_human": b298["primary_half_life_human"],
                "t_half_353K_human": b353["primary_half_life_human"],
                "dG_dag_55p5M_298K_kcal_mol": b298.get("separated_multimolecular", {}).get("dG_dag_at_partner_conc_rrho_kcal_mol"),
                "t_half_55p5M_298K_human": b298.get("separated_multimolecular", {}).get("half_life_pseudo_human"),
                "dG_dag_55p5M_353K_kcal_mol": b353.get("separated_multimolecular", {}).get("dG_dag_at_partner_conc_rrho_kcal_mol"),
                "t_half_55p5M_353K_human": b353.get("separated_multimolecular", {}).get("half_life_pseudo_human"),
            }
    if drain:
        analysis["hcn_hydrolysis_drain_cascade"] = drain

    # Cannizzaro tar trap (exact SVPD/TZVPD bimolecular + pure-PySCF continuum pKa + exploratory lit sweep)
    mc_d = monomer_caches.get("svpd_tzvpd", {})
    if "TS_Cannizzaro_OH" in results and results["TS_Cannizzaro_OH"].get("kinetics_sp"):
        can_v = results["TS_Cannizzaro_OH"]
        can298 = can_v["kinetics_sp"]["by_temperature"]["298.15K"]
        can353 = can_v["kinetics_sp"]["by_temperature"]["353.15K"]
        can_mm298 = can298.get("separated_multimolecular", {})
        can_mm353 = can353.get("separated_multimolecular", {})

        hyd_info = {}
        pka_info = {}
        if all(m in mc_d for m in ("CH2O", "H2O", "CH2(OH)2")):
            dG_hyd_298 = (_g1M_from_monomer(mc_d["CH2(OH)2"], 298.15) - _g1M_from_monomer(mc_d["CH2O"], 298.15) - _g1M_from_monomer(mc_d["H2O"], 298.15)) * hr.HA_TO_KCAL_MOL
            dG_hyd_353 = (_g1M_from_monomer(mc_d["CH2(OH)2"], 353.15) - _g1M_from_monomer(mc_d["CH2O"], 353.15) - _g1M_from_monomer(mc_d["H2O"], 353.15)) * hr.HA_TO_KCAL_MOL
            K_hyd_298 = math.exp(-dG_hyd_298 / (hr.R_KCAL_MOL_K * 298.15)) * BULK_WATER_M
            K_hyd_353 = math.exp(-dG_hyd_353 / (hr.R_KCAL_MOL_K * 353.15)) * BULK_WATER_M
            hyd_info = {
                "basis": "DF-B3LYP/def2-TZVPD//def2-SVPD IEF-PCM",
                "dG_hyd_1M_298K_kcal_mol": round(dG_hyd_298, 4),
                "K_hyd_times_55p5_298K": round(K_hyd_298, 3),
                "frac_free_CH2O_298K": round(1.0 / (1.0 + K_hyd_298), 6),
                "frac_methanediol_298K": round(K_hyd_298 / (1.0 + K_hyd_298), 6),
                "dG_hyd_1M_353K_kcal_mol": round(dG_hyd_353, 4),
                "K_hyd_times_55p5_353K": round(K_hyd_353, 3),
            }
        else:
            dG_hyd_298 = RUNG3_TS8_ANCHOR["dG_rxn_rrho_kcal_mol"]
            K_hyd_298 = math.exp(-dG_hyd_298 / (hr.R_KCAL_MOL_K * 298.15)) * BULK_WATER_M

        if all(m in mc_d for m in ("CH2(OH)2", "OH-", "CH2(OH)O-", "H2O")):
            dG_dep_298 = (_g1M_from_monomer(mc_d["CH2(OH)O-"], 298.15) + _g1M_from_monomer(mc_d["H2O"], 298.15) - _g1M_from_monomer(mc_d["CH2(OH)2"], 298.15) - _g1M_from_monomer(mc_d["OH-"], 298.15)) * hr.HA_TO_KCAL_MOL
            dG_dep_353 = (_g1M_from_monomer(mc_d["CH2(OH)O-"], 353.15) + _g1M_from_monomer(mc_d["H2O"], 353.15) - _g1M_from_monomer(mc_d["CH2(OH)2"], 353.15) - _g1M_from_monomer(mc_d["OH-"], 353.15)) * hr.HA_TO_KCAL_MOL
            K_eq_298 = math.exp(-dG_dep_298 / (hr.R_KCAL_MOL_K * 298.15))
            K_eq_353 = math.exp(-dG_dep_353 / (hr.R_KCAL_MOL_K * 353.15))
            pka_298 = PKW_298 - math.log10(K_eq_298 / BULK_WATER_M)
            pka_353 = PKW_353 - math.log10(K_eq_353 / BULK_WATER_M)
            pka_info = {
                "basis": "DF-B3LYP/def2-TZVPD//def2-SVPD IEF-PCM (bare continuum OH-)",
                "dG_deprot_1M_298K_kcal_mol": round(dG_dep_298, 4),
                "implied_pKa_298K_pKw14": round(pka_298, 2),
                "dG_deprot_1M_353K_kcal_mol": round(dG_dep_353, 4),
                "implied_pKa_353K_pKw12p60": round(pka_353, 2),
                "caveat": "Bare continuum OH- omits explicit OH-(H2O)3 first-shell H-bonds; do NOT feed bare-OH- pKa directly into ODE without microsolvation.",
            }

        frac_free = 1.0 / (1.0 + K_hyd_298)
        frac_hyd = K_hyd_298 / (1.0 + K_hyd_298)
        k_cann_298 = float(can_mm298.get("k_std_1M_primary", 0.0))
        k_cann_353 = float(can_mm353.get("k_std_1M_primary", 0.0))
        speciation_sweep = []
        for T_K, k_cann_1M, pkw in ((298.15, k_cann_298, PKW_298), (353.15, k_cann_353, PKW_353)):
            for pka in (12.5, 13.3, 14.0):
                for pH in (7.0, 10.0):
                    ch2o_tot = DEFAULT_FEED_M
                    c_free = ch2o_tot * frac_free
                    c_hyd = ch2o_tot * frac_hyd
                    ratio_ion = 10.0 ** (pH - pka)
                    c_anion = c_hyd * (ratio_ion / (1.0 + ratio_ion))
                    v_cann = k_cann_1M * c_free * c_anion
                    k_loss = (2.0 * v_cann) / ch2o_tot
                    t_half_loss = math.log(2.0) / k_loss if k_loss > 0 else float("inf")
                    speciation_sweep.append(
                        {
                            "T_K": T_K,
                            "pKw_used": pkw,
                            "OH_minus_M": 10.0 ** (pH - pkw),
                            "pKa_lit_estimate_NOT_pyscf": pka,
                            "pH": pH,
                            "CH2O_total_M": ch2o_tot,
                            "k_CH2O_loss_pseudo_s_inv": k_loss,
                            "t_half_CH2O_loss_s": t_half_loss,
                            "t_half_CH2O_loss_human": hr.format_clock_time(t_half_loss),
                        }
                    )

        analysis["cannizzaro_vs_strecker_and_hydration"] = {
            "pure_pyscf_bimolecular_TZVPD_SVPD": {
                "dG_dag_unimol_complex_298K_kcal_mol": can298["dG_dag_fwd_rrho_kcal_mol"],
                "dG_dag_1M_298K_kcal_mol": can_mm298.get("dG_dag_1M_rrho_kcal_mol"),
                "dG_rxn_complex_298K_kcal_mol": can298["dG_rxn_rrho_kcal_mol"],
                "dG_rxn_separated_1M_298K_kcal_mol": can_v["dG_rxn_separated_1M_298K_sp_kcal_mol"],
                "k_Cann_1M_298K_M_inv_s_inv": k_cann_298,
                "half_life_1M_298K_human": can_mm298.get("half_life_1M_human"),
                "dG_dag_1M_353K_kcal_mol": can_mm353.get("dG_dag_1M_rrho_kcal_mol"),
                "k_Cann_1M_353K_M_inv_s_inv": k_cann_353,
                "half_life_1M_353K_human": can_mm353.get("half_life_1M_human"),
            },
            "ch2o_hydration_equilibrium_SVPD_TZVPD": hyd_info,
            "bare_continuum_pKa_CH2OH2_SVPD_TZVPD": pka_info,
            "exploratory_pH_speciation_sweep": {
                "provenance_tag": "EXPLORATORY_LITERATURE_PKA_NOT_PYSCF",
                "note": "Literature pKa(CH2(OH)2)~13.3 used ONLY for exploratory pH sweep; pKw(298.15K)=14.00, pKw(353.15K)=12.60; eps=78.4 reused at 353K (vs ~60.9).",
                "rows": speciation_sweep,
            },
        }
    return analysis


def _write_output(
    results: Dict[str, Any],
    monomer_caches: Dict[str, Dict[str, Dict[str, Any]]],
    t_start: float,
    attempted: List[str],
    skipped_for_budget: List[str],
    partial_prfo_checkpoints: List[str],
) -> None:
    analysis = build_selectivity_and_tar_analysis(results, monomer_caches)
    mon_summary: Dict[str, Any] = {}
    max_tx_err = 0.0
    n_mon_ver = 0
    n_mon_tot = 0
    for tier, mc in monomer_caches.items():
        mon_summary[tier] = {}
        for mname, m in mc.items():
            n_mon_tot += 1
            if m["opt"]["n_imag"] == 0:
                n_mon_ver += 1
            max_tx_err = max(max_tx_err, abs(m["native_thermo_crosscheck"]["diff_hr_minus_native_kcal_mol"]))
            mon_summary[tier][mname] = {
                "sigma": m["sigma"],
                "seed_source": m["seed_source"],
                "c2_symmetry_check": m.get("c2_symmetry_check"),
                "stationary": _serialize_stationary(m["opt"]),
                "sp": m["sp"],
                "native_thermo_crosscheck": m["native_thermo_crosscheck"],
            }
    for v in results.values():
        tx = v.get("native_thermo_crosscheck", {})
        for part in ("reactant", "ts", "product"):
            if part in tx:
                max_tx_err = max(max_tx_err, abs(tx[part]["diff_hr_minus_native_kcal_mol"]))

    verified_ts = [k for k, v in results.items() if v.get("ts_verified")]
    verified_irc = [k for k, v in results.items() if v.get("irc_verified")]
    payload = {
        "schema_version": "2.0",
        "rung": 4,
        "sprint": 2,
        "cycle_id": "exp21_rung4_self_copying_loop_marathon",
        "expert_id": "prebiotic_tar_chemist",
        "safdi_fixes_applied": [
            "BUG-R4-02: CH2(OH)2 sigma=2 harmonized with SME-1 & Rung 3 + dihedral C2 check",
            "BUG-R4-03: Imaginary/non-positive freq_au filtered before native pyscf.hessian.thermo.thermo() on all TSs",
            "BUG-R4-04: Explicit auxbasis='def2-universal-jkfit' + COM-origin dipoles on all species/anions",
            "BUG-R4-05: Strict spin conservation helper (Clebsch-Gordan / closed-shell equality, no '% 2' shortcut)",
            "BUG-R4-06: Aligned Eckart breakdown switch (|nu*|>1800 cm^-1 OR kappa_e>1000); pKw(353.15K)=12.60; eps=78.4 vs 60.9 disclosed; dimensionally exact diffusion capping",
            "ANION BASIS GATE: def2-SVPD/def2-TZVPD for TS_Cannizzaro_OH, all anionic monomers (CH2(OH)O-, HCOO-, OH-), and basis-matched neutral Cannizzaro partners",
        ],
        "method": {
            "neutral_opt_hess_irc": f"DF-{XC}/{OPT_BASIS_NEUTRAL} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, conv_tol={CONV_TOL_OPT}/{CONV_TOL_FINAL})",
            "neutral_sp_upgrade": f"DF-{XC}/{SP_BASIS_NEUTRAL} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, conv_tol={CONV_TOL_FINAL})",
            "anion_opt_hess_irc": f"DF-{XC}/{OPT_BASIS_ANION} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, conv_tol={CONV_TOL_OPT}/{CONV_TOL_FINAL})",
            "anion_sp_upgrade": f"DF-{XC}/{SP_BASIS_ANION} (auxbasis={DF_AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, conv_tol={CONV_TOL_FINAL})",
            "symmetry": False,
            "zero_fitted_rate_constants": True,
            "pyscf_threads": 1,
            "native_thermo_crosscheck": "pyscf.hessian.thermo.thermo(mf, freq_au_real_pos, T, 101325.0)",
            "eckart_breakdown_rule": f"|nu*| > {ECKART_BREAKDOWN_CM1:.0f} cm^-1 OR kappa_eckart > {ECKART_BREAKDOWN_KAPPA:.0f}",
        },
        "declared_assumptions": [
            f"T=298.15 K (pKw={PKW_298}) and 353.15 K (pKw={PKW_353}, [OH-]=10**(pH-12.60)), P=1 atm.",
            f"353.15 K reuses eps={EPS_298} PCM electronic energies/geometries (real liquid water eps~{EPS_353_REF} at 353.15 K); k_diff(T)=7e9*(T/298.15) ignores ~2.5x viscosity drop (conservative floor).",
            "RRHO reported as primary with Grimme quasi-RRHO side-by-side.",
            "When |nu*| > 1800 cm^-1 OR kappa_eckart > 1000, conservative Wigner tunneling is primary with Eckart disclosed.",
            "All TS seeds initialized from Sprint #1 converged HF/3-21G N_imag=1 geometries; Sprint #1 SME-1 geometries used ONLY as initial monomer coordinates (re-optimized at matching grid/leb/basis).",
            "Exploratory pH 7/10 Cannizzaro speciation uses literature pKa(CH2(OH)2)~13.3 (explicitly tagged NOT PySCF); elementary bimolecular k_Cann is 100% pure PySCF at def2-TZVPD//def2-SVPD.",
        ],
        "summary": {
            "monomers_verified_n_imag_0": n_mon_ver,
            "monomers_total": n_mon_tot,
            "ts_attempted": attempted,
            "ts_partial_prfo_checkpointed": partial_prfo_checkpoints,
            "ts_skipped_for_budget": skipped_for_budget,
            "ts_verified_n_imag_1": verified_ts,
            "ts_irc_verified": verified_irc,
            "max_thermo_crosscheck_err_kcal_mol": round(max_tx_err, 5),
            "total_scf_calls": _SCF_COUNT,
            "elapsed_wall_s": round(time.time() - t_start, 2),
        },
        "monomers_by_basis_tier": mon_summary,
        "transition_states": results,
        "selectivity_and_tar_analysis": analysis,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _log(
        f"Wrote {OUTPUT_JSON.relative_to(REPO_ROOT)} "
        f"({len(verified_ts)} TS verified, {len(verified_irc)} IRC verified, "
        f"max_tx_err={max_tx_err:.5f} kcal/mol, elapsed={time.time()-t_start:.1f}s)"
    )


def main() -> None:
    global _S2_RUN_START, _S2_DEADLINE_S
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--targets",
        nargs="*",
        default=[
            "TS_R11_strecker_uncat",
            "TS_R08_taut",
            "TS_R08_w1",
            "TS_Cannizzaro_OH",
            "TS_R11_strecker_w1",
        ],
    )
    parser.add_argument("--soft-budget-min", type=float, default=10.5)
    args = parser.parse_args()

    t_start = time.time()
    _S2_RUN_START = t_start
    _S2_DEADLINE_S = float(args.soft_budget_min) * 60.0
    deadline_epoch = t_start + _S2_DEADLINE_S

    ts_specs = build_ts_specs()
    targets = [t for t in args.targets if t in ts_specs]
    _log(
        f"=== Rung 4 Sprint 2 [SME-3] Start | targets={targets} | budget={args.soft_budget_min:.1f} min | "
        f"grid={OPT_GRID_LEVEL}/{SP_GRID_LEVEL} leb={LEBEDEV_ORDER} aux={DF_AUXBASIS} ==="
    )

    monomer_caches: Dict[str, Dict[str, Dict[str, Any]]] = {"svp_tzvp": {}, "svpd_tzvpd": {}}
    # Preload any already-cached s2 monomers (disk instant)
    for tier in ("svp_tzvp", "svpd_tzvpd"):
        for m in MONOMER_DEFS:
            safe = m.replace("=", "_").replace("(", "").replace(")", "").replace("-", "m")
            p = CKPT_DIR / f"s2_mon_{safe}_{tier}.pkl"
            if p.exists():
                with open(p, "rb") as fm:
                    monomer_caches[tier][m] = pickle.load(fm)

    results: Dict[str, Any] = {}
    attempted: List[str] = []
    skipped: List[str] = []
    partials: List[str] = []

    for t_name in targets:
        has_ckpt = (CKPT_DIR / f"s2_ts_{t_name}.json").exists() and (CKPT_DIR / f"s2_ts_{t_name}.pkl").exists()
        if not has_ckpt and time.time() >= deadline_epoch and results:
            _log(f"[{t_name}] SKIPPED (elapsed {(time.time() - t_start)/60.0:.1f} min >= soft budget {args.soft_budget_min:.1f} min)")
            skipped.append(t_name)
            continue
        attempted.append(t_name)
        rec = run_single_ts(t_name, ts_specs[t_name], monomer_caches, deadline_epoch=None if has_ckpt else deadline_epoch)
        if rec is None:
            partials.append(t_name)
            _log(f"[{t_name}] paused cleanly at soft deadline with P-RFO step checkpoint saved.")
        else:
            results[t_name] = rec
        _write_output(results, monomer_caches, t_start, attempted, skipped, partials)

    _write_output(results, monomer_caches, t_start, attempted, skipped, partials)
    _log("=== Rung 4 Sprint 2 [SME-3] Finished ===")


if __name__ == "__main__":
    main()
