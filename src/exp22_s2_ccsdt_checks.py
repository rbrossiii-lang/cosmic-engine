#!/usr/bin/env python3
"""
Exp22 Sprint #2 — [SME-1D] Independent CCSD(T) Wavefunction Cross-Checks.

Zero empirical force fields, zero biology lookup tables, zero hardcoded machine paths,
strictly single-threaded (OMP/OPENBLAS/MKL=1, lib.num_threads(1)), symmetry=False,
frozen 1s core on C/N/O (H all correlated).

Saves incremental JSON after EVERY single calculation to:
  results/rung4_self_copying_loop/exp22_s2_ccsdt_checks.json

Tasks:
  1. Second independent CCSD(T)/cc-pVDZ TS cross-check: TS_R08_w1 (9 atoms, q=0, spin=0)
     + IRC endpoints RC_R08_w1 (HCN.(H2O)2) and PC_R08_w1 (HN=CHOH.H2O), evaluated vs
     separated HCN + 2 H2O and vs IRC-matched RC/PC complexes, with PCM solvation shift
     and composite CCSD(T)/cc-pVDZ + PCM shift.
  2. Additional CCSD(T)/cc-pVDZ + DF-B3LYP/def2-TZVP valley cross-checks on
     HCONH2, CH2(OH)2, and HOCH2CN (plus fresh monomer parity checks for H2O, HCN,
     CH2O, HCOOH, HN_CHOH, CH3OH on identical Sprint 4 coordinates) -> 5 independent
     balanced valley reactions.
  3. Diffuse-basis CCSD(T)/def2-SVPD (and optional aug-cc-pVDZ if wall-clock < budget)
     single-point cross-check on zwitterionic TS_R11_strecker_uncat (7 atoms, 13.05 D
     in PCM) and its separated partners CH2O + HCN to test basis-set convergence of
     the -7.52 kcal/mol gap and T1 = 0.0246 diagnostic.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from ase.data import atomic_masses, atomic_numbers
from pyscf import cc, dft, gto, lib, mp, scf

lib.num_threads(1)
MAX_MEM_MB = int(os.environ.get("PYSCF_MAX_MEMORY", "5000"))

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quantum_core import (  # noqa: E402
    DEFAULT_XC,
    DF_AUXBASIS,
    build_df_solvent_mf,
    com_dipole_debye,
    verify_reaction_spin_balance,
)

HA_TO_KCAL_MOL = 627.5094740631

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
S2_CCSDT_JSON = RESULTS_DIR / "sprint2_ccsdt_and_metal.json"
S3_STRECKER_JSON = RESULTS_DIR / "sprint3_ts_strecker_r08taut.json"
S4_VALLEYS_JSON = RESULTS_DIR / "sprint4_formose_valleys.json"
S4_VALLEYS_C_JSON = RESULTS_DIR / "sprint4_formose_valleys_c.json"
S4_R08_JSON = RESULTS_DIR / "sprint4_ts_r08w1_and_f1.json"
S4_STRECKER_JSON = RESULTS_DIR / "sprint4_ts_strecker_and_taut.json"
OUTPUT_JSON = RESULTS_DIR / "exp22_s2_ccsdt_checks.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _frozen_core_count(symbols: Sequence[str]) -> int:
    """Count frozen 1s core orbitals for C/N/O (H all correlated)."""
    n_frz = 0
    for s in symbols:
        z = int(atomic_numbers[str(s)])
        if z >= 11:
            n_frz += 5
        elif z >= 3:
            n_frz += 1
    return n_frz


def _com_center(symbols: Sequence[str], coords: np.ndarray) -> np.ndarray:
    masses = np.asarray([atomic_masses[atomic_numbers[str(s)]] for s in symbols], dtype=float)
    arr = np.asarray(coords, dtype=float)
    return arr - np.average(arr, axis=0, weights=masses)


def _element_counts(symbols: Sequence[str]) -> Dict[str, int]:
    c = Counter(str(s) for s in symbols)
    return {k: int(c[k]) for k in sorted(c)}


def _kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    ac = aa - aa.mean(axis=0)
    bc = bb - bb.mean(axis=0)
    h = ac.T @ bc
    u, _, vt = np.linalg.svd(h)
    d = float(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return float(np.sqrt(np.mean(np.sum((ac @ r - bc) ** 2, axis=1))))


def _make_mol(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: Any,
    charge: int = 0,
    spin: int = 0,
) -> gto.Mole:
    mol = gto.Mole()
    mol.atom = [(str(s), tuple(float(v) for v in c)) for s, c in zip(symbols, coords_ang)]
    mol.unit = "Angstrom"
    mol.basis = basis
    mol.charge = int(charge)
    mol.spin = int(spin)
    mol.symmetry = False
    mol.max_memory = MAX_MEM_MB
    mol.verbose = 0
    mol.build()
    return mol


def _save_state(state: Dict[str, Any]) -> None:
    state["updated_utc"] = _utc_now()
    tmp = OUTPUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUTPUT_JSON)


def _load_or_init_state(resume: bool = True) -> Dict[str, Any]:
    if resume and OUTPUT_JSON.exists():
        data = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded existing {OUTPUT_JSON.name} with {len(data.get('species_results', {}))} species.", flush=True)
        return data
    return {
        "schema_version": "exp22_s2_ccsdt_checks_v1",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 2,
        "expert_id": "quantum_chemist_sme1d",
        "created_utc": _utc_now(),
        "updated_utc": _utc_now(),
        "protocol": {
            "symmetry": False,
            "pyscf_threads": 1,
            "max_memory_mb": MAX_MEM_MB,
            "core_freezing": "1s frozen for C/N/O (H all correlated)",
            "T1_formula": "Lee & Taylor (1989): ||t1||_F / sqrt(N_corr_elec); preferred <= 0.025 (strict single-ref <= 0.020)",
            "dft_gas_method": f"DF-{DEFAULT_XC}/def2-TZVP (auxbasis={DF_AUXBASIS}, grid_level=3, conv_tol=1e-10, symmetry=False)",
            "dipole_origin": "center_of_mass (quantum_core.com_dipole_debye)",
            "zero_lookup_tables": True,
        },
        "species_results": {},
        "diffuse_basis_results": {},
        "monomer_parity_vs_sprint2": {},
        "ts_checks": {},
        "valley_reactions": [],
        "derived_reactions": [],
        "mae_summary": {},
        "total_wall_s": 0.0,
    }


def _run_wavefunction_block(
    label: str,
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int = 0,
    spin: int = 0,
    conv_tol_cc: float = 1e-8,
    conv_tol_normt: float = 1e-6,
    max_cycle_cc: int = 100,
) -> Dict[str, Any]:
    """Run gas-phase RHF -> MP2(fc) -> CCSD(T)(fc) at a given basis."""
    coords = _com_center(symbols, coords_ang)
    n_frz = _frozen_core_count(symbols)
    out: Dict[str, Any] = {
        "basis": basis,
        "n_frozen_core_orb": n_frz,
        "energies_ha": {},
        "diagnostics": {},
        "wall_s": {},
    }

    t0 = time.time()
    mol = _make_mol(symbols, coords, basis, charge=charge, spin=spin)
    mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    mf.conv_tol = 1e-10
    mf.max_cycle = 160
    mf.max_memory = MAX_MEM_MB
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        mf.level_shift = 0.2
        mf.damp = 0.25
        mf.max_cycle = 240
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"RHF/{basis} failed to converge for {label}")
    dip_rhf, dip_vec_rhf = com_dipole_debye(mf, symbols, coords)
    out["energies_ha"]["RHF"] = float(mf.e_tot)
    out["diagnostics"]["nao"] = int(mol.nao_nr())
    out["diagnostics"]["n_elec"] = int(mol.nelectron)
    out["diagnostics"]["dipole_RHF_com_debye"] = round(dip_rhf, 4)
    out["diagnostics"]["dipole_RHF_com_vec_debye"] = dip_vec_rhf
    out["wall_s"]["RHF"] = round(time.time() - t0, 2)
    print(f"    [RHF/{basis}] {label}: E={mf.e_tot:.8f} Ha, nao={mol.nao_nr()}, mu={dip_rhf:.3f} D ({out['wall_s']['RHF']:.2f}s)", flush=True)

    t0 = time.time()
    my_mp = mp.MP2(mf, frozen=n_frz)
    my_mp.max_memory = MAX_MEM_MB
    my_mp.verbose = 0
    e_mp2_corr, _ = my_mp.kernel()
    out["energies_ha"]["MP2"] = float(my_mp.e_tot)
    out["diagnostics"]["MP2_corr_ha"] = float(e_mp2_corr)
    out["wall_s"]["MP2"] = round(time.time() - t0, 2)
    print(f"    [MP2/{basis}] {label}: E={my_mp.e_tot:.8f} Ha ({out['wall_s']['MP2']:.2f}s)", flush=True)

    t0 = time.time()
    my_cc = cc.CCSD(mf, frozen=n_frz)
    my_cc.conv_tol = conv_tol_cc
    my_cc.conv_tol_normt = conv_tol_normt
    my_cc.max_cycle = max_cycle_cc
    my_cc.max_memory = MAX_MEM_MB
    my_cc.verbose = 0
    e_ccsd_corr, t1, _ = my_cc.kernel()
    if not my_cc.converged:
        raise RuntimeError(f"CCSD/{basis} failed to converge for {label}")
    e_t = float(my_cc.ccsd_t())
    n_occ_corr = int(t1.shape[0])
    n_corr_elec = 2 * n_occ_corr if spin == 0 else int(mol.nelectron - 2 * n_frz)
    t1_manual = float(np.linalg.norm(t1)) / math.sqrt(max(n_corr_elec, 1))
    t1_pyscf = float(my_cc.get_t1_diagnostic()) if hasattr(my_cc, "get_t1_diagnostic") else None
    d1_pyscf = float(my_cc.get_d1_diagnostic()) if hasattr(my_cc, "get_d1_diagnostic") else None
    max_abs_t1 = float(np.max(np.abs(t1)))
    if t1_pyscf is not None and abs(t1_manual - t1_pyscf) > 1e-6:
        raise RuntimeError(f"T1 mismatch for {label}/{basis}: manual={t1_manual:.8f} vs pyscf={t1_pyscf:.8f}")
    out["energies_ha"]["CCSD"] = float(my_cc.e_tot)
    out["energies_ha"]["CCSD(T)"] = float(my_cc.e_tot + e_t)
    out["diagnostics"]["CCSD_corr_ha"] = float(e_ccsd_corr)
    out["diagnostics"]["CCSD_T_triples_ha"] = e_t
    out["diagnostics"]["n_occ_corr"] = n_occ_corr
    out["diagnostics"]["n_vir"] = int(t1.shape[1])
    out["diagnostics"]["n_corr_elec"] = n_corr_elec
    out["diagnostics"]["T1"] = round(t1_manual, 6)
    out["diagnostics"]["T1_pyscf"] = round(t1_pyscf, 6) if t1_pyscf is not None else None
    out["diagnostics"]["D1_pyscf"] = round(d1_pyscf, 6) if d1_pyscf is not None else None
    out["diagnostics"]["max_abs_t1"] = round(max_abs_t1, 6)
    out["diagnostics"]["T1_le_0p020"] = bool(t1_manual <= 0.020)
    out["diagnostics"]["T1_le_0p025"] = bool(t1_manual <= 0.025)
    out["wall_s"]["CCSD(T)"] = round(time.time() - t0, 2)
    print(
        f"    [CCSD(T)/{basis}] {label}: E={my_cc.e_tot + e_t:.8f} Ha, "
        f"T1={t1_manual:.6f}, max|t1|={max_abs_t1:.6f}, D1={d1_pyscf if d1_pyscf is None else round(d1_pyscf, 6)} "
        f"({out['wall_s']['CCSD(T)']:.2f}s)",
        flush=True,
    )
    return out


def _run_gas_dft_sp(
    label: str,
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int = 0,
    spin: int = 0,
    use_df: bool = True,
    grid_level: int = 3,
) -> Dict[str, Any]:
    coords = _com_center(symbols, coords_ang)
    t0 = time.time()
    if use_df:
        mf = build_df_solvent_mf(
            symbols,
            coords,
            xc=DEFAULT_XC,
            basis=basis,
            charge=charge,
            spin=spin,
            solvent_model=None,
            conv_tol=1e-10,
            grid_level=grid_level,
            auxbasis=DF_AUXBASIS,
        )
        method_tag = f"DF-B3LYP/{basis}"
    else:
        mol = _make_mol(symbols, coords, basis, charge=charge, spin=spin)
        mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
        mf.xc = DEFAULT_XC
        mf.grids.level = grid_level
        mf.conv_tol = 1e-10
        mf.max_cycle = 160
        mf.max_memory = MAX_MEM_MB
        mf.verbose = 0
        mf.kernel()
        method_tag = f"B3LYP_exactJK/{basis}"
    if not mf.converged:
        raise RuntimeError(f"{method_tag} failed to converge for {label}")
    dip, dip_vec = com_dipole_debye(mf, symbols, coords)
    dt = round(time.time() - t0, 2)
    print(f"    [{method_tag}] {label}: E={mf.e_tot:.8f} Ha, mu={dip:.3f} D ({dt:.2f}s)", flush=True)
    return {
        "energy_ha": float(mf.e_tot),
        "dipole_com_debye": round(dip, 4),
        "dipole_com_vec_debye": dip_vec,
        "wall_s": dt,
        "use_df": bool(use_df),
        "grid_level": int(grid_level),
    }


def _load_sources() -> Dict[str, Dict[str, Any]]:
    """Load exact coordinates and verified PCM energies from Sprint 4 JSON files."""
    s4v = json.loads(S4_VALLEYS_JSON.read_text(encoding="utf-8"))["valleys"]
    s4c = json.loads(S4_VALLEYS_C_JSON.read_text(encoding="utf-8"))["species"]
    r08 = json.loads(S4_R08_JSON.read_text(encoding="utf-8"))
    s4t = json.loads(S4_STRECKER_JSON.read_text(encoding="utf-8"))

    species: Dict[str, Dict[str, Any]] = {}

    # Sprint 4 valleys (match Sprint 2 geometries to 14 digits in E_tzvp_ha)
    for k in ("H2O", "HCN", "CH2O", "HCOOH", "HN_CHOH", "CH3OH", "HCONH2", "CH2(OH)2"):
        e = s4v[k]
        species[k] = {
            "name": k,
            "source_file": "results/rung4_self_copying_loop/sprint4_formose_valleys.json",
            "role": "valley",
            "geometry_n_imag": int(e["n_imag"]),
            "symbols": list(e["symbols"]),
            "coords_ang": e["coords_ang"],
            "charge": int(e["charge"]),
            "spin": int(e["spin"]),
            "pcm_tzvp_eps78p4_ha": float(e["E_tzvp_ha"]),
            "pcm_tzvpd_eps78p4_ha": float(e["E_tzvpd_ha"]) if e.get("E_tzvpd_ha") is not None else None,
            "pcm_dipole_tzvp_debye": float(e["dipole_tzvp_debye"]) if e.get("dipole_tzvp_debye") is not None else None,
        }

    # HOCH2CN from Shard C (only shard containing HOCH2CN)
    hc = s4c["HOCH2CN"]
    species["HOCH2CN"] = {
        "name": "HOCH2CN",
        "source_file": "results/rung4_self_copying_loop/sprint4_formose_valleys_c.json",
        "role": "valley",
        "geometry_n_imag": int(hc["n_imag"]),
        "symbols": list(hc["symbols"]),
        "coords_ang": hc["coords_ang"],
        "charge": int(hc["charge"]),
        "spin": int(hc["spin"]),
        "pcm_tzvp_eps78p4_ha": float(hc["energy_ha_sp_eps784"]),
        "pcm_tzvpd_eps78p4_ha": None,
        "pcm_dipole_tzvp_debye": float(hc["dipole_debye_sp_eps784"]),
    }

    # TS_R08_w1 + IRC endpoints RC_R08_w1 & PC_R08_w1
    r08_ts = r08["TS_R08_w1"]
    for key_out, blk, role in [
        ("TS_R08_w1", "ts", "hilltop"),
        ("RC_R08_w1", "reactant", "valley_complex"),
        ("PC_R08_w1", "product", "valley_complex"),
    ]:
        st = r08_ts[blk]
        sp = r08_ts["sp_tzvp_eps78p4"][blk]
        species[key_out] = {
            "name": key_out,
            "source_file": f"results/rung4_self_copying_loop/sprint4_ts_r08w1_and_f1.json (TS_R08_w1.{blk})",
            "role": role,
            "geometry_n_imag": int(st["n_imag"]),
            "imag_freq_cm1": float(st["imag_freq_cm1"]) if int(st["n_imag"]) > 0 else None,
            "symbols": list(st["symbols"]),
            "coords_ang": st["coords_ang"],
            "charge": int(st["charge"]),
            "spin": int(st["spin"]),
            "pcm_tzvp_eps78p4_ha": float(sp["energy_ha"]),
            "pcm_tzvpd_eps78p4_ha": None,
            "pcm_dipole_tzvp_debye": float(sp["dipole_com_debye"]),
        }

    # TS_R11_strecker_uncat
    t11 = s4t["transition_states"]["TS_R11_strecker_uncat"]
    st11 = t11["ts"]
    species["TS_R11_strecker_uncat"] = {
        "name": "TS_R11_strecker_uncat",
        "source_file": "results/rung4_self_copying_loop/sprint4_ts_strecker_and_taut.json (TS_R11_strecker_uncat.ts)",
        "role": "hilltop",
        "geometry_n_imag": int(st11["n_imag"]),
        "imag_freq_cm1": float(st11["imag_freq_cm1"]),
        "symbols": list(st11["symbols"]),
        "coords_ang": st11["coords_ang"],
        "charge": int(st11["charge"]),
        "spin": int(st11["spin"]),
        "pcm_tzvp_eps78p4_ha": float(t11["sp_single_points"]["tzvp_eps78p4"]["energy_ha"]),
        "pcm_tzvpd_eps78p4_ha": float(t11["sp_single_points"]["tzvpd_eps78p4"]["energy_ha"]),
        "pcm_dipole_tzvp_debye": float(t11["sp_single_points"]["tzvp_eps78p4"]["dipole_com_debye"]),
        "pcm_dipole_tzvpd_debye": float(t11["sp_single_points"]["tzvpd_eps78p4"]["dipole_com_debye"]),
    }

    return species


def _run_species_cc_pVDZ(
    state: Dict[str, Any],
    sp: Dict[str, Any],
    run_exact_jk_tzvp: bool = False,
) -> None:
    name = sp["name"]
    existing = state["species_results"].get(name)
    if existing and "CCSD(T)_cc-pVDZ" in existing.get("energies_ha", {}) and "DF-B3LYP_def2-TZVP" in existing.get("energies_ha", {}):
        print(f"[SKIP] {name} already completed in {OUTPUT_JSON.name}.", flush=True)
        return

    print(f"\n=== [{name}] ({len(sp['symbols'])} atoms, q={sp['charge']}, spin={sp['spin']}, role={sp['role']}) ===", flush=True)
    t_sp = time.time()
    syms = sp["symbols"]
    coords = np.asarray(sp["coords_ang"], dtype=float)
    q, spin = sp["charge"], sp["spin"]

    wf = _run_wavefunction_block(name, syms, coords, "cc-pVDZ", charge=q, spin=spin)
    b3_dz = _run_gas_dft_sp(name, syms, coords, "cc-pVDZ", charge=q, spin=spin, use_df=False, grid_level=3)
    b3_tz_df = _run_gas_dft_sp(name, syms, coords, "def2-TZVP", charge=q, spin=spin, use_df=True, grid_level=3)

    energies = {
        "RHF_cc-pVDZ": wf["energies_ha"]["RHF"],
        "MP2_cc-pVDZ": wf["energies_ha"]["MP2"],
        "CCSD_cc-pVDZ": wf["energies_ha"]["CCSD"],
        "CCSD(T)_cc-pVDZ": wf["energies_ha"]["CCSD(T)"],
        "B3LYP_cc-pVDZ": b3_dz["energy_ha"],
        "DF-B3LYP_def2-TZVP": b3_tz_df["energy_ha"],
    }
    wall_s = {
        "RHF_cc-pVDZ": wf["wall_s"]["RHF"],
        "MP2_cc-pVDZ": wf["wall_s"]["MP2"],
        "CCSD(T)_cc-pVDZ": wf["wall_s"]["CCSD(T)"],
        "B3LYP_cc-pVDZ": b3_dz["wall_s"],
        "DF-B3LYP_def2-TZVP": b3_tz_df["wall_s"],
    }
    dipoles = {
        "RHF_cc-pVDZ": wf["diagnostics"]["dipole_RHF_com_debye"],
        "B3LYP_cc-pVDZ": b3_dz["dipole_com_debye"],
        "DF-B3LYP_def2-TZVP": b3_tz_df["dipole_com_debye"],
        "PCM_DF-B3LYP_def2-TZVP": sp.get("pcm_dipole_tzvp_debye"),
    }

    if run_exact_jk_tzvp:
        b3_tz_ex = _run_gas_dft_sp(name, syms, coords, "def2-TZVP", charge=q, spin=spin, use_df=False, grid_level=3)
        energies["B3LYP_exactJK_def2-TZVP"] = b3_tz_ex["energy_ha"]
        wall_s["B3LYP_exactJK_def2-TZVP"] = b3_tz_ex["wall_s"]
        dipoles["B3LYP_exactJK_def2-TZVP"] = b3_tz_ex["dipole_com_debye"]

    state["species_results"][name] = {
        "name": name,
        "source_file": sp["source_file"],
        "role": sp["role"],
        "geometry_n_imag": sp["geometry_n_imag"],
        "imag_freq_cm1": sp.get("imag_freq_cm1"),
        "symbols": syms,
        "formula_counts": _element_counts(syms),
        "n_atoms": len(syms),
        "charge": q,
        "spin": spin,
        "n_frozen_core_orb": wf["n_frozen_core_orb"],
        "symmetry_flag": False,
        "energies_ha": energies,
        "pcm_reference_ha": {
            "DF-B3LYP_def2-TZVP_eps78p4": sp["pcm_tzvp_eps78p4_ha"],
            "DF-B3LYP_def2-TZVPD_eps78p4": sp.get("pcm_tzvpd_eps78p4_ha"),
        },
        "dipoles_com_debye": dipoles,
        "diagnostics_cc_pVDZ": wf["diagnostics"],
        "df_minus_exactJK_TZVP_kcal_mol": (
            round((energies["DF-B3LYP_def2-TZVP"] - energies["B3LYP_exactJK_def2-TZVP"]) * HA_TO_KCAL_MOL, 5)
            if "B3LYP_exactJK_def2-TZVP" in energies
            else None
        ),
        "wall_s": wall_s,
        "total_wall_s": round(time.time() - t_sp, 2),
    }
    _save_state(state)


def _run_diffuse_block(
    state: Dict[str, Any],
    species_map: Dict[str, Dict[str, Any]],
    basis: str,
    names: Sequence[str] = ("CH2O", "HCN", "TS_R11_strecker_uncat"),
) -> None:
    """Run diffuse-basis CCSD(T) + gas DF-B3LYP SPs for TS_R11_strecker_uncat and partners."""
    blk = state["diffuse_basis_results"].setdefault(basis, {"basis": basis, "species": {}, "ts_barrier": {}})
    for name in names:
        sp = species_map[name]
        if name in blk["species"] and "CCSD(T)" in blk["species"][name].get("energies_ha", {}):
            print(f"[SKIP] {name}/{basis} already completed.", flush=True)
            continue
        print(f"\n=== [DIFFUSE {basis}] {name} ({len(sp['symbols'])} atoms) ===", flush=True)
        wf = _run_wavefunction_block(name, sp["symbols"], np.asarray(sp["coords_ang"], dtype=float), basis, charge=sp["charge"], spin=sp["spin"])
        b3_same = _run_gas_dft_sp(name, sp["symbols"], np.asarray(sp["coords_ang"], dtype=float), basis, charge=sp["charge"], spin=sp["spin"], use_df=True, grid_level=3)
        # Also evaluate gas DF-B3LYP/def2-TZVPD once (shared across diffuse checks)
        tzvpd_key = "DF-B3LYP_def2-TZVPD"
        sr = state["species_results"].get(name)
        if sr is not None and tzvpd_key in sr.get("energies_ha", {}):
            e_tzvpd = sr["energies_ha"][tzvpd_key]
            dip_tzvpd = sr["dipoles_com_debye"].get(tzvpd_key)
        else:
            b3_tzvpd = _run_gas_dft_sp(name, sp["symbols"], np.asarray(sp["coords_ang"], dtype=float), "def2-TZVPD", charge=sp["charge"], spin=sp["spin"], use_df=True, grid_level=3)
            e_tzvpd = b3_tzvpd["energy_ha"]
            dip_tzvpd = b3_tzvpd["dipole_com_debye"]
            if sr is not None:
                sr["energies_ha"][tzvpd_key] = e_tzvpd
                sr["dipoles_com_debye"][tzvpd_key] = dip_tzvpd
                sr["wall_s"][tzvpd_key] = b3_tzvpd["wall_s"]

        energies = dict(wf["energies_ha"])
        energies[f"DF-B3LYP_{basis}"] = b3_same["energy_ha"]
        energies[tzvpd_key] = e_tzvpd
        blk["species"][name] = {
            "name": name,
            "basis": basis,
            "energies_ha": energies,
            "pcm_tzvpd_eps78p4_ha": sp.get("pcm_tzvpd_eps78p4_ha"),
            "pcm_tzvp_eps78p4_ha": sp.get("pcm_tzvp_eps78p4_ha"),
            "diagnostics": wf["diagnostics"],
            "dipoles_com_debye": {
                f"RHF_{basis}": wf["diagnostics"]["dipole_RHF_com_debye"],
                f"DF-B3LYP_{basis}": b3_same["dipole_com_debye"],
                "DF-B3LYP_def2-TZVPD": dip_tzvpd,
                "PCM_DF-B3LYP_def2-TZVPD": sp.get("pcm_dipole_tzvpd_debye"),
            },
            "wall_s": {**wf["wall_s"], f"DF-B3LYP_{basis}": b3_same["wall_s"]},
        }
        _save_state(state)

    # Evaluate balanced barrier TS_R11 - (CH2O + HCN)
    ch2o = blk["species"]["CH2O"]
    hcn = blk["species"]["HCN"]
    ts = blk["species"]["TS_R11_strecker_uncat"]
    dE_gas: Dict[str, float] = {}
    for method in ("RHF", "MP2", "CCSD", "CCSD(T)", f"DF-B3LYP_{basis}", "DF-B3LYP_def2-TZVPD"):
        dE_gas[method] = round((ts["energies_ha"][method] - (ch2o["energies_ha"][method] + hcn["energies_ha"][method])) * HA_TO_KCAL_MOL, 4)
    # Also include gas DF-B3LYP/def2-TZVP from species_results
    sr_c = state["species_results"]["CH2O"]["energies_ha"]["DF-B3LYP_def2-TZVP"]
    sr_h = state["species_results"]["HCN"]["energies_ha"]["DF-B3LYP_def2-TZVP"]
    sr_t = state["species_results"]["TS_R11_strecker_uncat"]["energies_ha"]["DF-B3LYP_def2-TZVP"]
    dE_gas["DF-B3LYP_def2-TZVP"] = round((sr_t - (sr_c + sr_h)) * HA_TO_KCAL_MOL, 4)

    pcm_tzvp = (
        species_map["TS_R11_strecker_uncat"]["pcm_tzvp_eps78p4_ha"]
        - (species_map["CH2O"]["pcm_tzvp_eps78p4_ha"] + species_map["HCN"]["pcm_tzvp_eps78p4_ha"])
    ) * HA_TO_KCAL_MOL
    pcm_tzvpd = (
        species_map["TS_R11_strecker_uncat"]["pcm_tzvpd_eps78p4_ha"]
        - (species_map["CH2O"]["pcm_tzvpd_eps78p4_ha"] + species_map["HCN"]["pcm_tzvpd_eps78p4_ha"])
    ) * HA_TO_KCAL_MOL
    pcm_shift_tzvp = pcm_tzvp - dE_gas["DF-B3LYP_def2-TZVP"]
    pcm_shift_tzvpd = pcm_tzvpd - dE_gas["DF-B3LYP_def2-TZVPD"]

    blk["ts_barrier"] = {
        "equation": "CH2O + HCN -> TS_R11_strecker_uncat",
        "dE_gas_kcal_mol": dE_gas,
        "residuals_kcal_mol": {
            f"DF-B3LYP_{basis}_minus_CCSD(T)_{basis}": round(dE_gas[f"DF-B3LYP_{basis}"] - dE_gas["CCSD(T)"], 4),
            f"DF-B3LYP_def2-TZVP_minus_CCSD(T)_{basis}": round(dE_gas["DF-B3LYP_def2-TZVP"] - dE_gas["CCSD(T)"], 4),
            f"DF-B3LYP_def2-TZVPD_minus_CCSD(T)_{basis}": round(dE_gas["DF-B3LYP_def2-TZVPD"] - dE_gas["CCSD(T)"], 4),
            f"MP2_{basis}_minus_CCSD(T)_{basis}": round(dE_gas["MP2"] - dE_gas["CCSD(T)"], 4),
            f"CCSD_{basis}_minus_CCSD(T)_{basis}": round(dE_gas["CCSD"] - dE_gas["CCSD(T)"], 4),
        },
        "dE_PCM_DF-B3LYP_def2-TZVP_kcal_mol": round(pcm_tzvp, 4),
        "dE_PCM_DF-B3LYP_def2-TZVPD_kcal_mol": round(pcm_tzvpd, 4),
        "pcm_solvation_shift_TZVP_kcal_mol": round(pcm_shift_tzvp, 4),
        "pcm_solvation_shift_TZVPD_kcal_mol": round(pcm_shift_tzvpd, 4),
        "composite_CCSD(T)_plus_PCM_shift_TZVP_kcal_mol": round(dE_gas["CCSD(T)"] + pcm_shift_tzvp, 4),
        "composite_CCSD(T)_plus_PCM_shift_TZVPD_kcal_mol": round(dE_gas["CCSD(T)"] + pcm_shift_tzvpd, 4),
        "T1_TS": ts["diagnostics"]["T1"],
        "max_abs_t1_TS": ts["diagnostics"]["max_abs_t1"],
        "D1_TS": ts["diagnostics"]["D1_pyscf"],
        "max_T1_reaction": max(ch2o["diagnostics"]["T1"], hcn["diagnostics"]["T1"], ts["diagnostics"]["T1"]),
        "TS_T1_le_0p020": ts["diagnostics"]["T1_le_0p020"],
        "TS_T1_le_0p025": ts["diagnostics"]["T1_le_0p025"],
        "gas_vs_pcm_dipole_TS_debye": {
            f"RHF_{basis}": ts["dipoles_com_debye"][f"RHF_{basis}"],
            f"DF-B3LYP_{basis}": ts["dipoles_com_debye"][f"DF-B3LYP_{basis}"],
            "DF-B3LYP_def2-TZVPD": ts["dipoles_com_debye"]["DF-B3LYP_def2-TZVPD"],
            "PCM_DF-B3LYP_def2-TZVPD": ts["dipoles_com_debye"]["PCM_DF-B3LYP_def2-TZVPD"],
        },
    }
    _save_state(state)


def _check_stoich_and_spin(
    sr: Dict[str, Dict[str, Any]], stoich: Dict[str, int], ts_species: Optional[str] = None
) -> Dict[str, Any]:
    elem_bal: Counter[str] = Counter()
    q_bal = 0
    r_spins: List[int] = []
    p_spins: List[int] = []
    for name, coeff in stoich.items():
        sp = sr[name]
        for el, cnt in sp["formula_counts"].items():
            elem_bal[el] += coeff * cnt
        q_bal += coeff * int(sp["charge"])
        if coeff < 0:
            r_spins.extend([int(sp["spin"])] * abs(coeff))
        elif coeff > 0:
            p_spins.extend([int(sp["spin"])] * coeff)
    nonzero_el = {k: v for k, v in elem_bal.items() if v != 0}
    ts_spin = int(sr[ts_species]["spin"]) if ts_species else 0
    spin_check = verify_reaction_spin_balance(r_spins, ts_spin, p_spins)
    if nonzero_el or q_bal != 0 or not spin_check["spin_ok"]:
        raise RuntimeError(f"Unbalanced reaction {stoich}: elem={nonzero_el}, q={q_bal}, spin={spin_check}")
    return {"balanced": True, "element_residual": nonzero_el, "charge_residual": q_bal, "spin_check": spin_check}


def _eval_reaction(
    sr: Dict[str, Dict[str, Any]],
    rxn_id: str,
    label: str,
    stoich: Dict[str, int],
    kind: str = "valley",
    ts_species: Optional[str] = None,
) -> Dict[str, Any]:
    bal = _check_stoich_and_spin(sr, stoich, ts_species=ts_species)
    methods = ("RHF_cc-pVDZ", "MP2_cc-pVDZ", "CCSD_cc-pVDZ", "CCSD(T)_cc-pVDZ", "B3LYP_cc-pVDZ", "DF-B3LYP_def2-TZVP")
    dE_gas: Dict[str, float] = {}
    for m in methods:
        dE_gas[m] = round(sum(c * sr[k]["energies_ha"][m] for k, c in stoich.items()) * HA_TO_KCAL_MOL, 4)
    if all("B3LYP_exactJK_def2-TZVP" in sr[k]["energies_ha"] for k in stoich):
        dE_gas["B3LYP_exactJK_def2-TZVP"] = round(
            sum(c * sr[k]["energies_ha"]["B3LYP_exactJK_def2-TZVP"] for k, c in stoich.items()) * HA_TO_KCAL_MOL, 4
        )
    dE_pcm = round(
        sum(c * sr[k]["pcm_reference_ha"]["DF-B3LYP_def2-TZVP_eps78p4"] for k, c in stoich.items()) * HA_TO_KCAL_MOL, 4
    )
    pcm_shift = round(dE_pcm - dE_gas["DF-B3LYP_def2-TZVP"], 4)
    ref_cc = dE_gas["CCSD(T)_cc-pVDZ"]
    residuals = {
        "DF-B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ": round(dE_gas["DF-B3LYP_def2-TZVP"] - ref_cc, 4),
        "B3LYP_cc-pVDZ_minus_CCSD(T)_cc-pVDZ": round(dE_gas["B3LYP_cc-pVDZ"] - ref_cc, 4),
        "MP2_cc-pVDZ_minus_CCSD(T)_cc-pVDZ": round(dE_gas["MP2_cc-pVDZ"] - ref_cc, 4),
        "CCSD_cc-pVDZ_minus_CCSD(T)_cc-pVDZ": round(dE_gas["CCSD_cc-pVDZ"] - ref_cc, 4),
        "RHF_cc-pVDZ_minus_CCSD(T)_cc-pVDZ": round(dE_gas["RHF_cc-pVDZ"] - ref_cc, 4),
    }
    if "B3LYP_exactJK_def2-TZVP" in dE_gas:
        residuals["B3LYP_exactJK_def2-TZVP_minus_CCSD(T)_cc-pVDZ"] = round(dE_gas["B3LYP_exactJK_def2-TZVP"] - ref_cc, 4)
        residuals["DF_minus_exactJK_TZVP"] = round(dE_gas["DF-B3LYP_def2-TZVP"] - dE_gas["B3LYP_exactJK_def2-TZVP"], 4)

    t1_map = {k: sr[k]["diagnostics_cc_pVDZ"]["T1"] for k in stoich}
    max_t1_map = {k: sr[k]["diagnostics_cc_pVDZ"]["max_abs_t1"] for k in stoich}
    max_t1 = max(t1_map.values())
    return {
        "id": rxn_id,
        "kind": kind,
        "label": label,
        "stoich": stoich,
        "balance": bal,
        "dE_gas_kcal_mol": dE_gas,
        "dE_PCM_DF-B3LYP_def2-TZVP_eps78p4_kcal_mol": dE_pcm,
        "pcm_solvation_shift_kcal_mol": pcm_shift,
        "composite_CCSD(T)_cc-pVDZ_plus_PCM_shift_kcal_mol": round(ref_cc + pcm_shift, 4),
        "residuals_kcal_mol": residuals,
        "T1_by_species": t1_map,
        "max_abs_t1_by_species": max_t1_map,
        "max_T1_cc-pVDZ": max_t1,
        "all_T1_le_0p020": bool(max_t1 <= 0.020),
        "all_T1_le_0p025": bool(max_t1 <= 0.025),
    }


def _compute_summaries(state: Dict[str, Any]) -> None:
    sr = state["species_results"]

    # 1. Monomer parity vs sprint2_ccsdt_and_metal.json
    if S2_CCSDT_JSON.exists():
        s2 = json.loads(S2_CCSDT_JSON.read_text(encoding="utf-8"))["species_wavefunctions"]
        parity: Dict[str, Any] = {}
        for k in ("H2O", "HCN", "CH2O", "HCOOH", "HN_CHOH", "CH3OH"):
            if k in sr and k in s2:
                de_cc = (sr[k]["energies_ha"]["CCSD(T)_cc-pVDZ"] - s2[k]["energies_ha"]["CCSD(T)_cc-pVDZ"]) * HA_TO_KCAL_MOL
                de_b3_ex = None
                if "B3LYP_exactJK_def2-TZVP" in sr[k]["energies_ha"]:
                    de_b3_ex = round(
                        (sr[k]["energies_ha"]["B3LYP_exactJK_def2-TZVP"] - s2[k]["energies_ha"]["B3LYP_def2-TZVP"]) * HA_TO_KCAL_MOL,
                        5,
                    )
                de_b3_df_vs_s2 = round(
                    (sr[k]["energies_ha"]["DF-B3LYP_def2-TZVP"] - s2[k]["energies_ha"]["B3LYP_def2-TZVP"]) * HA_TO_KCAL_MOL,
                    5,
                )
                parity[k] = {
                    "fresh_minus_s2_CCSD(T)_cc-pVDZ_kcal_mol": round(de_cc, 5),
                    "fresh_exactJK_minus_s2_B3LYP_TZVP_kcal_mol": de_b3_ex,
                    "fresh_DF_minus_s2_exactJK_B3LYP_TZVP_kcal_mol": de_b3_df_vs_s2,
                    "T1_fresh": sr[k]["diagnostics_cc_pVDZ"]["T1"],
                    "T1_s2": s2[k]["diagnostics"]["T1_cc-pVDZ"],
                }
        state["monomer_parity_vs_sprint2"] = parity

    # 2. TS checks
    ts_checks: Dict[str, Any] = {}
    if all(k in sr for k in ("TS_R08_w1", "HCN", "H2O")):
        ts_checks["TS_R08_w1_sep"] = _eval_reaction(
            sr,
            "TS_R08_w1_sep",
            "HCN + 2 H2O -> TS_R08_w1",
            {"HCN": -1, "H2O": -2, "TS_R08_w1": 1},
            kind="ts_barrier_sep",
            ts_species="TS_R08_w1",
        )
        # Disclose tiny r08 matched-monomer PCM difference vs s4v
        r08 = json.loads(S4_R08_JSON.read_text(encoding="utf-8"))
        m_r08 = r08["monomers_matched"]
        e_sep_r08 = m_r08["HCN"]["sp_78p4"]["energy_ha"] + 2.0 * m_r08["H2O"]["sp_78p4"]["energy_ha"]
        dE_pcm_r08 = (r08["TS_R08_w1"]["sp_tzvp_eps78p4"]["ts"]["energy_ha"] - e_sep_r08) * HA_TO_KCAL_MOL
        ts_checks["TS_R08_w1_sep"]["r08_matched_monomer_dE_PCM_kcal_mol"] = round(dE_pcm_r08, 4)
        ts_checks["TS_R08_w1_sep"]["s4v_minus_r08_monomer_dE_PCM_kcal_mol"] = round(
            ts_checks["TS_R08_w1_sep"]["dE_PCM_DF-B3LYP_def2-TZVP_eps78p4_kcal_mol"] - dE_pcm_r08, 4
        )
    if all(k in sr for k in ("TS_R08_w1", "RC_R08_w1", "PC_R08_w1")):
        ts_checks["TS_R08_w1_irc_fwd"] = _eval_reaction(
            sr,
            "TS_R08_w1_irc_fwd",
            "RC_R08_w1 (HCN.(H2O)2) -> TS_R08_w1",
            {"RC_R08_w1": -1, "TS_R08_w1": 1},
            kind="ts_barrier_irc_fwd",
            ts_species="TS_R08_w1",
        )
        ts_checks["TS_R08_w1_irc_rev"] = _eval_reaction(
            sr,
            "TS_R08_w1_irc_rev",
            "PC_R08_w1 (HN=CHOH.H2O) -> TS_R08_w1",
            {"PC_R08_w1": -1, "TS_R08_w1": 1},
            kind="ts_barrier_irc_rev",
            ts_species="TS_R08_w1",
        )
        ts_checks["TS_R08_w1_irc_rxn"] = _eval_reaction(
            sr,
            "TS_R08_w1_irc_rxn",
            "RC_R08_w1 (HCN.(H2O)2) -> PC_R08_w1 (HN=CHOH.H2O)",
            {"RC_R08_w1": -1, "PC_R08_w1": 1},
            kind="irc_endpoint_rxn",
        )
    if all(k in sr for k in ("TS_R08_w1", "RC_R08_w1", "HCN", "H2O")):
        ts_checks["RC_R08_w1_binding"] = _eval_reaction(
            sr,
            "RC_R08_w1_binding",
            "HCN + 2 H2O -> RC_R08_w1 (HCN.(H2O)2)",
            {"HCN": -1, "H2O": -2, "RC_R08_w1": 1},
            kind="complex_binding",
        )
    if all(k in sr for k in ("PC_R08_w1", "HN_CHOH", "H2O")):
        ts_checks["PC_R08_w1_binding"] = _eval_reaction(
            sr,
            "PC_R08_w1_binding",
            "HN=CHOH + H2O -> PC_R08_w1 (HN=CHOH.H2O)",
            {"HN_CHOH": -1, "H2O": -1, "PC_R08_w1": 1},
            kind="complex_binding",
        )
    if all(k in sr for k in ("TS_R11_strecker_uncat", "CH2O", "HCN")):
        ts_checks["TS_R11_strecker_uncat_sep_cc_pVDZ"] = _eval_reaction(
            sr,
            "TS_R11_strecker_uncat_sep_cc_pVDZ",
            "CH2O + HCN -> TS_R11_strecker_uncat",
            {"CH2O": -1, "HCN": -1, "TS_R11_strecker_uncat": 1},
            kind="ts_barrier_sep",
            ts_species="TS_R11_strecker_uncat",
        )
        if S3_STRECKER_JSON.exists():
            s3 = json.loads(S3_STRECKER_JSON.read_text(encoding="utf-8")).get("ccsdt_ts_crosscheck", {})
            prev_cc = s3.get("dE_gas_TS_minus_sep_CH2O_HCN_kcal_mol", {}).get("CCSD(T)_cc-pVDZ")
            prev_res = s3.get("dE_B3LYP_TZVP_minus_CCSDT_DZ_sep_kcal_mol")
            ts_checks["TS_R11_strecker_uncat_sep_cc_pVDZ"]["sprint3_parity"] = {
                "prev_CCSD(T)_cc-pVDZ_kcal_mol": prev_cc,
                "prev_residual_kcal_mol": prev_res,
                "fresh_minus_prev_CCSD(T)_kcal_mol": (
                    round(ts_checks["TS_R11_strecker_uncat_sep_cc_pVDZ"]["dE_gas_kcal_mol"]["CCSD(T)_cc-pVDZ"] - prev_cc, 4)
                    if prev_cc is not None
                    else None
                ),
            }
    state["ts_checks"] = ts_checks

    # 3. Independent balanced valley reactions (5 primary + 1 derived)
    valley_specs = [
        ("R_hcn_hydrolysis_step1", "HCN + H2O -> HN=CHOH", {"HCN": -1, "H2O": -1, "HN_CHOH": 1}),
        ("R_cannizzaro_neutral", "2 CH2O + H2O -> HCOOH + CH3OH", {"CH2O": -2, "H2O": -1, "HCOOH": 1, "CH3OH": 1}),
        ("R7_R08_taut", "HN=CHOH -> HCONH2", {"HN_CHOH": -1, "HCONH2": 1}),
        ("R8_R11_strecker", "CH2O + HCN -> HOCH2CN", {"CH2O": -1, "HCN": -1, "HOCH2CN": 1}),
        ("R1_hyd", "CH2O + H2O -> CH2(OH)2", {"CH2O": -1, "H2O": -1, "CH2(OH)2": 1}),
    ]
    valleys = [
        _eval_reaction(sr, rid, lbl, st, kind="valley")
        for rid, lbl, st in valley_specs
        if all(k in sr for k in st)
    ]
    state["valley_reactions"] = valleys

    derived_specs = [
        ("R_hcn_hydrolysis_full", "HCN + H2O -> HCONH2", {"HCN": -1, "H2O": -1, "HCONH2": 1}),
    ]
    state["derived_reactions"] = [
        _eval_reaction(sr, rid, lbl, st, kind="derived_valley_sum")
        for rid, lbl, st in derived_specs
        if all(k in sr for k in st)
    ]

    # 4. MAE Summary
    val_res = [abs(r["residuals_kcal_mol"]["DF-B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ"]) for r in valleys]
    val_res_mp2 = [abs(r["residuals_kcal_mol"]["MP2_cc-pVDZ_minus_CCSD(T)_cc-pVDZ"]) for r in valleys]
    val_res_b3dz = [abs(r["residuals_kcal_mol"]["B3LYP_cc-pVDZ_minus_CCSD(T)_cc-pVDZ"]) for r in valleys]
    valley_t1s = {
        k: sr[k]["diagnostics_cc_pVDZ"]["T1"]
        for k in sr
        if sr[k]["role"] == "valley"
    }

    ts_sep_dz_items: List[Tuple[str, float, float]] = []
    if "TS_R08_w1_sep" in ts_checks:
        r08s = ts_checks["TS_R08_w1_sep"]
        ts_sep_dz_items.append((
            "TS_R08_w1_sep",
            r08s["residuals_kcal_mol"]["DF-B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ"],
            r08s["max_T1_cc-pVDZ"],
        ))
    if "TS_R11_strecker_uncat_sep_cc_pVDZ" in ts_checks:
        r11s = ts_checks["TS_R11_strecker_uncat_sep_cc_pVDZ"]
        ts_sep_dz_items.append((
            "TS_R11_strecker_uncat_sep_cc_pVDZ",
            r11s["residuals_kcal_mol"]["DF-B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ"],
            r11s["max_T1_cc-pVDZ"],
        ))

    ts_sep_dz_res = [abs(x[1]) for x in ts_sep_dz_items]
    summary: Dict[str, Any] = {
        "n_valley_reactions": len(valleys),
        "valley_mae_DF-B3LYP_TZVP_vs_CCSD(T)_DZ_kcal_mol": round(float(np.mean(val_res)), 4) if val_res else None,
        "valley_mae_B3LYP_DZ_vs_CCSD(T)_DZ_kcal_mol": round(float(np.mean(val_res_b3dz)), 4) if val_res_b3dz else None,
        "valley_mae_MP2_DZ_vs_CCSD(T)_DZ_kcal_mol": round(float(np.mean(val_res_mp2)), 4) if val_res_mp2 else None,
        "valley_max_abs_res_kcal_mol": round(float(np.max(val_res)), 4) if val_res else None,
        "valley_max_T1_cc-pVDZ": max(valley_t1s.values()) if valley_t1s else None,
        "valley_all_T1_le_0p020": bool(all(v <= 0.020 for v in valley_t1s.values())) if valley_t1s else None,
        "valley_all_T1_le_0p025": bool(all(v <= 0.025 for v in valley_t1s.values())) if valley_t1s else None,
        "n_independent_ts_checks": len(ts_sep_dz_items),
        "ts_sep_cc-pVDZ_residuals_kcal_mol": {k: round(v, 4) for k, v, _ in ts_sep_dz_items},
        "ts_sep_cc-pVDZ_mae_kcal_mol": round(float(np.mean(ts_sep_dz_res)), 4) if ts_sep_dz_res else None,
        "all_valleys_plus_ts_sep_DZ_mae_kcal_mol": (
            round(float(np.mean(val_res + ts_sep_dz_res)), 4) if (val_res and ts_sep_dz_res) else None
        ),
        "ts_irc_fwd_R08_w1_residual_kcal_mol": (
            ts_checks["TS_R08_w1_irc_fwd"]["residuals_kcal_mol"]["DF-B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ"]
            if "TS_R08_w1_irc_fwd" in ts_checks
            else None
        ),
        "ts_irc_rev_R08_w1_residual_kcal_mol": (
            ts_checks["TS_R08_w1_irc_rev"]["residuals_kcal_mol"]["DF-B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ"]
            if "TS_R08_w1_irc_rev" in ts_checks
            else None
        ),
    }

    # Include diffuse-basis updated TS MAE if def2-SVPD or aug-cc-pVDZ ran
    for diff_basis in ("def2-SVPD", "aug-cc-pVDZ"):
        blk = state.get("diffuse_basis_results", {}).get(diff_basis)
        if blk and blk.get("ts_barrier") and "TS_R08_w1_sep" in ts_checks:
            r08_res = ts_checks["TS_R08_w1_sep"]["residuals_kcal_mol"]["DF-B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ"]
            r11_diff_res_tzvp = blk["ts_barrier"]["residuals_kcal_mol"][f"DF-B3LYP_def2-TZVP_minus_CCSD(T)_{diff_basis}"]
            r11_diff_res_tzvpd = blk["ts_barrier"]["residuals_kcal_mol"][f"DF-B3LYP_def2-TZVPD_minus_CCSD(T)_{diff_basis}"]
            summary[f"ts_mae_with_R11_{diff_basis}_TZVP_kcal_mol"] = round(
                float(np.mean([abs(r08_res), abs(r11_diff_res_tzvp)])), 4
            )
            summary[f"ts_mae_with_R11_{diff_basis}_TZVPD_kcal_mol"] = round(
                float(np.mean([abs(r08_res), abs(r11_diff_res_tzvpd)])), 4
            )
            summary[f"all_valleys_plus_ts_with_R11_{diff_basis}_mae_kcal_mol"] = round(
                float(np.mean(val_res + [abs(r08_res), abs(r11_diff_res_tzvpd)])), 4
            )

    summary["rubric_gates"] = {
        "min_ccsdt_valley_checks_ge_2": bool(len(valleys) >= 2),
        "min_ccsdt_ts_checks_ge_2": bool(len(ts_sep_dz_items) >= 2),
        "valley_mae_le_4p0": bool(summary["valley_mae_DF-B3LYP_TZVP_vs_CCSD(T)_DZ_kcal_mol"] is not None and summary["valley_mae_DF-B3LYP_TZVP_vs_CCSD(T)_DZ_kcal_mol"] <= 4.0),
        "valley_max_T1_le_0p025": bool(summary["valley_all_T1_le_0p025"]),
        "ts_sep_cc-pVDZ_mae_le_4p0": bool(summary["ts_sep_cc-pVDZ_mae_kcal_mol"] is not None and summary["ts_sep_cc-pVDZ_mae_kcal_mol"] <= 4.0),
        "TS_R08_w1_T1_le_0p025": bool(sr["TS_R08_w1"]["diagnostics_cc_pVDZ"]["T1_le_0p025"]) if "TS_R08_w1" in sr else None,
        "TS_R11_T1_cc-pVDZ_le_0p025": bool(sr["TS_R11_strecker_uncat"]["diagnostics_cc_pVDZ"]["T1_le_0p025"]) if "TS_R11_strecker_uncat" in sr else None,
    }
    state["mae_summary"] = summary
    _save_state(state)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp22 Sprint #2 CCSD(T) wavefunction cross-checks")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing output JSON and recompute all.")
    parser.add_argument("--skip-irc-endpoints", action="store_true", help="Skip RC_R08_w1 and PC_R08_w1 CCSD(T).")
    parser.add_argument("--skip-diffuse", action="store_true", help="Skip TS_R11 diffuse-basis CCSD(T).")
    parser.add_argument("--run-aug-if-budget-s", type=float, default=600.0, help="Run aug-cc-pVDZ on TS_R11 if elapsed < budget (s).")
    parser.add_argument("--skip-aug", action="store_true", help="Skip aug-cc-pVDZ even if under budget.")
    args = parser.parse_args()

    t_start = time.time()
    print(
        f"[START] exp22_s2_ccsdt_checks | OMP={os.environ.get('OMP_NUM_THREADS')} "
        f"| lib.num_threads={lib.num_threads()} | MAX_MEM_MB={MAX_MEM_MB}",
        flush=True,
    )
    species_map = _load_sources()
    state = _load_or_init_state(resume=not args.no_resume)

    # Phase 1: Task 1 — TS_R08_w1 + partners + IRC endpoints
    for name, exact_jk in [("H2O", True), ("HCN", True), ("HN_CHOH", True)]:
        _run_species_cc_pVDZ(state, species_map[name], run_exact_jk_tzvp=exact_jk)
    _run_species_cc_pVDZ(state, species_map["TS_R08_w1"], run_exact_jk_tzvp=False)
    _compute_summaries(state)  # Checkpoint TS_R08_w1 separated barrier immediately!

    if not args.skip_irc_endpoints:
        for name in ("RC_R08_w1", "PC_R08_w1"):
            _run_species_cc_pVDZ(state, species_map[name], run_exact_jk_tzvp=False)
            _compute_summaries(state)

    # Phase 2: Task 2 — Valley cross-checks (HCONH2, CH2(OH)2, HOCH2CN + partners CH2O, HCOOH, CH3OH)
    for name, exact_jk in [
        ("CH2O", True),
        ("HCOOH", True),
        ("CH3OH", True),
        ("HCONH2", True),
        ("CH2(OH)2", True),
        ("HOCH2CN", True),
    ]:
        _run_species_cc_pVDZ(state, species_map[name], run_exact_jk_tzvp=exact_jk)
    _compute_summaries(state)

    # Phase 3: Task 3 — TS_R11_strecker_uncat parity (cc-pVDZ) + diffuse def2-SVPD (+ optional aug-cc-pVDZ)
    _run_species_cc_pVDZ(state, species_map["TS_R11_strecker_uncat"], run_exact_jk_tzvp=True)
    _compute_summaries(state)

    if not args.skip_diffuse:
        elapsed = time.time() - t_start
        print(f"\n[TIME] Elapsed before def2-SVPD: {elapsed:.1f}s", flush=True)
        _run_diffuse_block(state, species_map, "def2-SVPD")
        _compute_summaries(state)

        elapsed = time.time() - t_start
        if (not args.skip_aug) and elapsed < args.run_aug_if_budget_s:
            print(f"\n[TIME] Elapsed {elapsed:.1f}s < {args.run_aug_if_budget_s:.1f}s budget -> running aug-cc-pVDZ on TS_R11!", flush=True)
            _run_diffuse_block(state, species_map, "aug-cc-pVDZ")
            _compute_summaries(state)
        else:
            print(f"\n[TIME] Skipping aug-cc-pVDZ (elapsed={elapsed:.1f}s, budget={args.run_aug_if_budget_s:.1f}s, skip_aug={args.skip_aug}).", flush=True)

    state["total_wall_s"] = round(state.get("total_wall_s", 0.0) + (time.time() - t_start), 2)
    _save_state(state)

    print("\n================ EXP22 S2 CCSD(T) SUMMARY ================", flush=True)
    print(json.dumps(state["mae_summary"], indent=2), flush=True)
    print(f"[DONE] Saved {OUTPUT_JSON} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
