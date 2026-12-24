#!/usr/bin/env python3
"""
Rung 4 Sprint 2 — [SME-1] Independent Wavefunction Cross-Checks (MP2 / CCSD(T))
and Rung 1 Metal Helper (Mg2+) Glycolaldehyde Deprotonation Check.

100% first-principles PySCF + ASE calculations (symmetry=False, strictly 1 thread,
zero empirical force fields, zero biology lookup tables, zero hardcoded machine paths).

Part 1 — Independent Gas-Phase Wavefunction Cross-Checks (same relaxed geometries):
  - Reactions:
      1. R_hcn_hydrolysis_step1: HCN + H2O -> HN=CHOH
      2. R_cannizzaro_neutral:   2 CH2O + H2O -> HCOOH + CH3OH
      3. R_strecker_uncat:       CH2O + HCN -> HOCH2CN (when HOCH2CN valley available)
  - Methods (ALL strictly gas-phase SPs on identical relaxed geometries):
      * RHF / cc-pVDZ
      * MP2(frozen 1s core) / cc-pVDZ
      * CCSD(T)(frozen 1s core) / cc-pVDZ  [reports Lee-Taylor T1 diagnostic & max|t1|]
      * B3LYP / cc-pVDZ  (exact JK, grid_level=3) — isolates DFT vs CCSD(T) method error
      * B3LYP / def2-TZVP (exact JK, grid_level=3) — matches DFT SP basis family
      * Optional (if wall-clock budget allows): MP2 / cc-pVTZ and CCSD(T) / cc-pVTZ
        on R_hcn_hydrolysis_step1 (and R_cannizzaro_neutral).

Part 2 — Quick Rung 1 Metal Helper Check (optional, only if >= 180 s remain):
  - Compares aqueous IEF-PCM(eps=78.4) deprotonation of glycolaldehyde:
      Bare:   GA + OH- -> enolate + H2O
      Mg2+:   [Mg(GA)(H2O)]2+ + OH- -> [Mg(enolate)(H2O)]+ + H2O
    using def2-SVPD on C/O/H (and def2-SVP or def2-SVPD on Mg, consistent across reaction).
  - Relaxes from >=0.15 A 3D-perturbed coordinates (symmetry=False); runs analytical
    Hessians to verify N_imag == 0 when budget permits (flags honestly otherwise).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Strictly single-threaded PySCF process
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.optimize import BFGS
from pyscf import cc, dft, gto, lib, mp, scf
from pyscf.hessian import thermo

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rung3_hill_referee import (  # noqa: E402
    HA_PER_BOHR_TO_EV_PER_ANG,
    HA_TO_EV,
    HA_TO_KCAL_MOL,
    R_KCAL_MOL_K,
)

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
VALLEYS_S2_JSON = RESULTS_DIR / "sprint2_formose_valleys.json"
VALLEYS_S1_JSON = RESULTS_DIR / "sprint1_formose_valleys.json"
OUTPUT_JSON = RESULTS_DIR / "sprint2_ccsdt_and_metal.json"

EPS_WATER_298 = 78.4
DF_AUXBASIS = "def2-universal-jkfit"


def _frozen_core_count(symbols: Sequence[str]) -> int:
    """Standard frozen-core orbital count: 1s orbital for C, N, O (and 1s2s2p=5 for Mg)."""
    n_frz = 0
    for s in symbols:
        z = int(atomic_numbers[s])
        if z >= 11:
            n_frz += 5
        elif z >= 3:
            n_frz += 1
    return n_frz


def _com_center(symbols: Sequence[str], coords: np.ndarray) -> np.ndarray:
    from ase.data import atomic_masses
    masses = np.asarray([atomic_masses[atomic_numbers[str(s)]] for s in symbols], dtype=float)
    com = np.average(coords, axis=0, weights=masses)
    return coords - com


def _load_relaxed_species(names: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    data_s2 = json.loads(VALLEYS_S2_JSON.read_text(encoding="utf-8")) if VALLEYS_S2_JSON.exists() else {"valleys": {}}
    data_s1 = json.loads(VALLEYS_S1_JSON.read_text(encoding="utf-8")) if VALLEYS_S1_JSON.exists() else {"valleys": {}}
    v2 = data_s2.get("valleys", {})
    v1 = data_s1.get("valleys", {})
    out: Dict[str, Dict[str, Any]] = {}
    for nm in names:
        src = None
        entry = None
        if nm in v2:
            entry = v2[nm]
            src = "sprint2_formose_valleys.json"
        elif nm in v1:
            entry = v1[nm]
            src = "sprint1_formose_valleys.json"
        if entry is not None:
            out[nm] = {
                "name": nm,
                "symbols": list(entry["symbols"]),
                "coords_ang": np.asarray(entry["coords_ang"], dtype=float),
                "charge": int(entry["charge"]),
                "spin": int(entry["spin"]),
                "formula_counts": dict(entry["formula_counts"]),
                "n_imag": int(entry.get("n_imag", -1)),
                "source_file": src,
                "opt_method": entry.get("method_opt_hess", ""),
            }
    return out


def _make_mol(symbols: Sequence[str], coords: np.ndarray, basis: Any, charge: int = 0, spin: int = 0) -> gto.Mole:
    mol = gto.Mole()
    mol.atom = [(str(s), tuple(float(v) for v in c)) for s, c in zip(symbols, coords)]
    mol.unit = "Angstrom"
    mol.basis = basis
    mol.charge = int(charge)
    mol.spin = int(spin)
    mol.symmetry = False
    mol.verbose = 0
    mol.build()
    return mol


def run_gas_benchmarks_for_species(
    sp: Dict[str, Any],
    run_tz_mp2: bool = False,
    run_tz_ccsdt: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    name = sp["name"]
    syms = sp["symbols"]
    coords = _com_center(syms, sp["coords_ang"])
    q = int(sp["charge"])
    spin = int(sp["spin"])
    n_frz = _frozen_core_count(syms)
    res: Dict[str, Any] = {
        "name": name,
        "symbols": syms,
        "charge": q,
        "spin": spin,
        "n_atoms": len(syms),
        "n_frozen_core_orb": n_frz,
        "source_file": sp["source_file"],
        "geometry_n_imag": sp["n_imag"],
        "symmetry_flag": False,
        "energies_ha": {},
        "diagnostics": {},
        "wall_s": {},
    }

    # --- cc-pVDZ: RHF -> MP2 -> CCSD(T) ---
    tm = time.time()
    mol_dz = _make_mol(syms, coords, "cc-pVDZ", q, spin)
    mf_rhf = scf.RHF(mol_dz) if spin == 0 else scf.UHF(mol_dz)
    mf_rhf.conv_tol = 1e-10
    mf_rhf.max_cycle = 150
    mf_rhf.verbose = 0
    mf_rhf.kernel()
    if not mf_rhf.converged:
        raise RuntimeError(f"RHF/cc-pVDZ failed for {name}")
    res["energies_ha"]["RHF_cc-pVDZ"] = float(mf_rhf.e_tot)
    res["diagnostics"]["nao_cc-pVDZ"] = int(mol_dz.nao)
    res["wall_s"]["RHF_cc-pVDZ"] = round(time.time() - tm, 2)

    tm = time.time()
    my_mp = mp.MP2(mf_rhf, frozen=n_frz)
    my_mp.verbose = 0
    e_mp2_corr, _ = my_mp.kernel()
    res["energies_ha"]["MP2_cc-pVDZ"] = float(my_mp.e_tot)
    res["diagnostics"]["MP2_corr_cc-pVDZ_ha"] = float(e_mp2_corr)
    res["wall_s"]["MP2_cc-pVDZ"] = round(time.time() - tm, 2)

    tm = time.time()
    my_cc = cc.CCSD(mf_rhf, frozen=n_frz)
    my_cc.conv_tol = 1e-8
    my_cc.conv_tol_normt = 1e-6
    my_cc.max_cycle = 80
    my_cc.verbose = 0
    e_ccsd_corr, t1, _ = my_cc.kernel()
    if not my_cc.converged:
        raise RuntimeError(f"CCSD/cc-pVDZ failed to converge for {name}")
    e_t = float(my_cc.ccsd_t())
    # Exact Lee-Taylor (1989) T1 diagnostic: ||t1||_F / sqrt(N_corr_elec)
    n_occ_corr = int(t1.shape[0])
    n_corr_elec = 2 * n_occ_corr if spin == 0 else int(mol_dz.nelectron - 2 * n_frz)
    t1_norm = float(np.linalg.norm(t1))
    t1_diag = t1_norm / math.sqrt(max(n_corr_elec, 1))
    max_abs_t1 = float(np.max(np.abs(t1)))
    # Also check native PySCF method if present
    t1_pyscf = None
    if hasattr(my_cc, "get_t1_diagnostic"):
        t1_pyscf = float(my_cc.get_t1_diagnostic())
    res["energies_ha"]["CCSD_cc-pVDZ"] = float(my_cc.e_tot)
    res["energies_ha"]["CCSD(T)_cc-pVDZ"] = float(my_cc.e_tot + e_t)
    res["diagnostics"]["CCSD_corr_cc-pVDZ_ha"] = float(e_ccsd_corr)
    res["diagnostics"]["CCSD_T_triple_cc-pVDZ_ha"] = e_t
    res["diagnostics"]["n_corr_elec"] = n_corr_elec
    res["diagnostics"]["T1_cc-pVDZ"] = round(t1_diag, 6)
    res["diagnostics"]["T1_cc-pVDZ_pyscf"] = round(t1_pyscf, 6) if t1_pyscf is not None else None
    res["diagnostics"]["max_abs_t1_cc-pVDZ"] = round(max_abs_t1, 6)
    res["diagnostics"]["T1_single_ref_ok"] = bool(t1_diag < 0.02)
    res["wall_s"]["CCSD(T)_cc-pVDZ"] = round(time.time() - tm, 2)

    # --- Gas-phase B3LYP/cc-pVDZ & B3LYP/def2-TZVP (exact JK, grid_level=3) ---
    for basis in ("cc-pVDZ", "def2-TZVP"):
        tm = time.time()
        mol_b = _make_mol(syms, coords, basis, q, spin)
        mf_b = dft.RKS(mol_b) if spin == 0 else dft.UKS(mol_b)
        mf_b.xc = "B3LYP"
        mf_b.grids.level = 3
        mf_b.conv_tol = 1e-10
        mf_b.max_cycle = 150
        mf_b.verbose = 0
        mf_b.kernel()
        if not mf_b.converged:
            raise RuntimeError(f"B3LYP/{basis} gas SP failed for {name}")
        res["energies_ha"][f"B3LYP_{basis}"] = float(mf_b.e_tot)
        res["wall_s"][f"B3LYP_{basis}"] = round(time.time() - tm, 2)

    # --- Optional cc-pVTZ wavefunction upgrade ---
    if run_tz_mp2 or run_tz_ccsdt:
        tm = time.time()
        mol_tz = _make_mol(syms, coords, "cc-pVTZ", q, spin)
        mf_rhf_tz = scf.RHF(mol_tz) if spin == 0 else scf.UHF(mol_tz)
        mf_rhf_tz.conv_tol = 1e-10
        mf_rhf_tz.max_cycle = 150
        mf_rhf_tz.verbose = 0
        mf_rhf_tz.kernel()
        if not mf_rhf_tz.converged:
            raise RuntimeError(f"RHF/cc-pVTZ failed for {name}")
        res["energies_ha"]["RHF_cc-pVTZ"] = float(mf_rhf_tz.e_tot)
        res["diagnostics"]["nao_cc-pVTZ"] = int(mol_tz.nao)
        res["wall_s"]["RHF_cc-pVTZ"] = round(time.time() - tm, 2)

        tm = time.time()
        my_mp_tz = mp.MP2(mf_rhf_tz, frozen=n_frz)
        my_mp_tz.verbose = 0
        my_mp_tz.kernel()
        res["energies_ha"]["MP2_cc-pVTZ"] = float(my_mp_tz.e_tot)
        res["wall_s"]["MP2_cc-pVTZ"] = round(time.time() - tm, 2)

        if run_tz_ccsdt:
            tm = time.time()
            my_cc_tz = cc.CCSD(mf_rhf_tz, frozen=n_frz)
            my_cc_tz.conv_tol = 1e-8
            my_cc_tz.conv_tol_normt = 1e-6
            my_cc_tz.max_cycle = 80
            my_cc_tz.verbose = 0
            _, t1_tz, _ = my_cc_tz.kernel()
            if not my_cc_tz.converged:
                raise RuntimeError(f"CCSD/cc-pVTZ failed for {name}")
            e_t_tz = float(my_cc_tz.ccsd_t())
            t1_diag_tz = float(np.linalg.norm(t1_tz)) / math.sqrt(max(2 * int(t1_tz.shape[0]), 1))
            res["energies_ha"]["CCSD_cc-pVTZ"] = float(my_cc_tz.e_tot)
            res["energies_ha"]["CCSD(T)_cc-pVTZ"] = float(my_cc_tz.e_tot + e_t_tz)
            res["diagnostics"]["T1_cc-pVTZ"] = round(t1_diag_tz, 6)
            res["diagnostics"]["T1_cc-pVTZ_single_ref_ok"] = bool(t1_diag_tz < 0.02)
            res["wall_s"]["CCSD(T)_cc-pVTZ"] = round(time.time() - tm, 2)

    res["total_wall_s"] = round(time.time() - t0, 2)
    return res


def evaluate_wf_reactions(species_res: Dict[str, Dict[str, Any]], rxn_defs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    methods = [
        "RHF_cc-pVDZ",
        "MP2_cc-pVDZ",
        "CCSD_cc-pVDZ",
        "CCSD(T)_cc-pVDZ",
        "B3LYP_cc-pVDZ",
        "B3LYP_def2-TZVP",
        "RHF_cc-pVTZ",
        "MP2_cc-pVTZ",
        "CCSD_cc-pVTZ",
        "CCSD(T)_cc-pVTZ",
    ]
    for rxn in rxn_defs:
        stoich = rxn["stoich"]
        if any(k not in species_res for k in stoich):
            continue
        # Strict atom/charge/spin balance check
        elem_sum: Counter = Counter()
        q_sum = 0
        for k, nu in stoich.items():
            for s in species_res[k]["symbols"]:
                elem_sum[s] += nu
            q_sum += nu * int(species_res[k]["charge"])
        atoms_ok = all(v == 0 for v in elem_sum.values())
        charge_ok = (q_sum == 0)
        all_s0 = all(int(species_res[k]["spin"]) == 0 for k in stoich)
        dE: Dict[str, float] = {}
        for m in methods:
            if all(m in species_res[k]["energies_ha"] for k in stoich):
                val = sum(float(nu) * float(species_res[k]["energies_ha"][m]) for k, nu in stoich.items()) * HA_TO_KCAL_MOL
                dE[m] = round(val, 4)
        residuals: Dict[str, float] = {}
        ref_dz = dE.get("CCSD(T)_cc-pVDZ")
        if ref_dz is not None:
            for m in ("RHF_cc-pVDZ", "MP2_cc-pVDZ", "CCSD_cc-pVDZ", "B3LYP_cc-pVDZ", "B3LYP_def2-TZVP"):
                if m in dE:
                    residuals[f"{m}_minus_CCSD(T)_cc-pVDZ"] = round(dE[m] - ref_dz, 4)
        ref_tz = dE.get("CCSD(T)_cc-pVTZ")
        if ref_tz is not None:
            for m in ("MP2_cc-pVTZ", "B3LYP_def2-TZVP", "CCSD(T)_cc-pVDZ"):
                if m in dE:
                    residuals[f"{m}_minus_CCSD(T)_cc-pVTZ"] = round(dE[m] - ref_tz, 4)
        max_t1 = max(species_res[k]["diagnostics"]["T1_cc-pVDZ"] for k in stoich)
        out.append({
            "id": rxn["id"],
            "label": rxn["label"],
            "stoich": stoich,
            "balanced": bool(atoms_ok and charge_ok and all_s0),
            "dE_gas_kcal_mol": dE,
            "residuals_kcal_mol": residuals,
            "max_T1_cc-pVDZ": round(max_t1, 6),
            "all_T1_single_ref_ok": bool(max_t1 < 0.02),
            "note": "Strict gas-phase single-point electronic energies on identical relaxed geometries (zero PCM mixing).",
        })
    return out


# ---------------------------------------------------------------------------
# Part 2: Rung 1 Metal Helper (Mg2+) check on Glycolaldehyde deprotonation
# ---------------------------------------------------------------------------
def _perturb_3d(symbols: Sequence[str], coords: np.ndarray, seed: int, amp: float = 0.16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(symbols)
    for _ in range(150):
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        cand = coords + d * amp
        ok = True
        for i in range(n):
            ri = float(covalent_radii[atomic_numbers[symbols[i]]])
            for j in range(i + 1, n):
                rj = float(covalent_radii[atomic_numbers[symbols[j]]])
                if np.linalg.norm(cand[i] - cand[j]) < 0.72 * (ri + rj):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return cand
    return coords + 0.15 * np.array([math.sin(i + seed) for i in range(3 * n)]).reshape(n, 3)


def _build_mg_chelate(base_syms: Sequence[str], base_coords: np.ndarray, o_idx1: int, o_idx2: int) -> Tuple[List[str], np.ndarray]:
    """Place Mg2+ ~2.05 A from both chelating oxygens + 1 axial/equatorial H2O at ~2.05 A."""
    o1 = base_coords[o_idx1]
    o2 = base_coords[o_idx2]
    mid = 0.5 * (o1 + o2)
    com = np.mean(base_coords, axis=0)
    out_dir = mid - com
    out_dir /= max(np.linalg.norm(out_dir), 1e-8)
    # Place Mg roughly in the chelate plane pointing away from carbon backbone
    mg_pos = mid + 1.55 * out_dir
    # Ensure distance to both O ~2.0-2.1 A
    for _ in range(30):
        d1 = np.linalg.norm(mg_pos - o1)
        d2 = np.linalg.norm(mg_pos - o2)
        if d1 < 2.02 or d2 < 2.02:
            mg_pos += 0.08 * out_dir
        elif d1 > 2.25 and d2 > 2.25:
            mg_pos -= 0.06 * out_dir
        else:
            break
    # Place 1 spectator H2O on opposite side of Mg from the organic ligand
    w_dir = mg_pos - mid
    w_dir /= max(np.linalg.norm(w_dir), 1e-8)
    o_w = mg_pos + 2.05 * w_dir
    # Arbitrary orthogonal vector for H-O-H plane
    ref = np.array([0.0, 0.0, 1.0]) if abs(w_dir[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
    perp = np.cross(w_dir, ref)
    perp /= np.linalg.norm(perp)
    ang = math.radians(104.5 / 2.0)
    h_w1 = o_w + 0.96 * (w_dir * math.cos(ang) + perp * math.sin(ang))
    h_w2 = o_w + 0.96 * (w_dir * math.cos(ang) - perp * math.sin(ang))
    syms = list(base_syms) + ["Mg", "O", "H", "H"]
    coords = np.vstack([base_coords, mg_pos, o_w, h_w1, h_w2])
    return syms, coords


def _df_pcm_scf(
    symbols: Sequence[str],
    coords: np.ndarray,
    basis: Any,
    charge: int,
    spin: int,
    grid_level: int = 2,
    lebedev_order: int = 17,
    conv_tol: float = 1e-9,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[gto.Mole, Any]:
    mol = _make_mol(symbols, coords, basis, charge, spin)
    mf = (dft.RKS(mol) if spin == 0 else dft.UKS(mol)).density_fit(auxbasis=DF_AUXBASIS)
    mf.xc = "B3LYP"
    mf.grids.level = int(grid_level)
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = 160
    mf.verbose = 0
    mf = mf.PCM()
    mf.with_solvent.method = "IEF-PCM"
    mf.with_solvent.eps = EPS_WATER_298
    mf.with_solvent.lebedev_order = int(lebedev_order)
    mf.with_solvent.verbose = 0
    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()
    if not mf.converged:
        mf.level_shift = 0.25
        mf.damp = 0.35
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"PCM SCF failed (q={charge}, n={len(symbols)})")
    return mol, mf


def _opt_and_optional_hess(
    label: str,
    symbols: Sequence[str],
    start_coords: np.ndarray,
    basis: Any,
    charge: int,
    do_hess: bool,
    fmax: float = 0.015,
    max_steps: int = 40,
) -> Dict[str, Any]:
    from ase.calculators.calculator import Calculator, all_changes

    t0 = time.time()
    state: Dict[str, Any] = {"dm": None, "pos": None, "mf": None, "mol": None}

    class _Wrap(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            pos = self.atoms.get_positions().copy()
            dm0 = None
            if state["dm"] is not None and state["pos"] is not None:
                if float(np.max(np.linalg.norm(pos - state["pos"], axis=1))) < 0.35:
                    dm0 = state["dm"]
            mol, mf = _df_pcm_scf(symbols, pos, basis, charge, 0, grid_level=2, lebedev_order=17, conv_tol=1e-8, dm0=dm0)
            gobj = mf.nuc_grad_method()
            if hasattr(gobj, "grid_response"):
                gobj.grid_response = True
            grad = np.asarray(gobj.kernel(), dtype=float)
            state["dm"] = mf.make_rdm1()
            state["pos"] = pos
            state["mf"] = mf
            state["mol"] = mol
            self.results["energy"] = float(mf.e_tot) * HA_TO_EV
            self.results["forces"] = -grad * HA_PER_BOHR_TO_EV_PER_ANG

    atoms = Atoms(symbols=list(symbols), positions=start_coords.copy())
    atoms.calc = _Wrap()
    opt = BFGS(atoms, logfile=None, maxstep=0.16)
    conv = bool(opt.run(fmax=fmax, steps=max_steps))
    cur = _com_center(symbols, atoms.get_positions().copy())
    forces = atoms.get_forces()
    max_f = float(np.max(np.linalg.norm(forces, axis=1)))

    # Tight final energy + HOMO-LUMO gap
    mol, mf = _df_pcm_scf(symbols, cur, basis, charge, 0, grid_level=3, lebedev_order=17, conv_tol=1e-9, dm0=state["dm"])
    mo_e = np.asarray(mf.mo_energy)
    mo_occ = np.asarray(mf.mo_occ)
    homo_idx = int(np.where(mo_occ > 0.5)[0][-1])
    gap_ev = float((mo_e[homo_idx + 1] - mo_e[homo_idx]) * HA_TO_EV)
    e_sp_ha = float(mf.e_tot)

    # Check closest Mg-O distances if Mg present
    mg_o_dists: List[float] = []
    if "Mg" in symbols:
        mi = list(symbols).index("Mg")
        for idx, s in enumerate(symbols):
            if s == "O":
                mg_o_dists.append(round(float(np.linalg.norm(cur[mi] - cur[idx])), 4))
        mg_o_dists.sort()

    n_imag: Optional[int] = None
    min_freq: Optional[float] = None
    g_corr_298_ha: Optional[float] = None
    if do_hess:
        mol_h, mf_h = _df_pcm_scf(symbols, cur, basis, charge, 0, grid_level=2, lebedev_order=17, conv_tol=1e-9, dm0=mf.make_rdm1())
        hobj = mf_h.Hessian()
        hobj.verbose = 0
        hess = hobj.kernel()
        har = thermo.harmonic_analysis(mol_h, hess)
        f_wn = np.asarray(har["freq_wavenumber"])
        n_imag = sum(1 for fv in f_wn if (abs(float(np.imag(fv))) > 1e-3 or float(np.real(fv)) < -5.0))
        reals = sorted(float(np.real(fv)) for fv in f_wn if abs(float(np.imag(fv))) <= 1e-3 and float(np.real(fv)) > 0.0)
        min_freq = round(reals[0], 2) if reals else None
        freq_pos = np.asarray([f for f in har["freq_au"] if abs(float(np.imag(f))) < 1e-12 and float(np.real(f)) > 0.0])
        if n_imag == 0:
            th = thermo.thermo(mf_h, freq_pos, 298.15, 101325.0, qrrho=True, qrrho_enthalpy=False, qrrho_freq0=100.0)
            g_corr_298_ha = float(th["G_tot"][0] - th["E0"][0])

    return {
        "name": label,
        "symbols": list(symbols),
        "charge": int(charge),
        "spin": 0,
        "opt_converged": conv,
        "opt_steps": int(opt.nsteps),
        "max_force_eV_A": round(max_f, 5),
        "E_pcm_sp_g3_ha": e_sp_ha,
        "homo_lumo_gap_eV": round(gap_ev, 3),
        "mg_O_dists_A": mg_o_dists,
        "n_imag": n_imag,
        "min_real_freq_cm1": min_freq,
        "G_corr_298K_qrrho_ha": g_corr_298_ha,
        "coords_ang": [[round(float(x), 7) for x in row] for row in cur],
        "wall_s": round(time.time() - t0, 2),
    }


def run_mg_helper_check(species: Dict[str, Dict[str, Any]], time_left_s: float) -> Dict[str, Any]:
    need = ["glycolaldehyde", "glycolaldehyde_enolate_SVPD", "OH_minus_SVPD", "H2O"]
    missing = [k for k in need if k not in species]
    if missing:
        return {"status": "SKIPPED_MISSING_SPECIES", "missing": missing}

    # Check if def2-SVPD exists for Mg; else use mixed {Mg: def2-SVP, C/O/H: def2-SVPD}
    mg_basis_name = "def2-SVPD"
    try:
        _make_mol(["Mg"], np.zeros((1, 3)), "def2-SVPD", charge=2)
        basis_spec: Any = "def2-SVPD"
    except Exception:
        mg_basis_name = "def2-SVP (C/O/H=def2-SVPD)"
        basis_spec = {"Mg": "def2-SVP", "C": "def2-SVPD", "O": "def2-SVPD", "H": "def2-SVPD"}

    # Build Mg2+ chelate starting geometries from relaxed GA & Z-enolate
    ga = species["glycolaldehyde"]
    en = species["glycolaldehyde_enolate_SVPD"]
    o_ga = [i for i, s in enumerate(ga["symbols"]) if s == "O"]
    o_en = [i for i, s in enumerate(en["symbols"]) if s == "O"]
    mg_ga_syms, mg_ga_coords = _build_mg_chelate(ga["symbols"], ga["coords_ang"], o_ga[0], o_ga[1])
    mg_en_syms, mg_en_coords = _build_mg_chelate(en["symbols"], en["coords_ang"], o_en[0], o_en[1])
    mg_ga_coords = _perturb_3d(mg_ga_syms, mg_ga_coords, seed=701, amp=0.15)
    mg_en_coords = _perturb_3d(mg_en_syms, mg_en_coords, seed=702, amp=0.15)

    do_hess = time_left_s >= 300.0
    print(f"[METAL] Running Mg2+ chelate check (basis={mg_basis_name}, do_hess={do_hess}, left={time_left_s:.0f}s)", flush=True)
    # Use consistent def2-SVPD PCM(g=3, leb=17) SPs on bare partners
    bare_e: Dict[str, float] = {}
    for nm in ("glycolaldehyde", "glycolaldehyde_enolate_SVPD", "OH_minus_SVPD", "H2O"):
        s = species[nm]
        _, mf = _df_pcm_scf(s["symbols"], _com_center(s["symbols"], s["coords_ang"]), "def2-SVPD", s["charge"], 0, grid_level=3, lebedev_order=17, conv_tol=1e-9)
        bare_e[nm] = float(mf.e_tot)
    dE_bare_kcal = (bare_e["glycolaldehyde_enolate_SVPD"] + bare_e["H2O"] - bare_e["glycolaldehyde"] - bare_e["OH_minus_SVPD"]) * HA_TO_KCAL_MOL

    mg_ga_res = _opt_and_optional_hess("Mg_GA_H2O_2plus", mg_ga_syms, mg_ga_coords, basis_spec, charge=2, do_hess=do_hess, fmax=0.02, max_steps=35)
    print(f"[METAL] Mg_GA_H2O_2plus done: conv={mg_ga_res['opt_converged']} E={mg_ga_res['E_pcm_sp_g3_ha']:.6f} Mg-O={mg_ga_res['mg_O_dists_A']} n_imag={mg_ga_res['n_imag']} wall={mg_ga_res['wall_s']}s", flush=True)
    mg_en_res = _opt_and_optional_hess("Mg_enolate_H2O_plus", mg_en_syms, mg_en_coords, basis_spec, charge=1, do_hess=do_hess, fmax=0.02, max_steps=35)
    print(f"[METAL] Mg_enolate_H2O_plus done: conv={mg_en_res['opt_converged']} E={mg_en_res['E_pcm_sp_g3_ha']:.6f} Mg-O={mg_en_res['mg_O_dists_A']} n_imag={mg_en_res['n_imag']} wall={mg_en_res['wall_s']}s", flush=True)

    dE_mg_kcal = (mg_en_res["E_pcm_sp_g3_ha"] + bare_e["H2O"] - mg_ga_res["E_pcm_sp_g3_ha"] - bare_e["OH_minus_SVPD"]) * HA_TO_KCAL_MOL
    ddE_kcal = dE_mg_kcal - dE_bare_kcal
    delta_pka = ddE_kcal / (R_KCAL_MOL_K * 298.15 * math.log(10.0))

    return {
        "status": "VERIFIED_WITH_HESS" if (mg_ga_res["n_imag"] == 0 and mg_en_res["n_imag"] == 0) else "ELECTRONIC_OPT_ONLY_NO_HESS",
        "basis": f"DF-B3LYP / {mg_basis_name} + IEF-PCM(eps=78.4, leb=17, grid=3 SP / grid=2 opt)",
        "reaction_bare": "GA + OH- -> Z-enolate + H2O",
        "reaction_mg": "[Mg(GA)(H2O)]2+ + OH- -> [Mg(Z-enolate)(H2O)]+ + H2O",
        "bare_E_svpd_pcm_ha": bare_e,
        "dE_bare_kcal_mol": round(dE_bare_kcal, 4),
        "dE_mg_chelate_kcal_mol": round(dE_mg_kcal, 4),
        "ddE_mg_stabilization_kcal_mol": round(ddE_kcal, 4),
        "estimated_delta_pKa_298K_elec_only": round(delta_pka, 2),
        "Mg_GA_H2O_2plus": mg_ga_res,
        "Mg_enolate_H2O_plus": mg_en_res,
        "note": "Explicitly includes 1 spectator H2O on Mg2+ (total 12 / 11 atoms). Bare continuum OH- lacks explicit H2O shell, so focus on the differential ddE and delta_pKa shift rather than absolute pKa.",
    }


def save_output(payload: Dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(OUTPUT_JSON)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-budget-s", type=float, default=260.0)
    parser.add_argument("--skip-metal", action="store_true")
    parser.add_argument("--run-tz", action="store_true", help="Also run MP2/CCSD(T) cc-pVTZ on tiny HCN hydrolysis species.")
    args = parser.parse_args()

    t_start = time.time()
    wanted = ["H2O", "HCN", "CH2O", "HCOOH", "HN_CHOH", "CH3OH", "HOCH2CN", "glycolaldehyde", "glycolaldehyde_enolate_SVPD", "OH_minus_SVPD"]
    loaded = _load_relaxed_species(wanted)
    print(f"[LOAD] Found {len(loaded)} species: {sorted(loaded.keys())}", flush=True)

    rxn_defs = [
        {"id": "R_hcn_hydrolysis_step1", "label": "HCN + H2O -> HN=CHOH", "stoich": {"HCN": -1, "H2O": -1, "HN_CHOH": 1}},
        {"id": "R_cannizzaro_neutral", "label": "2 CH2O + H2O -> HCOOH + CH3OH", "stoich": {"CH2O": -2, "H2O": -1, "HCOOH": 1, "CH3OH": 1}},
        {"id": "R_strecker_uncat", "label": "CH2O + HCN -> HOCH2CN", "stoich": {"CH2O": -1, "HCN": -1, "HOCH2CN": 1}},
    ]

    wf_targets = ["H2O", "HCN", "CH2O", "HCOOH", "HN_CHOH", "CH3OH", "HOCH2CN"]
    tz_targets = {"H2O", "HCN", "HN_CHOH"} if args.run_tz else set()
    species_res: Dict[str, Dict[str, Any]] = {}

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "sprint": 2,
        "expert_id": "quantum_chemist",
        "symmetry_flag": False,
        "core_freezing": "1s frozen for C/N/O (and 1s2s2p for Mg); H all correlated",
        "T1_formula": "Lee & Taylor (1989): ||t1||_F / sqrt(N_corr_elec); threshold < 0.02",
        "species_wavefunctions": species_res,
        "reactions_wavefunction_crosscheck": [],
        "metal_helper_mg2plus": None,
        "total_wall_s": 0.0,
    }

    for nm in wf_targets:
        if nm not in loaded:
            print(f"[SKIP] {nm} not found in valley JSONs.", flush=True)
            continue
        elapsed = time.time() - t_start
        if elapsed > args.time_budget_s - 25.0 and nm == "HOCH2CN":
            print(f"[BUDGET] Skipping bonus {nm} (elapsed={elapsed:.1f}s)", flush=True)
            break
        do_tz = nm in tz_targets and (args.time_budget_s - elapsed) > 90.0
        print(f"[WF] {nm} (n={len(loaded[nm]['symbols'])}, do_tz={do_tz}, elapsed={elapsed:.1f}s)", flush=True)
        r = run_gas_benchmarks_for_species(loaded[nm], run_tz_mp2=do_tz, run_tz_ccsdt=do_tz)
        species_res[nm] = r
        payload["reactions_wavefunction_crosscheck"] = evaluate_wf_reactions(species_res, rxn_defs)
        payload["total_wall_s"] = round(time.time() - t_start, 2)
        save_output(payload)
        print(
            f"[DONE-WF] {nm}: CCSD(T)/DZ={r['energies_ha']['CCSD(T)_cc-pVDZ']:.6f} "
            f"T1={r['diagnostics']['T1_cc-pVDZ']:.5f} (ok={r['diagnostics']['T1_single_ref_ok']}) "
            f"max|t1|={r['diagnostics']['max_abs_t1_cc-pVDZ']:.5f} "
            f"wall={r['total_wall_s']:.1f}s",
            flush=True,
        )

    time_left = args.time_budget_s - (time.time() - t_start)
    if (not args.skip_metal) and time_left >= 180.0:
        payload["metal_helper_mg2plus"] = run_mg_helper_check(loaded, time_left_s=time_left)
    elif not args.skip_metal:
        payload["metal_helper_mg2plus"] = {"status": "SKIPPED_TIME_BUDGET", "time_left_s": round(time_left, 1)}

    payload["reactions_wavefunction_crosscheck"] = evaluate_wf_reactions(species_res, rxn_defs)
    payload["total_wall_s"] = round(time.time() - t_start, 2)
    save_output(payload)

    print(f"[SUMMARY] wf_species={len(species_res)} rxns={len(payload['reactions_wavefunction_crosscheck'])} total_wall={payload['total_wall_s']:.1f}s", flush=True)
    for rx in payload["reactions_wavefunction_crosscheck"]:
        print(f"  {rx['id']:26s} dE={rx['dE_gas_kcal_mol']} resid={rx['residuals_kcal_mol']} maxT1={rx['max_T1_cc-pVDZ']}", flush=True)
    if payload["metal_helper_mg2plus"]:
        print(f"  METAL: {payload['metal_helper_mg2plus'].get('status')} ddE={payload['metal_helper_mg2plus'].get('ddE_mg_stabilization_kcal_mol')} dpKa={payload['metal_helper_mg2plus'].get('estimated_delta_pKa_298K_elec_only')}", flush=True)


if __name__ == "__main__":
    main()
