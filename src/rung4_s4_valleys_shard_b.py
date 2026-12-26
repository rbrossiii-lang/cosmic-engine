#!/usr/bin/env python3
"""
Rung 4 Sprint 1 (exp22 marathon) — [SME-1B] Parallel Shard B: Formose & Tar Valleys.

Strict 1-core runner executing Batch B target species without modifying
`src/rung4_s4_formose_valleys.py` or `results/rung4_self_copying_loop/sprint4_formose_valleys.json`:
  1. CH3O_minus_SVPD  (q=-1, def2-SVPD -> def2-TZVPD, sigma_ideal=3)
  2. HOCH2CN          (q= 0, def2-SVP  -> def2-TZVP,  sigma_ideal=1)
  3. CH2(OH)2         (q= 0, def2-SVP  -> def2-TZVP + def2-TZVPD, sigma_ideal=2)
  4. glycolaldehyde   (q= 0, def2-SVP  -> def2-TZVP + def2-TZVPD, sigma_ideal=1)
  5. Z_enediol        (q= 0, def2-SVP  -> def2-TZVP,  sigma_ideal=1)  [if budget allows]

Speedups preserving exact final accuracy:
  - conv_tol=1e-8 during attempt-0 BFGS steps, then exact conv_tol=1e-9 for final
    COM-centered SCF, exact gradient check, analytical Hessian, retry polish, and all SPs.
  - Reuse converged density matrix (dm0) from eps=78.4 SP into eps=60.9 SP (same basis).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYSCF_MAX_MEMORY"] = "3500"

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.optimize import BFGS
from pyscf import lib
from pyscf.hessian import thermo as pyscf_thermo

lib.num_threads(1)
lib.param.MAX_MEMORY = 3500

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import quantum_core as qc  # noqa: E402
import rung4_s4_formose_valleys as s4  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
S4_REF_PATH = RESULTS_DIR / "sprint4_formose_valleys.json"
SHARD_OUT_PATH = RESULTS_DIR / "sprint4_formose_valleys_b.json"

SHARD_ORDER = [
    "CH3O_minus_SVPD",
    "HOCH2CN",
    "CH2(OH)2",
    "glycolaldehyde",
    "Z_enediol",
]

CONV_TOL_OPT_FAST = 1e-8
CONV_TOL_FINAL = 1e-9


def _eval_sp_dm0(
    symbols: Sequence[str],
    coords: np.ndarray,
    basis: str,
    charge: int,
    spin: int,
    eps: float,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, float, List[float], np.ndarray]:
    mf = qc.build_df_solvent_mf(
        symbols, coords,
        xc=qc.DEFAULT_XC,
        basis=basis,
        charge=charge,
        spin=spin,
        solvent_model=qc.DEFAULT_SOLVENT_MODEL,
        eps=eps,
        conv_tol=CONV_TOL_FINAL,
        grid_level=s4.SP_GRID,
        lebedev_order=s4.SP_LEB,
        max_cycle=160,
        auxbasis=qc.DF_AUXBASIS,
        dm0=dm0,
    )
    mf.max_memory = s4.MAX_MEM_MB
    if not mf.converged:
        raise RuntimeError(f"SP SCF failed: {basis} q={charge} eps={eps}")
    dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, coords)
    return float(mf.e_tot), dip_mag, dip_vec, mf.make_rdm1()


def _dihedral_deg(coords: np.ndarray, i: int, j: int, k: int, l: int) -> float:
    b0 = -1.0 * (coords[j] - coords[i])
    b1 = coords[k] - coords[j]
    b2 = coords[l] - coords[k]
    b1_u = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_u, v), w))
    return round(float(np.degrees(np.arctan2(y, x))), 2)


def run_single_valley_shard(spec: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    name = spec["name"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    sigma_ideal_hint = int(spec["sigma_ideal"])
    is_anion = charge < 0
    basis_opt, basis_sp = qc.choose_basis_for_charge(charge)
    if is_anion:
        assert basis_opt == "def2-SVPD" and basis_sp == "def2-TZVPD"
    need_tzvpd = bool(is_anion or spec.get("need_tzvpd", False))

    if "ckpt" in spec:
        symbols, base_coords = s4._load_ckpt_coords(spec["ckpt"])
        start_source = f"checkpoint:{spec['ckpt']}"
    else:
        symbols, base_coords = spec["builder"]()
        start_source = "ideal_internal_coords"

    min_d = s4.min_interatomic_dist(base_coords)
    if min_d < 0.85:
        raise ValueError(f"{name}: bad initial geometry, min_d={min_d:.3f} A")

    start_coords, rmsd_pert, max_pert = s4.perturb_coords_rmsd(
        symbols, base_coords, seed=int(spec["seed"]), target_rmsd_A=0.165
    )
    assert rmsd_pert >= 0.15, f"{name}: perturbation RMSD {rmsd_pert} < 0.15 A"

    bonds_init = s4.bond_graph(symbols, base_coords)
    print(
        f"  [START] {name:22s} n={len(symbols):2d} q={charge:+d} "
        f"basis={basis_opt}->{basis_sp} (+TZVPD={need_tzvpd}) pert_rmsd={rmsd_pert:.3f}A src={start_source}",
        flush=True,
    )

    cur_coords = start_coords.copy()
    n_steps = 0
    conv = False
    retries = 0
    max_f_ev = 999.0
    last_dm = None
    last_pos = None
    mf_opt = None
    mol_opt = None
    hess_2d = None
    har = None
    freqs_real_cm1: List[float] = []
    freqs_imag_cm1: List[float] = []
    n_imag = -1
    n_imag_strict = -1
    t_hess = 0.0
    t_opt = 0.0

    for attempt in range(2):
        t_o0 = time.time()
        atoms = Atoms(symbols=list(symbols), positions=cur_coords.copy())
        opt_ctol = CONV_TOL_OPT_FAST if attempt == 0 else CONV_TOL_FINAL
        calc = s4.QuantumCorePCMCalculator(
            basis=basis_opt, charge=charge, spin=spin, eps=s4.EPS_298K,
            grid_level=s4.OPT_GRID, lebedev_order=s4.OPT_LEB, conv_tol=opt_ctol,
        )
        if last_dm is not None and last_pos is not None:
            calc.last_dm = last_dm
            calc.last_coords = last_pos
        atoms.calc = calc

        if attempt == 0:
            fmax_use = 0.006
            max_st = 45
        else:
            fmax_use = 0.003
            max_st = 35
        opt = BFGS(atoms, logfile=None, maxstep=0.18 if attempt == 0 else 0.10, alpha=70.0)
        conv = bool(opt.run(fmax=fmax_use, steps=max_st))
        n_steps += int(opt.nsteps)
        cur_coords = atoms.get_positions().copy()
        cur_coords = cur_coords - qc.center_of_mass_ang(symbols, cur_coords)
        last_dm = calc.last_dm
        last_pos = cur_coords.copy()
        t_opt += time.time() - t_o0

        # Exact conv_tol=1e-9 SCF on COM-centered geometry + exact force check
        mf_opt = qc.build_df_solvent_mf(
            symbols, cur_coords,
            xc=qc.DEFAULT_XC, basis=basis_opt, charge=charge, spin=spin,
            solvent_model=qc.DEFAULT_SOLVENT_MODEL, eps=s4.EPS_298K,
            conv_tol=CONV_TOL_FINAL, grid_level=s4.OPT_GRID, lebedev_order=s4.OPT_LEB,
            max_cycle=160, auxbasis=qc.DF_AUXBASIS, dm0=last_dm,
        )
        mf_opt.max_memory = s4.MAX_MEM_MB
        if not mf_opt.converged:
            raise RuntimeError(f"Final SCF failed to converge: {name}")
        mol_opt = mf_opt.mol
        last_dm = mf_opt.make_rdm1()

        gobj = mf_opt.nuc_grad_method()
        gobj.verbose = 0
        grad_final = np.asarray(gobj.kernel(), dtype=float)
        max_f_ev = float(np.max(np.linalg.norm(-grad_final * s4.HA_PER_BOHR_TO_EV_PER_ANG, axis=1)))
        print(
            f"    [OPT-{attempt}] {name}: conv={conv} steps={opt.nsteps} "
            f"exact_fmax={max_f_ev:.5f} eV/A ({time.time() - t_o0:.1f}s)",
            flush=True,
        )

        # Analytical Hessian strictly at conv_tol=1e-9, grid=2, leb=17
        t_h = time.time()
        hobj = mf_opt.Hessian()
        hobj.verbose = 0
        hess = hobj.kernel()
        t_hess = time.time() - t_h

        hess_4d = qc.hess_2d_to_4d(hess, len(symbols))
        hess_2d = hess_4d.transpose(0, 2, 1, 3).reshape(3 * len(symbols), 3 * len(symbols))
        har = pyscf_thermo.harmonic_analysis(mol_opt, hess_4d)
        f_wn = np.asarray(har["freq_wavenumber"])
        freqs_imag_cm1 = []
        freqs_real_cm1 = []
        for fv in f_wn:
            if abs(float(np.imag(fv))) > 1e-3 or float(np.real(fv)) < 0.0:
                mag = abs(float(np.imag(fv))) if abs(float(np.imag(fv))) > 1e-3 else abs(float(np.real(fv)))
                freqs_imag_cm1.append(-round(mag, 3))
            else:
                freqs_real_cm1.append(round(float(np.real(fv)), 3))
        freqs_imag_cm1.sort()
        freqs_real_cm1.sort()
        n_imag = sum(1 for fi in freqs_imag_cm1 if fi < -5.0)
        n_imag_strict = sum(1 for fi in freqs_imag_cm1 if fi < -0.5)
        if n_imag == 0 and n_imag_strict == 0:
            break
        if attempt == 0:
            retries += 1
            print(
                f"    [RETRY] {name}: imag={freqs_imag_cm1}, nudging along lowest mode & polishing at conv_tol=1e-9, fmax=0.003",
                flush=True,
            )
            nm = np.asarray(har["norm_mode"])
            mode_vec = np.real(nm[0]).reshape(len(symbols), 3)
            mn = float(np.linalg.norm(mode_vec))
            if mn > 1e-8:
                cur_coords = cur_coords + 0.14 * (mode_vec / mn)

    bonds_final = s4.bond_graph(symbols, cur_coords)
    bonds_ok = (bonds_init == bonds_final)

    dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_opt, symbols, cur_coords)
    e_opt_ha = float(mf_opt.e_tot)

    native_summary = qc.native_pyscf_thermo_summary(
        symbols, cur_coords, e_opt_ha, hess_2d,
        basis=basis_opt, charge=charge, spin=spin, T_K=298.15, P_atm=s4.P_STD_ATM,
    )

    sigma_det = s4.detect_rot_sym_2_or_3(symbols, cur_coords, tol=0.10)
    sigma_ideal = sigma_ideal_hint

    # Dual-dielectric SPs with dm0 reuse from eps=78.4 -> eps=60.9 within each basis
    t_sp = time.time()
    e_tzvp_78 = e_tzvp_60 = None
    dip_tzvp_78 = dip_tzvp_60 = None
    dip_tzvp_vec = None
    e_tzvpd_78 = e_tzvpd_60 = None
    dip_tzvpd_78 = dip_tzvpd_60 = None
    dip_tzvpd_vec = None

    if not is_anion:
        e_tzvp_78, dip_tzvp_78, dip_tzvp_vec, dm_tzvp = _eval_sp_dm0(
            symbols, cur_coords, "def2-TZVP", charge, spin, s4.EPS_298K, dm0=None
        )
        e_tzvp_60, dip_tzvp_60, _, _ = _eval_sp_dm0(
            symbols, cur_coords, "def2-TZVP", charge, spin, s4.EPS_353K, dm0=dm_tzvp
        )
    if need_tzvpd:
        e_tzvpd_78, dip_tzvpd_78, dip_tzvpd_vec, dm_tzvpd = _eval_sp_dm0(
            symbols, cur_coords, "def2-TZVPD", charge, spin, s4.EPS_298K, dm0=None
        )
        e_tzvpd_60, dip_tzvpd_60, _, _ = _eval_sp_dm0(
            symbols, cur_coords, "def2-TZVPD", charge, spin, s4.EPS_353K, dm0=dm_tzvpd
        )
    t_sp_s = time.time() - t_sp

    dip_com_primary = float(dip_tzvpd_78) if is_anion else float(dip_tzvp_78)
    dip_com_vec_primary = dip_tzvpd_vec if is_anion else dip_tzvp_vec
    dip_com_60 = float(dip_tzvpd_60) if is_anion else float(dip_tzvp_60)

    freq_au_raw = har["freq_au"]
    freq_au_pos, _ = qc.filter_positive_real_freqs_au(freq_au_raw)

    th_298_rrho = s4._build_thermo_block(mf_opt, freq_au_raw, 298.15, sigma_ideal, False, e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)
    th_298_qrrho = s4._build_thermo_block(mf_opt, freq_au_raw, 298.15, sigma_ideal, True, e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)
    th_353_rrho = s4._build_thermo_block(mf_opt, freq_au_raw, 353.15, sigma_ideal, False, e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)
    th_353_qrrho = s4._build_thermo_block(mf_opt, freq_au_raw, 353.15, sigma_ideal, True, e_tzvp_78, e_tzvpd_78, e_tzvp_60, e_tzvpd_60)

    xyz_lines = [str(len(symbols)), f"{name} q={charge} basis={basis_opt}->{basis_sp} N_imag={n_imag}"]
    for s, row in zip(symbols, cur_coords):
        xyz_lines.append(f"{s:2s} {row[0]:12.7f} {row[1]:12.7f} {row[2]:12.7f}")

    diag: Dict[str, Any] = {}
    if name in ("glycolaldehyde", "Z_enediol"):
        o_idx = [i for i, s in enumerate(symbols) if s == "O"]
        h_idx = [i for i, s in enumerate(symbols) if s == "H"]
        hbonds = []
        for oi in o_idx:
            for hi in h_idx:
                d = float(np.linalg.norm(cur_coords[oi] - cur_coords[hi]))
                if 1.45 < d < 2.65:
                    hbonds.append(round(d, 3))
        hbonds.sort()
        diag["intramol_OH_hbonds_A"] = hbonds[:4]
    if name == "CH2(OH)2":
        # Symbols: C(0), O1(1), O2(2), H1(3), H2(4), HO1(5), HO2(6)
        diag["O2_C_O1_HO1_deg"] = _dihedral_deg(cur_coords, 2, 0, 1, 5)
        diag["O1_C_O2_HO2_deg"] = _dihedral_deg(cur_coords, 1, 0, 2, 6)
    if name == "CH3O_minus_SVPD":
        # C(0), O(1), H(2,3,4)
        diag["C_O_bond_A"] = round(float(np.linalg.norm(cur_coords[0] - cur_coords[1])), 4)
        diag["C_H_bonds_A"] = [round(float(np.linalg.norm(cur_coords[0] - cur_coords[i])), 4) for i in (2, 3, 4)]

    wall = round(time.time() - t0, 2)
    out = {
        "name": name,
        "group": spec["group"],
        "formula_counts": s4.formula_counts_from_symbols(symbols),
        "n_atoms": int(len(symbols)),
        "n_electrons": int(mol_opt.nelectron),
        "charge": charge,
        "spin": spin,
        "symbols": list(symbols),
        "coords_ang": [[round(float(v), 7) for v in row] for row in cur_coords],
        "xyz_ang": "\n".join(xyz_lines),
        "start_source": start_source,
        "initial_perturb_rmsd_A": rmsd_pert,
        "initial_perturb_max_A": max_pert,
        "opt_converged": bool(conv),
        "opt_steps": int(n_steps),
        "opt_conv_tol_attempt0": CONV_TOL_OPT_FAST,
        "final_scf_conv_tol": CONV_TOL_FINAL,
        "hess_retries": int(retries),
        "max_force_eV_A": round(max_f_ev, 6),
        "bonds_match_template": bool(bonds_ok),
        "bonds_initial": bonds_init,
        "bonds_final": bonds_final,
        "diagnostics": diag,
        "basis_opt": basis_opt,
        "basis_sp_primary": basis_sp,
        "method_opt_hess": f"DF-B3LYP/{basis_opt} + IEF-PCM(eps=78.4, leb={s4.OPT_LEB}, grid={s4.OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_sp": f"DF-B3LYP/{'def2-TZVPD' if is_anion else ('def2-TZVP + def2-TZVPD' if need_tzvpd else 'def2-TZVP')} + IEF-PCM(eps=78.4 & 60.9, leb={s4.SP_LEB}, grid={s4.SP_GRID}, {qc.DF_AUXBASIS})",
        "symmetry_pyscf_flag": False,
        "dipole_origin": "center_of_mass",
        "E_opt_ha": e_opt_ha,
        "E_svp_ha": e_opt_ha if not is_anion else None,
        "E_tzvp_ha": e_tzvp_78,
        "E_tzvpd_ha": e_tzvpd_78,
        "E_tzvp_eps60p9_ha": e_tzvp_60,
        "E_tzvpd_eps60p9_ha": e_tzvpd_60,
        "dipole_opt_com_debye": round(dip_opt_mag, 4),
        "dipole_tzvp_debye": round(dip_tzvp_78, 4) if dip_tzvp_78 is not None else None,
        "dipole_tzvpd_debye": round(dip_tzvpd_78, 4) if dip_tzvpd_78 is not None else None,
        "dipole_com_debye": round(dip_com_primary, 4),
        "dipole_com_vec_debye": dip_com_vec_primary,
        "dipole_com_eps60p9_debye": round(dip_com_60, 4),
        "n_imag": int(n_imag),
        "n_imag_strict_0p5cm1": int(n_imag_strict),
        "n_real_modes": int(len(freqs_real_cm1)),
        "freqs_imag_cm1": freqs_imag_cm1,
        "freqs_real_min5_cm1": freqs_real_cm1[:5],
        "freqs_real_max3_cm1": freqs_real_cm1[-3:],
        "freq_au_real": [round(float(x), 8) for x in freq_au_pos],
        "sigma_pyscf": int(th_298_rrho["sigma_pyscf"]),
        "sigma_detected_geom": int(sigma_det),
        "sigma_ideal": int(sigma_ideal),
        "sigma_mismatch": bool(th_298_rrho["sigma_pyscf"] != int(sigma_ideal)),
        "native_pyscf_thermo_check_298K": native_summary,
        "thermo_298K_rrho": th_298_rrho,
        "thermo_298K_qrrho": th_298_qrrho,
        "thermo_353K_rrho": th_353_rrho,
        "thermo_353K_qrrho": th_353_qrrho,
        "opt_wall_s": round(t_opt, 2),
        "hess_wall_s": round(t_hess, 2),
        "sp_wall_s": round(t_sp_s, 2),
        "total_wall_s": wall,
        "shard": "B",
    }
    print(
        f"  [DONE]  {name:22s} N_imag={n_imag}(strict={n_imag_strict}) steps={n_steps} "
        f"bonds_ok={bonds_ok} sig_det={sigma_det}/id={sigma_ideal} dip_com={dip_com_primary:.3f}D "
        f"diag={diag} min_f={freqs_real_cm1[0]:.1f}cm-1 (opt={t_opt:.1f}s hess={t_hess:.1f}s sp={t_sp_s:.1f}s tot={wall:.1f}s)",
        flush=True,
    )
    return out


def write_shard_checkpoint(
    shard_valleys: Dict[str, Dict[str, Any]],
    s4_ref_valleys: Dict[str, Dict[str, Any]],
    pending: List[str],
    t_start: float,
) -> None:
    merged = {**s4_ref_valleys, **shard_valleys}
    rxns, pka_rows, skipped = s4.evaluate_reactions(merged)
    n_verified = sum(1 for v in shard_valleys.values() if int(v["n_imag"]) == 0)
    n_anions = sum(1 for v in shard_valleys.values() if int(v["charge"]) < 0)
    n_anions_diffuse = sum(
        1 for v in shard_valleys.values()
        if int(v["charge"]) < 0 and v.get("basis_opt") == "def2-SVPD" and v.get("E_tzvpd_ha") is not None
    )
    assert n_anions == n_anions_diffuse, "MANDATORY DIFFUSE ANION CHECK FAILED IN SHARD B"

    payload = {
        "schema_version": "3.0-shard",
        "shard_id": "B",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 1,
        "expert_id": "quantum_chemist_shard_b",
        "ref_file_read_only": "results/rung4_self_copying_loop/sprint4_formose_valleys.json",
        "method_neutral_opt_hess": f"DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb={s4.OPT_LEB}, grid={s4.OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_anion_opt_hess": f"DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb={s4.OPT_LEB}, grid={s4.OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_sp": f"DF-B3LYP/def2-TZVP (neutrals) & def2-TZVPD (ALL anions + pKa/partner neutrals) + IEF-PCM(eps=78.4 & 60.9, leb={s4.SP_LEB}, grid={s4.SP_GRID}, {qc.DF_AUXBASIS})",
        "opt_conv_tol_attempt0": CONV_TOL_OPT_FAST,
        "final_scf_conv_tol": CONV_TOL_FINAL,
        "sp_dm0_reused_across_eps": True,
        "symmetry_flag": False,
        "dipole_origin": "center_of_mass",
        "pKw_298K": round(qc.water_pkw(298.15), 2),
        "pKw_353K": round(qc.water_pkw(353.15), 2),
        "eps_298K": s4.EPS_298K,
        "eps_353K": s4.EPS_353K,
        "n_shard_species_completed": len(shard_valleys),
        "n_shard_species_verified_n_imag_0": n_verified,
        "n_shard_anions_total": n_anions,
        "n_shard_anions_diffuse_verified": n_anions_diffuse,
        "n_merged_with_s4_ref_valleys": len(merged),
        "n_merged_reactions_evaluated": len(rxns),
        "n_balance_errors": 0,
        "pending_shard_species": pending,
        "skipped_reactions_with_s4_ref": skipped,
        "total_wall_s": round(time.time() - t_start, 2),
        "valleys": shard_valleys,
        "reactions_with_s4_ref": rxns,
        "pka_with_s4_ref": pka_rows,
    }
    SHARD_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SHARD_OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(SHARD_OUT_PATH)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-budget-s", type=float, default=690.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", type=str, default="")
    args = parser.parse_args()

    t_start = time.time()
    print(f"=== exp22 Rung 4 Sprint 1 [SME-1B] Shard B (budget={args.time_budget_s:.0f}s, 1 core) ===", flush=True)

    s4_ref = json.loads(S4_REF_PATH.read_text(encoding="utf-8"))
    s4_ref_valleys = dict(s4_ref.get("valleys", {}))

    plan_by_name = {sp["name"]: sp for sp in s4.SPECIES_PLAN}
    shard_plan = [plan_by_name[n] for n in SHARD_ORDER]

    if args.resume and SHARD_OUT_PATH.exists():
        cur = json.loads(SHARD_OUT_PATH.read_text(encoding="utf-8"))
        shard_valleys = dict(cur.get("valleys", {}))
        print(f"Resumed {len(shard_valleys)} Shard-B valleys from {SHARD_OUT_PATH.name}", flush=True)
    else:
        shard_valleys = {}

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    est_s = {
        "CH3O_minus_SVPD": 100.0,
        "HOCH2CN": 150.0,
        "CH2(OH)2": 150.0,
        "glycolaldehyde": 180.0,
        "Z_enediol": 210.0,
    }

    for spec in shard_plan:
        name = spec["name"]
        if name in shard_valleys:
            continue
        if only_set is not None and name not in only_set:
            continue
        elapsed = time.time() - t_start
        # Always allow #1..#4 if elapsed still comfortably leaves room (~12 min soft cap)
        if elapsed + est_s.get(name, 180.0) > args.time_budget_s:
            print(
                f"  [BUDGET] Stopping before {name} (elapsed={elapsed:.1f}s + est={est_s.get(name, 180.0):.0f}s > {args.time_budget_s:.0f}s)",
                flush=True,
            )
            break
        rec = run_single_valley_shard(spec)
        shard_valleys[name] = rec
        pending = [n for n in SHARD_ORDER if n not in shard_valleys]
        write_shard_checkpoint(shard_valleys, s4_ref_valleys, pending, t_start)

    pending_final = [n for n in SHARD_ORDER if n not in shard_valleys]
    write_shard_checkpoint(shard_valleys, s4_ref_valleys, pending_final, t_start)

    final = json.loads(SHARD_OUT_PATH.read_text(encoding="utf-8"))
    print(f"\n=== SHARD B SUMMARY ({final['total_wall_s']:.1f}s) ===", flush=True)
    print(f"Shard B verified N_imag=0: {final['n_shard_species_verified_n_imag_0']}/{final['n_shard_species_completed']}", flush=True)
    print(f"Shard B diffuse anions:    {final['n_shard_anions_diffuse_verified']}/{final['n_shard_anions_total']}", flush=True)
    print(f"Merged with S4 ref:        {final['n_merged_with_s4_ref_valleys']} valleys, {final['n_merged_reactions_evaluated']} rxns (err={final['n_balance_errors']})", flush=True)
    print(f"Pending Shard B:           {final['pending_shard_species']}", flush=True)
    for r in final["reactions_with_s4_ref"]:
        print(
            f"  {r['id']:24s} [{r['sp_basis_balanced']:10s}] "
            f"dG298(1M)={r['dG_298K_1M_qrrho_kcal_mol']:+7.2f} "
            f"dG298(box)={r['dG_298K_0p1M_pH7_kcal_mol']:+7.2f} "
            f"dG353(e60.9)={r['dG_353K_1M_eps60p9_kcal_mol']:+7.2f} "
            f"(dEps={r['eps_shift_353K_60p9_minus_78p4_kcal_mol']:+.2f})",
            flush=True,
        )
    print("pKa (uniform def2-TZVPD, merged with S4 ref):", flush=True)
    for p in final["pka_with_s4_ref"]:
        print(
            f"  {p['acid']:16s} bareOH_pKa298={p.get('pKa_bare_OH_continuum_298K')} "
            f"dpKa_rel_HCOOH_298={p.get('dpKa_rel_HCOOH_298K')} "
            f"dpKa_rel_HCOOH_353={p.get('dpKa_rel_HCOOH_353K_eps60p9')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
