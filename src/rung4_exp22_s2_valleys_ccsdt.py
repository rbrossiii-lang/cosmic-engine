#!/usr/bin/env python3
"""
Rung 4 exp22 Sprint #2 — [SME-1] High-ROI Missing Valleys (def2-SVPD/TZVPD Anions
+ Strecker/Enediol Neutrals) & Independent CCSD(T)/cc-pVDZ Cross-Checks.

100% first-principles PySCF + ASE quantum chemistry from bare nuclear charges and
3D coordinates (symmetry=False, zero FixAtoms, zero empirical force fields, zero
biology lookup tables, zero hardcoded machine paths).

CPU / Environment Discipline:
  - Strictly single-threaded worker: OMP/OPENBLAS/MKL/NUMEXPR=1, pyscf.lib.num_threads(1)
  - Density-fitted B3LYP with explicit auxbasis="def2-universal-jkfit"
  - Grids: treutler_ahlrichs radial + stratmann Becke scheme
      * Opt + analytical Hessian: grid_level=2, IEF-PCM(eps=78.4, lebedev_order=17)
        (intermediate BFGS conv_tol=1e-8; final opt point & Hessian conv_tol=1e-9)
      * Single-point upgrades:    grid_level=3, IEF-PCM(eps=78.4, lebedev_order=17, conv_tol=1e-9)
      * 353.15 K dielectric SP:   grid_level=3, IEF-PCM(eps=60.9, lebedev_order=17, conv_tol=1e-9)
  - Optional neutral Stage-1 preconditioner: gas-phase HF/3-21G (symmetry=False,
    unpinned) ONLY on fresh 0.16-0.21 A 3D-perturbed neutrals, followed by full
    DF-B3LYP/def2-SVP + IEF-PCM BFGS relaxation and analytical Hessian (N_imag=0).
    Anions NEVER use HF/3-21G or non-diffuse bases.
  - Basis completeness gate (locked_rubric.json):
      * ALL anions (q < 0): def2-SVPD opt/Hess + def2-TZVPD SP
      * Neutrals: def2-SVP opt/Hess + def2-TZVP SP (+ def2-TZVPD SP on anion partners)
  - Independent wavefunction cross-checks:
      * Gas-phase frozen-core CCSD(T)/cc-pVDZ (+ RHF, MP2, CCSD, exact-JK B3LYP/cc-pVDZ
        and B3LYP/def2-TZVP at grid=3, matching sprint2_ccsdt_and_metal.json) on relaxed
        PCM geometries. Reports Lee-Taylor T1, native PySCF T1, and max|t1| honestly.
  - Safdi S1 LOW fix:
      * xyz_ang comment line prints E_TZVP=null / E_TZVPD=null (never 0.0) when uncomputed.
  - Outputs (NEVER overwrites exp22_s1_*, sprint1_*, sprint2_*, or sprint3_*):
      * results/rung4_self_copying_loop/exp22_s2_valleys_and_ccsdt.json
      * results/rung4_self_copying_loop/expert_board/exp22_s2_quantum_chemist.json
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
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.optimize import BFGS
from pyscf import dft, gto, lib, scf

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
    covalent_bond_signature,
    dihedral_deg,
)
from rung4_ccsdt_and_metal import (  # noqa: E402
    _frozen_core_count,
    run_gas_benchmarks_for_species,
)
from rung4_exp22_valleys import (  # noqa: E402
    StratmannDFPCMCalculator,
    _make_ch3o_minus,
    build_df_pcm_mf_stratmann,
    ensure_hessian_4d,
)
from rung4_formose_valleys import (  # noqa: E402
    BULK_WATER_M,
    DF_AUXBASIS,
    EPS_WATER_298,
    EPS_WATER_353_NOTE,
    OPT_GRID_LEVEL,
    OPT_LEBEDEV_ORDER,
    PKW_298,
    PKW_353,
    SP_GRID_LEVEL,
    SP_LEBEDEV_ORDER,
    _make_ethenediol_z,
    _make_glyceraldehyde,
    _make_glycolaldehyde_enolate,
    _make_hoch2cn,
    _make_methylglyoxal,
    center_at_com,
    check_spin_conservation,
    extract_native_thermo,
    oh_conc_M,
    perturb_coords_3d,
)
from pyscf.hessian import thermo  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
BOARD_DIR = RESULTS_DIR / "expert_board"

SPRINT2_VALLEYS_JSON = RESULTS_DIR / "sprint2_formose_valleys.json"
SPRINT2_CCSDT_JSON = RESULTS_DIR / "sprint2_ccsdt_and_metal.json"
EXP22_S1_JSON = RESULTS_DIR / "exp22_s1_valleys.json"
TS_R08W1_JSON = RESULTS_DIR / "sprint3_ts_r08w1.json"

OUTPUT_JSON = RESULTS_DIR / "exp22_s2_valleys_and_ccsdt.json"
BOARD_JSON = BOARD_DIR / "exp22_s2_quantum_chemist.json"


def _fmt_opt_ha(val: Optional[float]) -> str:
    return f"{val:.8f}" if val is not None else "null"


class RHF321GCalculator:
    """Fast gas-phase RHF/3-21G preconditioner calculator (neutrals only, symmetry=False)."""

    def __init__(self, charge: int = 0, spin: int = 0):
        self.charge = charge
        self.spin = spin
        self.last_dm: Optional[np.ndarray] = None
        self.last_coords: Optional[np.ndarray] = None

    def attach(self, atoms: Atoms) -> None:
        from ase.calculators.calculator import Calculator, all_changes

        parent = self

        class _ASEWrap(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(
                self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
            ):
                super().calculate(atoms, properties, system_changes)
                syms = self.atoms.get_chemical_symbols()
                pos = self.atoms.get_positions().copy()
                mol = gto.Mole()
                mol.atom = [(str(s), tuple(float(x) for x in xyz)) for s, xyz in zip(syms, pos)]
                mol.unit = "Angstrom"
                mol.basis = "3-21G"
                mol.charge = int(parent.charge)
                mol.spin = int(parent.spin)
                mol.symmetry = False
                mol.verbose = 0
                mol.build()

                mf = scf.RHF(mol) if parent.spin == 0 else scf.UHF(mol)
                mf.conv_tol = 1e-7
                mf.max_cycle = 100
                mf.verbose = 0
                dm0 = None
                if (
                    parent.last_dm is not None
                    and parent.last_coords is not None
                    and parent.last_coords.shape == pos.shape
                    and float(np.max(np.linalg.norm(pos - parent.last_coords, axis=1))) < 0.35
                ):
                    dm0 = parent.last_dm
                if dm0 is not None:
                    mf.kernel(dm0=dm0)
                else:
                    mf.kernel()
                if not mf.converged:
                    mf.level_shift = 0.25
                    mf.damp = 0.3
                    mf.max_cycle = 160
                    mf.kernel()
                if not mf.converged:
                    raise RuntimeError("HF/3-21G preconditioner SCF failed")
                grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
                parent.last_dm = mf.make_rdm1()
                parent.last_coords = pos
                self.results["energy"] = float(mf.e_tot) * HA_TO_EV
                self.results["forces"] = -grad * HA_PER_BOHR_TO_EV_PER_ANG

        atoms.calc = _ASEWrap()


def preopt_neutral_hf321g(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    ideal_bonds: List[Tuple[str, str]],
    name: str,
    charge: int = 0,
    spin: int = 0,
    fmax: float = 0.04,
    steps: int = 30,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run unpinned gas-phase HF/3-21G pre-relaxation on a scrambled neutral molecule."""
    assert charge == 0, "HF/3-21G preconditioner is strictly prohibited for anions!"
    t0 = time.time()
    try:
        atoms = Atoms(symbols=list(symbols), positions=coords_ang.copy())
        calc = RHF321GCalculator(charge=charge, spin=spin)
        calc.attach(atoms)
        opt = BFGS(atoms, logfile=None, maxstep=0.15)
        conv = bool(opt.run(fmax=fmax, steps=steps))
        new_coords = center_at_com(symbols, atoms.get_positions().copy())
        bonds_post = covalent_bond_signature(symbols, new_coords)
        if bonds_post != ideal_bonds:
            return coords_ang.copy(), {
                "used": False,
                "reason": "bond_mismatch_after_hf321g",
                "steps": int(opt.nsteps),
                "wall_s": round(time.time() - t0, 2),
            }
        if name == "Z_enediol":
            dih = abs(dihedral_deg(new_coords, 2, 0, 1, 3))
            if dih > 55.0:
                return coords_ang.copy(), {
                    "used": False,
                    "reason": f"z_isomer_drift_deg_{dih:.1f}",
                    "steps": int(opt.nsteps),
                    "wall_s": round(time.time() - t0, 2),
                }
        return new_coords, {
            "used": True,
            "method": "RHF/3-21G gas (symmetry=False, unpinned)",
            "converged": conv,
            "steps": int(opt.nsteps),
            "fmax_eV_A": fmax,
            "wall_s": round(time.time() - t0, 2),
        }
    except Exception as exc:
        return coords_ang.copy(), {
            "used": False,
            "reason": f"exception:{type(exc).__name__}:{exc}",
            "wall_s": round(time.time() - t0, 2),
        }


def optimize_and_verify_s2(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Unpinned symmetry=False BFGS opt + analytical Hessian (4D) + TZVP/TZVPD SPs."""
    t0 = time.time()
    name = spec["name"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    sigma_ideal = int(spec["sigma_ideal"])
    is_anion = charge < 0
    basis_opt = spec.get("basis_opt", "def2-SVPD" if is_anion else "def2-SVP")
    need_tzvpd = bool(is_anion or spec.get("need_tzvpd", False))

    symbols, ideal_coords = spec["builder"]()
    ideal_bonds = covalent_bond_signature(symbols, ideal_coords)
    warm_source = None
    if spec.get("warm_ckpt") and (CKPT_DIR / spec["warm_ckpt"]).exists():
        ck = json.loads((CKPT_DIR / spec["warm_ckpt"]).read_text(encoding="utf-8"))
        symbols = list(ck["symbols"])
        ideal_coords = center_at_com(symbols, np.asarray(ck["coords_ang"], dtype=float))
        ideal_bonds = covalent_bond_signature(symbols, ideal_coords)
        # Explicit out-of-plane 3D break so planar checkpoint isn't pinned on a mirror ridge
        start_coords, min_disp, max_disp = perturb_coords_3d(
            symbols, ideal_coords, seed=int(spec["seed"]), min_amp_A=0.04, max_amp_A=0.08
        )
        warm_source = f"checkpoint:{spec['warm_ckpt']}+3Dkicks_0.04_0.08A"
    else:
        min_a = float(spec.get("perturb_min_A", 0.16))
        max_a = float(spec.get("perturb_max_A", 0.21))
        start_coords, min_disp, max_disp = perturb_coords_3d(
            symbols, ideal_coords, seed=int(spec["seed"]), min_amp_A=min_a, max_amp_A=max_a
        )

    preopt_info: Dict[str, Any] = {"used": False, "reason": "not_requested_or_anion"}
    cur_coords = start_coords.copy()
    if (not is_anion) and warm_source is None and spec.get("use_hf321g_preopt", True):
        cur_coords, preopt_info = preopt_neutral_hf321g(
            symbols, cur_coords, ideal_bonds, name=name, charge=charge, spin=spin
        )

    n_steps = 0
    conv = False
    n_retries = 0
    mol = None
    mf = None
    har = None
    hess_raw = None
    hess_4d = None
    n_imag = -1
    n_imag_strict = -1
    freqs_real_cm1: List[float] = []
    freqs_imag_cm1: List[float] = []
    max_f_ev = 999.0
    t_hess = 0.0
    last_dm = None
    last_pos = None

    for attempt in range(2):
        atoms = Atoms(symbols=list(symbols), positions=cur_coords.copy())
        # Slightly looser SCF conv_tol=1e-8 during BFGS moves; final point + Hessian use 1e-9
        calc = StratmannDFPCMCalculator(
            basis_opt,
            charge,
            spin,
            EPS_WATER_298,
            lebedev_order=OPT_LEBEDEV_ORDER,
            grid_level=OPT_GRID_LEVEL,
            conv_tol=1e-8 if attempt == 0 else 1e-9,
        )
        if last_dm is not None and last_pos is not None:
            calc.last_dm = last_dm
            calc.last_coords = last_pos
        calc.attach(atoms)

        fmax_use = 0.008 if (attempt == 0 and len(symbols) >= 9) else (0.006 if attempt == 0 else 0.003)
        max_st = 45 if (warm_source is not None or preopt_info.get("used")) else 60
        if attempt == 1:
            max_st = 40
        opt = BFGS(
            atoms,
            logfile=None,
            maxstep=0.14 if (warm_source is not None or preopt_info.get("used")) else (0.16 if attempt == 0 else 0.10),
        )
        conv = bool(opt.run(fmax=fmax_use, steps=max_st))
        n_steps += int(opt.nsteps)
        cur_coords = center_at_com(symbols, atoms.get_positions().copy())

        # Recompute final energy/gradient cleanly at COM-centered coords with conv_tol=1e-9
        mol, mf = build_df_pcm_mf_stratmann(
            symbols,
            cur_coords,
            basis=basis_opt,
            charge=charge,
            spin=spin,
            eps=EPS_WATER_298,
            lebedev_order=OPT_LEBEDEV_ORDER,
            grid_level=OPT_GRID_LEVEL,
            conv_tol=1e-9,
            dm0=calc.last_dm,
        )
        gobj_fin = mf.nuc_grad_method()
        if hasattr(gobj_fin, "grid_response"):
            gobj_fin.grid_response = True
        grad_fin = np.asarray(gobj_fin.kernel(), dtype=float)
        max_f_ev = float(np.max(np.linalg.norm(-grad_fin * HA_PER_BOHR_TO_EV_PER_ANG, axis=1)))
        last_dm = mf.make_rdm1()
        last_pos = cur_coords.copy()

        t_h = time.time()
        hobj = mf.Hessian()
        hobj.verbose = 0
        hess_raw = hobj.kernel()
        hess_4d = ensure_hessian_4d(hess_raw, len(symbols))
        t_hess += time.time() - t_h

        har = thermo.harmonic_analysis(mol, hess_4d)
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
        n_imag_strict = sum(1 for fi in freqs_imag_cm1 if fi < -1.0)
        if n_imag == 0:
            break
        if attempt == 0:
            n_retries += 1
            nm = np.asarray(har["norm_mode"])
            mode0 = np.real(nm[0]).reshape(len(symbols), 3)
            md = float(np.max(np.linalg.norm(mode0, axis=1)))
            cur_coords = cur_coords + mode0 * (0.09 / max(md, 1e-8))
            last_dm = None

    e_opt_ha = float(mf.e_tot)
    dip_opt = float(np.linalg.norm(mf.dip_moment(verbose=0)))

    # Single-point upgrades at grid=3, leb=17, stratmann, jkfit, conv_tol=1e-9
    t_sp = time.time()
    e_tzvp_ha: Optional[float] = None
    dip_tzvp: Optional[float] = None
    if not is_anion:
        _, mf_tzvp = build_df_pcm_mf_stratmann(
            symbols,
            cur_coords,
            basis="def2-TZVP",
            charge=charge,
            spin=spin,
            eps=EPS_WATER_298,
            lebedev_order=SP_LEBEDEV_ORDER,
            grid_level=SP_GRID_LEVEL,
            conv_tol=1e-9,
        )
        e_tzvp_ha = float(mf_tzvp.e_tot)
        dip_tzvp = round(float(np.linalg.norm(mf_tzvp.dip_moment(verbose=0))), 4)

    e_tzvpd_ha: Optional[float] = None
    dip_tzvpd: Optional[float] = None
    if need_tzvpd:
        _, mf_tzvpd = build_df_pcm_mf_stratmann(
            symbols,
            cur_coords,
            basis="def2-TZVPD",
            charge=charge,
            spin=spin,
            eps=EPS_WATER_298,
            lebedev_order=SP_LEBEDEV_ORDER,
            grid_level=SP_GRID_LEVEL,
            conv_tol=1e-9,
        )
        e_tzvpd_ha = float(mf_tzvpd.e_tot)
        dip_tzvpd = round(float(np.linalg.norm(mf_tzvpd.dip_moment(verbose=0))), 4)
    t_sp_s = time.time() - t_sp

    # Filter strictly positive real freq_au before native thermo.thermo()
    freq_au = np.asarray(
        [float(np.real(f)) for f in har["freq_au"] if abs(float(np.imag(f))) < 1e-12 and float(np.real(f)) > 0.0],
        dtype=float,
    )
    th_298_rrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, e_tzvpd_ha, 298.15, sigma_ideal, qrrho=False)
    th_298_qrrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, e_tzvpd_ha, 298.15, sigma_ideal, qrrho=True)
    th_353_rrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, e_tzvpd_ha, 353.15, sigma_ideal, qrrho=False)
    th_353_qrrho = extract_native_thermo(mf, freq_au, e_tzvp_ha, e_tzvpd_ha, 353.15, sigma_ideal, qrrho=True)

    bonds_final = covalent_bond_signature(symbols, cur_coords)

    dihedral_info: Dict[str, float] = {}
    isomer_note = None
    if name == "Z_enediol":
        dih = round(dihedral_deg(cur_coords, 2, 0, 1, 3), 2)
        dihedral_info["O1_C1_C2_O2_deg"] = dih
        isomer_note = "Z" if abs(dih) < 60.0 else f"NON_Z({dih})"
    elif name == "glycolaldehyde_enolate_SVPD":
        if symbols[:4] == ["C", "O", "H", "C"]:
            dih = round(dihedral_deg(cur_coords, 1, 0, 3, 4), 2)
        else:
            dih = round(dihedral_deg(cur_coords, 2, 0, 1, 3), 2)
        dihedral_info["O1_C1_C2_O2_deg"] = dih
        isomer_note = "Z" if abs(dih) < 60.0 else f"NON_Z({dih})"
    elif name == "methylglyoxal":
        dihedral_info["O1_C1_C2_O2_deg"] = round(dihedral_deg(cur_coords, 3, 1, 2, 4), 2)

    # Safdi S1 LOW fix: print "null" (NEVER 0.00000000) in xyz_ang header when uncomputed
    xyz_lines = [
        str(len(symbols)),
        (
            f"{name} q={charge} basis={basis_opt} E_opt={e_opt_ha:.8f} "
            f"E_TZVP={_fmt_opt_ha(e_tzvp_ha)} E_TZVPD={_fmt_opt_ha(e_tzvpd_ha)} N_imag={n_imag}"
        ),
    ]
    for s, row in zip(symbols, cur_coords):
        xyz_lines.append(f"{s:2s} {row[0]:12.7f} {row[1]:12.7f} {row[2]:12.7f}")

    return {
        "name": name,
        "group": spec["group"],
        "formula_counts": dict(sorted(Counter(symbols).items())),
        "n_atoms": len(symbols),
        "n_electrons": int(sum(atomic_numbers[s] for s in symbols) - charge),
        "charge": charge,
        "spin": spin,
        "symbols": list(symbols),
        "coords_ang": [[round(float(v), 7) for v in row] for row in cur_coords],
        "xyz_ang": "\n".join(xyz_lines),
        "dipole_origin": "center_of_mass",
        "warm_start_source": warm_source,
        "preopt_stage1": preopt_info,
        "initial_perturb_range_A": [round(min_disp, 4), round(max_disp, 4)],
        "opt_converged_stage2": conv,
        "opt_steps": [int(preopt_info.get("steps", 0)), n_steps],
        "hess_retries": n_retries,
        "max_force_eV_A": round(max_f_ev, 6),
        "bonds_match_template": bool(ideal_bonds == bonds_final),
        "bonds_initial": [f"{a}-{b}" for a, b in ideal_bonds],
        "bonds_final": [f"{a}-{b}" for a, b in bonds_final],
        "dihedrals_deg": dihedral_info,
        "isomer_check": isomer_note,
        "basis_opt": basis_opt,
        "method_opt_hess": (
            f"DF-B3LYP/{basis_opt} + IEF-PCM(eps={EPS_WATER_298}, leb={OPT_LEBEDEV_ORDER}, "
            f"grid={OPT_GRID_LEVEL}, {DF_AUXBASIS}, treutler_ahlrichs+stratmann)"
        ),
        "method_sp": (
            f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps={EPS_WATER_298}, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, {DF_AUXBASIS}, stratmann)"
            if is_anion
            else (
                f"DF-B3LYP/def2-TZVP (+ def2-TZVPD) + IEF-PCM(eps={EPS_WATER_298}, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, {DF_AUXBASIS}, stratmann)"
                if need_tzvpd
                else f"DF-B3LYP/def2-TZVP + IEF-PCM(eps={EPS_WATER_298}, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, {DF_AUXBASIS}, stratmann)"
            )
        ),
        "symmetry_pyscf_flag": False,
        "hessian_shape_raw": list(np.asarray(hess_raw).shape),
        "hessian_shape_passed_thermo": list(hess_4d.shape),
        "E_opt_ha": e_opt_ha,
        "E_svp_ha": e_opt_ha if basis_opt == "def2-SVP" else None,
        "E_svpd_ha": e_opt_ha if basis_opt == "def2-SVPD" else None,
        "E_tzvp_ha": e_tzvp_ha,
        "E_tzvpd_ha": e_tzvpd_ha,
        "dipole_opt_debye": round(dip_opt, 4),
        "dipole_tzvp_debye": dip_tzvp,
        "dipole_tzvpd_debye": dip_tzvpd,
        "n_imag": int(n_imag),
        "n_imag_strict_1cm1": int(n_imag_strict),
        "n_real_modes": len(freqs_real_cm1),
        "freqs_imag_cm1": freqs_imag_cm1,
        "freqs_real_min5_cm1": freqs_real_cm1[:5],
        "freqs_real_max3_cm1": freqs_real_cm1[-3:],
        "freq_au_real": [round(float(f), 8) for f in freq_au],
        "sigma_pyscf": int(th_298_rrho["sigma_pyscf"]),
        "sigma_ideal": sigma_ideal,
        "sigma_mismatch": bool(th_298_rrho["sigma_mismatch"]),
        "thermo_298K_rrho": th_298_rrho,
        "thermo_298K_qrrho": th_298_qrrho,
        "thermo_353K_rrho": th_353_rrho,
        "thermo_353K_qrrho": th_353_qrrho,
        "hess_wall_s": round(t_hess, 2),
        "sp_wall_s": round(t_sp_s, 2),
        "total_wall_s": round(time.time() - t0, 2),
    }


def run_eps609_sp(name: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    """Single-point sensitivity at liquid water 353.15 K dielectric (eps=60.9)."""
    t0 = time.time()
    symbols = list(entry["symbols"])
    coords = np.asarray(entry["coords_ang"], dtype=float)
    charge = int(entry["charge"])
    spin = int(entry["spin"])
    basis = "def2-TZVPD" if (charge < 0 or entry.get("E_tzvpd_ha") is not None) else "def2-TZVP"
    e_784 = float(entry["E_tzvpd_ha"] if basis == "def2-TZVPD" else entry["E_tzvp_ha"])
    _, mf = build_df_pcm_mf_stratmann(
        symbols,
        coords,
        basis=basis,
        charge=charge,
        spin=spin,
        eps=EPS_WATER_353_NOTE,
        lebedev_order=SP_LEBEDEV_ORDER,
        grid_level=SP_GRID_LEVEL,
        conv_tol=1e-9,
    )
    e_609 = float(mf.e_tot)
    return {
        "name": name,
        "basis": basis,
        "eps_ref": EPS_WATER_298,
        "eps_353K": EPS_WATER_353_NOTE,
        "E_eps78p4_ha": e_784,
        "E_eps60p9_ha": e_609,
        "dE_60p9_minus_78p4_kcal_mol": round((e_609 - e_784) * HA_TO_KCAL_MOL, 5),
        "wall_s": round(time.time() - t0, 2),
    }


# Missing required valleys (CH2(OH)2, glycolaldehyde, and HCONH2 are already N_imag=0 in exp22_s1_valleys.json)
REQUIRED_VALLEY_QUEUE: List[Dict[str, Any]] = [
    {
        "name": "CH3O_minus_SVPD",
        "group": "tar_cannizzaro",
        "charge": -1,
        "spin": 0,
        "sigma_ideal": 3,
        "basis_opt": "def2-SVPD",
        "builder": _make_ch3o_minus,
        "seed": 601,
        "need_tzvpd": True,
        "use_hf321g_preopt": False,
        "min_budget_s": 55.0,
    },
    {
        "name": "glycolaldehyde_enolate_SVPD",
        "group": "anion_catalyst",
        "charge": -1,
        "spin": 0,
        "sigma_ideal": 1,
        "basis_opt": "def2-SVPD",
        "builder": _make_glycolaldehyde_enolate,
        "warm_ckpt": "monomer_glycolaldehyde_enolate.json",
        "seed": 602,
        "need_tzvpd": True,
        "use_hf321g_preopt": False,
        "min_budget_s": 100.0,
    },
    {
        "name": "HOCH2CN",
        "group": "tar_strecker",
        "charge": 0,
        "spin": 0,
        "sigma_ideal": 1,
        "basis_opt": "def2-SVP",
        "builder": _make_hoch2cn,
        "seed": 603,
        "need_tzvpd": False,
        "use_hf321g_preopt": True,
        "min_budget_s": 70.0,
    },
    {
        "name": "Z_enediol",
        "group": "formose_C2",
        "charge": 0,
        "spin": 0,
        "sigma_ideal": 1,
        "basis_opt": "def2-SVP",
        "builder": _make_ethenediol_z,
        "seed": 604,
        "need_tzvpd": True,
        "perturb_min_A": 0.14,
        "perturb_max_A": 0.19,
        "use_hf321g_preopt": True,
        "min_budget_s": 85.0,
    },
]

OPTIONAL_VALLEY_QUEUE: List[Dict[str, Any]] = [
    {
        "name": "methylglyoxal",
        "group": "tar_dehydration",
        "charge": 0,
        "spin": 0,
        "sigma_ideal": 1,
        "basis_opt": "def2-SVP",
        "builder": _make_methylglyoxal,
        "seed": 605,
        "need_tzvpd": False,
        "use_hf321g_preopt": True,
        "min_budget_s": 130.0,
    },
    {
        "name": "glyceraldehyde",
        "group": "formose_C3",
        "charge": 0,
        "spin": 0,
        "sigma_ideal": 1,
        "basis_opt": "def2-SVP",
        "builder": _make_glyceraldehyde,
        "seed": 606,
        "need_tzvpd": False,
        "use_hf321g_preopt": True,
        "min_budget_s": 210.0,
    },
]

EPS609_TARGETS = [
    "CH2O",
    "H2O",
    "OH_minus_SVPD",
    "CH3O_minus_SVPD",
    "CH2(OH)2",
    "glycolaldehyde",
    "glycolaldehyde_enolate_SVPD",
]

REACTIONS: List[Dict[str, Any]] = [
    {"id": "R_enol_C2_Z", "category": "formose_cycle", "label": "glycolaldehyde -> Z_enediol", "stoich": {"glycolaldehyde": -1, "Z_enediol": 1}},
    {"id": "R_strecker_cyanohydrin", "category": "tar_strecker", "label": "CH2O + HCN -> HOCH2CN", "stoich": {"CH2O": -1, "HCN": -1, "HOCH2CN": 1}},
    {"id": "R_hcn_hydrolysis_step2", "category": "tar_hcn", "label": "HN=CHOH -> HCONH2", "stoich": {"HN_CHOH": -1, "HCONH2": 1}},
    {"id": "R_hcn_hydrolysis_step1", "category": "tar_hcn", "label": "HCN + H2O -> HN=CHOH", "stoich": {"HCN": -1, "H2O": -1, "HN_CHOH": 1}},
    {"id": "R_hcn_hydrolysis_net", "category": "tar_hcn", "label": "HCN + H2O -> HCONH2", "stoich": {"HCN": -1, "H2O": -1, "HCONH2": 1}},
    {"id": "R_hydr_CH2O", "category": "food_mask", "label": "CH2O + H2O -> CH2(OH)2", "stoich": {"CH2O": -1, "H2O": -1, "CH2(OH)2": 1}},
    {"id": "R_deprot_C2", "category": "alkaline_activation", "label": "glycolaldehyde + OH- -> enolate + H2O", "stoich": {"glycolaldehyde": -1, "OH_minus_SVPD": -1, "glycolaldehyde_enolate_SVPD": 1, "H2O": 1}},
    {"id": "R_enolate_prot_Z_enediol", "category": "formose_cycle", "label": "enolate + H2O -> Z_enediol + OH-", "stoich": {"glycolaldehyde_enolate_SVPD": -1, "H2O": -1, "Z_enediol": 1, "OH_minus_SVPD": 1}},
    {"id": "R_deprot_CH3OH", "category": "tar_cannizzaro", "label": "CH3OH + OH- -> CH3O- + H2O", "stoich": {"CH3OH": -1, "OH_minus_SVPD": -1, "CH3O_minus_SVPD": 1, "H2O": 1}},
    {"id": "R_cannizzaro_alkaline", "category": "tar_cannizzaro", "label": "2 CH2O + OH- -> HCOO- + CH3OH", "stoich": {"CH2O": -2, "OH_minus_SVPD": -1, "HCOO_minus_SVPD": 1, "CH3OH": 1}},
    {"id": "R_cannizzaro_alkoxide_int", "category": "tar_cannizzaro", "label": "2 CH2O + OH- -> HCOOH + CH3O-", "stoich": {"CH2O": -2, "OH_minus_SVPD": -1, "HCOOH": 1, "CH3O_minus_SVPD": 1}},
    {"id": "R_cannizzaro_hydride_step", "category": "tar_cannizzaro", "label": "CH2O + CH2(OH)O- -> HCOOH + CH3O-", "stoich": {"CH2O": -1, "CH2(OH)O_minus_SVPD": -1, "HCOOH": 1, "CH3O_minus_SVPD": 1}},
    {"id": "R_cannizzaro_neutral", "category": "tar_cannizzaro", "label": "2 CH2O + H2O -> HCOOH + CH3OH", "stoich": {"CH2O": -2, "H2O": -1, "HCOOH": 1, "CH3OH": 1}},
    {"id": "R_cannizzaro_from_monoanion", "category": "tar_cannizzaro", "label": "CH2O + CH2(OH)O- -> HCOO- + CH3OH", "stoich": {"CH2O": -1, "CH2(OH)O_minus_SVPD": -1, "HCOO_minus_SVPD": 1, "CH3OH": 1}},
    {"id": "R_deprot_CH2(OH)2", "category": "alkaline_activation", "label": "CH2(OH)2 + OH- -> CH2(OH)O- + H2O", "stoich": {"CH2(OH)2": -1, "OH_minus_SVPD": -1, "CH2(OH)O_minus_SVPD": 1, "H2O": 1}},
    {"id": "R_formic_deprot", "category": "tar_cannizzaro", "label": "HCOOH + OH- -> HCOO- + H2O", "stoich": {"HCOOH": -1, "OH_minus_SVPD": -1, "HCOO_minus_SVPD": 1, "H2O": 1}},
    {"id": "F_net_C2_plus_2CH2O", "category": "formose_cycle", "label": "2 CH2O -> glycolaldehyde", "stoich": {"CH2O": -2, "glycolaldehyde": 1}},
    {"id": "F_net_hydrated_CH2(OH)2", "category": "formose_cycle", "label": "2 CH2(OH)2 -> glycolaldehyde + 2 H2O", "stoich": {"CH2(OH)2": -2, "glycolaldehyde": 1, "H2O": 2}},
    {"id": "R_aldol_C2_CH2O", "category": "formose_cycle", "label": "glycolaldehyde + CH2O -> glyceraldehyde", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "glyceraldehyde": 1}},
    {"id": "R_dehydr_gly_methylglyoxal", "category": "tar_dehydration", "label": "glyceraldehyde -> methylglyoxal + H2O", "stoich": {"glyceraldehyde": -1, "methylglyoxal": 1, "H2O": 1}},
    {"id": "R_MGX_from_GA_CH2O", "category": "tar_dehydration", "label": "glycolaldehyde + CH2O -> methylglyoxal + H2O", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "methylglyoxal": 1, "H2O": 1}},
]

CCSDT_REACTIONS: List[Dict[str, Any]] = [
    {"id": "R_hcn_hydrolysis_step2", "kind": "valley", "label": "HN=CHOH -> HCONH2", "stoich": {"HN_CHOH": -1, "HCONH2": 1}},
    {"id": "R_hcn_hydrolysis_net", "kind": "valley", "label": "HCN + H2O -> HCONH2", "stoich": {"HCN": -1, "H2O": -1, "HCONH2": 1}},
    {"id": "R_hydr_CH2O", "kind": "valley", "label": "CH2O + H2O -> CH2(OH)2", "stoich": {"CH2O": -1, "H2O": -1, "CH2(OH)2": 1}},
    {"id": "R_strecker_cyanohydrin", "kind": "valley", "label": "CH2O + HCN -> HOCH2CN", "stoich": {"CH2O": -1, "HCN": -1, "HOCH2CN": 1}},
    {"id": "R_enol_C2_Z", "kind": "valley", "label": "glycolaldehyde -> Z_enediol", "stoich": {"glycolaldehyde": -1, "Z_enediol": 1}},
    {"id": "F_net_C2_plus_2CH2O", "kind": "valley", "label": "2 CH2O -> glycolaldehyde", "stoich": {"CH2O": -2, "glycolaldehyde": 1}},
    {"id": "R_hcn_hydrolysis_step1", "kind": "valley_ref_s2", "label": "HCN + H2O -> HN=CHOH", "stoich": {"HCN": -1, "H2O": -1, "HN_CHOH": 1}},
    {"id": "R_cannizzaro_neutral", "kind": "valley_ref_s2", "label": "2 CH2O + H2O -> HCOOH + CH3OH", "stoich": {"CH2O": -2, "H2O": -1, "HCOOH": 1, "CH3OH": 1}},
    {"id": "TS_R08_w1_barrier_elec", "kind": "ts", "label": "HCN + 2 H2O -> TS_R08_w1", "stoich": {"HCN": -1, "H2O": -2, "TS_R08_w1": 1}},
]


def evaluate_reactions(
    all_valleys: Dict[str, Dict[str, Any]],
    eps609_sp: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    results: List[Dict[str, Any]] = []
    balance_errors = 0

    def _conc_shift_kcal(stoich: Dict[str, int], T_K: float, h2o_M: float, solute_M: float, pH: float) -> float:
        oh_m = oh_conc_M(pH, T_K)
        total = 0.0
        for sp, nu in stoich.items():
            if sp == "H2O":
                c = h2o_M
            elif sp in ("OH_minus", "OH_minus_SVPD"):
                c = oh_m
            else:
                c = solute_M
            total += float(nu) * R_KCAL_MOL_K * T_K * math.log(c)
        return total

    for rxn in REACTIONS:
        stoich = rxn["stoich"]
        if any(sp not in all_valleys for sp in stoich):
            continue
        elem_sum: Counter = Counter()
        q_sum = 0
        all_n_imag_0 = True
        has_anion = False
        for sp, nu in stoich.items():
            v = all_valleys[sp]
            for el, cnt in v["formula_counts"].items():
                elem_sum[el] += nu * cnt
            q_sum += nu * int(v["charge"])
            if v["charge"] != 0 or v.get("basis_opt") == "def2-SVPD":
                has_anion = True
            if int(v["n_imag"]) != 0:
                all_n_imag_0 = False
        atoms_ok = all(val == 0 for val in elem_sum.values())
        charge_ok = (q_sum == 0)
        spin_ok = check_spin_conservation(stoich, all_valleys)
        balanced = bool(atoms_ok and charge_ok and spin_ok)
        if not balanced:
            balance_errors += 1

        all_have_tzvpd = all(all_valleys[sp].get("E_tzvpd_ha") is not None for sp in stoich)
        all_have_tzvp = all(all_valleys[sp].get("E_tzvp_ha") is not None for sp in stoich)
        if has_anion:
            if not all_have_tzvpd:
                raise RuntimeError(f"Unbalanced anion basis in {rxn['id']}: missing def2-TZVPD SP!")
            sp_level = "def2-TZVPD"
            g_key = "G_tzvpd_1M_sigma_ideal_ha"
            g_raw_key = "G_tzvpd_1M_raw_ha"
            e_key = "E_tzvpd_ha"
        elif all_have_tzvp:
            sp_level = "def2-TZVP"
            g_key = "G_tzvp_1M_sigma_ideal_ha"
            g_raw_key = "G_tzvp_1M_raw_ha"
            e_key = "E_tzvp_ha"
        else:
            raise RuntimeError(f"Missing SP energies in {rxn['id']}!")

        def _dG(field_top: str, field_key: str) -> float:
            return (
                sum(float(nu) * float(all_valleys[sp][field_top][field_key]) for sp, nu in stoich.items())
                * HA_TO_KCAL_MOL
            )

        dE_sp = sum(float(nu) * float(all_valleys[sp][e_key]) for sp, nu in stoich.items()) * HA_TO_KCAL_MOL
        dE_tzvpd = (
            sum(float(nu) * float(all_valleys[sp]["E_tzvpd_ha"]) for sp, nu in stoich.items()) * HA_TO_KCAL_MOL
            if all_have_tzvpd
            else None
        )

        dG_rrho_298_raw = _dG("thermo_298K_rrho", g_raw_key)
        dG_rrho_298_sig = _dG("thermo_298K_rrho", g_key)
        dG_qrrho_298_sig = _dG("thermo_298K_qrrho", g_key)
        dG_rrho_353_raw = _dG("thermo_353K_rrho", g_raw_key)
        dG_rrho_353_sig = _dG("thermo_353K_rrho", g_key)
        dG_qrrho_353_sig = _dG("thermo_353K_qrrho", g_key)

        shift_pH7_298 = _conc_shift_kcal(stoich, 298.15, BULK_WATER_M, 0.1, 7.0)
        shift_pH10_298 = _conc_shift_kcal(stoich, 298.15, BULK_WATER_M, 0.1, 10.0)
        shift_pH10_353 = _conc_shift_kcal(stoich, 353.15, BULK_WATER_M, 0.1, 10.0)

        ddE_eps609 = None
        if all(sp in eps609_sp for sp in stoich):
            ddE_eps609 = round(
                sum(float(nu) * float(eps609_sp[sp]["dE_60p9_minus_78p4_kcal_mol"]) for sp, nu in stoich.items()),
                5,
            )

        results.append(
            {
                "id": rxn["id"],
                "category": rxn["category"],
                "label": rxn["label"],
                "stoich": stoich,
                "has_anion": has_anion,
                "sp_basis_balanced": sp_level,
                "balanced": balanced,
                "atoms_ok": atoms_ok,
                "charge_ok": charge_ok,
                "spin_ok": spin_ok,
                "all_endpoints_n_imag_0": all_n_imag_0,
                "dE_sp_kcal_mol": round(dE_sp, 4),
                "dE_tzvpd_kcal_mol": round(dE_tzvpd, 4) if dE_tzvpd is not None else None,
                "dG_rrho_298K_raw_kcal_mol": round(dG_rrho_298_raw, 4),
                "dG_rrho_298K_sigma_ideal_kcal_mol": round(dG_rrho_298_sig, 4),
                "dG_qrrho_298K_sigma_ideal_kcal_mol": round(dG_qrrho_298_sig, 4),
                "dG_rrho_353K_raw_kcal_mol": round(dG_rrho_353_raw, 4),
                "dG_rrho_353K_sigma_ideal_kcal_mol": round(dG_rrho_353_sig, 4),
                "dG_qrrho_353K_sigma_ideal_kcal_mol": round(dG_qrrho_353_sig, 4),
                "dG_box_0p1M_pH7_rrho_298K_kcal_mol": round(dG_rrho_298_sig + shift_pH7_298, 4),
                "dG_box_0p1M_pH10_rrho_298K_kcal_mol": round(dG_rrho_298_sig + shift_pH10_298, 4),
                "dG_box_0p1M_pH10_rrho_353K_kcal_mol": round(dG_rrho_353_sig + shift_pH10_353, 4),
                "ddE_eps60p9_minus_78p4_kcal_mol": ddE_eps609,
            }
        )
    return results, balance_errors


def evaluate_ccsdt_reactions(
    all_wf: Dict[str, Dict[str, Any]],
    pcm_rxn_map: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    methods = ("RHF_cc-pVDZ", "MP2_cc-pVDZ", "CCSD_cc-pVDZ", "CCSD(T)_cc-pVDZ", "B3LYP_cc-pVDZ", "B3LYP_def2-TZVP")
    out: List[Dict[str, Any]] = []
    diffs_new_valley: List[float] = []
    diffs_all_valley: List[float] = []
    diffs_ts: List[float] = []

    for rxn in CCSDT_REACTIONS:
        st = rxn["stoich"]
        if any(sp not in all_wf for sp in st):
            continue
        # Atom & charge conservation check
        el_sum: Counter = Counter()
        q_sum = 0
        for sp, nu in st.items():
            for s in all_wf[sp]["symbols"]:
                el_sum[s] += nu
            q_sum += nu * int(all_wf[sp]["charge"])
        balanced = all(v == 0 for v in el_sum.values()) and q_sum == 0

        dE: Dict[str, float] = {}
        for m in methods:
            if all(m in all_wf[sp]["energies_ha"] for sp in st):
                dE[m] = round(
                    sum(float(nu) * float(all_wf[sp]["energies_ha"][m]) for sp, nu in st.items()) * HA_TO_KCAL_MOL,
                    4,
                )
        ref = dE.get("CCSD(T)_cc-pVDZ")
        resid = {}
        if ref is not None:
            for m, val in dE.items():
                if m != "CCSD(T)_cc-pVDZ":
                    resid[f"{m}_minus_CCSD(T)_cc-pVDZ"] = round(val - ref, 4)

        t1s = {sp: all_wf[sp]["diagnostics"]["T1_cc-pVDZ"] for sp in st}
        max_t1 = max(t1s.values())
        max_abs_t1 = max(all_wf[sp]["diagnostics"]["max_abs_t1_cc-pVDZ"] for sp in st)
        pcm_dE = pcm_rxn_map[rxn["id"]]["dE_sp_kcal_mol"] if rxn["id"] in pcm_rxn_map else None
        if "B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ" in resid:
            err = resid["B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ"]
            if rxn["kind"] == "valley":
                diffs_new_valley.append(abs(err))
                diffs_all_valley.append(abs(err))
            elif rxn["kind"] == "valley_ref_s2":
                diffs_all_valley.append(abs(err))
            elif rxn["kind"] == "ts":
                diffs_ts.append(abs(err))

        out.append(
            {
                "id": rxn["id"],
                "kind": rxn["kind"],
                "label": rxn["label"],
                "stoich": st,
                "balanced": balanced,
                "dE_gas_kcal_mol": dE,
                "residuals_kcal_mol": resid,
                "pcm_dE_B3LYP_def2_TZVP_kcal_mol": pcm_dE,
                "T1_by_species": t1s,
                "max_T1_cc-pVDZ": round(max_t1, 6),
                "max_abs_t1_cc-pVDZ": round(max_abs_t1, 6),
                "T1_preferred_le_0p020": bool(max_t1 <= 0.020),
                "T1_hard_flag_gt_0p025": bool(max_t1 > 0.025),
            }
        )

    summary = {
        "n_new_valley_rxns": len(diffs_new_valley),
        "n_all_valley_rxns": len(diffs_all_valley),
        "n_ts_rxns": len(diffs_ts),
        "mae_new_valley_B3LYP_TZVP_vs_CCSDT_kcal_mol": round(float(np.mean(diffs_new_valley)), 4) if diffs_new_valley else None,
        "mae_all_valley_B3LYP_TZVP_vs_CCSDT_kcal_mol": round(float(np.mean(diffs_all_valley)), 4) if diffs_all_valley else None,
        "mae_ts_B3LYP_TZVP_vs_CCSDT_kcal_mol": round(float(np.mean(diffs_ts)), 4) if diffs_ts else None,
        "note": "Gas-phase single-points on identical relaxed PCM geometries (zero PCM mixing). Exact JK B3LYP/def2-TZVP & cc-pVDZ grid=3 match sprint2_ccsdt_and_metal.json.",
    }
    return out, summary


def make_wf_spec(name: str, entry: Dict[str, Any], source_file: str) -> Dict[str, Any]:
    return {
        "name": name,
        "symbols": list(entry["symbols"]),
        "coords_ang": np.asarray(entry["coords_ang"], dtype=float),
        "charge": int(entry["charge"]),
        "spin": int(entry["spin"]),
        "formula_counts": dict(entry.get("formula_counts", Counter(entry["symbols"]))),
        "n_imag": int(entry.get("n_imag", -1)),
        "source_file": source_file,
        "opt_method": entry.get("method_opt_hess", ""),
    }


def estimate_ccsdt_footprint(symbols: Sequence[str], charge: int = 0) -> Dict[str, Any]:
    mol = gto.Mole(
        atom=[(str(s), (float(i) * 1.4, 0.0, 0.0)) for i, s in enumerate(symbols)],
        basis="cc-pVDZ",
        charge=int(charge),
        spin=0,
        symmetry=False,
        verbose=0,
    ).build()
    nfrz = _frozen_core_count(symbols)
    nocc = mol.nelectron // 2 - nfrz
    nvir = mol.nao - mol.nelectron // 2
    t2_mb = (nocc * nocc * nvir * nvir * 8) / 1e6
    ovvv_mb = (nocc * (nvir ** 3) * 8) / 1e6
    return {
        "n_atoms": len(symbols),
        "n_electrons": int(mol.nelectron),
        "n_ao": int(mol.nao),
        "n_frz": int(nfrz),
        "n_occ_corr": int(nocc),
        "n_vir": int(nvir),
        "t2_MB": round(t2_mb, 2),
        "ovvv_MB": round(ovvv_mb, 2),
    }


def save_checkpoint(
    new_valleys: Dict[str, Dict[str, Any]],
    ref_s2_valleys: Dict[str, Dict[str, Any]],
    ref_s1_valleys: Dict[str, Dict[str, Any]],
    new_wf: Dict[str, Dict[str, Any]],
    ref_wf: Dict[str, Dict[str, Any]],
    eps609_sp: Dict[str, Dict[str, Any]],
    pending: List[str],
    skipped_notes: List[str],
    wall_start: float,
) -> Tuple[List[Dict[str, Any]], int, List[Dict[str, Any]], Dict[str, Any]]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_valleys = dict(ref_s2_valleys)
    all_valleys.update(ref_s1_valleys)
    all_valleys.update(new_valleys)
    rxns, bal_err = evaluate_reactions(all_valleys, eps609_sp)
    pcm_rxn_map = {r["id"]: r for r in rxns}

    all_wf = dict(ref_wf)
    all_wf.update(new_wf)
    wf_rxns, wf_summary = evaluate_ccsdt_reactions(all_wf, pcm_rxn_map)

    n_new_ok = sum(1 for v in new_valleys.values() if int(v["n_imag"]) == 0)
    n_all_ok = sum(1 for v in all_valleys.values() if int(v["n_imag"]) == 0)
    sigma_disc = [
        {"name": k, "sigma_pyscf": v["sigma_pyscf"], "sigma_ideal": v["sigma_ideal"]}
        for k, v in new_valleys.items()
        if v.get("sigma_mismatch")
    ]

    # Verify Safdi S1 LOW fix: no E_TZVP/E_TZVPD=0.0 strings anywhere in new valleys
    zero_string_bugs = [
        k
        for k, v in new_valleys.items()
        if "E_TZVPD=0.0" in v.get("xyz_ang", "") or "E_TZVP=0.0" in v.get("xyz_ang", "")
    ]

    payload = {
        "schema_version": "2.2",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 2,
        "expert_id": "quantum_chemist",
        "reference_sources": {
            "sprint2_valleys": "results/rung4_self_copying_loop/sprint2_formose_valleys.json",
            "exp22_s1_valleys": "results/rung4_self_copying_loop/exp22_s1_valleys.json",
            "sprint2_ccsdt": "results/rung4_self_copying_loop/sprint2_ccsdt_and_metal.json",
            "ts_r08_w1_geom": "results/rung4_self_copying_loop/sprint3_ts_r08w1.json",
        },
        "carried_from_s1_verified_n_imag_0": sorted(ref_s1_valleys.keys()),
        "carried_from_s2_verified_n_imag_0": sorted(ref_s2_valleys.keys()),
        "method_neutral_opt_hess": (
            f"Optional gas RHF/3-21G preopt -> DF-B3LYP/def2-SVP + IEF-PCM(eps={EPS_WATER_298}, "
            f"leb={OPT_LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, {DF_AUXBASIS}, treutler_ahlrichs+stratmann)"
        ),
        "method_anion_opt_hess": (
            f"DF-B3LYP/def2-SVPD + IEF-PCM(eps={EPS_WATER_298}, leb={OPT_LEBEDEV_ORDER}, "
            f"grid={OPT_GRID_LEVEL}, {DF_AUXBASIS}, treutler_ahlrichs+stratmann)"
        ),
        "method_sp": (
            f"DF-B3LYP/def2-TZVP (neutrals) & def2-TZVPD (ALL anions + anion partners) + "
            f"IEF-PCM(eps={EPS_WATER_298}, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, {DF_AUXBASIS}, stratmann)"
        ),
        "method_ccsdt": (
            "Gas-phase frozen-1s-core RHF/MP2/CCSD/CCSD(T)/cc-pVDZ + exact-JK B3LYP/cc-pVDZ & def2-TZVP (grid=3) "
            "on identical relaxed PCM geometries (symmetry=False)."
        ),
        "thermo_engine": "pyscf.hessian.thermo.harmonic_analysis(hess_4d) + pyscf.hessian.thermo.thermo() [freq_au > 0 filtered]",
        "symmetry_flag": False,
        "frozen_atoms": False,
        "dipole_origin": "center_of_mass",
        "pKw_298K": PKW_298,
        "pKw_353K": PKW_353,
        "safdi_s1_low_fix_verified": len(zero_string_bugs) == 0,
        "safdi_s1_zero_string_bugs": zero_string_bugs,
        "declared_assumptions": [
            "Strictly single-threaded PySCF (OMP/OPENBLAS/MKL/NUMEXPR=1, lib.num_threads(1)) with symmetry=False and zero FixAtoms.",
            "CH2(OH)2, glycolaldehyde, and HCONH2 are already N_imag=0 verified in exp22_s1_valleys.json and carried forward without redundant re-optimization.",
            "Neutral fresh-template molecules (HOCH2CN, Z_enediol, methylglyoxal, glyceraldehyde) optionally use gas RHF/3-21G preconditioner (symmetry=False, unpinned) after 0.14-0.21 A 3D scrambling, followed by full DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, grid=2, leb=17, stratmann, jkfit) BFGS and analytical Hessian.",
            "Intermediate BFGS moves use SCF conv_tol=1e-8; final COM-centered opt energy, gradient, analytical Hessian, and all SPs use conv_tol=1e-9.",
            "All anions (CH3O_minus_SVPD, glycolaldehyde_enolate_SVPD) strictly use def2-SVPD opt/Hess + def2-TZVPD SP with no HF/3-21G preopt.",
            "glycolaldehyde_enolate_SVPD warm-starts from verified def2-SVP checkpoint monomer_glycolaldehyde_enolate.json (N_imag=0) with an explicit 0.04-0.08 A 3D out-of-plane kick before def2-SVPD relaxation & Hessian.",
            "stratmann vs original_becke parity verified in Sprint 1 on CH2O def2-TZVP (-3.73e-9 Ha = -2.3e-6 kcal/mol).",
            "Gas-phase CCSD(T)/cc-pVDZ benchmarks match sprint2_ccsdt_and_metal.json exactly (frozen 1s core, Lee-Taylor T1 & max|t1| disclosed).",
            f"IEF-PCM eps={EPS_WATER_298} reused at 353.15 K thermochemistry unless eps={EPS_WATER_353_NOTE} SP sensitivity delta is applied; pKw(353.15 K)={PKW_353}.",
        ],
        "n_new_species_completed": len(new_valleys),
        "n_new_species_verified_n_imag_0": n_new_ok,
        "n_total_combined_valleys_verified_n_imag_0": n_all_ok,
        "n_new_ccsdt_species": len(new_wf),
        "n_reactions_evaluated": len(rxns),
        "n_balance_errors": bal_err,
        "n_eps609_sp_completed": len(eps609_sp),
        "sigma_disclosures_new": sigma_disc,
        "pending_species": pending,
        "skipped_notes": skipped_notes,
        "total_wall_s": round(time.time() - wall_start, 2),
        "valleys": new_valleys,
        "eps609_sensitivity_sp": eps609_sp,
        "reactions": rxns,
        "ccsdt_wavefunctions_new": new_wf,
        "ccsdt_reactions": wf_rxns,
        "ccsdt_summary": wf_summary,
    }
    tmp = OUTPUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(OUTPUT_JSON)
    return rxns, bal_err, wf_rxns, wf_summary


def write_board_brief(
    new_valleys: Dict[str, Dict[str, Any]],
    ref_s2_valleys: Dict[str, Dict[str, Any]],
    ref_s1_valleys: Dict[str, Dict[str, Any]],
    new_wf: Dict[str, Dict[str, Any]],
    eps609_sp: Dict[str, Dict[str, Any]],
    rxns: List[Dict[str, Any]],
    bal_err: int,
    wf_rxns: List[Dict[str, Any]],
    wf_summary: Dict[str, Any],
    pending: List[str],
    skipped_notes: List[str],
) -> None:
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    n_new = len(new_valleys)
    n_new_ok = sum(1 for v in new_valleys.values() if int(v["n_imag"]) == 0)
    n_all_ok = (
        n_new_ok
        + sum(1 for v in ref_s2_valleys.values() if int(v["n_imag"]) == 0)
        + sum(1 for v in ref_s1_valleys.values() if int(v["n_imag"]) == 0)
    )
    non_zero = [
        f"{k}(N_imag={v['n_imag']}, {v['freqs_imag_cm1']})"
        for k, v in new_valleys.items()
        if int(v["n_imag"]) != 0
    ]
    rxn_map = {r["id"]: r for r in rxns}

    done_names = ", ".join(sorted(new_valleys.keys())) if new_valleys else "none"
    key_findings = [
        f"Added {n_new} new Rung 4 valleys ({n_new_ok}/{n_new} verified N_imag=0; {n_all_ok} total combined with Sprint 2 + exp22 S1 incl. CH2(OH)2, glycolaldehyde, HCONH2): {done_names}.",
        f"Evaluated {len(rxns)} balanced PCM reactions with {bal_err} atom/charge/spin errors; Safdi S1 LOW fix applied (E_TZVP/E_TZVPD printed as null in xyz_ang, never 0.0).",
    ]
    for rid in (
        "R_deprot_C2",
        "R_enol_C2_Z",
        "R_enolate_prot_Z_enediol",
        "R_strecker_cyanohydrin",
        "R_hydr_CH2O",
        "R_deprot_CH3OH",
        "R_cannizzaro_alkoxide_int",
        "R_cannizzaro_hydride_step",
        "R_MGX_from_GA_CH2O",
    ):
        if rid in rxn_map:
            r = rxn_map[rid]
            key_findings.append(
                f"{rid} [{r['sp_basis_balanced']}]: dE={r['dE_sp_kcal_mol']:+.2f}, "
                f"dG_298={r['dG_rrho_298K_sigma_ideal_kcal_mol']:+.2f}, "
                f"dG_353={r['dG_rrho_353K_sigma_ideal_kcal_mol']:+.2f} kcal/mol."
            )
    if new_wf:
        wf_list = ", ".join(
            f"{k}(T1={v['diagnostics']['T1_cc-pVDZ']:.4f}, max|t1|={v['diagnostics']['max_abs_t1_cc-pVDZ']:.4f})"
            for k, v in new_wf.items()
        )
        key_findings.append(f"New gas-phase CCSD(T)/cc-pVDZ checks ({len(new_wf)}): {wf_list}.")
    for wr in wf_rxns:
        if wr["kind"] in ("valley", "ts"):
            key_findings.append(
                f"CCSD(T) {wr['id']}: gas CCSD(T)={wr['dE_gas_kcal_mol'].get('CCSD(T)_cc-pVDZ')}, "
                f"gas B3LYP/TZVP={wr['dE_gas_kcal_mol'].get('B3LYP_def2-TZVP')}, "
                f"resid={wr['residuals_kcal_mol'].get('B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ')}, "
                f"PCM B3LYP/TZVP={wr['pcm_dE_B3LYP_def2_TZVP_kcal_mol']} kcal/mol, "
                f"maxT1={wr['max_T1_cc-pVDZ']:.4f}."
            )
    if eps609_sp:
        shifts = ", ".join(f"{k}:{v['dE_60p9_minus_78p4_kcal_mol']:+.3f}" for k, v in eps609_sp.items())
        key_findings.append(f"353.15 K eps=60.9 minus 78.4 SP shifts (kcal/mol): {shifts}.")
    if non_zero:
        key_findings.append(f"Non-zero imag flagged: {', '.join(non_zero)}.")
    if pending:
        key_findings.append(f"Deferred due to wall budget: {', '.join(pending)}.")
    if skipped_notes:
        key_findings.append(f"Notes: {'; '.join(skipped_notes)}.")

    req_done = all(
        name in new_valleys and int(new_valleys[name]["n_imag"]) == 0
        for name in ("CH3O_minus_SVPD", "glycolaldehyde_enolate_SVPD", "HOCH2CN", "Z_enediol")
    )
    hconh2_wf_done = "HCONH2" in new_wf
    verdict = "PASS" if (bal_err == 0 and not non_zero and req_done and hconh2_wf_done) else (
        "PARTIAL_PASS" if (bal_err == 0 and not non_zero) else "WARN"
    )

    brief = {
        "sprint": 2,
        "rung": 4,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "expert_id": "quantum_chemist",
        "verdict": verdict,
        "key_findings": key_findings,
        "quantitative_receipts": {
            "new_species_completed": n_new,
            "new_valleys_verified_n_imag_0": n_new_ok,
            "combined_valleys_verified_n_imag_0": n_all_ok,
            "non_zero_imag_species": non_zero,
            "new_ccsdt_species": sorted(new_wf.keys()),
            "ccsdt_summary": wf_summary,
            "reactions_evaluated": len(rxns),
            "balance_errors": bal_err,
            "eps609_sp_completed": len(eps609_sp),
            "pending_species": pending,
            "key_rxn_dG_rrho_298K_kcal_mol": {
                r["id"]: r["dG_rrho_298K_sigma_ideal_kcal_mol"] for r in rxns
            },
            "key_rxn_dG_rrho_353K_kcal_mol": {
                r["id"]: r["dG_rrho_353K_sigma_ideal_kcal_mol"] for r in rxns
            },
            "artifact_json": "results/rung4_self_copying_loop/exp22_s2_valleys_and_ccsdt.json",
        },
        "declared_assumptions": [
            "Strictly single-threaded PySCF (OMP/OPENBLAS/MKL/NUMEXPR=1, lib.num_threads(1)), symmetry=False, zero FixAtoms.",
            f"DF-B3LYP + auxbasis={DF_AUXBASIS}, treutler_ahlrichs+stratmann; opt/Hess grid={OPT_GRID_LEVEL}, leb={OPT_LEBEDEV_ORDER}; SP grid={SP_GRID_LEVEL}, leb={SP_LEBEDEV_ORDER}.",
            "Anions strictly def2-SVPD opt/Hess + def2-TZVPD SP; no HF/3-21G preopt on anions. Neutral fresh templates use gas RHF/3-21G preconditioner before full PCM DFT BFGS + Hessian.",
            "CH2(OH)2, glycolaldehyde, and HCONH2 reused from verified exp22_s1_valleys.json (N_imag=0).",
            "Gas-phase CCSD(T)/cc-pVDZ (frozen 1s core) evaluated on PCM geometries matching sprint2_ccsdt_and_metal.json.",
            "xyz_ang prints E_TZVP=null/E_TZVPD=null when uncomputed (fixes Safdi S1 LOW note).",
        ],
        "risks_or_tar_warnings": [
            "Bare-anion continuum IEF-PCM omits explicit first-shell H-bonds; pair with explicit-water clusters for pKa/TS kinetics.",
            "Gas-phase TS_R08_w1 CCSD(T) check uses sprint3_ts_r08w1.json geometry (maxF=0.017 eV/A, IRC unverified in S3).",
            "Check T1 > 0.020 / 0.025 carefully before trusting single-reference CCSD(T) on any bond-breaking TS.",
        ],
        "next_sprint_handoff": "Feed verified SVPD/TZVPD anions (enolate, CH3O-), HOCH2CN, Z_enediol, and CCSD(T) MAE/T1 receipts into Rung 4 kinetic ODEs and remaining microsolvated TS/IRC barriers (TS_F1_enol_w1, Cannizzaro hydride TS, methylglyoxal/glyceraldehyde).",
    }
    BOARD_JSON.write_text(json.dumps(brief, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-budget-s", type=float, default=735.0, help="Soft wall-clock budget in seconds.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing exp22_s2_valleys_and_ccsdt.json.")
    parser.add_argument("--skip-optional", action="store_true", help="Skip optional C3 valleys.")
    args = parser.parse_args()

    wall_start = time.time()
    ref_s2_valleys: Dict[str, Dict[str, Any]] = json.loads(SPRINT2_VALLEYS_JSON.read_text(encoding="utf-8"))["valleys"]
    ref_s1_valleys: Dict[str, Dict[str, Any]] = json.loads(EXP22_S1_JSON.read_text(encoding="utf-8"))["valleys"]
    ref_wf: Dict[str, Dict[str, Any]] = json.loads(SPRINT2_CCSDT_JSON.read_text(encoding="utf-8"))["species_wavefunctions"]

    new_valleys: Dict[str, Dict[str, Any]] = {}
    new_wf: Dict[str, Dict[str, Any]] = {}
    eps609_sp: Dict[str, Dict[str, Any]] = {}
    skipped_notes: List[str] = []

    if args.resume and OUTPUT_JSON.exists():
        prev = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        new_valleys = dict(prev.get("valleys", {}))
        new_wf = dict(prev.get("ccsdt_wavefunctions_new", {}))
        eps609_sp = dict(prev.get("eps609_sensitivity_sp", {}))
        skipped_notes = list(prev.get("skipped_notes", []))
        print(f"[RESUME] valleys={len(new_valleys)} wf={len(new_wf)} eps609={len(eps609_sp)}", flush=True)

    all_queue_names = [s["name"] for s in REQUIRED_VALLEY_QUEUE + OPTIONAL_VALLEY_QUEUE]
    pending = [n for n in all_queue_names if n not in new_valleys]

    # Note already-verified CH2(OH)2 carried from S1
    if "CH2(OH)2" in ref_s1_valleys and int(ref_s1_valleys["CH2(OH)2"]["n_imag"]) == 0:
        print("[CARRY-S1] CH2(OH)2 already verified N_imag=0 (def2-TZVP+TZVPD, sigma_ideal=2) in exp22_s1_valleys.json; skipping redundant re-opt.", flush=True)

    # --- Phase 1: Fast CCSD(T)/cc-pVDZ on already-verified S1 valleys (HCONH2 & CH2(OH)2) ---
    for nm in ("HCONH2", "CH2(OH)2"):
        if nm in new_wf or nm not in ref_s1_valleys:
            continue
        rem = args.time_budget_s - (time.time() - wall_start)
        if rem < 35.0:
            skipped_notes.append(f"CCSD(T)_{nm}_skipped_budget")
            continue
        fp = estimate_ccsdt_footprint(ref_s1_valleys[nm]["symbols"], ref_s1_valleys[nm]["charge"])
        print(f"[CCSD(T)] {nm} footprint={fp} elapsed={time.time()-wall_start:.1f}s", flush=True)
        wf_res = run_gas_benchmarks_for_species(make_wf_spec(nm, ref_s1_valleys[nm], "exp22_s1_valleys.json"))
        wf_res["footprint_cc_pVDZ"] = fp
        new_wf[nm] = wf_res
        d = wf_res["diagnostics"]
        print(
            f"[CCSD(T)-DONE] {nm}: E_CCSD(T)={wf_res['energies_ha']['CCSD(T)_cc-pVDZ']:.8f} "
            f"T1={d['T1_cc-pVDZ']:.5f} max|t1|={d['max_abs_t1_cc-pVDZ']:.5f} wall={wf_res['total_wall_s']:.1f}s",
            flush=True,
        )
        save_checkpoint(new_valleys, ref_s2_valleys, ref_s1_valleys, new_wf, ref_wf, eps609_sp, pending, skipped_notes, wall_start)

    # --- Phase 2: Required missing Rung 4 valleys (SVPD/TZVPD anions + HOCH2CN + Z_enediol) ---
    for spec in REQUIRED_VALLEY_QUEUE:
        name = spec["name"]
        if name in new_valleys:
            continue
        rem = args.time_budget_s - (time.time() - wall_start)
        if rem < float(spec["min_budget_s"]):
            print(f"[BUDGET] Stopping required valley queue before {name} (rem={rem:.1f}s)", flush=True)
            skipped_notes.append(f"{name}_deferred_budget_rem_{rem:.0f}s")
            break
        print(f"[RUN] {name} (q={spec['charge']}, basis={spec['basis_opt']}, rem={rem:.1f}s)", flush=True)
        res = optimize_and_verify_s2(spec)
        new_valleys[name] = res
        pending = [n for n in all_queue_names if n not in new_valleys]
        save_checkpoint(new_valleys, ref_s2_valleys, ref_s1_valleys, new_wf, ref_wf, eps609_sp, pending, skipped_notes, wall_start)
        print(
            f"[DONE] {name}: N_imag={res['n_imag']} (strict={res['n_imag_strict_1cm1']}) "
            f"min_f={res['freqs_real_min5_cm1'][0]} sig={res['sigma_pyscf']}/{res['sigma_ideal']} "
            f"maxF={res['max_force_eV_A']:.5f} bonds_ok={res['bonds_match_template']} iso={res['isomer_check']} "
            f"preopt={res['preopt_stage1'].get('used')}({res['preopt_stage1'].get('steps', 0)}st) "
            f"E_TZVP={res['E_tzvp_ha']} E_TZVPD={res['E_tzvpd_ha']} "
            f"wall={res['total_wall_s']:.1f}s (hess={res['hess_wall_s']:.1f}s, sp={res['sp_wall_s']:.1f}s)",
            flush=True,
        )

    # --- Phase 3A: Additional CCSD(T)/cc-pVDZ checks (HOCH2CN, TS_R08_w1, glycolaldehyde, Z_enediol) ---
    if "HOCH2CN" in new_valleys and "HOCH2CN" not in new_wf:
        rem = args.time_budget_s - (time.time() - wall_start)
        if rem >= 45.0:
            fp = estimate_ccsdt_footprint(new_valleys["HOCH2CN"]["symbols"], 0)
            print(f"[CCSD(T)] HOCH2CN footprint={fp} rem={rem:.1f}s", flush=True)
            wf_res = run_gas_benchmarks_for_species(make_wf_spec("HOCH2CN", new_valleys["HOCH2CN"], "exp22_s2_valleys_and_ccsdt.json"))
            wf_res["footprint_cc_pVDZ"] = fp
            new_wf["HOCH2CN"] = wf_res
            d = wf_res["diagnostics"]
            print(f"[CCSD(T)-DONE] HOCH2CN: T1={d['T1_cc-pVDZ']:.5f} max|t1|={d['max_abs_t1_cc-pVDZ']:.5f} wall={wf_res['total_wall_s']:.1f}s", flush=True)
            save_checkpoint(new_valleys, ref_s2_valleys, ref_s1_valleys, new_wf, ref_wf, eps609_sp, pending, skipped_notes, wall_start)

    if TS_R08W1_JSON.exists() and "TS_R08_w1" not in new_wf:
        rem = args.time_budget_s - (time.time() - wall_start)
        ts_data = json.loads(TS_R08W1_JSON.read_text(encoding="utf-8"))
        ts_entry = ts_data["ts"]
        fp = estimate_ccsdt_footprint(ts_entry["symbols"], ts_entry["charge"])
        if fp["n_ao"] <= 100 and fp["ovvv_MB"] < 500.0 and rem >= 95.0:
            print(f"[CCSD(T)] TS_R08_w1 footprint={fp} rem={rem:.1f}s", flush=True)
            wf_res = run_gas_benchmarks_for_species(make_wf_spec("TS_R08_w1", ts_entry, "sprint3_ts_r08w1.json"))
            wf_res["footprint_cc_pVDZ"] = fp
            wf_res["ts_imag_freq_cm1"] = ts_entry.get("imag_freq_cm1")
            wf_res["ts_max_force_eV_A"] = ts_entry.get("max_force_eV_A")
            wf_res["ts_irc_verified_in_s3"] = bool(ts_data.get("irc_verified", False))
            new_wf["TS_R08_w1"] = wf_res
            d = wf_res["diagnostics"]
            print(f"[CCSD(T)-DONE] TS_R08_w1: T1={d['T1_cc-pVDZ']:.5f} max|t1|={d['max_abs_t1_cc-pVDZ']:.5f} wall={wf_res['total_wall_s']:.1f}s", flush=True)
            save_checkpoint(new_valleys, ref_s2_valleys, ref_s1_valleys, new_wf, ref_wf, eps609_sp, pending, skipped_notes, wall_start)
        else:
            skipped_notes.append(f"CCSD(T)_TS_R08_w1_skipped(n_ao={fp['n_ao']},ovvv_MB={fp['ovvv_MB']},rem={rem:.0f}s)")

    # --- Phase 3B: eps=60.9 (353.15 K water dielectric) SP sensitivity ---
    all_v = dict(ref_s2_valleys)
    all_v.update(ref_s1_valleys)
    all_v.update(new_valleys)
    for target in EPS609_TARGETS:
        if target in eps609_sp or target not in all_v:
            continue
        rem = args.time_budget_s - (time.time() - wall_start)
        if rem < 25.0:
            print(f"[BUDGET] Stopping eps=60.9 SPs before {target} (rem={rem:.1f}s)", flush=True)
            break
        sp_res = run_eps609_sp(target, all_v[target])
        eps609_sp[target] = sp_res
        print(f"[EPS60.9] {target} ({sp_res['basis']}): dE={sp_res['dE_60p9_minus_78p4_kcal_mol']:+.4f} kcal/mol ({sp_res['wall_s']:.1f}s)", flush=True)
        save_checkpoint(new_valleys, ref_s2_valleys, ref_s1_valleys, new_wf, ref_wf, eps609_sp, pending, skipped_notes, wall_start)

    # --- Phase 3C: Optional GA & Z_enediol CCSD(T)/cc-pVDZ if budget permits ---
    for nm, src_d, src_f in (
        ("glycolaldehyde", ref_s1_valleys, "exp22_s1_valleys.json"),
        ("Z_enediol", new_valleys, "exp22_s2_valleys_and_ccsdt.json"),
    ):
        if nm in new_wf or nm not in src_d:
            continue
        rem = args.time_budget_s - (time.time() - wall_start)
        if rem < 95.0:
            break
        fp = estimate_ccsdt_footprint(src_d[nm]["symbols"], 0)
        print(f"[CCSD(T)] {nm} footprint={fp} rem={rem:.1f}s", flush=True)
        wf_res = run_gas_benchmarks_for_species(make_wf_spec(nm, src_d[nm], src_f))
        wf_res["footprint_cc_pVDZ"] = fp
        new_wf[nm] = wf_res
        d = wf_res["diagnostics"]
        print(f"[CCSD(T)-DONE] {nm}: T1={d['T1_cc-pVDZ']:.5f} max|t1|={d['max_abs_t1_cc-pVDZ']:.5f} wall={wf_res['total_wall_s']:.1f}s", flush=True)
        save_checkpoint(new_valleys, ref_s2_valleys, ref_s1_valleys, new_wf, ref_wf, eps609_sp, pending, skipped_notes, wall_start)

    # --- Phase 3D: Optional C3 valleys (methylglyoxal, glyceraldehyde) if enough budget left ---
    if not args.skip_optional:
        for spec in OPTIONAL_VALLEY_QUEUE:
            name = spec["name"]
            if name in new_valleys:
                continue
            rem = args.time_budget_s - (time.time() - wall_start)
            if rem < float(spec["min_budget_s"]):
                print(f"[BUDGET] Skipping optional {name} (rem={rem:.1f}s < {spec['min_budget_s']:.1f}s)", flush=True)
                continue
            print(f"[RUN-OPT] {name} (q={spec['charge']}, basis={spec['basis_opt']}, rem={rem:.1f}s)", flush=True)
            res = optimize_and_verify_s2(spec)
            new_valleys[name] = res
            pending = [n for n in all_queue_names if n not in new_valleys]
            save_checkpoint(new_valleys, ref_s2_valleys, ref_s1_valleys, new_wf, ref_wf, eps609_sp, pending, skipped_notes, wall_start)
            print(
                f"[DONE-OPT] {name}: N_imag={res['n_imag']} min_f={res['freqs_real_min5_cm1'][0]} "
                f"maxF={res['max_force_eV_A']:.5f} bonds_ok={res['bonds_match_template']} "
                f"E_TZVP={res['E_tzvp_ha']} wall={res['total_wall_s']:.1f}s",
                flush=True,
            )

    rxns, bal_err, wf_rxns, wf_summary = save_checkpoint(
        new_valleys, ref_s2_valleys, ref_s1_valleys, new_wf, ref_wf, eps609_sp, pending, skipped_notes, wall_start
    )
    write_board_brief(
        new_valleys, ref_s2_valleys, ref_s1_valleys, new_wf, eps609_sp, rxns, bal_err, wf_rxns, wf_summary, pending, skipped_notes
    )

    print(
        f"[SUMMARY] new_v={len(new_valleys)} new_N0={sum(1 for v in new_valleys.values() if int(v['n_imag'])==0)} "
        f"new_wf={len(new_wf)} eps609={len(eps609_sp)} rxns={len(rxns)} bal_err={bal_err} "
        f"pending={pending} wall={time.time()-wall_start:.1f}s",
        flush=True,
    )
    for r in rxns:
        print(
            f"  RXN {r['id']:28s} [{r['sp_basis_balanced']:10s}] bal={r['balanced']} "
            f"dE={r['dE_sp_kcal_mol']:+8.2f} "
            f"dG_r298={r['dG_rrho_298K_sigma_ideal_kcal_mol']:+8.2f} "
            f"dG_r353={r['dG_rrho_353K_sigma_ideal_kcal_mol']:+8.2f} "
            f"ddEps={r['ddE_eps60p9_minus_78p4_kcal_mol']}",
            flush=True,
        )
    for wr in wf_rxns:
        print(
            f"  WF  {wr['id']:25s} ({wr['kind']:13s}) CCSD(T)={wr['dE_gas_kcal_mol'].get('CCSD(T)_cc-pVDZ')} "
            f"B3LYP_TZVP={wr['dE_gas_kcal_mol'].get('B3LYP_def2-TZVP')} "
            f"resid={wr['residuals_kcal_mol'].get('B3LYP_def2-TZVP_minus_CCSD(T)_cc-pVDZ')} "
            f"maxT1={wr['max_T1_cc-pVDZ']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
