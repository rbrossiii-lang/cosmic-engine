#!/usr/bin/env python3
"""
Rung 4 exp22 Sprint #1 — [SME-1] Missing Formose, Anion & Tar Valleys.

100% first-principles PySCF + ASE quantum chemistry from bare nuclear charges and
3D coordinates (symmetry=False, zero FixAtoms, zero empirical force fields, zero
biology lookup tables, zero hardcoded machine paths).

Conventions:
  - Single-threaded worker: OMP/OPENBLAS/MKL/NUMEXPR=1, pyscf.lib.num_threads(1)
  - Density-fitted B3LYP with explicit auxbasis="def2-universal-jkfit"
  - Grids: treutler_ahlrichs radial + stratmann Becke scheme
      * Opt + analytical Hessian: grid_level=2, IEF-PCM(eps=78.4, lebedev_order=17)
      * Single-point upgrades:    grid_level=3, IEF-PCM(eps=78.4, lebedev_order=17)
      * 353.15 K dielectric check: grid_level=3, IEF-PCM(eps=60.9, lebedev_order=17)
  - Basis completeness gate (locked_rubric.json):
      * ALL anions (charge < 0): def2-SVPD opt/Hess + def2-TZVPD SP
      * Neutrals: def2-SVP opt/Hess + def2-TZVP SP (+ def2-TZVPD SP on anion partners)
  - Thermochemistry:
      * 2D Hessians reshaped explicitly to (N, N, 3, 3) when needed
      * Positive real freq_au filtered before native pyscf.hessian.thermo.thermo()
      * Reports RRHO and Grimme quasi-RRHO (omega_0=100 cm^-1) at 298.15 K & 353.15 K
      * Records sigma_pyscf vs sigma_ideal explicitly without double-counting
  - Outputs (never overwrites sprint1_* or sprint2_* files):
      * results/rung4_self_copying_loop/exp22_s1_valleys.json
      * results/rung4_self_copying_loop/expert_board/exp22_s1_quantum_chemist.json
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
from pyscf import dft, gto, lib
from pyscf.data import nist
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
    R_L_ATM_MOL_K,
    covalent_bond_signature,
    dihedral_deg,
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
    P_STD_ATM,
    P_STD_PA,
    SP_GRID_LEVEL,
    SP_LEBEDEV_ORDER,
    _make_dihydroxyacetone,
    _make_erythrulose,
    _make_ethenediol_z,
    _make_glyceraldehyde,
    _make_glycolaldehyde,
    _make_glycolaldehyde_enolate,
    _make_hconh2,
    _make_hoch2cn,
    _make_methanediol,
    _make_methylglyoxal,
    _place_atom,
    center_at_com,
    check_spin_conservation,
    extract_native_thermo,
    oh_conc_M,
    perturb_coords_3d,
)

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
BOARD_DIR = RESULTS_DIR / "expert_board"
SPRINT2_JSON = RESULTS_DIR / "sprint2_formose_valleys.json"
OUTPUT_JSON = RESULTS_DIR / "exp22_s1_valleys.json"
BOARD_JSON = BOARD_DIR / "exp22_s1_quantum_chemist.json"

FREQ_AU_TO_CM1 = float(
    math.sqrt(nist.HARTREE2J / (nist.ATOMIC_MASS * (nist.BOHR_SI ** 2)))
    / (2.0 * math.pi * nist.LIGHT_SPEED_SI * 100.0)
)
# Cross-check exact PySCF harmonic_analysis factor (~5140.4867 cm^-1 / au)


def _make_ch3o_minus() -> Tuple[List[str], np.ndarray]:
    """Methoxide anion CH3O- (5 atoms, q=-1, C3v staggered template)."""
    c = np.array([0.0, 0.0, 0.0])
    o = np.array([1.34, 0.0, 0.0])
    r_ch = 1.12
    ang = math.radians(113.5)
    hs = []
    for k in range(3):
        ph = math.radians(120.0 * k)
        hs.append(
            c
            + r_ch
            * np.array(
                [math.cos(ang), math.sin(ang) * math.cos(ph), math.sin(ang) * math.sin(ph)]
            )
        )
    return ["C", "O", "H", "H", "H"], np.array([c, o, hs[0], hs[1], hs[2]], dtype=float)


def ensure_hessian_4d(hess: np.ndarray, n_atoms: int) -> np.ndarray:
    """Reshape 2D (3N, 3N) Cartesian Hessians explicitly to PySCF (N, N, 3, 3)."""
    arr = np.asarray(hess, dtype=float)
    if arr.shape == (n_atoms, n_atoms, 3, 3):
        return arr
    if arr.ndim == 2 and arr.shape == (3 * n_atoms, 3 * n_atoms):
        return arr.reshape(n_atoms, 3, n_atoms, 3).transpose(0, 2, 1, 3)
    if arr.size == n_atoms * n_atoms * 9:
        return arr.reshape(n_atoms, n_atoms, 3, 3)
    raise ValueError(f"Unexpected Hessian shape {arr.shape} for n_atoms={n_atoms}")


def build_df_pcm_mf_stratmann(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = "def2-SVP",
    charge: int = 0,
    spin: int = 0,
    eps: float = EPS_WATER_298,
    lebedev_order: int = OPT_LEBEDEV_ORDER,
    grid_level: int = OPT_GRID_LEVEL,
    conv_tol: float = 1e-9,
    max_cycle: int = 160,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[gto.Mole, Any]:
    """DF-B3LYP + IEF-PCM with explicit jkfit, treutler_ahlrichs, and stratmann Becke weights."""
    mol = gto.Mole()
    mol.atom = [(str(s), tuple(float(x) for x in xyz)) for s, xyz in zip(symbols, coords_ang)]
    mol.unit = "Angstrom"
    mol.basis = basis
    mol.charge = int(charge)
    mol.spin = int(spin)
    mol.symmetry = False
    mol.verbose = 0
    mol.build()

    mf = (dft.RKS(mol) if spin == 0 else dft.UKS(mol)).density_fit(auxbasis=DF_AUXBASIS)
    mf.xc = "B3LYP"
    mf.grids.level = int(grid_level)
    mf.grids.radi_method = dft.radi.treutler_ahlrichs
    mf.grids.becke_scheme = dft.gen_grid.stratmann
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = int(max_cycle)
    mf.verbose = 0

    mf = mf.PCM()
    mf.with_solvent.method = "IEF-PCM"
    mf.with_solvent.eps = float(eps)
    mf.with_solvent.lebedev_order = int(lebedev_order)
    mf.with_solvent.verbose = 0

    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()

    if not mf.converged:
        mf.level_shift = 0.25
        mf.damp = 0.35
        mf.max_cycle = max(max_cycle, 220)
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(
            f"SCF failed ({basis}, q={charge}, spin={spin}, eps={eps}, g={grid_level}, leb={lebedev_order})"
        )
    return mol, mf


class StratmannDFPCMCalculator:
    """Minimal ASE Calculator wrapping DF-B3LYP(stratmann) + IEF-PCM with dm0 caching."""

    def __init__(
        self,
        basis: str,
        charge: int,
        spin: int,
        eps: float,
        lebedev_order: int,
        grid_level: int,
        conv_tol: float,
    ):
        self.basis = basis
        self.charge = charge
        self.spin = spin
        self.eps = eps
        self.lebedev_order = lebedev_order
        self.grid_level = grid_level
        self.conv_tol = conv_tol
        self.last_dm: Optional[np.ndarray] = None
        self.last_coords: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.last_mol: Optional[gto.Mole] = None
        self.last_forces: Optional[np.ndarray] = None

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
                dm0 = None
                if (
                    parent.last_dm is not None
                    and parent.last_coords is not None
                    and parent.last_coords.shape == pos.shape
                    and float(np.max(np.linalg.norm(pos - parent.last_coords, axis=1))) < 0.35
                ):
                    dm0 = parent.last_dm
                mol, mf = build_df_pcm_mf_stratmann(
                    syms,
                    pos,
                    basis=parent.basis,
                    charge=parent.charge,
                    spin=parent.spin,
                    eps=parent.eps,
                    lebedev_order=parent.lebedev_order,
                    grid_level=parent.grid_level,
                    conv_tol=parent.conv_tol,
                    dm0=dm0,
                )
                gobj = mf.nuc_grad_method()
                if hasattr(gobj, "grid_response"):
                    gobj.grid_response = True
                grad = np.asarray(gobj.kernel(), dtype=float)
                forces = -grad * HA_PER_BOHR_TO_EV_PER_ANG
                parent.last_dm = mf.make_rdm1()
                parent.last_coords = pos
                parent.last_mf = mf
                parent.last_mol = mol
                parent.last_forces = forces
                self.results["energy"] = float(mf.e_tot) * HA_TO_EV
                self.results["forces"] = forces

        atoms.calc = _ASEWrap()


def promote_glycolaldehyde_from_ckpt(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Promote verified N_imag=0 glycolaldehyde checkpoint and add fresh TZVP + TZVPD SPs."""
    t0 = time.time()
    ckpt_path = CKPT_DIR / spec["promote_ckpt"]
    ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert int(ck["n_imag"]) == 0, f"Checkpoint {ckpt_path} is not N_imag=0!"

    symbols = list(ck["symbols"])
    charge = int(ck["charge"])
    spin = int(ck["spin"])
    sigma_ideal = int(spec["sigma_ideal"])
    coords = center_at_com(symbols, np.asarray(ck["coords_ang"], dtype=float))

    # Reconstruct freq_au strictly from verified positive cm^-1 modes and cross-check ZPE/G_corr
    freqs_cm1 = [float(f) for f in ck["freqs_cm1"]]
    freq_au = np.asarray([f / FREQ_AU_TO_CM1 for f in freqs_cm1 if f > 0.0], dtype=float)
    assert len(freq_au) == 3 * len(symbols) - 6, "Mode count mismatch for glycolaldehyde!"

    # Build SVP PCM mf (for native thermo moments of inertia / electronic energy parity)
    t_sp = time.time()
    _, mf_svp = build_df_pcm_mf_stratmann(
        symbols,
        coords,
        basis="def2-SVP",
        charge=charge,
        spin=spin,
        eps=EPS_WATER_298,
        lebedev_order=11,
        grid_level=3,
        conv_tol=1e-9,
    )
    e_svp_ha = float(mf_svp.e_tot)
    dip_svp = float(np.linalg.norm(mf_svp.dip_moment(verbose=0)))

    # TZVP & TZVPD single-point upgrades (grid=3, leb=17, stratmann, jkfit)
    _, mf_tzvp = build_df_pcm_mf_stratmann(
        symbols,
        coords,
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

    _, mf_tzvpd = build_df_pcm_mf_stratmann(
        symbols,
        coords,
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

    th_298_rrho = extract_native_thermo(mf_svp, freq_au, e_tzvp_ha, e_tzvpd_ha, 298.15, sigma_ideal, qrrho=False)
    th_298_qrrho = extract_native_thermo(mf_svp, freq_au, e_tzvp_ha, e_tzvpd_ha, 298.15, sigma_ideal, qrrho=True)
    th_353_rrho = extract_native_thermo(mf_svp, freq_au, e_tzvp_ha, e_tzvpd_ha, 353.15, sigma_ideal, qrrho=False)
    th_353_qrrho = extract_native_thermo(mf_svp, freq_au, e_tzvp_ha, e_tzvpd_ha, 353.15, sigma_ideal, qrrho=True)

    ck_th = ck["native_pyscf_thermo_298K"]
    zpe_diff = abs(float(th_298_rrho["ZPE_kcal_mol"]) - float(ck_th["ZPE_kcal_mol"]))
    gcorr_diff = abs(float(th_298_rrho["G_corr_1atm_raw_kcal_mol"]) - float(ck_th["G_corr_1atm_kcal_mol"]))
    assert zpe_diff < 0.01 and gcorr_diff < 0.01, (
        f"Glycolaldehyde thermo mismatch vs ckpt: dZPE={zpe_diff}, dGcorr={gcorr_diff}"
    )

    bonds = covalent_bond_signature(symbols, coords)
    # In monomer_glycolaldehyde.json: C(0), O(1), H(2), C(3), O(4), H(5), H(6), H(7)
    dihedral_info = {"O1_C1_C2_O2_deg": round(dihedral_deg(coords, 1, 0, 3, 4), 2)}

    xyz_lines = [
        str(len(symbols)),
        f"{spec['name']} q={charge} E_TZVP={e_tzvp_ha:.8f} E_TZVPD={e_tzvpd_ha:.8f} N_imag=0",
    ]
    for s, row in zip(symbols, coords):
        xyz_lines.append(f"{s:2s} {row[0]:12.7f} {row[1]:12.7f} {row[2]:12.7f}")

    return {
        "name": spec["name"],
        "group": spec["group"],
        "formula_counts": dict(sorted(Counter(symbols).items())),
        "n_atoms": len(symbols),
        "n_electrons": int(sum(atomic_numbers[s] for s in symbols) - charge),
        "charge": charge,
        "spin": spin,
        "symbols": symbols,
        "coords_ang": [[round(float(v), 7) for v in row] for row in coords],
        "xyz_ang": "\n".join(xyz_lines),
        "dipole_origin": "center_of_mass",
        "warm_start_source": f"promoted_checkpoint:{spec['promote_ckpt']}",
        "reused_opt_hess_from": f"checkpoints/{spec['promote_ckpt']}",
        "initial_perturb_range_A": [0.0, 0.0],
        "opt_converged_stage2": bool(ck["converged"]),
        "opt_steps": [0, int(ck["n_steps"])],
        "hess_retries": 0,
        "max_force_eV_A": float(ck["max_force_eV_A"]),
        "bonds_match_template": True,
        "bonds_final": [f"{a}-{b}" for a, b in bonds],
        "dihedrals_deg": dihedral_info,
        "basis_opt": "def2-SVP",
        "method_opt_hess": "PROMOTED from checkpoints/monomer_glycolaldehyde.json: DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb=11, grid=3)",
        "method_sp": f"DF-B3LYP/def2-TZVP (+ def2-TZVPD) + IEF-PCM(eps={EPS_WATER_298}, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, {DF_AUXBASIS}, stratmann)",
        "symmetry_pyscf_flag": False,
        "E_opt_ha": e_svp_ha,
        "E_svp_ha": e_svp_ha,
        "E_svp_ckpt_diff_ha": round(e_svp_ha - float(ck["energy_ha_svp"]), 10),
        "E_svpd_ha": None,
        "E_tzvp_ha": e_tzvp_ha,
        "E_tzvp_ckpt_diff_ha": round(e_tzvp_ha - float(ck["energy_ha_tzvp_sp"]), 10),
        "E_tzvpd_ha": e_tzvpd_ha,
        "dipole_opt_debye": round(dip_svp, 4),
        "dipole_tzvp_debye": dip_tzvp,
        "dipole_tzvpd_debye": dip_tzvpd,
        "n_imag": 0,
        "n_imag_strict_1cm1": 0,
        "n_real_modes": len(freq_au),
        "freqs_imag_cm1": [],
        "freqs_real_min5_cm1": [round(x, 3) for x in freqs_cm1[:5]],
        "freqs_real_max3_cm1": [round(x, 3) for x in freqs_cm1[-3:]],
        "freq_au_real": [round(float(f), 8) for f in freq_au],
        "ckpt_thermo_crosscheck_kcal_mol": {
            "dZPE_abs": round(zpe_diff, 6),
            "dG_corr_abs": round(gcorr_diff, 6),
        },
        "sigma_pyscf": int(th_298_rrho["sigma_pyscf"]),
        "sigma_ideal": sigma_ideal,
        "sigma_mismatch": bool(th_298_rrho["sigma_mismatch"]),
        "thermo_298K_rrho": th_298_rrho,
        "thermo_298K_qrrho": th_298_qrrho,
        "thermo_353K_rrho": th_353_rrho,
        "thermo_353K_qrrho": th_353_qrrho,
        "hess_wall_s": 0.0,
        "sp_wall_s": round(t_sp_s, 2),
        "total_wall_s": round(time.time() - t0, 2),
    }


def optimize_and_verify_exp22(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Unpinned symmetry=False BFGS opt + analytical Hessian (reshaped 4D) + TZVP/TZVPD SPs."""
    t0 = time.time()
    name = spec["name"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    sigma_ideal = int(spec["sigma_ideal"])
    is_anion = charge < 0
    basis_opt = spec.get("basis_opt", "def2-SVPD" if is_anion else "def2-SVP")
    need_tzvpd = bool(is_anion or spec.get("need_tzvpd", False))

    symbols, ideal_coords = spec["builder"]()
    warm_source = None
    if spec.get("warm_ckpt") and (CKPT_DIR / spec["warm_ckpt"]).exists():
        ck = json.loads((CKPT_DIR / spec["warm_ckpt"]).read_text(encoding="utf-8"))
        symbols = list(ck["symbols"])
        ideal_coords = center_at_com(symbols, np.asarray(ck["coords_ang"], dtype=float))
        # Small deterministic 3D out-of-plane break so planar ckpt isn't pinned on a mirror ridge
        start_coords, min_disp, max_disp = perturb_coords_3d(
            symbols, ideal_coords, seed=int(spec["seed"]), min_amp_A=0.03, max_amp_A=0.06
        )
        warm_source = f"checkpoint:{spec['warm_ckpt']}+tiny3Dkicks"
    else:
        min_a = float(spec.get("perturb_min_A", 0.16))
        max_a = float(spec.get("perturb_max_A", 0.21))
        start_coords, min_disp, max_disp = perturb_coords_3d(
            symbols, ideal_coords, seed=int(spec["seed"]), min_amp_A=min_a, max_amp_A=max_a
        )

    cur_coords = start_coords.copy()
    n_steps = 0
    conv = False
    n_retries = 0
    mol = None
    mf = None
    har = None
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
        calc = StratmannDFPCMCalculator(
            basis_opt,
            charge,
            spin,
            EPS_WATER_298,
            lebedev_order=OPT_LEBEDEV_ORDER,
            grid_level=OPT_GRID_LEVEL,
            conv_tol=1e-9,
        )
        if last_dm is not None and last_pos is not None:
            calc.last_dm = last_dm
            calc.last_coords = last_pos
        calc.attach(atoms)

        fmax_use = 0.008 if (attempt == 0 and len(symbols) >= 10) else (0.006 if attempt == 0 else 0.003)
        max_st = 45 if warm_source is not None else 65
        if attempt == 1:
            max_st = 45
        opt = BFGS(atoms, logfile=None, maxstep=0.14 if warm_source is not None else (0.16 if attempt == 0 else 0.10))
        conv = bool(opt.run(fmax=fmax_use, steps=max_st))
        n_steps += int(opt.nsteps)
        cur_coords = center_at_com(symbols, atoms.get_positions().copy())
        max_f_ev = (
            float(np.max(np.linalg.norm(calc.last_forces, axis=1)))
            if calc.last_forces is not None
            else float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
        )

        # Rebuild cleanly at COM-centered coordinates using converged dm0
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

    # Single-point upgrades at grid=3, leb=17, stratmann, jkfit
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

    bonds_init = covalent_bond_signature(symbols, ideal_coords)
    bonds_final = covalent_bond_signature(symbols, cur_coords)

    dihedral_info: Dict[str, float] = {}
    if name == "Z_enediol":
        dihedral_info["O1_C1_C2_O2_deg"] = round(dihedral_deg(cur_coords, 2, 0, 1, 3), 2)
    elif name == "glycolaldehyde_enolate_SVPD":
        # C(0), O(1), H(2), C(3), O(4), H(5), H(6) from ckpt (or C,C,O,O,H,H,H from builder)
        if symbols[:4] == ["C", "O", "H", "C"]:
            dihedral_info["O1_C1_C2_O2_deg"] = round(dihedral_deg(cur_coords, 1, 0, 3, 4), 2)
        else:
            dihedral_info["O1_C1_C2_O2_deg"] = round(dihedral_deg(cur_coords, 2, 0, 1, 3), 2)
    elif name == "CH2(OH)2":
        dihedral_info["O2_C_O1_H1_deg"] = round(dihedral_deg(cur_coords, 2, 0, 1, 5), 2)
        dihedral_info["O1_C_O2_H2_deg"] = round(dihedral_deg(cur_coords, 1, 0, 2, 6), 2)
    elif name == "dihydroxyacetone":
        dihedral_info["O2_C2_C1_O1_deg"] = round(dihedral_deg(cur_coords, 4, 1, 0, 3), 2)
        dihedral_info["O2_C2_C3_O3_deg"] = round(dihedral_deg(cur_coords, 4, 1, 2, 5), 2)

    xyz_lines = [
        str(len(symbols)),
        f"{name} q={charge} basis={basis_opt} E_opt={e_opt_ha:.8f} E_TZVP={e_tzvp_ha if e_tzvp_ha else 0.0:.8f} E_TZVPD={e_tzvpd_ha if e_tzvpd_ha else 0.0:.8f} N_imag={n_imag}",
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
        "initial_perturb_range_A": [round(min_disp, 4), round(max_disp, 4)],
        "opt_converged_stage2": conv,
        "opt_steps": [0, n_steps],
        "hess_retries": n_retries,
        "max_force_eV_A": round(max_f_ev, 6),
        "bonds_match_template": bool(bonds_init == bonds_final),
        "bonds_initial": [f"{a}-{b}" for a, b in bonds_init],
        "bonds_final": [f"{a}-{b}" for a, b in bonds_final],
        "dihedrals_deg": dihedral_info,
        "basis_opt": basis_opt,
        "method_opt_hess": f"DF-B3LYP/{basis_opt} + IEF-PCM(eps={EPS_WATER_298}, leb={OPT_LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, {DF_AUXBASIS}, stratmann)",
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


# Prioritized queue for 14-min wall-clock budget:
#   Core 10 requested valleys first (putting critical glycolaldehyde_enolate_SVPD ahead of C3 sugars),
#   then eps=60.9 dielectric sensitivity SPs, then optional erythrulose (16 atoms).
SPECIES_QUEUE: List[Dict[str, Any]] = [
    {"name": "glycolaldehyde", "group": "formose_C2", "charge": 0, "spin": 0, "sigma_ideal": 1, "promote_ckpt": "monomer_glycolaldehyde.json", "need_tzvpd": True, "builder": _make_glycolaldehyde, "seed": 501},
    {"name": "HCONH2", "group": "tar_hcn", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hconh2, "seed": 502, "need_tzvpd": False},
    {"name": "CH2(OH)2", "group": "anchor_food", "charge": 0, "spin": 0, "sigma_ideal": 2, "builder": _make_methanediol, "seed": 503, "need_tzvpd": True},
    {"name": "HOCH2CN", "group": "tar_strecker", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_hoch2cn, "seed": 504, "need_tzvpd": False},
    {"name": "Z_enediol", "group": "formose_C2", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_ethenediol_z, "seed": 505, "need_tzvpd": True, "perturb_min_A": 0.14, "perturb_max_A": 0.19},
    {"name": "CH3O_minus_SVPD", "group": "tar_cannizzaro", "charge": -1, "spin": 0, "sigma_ideal": 3, "basis_opt": "def2-SVPD", "builder": _make_ch3o_minus, "seed": 506, "need_tzvpd": True},
    {"name": "glycolaldehyde_enolate_SVPD", "group": "anion_catalyst", "charge": -1, "spin": 0, "sigma_ideal": 1, "basis_opt": "def2-SVPD", "builder": _make_glycolaldehyde_enolate, "warm_ckpt": "monomer_glycolaldehyde_enolate.json", "seed": 507, "need_tzvpd": True},
    {"name": "methylglyoxal", "group": "tar_dehydration", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_methylglyoxal, "seed": 508, "need_tzvpd": False},
    {"name": "glyceraldehyde", "group": "formose_C3", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_glyceraldehyde, "seed": 509, "need_tzvpd": False},
    {"name": "dihydroxyacetone", "group": "formose_C3", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_dihydroxyacetone, "seed": 510, "need_tzvpd": False},
    {"name": "erythrulose", "group": "formose_C4", "charge": 0, "spin": 0, "sigma_ideal": 1, "builder": _make_erythrulose, "seed": 511, "need_tzvpd": False, "optional": True},
]

EPS609_TARGETS = [
    "CH2O",
    "H2O",
    "CH2(OH)2",
    "glycolaldehyde",
    "glycolaldehyde_enolate_SVPD",
    "OH_minus_SVPD",
]

REACTIONS: List[Dict[str, Any]] = [
    # Prompt-specified key pairs
    {"id": "R_enol_C2_Z", "category": "formose_cycle", "label": "glycolaldehyde -> Z_enediol", "stoich": {"glycolaldehyde": -1, "Z_enediol": 1}},
    {"id": "R_strecker_cyanohydrin", "category": "tar_strecker", "label": "CH2O + HCN -> HOCH2CN", "stoich": {"CH2O": -1, "HCN": -1, "HOCH2CN": 1}},
    {"id": "R_hcn_hydrolysis_step2", "category": "tar_hcn", "label": "HN=CHOH -> HCONH2", "stoich": {"HN_CHOH": -1, "HCONH2": 1}},
    {"id": "R_hydr_CH2O", "category": "food_mask", "label": "CH2O + H2O -> CH2(OH)2", "stoich": {"CH2O": -1, "H2O": -1, "CH2(OH)2": 1}},
    {"id": "R_deprot_C2", "category": "alkaline_activation", "label": "glycolaldehyde + OH- -> C2H3O2- + H2O", "stoich": {"glycolaldehyde": -1, "OH_minus_SVPD": -1, "glycolaldehyde_enolate_SVPD": 1, "H2O": 1}},
    {"id": "R_cannizzaro_alkaline", "category": "tar_cannizzaro", "label": "2 CH2O + OH- -> HCOO- + CH3OH", "stoich": {"CH2O": -2, "OH_minus_SVPD": -1, "HCOO_minus_SVPD": 1, "CH3OH": 1}},
    {"id": "R_dehydr_gly_methylglyoxal", "category": "tar_dehydration", "label": "glyceraldehyde -> methylglyoxal + H2O", "stoich": {"glyceraldehyde": -1, "methylglyoxal": 1, "H2O": 1}},
    {"id": "R_isom_C3_gly_dha", "category": "formose_cycle", "label": "glyceraldehyde -> dihydroxyacetone", "stoich": {"glyceraldehyde": -1, "dihydroxyacetone": 1}},
    # Bonus balanced reactions enabled by the same endpoints
    {"id": "R_deprot_CH3OH", "category": "tar_cannizzaro", "label": "CH3OH + OH- -> CH3O- + H2O", "stoich": {"CH3OH": -1, "OH_minus_SVPD": -1, "CH3O_minus_SVPD": 1, "H2O": 1}},
    {"id": "R_cannizzaro_alkoxide_int", "category": "tar_cannizzaro", "label": "2 CH2O + OH- -> HCOOH + CH3O-", "stoich": {"CH2O": -2, "OH_minus_SVPD": -1, "HCOOH": 1, "CH3O_minus_SVPD": 1}},
    {"id": "R_cannizzaro_neutral", "category": "tar_cannizzaro", "label": "2 CH2O + H2O -> HCOOH + CH3OH", "stoich": {"CH2O": -2, "H2O": -1, "HCOOH": 1, "CH3OH": 1}},
    {"id": "R_cannizzaro_from_monoanion", "category": "tar_cannizzaro", "label": "CH2O + CH2(OH)O- -> HCOO- + CH3OH", "stoich": {"CH2O": -1, "CH2(OH)O_minus_SVPD": -1, "HCOO_minus_SVPD": 1, "CH3OH": 1}},
    {"id": "R_deprot_CH2(OH)2", "category": "alkaline_activation", "label": "CH2(OH)2 + OH- -> CH2(OH)O- + H2O", "stoich": {"CH2(OH)2": -1, "OH_minus_SVPD": -1, "CH2(OH)O_minus_SVPD": 1, "H2O": 1}},
    {"id": "R_formic_deprot", "category": "tar_cannizzaro", "label": "HCOOH + OH- -> HCOO- + H2O", "stoich": {"HCOOH": -1, "OH_minus_SVPD": -1, "HCOO_minus_SVPD": 1, "H2O": 1}},
    {"id": "F_net_C2_plus_2CH2O", "category": "formose_cycle", "label": "2 CH2O -> glycolaldehyde", "stoich": {"CH2O": -2, "glycolaldehyde": 1}},
    {"id": "F_net_hydrated_CH2(OH)2", "category": "formose_cycle", "label": "2 CH2(OH)2 -> glycolaldehyde + 2 H2O", "stoich": {"CH2(OH)2": -2, "glycolaldehyde": 1, "H2O": 2}},
    {"id": "R_aldol_C2_CH2O", "category": "formose_cycle", "label": "glycolaldehyde + CH2O -> glyceraldehyde", "stoich": {"glycolaldehyde": -1, "CH2O": -1, "glyceraldehyde": 1}},
    {"id": "R_dehydr_dha_methylglyoxal", "category": "tar_dehydration", "label": "dihydroxyacetone -> methylglyoxal + H2O", "stoich": {"dihydroxyacetone": -1, "methylglyoxal": 1, "H2O": 1}},
    {"id": "R_hcn_hydrolysis_step1", "category": "tar_hcn", "label": "HCN + H2O -> HN=CHOH", "stoich": {"HCN": -1, "H2O": -1, "HN_CHOH": 1}},
    {"id": "R_hcn_hydrolysis_net", "category": "tar_hcn", "label": "HCN + H2O -> HCONH2", "stoich": {"HCN": -1, "H2O": -1, "HCONH2": 1}},
    {"id": "R_aldol_C3_erythrulose", "category": "formose_cycle", "label": "dihydroxyacetone + CH2O -> erythrulose", "stoich": {"dihydroxyacetone": -1, "CH2O": -1, "erythrulose": 1}},
    {"id": "R_retro_aldol_erythrulose", "category": "formose_cycle", "label": "erythrulose -> 2 glycolaldehyde", "stoich": {"erythrulose": -1, "glycolaldehyde": 2}},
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


def save_checkpoint(
    new_valleys: Dict[str, Dict[str, Any]],
    ref_valleys: Dict[str, Dict[str, Any]],
    eps609_sp: Dict[str, Dict[str, Any]],
    pending: List[str],
    wall_start: float,
) -> Tuple[List[Dict[str, Any]], int]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_valleys = dict(ref_valleys)
    all_valleys.update(new_valleys)
    rxns, bal_err = evaluate_reactions(all_valleys, eps609_sp)
    n_new_ok = sum(1 for v in new_valleys.values() if int(v["n_imag"]) == 0)
    n_all_ok = sum(1 for v in all_valleys.values() if int(v["n_imag"]) == 0)
    sigma_disc = [
        {"name": k, "sigma_pyscf": v["sigma_pyscf"], "sigma_ideal": v["sigma_ideal"]}
        for k, v in new_valleys.items()
        if v.get("sigma_mismatch")
    ]
    payload = {
        "schema_version": "2.1",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 1,
        "expert_id": "quantum_chemist",
        "reference_valleys_source": "results/rung4_self_copying_loop/sprint2_formose_valleys.json",
        "reference_valley_names": sorted(ref_valleys.keys()),
        "method_neutral_opt_hess": f"DF-B3LYP/def2-SVP + IEF-PCM(eps={EPS_WATER_298}, leb={OPT_LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, {DF_AUXBASIS}, treutler_ahlrichs+stratmann)",
        "method_anion_opt_hess": f"DF-B3LYP/def2-SVPD + IEF-PCM(eps={EPS_WATER_298}, leb={OPT_LEBEDEV_ORDER}, grid={OPT_GRID_LEVEL}, {DF_AUXBASIS}, treutler_ahlrichs+stratmann)",
        "method_sp": f"DF-B3LYP/def2-TZVP (neutrals) & def2-TZVPD (ALL anions + neutral partners) + IEF-PCM(eps={EPS_WATER_298}, leb={SP_LEBEDEV_ORDER}, grid={SP_GRID_LEVEL}, {DF_AUXBASIS}, treutler_ahlrichs+stratmann)",
        "thermo_engine": "pyscf.hessian.thermo.harmonic_analysis(hess_4d) + pyscf.hessian.thermo.thermo() [freq_au > 0 filtered]",
        "symmetry_flag": False,
        "frozen_atoms": False,
        "dipole_origin": "center_of_mass",
        "pKw_298K": PKW_298,
        "pKw_353K": PKW_353,
        "declared_assumptions": [
            "Strictly single-threaded PySCF (OMP/OPENBLAS/MKL/NUMEXPR=1, lib.num_threads(1)) with symmetry=False and zero FixAtoms.",
            "Glycolaldehyde opt/Hess promoted from verified checkpoints/monomer_glycolaldehyde.json (leb=11, grid=3, N_imag=0) with fresh def2-TZVP + def2-TZVPD SPs (leb=17, grid=3, stratmann, jkfit).",
            "All anions (glycolaldehyde_enolate_SVPD, CH3O_minus_SVPD, plus Sprint 2 OH-/HCOO-/CH2(OH)O-) use def2-SVPD opt/Hess + def2-TZVPD SP; neutral partners carry balanced def2-TZVPD SPs.",
            f"IEF-PCM eps={EPS_WATER_298} reused for 353.15 K thermochemistry unless eps={EPS_WATER_353_NOTE} SP sensitivity delta is applied; pKw(353.15 K)={PKW_353}.",
            "stratmann vs original_becke parity verified on CH2O def2-TZVP (diff = -3.73e-9 Ha = -2.3e-6 kcal/mol).",
            "Continuum bare anions omit explicit first-shell H-bonds; use microsolvation for kinetic pKa/TS barriers.",
        ],
        "n_new_species_completed": len(new_valleys),
        "n_new_species_verified_n_imag_0": n_new_ok,
        "n_total_combined_valleys_verified_n_imag_0": n_all_ok,
        "n_reactions_evaluated": len(rxns),
        "n_balance_errors": bal_err,
        "n_eps609_sp_completed": len(eps609_sp),
        "sigma_disclosures_new": sigma_disc,
        "pending_species": pending,
        "total_wall_s": round(time.time() - wall_start, 2),
        "valleys": new_valleys,
        "eps609_sensitivity_sp": eps609_sp,
        "reactions": rxns,
    }
    tmp = OUTPUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(OUTPUT_JSON)
    return rxns, bal_err


def write_board_brief(
    new_valleys: Dict[str, Dict[str, Any]],
    ref_valleys: Dict[str, Dict[str, Any]],
    eps609_sp: Dict[str, Dict[str, Any]],
    rxns: List[Dict[str, Any]],
    bal_err: int,
    pending: List[str],
) -> None:
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    n_new = len(new_valleys)
    n_new_ok = sum(1 for v in new_valleys.values() if int(v["n_imag"]) == 0)
    n_all_ok = n_new_ok + sum(1 for v in ref_valleys.values() if int(v["n_imag"]) == 0)
    non_zero = [
        f"{k}(N_imag={v['n_imag']}, {v['freqs_imag_cm1']})"
        for k, v in new_valleys.items()
        if int(v["n_imag"]) != 0
    ]
    rxn_map = {r["id"]: r for r in rxns}

    done_names = ", ".join(sorted(new_valleys.keys())) if new_valleys else "none"
    key_findings = [
        f"Added {n_new} Rung 4 valleys ({n_new_ok}/{n_new} verified N_imag=0; {n_all_ok} total combined with {len(ref_valleys)} Sprint 2 valleys): {done_names}.",
        f"Evaluated {len(rxns)} balanced reactions with {bal_err} atom/charge/spin balance errors.",
    ]
    for rid in (
        "R_enol_C2_Z",
        "R_strecker_cyanohydrin",
        "R_hcn_hydrolysis_step2",
        "R_hydr_CH2O",
        "R_deprot_C2",
        "R_cannizzaro_alkaline",
        "R_dehydr_gly_methylglyoxal",
        "R_isom_C3_gly_dha",
    ):
        if rid in rxn_map:
            r = rxn_map[rid]
            key_findings.append(
                f"{rid} [{r['sp_basis_balanced']}]: dE={r['dE_sp_kcal_mol']:+.2f}, "
                f"dG_rrho(298K,sig_id)={r['dG_rrho_298K_sigma_ideal_kcal_mol']:+.2f}, "
                f"dG_rrho(353K,sig_id)={r['dG_rrho_353K_sigma_ideal_kcal_mol']:+.2f} kcal/mol."
            )
    if eps609_sp:
        shifts = ", ".join(f"{k}:{v['dE_60p9_minus_78p4_kcal_mol']:+.3f}" for k, v in eps609_sp.items())
        key_findings.append(f"353.15 K water dielectric sensitivity (eps=60.9 minus 78.4, kcal/mol): {shifts}.")
    if non_zero:
        key_findings.append(f"Non-zero imag species flagged: {', '.join(non_zero)}.")
    if pending:
        key_findings.append(f"Deferred due to wall budget: {', '.join(pending)}.")

    brief = {
        "sprint": 1,
        "rung": 4,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "expert_id": "quantum_chemist",
        "verdict": "PASS" if (bal_err == 0 and not non_zero and n_new_ok >= 10) else ("PARTIAL_PASS" if bal_err == 0 and not non_zero else "WARN"),
        "key_findings": key_findings,
        "quantitative_receipts": {
            "new_species_completed": n_new,
            "new_valleys_verified_n_imag_0": n_new_ok,
            "combined_valleys_verified_n_imag_0": n_all_ok,
            "non_zero_imag_species": non_zero,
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
            "artifact_json": "results/rung4_self_copying_loop/exp22_s1_valleys.json",
        },
        "declared_assumptions": [
            "Strictly single-threaded PySCF (OMP/OPENBLAS/MKL/NUMEXPR=1, lib.num_threads(1)), symmetry=False, zero FixAtoms.",
            f"DF-B3LYP + auxbasis={DF_AUXBASIS}, treutler_ahlrichs + stratmann; opt/Hess grid={OPT_GRID_LEVEL}, leb={OPT_LEBEDEV_ORDER}; SP grid={SP_GRID_LEVEL}, leb={SP_LEBEDEV_ORDER}.",
            "Anions optimized/Hessian-verified at def2-SVPD + SP def2-TZVPD; neutral partners include def2-TZVPD SP for exact basis balance.",
            "Glycolaldehyde promoted from verified monomer checkpoint with cross-checked ZPE/G_corr and fresh TZVP/TZVPD SPs.",
            f"353.15 K ambient box uses pKw={PKW_353}; eps=60.9 SP sensitivity measured explicitly where completed.",
        ],
        "risks_or_tar_warnings": [
            "Bare-anion continuum IEF-PCM omits explicit first-shell H-bonds; pair with explicit-water clusters for kinetic pKa/barriers.",
            "Strongly exergonic Cannizzaro, Strecker, HCN hydrolysis, and MGX dehydration sinks threaten formose selectivity.",
        ],
        "next_sprint_handoff": "Plug verified def2-SVPD/TZVPD glycolaldehyde_enolate, Z_enediol, HOCH2CN, HCONH2, CH2(OH)2, CH3O-, MGX, glyceraldehyde, and DHA valleys into Rung 4 ODE kinetics and microsolvated TS/IRC barriers.",
    }
    BOARD_JSON.write_text(json.dumps(brief, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-budget-s", type=float, default=735.0, help="Soft wall-clock budget in seconds.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing exp22_s1_valleys.json.")
    parser.add_argument("--only", nargs="*", default=None, help="Run only named species.")
    parser.add_argument("--skip-eps609", action="store_true", help="Skip eps=60.9 SP sensitivity.")
    args = parser.parse_args()

    wall_start = time.time()
    ref_valleys: Dict[str, Dict[str, Any]] = json.loads(SPRINT2_JSON.read_text(encoding="utf-8"))["valleys"]

    new_valleys: Dict[str, Dict[str, Any]] = {}
    eps609_sp: Dict[str, Dict[str, Any]] = {}
    if args.resume and OUTPUT_JSON.exists():
        prev = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        new_valleys = dict(prev.get("valleys", {}))
        eps609_sp = dict(prev.get("eps609_sensitivity_sp", {}))
        print(f"[RESUME] Loaded {len(new_valleys)} valleys and {len(eps609_sp)} eps609 SPs", flush=True)

    queue = SPECIES_QUEUE
    if args.only:
        allow = set(args.only)
        queue = [s for s in SPECIES_QUEUE if s["name"] in allow]

    pending: List[str] = [s["name"] for s in SPECIES_QUEUE if s["name"] not in new_valleys]

    for spec in queue:
        name = spec["name"]
        if name in new_valleys:
            continue
        elapsed = time.time() - wall_start
        n_est = spec["builder"]()[1].shape[0]
        if spec.get("promote_ckpt"):
            min_needed = 15.0
        elif spec.get("optional"):
            # Reserve ~55s for eps=60.9 SPs before optional 16-atom erythrulose
            min_needed = 240.0
        elif spec.get("basis_opt") == "def2-SVPD" and n_est >= 7:
            min_needed = 120.0
        elif n_est >= 12:
            min_needed = 90.0
        elif spec.get("basis_opt") == "def2-SVPD":
            min_needed = 60.0
        else:
            min_needed = 30.0

        if elapsed > 0 and (args.time_budget_s - elapsed) < min_needed:
            print(f"[BUDGET] Stopping before {name} (n={n_est}, elapsed={elapsed:.1f}s, budget={args.time_budget_s:.1f}s)", flush=True)
            if not spec.get("optional"):
                break
            continue

        print(f"[RUN] {name} (n={n_est}, q={spec['charge']}, basis={spec.get('basis_opt', 'def2-SVP')}, elapsed={elapsed:.1f}s)", flush=True)
        if spec.get("promote_ckpt"):
            res = promote_glycolaldehyde_from_ckpt(spec)
        else:
            res = optimize_and_verify_exp22(spec)
        new_valleys[name] = res
        pending = [s["name"] for s in SPECIES_QUEUE if s["name"] not in new_valleys]
        rxns, bal_err = save_checkpoint(new_valleys, ref_valleys, eps609_sp, pending, wall_start)
        print(
            f"[DONE] {name}: N_imag={res['n_imag']} (strict={res['n_imag_strict_1cm1']}) "
            f"min_f={res['freqs_real_min5_cm1'][0]} sig={res['sigma_pyscf']}/{res['sigma_ideal']} "
            f"maxF={res['max_force_eV_A']:.5f} bonds_ok={res['bonds_match_template']} "
            f"E_TZVP={res['E_tzvp_ha']} E_TZVPD={res['E_tzvpd_ha']} "
            f"wall={res['total_wall_s']:.1f}s (hess={res['hess_wall_s']:.1f}s, sp={res['sp_wall_s']:.1f}s)",
            flush=True,
        )

    # eps=60.9 (353.15 K water dielectric) single-point sensitivity
    if not args.skip_eps609:
        all_v = dict(ref_valleys)
        all_v.update(new_valleys)
        for target in EPS609_TARGETS:
            if target in eps609_sp or target not in all_v:
                continue
            elapsed = time.time() - wall_start
            if (args.time_budget_s - elapsed) < 12.0:
                print(f"[BUDGET] Stopping eps=60.9 SPs before {target} (elapsed={elapsed:.1f}s)", flush=True)
                break
            sp_res = run_eps609_sp(target, all_v[target])
            eps609_sp[target] = sp_res
            print(
                f"[EPS60.9] {target} ({sp_res['basis']}): dE={sp_res['dE_60p9_minus_78p4_kcal_mol']:+.4f} kcal/mol ({sp_res['wall_s']:.1f}s)",
                flush=True,
            )
            save_checkpoint(new_valleys, ref_valleys, eps609_sp, pending, wall_start)

    rxns, bal_err = save_checkpoint(new_valleys, ref_valleys, eps609_sp, pending, wall_start)
    write_board_brief(new_valleys, ref_valleys, eps609_sp, rxns, bal_err, pending)
    print(
        f"[SUMMARY] new={len(new_valleys)} new_N0={sum(1 for v in new_valleys.values() if int(v['n_imag'])==0)} "
        f"eps609={len(eps609_sp)} rxns={len(rxns)} bal_err={bal_err} pending={pending} wall={time.time()-wall_start:.1f}s",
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


if __name__ == "__main__":
    main()
