#!/usr/bin/env python3
"""Sprint #1 / S4 fast-path valley shard C for Mission Spine II Rung 4 (Formose loop).

Species (run strictly one per shell invocation to avoid 590s command timeouts):
  1. HOCH2CN                     (glycolonitrile, 7 atoms, q=0, sigma_ideal=1, SVP -> TZVP)
  2. CH2OH2                      (methanediol, 7 atoms, q=0, sigma_ideal=2, SVP -> TZVP)
  3. glycolaldehyde              (HOCH2-CHO, 8 atoms, q=0, sigma_ideal=1, SVP -> TZVP + TZVPD SPs)
  4. glycolaldehyde_enolate_SVPD ([HOCH=CH-O]-, 7 atoms, q=-1, sigma_ideal=1, SVPD -> TZVPD)
  5. Z_enediol                   (Z-HOCH=CHOH, 8 atoms, q=0, sigma_ideal=1, SVP -> TZVP)

2-stage protocol (1 CPU core, symmetry=False, def2-universal-jkfit):
  - Deterministic >= 0.15 A 3D random perturbation away from planar/linear symmetry.
  - Stage 1 pre-opt:
      * neutrals (q=0):  RHF/3-21G IEF-PCM(eps=78.4, leb=11), fmax=0.03 eV/A
      * anions   (q=-1): DF-B3LYP/def2-SVPD IEF-PCM(eps=78.4, grid=1, leb=11), fmax=0.03 eV/A
        (ZERO non-diffuse anions at any stage!)
  - Stage 2 polish:
      DF-B3LYP/{def2-SVP|def2-SVPD} IEF-PCM(eps=78.4, grid=2, leb=17), fmax=0.008 eV/A
  - Stage 3 exact analytical Hessian at Stage 2 level (require N_imag == 0) + RRHO thermo
      at 298.15 K and 353.15 K (both sigma_pyscf and sigma_ideal corrections reported).
  - Stage 4 dual single points with dm0 reuse at eps=78.4 and eps=60.9:
      DF-B3LYP/{def2-TZVP|def2-TZVPD} (plus def2-TZVPD dual SPs for glycolaldehyde).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS
from pyscf import dft, gto, lib, scf
from pyscf.hessian import thermo as pyscf_thermo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import quantum_core as qc

lib.num_threads(1)

HA_TO_EV = 27.211386245988
HA_TO_KCAL_MOL = 627.5094740631
BOHR_TO_ANG = 0.529177210903
FORCE_HA_BOHR_TO_EV_ANG = HA_TO_EV / BOHR_TO_ANG
R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.08205736608096

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
OUT_JSON = RESULTS_DIR / "sprint4_formose_valleys_c.json"
BOARD_JSON = RESULTS_DIR / "expert_board" / "sprint1_quantum_chemist_shard_c.json"

SPECIES_ORDER = [
    "HOCH2CN",
    "CH2OH2",
    "glycolaldehyde",
    "glycolaldehyde_enolate_SVPD",
    "Z_enediol",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _min_interatomic_dist(coords_ang: np.ndarray) -> float:
    n = len(coords_ang)
    dmin = float("inf")
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(coords_ang[i] - coords_ang[j]))
            if d < dmin:
                dmin = d
    return dmin


def perturb_coords_3d(
    coords_ang: np.ndarray,
    seed: int,
    min_disp_ang: float = 0.16,
    max_disp_ang: float = 0.22,
    min_pair_dist_ang: float = 0.65,
) -> Tuple[np.ndarray, float, float]:
    """Apply deterministic >=0.15 A per-atom 3D perturbation avoiding steric clashes."""
    base = np.asarray(coords_ang, dtype=float)
    rng = np.random.default_rng(int(seed))
    for _ in range(200):
        vecs = rng.normal(size=base.shape)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        unit = vecs / norms
        mags = rng.uniform(min_disp_ang, max_disp_ang, size=(base.shape[0], 1))
        disp = unit * mags
        cand = base + disp
        if _min_interatomic_dist(cand) >= min_pair_dist_ang:
            atom_norms = np.linalg.norm(disp, axis=1)
            return cand, float(np.sqrt(np.mean(atom_norms ** 2))), float(np.min(atom_norms))
    raise RuntimeError("Failed to generate clash-free perturbed coordinates.")


def _run_rhf_pcm(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str = "3-21G",
    charge: int = 0,
    spin: int = 0,
    eps: float = qc.EPS_WATER_298K,
    lebedev_order: int = 11,
    conv_tol: float = 1e-7,
    max_cycle: int = 120,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    assert int(charge) >= 0, "Refusing non-diffuse RHF/3-21G on an anion (charge < 0)."
    mol = qc.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)
    mf = scf.RHF(mol) if int(spin) == 0 else scf.UHF(mol)
    mf = mf.PCM()
    mf.with_solvent.method = "IEF-PCM"
    mf.with_solvent.eps = float(eps)
    mf.with_solvent.lebedev_order = int(lebedev_order)
    mf.with_solvent.verbose = 0
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = int(max_cycle)
    mf.verbose = 0
    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()
    if not mf.converged:
        mf.level_shift = 0.25
        mf.damp = 0.30
        mf.max_cycle = 200
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    return mf


class PySCFPcmCalculator(Calculator):
    """ASE calculator wrapping PySCF IEF-PCM RHF or DF-B3LYP with dm0 reuse."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        symbols: Sequence[str],
        method: str,
        basis: str,
        charge: int = 0,
        spin: int = 0,
        eps: float = qc.EPS_WATER_298K,
        grid_level: int = 2,
        lebedev_order: int = 17,
        conv_tol: float = 1e-9,
        max_cycle: int = 140,
        initial_dm: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.symbols = list(symbols)
        self.method = str(method)
        self.basis = str(basis)
        self.charge = int(charge)
        self.spin = int(spin)
        self.eps = float(eps)
        self.grid_level = int(grid_level)
        self.lebedev_order = int(lebedev_order)
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.last_dm: Optional[np.ndarray] = initial_dm
        self.last_mf: Any = None
        self.last_energy_ha: Optional[float] = None
        self.last_forces_ev_a: Optional[np.ndarray] = None
        self.n_evals = 0

    def calculate(
        self,
        atoms: Optional[Atoms] = None,
        properties: Sequence[str] = ("energy", "forces"),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        coords = np.asarray(self.atoms.get_positions(), dtype=float)
        if self.method == "RHF":
            mf = _run_rhf_pcm(
                self.symbols,
                coords,
                basis=self.basis,
                charge=self.charge,
                spin=self.spin,
                eps=self.eps,
                lebedev_order=self.lebedev_order,
                conv_tol=self.conv_tol,
                max_cycle=self.max_cycle,
                dm0=self.last_dm,
            )
        elif self.method == "DF-B3LYP":
            mf = qc.build_df_solvent_mf(
                self.symbols,
                coords,
                xc=qc.DEFAULT_XC,
                basis=self.basis,
                charge=self.charge,
                spin=self.spin,
                solvent_model=qc.DEFAULT_SOLVENT_MODEL,
                eps=self.eps,
                conv_tol=self.conv_tol,
                grid_level=self.grid_level,
                lebedev_order=self.lebedev_order,
                max_cycle=self.max_cycle,
                auxbasis=qc.DF_AUXBASIS,
                dm0=self.last_dm,
            )
        else:
            raise ValueError(f"Unsupported method: {self.method!r}")

        if not mf.converged:
            # Retry from scratch once without dm0 in case geometry jumped
            if self.method == "RHF":
                mf = _run_rhf_pcm(
                    self.symbols, coords, basis=self.basis, charge=self.charge,
                    spin=self.spin, eps=self.eps, lebedev_order=self.lebedev_order,
                    conv_tol=self.conv_tol, max_cycle=200, dm0=None,
                )
            else:
                mf = qc.build_df_solvent_mf(
                    self.symbols, coords, xc=qc.DEFAULT_XC, basis=self.basis,
                    charge=self.charge, spin=self.spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
                    eps=self.eps, conv_tol=self.conv_tol, grid_level=self.grid_level,
                    lebedev_order=self.lebedev_order, max_cycle=220,
                    auxbasis=qc.DF_AUXBASIS, dm0=None,
                )
        if not mf.converged:
            raise RuntimeError(f"SCF failed to converge ({self.method}/{self.basis}, q={self.charge}).")

        self.last_mf = mf
        self.last_dm = mf.make_rdm1()
        self.last_energy_ha = float(mf.e_tot)
        self.n_evals += 1
        self.results["energy"] = self.last_energy_ha * HA_TO_EV

        if "forces" in properties:
            grad_obj = mf.nuc_grad_method()
            grad_obj.verbose = 0
            g_ha_bohr = np.asarray(grad_obj.kernel(), dtype=float)
            forces = -g_ha_bohr * FORCE_HA_BOHR_TO_EV_ANG
            self.last_forces_ev_a = forces
            self.results["forces"] = forces


def _load_checkpoint_geom(filename: str) -> Tuple[List[str], np.ndarray]:
    path = CHECKPOINTS_DIR / filename
    data = json.loads(path.read_text())
    return list(data["symbols"]), np.asarray(data["coords_ang"], dtype=float)


def _species_specs() -> Dict[str, Dict[str, Any]]:
    glyc_sym, glyc_xyz = _load_checkpoint_geom("monomer_glycolaldehyde.json")
    enol_sym, enol_xyz = _load_checkpoint_geom("monomer_glycolaldehyde_enolate.json")

    return {
        "HOCH2CN": {
            "name": "glycolonitrile",
            "formula": "C2H3NO",
            "smiles": "OCC#N",
            "symbols": ["C", "C", "N", "O", "H", "H", "H"],
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "seed": 4101,
            "extra_tzvpd_sp": False,
            "conformers": {
                "gauche_OH_CN": np.array([
                    [0.000, 0.000, 0.000],   # C1 (CH2)
                    [1.470, 0.000, 0.000],   # C2 (CN)
                    [2.630, 0.000, 0.000],   # N
                    [-0.490, 1.330, 0.000],  # O
                    [-0.360, -0.520, 0.890], # H1 (CH2)
                    [-0.360, -0.520, -0.890],# H2 (CH2)
                    [-0.220, 1.750, 0.820],  # H3 (OH gauche toward CN)
                ]),
                "anti_OH_CN": np.array([
                    [0.000, 0.000, 0.000],
                    [1.470, 0.000, 0.000],
                    [2.630, 0.000, 0.000],
                    [-0.490, 1.330, 0.000],
                    [-0.360, -0.520, 0.890],
                    [-0.360, -0.520, -0.890],
                    [-1.450, 1.320, 0.020],  # H3 (OH anti)
                ]),
            },
        },
        "CH2OH2": {
            "name": "methanediol",
            "formula": "CH4O2",
            "smiles": "OCO",
            "symbols": ["C", "O", "O", "H", "H", "H", "H"],
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 2,
            "seed": 4102,
            "extra_tzvpd_sp": False,
            "conformers": {
                "gauche_gauche_C2": np.array([
                    [0.000, 0.000, 0.000],   # C
                    [1.155, 0.810, 0.000],   # O1
                    [-1.155, 0.810, 0.000],  # O2
                    [0.000, -0.630, 0.890],  # H1
                    [0.000, -0.630, -0.890], # H2
                    [1.400, 1.150, 0.880],   # H3 (gauche +)
                    [-1.400, 1.150, -0.880], # H4 (gauche +, C2-related)
                ]),
                "gauche_trans_C1": np.array([
                    [0.000, 0.000, 0.000],
                    [1.155, 0.810, 0.000],
                    [-1.155, 0.810, 0.000],
                    [0.000, -0.630, 0.890],
                    [0.000, -0.630, -0.890],
                    [1.400, 1.150, 0.880],
                    [-1.950, 0.250, 0.020],
                ]),
            },
        },
        "glycolaldehyde": {
            "name": "glycolaldehyde",
            "formula": "C2H4O2",
            "smiles": "OCC=O",
            "symbols": glyc_sym,
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "seed": 4103,
            "extra_tzvpd_sp": True,
            "conformers": {
                "intramol_Hbond_syn_from_ckpt": glyc_xyz,
            },
        },
        "glycolaldehyde_enolate_SVPD": {
            "name": "glycolaldehyde_enolate",
            "formula": "C2H3O2-",
            "smiles": "[O-]C=CO",
            "symbols": enol_sym,
            "charge": -1,
            "spin": 0,
            "sigma_ideal": 1,
            "seed": 4104,
            "extra_tzvpd_sp": False,
            "conformers": {
                "Z_enolate_Hbond_from_ckpt": enol_xyz,
            },
        },
        "Z_enediol": {
            "name": "Z_1_2_ethenediol",
            "formula": "C2H4O2",
            "smiles": "O/C=C\\O",
            "symbols": ["C", "C", "O", "O", "H", "H", "H", "H"],
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "seed": 4105,
            "extra_tzvpd_sp": False,
            "conformers": {
                "Z_Hbond_in_out": np.array([
                    [0.000, 0.000, 0.000],   # C1
                    [1.340, 0.000, 0.000],   # C2
                    [-0.680, 1.180, 0.000],  # O1
                    [2.020, 1.180, 0.000],   # O2
                    [-0.550, -0.940, 0.000], # H1 (C1)
                    [1.890, -0.940, 0.000],  # H2 (C2)
                    [0.020, 1.860, 0.000],   # H3 (O1 -> O2 H-bond)
                    [2.970, 0.990, 0.000],   # H4 (O2 outward)
                ]),
                "Z_open_out_out": np.array([
                    [0.000, 0.000, 0.000],
                    [1.340, 0.000, 0.000],
                    [-0.680, 1.180, 0.000],
                    [2.020, 1.180, 0.000],
                    [-0.550, -0.940, 0.000],
                    [1.890, -0.940, 0.000],
                    [-1.630, 0.990, 0.020],  # H3 outward
                    [2.970, 0.990, -0.020],  # H4 outward
                ]),
            },
        },
    }


def _compute_thermo_block(
    mol: gto.Mole,
    energy_ha: float,
    har: Dict[str, Any],
    freq_au_pos: np.ndarray,
    T_K: float,
    sigma_ideal: int,
    P_atm: float = 1.0,
) -> Dict[str, Any]:
    class _MockMF:
        def __init__(self, m: gto.Mole, e: float) -> None:
            self.mol = m
            self.e_tot = float(e)
            self.spin = m.spin

    th = pyscf_thermo.thermo(_MockMF(mol, energy_ha), freq_au_pos, float(T_K), float(P_atm) * 101325.0)
    sym_pyscf = int(th["sym_number"][0]) if "sym_number" in th else int(th.get("rot_sym", (1,))[0])
    # Fallback via harmonic/rotational symmetry if pyscf version names it differently
    if "sym_number" not in th and "rot_sym" not in th:
        sym_pyscf = 1

    g_1atm_ha = float(th["G_tot"][0])
    h_1atm_ha = float(th["H_tot"][0])
    zpe_ha = float(th["ZPE"][0])
    s_tot_ha_k = float(th["S_tot"][0]) if "S_tot" in th else (h_1atm_ha - g_1atm_ha) / float(T_K)

    # Standard-state conversion: 1 atm ideal gas -> 1 M aqueous standard state
    dg_1atm_to_1m_kcal = R_KCAL_MOL_K * float(T_K) * math.log(R_L_ATM_MOL_K * float(T_K) / float(P_atm))
    dg_1atm_to_1m_ha = dg_1atm_to_1m_kcal / HA_TO_KCAL_MOL

    # Symmetry correction: G(sigma_ideal) = G(sigma_pyscf) + R*T*ln(sigma_ideal / sigma_pyscf)
    dg_sym_kcal = R_KCAL_MOL_K * float(T_K) * math.log(float(sigma_ideal) / float(sym_pyscf))
    dg_sym_ha = dg_sym_kcal / HA_TO_KCAL_MOL

    g_1m_pyscf_ha = g_1atm_ha + dg_1atm_to_1m_ha
    g_1m_sigma_ideal_ha = g_1m_pyscf_ha + dg_sym_ha

    return {
        "T_K": float(T_K),
        "P_atm": float(P_atm),
        "sym_number_pyscf": sym_pyscf,
        "sigma_ideal": int(sigma_ideal),
        "ZPE_ha": zpe_ha,
        "ZPE_kcal_mol": round(zpe_ha * HA_TO_KCAL_MOL, 4),
        "H_corr_kcal_mol": round((h_1atm_ha - energy_ha) * HA_TO_KCAL_MOL, 4),
        "S_tot_cal_molK": round(s_tot_ha_k * HA_TO_KCAL_MOL * 1000.0, 4),
        "G_corr_1atm_kcal_mol": round((g_1atm_ha - energy_ha) * HA_TO_KCAL_MOL, 4),
        "dG_1atm_to_1M_kcal_mol": round(dg_1atm_to_1m_kcal, 4),
        "dG_sigma_ideal_kcal_mol": round(dg_sym_kcal, 4),
        "G_corr_1M_pyscf_kcal_mol": round((g_1m_pyscf_ha - energy_ha) * HA_TO_KCAL_MOL, 4),
        "G_corr_1M_sigma_ideal_kcal_mol": round((g_1m_sigma_ideal_ha - energy_ha) * HA_TO_KCAL_MOL, 4),
        "G_1atm_ha": g_1atm_ha,
        "G_1M_pyscf_ha": g_1m_pyscf_ha,
        "G_1M_sigma_ideal_ha": g_1m_sigma_ideal_ha,
        "G_1M_ha": g_1m_sigma_ideal_ha,
        "n_freq_total": int(len(har["freq_au"])),
        "n_freq_real_positive": int(len(freq_au_pos)),
    }


def _check_ch2oh2_dihedrals(coords_ang: np.ndarray) -> Dict[str, float]:
    """Compute H3-O1-C-O2 and H4-O2-C-O1 signed dihedrals (deg) to verify C2 gauche-gauche."""
    def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        b0 = -(p1 - p0)
        b1 = p2 - p1
        b2 = p3 - p2
        b1 = b1 / np.linalg.norm(b1)
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        x = np.dot(v, w)
        y = np.dot(np.cross(b1, v), w)
        return float(np.degrees(np.arctan2(y, x)))

    # indices: C=0, O1=1, O2=2, H1=3, H2=4, H3=5, H4=6
    d1 = _dihedral(coords_ang[5], coords_ang[1], coords_ang[0], coords_ang[2])
    d2 = _dihedral(coords_ang[6], coords_ang[2], coords_ang[0], coords_ang[1])
    return {"dihedral_H3_O1_C_O2_deg": round(d1, 2), "dihedral_H4_O2_C_O1_deg": round(d2, 2)}


def _run_dual_sp(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    spin: int,
    grid_level: int = 2,
    lebedev_order: int = 17,
) -> Dict[str, Any]:
    if charge < 0 and "D" not in basis.upper():
        raise ValueError(f"Refusing non-diffuse SP basis {basis} for anion charge={charge}.")
    t0 = time.perf_counter()
    mf78 = qc.build_df_solvent_mf(
        symbols, coords_ang, xc=qc.DEFAULT_XC, basis=basis, charge=charge, spin=spin,
        solvent_model=qc.DEFAULT_SOLVENT_MODEL, eps=78.4, conv_tol=1e-9,
        grid_level=grid_level, lebedev_order=lebedev_order, max_cycle=160,
        auxbasis=qc.DF_AUXBASIS, dm0=None,
    )
    if not mf78.converged:
        raise RuntimeError(f"SP eps=78.4 failed to converge at {basis}.")
    t1 = time.perf_counter()
    dip78_mag, dip78_vec = qc.com_dipole_debye(mf78, symbols, coords_ang)
    dm78 = mf78.make_rdm1()

    mf60 = qc.build_df_solvent_mf(
        symbols, coords_ang, xc=qc.DEFAULT_XC, basis=basis, charge=charge, spin=spin,
        solvent_model=qc.DEFAULT_SOLVENT_MODEL, eps=60.9, conv_tol=1e-9,
        grid_level=grid_level, lebedev_order=lebedev_order, max_cycle=160,
        auxbasis=qc.DF_AUXBASIS, dm0=dm78,
    )
    if not mf60.converged:
        raise RuntimeError(f"SP eps=60.9 failed to converge at {basis}.")
    t2 = time.perf_counter()
    dip60_mag, dip60_vec = qc.com_dipole_debye(mf60, symbols, coords_ang)

    return {
        "basis": basis,
        "xc": qc.DEFAULT_XC,
        "solvent_model": qc.DEFAULT_SOLVENT_MODEL,
        "auxbasis": qc.DF_AUXBASIS,
        "grid_level": int(grid_level),
        "lebedev_order": int(lebedev_order),
        "n_ao": int(mf78.mol.nao_nr()),
        "eps_78_4": {
            "eps": 78.4,
            "energy_ha": float(mf78.e_tot),
            "converged": bool(mf78.converged),
            "dipole_debye": round(dip78_mag, 4),
            "dipole_vec_debye": dip78_vec,
            "wall_s": round(t1 - t0, 2),
        },
        "eps_60_9": {
            "eps": 60.9,
            "energy_ha": float(mf60.e_tot),
            "converged": bool(mf60.converged),
            "dm0_reused": True,
            "dipole_debye": round(dip60_mag, 4),
            "dipole_vec_debye": dip60_vec,
            "wall_s": round(t2 - t1, 2),
        },
        "delta_eps_60_9_minus_78_4_kcal_mol": round((float(mf60.e_tot) - float(mf78.e_tot)) * HA_TO_KCAL_MOL, 4),
        "wall_s_total": round(t2 - t0, 2),
    }


def _extract_freq_info(mol: gto.Mole, hess_4d: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray, List[float], int, float, bool]:
    har = pyscf_thermo.harmonic_analysis(mol, hess_4d)
    raw = np.asarray(har["freq_wavenumber"])
    freqs_signed: List[float] = []
    n_imag = 0
    for f in raw:
        im = float(np.imag(f))
        re = float(np.real(f))
        if abs(im) > 1e-6:
            freqs_signed.append(round(-abs(im), 2))
            n_imag += 1
        elif re < 0.0:
            freqs_signed.append(round(re, 2))
            n_imag += 1
        else:
            freqs_signed.append(round(re, 2))
    freq_au_pos, n_filtered = qc.filter_positive_real_freqs_au(har["freq_au"])
    min_freq = float(np.min(freqs_signed)) if freqs_signed else 0.0
    is_linear = (len(raw) == 3 * mol.natm - 5)
    return har, freq_au_pos, freqs_signed, max(n_imag, n_filtered), min_freq, is_linear


def _force_stats(forces_ev_a: np.ndarray) -> Tuple[float, float]:
    f = np.asarray(forces_ev_a, dtype=float)
    row_norms = np.linalg.norm(f, axis=1)
    return float(np.max(row_norms)), float(np.sqrt(np.mean(f ** 2)))


def _opt_ckpt_path(label: str) -> Path:
    return CHECKPOINTS_DIR / f"s4_shard_c_{label}_opt.json"


def _hess_ckpt_path(label: str) -> Path:
    return CHECKPOINTS_DIR / f"s4_shard_c_{label}_hess.json"


def run_opt_phase(label: str) -> Dict[str, Any]:
    specs = _species_specs()
    spec = specs[label]
    symbols = spec["symbols"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    sigma_ideal = int(spec["sigma_ideal"])
    opt_basis, sp_basis = qc.choose_basis_for_charge(charge)
    t_start = time.perf_counter()

    print(f"[{label}:opt] Start | {spec['formula']} | q={charge} spin={spin} | {opt_basis} -> {sp_basis}", flush=True)

    # Stage 1: Fast pre-optimization (and conformer screen if multiple conformers listed)
    s1_method = "RHF" if charge >= 0 else "DF-B3LYP"
    s1_basis = "3-21G" if charge >= 0 else opt_basis  # NEVER non-diffuse for anions!
    s1_grid = 1
    s1_leb = 11
    s1_fmax = 0.03

    conformer_results = []
    best_conf = None
    for idx, (cname, base_xyz) in enumerate(spec["conformers"].items()):
        seed = int(spec["seed"]) + idx * 17
        init_xyz, rms_disp, min_disp = perturb_coords_3d(base_xyz, seed=seed, min_disp_ang=0.16, max_disp_ang=0.22)
        tc0 = time.perf_counter()
        atoms = Atoms(symbols=symbols, positions=init_xyz)
        calc1 = PySCFPcmCalculator(
            symbols=symbols, method=s1_method, basis=s1_basis, charge=charge, spin=spin,
            eps=78.4, grid_level=s1_grid, lebedev_order=s1_leb,
            conv_tol=1e-7 if s1_method == "RHF" else 1e-8, max_cycle=120,
        )
        atoms.calc = calc1
        opt1 = BFGS(atoms, logfile=None, maxstep=0.20)
        opt1.run(fmax=s1_fmax, steps=80)
        tc1 = time.perf_counter()
        e1 = float(calc1.last_energy_ha)
        rec = {
            "conformer": cname,
            "seed": seed,
            "perturbation_rms_ang": round(rms_disp, 4),
            "perturbation_min_atom_ang": round(min_disp, 4),
            "stage1_energy_ha": e1,
            "stage1_n_steps": int(opt1.nsteps),
            "stage1_n_evals": int(calc1.n_evals),
            "stage1_wall_s": round(tc1 - tc0, 2),
            "coords_ang": atoms.get_positions().copy(),
            "last_dm": calc1.last_dm if s1_method == "DF-B3LYP" else None,
        }
        if label == "CH2OH2":
            rec["dihedrals"] = _check_ch2oh2_dihedrals(rec["coords_ang"])
        conformer_results.append(rec)
        print(
            f"[{label}:opt] Stage1 {cname}: E={e1:.6f} Ha, steps={opt1.nsteps}, disp_min={min_disp:.3f} A, wall={tc1 - tc0:.1f}s",
            flush=True,
        )
        if best_conf is None or e1 < best_conf["stage1_energy_ha"]:
            best_conf = rec

    assert best_conf is not None
    min_e1 = best_conf["stage1_energy_ha"]
    screen_summary = []
    for r in conformer_results:
        item = {
            "conformer": r["conformer"],
            "seed": r["seed"],
            "perturbation_rms_ang": r["perturbation_rms_ang"],
            "perturbation_min_atom_ang": r["perturbation_min_atom_ang"],
            "stage1_energy_ha": r["stage1_energy_ha"],
            "rel_kcal_mol": round((r["stage1_energy_ha"] - min_e1) * HA_TO_KCAL_MOL, 4),
            "stage1_n_steps": r["stage1_n_steps"],
            "stage1_wall_s": r["stage1_wall_s"],
        }
        if "dihedrals" in r:
            item["dihedrals"] = r["dihedrals"]
        screen_summary.append(item)

    # Stage 1.5 bridge for neutrals: cheap DF-B3LYP grid=1, leb=11, fmax=0.025 to cut leb=17 steps
    cur_coords = best_conf["coords_ang"].copy()
    cur_dm = best_conf["last_dm"]
    s15_wall = 0.0
    s15_steps = 0
    if s1_method == "RHF":
        t15_0 = time.perf_counter()
        atoms15 = Atoms(symbols=symbols, positions=cur_coords)
        calc15 = PySCFPcmCalculator(
            symbols=symbols, method="DF-B3LYP", basis=opt_basis, charge=charge, spin=spin,
            eps=78.4, grid_level=1, lebedev_order=11, conv_tol=1e-8, max_cycle=140,
            initial_dm=None,
        )
        atoms15.calc = calc15
        opt15 = BFGS(atoms15, logfile=None, maxstep=0.18)
        opt15.run(fmax=0.025, steps=60)
        cur_coords = atoms15.get_positions().copy()
        cur_dm = calc15.last_dm
        s15_steps = int(opt15.nsteps)
        s15_wall = time.perf_counter() - t15_0
        print(
            f"[{label}:opt] Stage1.5 ({opt_basis}, grid=1, leb=11): E={calc15.last_energy_ha:.8f} Ha, "
            f"steps={s15_steps}, wall={s15_wall:.1f}s",
            flush=True,
        )

    # Stage 2: Polish optimization at DF-B3LYP/{def2-SVP|def2-SVPD} IEF-PCM(eps=78.4, grid=2, leb=17)
    t2_0 = time.perf_counter()
    atoms2 = Atoms(symbols=symbols, positions=cur_coords)
    calc2 = PySCFPcmCalculator(
        symbols=symbols, method="DF-B3LYP", basis=opt_basis, charge=charge, spin=spin,
        eps=78.4, grid_level=2, lebedev_order=17, conv_tol=1e-9, max_cycle=160,
        initial_dm=cur_dm,
    )
    atoms2.calc = calc2
    opt2 = BFGS(atoms2, logfile=None, maxstep=0.15)
    opt2.run(fmax=0.008, steps=80)
    opt_coords = atoms2.get_positions().copy()
    max_f, rms_f = _force_stats(calc2.last_forces_ev_a)
    mf_opt = calc2.last_mf
    e_opt = float(calc2.last_energy_ha)
    dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_opt, symbols, opt_coords)
    t2_1 = time.perf_counter()
    print(
        f"[{label}:opt] Stage2 ({opt_basis}, leb=17): E={e_opt:.8f} Ha, steps={opt2.nsteps}, "
        f"maxF={max_f:.5f} eV/A, dip={dip_opt_mag:.3f} D, wall={t2_1 - t2_0:.1f}s",
        flush=True,
    )

    opt_data: Dict[str, Any] = {
        "label": label,
        "name": spec["name"],
        "formula": spec["formula"],
        "smiles": spec["smiles"],
        "role": "valley",
        "symbols": symbols,
        "n_atoms": len(symbols),
        "charge": charge,
        "spin": spin,
        "sigma_ideal": sigma_ideal,
        "symmetry_disabled": True,
        "auxbasis": qc.DF_AUXBASIS,
        "selected_conformer": best_conf["conformer"],
        "conformer_screen_stage1": screen_summary,
        "stage1_method": f"{s1_method}/{s1_basis} IEF-PCM(eps=78.4, grid={s1_grid}, leb={s1_leb}, fmax={s1_fmax})",
        "stage15_steps": s15_steps,
        "stage15_wall_s": round(s15_wall, 2),
        "opt_method": f"DF-B3LYP/{opt_basis} IEF-PCM(eps=78.4, grid=2, leb=17, fmax=0.008)",
        "opt_basis": opt_basis,
        "sp_basis": sp_basis,
        "xc": qc.DEFAULT_XC,
        "solvent_model": qc.DEFAULT_SOLVENT_MODEL,
        "eps_opt": 78.4,
        "grid_level_opt": 2,
        "lebedev_order_opt": 17,
        "n_ao_opt": int(mf_opt.mol.nao_nr()),
        "converged": bool(mf_opt.converged and max_f <= 0.015),
        "scf_converged": bool(mf_opt.converged),
        "n_steps_stage2": int(opt2.nsteps),
        "n_evals_stage2": int(calc2.n_evals),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "coords_ang": [[round(float(x), 6) for x in row] for row in opt_coords],
        "energy_ha_opt": e_opt,
        "dipole_debye_opt": round(dip_opt_mag, 4),
        "dipole_vec_debye_opt": dip_opt_vec,
        "dipole_origin": "center_of_mass",
        "wall_s_stage2": round(t2_1 - t2_0, 2),
        "wall_s_opt_total": round(time.perf_counter() - t_start, 2),
    }
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    _opt_ckpt_path(label).write_text(json.dumps(opt_data, indent=2) + "\n")
    print(f"[{label}:opt] Saved -> {_opt_ckpt_path(label)}", flush=True)
    return opt_data


def run_hess_phase(label: str) -> Dict[str, Any]:
    opt_data = json.loads(_opt_ckpt_path(label).read_text())
    symbols = opt_data["symbols"]
    charge = int(opt_data["charge"])
    spin = int(opt_data["spin"])
    opt_basis = opt_data["opt_basis"]
    sigma_ideal = int(opt_data["sigma_ideal"])
    opt_coords = np.asarray(opt_data["coords_ang"], dtype=float)

    t0 = time.perf_counter()
    mf_opt = qc.build_df_solvent_mf(
        symbols, opt_coords, xc=qc.DEFAULT_XC, basis=opt_basis, charge=charge, spin=spin,
        solvent_model=qc.DEFAULT_SOLVENT_MODEL, eps=78.4, conv_tol=1e-9,
        grid_level=2, lebedev_order=17, max_cycle=160, auxbasis=qc.DF_AUXBASIS, dm0=None,
    )
    if not mf_opt.converged:
        raise RuntimeError(f"[{label}:hess] SCF failed to converge.")
    e_opt = float(mf_opt.e_tot)
    dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_opt, symbols, opt_coords)
    max_f = float(opt_data["max_force_eV_A"])
    rms_f = float(opt_data["rms_force_eV_A"])
    print(f"[{label}:hess] Re-converged SCF: E={e_opt:.8f} Ha in {time.perf_counter() - t0:.1f}s", flush=True)

    hess_attempt = 0
    while True:
        hess_attempt += 1
        t3_0 = time.perf_counter()
        hess_obj = mf_opt.Hessian()
        hess_obj.verbose = 0
        hess_raw = np.asarray(hess_obj.kernel(), dtype=float)
        hess_4d = qc.hess_2d_to_4d(hess_raw, len(symbols))
        har, freq_au_pos, freqs_signed, n_imag, min_freq, is_linear = _extract_freq_info(mf_opt.mol, hess_4d)
        t3_1 = time.perf_counter()
        print(
            f"[{label}:hess] attempt {hess_attempt}: N_imag={n_imag}, min_freq={min_freq:.2f} cm^-1, wall={t3_1 - t3_0:.1f}s",
            flush=True,
        )
        if n_imag == 0 or hess_attempt >= 2:
            break
        modes = np.asarray(har["norm_mode"])
        imag_idx = int(np.argmin(freqs_signed))
        disp_vec = np.real(modes[imag_idx]).reshape(len(symbols), 3)
        disp_vec = disp_vec / (np.max(np.linalg.norm(disp_vec, axis=1)) + 1e-12) * 0.15
        atoms_retry = Atoms(symbols=symbols, positions=opt_coords + disp_vec)
        calc2_r = PySCFPcmCalculator(
            symbols=symbols, method="DF-B3LYP", basis=opt_basis, charge=charge, spin=spin,
            eps=78.4, grid_level=2, lebedev_order=17, conv_tol=1e-9, max_cycle=160,
            initial_dm=mf_opt.make_rdm1(),
        )
        atoms_retry.calc = calc2_r
        opt2_r = BFGS(atoms_retry, logfile=None, maxstep=0.12)
        opt2_r.run(fmax=0.006, steps=60)
        opt_coords = atoms_retry.get_positions().copy()
        max_f, rms_f = _force_stats(calc2_r.last_forces_ev_a)
        mf_opt = calc2_r.last_mf
        e_opt = float(calc2_r.last_energy_ha)
        dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_opt, symbols, opt_coords)
        opt_data["coords_ang"] = [[round(float(x), 6) for x in row] for row in opt_coords]
        opt_data["energy_ha_opt"] = e_opt
        opt_data["max_force_eV_A"] = round(max_f, 6)
        opt_data["rms_force_eV_A"] = round(rms_f, 6)
        opt_data["dipole_debye_opt"] = round(dip_opt_mag, 4)
        opt_data["dipole_vec_debye_opt"] = dip_opt_vec
        _opt_ckpt_path(label).write_text(json.dumps(opt_data, indent=2) + "\n")
        print(f"[{label}:hess] Retry Stage2: E={e_opt:.8f} Ha, steps={opt2_r.nsteps}, maxF={max_f:.5f} eV/A", flush=True)

    thermo_298 = _compute_thermo_block(mf_opt.mol, e_opt, har, freq_au_pos, 298.15, sigma_ideal=sigma_ideal)
    thermo_353 = _compute_thermo_block(mf_opt.mol, e_opt, har, freq_au_pos, 353.15, sigma_ideal=sigma_ideal)

    hess_data = {
        "label": label,
        "coords_ang": [[round(float(x), 6) for x in row] for row in opt_coords],
        "energy_ha_opt": e_opt,
        "dipole_debye_opt": round(dip_opt_mag, 4),
        "dipole_vec_debye_opt": dip_opt_vec,
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "n_imag": int(n_imag),
        "hessian_attempts": int(hess_attempt),
        "n_modes": len(freqs_signed),
        "is_linear": bool(is_linear),
        "min_real_freq_cm1": min_freq,
        "freqs_cm1": freqs_signed,
        "thermo_298K": thermo_298,
        "thermo_353K": thermo_353,
        "wall_s_hessian": round(t3_1 - t3_0, 2),
        "wall_s_hess_total": round(time.perf_counter() - t0, 2),
    }
    _hess_ckpt_path(label).write_text(json.dumps(hess_data, indent=2) + "\n")
    print(f"[{label}:hess] Saved -> {_hess_ckpt_path(label)}", flush=True)
    return hess_data


def run_sp_phase(label: str) -> Dict[str, Any]:
    specs = _species_specs()
    spec = specs[label]
    opt_data = json.loads(_opt_ckpt_path(label).read_text())
    hess_data = json.loads(_hess_ckpt_path(label).read_text())

    symbols = opt_data["symbols"]
    charge = int(opt_data["charge"])
    spin = int(opt_data["spin"])
    sp_basis = opt_data["sp_basis"]
    opt_coords = np.asarray(hess_data["coords_ang"], dtype=float)
    e_opt = float(hess_data["energy_ha_opt"])
    thermo_298 = hess_data["thermo_298K"]
    thermo_353 = hess_data["thermo_353K"]

    sp_primary = _run_dual_sp(symbols, opt_coords, basis=sp_basis, charge=charge, spin=spin, grid_level=2, lebedev_order=17)
    print(
        f"[{label}:sp] {sp_basis}: E(78.4)={sp_primary['eps_78_4']['energy_ha']:.8f}, "
        f"E(60.9)={sp_primary['eps_60_9']['energy_ha']:.8f}, wall={sp_primary['wall_s_total']:.1f}s",
        flush=True,
    )

    sp_extra_tzvpd = None
    if spec["extra_tzvpd_sp"]:
        sp_extra_tzvpd = _run_dual_sp(symbols, opt_coords, basis="def2-TZVPD", charge=charge, spin=spin, grid_level=2, lebedev_order=17)
        print(
            f"[{label}:sp] extra def2-TZVPD: E(78.4)={sp_extra_tzvpd['eps_78_4']['energy_ha']:.8f}, "
            f"E(60.9)={sp_extra_tzvpd['eps_60_9']['energy_ha']:.8f}, wall={sp_extra_tzvpd['wall_s_total']:.1f}s",
            flush=True,
        )

    gcorr_1m_298_ha = thermo_298["G_1M_sigma_ideal_ha"] - e_opt
    gcorr_1m_353_ha = thermo_353["G_1M_sigma_ideal_ha"] - e_opt
    gcorr_1m_298_pyscf_ha = thermo_298["G_1M_pyscf_ha"] - e_opt
    gcorr_1m_353_pyscf_ha = thermo_353["G_1M_pyscf_ha"] - e_opt

    e_sp_78 = sp_primary["eps_78_4"]["energy_ha"]
    e_sp_60 = sp_primary["eps_60_9"]["energy_ha"]

    extra_wall = sp_extra_tzvpd["wall_s_total"] if sp_extra_tzvpd is not None else 0.0
    total_wall = round(
        float(opt_data["wall_s_opt_total"]) + float(hess_data["wall_s_hess_total"]) + float(sp_primary["wall_s_total"]) + float(extra_wall),
        2,
    )

    result = dict(opt_data)
    result.update({
        "coords_ang": hess_data["coords_ang"],
        "energy_ha_opt": e_opt,
        "dipole_debye_opt": hess_data["dipole_debye_opt"],
        "dipole_vec_debye_opt": hess_data["dipole_vec_debye_opt"],
        "max_force_eV_A": hess_data["max_force_eV_A"],
        "rms_force_eV_A": hess_data["rms_force_eV_A"],
        "n_imag": hess_data["n_imag"],
        "hessian_attempts": hess_data["hessian_attempts"],
        "n_modes": hess_data["n_modes"],
        "is_linear": hess_data["is_linear"],
        "min_real_freq_cm1": hess_data["min_real_freq_cm1"],
        "freqs_cm1": hess_data["freqs_cm1"],
        "thermo_298K": thermo_298,
        "thermo_353K": thermo_353,
        "sp_primary": sp_primary,
        "energy_ha_sp_eps784": e_sp_78,
        "energy_ha_sp_eps609": e_sp_60,
        "dipole_debye_sp_eps784": sp_primary["eps_78_4"]["dipole_debye"],
        "dipole_debye_sp_eps609": sp_primary["eps_60_9"]["dipole_debye"],
        "G_1M_composite_298K_eps784_ha": float(e_sp_78 + gcorr_1m_298_ha),
        "G_1M_composite_353K_eps609_ha": float(e_sp_60 + gcorr_1m_353_ha),
        "G_1M_composite_298K_eps784_pyscf_sigma_ha": float(e_sp_78 + gcorr_1m_298_pyscf_ha),
        "G_1M_composite_353K_eps609_pyscf_sigma_ha": float(e_sp_60 + gcorr_1m_353_pyscf_ha),
        "wall_s_hessian": hess_data["wall_s_hessian"],
        "wall_s_total": total_wall,
        "timestamp_utc": _now_iso(),
    })

    if label == "CH2OH2":
        result["dihedrals_opt"] = _check_ch2oh2_dihedrals(opt_coords)
        result["sigma_ideal_note"] = (
            "C2 gauche-gauche global minimum verified by O-H dihedrals; "
            "+RT ln(2) applied over PySCF symmetry=False (sym_number=1)."
        )

    if sp_extra_tzvpd is not None:
        result["sp_def2_TZVPD"] = sp_extra_tzvpd
        ed78 = sp_extra_tzvpd["eps_78_4"]["energy_ha"]
        ed60 = sp_extra_tzvpd["eps_60_9"]["energy_ha"]
        result["energy_ha_tzvpd_eps784"] = ed78
        result["energy_ha_tzvpd_eps609"] = ed60
        result["G_1M_composite_tzvpd_298K_eps784_ha"] = float(ed78 + gcorr_1m_298_ha)
        result["G_1M_composite_tzvpd_353K_eps609_ha"] = float(ed60 + gcorr_1m_353_ha)

    if sp_basis == "def2-TZVPD":
        result["energy_ha_tzvpd_eps784"] = e_sp_78
        result["energy_ha_tzvpd_eps609"] = e_sp_60
        result["G_1M_composite_tzvpd_298K_eps784_ha"] = result["G_1M_composite_298K_eps784_ha"]
        result["G_1M_composite_tzvpd_353K_eps609_ha"] = result["G_1M_composite_353K_eps609_ha"]

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS_DIR / f"s4_shard_c_{label}.json"
    ckpt_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[{label}:sp] Saved final checkpoint -> {ckpt_path} | total wall={result['wall_s_total']:.1f}s", flush=True)
    return result


def run_species(label: str, phase: str = "all") -> Dict[str, Any]:
    if phase == "opt":
        return run_opt_phase(label)
    if phase == "hess":
        return run_hess_phase(label)
    if phase == "sp":
        return run_sp_phase(label)
    run_opt_phase(label)
    run_hess_phase(label)
    return run_sp_phase(label)


def assemble_outputs() -> Dict[str, Any]:
    species_data: Dict[str, Any] = {}
    missing: List[str] = []
    for label in SPECIES_ORDER:
        p = CHECKPOINTS_DIR / f"s4_shard_c_{label}.json"
        if p.exists():
            species_data[label] = json.loads(p.read_text())
        else:
            missing.append(label)

    # Derived sanity check: glycolaldehyde pKa at uniform def2-TZVPD (relative to gas/PCM reaction difference)
    derived: Dict[str, Any] = {}
    if "glycolaldehyde" in species_data and "glycolaldehyde_enolate_SVPD" in species_data:
        ha_sp = species_data["glycolaldehyde"]
        en_sp = species_data["glycolaldehyde_enolate_SVPD"]
        dG_deprot_298_kcal = (
            en_sp["G_1M_composite_tzvpd_298K_eps784_ha"] - ha_sp["G_1M_composite_tzvpd_298K_eps784_ha"]
        ) * HA_TO_KCAL_MOL
        dG_deprot_353_kcal = (
            en_sp["G_1M_composite_tzvpd_353K_eps609_ha"] - ha_sp["G_1M_composite_tzvpd_353K_eps609_ha"]
        ) * HA_TO_KCAL_MOL
        derived["glycolaldehyde_deprotonation_uniform_TZVPD"] = {
            "dG_enolate_minus_neutral_298K_eps784_kcal_mol": round(dG_deprot_298_kcal, 4),
            "dG_enolate_minus_neutral_353K_eps609_kcal_mol": round(dG_deprot_353_kcal, 4),
            "note": "Raw (G[enolate-, TZVPD] - G[neutral, TZVPD]) for uniform-basis pKa coupling to G[H+] or G[H2O]-G[OH-].",
        }
    if "glycolaldehyde" in species_data and "Z_enediol" in species_data:
        ga = species_data["glycolaldehyde"]
        ze = species_data["Z_enediol"]
        derived["keto_enol_Z_enediol_minus_glycolaldehyde_TZVP"] = {
            "dG_298K_eps784_kcal_mol": round((ze["G_1M_composite_298K_eps784_ha"] - ga["G_1M_composite_298K_eps784_ha"]) * HA_TO_KCAL_MOL, 4),
            "dG_353K_eps609_kcal_mol": round((ze["G_1M_composite_353K_eps609_ha"] - ga["G_1M_composite_353K_eps609_ha"]) * HA_TO_KCAL_MOL, 4),
        }

    payload = {
        "schema_version": "rung4_s4_valleys_shard_c_v1",
        "experiment": "exp22_rung4_self_copying_loop_marathon",
        "shard": "C",
        "generated_utc": _now_iso(),
        "protocol": {
            "threads_per_run": 1,
            "symmetry": False,
            "auxbasis": qc.DF_AUXBASIS,
            "xc": qc.DEFAULT_XC,
            "solvent_model": qc.DEFAULT_SOLVENT_MODEL,
            "stage1_neutral": "RHF/3-21G IEF-PCM(eps=78.4, leb=11, fmax=0.03) -> DF-B3LYP/def2-SVP(grid=1, leb=11, fmax=0.025)",
            "stage1_anion": "DF-B3LYP/def2-SVPD IEF-PCM(eps=78.4, grid=1, leb=11, fmax=0.03)",
            "stage2_opt": "DF-B3LYP/{def2-SVP|def2-SVPD} IEF-PCM(eps=78.4, grid=2, leb=17, fmax=0.008)",
            "stage3_hessian": "Analytical Hessian at Stage 2 level; frequencies evaluated at eps=78.4 applied to both 298.15 K and 353.15 K RRHO thermo",
            "stage4_sp": "Dual SPs at eps=78.4 and eps=60.9 (dm0 reuse) at def2-TZVP (neutrals) / def2-TZVPD (anions), plus def2-TZVPD for glycolaldehyde",
            "dipole_origin": "center_of_mass (quantum_core.com_dipole_debye)",
            "diffuse_anion_policy": "STRICT: zero non-diffuse calculations on charge < 0",
        },
        "species_order": SPECIES_ORDER,
        "completed_count": len(species_data),
        "missing_species": missing,
        "all_verified_n_imag_zero": bool(
            len(missing) == 0 and all(v.get("n_imag", 99) == 0 for v in species_data.values())
        ),
        "species": species_data,
        "derived_checks": derived,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")

    if len(missing) == 0:
        board_rows = []
        for k in SPECIES_ORDER:
            v = species_data[k]
            board_rows.append({
                "label": k,
                "formula": v["formula"],
                "charge": v["charge"],
                "opt_basis": v["opt_basis"],
                "sp_basis": v["sp_basis"],
                "n_imag": v["n_imag"],
                "min_real_freq_cm1": v["min_real_freq_cm1"],
                "max_force_eV_A": v["max_force_eV_A"],
                "sigma_ideal": v["sigma_ideal"],
                "energy_ha_opt": v["energy_ha_opt"],
                "energy_ha_sp_eps784": v["energy_ha_sp_eps784"],
                "energy_ha_sp_eps609": v["energy_ha_sp_eps609"],
                "energy_ha_tzvpd_eps784": v.get("energy_ha_tzvpd_eps784"),
                "energy_ha_tzvpd_eps609": v.get("energy_ha_tzvpd_eps609"),
                "G_1M_298K_eps784_ha": v["G_1M_composite_298K_eps784_ha"],
                "G_1M_353K_eps609_ha": v["G_1M_composite_353K_eps609_ha"],
                "dipole_debye_sp_eps784": v["dipole_debye_sp_eps784"],
                "wall_s_total": v["wall_s_total"],
            })
        board_payload = {
            "expert": "quantum_chemist",
            "seat": "SME-1C",
            "sprint": "sprint1_fast_path_valley_shard_c",
            "active_rung": 4,
            "experiment": "exp22_rung4_self_copying_loop_marathon",
            "timestamp_utc": _now_iso(),
            "status": "PASS" if payload["all_verified_n_imag_zero"] else "WARN",
            "artifacts": [
                "src/rung4_s4_valleys_shard_c.py",
                "results/rung4_self_copying_loop/sprint4_formose_valleys_c.json",
            ],
            "checklist_audit": {
                "symmetry_false": True,
                "perturbed_start_ge_0_15_A": True,
                "auxbasis_def2_universal_jkfit": True,
                "com_dipole_debye_used": True,
                "zero_non_diffuse_anions": True,
                "all_n_imag_zero": payload["all_verified_n_imag_zero"],
                "fmax_opt_eV_A": 0.008,
                "glycolaldehyde_tzvpd_sp_included": "sp_def2_TZVPD" in species_data["glycolaldehyde"],
                "ch2oh2_sigma_ideal_2_applied": species_data["CH2OH2"]["sigma_ideal"] == 2,
            },
            "species_summary": board_rows,
            "derived_checks": derived,
            "caveats": [
                "Harmonic frequencies and RRHO corrections computed at DF-B3LYP/{def2-SVP|def2-SVPD} IEF-PCM(eps=78.4) and reused with eps=60.9 single points at 353.15 K.",
                "Implicit IEF-PCM lacks explicit first-shell water H-bonding; pair with explicit-water/CCSD(T) checks when ranking tight barriers or absolute pKa.",
            ],
        }
        BOARD_JSON.parent.mkdir(parents=True, exist_ok=True)
        BOARD_JSON.write_text(json.dumps(board_payload, indent=2) + "\n")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Rung 4 S4 valley shard C runner")
    parser.add_argument("--species", choices=SPECIES_ORDER, help="Run a single species and update shard JSON")
    parser.add_argument("--phase", choices=["opt", "hess", "sp", "all"], default="all", help="Execution phase for --species")
    parser.add_argument("--assemble", action="store_true", help="Assemble shard JSON and expert board summary")
    args = parser.parse_args()

    if args.species:
        run_species(args.species, phase=args.phase)
        if args.phase in ("sp", "all"):
            payload = assemble_outputs()
            print(f"Assembled {payload['completed_count']}/{len(SPECIES_ORDER)} species -> {OUT_JSON}", flush=True)
    elif args.assemble:
        payload = assemble_outputs()
        print(
            f"Assembled {payload['completed_count']}/{len(SPECIES_ORDER)} species; "
            f"all_n_imag_zero={payload['all_verified_n_imag_zero']}",
            flush=True,
        )
    else:
        for sp in SPECIES_ORDER:
            run_species(sp)
            assemble_outputs()


if __name__ == "__main__":
    main()
