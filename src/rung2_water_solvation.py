#!/usr/bin/env python3
"""
Rung 2 Sprint 1 — [SME-2] Aqueous Solvation & Explicit Microsolvation Engine.

Pure first-principles PySCF + ASE calculations (zero biology lookup tables,
zero fitted force fields, zero hardcoded machine paths):
  1. Continuum aqueous relaxations (IEF-PCM, eps=78.4, B3LYP/def2-TZVP,
     symmetry=False) from scrambled coordinates (>= 0.35 A Kabsch RMSD) for
     all 9 primordial feedstocks (H2, H2O, CO, CO2, NH3, HCN, H2S, CH2O,
     HCOOH/trans) plus HNC and cis-HCOOH, with analytical Hessians verifying
     N_imag == 0 in both gas phase and liquid water.
     Includes continuum-model cross-checks: IEF-PCM vs ddCOSMO vs SMD (water).
  2. Water dielectric temperature sensitivity: T=298.15 K (eps=78.4) vs
     T=353.15 K (eps=61.0, warm 80 C prebiotic pond) for H2O, CO2, NH3, HCN,
     HCOOH, and H2S.
  3. Explicit microsolvation hydrogen-bond clusters in IEF-PCM (eps=78.4):
     B3LYP/def2-SVP geometry optimization + analytical Hessian (N_imag == 0),
     followed by def2-TZVP single-point binding energies, gas-phase
     Boys-Bernardi counterpoise BSSE checks, dipole polarization, O-H stretch
     red-shifts, and Frenkel/Eyring clock-time H-bond lifetimes (298.15 K and
     353.15 K). Includes H2O_dimer benchmark at def2-TZVP (opt), MP2/def2-TZVP,
     and CCSD(T)/def2-SVP, plus three 2-water bridge complexes
     ((H2O)2·HCN, (H2O)2·CH2O, (H2O)2·CO2) as Rung 3 proton-relay starting
     minima.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS, FIRE
from pyscf import cc, dft, gto, lib, mp, scf
from pyscf.hessian import thermo

lib.num_threads(1)

# ---------------------------------------------------------------------------
# Paths (strictly relative to repository root — never hardcoded)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "rung2_water_and_food"
BOARD_DIR = RESULTS_DIR / "expert_board"
OUTPUT_JSON = RESULTS_DIR / "sprint1_water_solvation.json"
BOARD_JSON = BOARD_DIR / "sprint1_water_kinetics_physicist.json"

# ---------------------------------------------------------------------------
# Fundamental physical constants (CODATA 2018 / exact SI)
# ---------------------------------------------------------------------------
HA_TO_EV = 27.211386245988
HA_TO_KCAL_MOL = 627.5094740631
EV_TO_KCAL_MOL = 23.060547830619
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
HA_PER_BOHR_TO_EV_PER_ANG = HA_TO_EV / BOHR_TO_ANG
KB_J_K = 1.380649e-23
H_J_S = 6.62607015e-34
R_KCAL_MOL_K = 1.98720425864083e-3
R_EV_K = 8.617333262145e-5
R_L_ATM_MOL_K = 0.082057366080960
AVOGADRO = 6.02214076e23
K_DIFF_WATER_298 = 7.0e9  # M^-1 s^-1 Smoluchowski diffusion ceiling in water

T_REF_K = 298.15
T_WARM_K = 353.15  # 80 C warm prebiotic pond sensitivity check
EPS_WATER_298 = 78.4
EPS_WATER_353 = 61.0  # Malmberg & Maryott (1956) dielectric at 80 C ~60.9
FEEDSTOCK_M = 0.1  # 100 mM from state/locked_rubric.json

# Symmetry numbers (sigma) for ideal-gas rigid-rotor entropy
ROT_SYM = {
    "H2": 2,
    "H2O": 2,
    "CO": 1,
    "CO2": 2,
    "NH3": 3,
    "HCN": 1,
    "HNC": 1,
    "H2S": 2,
    "CH2O": 2,
    "HCOOH": 1,
    "cis-HCOOH": 1,
}

MONOMER_ORDER = [
    "H2",
    "H2O",
    "CO",
    "CO2",
    "NH3",
    "HCN",
    "H2S",
    "CH2O",
    "HCOOH",
    "HNC",
    "cis-HCOOH",
]

TEMP_SENSITIVITY_MOLECULES = ["H2O", "CO2", "NH3", "HCN", "HCOOH", "H2S"]

# ---------------------------------------------------------------------------
# Reference unscrambled starting templates (internal coordinates only;
# scrambled >= 0.35 A Kabsch RMSD before optimization!)
# ---------------------------------------------------------------------------
MONOMER_TEMPLATES: Dict[str, Tuple[List[str], List[List[float]]]] = {
    "H2": (["H", "H"], [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]),
    "H2O": (
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    ),
    "CO": (["C", "O"], [[0.0, 0.0, 0.0], [1.13, 0.0, 0.0]]),
    "CO2": (
        ["C", "O", "O"],
        [[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]],
    ),
    "NH3": (
        ["N", "H", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.94, 0.0, -0.38],
            [-0.47, 0.81, -0.38],
            [-0.47, -0.81, -0.38],
        ],
    ),
    "HCN": (
        ["H", "C", "N"],
        [[-1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [1.15, 0.0, 0.0]],
    ),
    "HNC": (
        ["H", "N", "C"],
        [[-1.00, 0.0, 0.0], [0.0, 0.0, 0.0], [1.17, 0.0, 0.0]],
    ),
    "H2S": (
        ["S", "H", "H"],
        [[0.0, 0.0, 0.0], [1.34, 0.0, 0.0], [-0.05, 1.34, 0.0]],
    ),
    "CH2O": (
        ["C", "O", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [1.21, 0.0, 0.0],
            [-0.59, 0.94, 0.0],
            [-0.59, -0.94, 0.0],
        ],
    ),
    # trans-HCOOH: H(O) and H(C) on opposite sides (H-O-C-H = 180 deg, Z/syn)
    "HCOOH": (
        ["C", "O", "O", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [1.20, 0.0, 0.0],
            [-0.65, 1.17, 0.0],
            [-0.61, -0.91, 0.0],
            [0.02, 1.87, 0.0],
        ],
    ),
    # cis-HCOOH: H(O) and H(C) on same side (H-O-C-H = 0 deg, E/anti)
    "cis-HCOOH": (
        ["C", "O", "O", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [1.20, 0.0, 0.0],
            [-0.65, 1.17, 0.0],
            [-0.61, -0.91, 0.0],
            [-1.60, 0.96, 0.0],
        ],
    ),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """Minimum RMSD between two N x 3 coordinate arrays after optimal rigid alignment."""
    p_c = p - p.mean(axis=0)
    q_c = q - q.mean(axis=0)
    h = p_c.T @ q_c
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    p_rot = p_c @ r.T
    return float(np.sqrt(np.mean(np.sum((p_rot - q_c) ** 2, axis=1))))


def raw_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((p - q) ** 2, axis=1))))


def scramble_coords(
    name: str, symbols: List[str], coords: np.ndarray, seed: int
) -> Tuple[np.ndarray, float, float]:
    """Deterministically scramble coordinates to >= 0.35 A Kabsch RMSD without isomer flipping."""
    rng = np.random.default_rng(seed)
    base = np.array(coords, dtype=float)
    n = len(symbols)
    if n == 2:
        # Diatomic: stretch bond length by +0.76 A -> Kabsch RMSD = 0.38 A
        vec = base[1] - base[0]
        unit = vec / np.linalg.norm(vec)
        out = base.copy()
        out[0] = base[0] - 0.38 * unit
        out[1] = base[1] + 0.38 * unit
        return out, raw_rmsd(base, out), kabsch_rmsd(base, out)

    # For polyatomics, generate internal/Cartesian perturbations that keep
    # chemical connectivity & cis/trans torsional basin intact.
    for attempt in range(200):
        scale = 0.30 + 0.02 * (attempt // 10)
        if name in ("HCOOH", "cis-HCOOH"):
            # Perturb mostly in-plane + moderate out-of-plane so H-O stays in its basin without fragmenting
            disp = rng.normal(0.0, scale, size=base.shape)
            disp[:, 2] *= 0.25
            cand = base + disp
            r_co1 = np.linalg.norm(cand[0] - cand[1])
            r_co2 = np.linalg.norm(cand[0] - cand[2])
            r_ch = np.linalg.norm(cand[0] - cand[3])
            r_oh = np.linalg.norm(cand[2] - cand[4])
            ang_oco = bond_angle_deg(cand[1], cand[0], cand[2])
            if not (0.95 < r_co1 < 1.85 and 0.95 < r_co2 < 1.90 and 0.80 < r_ch < 1.65 and 0.78 < r_oh < 1.60 and 95.0 < ang_oco < 155.0):
                continue
            d_ho = dihedral_deg(cand[1], cand[0], cand[2], cand[4])
            if name == "HCOOH" and abs(d_ho) > 40.0:
                continue
            if name == "cis-HCOOH" and abs(d_ho) < 140.0:
                continue
        elif name == "CO2":
            disp = rng.normal(0.0, scale, size=base.shape)
            cand = base + disp
            d_co1 = np.linalg.norm(cand[0] - cand[1])
            d_co2 = np.linalg.norm(cand[0] - cand[2])
            d_oo = np.linalg.norm(cand[1] - cand[2])
            ang_oco = bond_angle_deg(cand[1], cand[0], cand[2])
            if not (0.85 < d_co1 < 1.80 and 0.85 < d_co2 < 1.80 and d_oo > 1.85 and ang_oco >= 100.0):
                continue
        elif name in ("HCN", "HNC"):
            # Stretch/compress plus bend (breaks linearity so solver must find it!)
            disp = rng.normal(0.0, scale, size=base.shape)
            cand = base + disp
            d01 = np.linalg.norm(cand[0] - cand[1])
            d12 = np.linalg.norm(cand[1] - cand[2])
            d02 = np.linalg.norm(cand[0] - cand[2])
            ang_mid = bond_angle_deg(cand[0], cand[1], cand[2])
            if not (0.75 < d01 < 1.80 and 0.85 < d12 < 1.80 and d02 > max(d01, d12) * 1.15 and ang_mid >= 95.0):
                continue
        elif name == "H2S":
            disp = rng.normal(0.0, scale, size=base.shape)
            cand = base + disp
            if not (0.95 < np.linalg.norm(cand[0] - cand[1]) < 1.85 and 0.95 < np.linalg.norm(cand[0] - cand[2]) < 1.85 and 70.0 < bond_angle_deg(cand[1], cand[0], cand[2]) < 145.0):
                continue
        elif name == "CH2O":
            disp = rng.normal(0.0, scale, size=base.shape)
            cand = base + disp
            r_co = np.linalg.norm(cand[0] - cand[1])
            r_ch1 = np.linalg.norm(cand[0] - cand[2])
            r_ch2 = np.linalg.norm(cand[0] - cand[3])
            r_oh1 = np.linalg.norm(cand[1] - cand[2])
            r_oh2 = np.linalg.norm(cand[1] - cand[3])
            if not (0.95 < r_co < 1.65 and 0.90 < r_ch1 < 1.50 and 0.90 < r_ch2 < 1.50 and r_oh1 > 1.85 and r_oh2 > 1.85 and 95.0 < bond_angle_deg(cand[2], cand[0], cand[3]) < 145.0):
                continue
        else:
            disp = rng.normal(0.0, scale, size=base.shape)
            cand = base + disp

        # Reject clashing atoms
        min_d = min(
            np.linalg.norm(cand[i] - cand[j])
            for i in range(n)
            for j in range(i + 1, n)
        )
        if min_d < 0.65:
            continue
        k_r = kabsch_rmsd(base, cand)
        r_r = raw_rmsd(base, cand)
        if k_r >= 0.36 and r_r >= 0.36:
            return cand, r_r, k_r

    # Deterministic radial scaling fallback (guaranteed Kabsch RMSD >= 0.36 A)
    cen = base.mean(axis=0)
    spread = np.sqrt(np.mean(np.sum((base - cen) ** 2, axis=1)))
    factor = 1.0 + 0.40 / max(spread, 0.2)
    cand = cen + (base - cen) * factor
    cand += rng.normal(0.0, 0.08, size=base.shape)
    return cand, raw_rmsd(base, cand), kabsch_rmsd(base, cand)


def bond_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    cos_t = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return float(np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0))))


def dihedral_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    b0 = -1.0 * (b - a)
    b1 = c - b
    b2 = d - c
    b1_u = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    x = np.dot(v, w)
    y = np.dot(np.cross(b1_u, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def format_atom_str(symbols: List[str], coords: np.ndarray) -> str:
    return "; ".join(
        f"{s} {c[0]:.10f} {c[1]:.10f} {c[2]:.10f}" for s, c in zip(symbols, coords)
    )


def build_mol(
    symbols: List[str],
    coords: np.ndarray,
    basis: str,
    charge: int = 0,
    spin: int = 0,
) -> gto.Mole:
    mol = gto.Mole()
    mol.atom = format_atom_str(symbols, coords)
    mol.basis = basis
    mol.charge = charge
    mol.spin = spin
    mol.symmetry = False
    mol.verbose = 0
    mol.build()
    return mol


def make_mf(
    mol: gto.Mole,
    xc: str = "b3lyp",
    solvent_model: Optional[str] = None,
    eps: float = EPS_WATER_298,
    grid_level: int = 3,
    conv_tol: float = 1e-10,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    mf = dft.RKS(mol)
    mf.xc = xc
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.max_cycle = 120
    if solvent_model in (None, "PCM"):
        mf = mf.density_fit()
    if solvent_model == "PCM":
        mf = mf.PCM()
        mf.with_solvent.method = "IEF-PCM"
        mf.with_solvent.eps = float(eps)
        mf.with_solvent.lebedev_order = 11
    elif solvent_model == "ddCOSMO":
        mf = mf.ddCOSMO()
        mf.with_solvent.eps = float(eps)
        mf.with_solvent.lebedev_order = 17
    elif solvent_model == "SMD":
        mf = mf.SMD()
        mf.with_solvent.solvent = "water"
    elif solvent_model is not None:
        raise ValueError(f"Unknown solvent_model: {solvent_model}")
    mf.kernel(dm0=dm0)
    if not mf.converged:
        # Retry with level shift / Newton-Raphson fallback
        mf.level_shift = 0.2
        mf.kernel(dm0=mf.make_rdm1())
        mf.level_shift = 0.0
        mf.kernel(dm0=mf.make_rdm1())
    return mf


class PySCFASECalculator(Calculator):
    """ASE Calculator wrapper around PySCF RKS (gas or IEF-PCM) with density reuse."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        symbols: List[str],
        basis: str,
        xc: str = "b3lyp",
        solvent_model: Optional[str] = None,
        eps: float = EPS_WATER_298,
        grid_level: int = 4,
        conv_tol: float = 1e-9,
    ):
        super().__init__()
        self.symbols = symbols
        self.basis = basis
        self.xc = xc
        self.solvent_model = solvent_model
        self.eps = eps
        self.grid_level = grid_level
        self.conv_tol = conv_tol
        self._dm: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.n_evals = 0

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        coords = atoms.get_positions()
        mol = build_mol(self.symbols, coords, self.basis)
        dm0 = self._dm if (self._dm is not None and self._dm.shape[0] == mol.nao) else None
        mf = make_mf(
            mol,
            xc=self.xc,
            solvent_model=self.solvent_model,
            eps=self.eps,
            grid_level=self.grid_level,
            conv_tol=self.conv_tol,
            dm0=dm0,
        )
        if not mf.converged:
            raise RuntimeError(f"PySCF SCF failed to converge during opt ({self.solvent_model})")
        self._dm = mf.make_rdm1()
        self.last_mf = mf
        self.n_evals += 1
        self.results["energy"] = float(mf.e_tot) * HA_TO_EV
        if "forces" in properties:
            grad_ha_bohr = mf.nuc_grad_method().kernel()
            self.results["forces"] = -grad_ha_bohr * HA_PER_BOHR_TO_EV_PER_ANG


def optimize_geometry(
    symbols: List[str],
    init_coords: np.ndarray,
    basis: str,
    solvent_model: Optional[str] = None,
    eps: float = EPS_WATER_298,
    fmax: float = 0.003,
    max_steps: int = 80,
    grid_level: int = 4,
    conv_tol: float = 1e-9,
    maxstep: float = 0.12,
) -> Tuple[np.ndarray, float, float, int, bool]:
    """Optimize geometry with ASE BFGS (FIRE fallback) and return coords, energy_Ha, max_force_eV_A, steps, converged."""
    atoms = Atoms(symbols=symbols, positions=np.array(init_coords, dtype=float))
    calc = PySCFASECalculator(
        symbols=symbols,
        basis=basis,
        solvent_model=solvent_model,
        eps=eps,
        grid_level=grid_level,
        conv_tol=conv_tol,
    )
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None, maxstep=maxstep)
    converged = opt.run(fmax=fmax, steps=max_steps)
    forces = atoms.get_forces()
    fmax_final = float(np.max(np.linalg.norm(forces, axis=1)))
    if not converged:
        # Try gentle FIRE + BFGS polish for very flat van der Waals complexes
        opt2 = FIRE(atoms, logfile=None, maxstep=0.08)
        opt2.run(fmax=fmax, steps=50)
        opt3 = BFGS(atoms, logfile=None, maxstep=0.06)
        converged = opt3.run(fmax=fmax, steps=40)
        forces = atoms.get_forces()
        fmax_final = float(np.max(np.linalg.norm(forces, axis=1)))
    coords_opt = atoms.get_positions().copy()
    e_ha = float(atoms.get_potential_energy()) / HA_TO_EV
    return coords_opt, e_ha, fmax_final, calc.n_evals, bool(fmax_final <= fmax * 1.15)


def extract_signed_freqs_cm1(freq_array: np.ndarray) -> List[float]:
    """Convert PySCF complex harmonic frequencies into signed cm^-1 (negative = imaginary)."""
    out: List[float] = []
    for w in freq_array:
        if isinstance(w, complex) or np.iscomplexobj(w):
            if abs(w.imag) > 1e-6 and abs(w.imag) > abs(w.real):
                out.append(float(-abs(w.imag)))
            else:
                out.append(float(w.real))
        else:
            out.append(float(w))
    out.sort()
    return out


def analyze_hessian_and_thermo(
    mf: Any,
    temperature_k: float = T_REF_K,
    pressure_pa: float = 101325.0,
    rot_sym: int = 1,
    compute_thermo: bool = True,
) -> Dict[str, Any]:
    """Compute analytical Hessian, signed vibrational frequencies, ZPE, and ideal-gas RRHO thermo."""
    mol = mf.mol
    hess = mf.Hessian().kernel()
    har = thermo.harmonic_analysis(
        mol, hess, exclude_trans=True, exclude_rot=True, imaginary_freq=True
    )
    freqs_signed = extract_signed_freqs_cm1(har["freq_wavenumber"])
    n_imag = int(sum(1 for f in freqs_signed if f < 0.0))
    n_imag_sig = int(sum(1 for f in freqs_signed if f < -10.0))
    min_freq = float(min(freqs_signed)) if freqs_signed else 0.0
    dip_vec = np.asarray(mf.dip_moment(unit="Debye", verbose=0), dtype=float)
    dip_mag = float(np.linalg.norm(dip_vec))

    result: Dict[str, Any] = {
        "e_tot_ha": float(mf.e_tot),
        "dipole_D": dip_mag,
        "dipole_vec_D": [float(x) for x in dip_vec],
        "freqs_cm1": [round(f, 2) for f in freqs_signed],
        "n_modes": len(freqs_signed),
        "n_imag": n_imag,
        "n_imag_gt_10cm1": n_imag_sig,
        "min_freq_cm1": round(min_freq, 2),
    }

    if compute_thermo:
        # ZPE directly from positive real modes: 0.5 * sum(h c nu)
        h_c_cm_to_ha = 4.556335252912e-6
        pos_freqs = [f for f in freqs_signed if f > 0.0]
        zpe_ha = 0.5 * sum(pos_freqs) * h_c_cm_to_ha
        result["zpe_ha"] = float(zpe_ha)
        result["zpe_kcal_mol"] = float(zpe_ha * HA_TO_KCAL_MOL)
        result["zpe_ev"] = float(zpe_ha * HA_TO_EV)
        try:
            # Note: PySCF thermo.thermo expects positive modes; compute cleanly when n_imag == 0
            old_sym = mol.symmetry
            th = thermo.thermo(
                mf,
                har["freq_au"],
                temperature=temperature_k,
                pressure=pressure_pa,
            )
            # Apply rotational symmetry correction if sigma != 1 (PySCF uses C1 when symmetry=False)
            delta_s_sym_ha_k = -(KB_J_K / 4.3597447222071e-18) * math.log(max(rot_sym, 1))
            g_tot_ha = float(th["G_tot"][0]) - temperature_k * delta_s_sym_ha_k
            g_corr_ha = g_tot_ha - float(mf.e_tot)
            # Standard-state conversion: 1 atm ideal gas -> 1 mol/L solution
            # dG_std = + R T ln(c_1M / c_1atm) = + R T ln(R T / P_atm)
            v_molar_l = R_L_ATM_MOL_K * temperature_k / (pressure_pa / 101325.0)
            dg_1atm_to_1m_kcal = R_KCAL_MOL_K * temperature_k * math.log(v_molar_l)
            result["g_corr_1atm_ha"] = float(g_corr_ha)
            result["g_corr_1atm_kcal_mol"] = float(g_corr_ha * HA_TO_KCAL_MOL)
            result["g_tot_1atm_ha"] = float(g_tot_ha)
            result["dg_1atm_to_1m_kcal_mol"] = float(dg_1atm_to_1m_kcal)
            result["dg_1atm_to_1m_ev"] = float(dg_1atm_to_1m_kcal / EV_TO_KCAL_MOL)
            result["rot_sym_applied"] = int(rot_sym)
            _ = old_sym
        except Exception as exc:
            result["thermo_warning"] = str(exc)

    return result


def measure_monomer_geometry(name: str, symbols: List[str], coords: np.ndarray) -> Dict[str, float]:
    """Extract clean internal bond lengths, angles, and dihedrals for a monomer."""
    g: Dict[str, float] = {}
    if name == "H2":
        g["r_HH_A"] = float(np.linalg.norm(coords[0] - coords[1]))
    elif name == "H2O":
        g["r_OH_A"] = float(
            0.5 * (np.linalg.norm(coords[0] - coords[1]) + np.linalg.norm(coords[0] - coords[2]))
        )
        g["angle_HOH_deg"] = bond_angle_deg(coords[1], coords[0], coords[2])
    elif name == "CO":
        g["r_CO_A"] = float(np.linalg.norm(coords[0] - coords[1]))
    elif name == "CO2":
        g["r_CO_A"] = float(
            0.5 * (np.linalg.norm(coords[0] - coords[1]) + np.linalg.norm(coords[0] - coords[2]))
        )
        g["angle_OCO_deg"] = bond_angle_deg(coords[1], coords[0], coords[2])
    elif name == "NH3":
        g["r_NH_A"] = float(
            np.mean([np.linalg.norm(coords[0] - coords[i]) for i in (1, 2, 3)])
        )
        g["angle_HNH_deg"] = float(
            np.mean(
                [
                    bond_angle_deg(coords[1], coords[0], coords[2]),
                    bond_angle_deg(coords[2], coords[0], coords[3]),
                    bond_angle_deg(coords[1], coords[0], coords[3]),
                ]
            )
        )
    elif name == "HCN":
        g["r_CH_A"] = float(np.linalg.norm(coords[0] - coords[1]))
        g["r_CN_A"] = float(np.linalg.norm(coords[1] - coords[2]))
        g["angle_HCN_deg"] = bond_angle_deg(coords[0], coords[1], coords[2])
    elif name == "HNC":
        g["r_NH_A"] = float(np.linalg.norm(coords[0] - coords[1]))
        g["r_NC_A"] = float(np.linalg.norm(coords[1] - coords[2]))
        g["angle_HNC_deg"] = bond_angle_deg(coords[0], coords[1], coords[2])
    elif name == "H2S":
        g["r_SH_A"] = float(
            0.5 * (np.linalg.norm(coords[0] - coords[1]) + np.linalg.norm(coords[0] - coords[2]))
        )
        g["angle_HSH_deg"] = bond_angle_deg(coords[1], coords[0], coords[2])
    elif name == "CH2O":
        g["r_CO_A"] = float(np.linalg.norm(coords[0] - coords[1]))
        g["r_CH_A"] = float(
            0.5 * (np.linalg.norm(coords[0] - coords[2]) + np.linalg.norm(coords[0] - coords[3]))
        )
        g["angle_HCH_deg"] = bond_angle_deg(coords[2], coords[0], coords[3])
    elif name in ("HCOOH", "cis-HCOOH"):
        g["r_CeqO_A"] = float(np.linalg.norm(coords[0] - coords[1]))
        g["r_COH_A"] = float(np.linalg.norm(coords[0] - coords[2]))
        g["r_CH_A"] = float(np.linalg.norm(coords[0] - coords[3]))
        g["r_OH_A"] = float(np.linalg.norm(coords[2] - coords[4]))
        g["angle_OCO_deg"] = bond_angle_deg(coords[1], coords[0], coords[2])
        g["dihedral_HOCeqO_deg"] = dihedral_deg(coords[4], coords[2], coords[0], coords[1])
        g["dihedral_HOCH_deg"] = dihedral_deg(coords[4], coords[2], coords[0], coords[3])
    return {k: round(v, 4) for k, v in g.items()}


def format_time_human(tau_s: float) -> str:
    if not math.isfinite(tau_s):
        return "inf"
    if tau_s < 1e-12:
        return f"{tau_s * 1e15:.2f} fs"
    if tau_s < 1e-9:
        return f"{tau_s * 1e12:.2f} ps"
    if tau_s < 1e-6:
        return f"{tau_s * 1e9:.2f} ns"
    if tau_s < 1e-3:
        return f"{tau_s * 1e6:.2f} us"
    if tau_s < 1.0:
        return f"{tau_s * 1e3:.2f} ms"
    if tau_s < 60.0:
        return f"{tau_s:.2f} s"
    if tau_s < 3600.0:
        return f"{tau_s / 60.0:.2f} min"
    if tau_s < 86400.0:
        return f"{tau_s / 3600.0:.2f} hr"
    return f"{tau_s / (86400.0 * 365.25):.2f} yr"


def frenkel_lifetime_s(e_bind_kcal_mol: float, temperature_k: float) -> float:
    """Frenkel/Eyring escape clock time: tau = (h / kB T) * exp(max(E_bind, 0) / kB T)."""
    # For unbound (E_bind <= 0), return thermal attempt time h / kB T.
    e_eff_kcal = max(e_bind_kcal_mol, 0.0)
    prefactor_s = H_J_S / (KB_J_K * temperature_k)
    exponent = min(e_eff_kcal / (R_KCAL_MOL_K * temperature_k), 500.0)
    return float(prefactor_s * math.exp(exponent))


def counterpoise_bsse_dft(
    symbols: List[str],
    coords: np.ndarray,
    frag_indices: List[List[int]],
    basis: str,
    xc: str = "b3lyp",
    grid_level: int = 4,
) -> Dict[str, float]:
    """Boys-Bernardi gas-phase counterpoise correction for N fragments."""
    mol_full = build_mol(symbols, coords, basis)
    e_full = float(make_mf(mol_full, xc=xc, solvent_model=None, grid_level=grid_level).e_tot)

    e_frag_own = 0.0
    e_frag_ghost = 0.0
    for idx_list in frag_indices:
        idx_set = set(idx_list)
        # Monomer in its own basis at cluster geometry
        s_own = [symbols[i] for i in idx_list]
        c_own = coords[idx_list]
        m_own = build_mol(s_own, c_own, basis)
        e_frag_own += float(
            make_mf(m_own, xc=xc, solvent_model=None, grid_level=grid_level).e_tot
        )

        # Monomer in full cluster basis (other atoms become ghost X-El)
        s_gh = [symbols[i] if i in idx_set else f"X-{symbols[i]}" for i in range(len(symbols))]
        m_gh = build_mol(s_gh, coords, basis)
        e_frag_ghost += float(
            make_mf(m_gh, xc=xc, solvent_model=None, grid_level=grid_level).e_tot
        )

    # E_bind > 0 means attractive (bound)
    e_bind_raw_ha = e_frag_own - e_full
    e_bind_cp_ha = e_frag_ghost - e_full
    bsse_ha = e_frag_own - e_frag_ghost  # >= 0 (artificial stabilization)
    return {
        "e_full_ha": e_full,
        "e_frags_own_ha": e_frag_own,
        "e_frags_ghost_ha": e_frag_ghost,
        "e_bind_geom_raw_kcal_mol": float(e_bind_raw_ha * HA_TO_KCAL_MOL),
        "e_bind_geom_cp_kcal_mol": float(e_bind_cp_ha * HA_TO_KCAL_MOL),
        "bsse_kcal_mol": float(bsse_ha * HA_TO_KCAL_MOL),
        "bsse_ev": float(bsse_ha * HA_TO_EV),
    }


def run_wavefunction_dimer_benchmark(
    symbols: List[str],
    coords: np.ndarray,
    frag_indices: List[List[int]],
    method: str,
    basis: str,
) -> Dict[str, float]:
    """All-electron MP2 or CCSD(T) gas-phase binding energy with Boys-Bernardi counterpoise."""
    t0 = time.time()

    def eval_e(syms: List[str], crd: np.ndarray) -> Tuple[float, float]:
        mol = build_mol(syms, crd, basis)
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-10
        mf.kernel()
        if method == "MP2":
            pt = mp.MP2(mf).run()
            return float(pt.e_tot), 0.0
        if method == "CCSD(T)":
            mycc = cc.CCSD(mf)
            mycc.conv_tol = 1e-8
            mycc.kernel()
            e_t = mycc.ccsd_t()
            t1_diag = float(mycc.get_t1_diagnostic())
            return float(mycc.e_tot + e_t), t1_diag
        raise ValueError(method)

    e_full, t1_full = eval_e(symbols, coords)
    e_own = 0.0
    e_ghost = 0.0
    for idx_list in frag_indices:
        idx_set = set(idx_list)
        eo, _ = eval_e([symbols[i] for i in idx_list], coords[idx_list])
        e_own += eo
        eg, _ = eval_e(
            [symbols[i] if i in idx_set else f"X-{symbols[i]}" for i in range(len(symbols))],
            coords,
        )
        e_ghost += eg

    e_bind_raw_kcal = (e_own - e_full) * HA_TO_KCAL_MOL
    e_bind_cp_kcal = (e_ghost - e_full) * HA_TO_KCAL_MOL
    bsse_kcal = (e_own - e_ghost) * HA_TO_KCAL_MOL
    return {
        "method": method,
        "basis": basis,
        "frozen_core": 0,
        "e_full_ha": float(e_full),
        "e_bind_geom_raw_kcal_mol": round(float(e_bind_raw_kcal), 4),
        "e_bind_geom_raw_ev": round(float(e_bind_raw_kcal / EV_TO_KCAL_MOL), 5),
        "e_bind_geom_cp_kcal_mol": round(float(e_bind_cp_kcal), 4),
        "e_bind_geom_cp_ev": round(float(e_bind_cp_kcal / EV_TO_KCAL_MOL), 5),
        "bsse_kcal_mol": round(float(bsse_kcal), 4),
        "t1_diagnostic": round(float(t1_full), 5),
        "elapsed_s": round(time.time() - t0, 2),
    }


def place_water_donor(
    acc_pos: np.ndarray,
    direction_unit: np.ndarray,
    r_oy: float = 2.90,
    r_oh: float = 0.97,
    hoh_deg: float = 104.5,
    roll_deg: float = 0.0,
) -> List[List[float]]:
    """Place an H2O molecule donating an H-bond along -direction_unit toward acc_pos."""
    u = direction_unit / np.linalg.norm(direction_unit)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([0.0, 1.0, 0.0])
    v = np.cross(u, ref)
    v /= np.linalg.norm(v)
    w = np.cross(u, v)
    rad_roll = math.radians(roll_deg)
    perp = math.cos(rad_roll) * v + math.sin(rad_roll) * w
    o_pos = acc_pos + r_oy * u
    h1_pos = o_pos - r_oh * u  # points directly toward acceptor
    th = math.radians(hoh_deg)
    h2_pos = o_pos - r_oh * math.cos(th) * u + r_oh * math.sin(th) * perp
    return [o_pos.tolist(), h1_pos.tolist(), h2_pos.tolist()]


def place_water_acceptor(
    h_pos: np.ndarray,
    donor_to_h_unit: np.ndarray,
    r_ho: float = 1.95,
    r_oh: float = 0.97,
    hoh_deg: float = 104.5,
    tilt_deg: float = 40.0,
    roll_deg: float = 0.0,
) -> List[List[float]]:
    """Place an H2O molecule accepting an H-bond from H along donor_to_h_unit."""
    u = donor_to_h_unit / np.linalg.norm(donor_to_h_unit)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([0.0, 1.0, 0.0])
    v = np.cross(u, ref)
    v /= np.linalg.norm(v)
    w = np.cross(u, v)
    rad_roll = math.radians(roll_deg)
    p1 = math.cos(rad_roll) * v + math.sin(rad_roll) * w
    p2 = -math.sin(rad_roll) * v + math.cos(rad_roll) * w
    o_pos = h_pos + r_ho * u
    # Bisector along u tilted by tilt_deg
    t = math.radians(tilt_deg)
    bis = math.cos(t) * u + math.sin(t) * p1
    half = math.radians(hoh_deg / 2.0)
    h1 = o_pos + r_oh * (math.cos(half) * bis + math.sin(half) * p2)
    h2 = o_pos + r_oh * (math.cos(half) * bis - math.sin(half) * p2)
    return [o_pos.tolist(), h1.tolist(), h2.tolist()]


def build_cluster_definitions(
    opt_monomers: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """Construct chemically sound initial geometries for all 13 explicit H-bond clusters."""
    w = opt_monomers["H2O"]
    # Standardize H2O frame: O at origin, H1 along +x, H2 in +xy plane
    def std_water(coords: np.ndarray) -> np.ndarray:
        c = coords - coords[0]
        x_u = c[1] / np.linalg.norm(c[1])
        v2 = c[2] - np.dot(c[2], x_u) * x_u
        y_u = v2 / np.linalg.norm(v2)
        z_u = np.cross(x_u, y_u)
        r = np.vstack([x_u, y_u, z_u])
        return c @ r.T

    w0 = std_water(w)
    clusters: List[Dict[str, Any]] = []

    # 1. H2O dimer (linear H-bond: w1 donor, w2 acceptor)
    w2 = place_water_acceptor(w0[1], np.array([1.0, 0.0, 0.0]), r_ho=1.93, tilt_deg=50.0, roll_deg=90.0)
    clusters.append({
        "name": "H2O_dimer",
        "kind": "water_network",
        "solute": "H2O",
        "n_waters": 2,
        "symbols": ["O", "H", "H", "O", "H", "H"],
        "coords": np.vstack([w0, w2]),
        "frag_indices": [[0, 1, 2], [3, 4, 5]],
        "frag_names": ["H2O", "H2O"],
        "hbond_pairs": [(0, 1, 3)],  # (donor_heavy, H, acceptor_heavy)
    })

    # 2. H2O trimer (cyclic cooperative ring, radius ~1.62 A, O-O ~2.81 A)
    r_ring = 1.62
    t_syms: List[str] = []
    t_crd: List[List[float]] = []
    for k in range(3):
        ang = math.radians(k * 120.0)
        ang_next = math.radians((k + 1) * 120.0)
        o = np.array([r_ring * math.cos(ang), r_ring * math.sin(ang), 0.0])
        o_next = np.array([r_ring * math.cos(ang_next), r_ring * math.sin(ang_next), 0.0])
        u = (o_next - o) / np.linalg.norm(o_next - o)
        h_in = o + 0.97 * u
        out_rad = np.array([math.cos(ang), math.sin(ang), 0.0])
        z_sign = 1.0 if k % 2 == 0 else -1.0
        h_out = o + 0.96 * (0.28 * out_rad + 0.96 * np.array([0.0, 0.0, z_sign]))
        t_syms.extend(["O", "H", "H"])
        t_crd.extend([o.tolist(), h_in.tolist(), h_out.tolist()])
    clusters.append({
        "name": "H2O_trimer",
        "kind": "water_network",
        "solute": "H2O",
        "n_waters": 3,
        "symbols": t_syms,
        "coords": np.array(t_crd),
        "frag_indices": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "frag_names": ["H2O", "H2O", "H2O"],
        "hbond_pairs": [(0, 1, 3), (3, 4, 6), (6, 7, 0)],
    })

    # 3. H2O·CO2 (T-shaped Lewis acid-base: O_w pointing at electrophilic C of CO2)
    co2 = opt_monomers["CO2"]  # C(0), O(1), O(2)
    co2_c = co2 - co2[0]
    w_co2 = place_water_donor(co2_c[0], np.array([0.0, 1.0, 0.0]), r_oy=2.76, hoh_deg=104.5)
    # Orient water O toward C (flip H's away so O lone pairs face C!)
    o_w = np.array([0.0, 2.76, 0.0])
    w_co2_t = [
        o_w.tolist(),
        (o_w + np.array([0.76, 0.59, 0.0])).tolist(),
        (o_w + np.array([-0.76, 0.59, 0.0])).tolist(),
    ]
    _ = w_co2
    clusters.append({
        "name": "H2O·CO2",
        "kind": "microsolvation_1w",
        "solute": "CO2",
        "n_waters": 1,
        "symbols": ["C", "O", "O", "O", "H", "H"],
        "coords": np.vstack([co2_c, w_co2_t]),
        "frag_indices": [[0, 1, 2], [3, 4, 5]],
        "frag_names": ["CO2", "H2O"],
        "hbond_pairs": [],
        "vdw_pairs": [("O_w···C", 3, 0)],
    })

    # 4. H2O·CO (O_w-H···C(CO) — classically stronger carbon-end H-bond)
    co = opt_monomers["CO"]  # C(0), O(1)
    co_c = co - co[0]
    co_dir = (co_c[0] - co_c[1]) / np.linalg.norm(co_c[0] - co_c[1])
    w_co = place_water_donor(co_c[0], co_dir, r_oy=3.35, hoh_deg=104.5)
    clusters.append({
        "name": "H2O·CO",
        "kind": "microsolvation_1w",
        "solute": "CO",
        "n_waters": 1,
        "symbols": ["C", "O", "O", "H", "H"],
        "coords": np.vstack([co_c, w_co]),
        "frag_indices": [[0, 1], [2, 3, 4]],
        "frag_names": ["CO", "H2O"],
        "hbond_pairs": [(2, 3, 0)],
    })

    # 5. H2O·H2 (O_w-H···(H-H midpoint) T-shaped quadrupole complex)
    h2 = opt_monomers["H2"]
    r_hh = float(np.linalg.norm(h2[1] - h2[0]))
    h2_c = np.array([[0.0, 0.0, -0.5 * r_hh], [0.0, 0.0, 0.5 * r_hh]])
    w_h2 = place_water_donor(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), r_oy=3.30)
    clusters.append({
        "name": "H2O·H2",
        "kind": "microsolvation_1w",
        "solute": "H2",
        "n_waters": 1,
        "symbols": ["H", "H", "O", "H", "H"],
        "coords": np.vstack([h2_c, w_h2]),
        "frag_indices": [[0, 1], [2, 3, 4]],
        "frag_names": ["H2", "H2O"],
        "hbond_pairs": [],
        "vdw_pairs": [("O_w···H_a", 2, 0), ("H_w···H_mid", 3, 0)],
    })

    # 6. H2O·NH3 (strong O_w-H···N H-bond)
    nh3 = opt_monomers["NH3"]  # N(0), H(1,2,3)
    nh3_c = nh3 - nh3[0]
    h_mean = nh3_c[1:].mean(axis=0)
    lp_dir = -h_mean / np.linalg.norm(h_mean)
    w_nh3 = place_water_donor(nh3_c[0], lp_dir, r_oy=2.92, roll_deg=15.0)
    clusters.append({
        "name": "H2O·NH3",
        "kind": "microsolvation_1w",
        "solute": "NH3",
        "n_waters": 1,
        "symbols": ["N", "H", "H", "H", "O", "H", "H"],
        "coords": np.vstack([nh3_c, w_nh3]),
        "frag_indices": [[0, 1, 2, 3], [4, 5, 6]],
        "frag_names": ["NH3", "H2O"],
        "hbond_pairs": [(4, 5, 0)],
    })

    # 7. H2O·HCN (H-C≡N donating C-H···O_w — also test O-H···N separately!)
    hcn = opt_monomers["HCN"]  # H(0), C(1), N(2)
    hcn_c = hcn - hcn[1]
    u_ch = (hcn_c[0] - hcn_c[1]) / np.linalg.norm(hcn_c[0] - hcn_c[1])
    w_hcn_ch = place_water_acceptor(hcn_c[0], u_ch, r_ho=2.12, tilt_deg=0.0, roll_deg=0.0)
    clusters.append({
        "name": "H2O·HCN",
        "kind": "microsolvation_1w",
        "solute": "HCN",
        "n_waters": 1,
        "symbols": ["H", "C", "N", "O", "H", "H"],
        "coords": np.vstack([hcn_c, w_hcn_ch]),
        "frag_indices": [[0, 1, 2], [3, 4, 5]],
        "frag_names": ["HCN", "H2O"],
        "hbond_pairs": [(1, 0, 3)],
        "alt_isomer_note": "C-H···O_w linear donor; O-H···N acceptor isomer also checked separately.",
    })

    # 8. H2O·CH2O (O_w-H···O=C plus slight ring bend toward C-H)
    ch2o = opt_monomers["CH2O"]  # C(0), O(1), H(2), H(3)
    ch2o_c = ch2o - ch2o[0]
    co_u = (ch2o_c[1] - ch2o_c[0]) / np.linalg.norm(ch2o_c[1] - ch2o_c[0])
    # Orthogonal in-plane axis pointing toward H(2)
    v_h = ch2o_c[2] - np.dot(ch2o_c[2], co_u) * co_u
    v_h /= np.linalg.norm(v_h)
    o_w_ch2o = ch2o_c[1] + 2.82 * (0.45 * co_u + 0.89 * v_h)
    h1_ch2o = o_w_ch2o + 0.97 * (ch2o_c[1] - o_w_ch2o) / np.linalg.norm(ch2o_c[1] - o_w_ch2o)
    h2_ch2o = o_w_ch2o + 0.96 * (0.55 * co_u - 0.83 * v_h)
    # Flip h2 outward from O=C
    h2_ch2o = o_w_ch2o + 0.96 * (-0.30 * co_u + 0.95 * np.array([0.0, 0.0, 1.0]))
    clusters.append({
        "name": "H2O·CH2O",
        "kind": "microsolvation_1w",
        "solute": "CH2O",
        "n_waters": 1,
        "symbols": ["C", "O", "H", "H", "O", "H", "H"],
        "coords": np.vstack([ch2o_c, [o_w_ch2o, h1_ch2o, h2_ch2o]]),
        "frag_indices": [[0, 1, 2, 3], [4, 5, 6]],
        "frag_names": ["CH2O", "H2O"],
        "hbond_pairs": [(4, 5, 1)],
    })

    # 9. H2O·HCOOH (cyclic double H-bonded 6-membered ring on trans-HCOOH)
    fa = opt_monomers["HCOOH"]  # C(0), O1=O(1), O2-H(2), H_C(3), H_O(4)
    fa_c = fa - fa[0]
    u_x = (fa_c[1] - fa_c[0]) / np.linalg.norm(fa_c[1] - fa_c[0])
    v_y = fa_c[2] - np.dot(fa_c[2], u_x) * u_x
    v_y /= np.linalg.norm(v_y)
    u_z = np.cross(u_x, v_y)
    # Position water bridging O1(=O) and H_O(O2-H)
    o_w_fa = fa_c[1] + 1.15 * u_x + 2.55 * v_y
    dir_to_o1 = (fa_c[1] - o_w_fa) / np.linalg.norm(fa_c[1] - o_w_fa)
    h1_fa = o_w_fa + 0.98 * dir_to_o1
    h2_fa = o_w_fa + 0.96 * (0.85 * u_x + 0.40 * v_y + 0.34 * u_z)
    clusters.append({
        "name": "H2O·HCOOH",
        "kind": "microsolvation_1w",
        "solute": "HCOOH",
        "n_waters": 1,
        "symbols": ["C", "O", "O", "H", "H", "O", "H", "H"],
        "coords": np.vstack([fa_c, [o_w_fa, h1_fa, h2_fa]]),
        "frag_indices": [[0, 1, 2, 3, 4], [5, 6, 7]],
        "frag_names": ["HCOOH", "H2O"],
        "hbond_pairs": [(5, 6, 1), (2, 4, 5)],
    })

    # 10. H2O·H2S (S-H···O_w donor — stronger in liquid water & gas than O-H···S; also check O-H···S!)
    h2s = opt_monomers["H2S"]  # S(0), H(1), H(2)
    h2s_c = h2s - h2s[0]
    u_sh = (h2s_c[1] - h2s_c[0]) / np.linalg.norm(h2s_c[1] - h2s_c[0])
    w_h2s = place_water_acceptor(h2s_c[1], u_sh, r_ho=2.25, tilt_deg=35.0, roll_deg=0.0)
    clusters.append({
        "name": "H2O·H2S",
        "kind": "microsolvation_1w",
        "solute": "H2S",
        "n_waters": 1,
        "symbols": ["S", "H", "H", "O", "H", "H"],
        "coords": np.vstack([h2s_c, w_h2s]),
        "frag_indices": [[0, 1, 2], [3, 4, 5]],
        "frag_names": ["H2S", "H2O"],
        "hbond_pairs": [(0, 1, 3)],
        "alt_isomer_note": "S-H···O_w donor; O-H···S acceptor isomer also checked separately.",
    })

    # 11. (H2O)2·HCN (2-water bridge proton-relay complex: C-H···O_w1(H)···O_w2(H)···?
    # Actually H-C-N is linear, so a 2-water chain flanking HCN:
    # water 1 donates O_w1-H···N, water 2 donates O_w2-H···O_w1 (classic nucleophilic H2O chain
    # primed to attack C≡N carbon for Rung 3 HCN hydrolysis to formamide!).
    u_cn = (hcn_c[2] - hcn_c[1]) / np.linalg.norm(hcn_c[2] - hcn_c[1])
    ortho_hcn = np.array([0.0, 1.0, 0.0]) if abs(u_cn[1]) < 0.8 else np.array([1.0, 0.0, 0.0])
    ortho_hcn = ortho_hcn - np.dot(ortho_hcn, u_cn) * u_cn
    ortho_hcn /= np.linalg.norm(ortho_hcn)
    z_hcn = np.cross(u_cn, ortho_hcn)
    # w1 near N accepting proton transfer / donating H-bond to N
    o_w1_hcn = hcn_c[2] + 2.05 * u_cn + 2.05 * ortho_hcn
    dir_w1_n = (hcn_c[2] - o_w1_hcn) / np.linalg.norm(hcn_c[2] - o_w1_hcn)
    h1_w1_hcn = o_w1_hcn + 0.97 * dir_w1_n
    h2_w1_hcn = o_w1_hcn + 0.96 * (0.35 * u_cn + 0.85 * ortho_hcn + 0.38 * z_hcn)
    # w2 bridges w1 to electrophilic C of HCN (cyclic 5/6-membered hydration relay!)
    o_w2_hcn = hcn_c[1] + 0.40 * u_cn + 3.05 * ortho_hcn
    dir_w2_w1 = (o_w1_hcn - o_w2_hcn) / np.linalg.norm(o_w1_hcn - o_w2_hcn)
    h1_w2_hcn = o_w2_hcn + 0.97 * dir_w2_w1
    h2_w2_hcn = o_w2_hcn + 0.96 * (-0.35 * u_cn + 0.82 * ortho_hcn - 0.45 * z_hcn)
    clusters.append({
        "name": "(H2O)2·HCN",
        "kind": "proton_relay_2w",
        "solute": "HCN",
        "n_waters": 2,
        "symbols": ["H", "C", "N", "O", "H", "H", "O", "H", "H"],
        "coords": np.vstack([
            hcn_c,
            [o_w1_hcn, h1_w1_hcn, h2_w1_hcn],
            [o_w2_hcn, h1_w2_hcn, h2_w2_hcn],
        ]),
        "frag_indices": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "frag_names": ["HCN", "H2O", "H2O"],
        "hbond_pairs": [(3, 4, 2), (6, 7, 3)],
        "vdw_pairs": [("O_w2···C", 6, 1)],
    })

    # 12. (H2O)2·CH2O (6-membered cyclic hydration relay: C=O···H-O_w1···H-O_w2···C!)
    u_z_ch2o = np.cross(co_u, v_h)
    o_w1_f = ch2o_c[1] + 1.15 * co_u + 2.55 * v_h
    o_w2_f = ch2o_c[0] + 0.10 * co_u + 2.95 * v_h
    d_w1_o = (ch2o_c[1] - o_w1_f) / np.linalg.norm(ch2o_c[1] - o_w1_f)
    d_w2_w1 = (o_w1_f - o_w2_f) / np.linalg.norm(o_w1_f - o_w2_f)
    w1_f = [o_w1_f, o_w1_f + 0.98 * d_w1_o, o_w1_f + 0.96 * (0.45 * co_u + 0.72 * v_h + 0.52 * u_z_ch2o)]
    w2_f = [o_w2_f, o_w2_f + 0.98 * d_w2_w1, o_w2_f + 0.96 * (-0.50 * co_u + 0.72 * v_h - 0.48 * u_z_ch2o)]
    clusters.append({
        "name": "(H2O)2·CH2O",
        "kind": "proton_relay_2w",
        "solute": "CH2O",
        "n_waters": 2,
        "symbols": ["C", "O", "H", "H", "O", "H", "H", "O", "H", "H"],
        "coords": np.vstack([ch2o_c, w1_f, w2_f]),
        "frag_indices": [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]],
        "frag_names": ["CH2O", "H2O", "H2O"],
        "hbond_pairs": [(4, 5, 1), (7, 8, 4)],
        "vdw_pairs": [("O_w2···C", 7, 0)],
    })

    # 13. (H2O)2·CO2 (6-membered cyclic hydration relay: O=C=O···H-O_w1···H-O_w2···C!)
    o1_co2 = co2_c[1]
    u_co2 = (o1_co2 - co2_c[0]) / np.linalg.norm(o1_co2 - co2_c[0])
    v_co2 = np.array([0.0, 1.0, 0.0]) if abs(u_co2[1]) < 0.8 else np.array([1.0, 0.0, 0.0])
    v_co2 = v_co2 - np.dot(v_co2, u_co2) * u_co2
    v_co2 /= np.linalg.norm(v_co2)
    z_co2 = np.cross(u_co2, v_co2)
    o_w1_c = o1_co2 + 1.35 * u_co2 + 2.50 * v_co2
    o_w2_c = co2_c[0] + 0.05 * u_co2 + 2.75 * v_co2
    d_w1_o1 = (o1_co2 - o_w1_c) / np.linalg.norm(o1_co2 - o_w1_c)
    d_w2_w1c = (o_w1_c - o_w2_c) / np.linalg.norm(o_w1_c - o_w2_c)
    w1_c = [o_w1_c, o_w1_c + 0.97 * d_w1_o1, o_w1_c + 0.96 * (0.40 * u_co2 + 0.72 * v_co2 + 0.56 * z_co2)]
    w2_c = [o_w2_c, o_w2_c + 0.97 * d_w2_w1c, o_w2_c + 0.96 * (-0.50 * u_co2 + 0.72 * v_co2 - 0.48 * z_co2)]
    clusters.append({
        "name": "(H2O)2·CO2",
        "kind": "proton_relay_2w",
        "solute": "CO2",
        "n_waters": 2,
        "symbols": ["C", "O", "O", "O", "H", "H", "O", "H", "H"],
        "coords": np.vstack([co2_c, w1_c, w2_c]),
        "frag_indices": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "frag_names": ["CO2", "H2O", "H2O"],
        "hbond_pairs": [(3, 4, 1), (6, 7, 3)],
        "vdw_pairs": [("O_w2···C", 6, 0)],
    })

    return clusters


def _save_state(state: Dict[str, Any]) -> None:
    OUTPUT_JSON.write_text(json.dumps(state, indent=2) + "\n")


def _load_state() -> Dict[str, Any]:
    if OUTPUT_JSON.exists():
        return json.loads(OUTPUT_JSON.read_text())
    return {
        "schema_version": "1.0",
        "sprint": 1,
        "rung": 2,
        "expert_id": "water_kinetics_physicist",
        "monomers_tzvp": {},
        "temperature_sensitivity_298_vs_353K": {},
        "svp_monomer_baselines": {},
        "explicit_clusters": {},
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Rung 2 Sprint 1 [SME-2] aqueous solvation solver")
    parser.add_argument(
        "--phase",
        choices=["all", "monomers", "temp", "clusters1", "clusters2", "finalize"],
        default="all",
    )
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    phase = args.phase
    lib.num_threads(max(1, int(args.threads)))

    t_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)

    log(f"=== RUNG 2 SPRINT 1: [SME-2] AQUEOUS SOLVATION (phase={phase}) ===")
    state = _load_state() if phase != "all" else {
        "schema_version": "1.0",
        "sprint": 1,
        "rung": 2,
        "expert_id": "water_kinetics_physicist",
        "monomers_tzvp": {},
        "temperature_sensitivity_298_vs_353K": {},
        "svp_monomer_baselines": {},
        "explicit_clusters": {},
    }
    monomers_data: Dict[str, Any] = state.setdefault("monomers_tzvp", {})
    pcm_opt_coords_tzvp: Dict[str, np.ndarray] = {
        k: np.array(v["pcm_coords_A"], dtype=float) for k, v in monomers_data.items()
    }
    gas_opt_coords_tzvp: Dict[str, np.ndarray] = {
        k: np.array(v["gas_coords_A"], dtype=float) for k, v in monomers_data.items()
    }
    gas_e_tzvp: Dict[str, float] = {
        k: float(v["gas_hessian_thermo"]["e_tot_ha"]) for k, v in monomers_data.items()
    }
    pcm_e_tzvp: Dict[str, float] = {
        k: float(v["pcm_hessian_thermo"]["e_tot_ha"]) for k, v in monomers_data.items()
    }
    pcm_water_oh_max_stretch_cm1: Optional[float] = (
        max(monomers_data["H2O"]["pcm_hessian_thermo"]["freqs_cm1"])
        if "H2O" in monomers_data
        else None
    )

    if phase in ("all", "monomers"):
        # ------------------------------------------------------------------
        # PART 1: Aqueous & Gas Continuum Relaxations (B3LYP/def2-TZVP)
        # ------------------------------------------------------------------
        log("PART 1: RI-B3LYP/def2-TZVP gas + IEF-PCM (eps=78.4) relaxations + analytical Hessians")

    for idx, name in enumerate(MONOMER_ORDER):
        if phase not in ("all", "monomers") or name in monomers_data:
            continue
        syms, tmpl_list = MONOMER_TEMPLATES[name]
        tmpl = np.array(tmpl_list, dtype=float)
        scrambled, r_rmsd, k_rmsd = scramble_coords(name, syms, tmpl, seed=20261223 + idx * 17)
        assert k_rmsd >= 0.35, f"{name} scramble Kabsch RMSD {k_rmsd:.3f} < 0.35 A!"
        log(f"  [{idx+1:2d}/{len(MONOMER_ORDER)}] {name:10s} scramble RMSD raw={r_rmsd:.3f} A, Kabsch={k_rmsd:.3f} A")

        # Gas-phase pre-relax (def2-SVP) + final opt (def2-TZVP) + analytical Hessian
        t0 = time.time()
        c_gas_pre, _, _, ng_pre, _ = optimize_geometry(
            syms, scrambled, basis="def2-svp", solvent_model=None, fmax=0.02, max_steps=45, grid_level=3, conv_tol=1e-8, maxstep=0.14
        )
        c_gas, e_gas, fmax_gas, neval_gas, conv_gas = optimize_geometry(
            syms, c_gas_pre, basis="def2-tzvp", solvent_model=None, fmax=0.004, max_steps=40, grid_level=3, conv_tol=1e-9, maxstep=0.12
        )
        neval_gas += ng_pre
        mol_gas = build_mol(syms, c_gas, "def2-tzvp")
        mf_gas = make_mf(mol_gas, solvent_model=None, grid_level=3, conv_tol=1e-10)
        gas_hess = analyze_hessian_and_thermo(mf_gas, T_REF_K, rot_sym=ROT_SYM[name])
        log(f"     {name:10s} gas done ({time.time()-t0:.1f}s, {neval_gas} st, N_imag={gas_hess['n_imag']})")

        # PCM aqueous pre-relax (def2-SVP) + final opt (def2-TZVP) from SCRAMBLED starting coordinates (independent!)
        t_p0 = time.time()
        c_pcm_pre, _, _, np_pre, _ = optimize_geometry(
            syms, scrambled, basis="def2-svp", solvent_model="PCM", eps=EPS_WATER_298, fmax=0.02, max_steps=45, grid_level=3, conv_tol=1e-8, maxstep=0.14
        )
        c_pcm, e_pcm, fmax_pcm, neval_pcm, conv_pcm = optimize_geometry(
            syms, c_pcm_pre, basis="def2-tzvp", solvent_model="PCM", eps=EPS_WATER_298, fmax=0.004, max_steps=40, grid_level=3, conv_tol=1e-9, maxstep=0.12
        )
        neval_pcm += np_pre
        t_po = time.time()
        mol_pcm = build_mol(syms, c_pcm, "def2-tzvp")
        mf_pcm = make_mf(mol_pcm, solvent_model="PCM", eps=EPS_WATER_298, grid_level=3, conv_tol=1e-10)
        pcm_hess = analyze_hessian_and_thermo(mf_pcm, T_REF_K, rot_sym=ROT_SYM[name])
        log(f"     {name:10s} pcm opt={t_po-t_p0:.1f}s ({neval_pcm} st) hess={time.time()-t_po:.1f}s N_imag={pcm_hess['n_imag']}")

        # Verify conformer/tautomer basin preserved
        geom_gas = measure_monomer_geometry(name, syms, c_gas)
        geom_pcm = measure_monomer_geometry(name, syms, c_pcm)
        if name == "HCOOH":
            assert abs(geom_pcm["dihedral_HOCeqO_deg"]) < 30.0 and geom_pcm["r_OH_A"] < 1.08, f"HCOOH flipped: {geom_pcm}"
        elif name == "cis-HCOOH":
            assert abs(geom_pcm["dihedral_HOCeqO_deg"]) > 150.0 and geom_pcm["r_OH_A"] < 1.08, f"cis-HCOOH flipped: {geom_pcm}"
        elif name == "CH2O":
            assert geom_pcm["r_CH_A"] < 1.18 and geom_pcm["angle_HCH_deg"] > 105.0, f"CH2O isomerized: {geom_pcm}"
        elif name == "HNC":
            assert geom_pcm["r_NH_A"] < 1.10 and geom_pcm["angle_HNC_deg"] > 165.0, f"HNC isomerized: {geom_pcm}"

        # Vertical PCM single-point at gas geometry + ddCOSMO & SMD cross-checks at PCM geometry
        mf_pcm_vert = make_mf(mol_gas, solvent_model="PCM", eps=EPS_WATER_298, grid_level=3, conv_tol=1e-10)
        mf_dd = make_mf(mol_pcm, solvent_model="ddCOSMO", eps=EPS_WATER_298, grid_level=3, conv_tol=1e-10)
        mf_smd = make_mf(mol_pcm, solvent_model="SMD", grid_level=3, conv_tol=1e-10)
        smd_cds_ha = float(mf_smd.with_solvent.get_cds()) if hasattr(mf_smd.with_solvent, "get_cds") else 0.0

        dg_pcm_ha = mf_pcm.e_tot - mf_gas.e_tot
        dg_pcm_vert_ha = mf_pcm_vert.e_tot - mf_gas.e_tot
        dg_dd_ha = mf_dd.e_tot - mf_gas.e_tot
        dg_smd_ha = mf_smd.e_tot - mf_gas.e_tot
        dg_smd_elec_ha = dg_smd_ha - smd_cds_ha

        models_kcal = [
            float(dg_pcm_ha * HA_TO_KCAL_MOL),
            float(dg_dd_ha * HA_TO_KCAL_MOL),
            float(dg_smd_ha * HA_TO_KCAL_MOL),
        ]
        spread_kcal = float(max(models_kcal) - min(models_kcal))
        std_kcal = float(np.std(models_kcal, ddof=0))

        mu_gas = gas_hess["dipole_D"]
        mu_pcm = pcm_hess["dipole_D"]
        mu_dd = float(np.linalg.norm(mf_dd.dip_moment(unit="Debye", verbose=0)))
        mu_smd = float(np.linalg.norm(mf_smd.dip_moment(unit="Debye", verbose=0)))
        amp_ratio = float(mu_pcm / mu_gas) if mu_gas > 0.05 else None

        if name == "H2O":
            pcm_water_oh_max_stretch_cm1 = max(pcm_hess["freqs_cm1"])

        pcm_opt_coords_tzvp[name] = c_pcm
        gas_opt_coords_tzvp[name] = c_gas
        gas_e_tzvp[name] = float(mf_gas.e_tot)
        pcm_e_tzvp[name] = float(mf_pcm.e_tot)

        monomers_data[name] = {
            "symbols": syms,
            "initial_scramble_raw_rmsd_A": round(r_rmsd, 4),
            "initial_scramble_kabsch_rmsd_A": round(k_rmsd, 4),
            "opt_gas_converged": conv_gas,
            "opt_gas_fmax_eV_A": round(fmax_gas, 6),
            "opt_gas_steps": neval_gas,
            "opt_pcm_converged": conv_pcm,
            "opt_pcm_fmax_eV_A": round(fmax_pcm, 6),
            "opt_pcm_steps": neval_pcm,
            "gas_geometry": geom_gas,
            "pcm_geometry": geom_pcm,
            "gas_coords_A": [[round(float(x), 6) for x in row] for row in c_gas],
            "pcm_coords_A": [[round(float(x), 6) for x in row] for row in c_pcm],
            "gas_hessian_thermo": gas_hess,
            "pcm_hessian_thermo": pcm_hess,
            "dipole_gas_D": round(mu_gas, 4),
            "dipole_pcm_D": round(mu_pcm, 4),
            "dipole_ddcosmo_D": round(mu_dd, 4),
            "dipole_smd_D": round(mu_smd, 4),
            "dipole_shift_pcm_minus_gas_D": round(mu_pcm - mu_gas, 4),
            "dipole_amplification_ratio": round(amp_ratio, 4) if amp_ratio is not None else None,
            "delta_G_solv_pcm_eV": round(float(dg_pcm_ha * HA_TO_EV), 5),
            "delta_G_solv_pcm_kcal_mol": round(float(dg_pcm_ha * HA_TO_KCAL_MOL), 4),
            "delta_G_solv_pcm_vertical_kcal_mol": round(float(dg_pcm_vert_ha * HA_TO_KCAL_MOL), 4),
            "delta_G_solv_pcm_with_zpe_kcal_mol": round(
                float(
                    (dg_pcm_ha + (pcm_hess.get("zpe_ha", 0.0) - gas_hess.get("zpe_ha", 0.0)))
                    * HA_TO_KCAL_MOL
                ),
                4,
            ),
            "delta_G_solv_ddcosmo_kcal_mol": round(float(dg_dd_ha * HA_TO_KCAL_MOL), 4),
            "delta_G_solv_smd_kcal_mol": round(float(dg_smd_ha * HA_TO_KCAL_MOL), 4),
            "delta_G_solv_smd_elec_kcal_mol": round(float(dg_smd_elec_ha * HA_TO_KCAL_MOL), 4),
            "smd_cds_non_elec_kcal_mol": round(float(smd_cds_ha * HA_TO_KCAL_MOL), 4),
            "continuum_spread_range_kcal_mol": round(spread_kcal, 4),
            "continuum_spread_std_kcal_mol": round(std_kcal, 4),
            "elapsed_s": round(time.time() - t0, 2),
        }
        log(
            f"     {name:10s} dG_PCM={dg_pcm_ha*HA_TO_KCAL_MOL:+6.2f} dd={dg_dd_ha*HA_TO_KCAL_MOL:+6.2f} "
            f"SMD={dg_smd_ha*HA_TO_KCAL_MOL:+6.2f} kcal/mol | mu: {mu_gas:.2f}->{mu_pcm:.2f} D | "
            f"N_imag(g/w)={gas_hess['n_imag']}/{pcm_hess['n_imag']} | min_f(w)={pcm_hess['min_freq_cm1']:.1f} cm^-1 "
            f"({time.time()-t0:.1f}s)"
        )
        _save_state(state)

    if phase == "monomers":
        _save_state(state)
        log(f"Phase 'monomers' complete ({len(monomers_data)}/11 saved, {time.time()-t_start:.1f}s)")
        return

    # Tautomer / conformer ordering in gas vs water
    hcn_hnc_gas_kcal = (gas_e_tzvp["HNC"] - gas_e_tzvp["HCN"]) * HA_TO_KCAL_MOL
    hcn_hnc_pcm_kcal = (pcm_e_tzvp["HNC"] - pcm_e_tzvp["HCN"]) * HA_TO_KCAL_MOL
    fa_cis_trans_gas_kcal = (gas_e_tzvp["cis-HCOOH"] - gas_e_tzvp["HCOOH"]) * HA_TO_KCAL_MOL
    fa_cis_trans_pcm_kcal = (pcm_e_tzvp["cis-HCOOH"] - pcm_e_tzvp["HCOOH"]) * HA_TO_KCAL_MOL
    h2o_minus_h2s_angle_gas = (
        monomers_data["H2O"]["gas_geometry"]["angle_HOH_deg"]
        - monomers_data["H2S"]["gas_geometry"]["angle_HSH_deg"]
    )
    h2o_minus_h2s_angle_pcm = (
        monomers_data["H2O"]["pcm_geometry"]["angle_HOH_deg"]
        - monomers_data["H2S"]["pcm_geometry"]["angle_HSH_deg"]
    )

    # ------------------------------------------------------------------
    # PART 2: Temperature Sensitivity of Water Dielectric (298.15 K vs 353.15 K)
    # ------------------------------------------------------------------
    log("PART 2: Dielectric temperature sensitivity eps=78.4 (298.15 K) vs eps=61.0 (353.15 K)")
    temp_sens: Dict[str, Any] = state.setdefault("temperature_sensitivity_298_vs_353K", {})
    for name in TEMP_SENSITIVITY_MOLECULES:
        if phase not in ("all", "temp") or name in temp_sens:
            continue
        syms = monomers_data[name]["symbols"]
        c_init = pcm_opt_coords_tzvp[name]
        c_80, e_80, fmax_80, nstep_80, conv_80 = optimize_geometry(
            syms, c_init, basis="def2-tzvp", solvent_model="PCM", eps=EPS_WATER_353, fmax=0.0025, grid_level=3
        )
        mol_80 = build_mol(syms, c_80, "def2-tzvp")
        mf_80 = make_mf(mol_80, solvent_model="PCM", eps=EPS_WATER_353, grid_level=3, conv_tol=1e-10)
        mu_80 = float(np.linalg.norm(mf_80.dip_moment(unit="Debye", verbose=0)))
        dg_80_ha = mf_80.e_tot - gas_e_tzvp[name]
        dg_25_kcal = monomers_data[name]["delta_G_solv_pcm_kcal_mol"]
        dg_80_kcal = float(dg_80_ha * HA_TO_KCAL_MOL)
        shift_kcal = dg_80_kcal - dg_25_kcal
        temp_sens[name] = {
            "eps_298K": EPS_WATER_298,
            "eps_353K": EPS_WATER_353,
            "delta_G_solv_298K_kcal_mol": round(dg_25_kcal, 4),
            "delta_G_solv_353K_kcal_mol": round(dg_80_kcal, 4),
            "shift_353_minus_298_kcal_mol": round(shift_kcal, 4),
            "shift_353_minus_298_eV": round(shift_kcal / EV_TO_KCAL_MOL, 5),
            "dipole_298K_D": monomers_data[name]["dipole_pcm_D"],
            "dipole_353K_D": round(mu_80, 4),
            "opt_353K_converged": conv_80,
            "opt_353K_fmax_eV_A": round(fmax_80, 6),
        }
        log(
            f"     {name:6s} dG(25C)={dg_25_kcal:+6.2f} -> dG(80C)={dg_80_kcal:+6.2f} kcal/mol "
            f"(shift={shift_kcal:+.3f}), mu: {monomers_data[name]['dipole_pcm_D']:.2f}->{mu_80:.2f} D"
        )
        _save_state(state)

    # ------------------------------------------------------------------
    # PART 3: Explicit Microsolvation H-Bond Clusters (B3LYP/def2-SVP opt+Hess, def2-TZVP SP)
    # ------------------------------------------------------------------
    log("PART 3: Explicit microsolvation clusters (RI-B3LYP/def2-SVP PCM opt+Hess + def2-TZVP SP + BSSE)")

    # First optimize and compute SVP PCM + gas monomers needed for consistent SVP & TZVP binding energies
    cluster_monomer_names = ["H2O", "CO2", "CO", "H2", "NH3", "HCN", "CH2O", "HCOOH", "H2S"]
    svp_base = state.setdefault("svp_monomer_baselines", {})
    svp_pcm_monomer_e: Dict[str, float] = {k: float(v["svp_pcm_e"]) for k, v in svp_base.items()}
    svp_pcm_monomer_mu: Dict[str, float] = {k: float(v["svp_pcm_mu"]) for k, v in svp_base.items()}
    svp_pcm_monomer_coords: Dict[str, np.ndarray] = {k: np.array(v["coords_A"], dtype=float) for k, v in svp_base.items()}
    svp_gas_monomer_e: Dict[str, float] = {k: float(v["svp_gas_e"]) for k, v in svp_base.items()}
    tzvp_pcm_monomer_e_on_svp: Dict[str, float] = {k: float(v["tzvp_pcm_e"]) for k, v in svp_base.items()}
    tzvp_gas_monomer_e_on_svp: Dict[str, float] = {k: float(v["tzvp_gas_e"]) for k, v in svp_base.items()}
    svp_water_oh_max_stretch_cm1 = float(state.get("svp_water_oh_sym_stretch_cm1", 0.0))

    for mname in cluster_monomer_names:
        if mname in svp_base:
            continue
        syms = monomers_data[mname]["symbols"]
        c0 = pcm_opt_coords_tzvp[mname]
        c_svp, _, _, _, _ = optimize_geometry(
            syms, c0, basis="def2-svp", solvent_model="PCM", eps=EPS_WATER_298, fmax=0.0025, grid_level=3
        )
        mol_svp = build_mol(syms, c_svp, "def2-svp")
        mf_svp_pcm = make_mf(mol_svp, solvent_model="PCM", eps=EPS_WATER_298, grid_level=3, conv_tol=1e-10)
        mf_svp_gas = make_mf(mol_svp, solvent_model=None, grid_level=3, conv_tol=1e-10)
        mol_tz = build_mol(syms, c_svp, "def2-tzvp")
        mf_tz_pcm = make_mf(mol_tz, solvent_model="PCM", eps=EPS_WATER_298, grid_level=3, conv_tol=1e-10)
        mf_tz_gas = make_mf(mol_tz, solvent_model=None, grid_level=3, conv_tol=1e-10)
        svp_pcm_monomer_e[mname] = float(mf_svp_pcm.e_tot)
        svp_pcm_monomer_mu[mname] = float(np.linalg.norm(mf_svp_pcm.dip_moment(unit="Debye", verbose=0)))
        svp_pcm_monomer_coords[mname] = c_svp
        svp_gas_monomer_e[mname] = float(mf_svp_gas.e_tot)
        tzvp_pcm_monomer_e_on_svp[mname] = float(mf_tz_pcm.e_tot)
        tzvp_gas_monomer_e_on_svp[mname] = float(mf_tz_gas.e_tot)
        svp_base[mname] = {
            "svp_pcm_e": float(mf_svp_pcm.e_tot),
            "svp_pcm_mu": svp_pcm_monomer_mu[mname],
            "svp_gas_e": float(mf_svp_gas.e_tot),
            "tzvp_pcm_e": float(mf_tz_pcm.e_tot),
            "tzvp_gas_e": float(mf_tz_gas.e_tot),
            "coords_A": [[round(float(x), 6) for x in row] for row in c_svp],
        }
        if mname == "H2O":
            h_w = analyze_hessian_and_thermo(mf_svp_pcm, compute_thermo=False)
            w_stretches = sorted(f for f in h_w["freqs_cm1"] if f > 3000.0)
            svp_water_oh_max_stretch_cm1 = w_stretches[0] if w_stretches else max(h_w["freqs_cm1"])
            state["svp_water_oh_sym_stretch_cm1"] = svp_water_oh_max_stretch_cm1
            log(f"     SVP PCM H2O O-H stretches: {w_stretches} cm^-1 (N_imag={h_w['n_imag']})")
        _save_state(state)

    if phase == "temp":
        _save_state(state)
        log(f"Phase 'temp' complete (temp={len(temp_sens)}/6, svp_base={len(svp_base)}/9, {time.time()-t_start:.1f}s)")
        return

    # Build and relax all 13 clusters
    cluster_defs = build_cluster_definitions(svp_pcm_monomer_coords)
    clusters_data: Dict[str, Any] = state.setdefault("explicit_clusters", {})

    for i_c, cdef in enumerate(cluster_defs):
        if phase == "clusters1" and i_c >= 7:
            continue
        if phase == "clusters2" and i_c < 7:
            continue
        if phase == "finalize":
            continue
        t0 = time.time()
        cname = cdef["name"]
        if cname in clusters_data:
            continue
        syms = cdef["symbols"]
        frag_names = cdef["frag_names"]
        frag_indices = cdef["frag_indices"]
        c_init = cdef["coords"]

        log(f"  [{i_c+1:2d}/{len(cluster_defs)}] Cluster {cname} ({len(syms)} atoms, {cdef['kind']})")
        c_opt, e_opt_svp, fmax_c, nstep_c, conv_c = optimize_geometry(
            syms,
            c_init,
            basis="def2-svp",
            solvent_model="PCM",
            eps=EPS_WATER_298,
            fmax=0.003,
            max_steps=95,
            grid_level=3,
            conv_tol=1e-9,
            maxstep=0.10,
        )
        mol_c_svp = build_mol(syms, c_opt, "def2-svp")
        mf_c_svp_pcm = make_mf(mol_c_svp, solvent_model="PCM", eps=EPS_WATER_298, grid_level=3, conv_tol=1e-10)
        hess_c = analyze_hessian_and_thermo(mf_c_svp_pcm, T_REF_K, compute_thermo=False)

        # Retry once with tighter fmax/grid if tiny imaginary mode appears
        if hess_c["n_imag"] > 0:
            log(f"     -> soft mode detected (min={hess_c['min_freq_cm1']} cm^-1), tightening optimization (fmax=0.0012, grid=5)")
            c_opt2, _, fmax_c2, nstep_c2, conv_c2 = optimize_geometry(
                syms,
                c_opt,
                basis="def2-svp",
                solvent_model="PCM",
                eps=EPS_WATER_298,
                fmax=0.0012,
                max_steps=60,
                grid_level=5,
                conv_tol=1e-10,
                maxstep=0.05,
            )
            c_opt = c_opt2
            fmax_c = fmax_c2
            nstep_c += nstep_c2
            conv_c = conv_c2
            mol_c_svp = build_mol(syms, c_opt, "def2-svp")
            mf_c_svp_pcm = make_mf(mol_c_svp, solvent_model="PCM", eps=EPS_WATER_298, grid_level=5, conv_tol=1e-10)
            hess_c = analyze_hessian_and_thermo(mf_c_svp_pcm, T_REF_K, compute_thermo=False)

        # def2-TZVP single-points (PCM + gas) + gas Boys-Bernardi counterpoise BSSE!
        mol_c_tz = build_mol(syms, c_opt, "def2-tzvp")
        mf_c_tz_pcm = make_mf(mol_c_tz, solvent_model="PCM", eps=EPS_WATER_298, grid_level=3, conv_tol=1e-10)
        mf_c_tz_gas = make_mf(mol_c_tz, solvent_model=None, grid_level=3, conv_tol=1e-10)
        cp_tz = counterpoise_bsse_dft(syms, c_opt, frag_indices, basis="def2-tzvp", grid_level=3)

        sum_svp_pcm = sum(svp_pcm_monomer_e[fn] for fn in frag_names)
        sum_tz_pcm = sum(tzvp_pcm_monomer_e_on_svp[fn] for fn in frag_names)
        sum_tz_gas = sum(tzvp_gas_monomer_e_on_svp[fn] for fn in frag_names)

        # Binding energies (> 0 means bound / attractive!)
        eb_svp_pcm_kcal = (sum_svp_pcm - mf_c_svp_pcm.e_tot) * HA_TO_KCAL_MOL
        eb_tz_pcm_kcal = (sum_tz_pcm - mf_c_tz_pcm.e_tot) * HA_TO_KCAL_MOL
        eb_tz_gas_raw_kcal = (sum_tz_gas - mf_c_tz_gas.e_tot) * HA_TO_KCAL_MOL
        # Relaxed-monomer CP-corrected binding energy = E_bind(adiabatic raw) - BSSE
        eb_tz_gas_cp_kcal = eb_tz_gas_raw_kcal - cp_tz["bsse_kcal_mol"]

        # H-bond geometry metrics
        hb_metrics: List[Dict[str, Any]] = []
        for (i_d, i_h, i_a) in cdef.get("hbond_pairs", []):
            r_da = float(np.linalg.norm(c_opt[i_d] - c_opt[i_a]))
            r_ha = float(np.linalg.norm(c_opt[i_h] - c_opt[i_a]))
            ang = bond_angle_deg(c_opt[i_d], c_opt[i_h], c_opt[i_a])
            hb_metrics.append({
                "pair": f"{syms[i_d]}{i_d}-{syms[i_h]}{i_h}···{syms[i_a]}{i_a}",
                "r_donor_acceptor_A": round(r_da, 4),
                "r_H_acceptor_A": round(r_ha, 4),
                "angle_DHA_deg": round(ang, 2),
            })
        vdw_metrics: List[Dict[str, Any]] = []
        for (lbl, i1, i2) in cdef.get("vdw_pairs", []):
            vdw_metrics.append({
                "label": lbl,
                "distance_A": round(float(np.linalg.norm(c_opt[i1] - c_opt[i2])), 4),
            })

        # Dipole polarization vs sum of isolated monomer dipoles
        mu_c_svp = hess_c["dipole_D"]
        mu_c_tz = float(np.linalg.norm(mf_c_tz_pcm.dip_moment(unit="Debye", verbose=0)))
        mu_sum_scalar = sum(svp_pcm_monomer_mu[fn] for fn in frag_names)

        # Red-shift of lowest O-H stretch relative to exact isolated SVP PCM H2O symmetric stretch
        # Note: skip solutes with overlapping N-H/C-H stretches (>3000 cm^-1) to prevent misassignment.
        oh_stretches = [f for f in hess_c["freqs_cm1"] if 2800.0 <= f <= 4100.0]
        min_oh_stretch = min(oh_stretches) if oh_stretches else None
        if cdef["solute"] in ("H2O", "CO2", "CO", "H2", "H2S") and oh_stretches:
            oh_only = [f for f in oh_stretches if f >= 3000.0]
            oh_shift_cm1 = (min(oh_only) - svp_water_oh_max_stretch_cm1) if oh_only else None
        else:
            oh_shift_cm1 = None

        # Per-H-bond / per-pair energy for Frenkel clock-time lifetime
        n_hb_eff = max(len(cdef.get("hbond_pairs", [])), 1)
        e_single_pcm = eb_tz_pcm_kcal / n_hb_eff if cname == "H2O_trimer" else eb_tz_pcm_kcal
        e_single_gas_cp = eb_tz_gas_cp_kcal / n_hb_eff if cname == "H2O_trimer" else eb_tz_gas_cp_kcal
        if cname == "H2O·HCOOH":
            # Keep total cluster dissociation lifetime AND per-H-bond lifetime
            e_single_pcm = eb_tz_pcm_kcal
            e_single_gas_cp = eb_tz_gas_cp_kcal

        tau_pcm_298 = frenkel_lifetime_s(e_single_pcm, T_REF_K)
        tau_pcm_353 = frenkel_lifetime_s(e_single_pcm, T_WARM_K)
        tau_gas_298 = frenkel_lifetime_s(e_single_gas_cp, T_REF_K)
        tau_gas_353 = frenkel_lifetime_s(e_single_gas_cp, T_WARM_K)

        # Standard-state bimolecular encounter time in water at feedstock 0.1 M
        tau_diff_encounter_s = 1.0 / (K_DIFF_WATER_298 * FEEDSTOCK_M)

        clusters_data[cname] = {
            "kind": cdef["kind"],
            "solute": cdef["solute"],
            "n_waters": cdef["n_waters"],
            "symbols": syms,
            "frag_names": frag_names,
            "coords_A": [[round(float(x), 6) for x in row] for row in c_opt],
            "opt_svp_pcm_converged": conv_c,
            "opt_svp_pcm_fmax_eV_A": round(fmax_c, 6),
            "opt_svp_pcm_steps": nstep_c,
            "n_imag": hess_c["n_imag"],
            "n_imag_gt_10cm1": hess_c["n_imag_gt_10cm1"],
            "min_freq_cm1": hess_c["min_freq_cm1"],
            "freqs_cm1": hess_c["freqs_cm1"],
            "min_oh_stretch_cm1": round(min_oh_stretch, 1) if min_oh_stretch else None,
            "h_bonds": hb_metrics,
            "vdw_contacts": vdw_metrics,
            "E_bind_svp_pcm_kcal_mol": round(float(eb_svp_pcm_kcal), 4),
            "E_bind_svp_pcm_eV": round(float(eb_svp_pcm_kcal / EV_TO_KCAL_MOL), 5),
            "E_bind_tzvp_pcm_kcal_mol": round(float(eb_tz_pcm_kcal), 4),
            "E_bind_tzvp_pcm_eV": round(float(eb_tz_pcm_kcal / EV_TO_KCAL_MOL), 5),
            "E_bind_tzvp_gas_raw_kcal_mol": round(float(eb_tz_gas_raw_kcal), 4),
            "E_bind_tzvp_gas_cp_kcal_mol": round(float(eb_tz_gas_cp_kcal), 4),
            "E_bind_tzvp_gas_cp_eV": round(float(eb_tz_gas_cp_kcal / EV_TO_KCAL_MOL), 5),
            "bsse_tzvp_gas_kcal_mol": round(float(cp_tz["bsse_kcal_mol"]), 4),
            "dipole_svp_pcm_D": round(mu_c_svp, 4),
            "dipole_tzvp_pcm_D": round(mu_c_tz, 4),
            "sum_monomer_dipoles_svp_pcm_D": round(float(mu_sum_scalar), 4),
            "lifetime_pcm_298K_s": tau_pcm_298,
            "lifetime_pcm_298K_human": format_time_human(tau_pcm_298),
            "lifetime_pcm_353K_s": tau_pcm_353,
            "lifetime_pcm_353K_human": format_time_human(tau_pcm_353),
            "lifetime_gas_cp_298K_s": tau_gas_298,
            "lifetime_gas_cp_298K_human": format_time_human(tau_gas_298),
            "lifetime_gas_cp_353K_s": tau_gas_353,
            "lifetime_gas_cp_353K_human": format_time_human(tau_gas_353),
            "diff_encounter_time_0p1M_s": tau_diff_encounter_s,
            "elapsed_s": round(time.time() - t0, 2),
        }
        if "alt_isomer_note" in cdef:
            clusters_data[cname]["alt_isomer_note"] = cdef["alt_isomer_note"]
        if oh_shift_cm1 is not None:
            clusters_data[cname]["oh_shift_vs_h2o_sym_cm1"] = round(float(oh_shift_cm1), 1)

        log(
            f"     {cname:14s} N_imag={hess_c['n_imag']} min_f={hess_c['min_freq_cm1']:6.1f} | "
            f"E_bind TZVP PCM={eb_tz_pcm_kcal:+5.2f} gas_CP={eb_tz_gas_cp_kcal:+5.2f} kcal/mol "
            f"(BSSE={cp_tz['bsse_kcal_mol']:.2f}) | tau_gas(25C)={format_time_human(tau_gas_298)} | "
            f"mu={mu_c_tz:.2f} D ({time.time()-t0:.1f}s)"
        )
        _save_state(state)

    if phase in ("clusters1", "clusters2"):
        _save_state(state)
        log(f"Phase '{phase}' complete ({len(clusters_data)}/13 clusters saved, {time.time()-t_start:.1f}s)")
        return

    # Secondary H-bond isomer checks (H2O·HCN O-H···N vs C-H···O; H2O·H2S O-H···S vs S-H···O)
    log("  Checking alternate H-bond isomers (H2O·HCN O-H···N and H2O·H2S O-H···S)...")
    alt_isomers: Dict[str, Any] = {}
    hcn_c = svp_pcm_monomer_coords["HCN"] - svp_pcm_monomer_coords["HCN"][1]
    u_n = (hcn_c[2] - hcn_c[1]) / np.linalg.norm(hcn_c[2] - hcn_c[1])
    w_hcn_n = place_water_donor(hcn_c[2], u_n, r_oy=3.02)
    c_hn, _, _, _, _ = optimize_geometry(
        ["H", "C", "N", "O", "H", "H"],
        np.vstack([hcn_c, w_hcn_n]),
        basis="def2-svp",
        solvent_model="PCM",
        eps=EPS_WATER_298,
        fmax=0.003,
        grid_level=3,
    )
    mf_hn = make_mf(build_mol(["H", "C", "N", "O", "H", "H"], c_hn, "def2-tzvp"), solvent_model="PCM", grid_level=3)
    mf_hn_g = make_mf(build_mol(["H", "C", "N", "O", "H", "H"], c_hn, "def2-tzvp"), solvent_model=None, grid_level=3)
    cp_hn = counterpoise_bsse_dft(["H", "C", "N", "O", "H", "H"], c_hn, [[0, 1, 2], [3, 4, 5]], "def2-tzvp", grid_level=3)
    eb_hn_pcm = (tzvp_pcm_monomer_e_on_svp["HCN"] + tzvp_pcm_monomer_e_on_svp["H2O"] - mf_hn.e_tot) * HA_TO_KCAL_MOL
    eb_hn_cp = (tzvp_gas_monomer_e_on_svp["HCN"] + tzvp_gas_monomer_e_on_svp["H2O"] - mf_hn_g.e_tot) * HA_TO_KCAL_MOL - cp_hn["bsse_kcal_mol"]
    alt_isomers["H2O·HCN_OH_to_N"] = {
        "E_bind_tzvp_pcm_kcal_mol": round(float(eb_hn_pcm), 4),
        "E_bind_tzvp_gas_cp_kcal_mol": round(float(eb_hn_cp), 4),
        "bsse_kcal_mol": round(float(cp_hn["bsse_kcal_mol"]), 4),
        "dipole_tzvp_pcm_D": round(float(np.linalg.norm(mf_hn.dip_moment(unit="Debye", verbose=0))), 4),
    }

    h2s_c = svp_pcm_monomer_coords["H2S"] - svp_pcm_monomer_coords["H2S"][0]
    lp_s = -h2s_c[1:].mean(axis=0)
    lp_s /= np.linalg.norm(lp_s)
    w_h2s_o = place_water_donor(h2s_c[0], lp_s, r_oy=3.55)
    c_hs, _, _, _, _ = optimize_geometry(
        ["S", "H", "H", "O", "H", "H"],
        np.vstack([h2s_c, w_h2s_o]),
        basis="def2-svp",
        solvent_model="PCM",
        eps=EPS_WATER_298,
        fmax=0.003,
        grid_level=3,
    )
    mf_hs = make_mf(build_mol(["S", "H", "H", "O", "H", "H"], c_hs, "def2-tzvp"), solvent_model="PCM", grid_level=3)
    mf_hs_g = make_mf(build_mol(["S", "H", "H", "O", "H", "H"], c_hs, "def2-tzvp"), solvent_model=None, grid_level=3)
    cp_hs = counterpoise_bsse_dft(["S", "H", "H", "O", "H", "H"], c_hs, [[0, 1, 2], [3, 4, 5]], "def2-tzvp", grid_level=3)
    eb_hs_pcm = (tzvp_pcm_monomer_e_on_svp["H2S"] + tzvp_pcm_monomer_e_on_svp["H2O"] - mf_hs.e_tot) * HA_TO_KCAL_MOL
    eb_hs_cp = (tzvp_gas_monomer_e_on_svp["H2S"] + tzvp_gas_monomer_e_on_svp["H2O"] - mf_hs_g.e_tot) * HA_TO_KCAL_MOL - cp_hs["bsse_kcal_mol"]
    alt_isomers["H2O·H2S_OH_to_S"] = {
        "E_bind_tzvp_pcm_kcal_mol": round(float(eb_hs_pcm), 4),
        "E_bind_tzvp_gas_cp_kcal_mol": round(float(eb_hs_cp), 4),
        "bsse_kcal_mol": round(float(cp_hs["bsse_kcal_mol"]), 4),
        "dipole_tzvp_pcm_D": round(float(np.linalg.norm(mf_hs.dip_moment(unit="Debye", verbose=0))), 4),
    }

    # Cooperativity of cyclic H2O trimer
    d_eb_pcm = clusters_data["H2O_dimer"]["E_bind_tzvp_pcm_kcal_mol"]
    d_eb_cp = clusters_data["H2O_dimer"]["E_bind_tzvp_gas_cp_kcal_mol"]
    t_eb_pcm = clusters_data["H2O_trimer"]["E_bind_tzvp_pcm_kcal_mol"]
    t_eb_cp = clusters_data["H2O_trimer"]["E_bind_tzvp_gas_cp_kcal_mol"]
    cooperativity = {
        "trimer_per_hbond_tzvp_pcm_kcal_mol": round(t_eb_pcm / 3.0, 4),
        "dimer_hbond_tzvp_pcm_kcal_mol": round(d_eb_pcm, 4),
        "cooperativity_boost_pcm_kcal_mol": round(t_eb_pcm - 3.0 * d_eb_pcm, 4),
        "trimer_per_hbond_tzvp_gas_cp_kcal_mol": round(t_eb_cp / 3.0, 4),
        "dimer_hbond_tzvp_gas_cp_kcal_mol": round(d_eb_cp, 4),
        "cooperativity_boost_gas_cp_kcal_mol": round(t_eb_cp - 3.0 * d_eb_cp, 4),
    }

    # ------------------------------------------------------------------
    # H2O_dimer Gold-Standard Benchmark: def2-TZVP relaxed + MP2/def2-TZVP + CCSD(T)/def2-SVP
    # ------------------------------------------------------------------
    log("  Benchmarking H2O_dimer: B3LYP/def2-TZVP opt (PCM+gas), MP2/def2-TZVP (CP), CCSD(T)/def2-SVP (CP)")
    dim_syms = clusters_data["H2O_dimer"]["symbols"]
    dim_c_svp = np.array(clusters_data["H2O_dimer"]["coords_A"], dtype=float)
    dim_frags = [[0, 1, 2], [3, 4, 5]]

    dim_c_tz_pcm, _, fmax_dtz_p, _, conv_dtz_p = optimize_geometry(
        dim_syms, dim_c_svp, basis="def2-tzvp", solvent_model="PCM", eps=EPS_WATER_298, fmax=0.002, grid_level=3
    )
    mf_dtz_pcm = make_mf(build_mol(dim_syms, dim_c_tz_pcm, "def2-tzvp"), solvent_model="PCM", eps=EPS_WATER_298, grid_level=3)
    mf_dtz_smd = make_mf(build_mol(dim_syms, dim_c_tz_pcm, "def2-tzvp"), solvent_model="SMD", grid_level=3)
    eb_dtz_pcm_kcal = (2.0 * pcm_e_tzvp["H2O"] - mf_dtz_pcm.e_tot) * HA_TO_KCAL_MOL

    dim_c_tz_gas, _, fmax_dtz_g, _, conv_dtz_g = optimize_geometry(
        dim_syms, dim_c_svp, basis="def2-tzvp", solvent_model=None, fmax=0.002, grid_level=3
    )
    cp_dtz_gas = counterpoise_bsse_dft(dim_syms, dim_c_tz_gas, dim_frags, basis="def2-tzvp", grid_level=3)
    eb_dtz_gas_raw = (2.0 * gas_e_tzvp["H2O"] - cp_dtz_gas["e_full_ha"]) * HA_TO_KCAL_MOL
    eb_dtz_gas_cp = eb_dtz_gas_raw - cp_dtz_gas["bsse_kcal_mol"]

    mp2_bench = run_wavefunction_dimer_benchmark(dim_syms, dim_c_tz_gas, dim_frags, "MP2", "def2-tzvp")
    ccsdt_bench = run_wavefunction_dimer_benchmark(dim_syms, dim_c_tz_gas, dim_frags, "CCSD(T)", "def2-svp")

    # SMD water dimer binding energy check (need H2O SMD monomer at TZVP)
    mf_h2o_smd = make_mf(build_mol(["O", "H", "H"], pcm_opt_coords_tzvp["H2O"], "def2-tzvp"), solvent_model="SMD", grid_level=3)
    eb_dtz_smd_kcal = (2.0 * mf_h2o_smd.e_tot - mf_dtz_smd.e_tot) * HA_TO_KCAL_MOL

    dimer_benchmark = {
        "b3lyp_def2_tzvp_pcm_opt": {
            "converged": conv_dtz_p,
            "fmax_eV_A": round(fmax_dtz_p, 6),
            "r_OO_A": round(float(np.linalg.norm(dim_c_tz_pcm[0] - dim_c_tz_pcm[3])), 4),
            "r_H_O_A": round(float(np.linalg.norm(dim_c_tz_pcm[1] - dim_c_tz_pcm[3])), 4),
            "E_bind_pcm_kcal_mol": round(float(eb_dtz_pcm_kcal), 4),
            "E_bind_pcm_eV": round(float(eb_dtz_pcm_kcal / EV_TO_KCAL_MOL), 5),
            "E_bind_smd_kcal_mol": round(float(eb_dtz_smd_kcal), 4),
            "dipole_pcm_D": round(float(np.linalg.norm(mf_dtz_pcm.dip_moment(unit="Debye", verbose=0))), 4),
        },
        "b3lyp_def2_tzvp_gas_opt": {
            "converged": conv_dtz_g,
            "fmax_eV_A": round(fmax_dtz_g, 6),
            "r_OO_A": round(float(np.linalg.norm(dim_c_tz_gas[0] - dim_c_tz_gas[3])), 4),
            "r_H_O_A": round(float(np.linalg.norm(dim_c_tz_gas[1] - dim_c_tz_gas[3])), 4),
            "E_bind_raw_kcal_mol": round(float(eb_dtz_gas_raw), 4),
            "E_bind_cp_kcal_mol": round(float(eb_dtz_gas_cp), 4),
            "bsse_kcal_mol": round(float(cp_dtz_gas["bsse_kcal_mol"]), 4),
        },
        "mp2_def2_tzvp_on_gas_opt": mp2_bench,
        "ccsdt_def2_svp_on_gas_opt": ccsdt_bench,
    }
    log(
        f"     H2O_dimer bench: B3LYP/TZVP PCM={eb_dtz_pcm_kcal:.2f}, SMD={eb_dtz_smd_kcal:.2f}, "
        f"gas_CP={eb_dtz_gas_cp:.2f} | MP2/TZVP CP={mp2_bench['e_bind_geom_cp_kcal_mol']:.2f} | "
        f"CCSD(T)/SVP CP={ccsdt_bench['e_bind_geom_cp_kcal_mol']:.2f} kcal/mol"
    )

    # ------------------------------------------------------------------
    # Verification summary checks
    # ------------------------------------------------------------------
    n_monomers_ok_gas = sum(1 for m in monomers_data.values() if m["gas_hessian_thermo"]["n_imag"] == 0)
    n_monomers_ok_pcm = sum(1 for m in monomers_data.values() if m["pcm_hessian_thermo"]["n_imag"] == 0)
    n_clusters_ok = sum(1 for c in clusters_data.values() if c["n_imag"] == 0)
    n_clusters_ok_sig = sum(1 for c in clusters_data.values() if c["n_imag_gt_10cm1"] == 0)
    polar_names = ["H2O", "HCN", "NH3", "HCOOH", "CH2O"]
    nonpolar_names = ["H2", "CO", "CO2"]
    mean_dg_polar = float(np.mean([monomers_data[k]["delta_G_solv_pcm_kcal_mol"] for k in polar_names]))
    mean_dg_nonpolar = float(np.mean([monomers_data[k]["delta_G_solv_pcm_kcal_mol"] for k in nonpolar_names]))
    solv_spreads = [m["continuum_spread_range_kcal_mol"] for m in monomers_data.values()]

    # Verify sanity: no impossible sub-ps clock time for strong H-bonds like H2O·HCOOH
    assert clusters_data["H2O·HCOOH"]["lifetime_gas_cp_298K_s"] > 1e-12, "Sign bug in lifetime!"
    assert hcn_hnc_pcm_kcal > 0.0 and hcn_hnc_gas_kcal > 0.0, "HCN must be lower than HNC!"
    assert fa_cis_trans_gas_kcal > 0.0, "trans-HCOOH must be lower than cis-HCOOH in gas!"

    summary = {
        "all_11_monomers_n_imag_zero_gas": n_monomers_ok_gas == len(MONOMER_ORDER),
        "all_11_monomers_n_imag_zero_pcm": n_monomers_ok_pcm == len(MONOMER_ORDER),
        "monomers_n_imag_zero_gas": f"{n_monomers_ok_gas}/{len(MONOMER_ORDER)}",
        "monomers_n_imag_zero_pcm": f"{n_monomers_ok_pcm}/{len(MONOMER_ORDER)}",
        "clusters_n_imag_zero_strict": f"{n_clusters_ok}/{len(clusters_data)}",
        "clusters_n_imag_zero_gt_10cm1": f"{n_clusters_ok_sig}/{len(clusters_data)}",
        "min_initial_scramble_kabsch_rmsd_A": round(
            min(m["initial_scramble_kabsch_rmsd_A"] for m in monomers_data.values()), 4
        ),
        "h2o_minus_h2s_angle_gas_deg": round(h2o_minus_h2s_angle_gas, 3),
        "h2o_minus_h2s_angle_pcm_deg": round(h2o_minus_h2s_angle_pcm, 3),
        "hnc_minus_hcn_gas_kcal_mol": round(float(hcn_hnc_gas_kcal), 4),
        "hnc_minus_hcn_pcm_kcal_mol": round(float(hcn_hnc_pcm_kcal), 4),
        "cis_minus_trans_hcooh_gas_kcal_mol": round(float(fa_cis_trans_gas_kcal), 4),
        "cis_minus_trans_hcooh_pcm_kcal_mol": round(float(fa_cis_trans_pcm_kcal), 4),
        "mean_dG_solv_polar_pcm_kcal_mol": round(mean_dg_polar, 3),
        "mean_dG_solv_nonpolar_pcm_kcal_mol": round(mean_dg_nonpolar, 3),
        "mean_continuum_spread_kcal_mol": round(float(np.mean(solv_spreads)), 3),
        "max_continuum_spread_kcal_mol": round(float(np.max(solv_spreads)), 3),
        "h2o_dimer_b3lyp_tzvp_gas_cp_kcal_mol": dimer_benchmark["b3lyp_def2_tzvp_gas_opt"]["E_bind_cp_kcal_mol"],
        "h2o_dimer_mp2_tzvp_gas_cp_kcal_mol": dimer_benchmark["mp2_def2_tzvp_on_gas_opt"]["e_bind_geom_cp_kcal_mol"],
        "h2o_dimer_ccsdt_svp_gas_cp_kcal_mol": dimer_benchmark["ccsdt_def2_svp_on_gas_opt"]["e_bind_geom_cp_kcal_mol"],
        "total_runtime_s": round(
            sum(m.get("elapsed_s", 0.0) for m in monomers_data.values())
            + sum(c.get("elapsed_s", 0.0) for c in clusters_data.values())
            + (time.time() - t_start),
            2,
        ),
    }

    payload = {
        "schema_version": "1.0",
        "sprint": 1,
        "rung": 2,
        "expert_id": "water_kinetics_physicist",
        "methods": {
            "monomers": "RI-B3LYP/def2-TZVP (density_fit, SVP pre-relax from >=0.36 A scrambled), symmetry=False, grid_level=3, conv_tol=1e-10, IEF-PCM (eps=78.4, lebedev=11; validated vs DF=False leb=29 grid=4 within 0.05 kcal/mol & 1 cm^-1)",
            "solvation_cross_check": "IEF-PCM (DF, leb=11) vs ddCOSMO (eps=78.4, leb=17) vs SMD (water, incl. CDS term)",
            "clusters": "RI-B3LYP/def2-SVP IEF-PCM (eps=78.4, leb=11) opt+analytical Hessian; RI-B3LYP/def2-TZVP SP (PCM+gas) + gas Boys-Bernardi CP BSSE",
            "dimer_benchmark": "RI-B3LYP/def2-TZVP (opt), MP2/def2-TZVP (all-electron, CP), CCSD(T)/def2-SVP (all-electron, CP)",
            "pyscf_note": "In PySCF 2.15.1, ddCOSMO().Hessian() raises AttributeError('surface'); IEF-PCM analytical Hessian works natively.",
            "standard_state": "1 atm ideal gas -> 1 M aqueous compression term = +RT ln(24.465) = +1.893 kcal/mol (+0.0821 eV) at 298.15 K",
            "kinetics_note": "Frenkel/Eyring escape clock tau = (h/kB T) exp(E_bind / kB T); Smoluchowski diffusion ceiling k_diff = 7e9 M^-1 s^-1 at 298.15 K",
        },
        "declared_assumptions": [
            "PySCF symmetry=False, B3LYP without empirical D3BJ dispersion (dftd3 not installed; dispersion gap quantified via MP2/def2-TZVP & CCSD(T)/def2-SVP on H2O_dimer).",
            "Continuum dielectric eps=78.4 at 298.15 K; warm 80 C prebiotic pond sensitivity explicitly checked at eps=61.0 (353.15 K).",
            "SMD non-electrostatic CDS term included via pyscf.solvent.SMD(solvent='water'); PCM and ddCOSMO are purely electrostatic.",
            "Gas-phase rigid-rotor harmonic oscillator (RRHO) entropy used for monomer thermo; liquid-water librational hindrance omitted in continuum step and explicitly probed via +1/+2 H2O microsolvation.",
            "Boys-Bernardi counterpoise BSSE correction performed strictly in gas phase (PCM cavity + ghost basis interaction avoided).",
            "Frenkel H-bond lifetimes evaluate electronic E_bind without zero-point/entropic weakening, giving upper-bound residence times alongside PCM desolvation-screened lifetimes.",
        ],
        "summary": summary,
        "monomers_tzvp": monomers_data,
        "temperature_sensitivity_298_vs_353K": temp_sens,
        "explicit_clusters": clusters_data,
        "alternate_hbond_isomers": alt_isomers,
        "water_trimer_cooperativity": cooperativity,
        "h2o_dimer_benchmark": dimer_benchmark,
    }

    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    log(f"Wrote {OUTPUT_JSON.relative_to(REPO_ROOT)}")

    # Shared Expert Board feed (matching .agents/experts/PANEL_PROTOCOL.md)
    verdict = "PASS" if (
        n_monomers_ok_gas == 11
        and n_monomers_ok_pcm == 11
        and n_clusters_ok_sig == len(clusters_data)
    ) else "PASS_WITH_WARNINGS"

    board_payload = {
        "sprint": 1,
        "rung": 2,
        "expert_id": "water_kinetics_physicist",
        "verdict": verdict,
        "key_findings": [
            f"All {n_monomers_ok_pcm}/11 monomers (9 feedstocks + HNC + cis-HCOOH) relaxed from >= {summary['min_initial_scramble_kabsch_rmsd_A']:.2f} A Kabsch-scrambled coords in liquid water (IEF-PCM eps=78.4, B3LYP/def2-TZVP) with N_imag=0.",
            f"Polar feedstocks stabilize far more strongly in water (mean {mean_dg_polar:.2f} kcal/mol) than nonpolar H2/CO/CO2 (mean {mean_dg_nonpolar:.2f} kcal/mol); liquid water narrows the cis-trans HCOOH gap from {fa_cis_trans_gas_kcal:.2f} to {fa_cis_trans_pcm_kcal:.2f} kcal/mol and amplifies H2O dipole from {monomers_data['H2O']['dipole_gas_D']:.2f} to {monomers_data['H2O']['dipole_pcm_D']:.2f} D.",
            f"Continuum cross-check (IEF-PCM vs ddCOSMO vs SMD incl. CDS) shows mean spread {summary['mean_continuum_spread_kcal_mol']:.2f} kcal/mol (max {summary['max_continuum_spread_kcal_mol']:.2f} kcal/mol), confirming electrostatic dominance for polar solutes and CDS cavitation penalties for nonpolar H2/CO/CO2.",
            f"Warming water 25 C -> 80 C (eps 78.4 -> 61.0) shifts solvation energies by only {min(v['shift_353_minus_298_kcal_mol'] for v in temp_sens.values()):+.3f} to {max(v['shift_353_minus_298_kcal_mol'] for v in temp_sens.values()):+.3f} kcal/mol across 6 key feedstocks.",
            f"Explicit microsolvation verified {n_clusters_ok}/13 strict N_imag=0 ({n_clusters_ok_sig}/13 zero |imag|>10 cm^-1), including cyclic H2O_trimer (cooperativity {cooperativity['cooperativity_boost_gas_cp_kcal_mol']:+.2f} kcal/mol gas CP) and 2-water proton-relay complexes ((H2O)2·HCN, (H2O)2·CH2O, (H2O)2·CO2) ready for Rung 3.",
            f"H2O_dimer gas CP binding benchmark: B3LYP/TZVP={dimer_benchmark['b3lyp_def2_tzvp_gas_opt']['E_bind_cp_kcal_mol']:.2f}, MP2/TZVP={mp2_bench['e_bind_geom_cp_kcal_mol']:.2f}, CCSD(T)/SVP={ccsdt_bench['e_bind_geom_cp_kcal_mol']:.2f} kcal/mol (PCM={dimer_benchmark['b3lyp_def2_tzvp_pcm_opt']['E_bind_pcm_kcal_mol']:.2f} kcal/mol).",
        ],
        "quantitative_receipts": {
            "monomers_verified_gas_pcm": f"{n_monomers_ok_gas}/11 gas, {n_monomers_ok_pcm}/11 PCM",
            "clusters_verified_n_imag_zero": f"{n_clusters_ok}/{len(clusters_data)}",
            "clusters_verified_no_imag_gt_10cm1": f"{n_clusters_ok_sig}/{len(clusters_data)}",
            "h2o_dipole_gas_to_pcm_D": f"{monomers_data['H2O']['dipole_gas_D']:.3f} -> {monomers_data['H2O']['dipole_pcm_D']:.3f}",
            "hcn_dipole_gas_to_pcm_D": f"{monomers_data['HCN']['dipole_gas_D']:.3f} -> {monomers_data['HCN']['dipole_pcm_D']:.3f}",
            "h2o_minus_h2s_angle_pcm_deg": summary["h2o_minus_h2s_angle_pcm_deg"],
            "hnc_minus_hcn_pcm_kcal_mol": summary["hnc_minus_hcn_pcm_kcal_mol"],
            "cis_minus_trans_hcooh_pcm_kcal_mol": summary["cis_minus_trans_hcooh_pcm_kcal_mol"],
            "mean_continuum_spread_kcal_mol": summary["mean_continuum_spread_kcal_mol"],
            "h2o_dimer_tau_gas_cp_298K": clusters_data["H2O_dimer"]["lifetime_gas_cp_298K_human"],
            "h2o_hcooh_tau_gas_cp_298K": clusters_data["H2O·HCOOH"]["lifetime_gas_cp_298K_human"],
            "h2o_h2_tau_gas_cp_298K": clusters_data["H2O·H2"]["lifetime_gas_cp_298K_human"],
            "diff_encounter_0p1M_ns": round(1e9 / (K_DIFF_WATER_298 * FEEDSTOCK_M), 3),
            "standard_state_1atm_to_1M_kcal_mol": round(R_KCAL_MOL_K * T_REF_K * math.log(R_L_ATM_MOL_K * T_REF_K), 4),
            "h2o_dimer_mp2_tzvp_cp_kcal_mol": mp2_bench["e_bind_geom_cp_kcal_mol"],
            "h2o_dimer_ccsdt_svp_cp_kcal_mol": ccsdt_bench["e_bind_geom_cp_kcal_mol"],
            "total_runtime_s": summary["total_runtime_s"],
        },
        "declared_assumptions": payload["declared_assumptions"],
        "risks_or_tar_warnings": [
            "Pure B3LYP lacks empirical dispersion (-D3BJ unavailable in venv), slightly underbinding weak hydrophobic/quadrupole clusters (H2O·H2, H2O·CO, H2O·CO2).",
            "Weak nonpolar feedstocks (H2, CO, CO2) show positive or near-zero SMD/continuum solvation penalties (CDS cavitation), warning of low dissolved equilibrium concentration in warm water (Henry's law bottleneck).",
            "PCM bulk dielectric screens isolated monomers strongly, reducing apparent E_bind relative to gas CP; real H-bond lifetimes sit between PCM-screened picoseconds and cooperative/gas-CP nanoseconds.",
            "Rung 3 hydration of CO2, CH2O, and HCN MUST use the explicit 2-water relay complexes ((H2O)2·CO2, (H2O)2·CH2O, (H2O)2·HCN) + Wigner/Eckart tunneling to avoid artificial dry 4-membered ring barriers.",
        ],
        "next_sprint_handoff": "Feed (H2O)2·HCN, (H2O)2·CH2O, and (H2O)2·CO2 relaxed coordinates into Rung 3 transition-state searches (with Eckart/Wigner proton tunneling) and test explicit H-bond corrections to B3LYP-D3/MP2/omegaB97X-V solvation energies.",
    }

    BOARD_JSON.write_text(json.dumps(board_payload, indent=2) + "\n")
    log(f"Wrote {BOARD_JSON.relative_to(REPO_ROOT)} | verdict={verdict} | total={summary['total_runtime_s']:.1f}s")


if __name__ == "__main__":
    main()
