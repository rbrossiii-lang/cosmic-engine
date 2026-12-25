"""Mission Spine II — Rung 4 (exp22 marathon, Sprint 1 / Board sprint4):
Uniform-basis aqueous valley library expansion (DF-B3LYP + IEF-PCM eps=78.4, symmetry=False).

Strict CPU discipline:
  - Forces single-threaded BLAS / OpenMP / PySCF (1 CPU core) so concurrent peer SMEs
    share the remaining 3 cores cleanly.
Basis rules (src/quantum_core.py):
  - Neutrals (charge >= 0): def2-SVP opt + analytical Hessian (grid=2, leb=17)
    -> def2-TZVP SP (grid=3, leb=17), plus def2-TZVPD SP for anion-reaction partners
    (and optional eps=60.9 SP for 353.15 K liquid-water dielectric sensitivity disclosure).
  - Anions (charge < 0): MANDATORY def2-SVPD opt + analytical Hessian (grid=2, leb=17)
    -> def2-TZVPD SP (grid=3, leb=17), plus eps=60.9 SP.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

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
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS
from pyscf import lib
from pyscf.data import nist
from pyscf.hessian import thermo as pyscf_thermo

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import quantum_core as qc

OUT_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = OUT_DIR / "checkpoints"
BOARD_DIR = OUT_DIR / "expert_board"
SPRINT2_PATH = OUT_DIR / "sprint2_formose_valleys.json"
OUT_JSON = OUT_DIR / "exp22_s1_formose_valleys.json"
INCR_DIR = OUT_DIR / "checkpoints" / "exp22_s1_valleys"
BOARD_JSON = BOARD_DIR / "sprint4_quantum_chemist.json"

HA_TO_KCAL = (nist.HARTREE2J * nist.AVOGADRO) / 4184.0
HA_TO_EV = nist.HARTREE2EV
BOHR_TO_ANG = nist.BOHR
GRAD_AU_TO_EV_A = HA_TO_EV / BOHR_TO_ANG
R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.082057366080960
H_PLANCK = 6.62607015e-34
K_BOLTZ = 1.380649e-23
C_LIGHT_CM_S = 2.99792458e10
AU_TO_CM1 = 219474.63136320
QRRHO_OMEGA0_CM1 = 100.0
QRRHO_ALPHA = 4.0
GRID_OPT_HESS = 2
GRID_SP = 3
LEBEDEV_ORDER = 17
EPS_298K = 78.4
EPS_353K = qc.water_dielectric_ref(353.15)
OPT_FMAX_TARGET_EV_A = 0.020
OPT_FMAX_ACCEPT_EV_A = 0.025
OPT_MAX_STEPS = 85
PER_MOL_HARD_BUDGET_S = 240.0  # Soft guard for large C4 attempt if Hessian would blow up budget
TOTAL_WALL_CAP_S = 1500.0

COV_CUTOFF_ANG = {
    ("C", "C"): 1.85,
    ("C", "O"): 1.75,
    ("C", "N"): 1.75,
    ("O", "O"): 1.65,
    ("N", "O"): 1.65,
    ("C", "H"): 1.35,
    ("O", "H"): 1.25,
    ("N", "H"): 1.25,
    ("H", "H"): 0.95,
}


def _bond_list(symbols: Sequence[str], coords_ang: np.ndarray) -> List[str]:
    bonds: List[str] = []
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            key = tuple(sorted((symbols[i], symbols[j])))
            cutoff = COV_CUTOFF_ANG.get(key, 1.8)
            d = float(np.linalg.norm(coords_ang[i] - coords_ang[j]))
            if d <= cutoff:
                bonds.append(f"{key[0]}-{key[1]}")
    return sorted(bonds)


def _min_pair_dist(coords_ang: np.ndarray) -> float:
    n = len(coords_ang)
    dmin = 1e9
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(coords_ang[i] - coords_ang[j]))
            if d < dmin:
                dmin = d
    return dmin


def _perturb_coords(
    coords_ang: np.ndarray, amp_ang: float, seed: int
) -> Tuple[np.ndarray, List[float]]:
    """Apply random 3D perturbation to break any artificial planar/linear symmetry."""
    rng = np.random.default_rng(seed)
    c = np.asarray(coords_ang, dtype=float).copy()
    vecs = rng.normal(0.0, 1.0, size=c.shape)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    radii = rng.uniform(0.7 * amp_ang, 1.05 * amp_ang, size=(len(c), 1))
    disp = (vecs / norms) * radii
    c_new = c + disp
    mags = np.linalg.norm(disp, axis=1)
    return c_new, [round(float(mags.min()), 4), round(float(mags.max()), 4)]


def _formula_counts(symbols: Sequence[str]) -> Dict[str, int]:
    cnt = Counter(symbols)
    return {el: int(cnt[el]) for el in sorted(cnt.keys())}


def _xyz_string(name: str, charge: int, symbols: Sequence[str], coords_ang: np.ndarray, note: str) -> str:
    lines = [str(len(symbols)), f"{name} q={charge} {note}"]
    for s, (x, y, z) in zip(symbols, coords_ang):
        lines.append(f"{s:<2s}  {x:12.7f} {y:12.7f} {z:12.7f}")
    return "\n".join(lines)


def _std_1atm_to_1M_kcal_mol(T_K: float) -> float:
    return float(R_KCAL_MOL_K * T_K * math.log(R_L_ATM_MOL_K * T_K))


def _qrrho_vib_entropy_kcal_mol(
    freqs_cm1: np.ndarray, T_K: float, B_av_kg_m2: float
) -> Tuple[float, float]:
    """Return (S_vib_rrho_cal_mol_K, S_vib_qrrho_cal_mol_K) using Grimme (2012) interpolation."""
    s_rrho = 0.0
    s_qrrho = 0.0
    for nu_cm1 in freqs_cm1:
        nu = float(nu_cm1)
        if nu <= 0.0:
            continue
        freq_hz = nu * C_LIGHT_CM_S
        theta = (H_PLANCK * freq_hz) / (K_BOLTZ * T_K)
        if theta > 500.0:
            sr_i = 0.0
        else:
            sr_i = R_KCAL_MOL_K * 1000.0 * (theta / math.expm1(theta) - math.log1p(-math.exp(-theta)))
        mu = H_PLANCK / (8.0 * math.pi * math.pi * freq_hz)
        mu_p = (mu * B_av_kg_m2) / (mu + B_av_kg_m2)
        sr_rot = R_KCAL_MOL_K * 1000.0 * (
            0.5 + math.log(math.sqrt((8.0 * math.pi**3 * mu_p * K_BOLTZ * T_K) / (H_PLANCK**2)))
        )
        w = 1.0 / (1.0 + (QRRHO_OMEGA0_CM1 / nu) ** QRRHO_ALPHA)
        s_rrho += sr_i
        s_qrrho += w * sr_i + (1.0 - w) * sr_rot
    return float(s_rrho), float(s_qrrho)


def _avg_moment_of_inertia_kg_m2(symbols: Sequence[str], coords_ang: np.ndarray) -> float:
    masses_amu = qc.get_atomic_masses_amu(symbols)
    com = qc.center_of_mass_ang(symbols, coords_ang)
    rel = coords_ang - com
    inertia = np.zeros((3, 3), dtype=float)
    for m, r in zip(masses_amu, rel):
        inertia += m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    eigvals = np.linalg.eigvalsh(inertia)
    # amu * Ang^2 -> kg * m^2
    conv = 1.66053906660e-27 * 1e-20
    pos = [v for v in eigvals if v > 1e-6]
    return float(np.mean(pos) * conv) if pos else 1e-46


def _compute_thermo_block(
    mol_opt: Any,
    freq_au_pos: np.ndarray,
    freq_cm1_pos: np.ndarray,
    e_opt_ha: float,
    e_tzvp_ha: Optional[float],
    e_tzvpd_ha: Optional[float],
    e_tzvp_eps60p9_ha: Optional[float],
    e_tzvpd_eps60p9_ha: Optional[float],
    T_K: float,
    sigma_ideal: int,
    qrrho: bool,
    B_av_kg_m2: float,
) -> Dict[str, Any]:
    class _MockMF:
        def __init__(self, m: Any, e: float) -> None:
            self.mol = m
            self.e_tot = float(e)
            self.spin = m.spin

    th = pyscf_thermo.thermo(_MockMF(mol_opt, e_opt_ha), freq_au_pos, float(T_K), 101325.0)
    zpe_ha = float(th["ZPE"][0])
    h_1atm_ha = float(th["H_tot"][0])
    g_1atm_rrho_ha = float(th["G_tot"][0])
    s_tot_rrho_cal = float(th["S_tot"][0]) * HA_TO_KCAL * 1000.0
    s_rot_cal = float(th["S_rot"][0]) * HA_TO_KCAL * 1000.0
    sigma_pyscf = int(th["sym_number"][0]) if "sym_number" in th else 1

    if qrrho:
        s_vib_rrho, s_vib_qrrho = _qrrho_vib_entropy_kcal_mol(freq_cm1_pos, T_K, B_av_kg_m2)
        ds_cal = s_vib_qrrho - s_vib_rrho
        # G = H - T*S; delta G = -T * delta S
        g_1atm_raw_ha = g_1atm_rrho_ha - (T_K * (ds_cal / 1000.0)) / HA_TO_KCAL
        s_tot_cal = s_tot_rrho_cal + ds_cal
    else:
        g_1atm_raw_ha = g_1atm_rrho_ha
        s_tot_cal = s_tot_rrho_cal

    g_corr_1atm_raw_ha = g_1atm_raw_ha - e_opt_ha
    std_corr_kcal = _std_1atm_to_1M_kcal_mol(T_K)
    std_corr_ha = std_corr_kcal / HA_TO_KCAL
    g_1M_raw_ha = g_1atm_raw_ha + std_corr_ha

    sigma_corr_kcal = R_KCAL_MOL_K * T_K * math.log(float(sigma_ideal) / float(max(sigma_pyscf, 1)))
    sigma_corr_ha = sigma_corr_kcal / HA_TO_KCAL
    g_1M_si_ha = g_1M_raw_ha + sigma_corr_ha

    def _shift(e_sp: Optional[float], add_ha: float) -> Optional[float]:
        return float(e_sp + g_corr_1atm_raw_ha + add_ha) if e_sp is not None else None

    return {
        "T_K": float(T_K),
        "P_atm": 1.0,
        "qrrho": bool(qrrho),
        "sigma_pyscf": int(sigma_pyscf),
        "sigma_ideal": int(sigma_ideal),
        "sigma_mismatch": bool(sigma_pyscf != sigma_ideal),
        "sigma_corr_to_ideal_kcal_mol": round(sigma_corr_kcal, 6),
        "ZPE_kcal_mol": round(zpe_ha * HA_TO_KCAL, 6),
        "S_tot_cal_mol_K": round(s_tot_cal, 4),
        "S_rot_cal_mol_K": round(s_rot_cal, 4),
        "G_corr_1atm_raw_ha": float(g_corr_1atm_raw_ha),
        "G_corr_1atm_raw_kcal_mol": round(g_corr_1atm_raw_ha * HA_TO_KCAL, 6),
        "std_1atm_to_1M_kcal_mol": round(std_corr_kcal, 6),
        "H_1atm_raw_ha": float(h_1atm_ha),
        "G_1atm_raw_ha": float(g_1atm_raw_ha),
        "G_1M_raw_ha": float(g_1M_raw_ha),
        "G_1M_sigma_ideal_ha": float(g_1M_si_ha),
        "G_tzvp_1M_raw_ha": _shift(e_tzvp_ha, std_corr_ha),
        "G_tzvp_1M_sigma_ideal_ha": _shift(e_tzvp_ha, std_corr_ha + sigma_corr_ha),
        "G_tzvpd_1M_raw_ha": _shift(e_tzvpd_ha, std_corr_ha),
        "G_tzvpd_1M_sigma_ideal_ha": _shift(e_tzvpd_ha, std_corr_ha + sigma_corr_ha),
        "G_tzvp_eps60p9_1M_sigma_ideal_ha": _shift(e_tzvp_eps60p9_ha, std_corr_ha + sigma_corr_ha),
        "G_tzvpd_eps60p9_1M_sigma_ideal_ha": _shift(e_tzvpd_eps60p9_ha, std_corr_ha + sigma_corr_ha),
    }


class PySCFDFPCMCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        basis: str,
        charge: int,
        spin: int,
        grid_level: int,
        lebedev_order: int,
        eps: float,
        conv_tol: float = 1e-8,
    ):
        super().__init__()
        self.basis = basis
        self.charge = int(charge)
        self.spin = int(spin)
        self.grid_level = int(grid_level)
        self.lebedev_order = int(lebedev_order)
        self.eps = float(eps)
        self.conv_tol = float(conv_tol)
        self.last_dm: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.last_max_force_eV_A: float = 1e9
        self.n_evals: int = 0

    def calculate(self, atoms: Optional[Atoms] = None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        symbols = atoms.get_chemical_symbols()
        coords = atoms.get_positions()
        # Only reuse dm0 if same shape (always true during opt)
        mf = qc.build_df_solvent_mf(
            symbols,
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
            max_cycle=160,
            auxbasis=qc.DF_AUXBASIS,
            dm0=self.last_dm,
        )
        if not mf.converged:
            # Retry from fresh SAD guess if dm0 got stale
            mf = qc.build_df_solvent_mf(
                symbols,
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
                max_cycle=220,
                auxbasis=qc.DF_AUXBASIS,
                dm0=None,
            )
        self.last_mf = mf
        self.last_dm = mf.make_rdm1()
        self.n_evals += 1
        e_ev = float(mf.e_tot) * HA_TO_EV
        grad_au = mf.nuc_grad_method().kernel()
        forces_ev_a = -np.asarray(grad_au, dtype=float) * GRAD_AU_TO_EV_A
        self.last_max_force_eV_A = float(np.max(np.linalg.norm(forces_ev_a, axis=1)))
        self.results["energy"] = e_ev
        self.results["forces"] = forces_ev_a


def _run_hessian_and_freqs(mf: Any, symbols: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float], List[float], int, int]:
    t0 = time.time()
    hess_raw = mf.Hessian().kernel()
    h_4d = qc.hess_2d_to_4d(hess_raw, len(symbols))
    har = pyscf_thermo.harmonic_analysis(mf.mol, h_4d)
    raw_au = np.asarray(har["freq_au"])
    raw_cm1 = np.asarray(har["freq_wavenumber"])
    imag_cm1: List[float] = []
    real_cm1: List[float] = []
    for f_au, f_cm in zip(raw_au, raw_cm1):
        im_au = float(np.imag(f_au))
        re_au = float(np.real(f_au))
        if abs(im_au) > 1e-12:
            # PySCF encodes imaginary modes as positive imag or negative wavenumber
            imag_cm1.append(-abs(float(np.imag(f_cm) if abs(np.imag(f_cm)) > 1e-6 else float(np.real(f_cm)))))
        elif re_au < 0.0:
            imag_cm1.append(-abs(float(np.real(f_cm))))
        else:
            real_cm1.append(float(np.real(f_cm)))
    pos_au, n_filtered = qc.filter_positive_real_freqs_au(raw_au)
    n_imag = len(imag_cm1)
    n_imag_strict = len([x for x in imag_cm1 if x < -1.0])
    _ = time.time() - t0
    return h_4d, pos_au, np.array(sorted(real_cm1), dtype=float), sorted(imag_cm1), sorted(real_cm1), n_imag, n_imag_strict


def _build_targets() -> List[Dict[str, Any]]:
    ga_ck = json.loads((CKPT_DIR / "monomer_glycolaldehyde.json").read_text())
    en_ck = json.loads((CKPT_DIR / "monomer_glycolaldehyde_enolate.json").read_text())

    # Order prioritizes fast/essential valleys first and large C4 erythrulose last.
    targets: List[Dict[str, Any]] = [
        {
            "name": "HOCH2CN",
            "group": "strecker_r11_product",
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "need_tzvpd": True,
            "seed_source": "constructed_3d_gauche",
            "perturb_amp_A": 0.06,
            "rng_seed": 4101,
            "symbols": ["C", "C", "N", "O", "H", "H", "H"],
            "coords_ang": [
                [0.00, 0.00, 0.00],
                [1.47, 0.00, 0.00],
                [2.63, 0.00, 0.00],
                [-0.50, 1.33, 0.00],
                [-0.14, 1.82, 0.76],
                [-0.36, -0.52, 0.90],
                [-0.36, -0.52, -0.90],
            ],
        },
        {
            "name": "glycolaldehyde",
            "group": "formose_c2_core",
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "need_tzvpd": True,
            "seed_source": "checkpoints/monomer_glycolaldehyde.json",
            "perturb_amp_A": 0.05,
            "rng_seed": 4102,
            "symbols": ga_ck["symbols"],
            "coords_ang": ga_ck["coords_ang"],
        },
        {
            "name": "glycolaldehyde_enolate_SVPD",
            "group": "formose_c2_anion",
            "charge": -1,
            "spin": 0,
            "sigma_ideal": 1,
            "need_tzvpd": True,
            "seed_source": "checkpoints/monomer_glycolaldehyde_enolate.json",
            "perturb_amp_A": 0.05,
            "rng_seed": 4103,
            "symbols": en_ck["symbols"],
            "coords_ang": en_ck["coords_ang"],
        },
        {
            "name": "glycolaldehyde_enediol_Z",
            "canonical_alias": "glycolaldehyde_enediol",
            "group": "formose_c2_intermediate",
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "need_tzvpd": False,
            "seed_source": "twisted_out_of_plane_from_Z_saddle",
            "perturb_amp_A": 0.05,
            "rng_seed": 4114,
            "symbols": ["C", "C", "O", "O", "H", "H", "H", "H"],
            "coords_ang": [
                [-0.65846, 0.02169, -0.00135],
                [0.68277, -0.00138, 0.00277],
                [-1.41481, 1.16001, -0.00181],
                [1.38841, 1.17723, 0.01763],
                [-1.24887, -0.89642, -0.00655],
                [1.24217, -0.94050, 0.00150],
                [-0.81339, 1.92222, -0.08587],
                [1.65000, 1.48000, 0.89000],
            ],
        },
        {
            "name": "glycolaldehyde_enediol_E",
            "canonical_alias": "glycolaldehyde_enediol",
            "group": "formose_c2_intermediate",
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 2,
            "need_tzvpd": False,
            "seed_source": "constructed_3d_trans",
            "perturb_amp_A": 0.06,
            "rng_seed": 4105,
            "symbols": ["C", "C", "O", "O", "H", "H", "H", "H"],
            "coords_ang": [
                [-0.67, 0.00, 0.00],
                [0.67, 0.00, 0.00],
                [-1.38, 1.16, 0.00],
                [1.38, -1.16, 0.00],
                [-1.25, -0.92, 0.00],
                [1.25, 0.92, 0.00],
                [-2.32, 0.96, 0.05],
                [2.32, -0.96, -0.05],
            ],
        },
        {
            "name": "glycolate_SVPD",
            "group": "tar_acid_control_anion",
            "charge": -1,
            "spin": 0,
            "sigma_ideal": 1,
            "need_tzvpd": True,
            "seed_source": "constructed_3d_hbond_carboxylate",
            "perturb_amp_A": 0.06,
            "rng_seed": 4106,
            "symbols": ["C", "O", "O", "C", "O", "H", "H", "H"],
            "coords_ang": [
                [0.00, 0.00, 0.00],
                [0.45, 1.18, 0.00],
                [-1.18, -0.40, 0.00],
                [1.06, -1.12, 0.00],
                [2.35, -0.52, 0.00],
                [2.12, 0.42, 0.03],
                [0.88, -1.75, 0.89],
                [0.88, -1.75, -0.89],
            ],
        },
        {
            "name": "dihydroxyacetone",
            "group": "formose_c3_sugar",
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 2,
            "need_tzvpd": False,
            "seed_source": "constructed_3d_syn_hbond",
            "perturb_amp_A": 0.06,
            "rng_seed": 4107,
            "symbols": ["C", "O", "C", "C", "O", "O", "H", "H", "H", "H", "H", "H"],
            "coords_ang": [
                [0.00, 0.00, 0.00],
                [0.00, 1.22, 0.00],
                [-1.33, -0.74, 0.00],
                [1.33, -0.74, 0.00],
                [-2.39, 0.21, 0.05],
                [2.39, 0.21, -0.05],
                [-1.93, 1.07, 0.05],
                [1.93, 1.07, -0.05],
                [-1.38, -1.39, 0.89],
                [-1.38, -1.39, -0.89],
                [1.38, -1.39, 0.89],
                [1.38, -1.39, -0.89],
            ],
        },
        {
            "name": "glyceraldehyde",
            "group": "formose_c3_sugar",
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "need_tzvpd": False,
            "seed_source": "constructed_3d_hbond_D",
            "perturb_amp_A": 0.06,
            "rng_seed": 4108,
            "symbols": ["C", "O", "H", "C", "O", "H", "H", "C", "O", "H", "H", "H"],
            "coords_ang": [
                [0.00, 0.00, 0.00],
                [0.05, 1.21, 0.00],
                [-0.95, -0.56, 0.00],
                [1.28, -0.84, 0.00],
                [2.36, 0.07, 0.15],
                [1.26, -1.52, 0.87],
                [1.99, 0.96, 0.10],
                [1.40, -1.70, -1.27],
                [2.57, -2.51, -1.16],
                [0.50, -2.31, -1.40],
                [1.51, -1.06, -2.16],
                [2.68, -2.10, -0.28],
            ],
        },
        {
            "name": "erythrulose",
            "group": "formose_c4_retro_aldol",
            "charge": 0,
            "spin": 0,
            "sigma_ideal": 1,
            "need_tzvpd": False,
            "seed_source": "constructed_3d_hbond_D",
            "perturb_amp_A": 0.06,
            "rng_seed": 4109,
            "symbols": ["C", "O", "C", "O", "H", "H", "H", "C", "O", "H", "H", "C", "O", "H", "H", "H"],
            "coords_ang": [
                [0.00, 0.00, 0.00],
                [0.00, 1.22, 0.00],
                [-1.33, -0.74, 0.00],
                [-2.39, 0.21, 0.05],
                [-1.93, 1.07, 0.05],
                [-1.38, -1.39, 0.89],
                [-1.38, -1.39, -0.89],
                [1.33, -0.74, 0.00],
                [2.39, 0.21, -0.05],
                [1.93, 1.07, -0.05],
                [1.38, -1.39, 0.89],
                [1.48, -1.58, -1.29],
                [2.72, -2.28, -1.24],
                [0.64, -2.27, -1.38],
                [1.46, -0.92, -2.17],
                [2.88, -1.96, -0.34],
            ],
        },
    ]
    return targets


def _solve_molecule(spec: Dict[str, Any], force_rerun: bool = False) -> Dict[str, Any]:
    name = spec["name"]
    ckpt_file = INCR_DIR / f"{name}.json"
    if ckpt_file.exists() and not force_rerun:
        cached = json.loads(ckpt_file.read_text())
        if cached.get("n_imag") == 0 and cached.get("opt_converged"):
            print(f"[CACHE] {name}: verified N_imag=0, E_opt={cached['E_opt_ha']:.6f}", flush=True)
            return cached

    t_start = time.time()
    symbols = list(spec["symbols"])
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    sigma_ideal = int(spec["sigma_ideal"])
    opt_basis, sp_basis_default = qc.choose_basis_for_charge(charge)
    need_tzvpd = bool(spec.get("need_tzvpd", False) or charge < 0)

    c_seed = np.asarray(spec["coords_ang"], dtype=float)
    c_init, perturb_range = _perturb_coords(c_seed, float(spec["perturb_amp_A"]), int(spec["rng_seed"]))
    dmin = _min_pair_dist(c_init)
    if dmin < 0.80:
        raise ValueError(f"{name}: initial steric clash min_dist={dmin:.3f} A")

    bonds_init = _bond_list(symbols, c_init)
    opt_ckpt = INCR_DIR / f"{name}_opt.json"
    print(
        f"\n[RUN] {name} (n={len(symbols)}, q={charge}, opt={opt_basis}, min_d={dmin:.3f} A, perturb={perturb_range})",
        flush=True,
    )

    is_large_c4 = len(symbols) >= 14
    opt_converged = False
    opt_steps = 0
    if opt_ckpt.exists() and not force_rerun:
        oc = json.loads(opt_ckpt.read_text())
        if oc.get("opt_converged") and oc.get("max_force_eV_A", 99.0) <= OPT_FMAX_ACCEPT_EV_A:
            c_opt = np.asarray(oc["coords_ang"], dtype=float)
            opt_steps = int(oc.get("opt_steps", 0))
            max_force_ev_a = float(oc["max_force_eV_A"])
            opt_converged = True
            t_opt = float(oc.get("opt_wall_s", 0.0))
            print(f"  [OPT CACHE] {name}: loaded converged geom (maxF={max_force_ev_a:.5f} eV/A, steps={opt_steps})", flush=True)
            mf_opt = qc.build_df_solvent_mf(
                symbols, c_opt, xc=qc.DEFAULT_XC, basis=opt_basis,
                charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
                eps=EPS_298K, conv_tol=1e-9, grid_level=GRID_OPT_HESS,
                lebedev_order=LEBEDEV_ORDER, max_cycle=160, auxbasis=qc.DF_AUXBASIS,
            )
            calc_last_dm = mf_opt.make_rdm1()
            e_opt_ha = float(mf_opt.e_tot)
            dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_opt, symbols, c_opt)
            bonds_final = _bond_list(symbols, c_opt)
            bonds_match = (bonds_init == bonds_final)
    if not opt_converged:
        c_stage = c_init.copy()
        # Stage 0: fast cheap pre-opt for constructed molecules (never skips diffuse on anions)
        if str(spec.get("seed_source", "")).startswith("constructed_"):
            s0_basis = "3-21G" if charge >= 0 else opt_basis
            s0_steps = 16 if charge >= 0 else 8
            s0_fmax = 0.08 if charge >= 0 else 0.09
            s0_t0 = time.time()
            calc0 = PySCFDFPCMCalculator(
                basis=s0_basis, charge=charge, spin=spin,
                grid_level=1, lebedev_order=11, eps=EPS_298K, conv_tol=1e-6,
            )
            atoms0 = Atoms(symbols=symbols, positions=c_stage)
            atoms0.calc = calc0
            opt0 = BFGS(atoms0, logfile=None, maxstep=0.15)
            for conv0 in opt0.irun(fmax=s0_fmax, steps=s0_steps):
                if conv0 or calc0.last_max_force_eV_A <= s0_fmax:
                    break
                if is_large_c4 and (time.time() - t_start) > 120.0:
                    break
            c_stage = atoms0.get_positions().copy()
            print(
                f"  [STAGE0] {name} ({s0_basis},g1): steps={opt0.nsteps} maxF={calc0.last_max_force_eV_A:.4f} eV/A wall={time.time()-s0_t0:.1f}s",
                flush=True,
            )

        calc = PySCFDFPCMCalculator(
            basis=opt_basis,
            charge=charge,
            spin=spin,
            grid_level=GRID_OPT_HESS,
            lebedev_order=LEBEDEV_ORDER,
            eps=EPS_298K,
            conv_tol=1e-8,
        )
        atoms = Atoms(symbols=symbols, positions=c_stage)
        atoms.calc = calc
        opt = BFGS(atoms, logfile=None, maxstep=0.15)
        for converged in opt.irun(fmax=OPT_FMAX_TARGET_EV_A, steps=OPT_MAX_STEPS):
            if opt.nsteps % 4 == 0 or converged or calc.last_max_force_eV_A <= OPT_FMAX_TARGET_EV_A:
                print(
                    f"    step {opt.nsteps:2d}: maxF={calc.last_max_force_eV_A:.5f} eV/A E={calc.last_mf.e_tot:.7f} t={time.time()-t_start:.1f}s",
                    flush=True,
                )
            if converged or calc.last_max_force_eV_A <= OPT_FMAX_TARGET_EV_A:
                opt_converged = True
                break
            elapsed_opt = time.time() - t_start
            if is_large_c4 and elapsed_opt > PER_MOL_HARD_BUDGET_S:
                print(
                    f"[TIME_GUARD] {name}: large C4 opt exceeded {PER_MOL_HARD_BUDGET_S:.0f}s at step {opt.nsteps} (maxF={calc.last_max_force_eV_A:.4f})",
                    flush=True,
                )
                break
            if (not is_large_c4) and elapsed_opt > 420.0:
                print(
                    f"[TIME_GUARD] {name}: opt exceeded 420s at step {opt.nsteps} (maxF={calc.last_max_force_eV_A:.4f})",
                    flush=True,
                )
                break
        opt_steps = int(opt.nsteps)
        c_opt = atoms.get_positions().copy()
        max_force_ev_a = float(calc.last_max_force_eV_A)
        if max_force_ev_a <= OPT_FMAX_ACCEPT_EV_A:
            opt_converged = True

        # Tight 1e-9 SCF polish at converged geometry before Hessian
        mf_opt = qc.build_df_solvent_mf(
            symbols, c_opt, xc=qc.DEFAULT_XC, basis=opt_basis,
            charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
            eps=EPS_298K, conv_tol=1e-9, grid_level=GRID_OPT_HESS,
            lebedev_order=LEBEDEV_ORDER, max_cycle=160, auxbasis=qc.DF_AUXBASIS,
            dm0=calc.last_dm,
        )
        calc_last_dm = mf_opt.make_rdm1()
        t_opt = time.time() - t_start
        e_opt_ha = float(mf_opt.e_tot)
        dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_opt, symbols, c_opt)
        bonds_final = _bond_list(symbols, c_opt)
        bonds_match = (bonds_init == bonds_final)
        INCR_DIR.mkdir(parents=True, exist_ok=True)
        opt_ckpt.write_text(json.dumps({
            "name": name, "opt_converged": opt_converged, "opt_steps": opt_steps,
            "max_force_eV_A": round(max_force_ev_a, 6), "E_opt_ha": e_opt_ha,
            "opt_wall_s": round(t_opt, 2), "bonds_match": bonds_match,
            "coords_ang": [[round(float(v), 7) for v in row] for row in c_opt],
        }, indent=2) + "\n")
    print(
        f"  [OPT] {name}: conv={opt_converged} steps={opt_steps} maxF={max_force_ev_a:.5f} eV/A E_opt={e_opt_ha:.8f} wall={t_opt:.1f}s bonds_ok={bonds_match}",
        flush=True,
    )

    if not opt_converged:
        rec = {
            "name": name,
            "canonical_alias": spec.get("canonical_alias", name),
            "group": spec["group"],
            "formula_counts": _formula_counts(symbols),
            "n_atoms": len(symbols),
            "charge": charge,
            "spin": spin,
            "basis_opt": opt_basis,
            "opt_converged": False,
            "opt_steps": opt_steps,
            "max_force_eV_A": round(max_force_ev_a, 6),
            "bonds_match_template": bonds_match,
            "bonds_initial": bonds_init,
            "bonds_final": bonds_final,
            "E_opt_ha": e_opt_ha,
            "n_imag": None,
            "verified": False,
            "status_note": f"Stopped before convergence (wall={t_opt:.1f}s, maxF={max_force_ev_a:.5f} eV/A).",
            "symbols": symbols,
            "coords_ang": [[round(float(v), 7) for v in row] for row in c_opt],
            "total_wall_s": round(time.time() - t_start, 2),
        }
        INCR_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_file.write_text(json.dumps(rec, indent=2) + "\n")
        return rec

    # Analytical Hessian + vibrational check
    t_h0 = time.time()
    h_4d, freq_au_pos, freq_cm1_pos, freqs_imag_cm1, freqs_real_cm1, n_imag, n_imag_strict = _run_hessian_and_freqs(mf_opt, symbols)
    t_hess = time.time() - t_h0
    grid_used_opt = GRID_OPT_HESS
    hess_retries = 0

    # If tiny numerical imaginary mode(s) (> -80 cm^-1), tighten opt at grid_level=3 and re-Hessian once
    if n_imag > 0 and min(freqs_imag_cm1) > -80.0 and (time.time() - t_start) < 350.0:
        print(f"  [RETRY] {name}: soft imag {freqs_imag_cm1}; refining at grid_level=3", flush=True)
        hess_retries = 1
        grid_used_opt = 3
        calc3 = PySCFDFPCMCalculator(
            basis=opt_basis,
            charge=charge,
            spin=spin,
            grid_level=3,
            lebedev_order=LEBEDEV_ORDER,
            eps=EPS_298K,
            conv_tol=1e-9,
        )
        calc3.last_dm = calc_last_dm
        atoms3 = Atoms(symbols=symbols, positions=c_opt)
        atoms3.calc = calc3
        opt3 = BFGS(atoms3, logfile=None, maxstep=0.08)
        opt3.run(fmax=0.008, steps=25)
        c_opt = atoms3.get_positions().copy()
        mf_opt = calc3.last_mf
        e_opt_ha = float(mf_opt.e_tot)
        max_force_ev_a = float(calc3.last_max_force_eV_A)
        dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_opt, symbols, c_opt)
        bonds_final = _bond_list(symbols, c_opt)
        bonds_match = (bonds_init == bonds_final)
        t_h0 = time.time()
        h_4d, freq_au_pos, freq_cm1_pos, freqs_imag_cm1, freqs_real_cm1, n_imag, n_imag_strict = _run_hessian_and_freqs(mf_opt, symbols)
        t_hess += time.time() - t_h0

    print(
        f"  [HESS] {name}: n_imag={n_imag} imag={freqs_imag_cm1} min_real={freqs_real_cm1[0] if freqs_real_cm1 else None:.2f} cm^-1 wall={t_hess:.1f}s",
        flush=True,
    )

    # Single-point energies at grid_level=3, leb=17
    t_sp0 = time.time()
    e_tzvp_ha: Optional[float] = None
    dip_tzvp_mag: Optional[float] = None
    dip_tzvp_vec: Optional[List[float]] = None
    e_tzvp_eps60p9_ha: Optional[float] = None
    e_tzvpd_ha: Optional[float] = None
    dip_tzvpd_mag: Optional[float] = None
    dip_tzvpd_vec: Optional[List[float]] = None
    e_tzvpd_eps60p9_ha: Optional[float] = None

    if charge >= 0:
        mf_tzvp = qc.build_df_solvent_mf(
            symbols, c_opt, xc=qc.DEFAULT_XC, basis=qc.SP_BASIS_NEUTRAL,
            charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
            eps=EPS_298K, conv_tol=1e-9, grid_level=GRID_SP,
            lebedev_order=LEBEDEV_ORDER, max_cycle=160, auxbasis=qc.DF_AUXBASIS,
        )
        e_tzvp_ha = float(mf_tzvp.e_tot)
        dip_tzvp_mag, dip_tzvp_vec = qc.com_dipole_debye(mf_tzvp, symbols, c_opt)
        dm_tzvp = mf_tzvp.make_rdm1()

        mf_tzvp_60 = qc.build_df_solvent_mf(
            symbols, c_opt, xc=qc.DEFAULT_XC, basis=qc.SP_BASIS_NEUTRAL,
            charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
            eps=EPS_353K, conv_tol=1e-9, grid_level=GRID_SP,
            lebedev_order=LEBEDEV_ORDER, max_cycle=120, auxbasis=qc.DF_AUXBASIS, dm0=dm_tzvp,
        )
        e_tzvp_eps60p9_ha = float(mf_tzvp_60.e_tot)

    if need_tzvpd:
        mf_tzvpd = qc.build_df_solvent_mf(
            symbols, c_opt, xc=qc.DEFAULT_XC, basis=qc.SP_BASIS_ANION,
            charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
            eps=EPS_298K, conv_tol=1e-9, grid_level=GRID_SP,
            lebedev_order=LEBEDEV_ORDER, max_cycle=160, auxbasis=qc.DF_AUXBASIS,
        )
        e_tzvpd_ha = float(mf_tzvpd.e_tot)
        dip_tzvpd_mag, dip_tzvpd_vec = qc.com_dipole_debye(mf_tzvpd, symbols, c_opt)
        dm_tzvpd = mf_tzvpd.make_rdm1()

        mf_tzvpd_60 = qc.build_df_solvent_mf(
            symbols, c_opt, xc=qc.DEFAULT_XC, basis=qc.SP_BASIS_ANION,
            charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
            eps=EPS_353K, conv_tol=1e-9, grid_level=GRID_SP,
            lebedev_order=LEBEDEV_ORDER, max_cycle=120, auxbasis=qc.DF_AUXBASIS, dm0=dm_tzvpd,
        )
        e_tzvpd_eps60p9_ha = float(mf_tzvpd_60.e_tot)

    t_sp = time.time() - t_sp0

    # Native quantum_core thermo verification + full Sprint-2 compatible blocks
    mol_opt = qc.build_pyscf_mol(symbols, c_opt, basis=opt_basis, charge=charge, spin=spin)
    native_298 = qc.native_pyscf_thermo_summary(
        symbols, c_opt, e_opt_ha, h_4d, basis=opt_basis, charge=charge, spin=spin, T_K=298.15, P_atm=1.0
    )
    native_353 = qc.native_pyscf_thermo_summary(
        symbols, c_opt, e_opt_ha, h_4d, basis=opt_basis, charge=charge, spin=spin, T_K=353.15, P_atm=1.0
    )
    b_av = _avg_moment_of_inertia_kg_m2(symbols, c_opt)
    th_298_rrho = _compute_thermo_block(
        mol_opt, freq_au_pos, freq_cm1_pos, e_opt_ha, e_tzvp_ha, e_tzvpd_ha,
        e_tzvp_eps60p9_ha, e_tzvpd_eps60p9_ha, 298.15, sigma_ideal, False, b_av
    )
    th_298_qrrho = _compute_thermo_block(
        mol_opt, freq_au_pos, freq_cm1_pos, e_opt_ha, e_tzvp_ha, e_tzvpd_ha,
        e_tzvp_eps60p9_ha, e_tzvpd_eps60p9_ha, 298.15, sigma_ideal, True, b_av
    )
    th_353_rrho = _compute_thermo_block(
        mol_opt, freq_au_pos, freq_cm1_pos, e_opt_ha, e_tzvp_ha, e_tzvpd_ha,
        e_tzvp_eps60p9_ha, e_tzvpd_eps60p9_ha, 353.15, sigma_ideal, False, b_av
    )
    th_353_qrrho = _compute_thermo_block(
        mol_opt, freq_au_pos, freq_cm1_pos, e_opt_ha, e_tzvp_ha, e_tzvpd_ha,
        e_tzvp_eps60p9_ha, e_tzvpd_eps60p9_ha, 353.15, sigma_ideal, True, b_av
    )

    e_sp_primary = e_tzvpd_ha if charge < 0 else e_tzvp_ha
    e_sp_eps60_primary = e_tzvpd_eps60p9_ha if charge < 0 else e_tzvp_eps60p9_ha
    total_wall = time.time() - t_start
    rec: Dict[str, Any] = {
        "name": name,
        "canonical_alias": spec.get("canonical_alias", name),
        "group": spec["group"],
        "formula_counts": _formula_counts(symbols),
        "n_atoms": len(symbols),
        "n_electrons": int(mol_opt.nelectron),
        "charge": charge,
        "spin": spin,
        "symbols": symbols,
        "coords_ang": [[round(float(v), 7) for v in row] for row in c_opt],
        "xyz_ang": _xyz_string(
            name, charge, symbols, c_opt,
            f"E_SP={e_sp_primary:.8f} N_imag={n_imag}"
        ),
        "seed_source": spec["seed_source"],
        "initial_perturb_range_A": perturb_range,
        "opt_converged": bool(opt_converged),
        "opt_steps": opt_steps,
        "hess_retries": hess_retries,
        "max_force_eV_A": round(max_force_ev_a, 6),
        "bonds_match_template": bool(bonds_match),
        "bonds_initial": bonds_init,
        "bonds_final": bonds_final,
        "basis_opt": opt_basis,
        "basis_sp_primary": sp_basis_default,
        "method_opt_hess": f"DF-B3LYP/{opt_basis} + IEF-PCM(eps=78.4, leb={LEBEDEV_ORDER}, grid={grid_used_opt}, {qc.DF_AUXBASIS})",
        "method_sp": f"DF-B3LYP/{'def2-TZVPD' if charge < 0 else ('def2-TZVP + def2-TZVPD' if need_tzvpd else 'def2-TZVP')} + IEF-PCM(eps=78.4 & 60.9, leb={LEBEDEV_ORDER}, grid={GRID_SP}, {qc.DF_AUXBASIS})",
        "symmetry_pyscf_flag": False,
        "dipole_origin": "center_of_mass",
        "E_opt_ha": e_opt_ha,
        "E_sp_ha": e_sp_primary,
        "E_sp_eps60p9_ha": e_sp_eps60_primary,
        "E_tzvp_ha": e_tzvp_ha,
        "E_tzvp_eps60p9_ha": e_tzvp_eps60p9_ha,
        "E_tzvpd_ha": e_tzvpd_ha,
        "E_tzvpd_eps60p9_ha": e_tzvpd_eps60p9_ha,
        "dipole_opt_debye": round(dip_opt_mag, 4),
        "dipole_opt_vec_debye": dip_opt_vec,
        "dipole_tzvp_debye": round(dip_tzvp_mag, 4) if dip_tzvp_mag is not None else None,
        "dipole_tzvp_vec_debye": dip_tzvp_vec,
        "dipole_tzvpd_debye": round(dip_tzvpd_mag, 4) if dip_tzvpd_mag is not None else None,
        "dipole_tzvpd_vec_debye": dip_tzvpd_vec,
        "n_imag": int(n_imag),
        "n_imag_strict_1cm1": int(n_imag_strict),
        "n_real_modes": int(len(freqs_real_cm1)),
        "min_real_freq_cm1": round(freqs_real_cm1[0], 3) if freqs_real_cm1 else None,
        "freqs_imag_cm1": [round(x, 3) for x in freqs_imag_cm1],
        "freqs_real_min5_cm1": [round(x, 3) for x in freqs_real_cm1[:5]],
        "freqs_real_max3_cm1": [round(x, 3) for x in freqs_real_cm1[-3:]],
        "freq_au_real": [round(float(x), 8) for x in freq_au_pos],
        "sigma_pyscf": int(native_298["sym_number"]),
        "sigma_ideal": int(sigma_ideal),
        "sigma_mismatch": bool(native_298["sym_number"] != sigma_ideal),
        "native_pyscf_thermo_298K": native_298,
        "native_pyscf_thermo_353K": native_353,
        "thermo_298K_rrho": th_298_rrho,
        "thermo_298K_qrrho": th_298_qrrho,
        "thermo_353K_rrho": th_353_rrho,
        "thermo_353K_qrrho": th_353_qrrho,
        "verified": bool(opt_converged and n_imag == 0 and max_force_ev_a <= OPT_FMAX_ACCEPT_EV_A and bonds_match),
        "opt_wall_s": round(t_opt, 2),
        "hess_wall_s": round(t_hess, 2),
        "sp_wall_s": round(t_sp, 2),
        "total_wall_s": round(total_wall, 2),
    }

    INCR_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_file.write_text(json.dumps(rec, indent=2) + "\n")
    print(
        f"  [DONE] {name}: verified={rec['verified']} E_sp={e_sp_primary:.8f} dip={dip_tzvpd_mag if charge<0 else dip_tzvp_mag:.3f} D total={total_wall:.1f}s",
        flush=True,
    )
    return rec


def _evaluate_reactions(pool: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rxn_specs = [
        {
            "id": "R_2ch2o_to_ga",
            "category": "formose_c1_c1_dimer",
            "label": "2 CH2O -> glycolaldehyde",
            "stoich": {"CH2O": -2, "glycolaldehyde": 1},
            "reactants": ["CH2O", "CH2O"],
            "products": ["glycolaldehyde"],
        },
        {
            "id": "R_ga_to_enediol",
            "category": "formose_enolization",
            "label": "glycolaldehyde -> glycolaldehyde_enediol",
            "stoich": {"glycolaldehyde": -1, "glycolaldehyde_enediol": 1},
            "reactants": ["glycolaldehyde"],
            "products": ["glycolaldehyde_enediol"],
        },
        {
            "id": "R_ga_deprot_alk",
            "category": "formose_enolate_formation",
            "label": "glycolaldehyde + OH- -> glycolaldehyde_enolate + H2O",
            "stoich": {"glycolaldehyde": -1, "OH_minus_SVPD": -1, "glycolaldehyde_enolate_SVPD": 1, "H2O": 1},
            "reactants": ["glycolaldehyde", "OH_minus_SVPD"],
            "products": ["glycolaldehyde_enolate_SVPD", "H2O"],
        },
        {
            "id": "R_ch2o_hcn_to_hoch2cn",
            "category": "strecker_r11",
            "label": "CH2O + HCN -> HOCH2CN",
            "stoich": {"CH2O": -1, "HCN": -1, "HOCH2CN": 1},
            "reactants": ["CH2O", "HCN"],
            "products": ["HOCH2CN"],
        },
        {
            "id": "R_ch2o_hcoo_to_glycolate",
            "category": "tar_acid_isomer_control",
            "label": "CH2O + HCOO- -> glycolate-",
            "stoich": {"CH2O": -1, "HCOO_minus_SVPD": -1, "glycolate_SVPD": 1},
            "reactants": ["CH2O", "HCOO_minus_SVPD"],
            "products": ["glycolate_SVPD"],
        },
        {
            "id": "R_ch2o_ga_to_dha",
            "category": "formose_c3_aldol",
            "label": "CH2O + glycolaldehyde -> dihydroxyacetone",
            "stoich": {"CH2O": -1, "glycolaldehyde": -1, "dihydroxyacetone": 1},
            "reactants": ["CH2O", "glycolaldehyde"],
            "products": ["dihydroxyacetone"],
        },
        {
            "id": "R_ch2o_ga_to_glyceraldehyde",
            "category": "formose_c3_aldol",
            "label": "CH2O + glycolaldehyde -> glyceraldehyde",
            "stoich": {"CH2O": -1, "glycolaldehyde": -1, "glyceraldehyde": 1},
            "reactants": ["CH2O", "glycolaldehyde"],
            "products": ["glyceraldehyde"],
        },
        {
            "id": "R_glyceraldehyde_to_dha",
            "category": "formose_c3_isomerization",
            "label": "glyceraldehyde -> dihydroxyacetone",
            "stoich": {"glyceraldehyde": -1, "dihydroxyacetone": 1},
            "reactants": ["glyceraldehyde"],
            "products": ["dihydroxyacetone"],
        },
        {
            "id": "R_2ga_to_erythrulose",
            "category": "formose_c4_retro_aldol_pair",
            "label": "2 glycolaldehyde -> erythrulose",
            "stoich": {"glycolaldehyde": -2, "erythrulose": 1},
            "reactants": ["glycolaldehyde", "glycolaldehyde"],
            "products": ["erythrulose"],
        },
    ]

    results: List[Dict[str, Any]] = []
    for r in rxn_specs:
        stoich = r["stoich"]
        if any(sp not in pool or not pool[sp].get("verified", pool[sp].get("n_imag") == 0) for sp in stoich):
            results.append({
                "id": r["id"],
                "label": r["label"],
                "evaluated": False,
                "reason": "Missing or unverified endpoint(s).",
            })
            continue

        # Exact atom, charge, and Clebsch-Gordan spin check
        atom_bal: Counter[str] = Counter()
        q_bal = 0
        for sp, coeff in stoich.items():
            for el, cnt in pool[sp]["formula_counts"].items():
                atom_bal[el] += coeff * cnt
            q_bal += coeff * int(pool[sp]["charge"])
        atoms_ok = all(v == 0 for v in atom_bal.values())
        charge_ok = (q_bal == 0)
        spin_chk = qc.verify_reaction_spin_balance(
            [int(pool[x]["spin"]) for x in r["reactants"]],
            0,
            [int(pool[x]["spin"]) for x in r["products"]],
        )
        has_anion = any(int(pool[sp]["charge"]) < 0 for sp in stoich)
        sp_basis = "def2-TZVPD" if has_anion else "def2-TZVP"

        # Ensure all species have the balanced SP basis
        def _val(sp: str, block: str, field_tzvpd: str, field_tzvp: str) -> Optional[float]:
            tb = pool[sp][block]
            v = tb.get(field_tzvpd if has_anion else field_tzvp)
            return float(v) if v is not None else None

        def _delta_kcal(getter) -> Optional[float]:
            tot = 0.0
            for sp, coeff in stoich.items():
                v = getter(sp)
                if v is None:
                    return None
                tot += coeff * v
            return round(tot * HA_TO_KCAL, 4)

        dg_298_rrho_raw = _delta_kcal(lambda sp: _val(sp, "thermo_298K_rrho", "G_tzvpd_1M_raw_ha", "G_tzvp_1M_raw_ha"))
        dg_298_rrho_si = _delta_kcal(lambda sp: _val(sp, "thermo_298K_rrho", "G_tzvpd_1M_sigma_ideal_ha", "G_tzvp_1M_sigma_ideal_ha"))
        dg_298_qrrho_si = _delta_kcal(lambda sp: _val(sp, "thermo_298K_qrrho", "G_tzvpd_1M_sigma_ideal_ha", "G_tzvp_1M_sigma_ideal_ha"))
        dg_353_rrho_si = _delta_kcal(lambda sp: _val(sp, "thermo_353K_rrho", "G_tzvpd_1M_sigma_ideal_ha", "G_tzvp_1M_sigma_ideal_ha"))
        dg_353_qrrho_si = _delta_kcal(lambda sp: _val(sp, "thermo_353K_qrrho", "G_tzvpd_1M_sigma_ideal_ha", "G_tzvp_1M_sigma_ideal_ha"))
        dg_353_eps60_si = _delta_kcal(
            lambda sp: _val(sp, "thermo_353K_qrrho", "G_tzvpd_eps60p9_1M_sigma_ideal_ha", "G_tzvp_eps60p9_1M_sigma_ideal_ha")
        )
        de_sp = _delta_kcal(
            lambda sp: pool[sp].get("E_tzvpd_ha" if has_anion else "E_tzvp_ha")
        )

        # Ambient 55.5 M H2O and pH 7/10 shifts for deprotonation
        nu_h2o = stoich.get("H2O", 0)
        nu_oh = stoich.get("OH_minus_SVPD", 0)
        dg_box_298_pH7 = None
        dg_box_298_pH10 = None
        dg_box_353_pH7 = None
        dg_box_353_pH10 = None
        if dg_298_qrrho_si is not None:
            rt298 = R_KCAL_MOL_K * 298.15
            dg_box_298_pH7 = round(
                dg_298_qrrho_si + nu_h2o * rt298 * math.log(qc.BULK_WATER_M) + nu_oh * rt298 * math.log(qc.oh_molarity_from_ph(7.0, 298.15)),
                4,
            )
            dg_box_298_pH10 = round(
                dg_298_qrrho_si + nu_h2o * rt298 * math.log(qc.BULK_WATER_M) + nu_oh * rt298 * math.log(qc.oh_molarity_from_ph(10.0, 298.15)),
                4,
            )
        if dg_353_qrrho_si is not None:
            rt353 = R_KCAL_MOL_K * 353.15
            dg_box_353_pH7 = round(
                dg_353_qrrho_si + nu_h2o * rt353 * math.log(qc.BULK_WATER_M) + nu_oh * rt353 * math.log(qc.oh_molarity_from_ph(7.0, 353.15)),
                4,
            )
            dg_box_353_pH10 = round(
                dg_353_qrrho_si + nu_h2o * rt353 * math.log(qc.BULK_WATER_M) + nu_oh * rt353 * math.log(qc.oh_molarity_from_ph(10.0, 353.15)),
                4,
            )

        out = {
            "id": r["id"],
            "category": r["category"],
            "label": r["label"],
            "evaluated": True,
            "stoich": stoich,
            "has_anion": has_anion,
            "sp_basis_balanced": sp_basis,
            "balanced": bool(atoms_ok and charge_ok and spin_chk["spin_ok"]),
            "atoms_ok": atoms_ok,
            "charge_ok": charge_ok,
            "spin_ok": bool(spin_chk["spin_ok"]),
            "dE_sp_kcal_mol": de_sp,
            "dG_1M_rrho_raw_298K_kcal_mol": dg_298_rrho_raw,
            "dG_1M_rrho_sigma_ideal_298K_kcal_mol": dg_298_rrho_si,
            "dG_1M_qrrho_sigma_ideal_298K_kcal_mol": dg_298_qrrho_si,
            "dG_1M_rrho_sigma_ideal_353K_kcal_mol": dg_353_rrho_si,
            "dG_1M_qrrho_sigma_ideal_353K_kcal_mol": dg_353_qrrho_si,
            "dG_1M_qrrho_sigma_ideal_353K_eps60p9_kcal_mol": dg_353_eps60_si,
            "dG_box_55p5M_pH7_qrrho_298K_kcal_mol": dg_box_298_pH7,
            "dG_box_55p5M_pH10_qrrho_298K_kcal_mol": dg_box_298_pH10,
            "dG_box_55p5M_pH7_qrrho_353K_kcal_mol": dg_box_353_pH7,
            "dG_box_55p5M_pH10_qrrho_353K_kcal_mol": dg_box_353_pH10,
        }
        if r["id"] == "R_ga_deprot_alk" and dg_298_qrrho_si is not None:
            # GA + OH- -> enolate + H2O => [GA-]/[GA] = ([OH-]/[H2O]) * exp(-dG_1M/RT)
            # At pH = pKa: 10^(pKa - pKw) / 55.5 = exp(+dG_1M/RT)
            # => pKa = pKw + log10(55.5) + dG_1M/(RT ln 10)
            rtln10 = R_KCAL_MOL_K * 298.15 * math.log(10.0)
            pka_est = qc.water_pkw(298.15) + dg_298_qrrho_si / rtln10 + math.log10(qc.BULK_WATER_M)
            out["bare_continuum_pKa_est_298K"] = round(pka_est, 2)
            out["note_pka"] = "Bare-anion continuum IEF-PCM lacks explicit first-shell OH-(H2O)3 H-bonds; report as diagnostic vs NIST ~13-16."
        results.append(out)
    return results


def _write_outputs(
    valleys: Dict[str, Dict[str, Any]],
    isomer_screen: Dict[str, Dict[str, Any]],
    reactions: List[Dict[str, Any]],
    sprint2: Dict[str, Any],
    total_wall_s: float,
) -> None:
    n_verified = sum(1 for v in valleys.values() if v.get("verified"))
    s2_verified_names = sorted(k for k, v in sprint2["valleys"].items() if v.get("n_imag") == 0)
    new_verified_names = sorted(k for k, v in valleys.items() if v.get("verified"))
    combined_unique = sorted(set(s2_verified_names) | set(new_verified_names))
    n_bal_err = sum(1 for r in reactions if r.get("evaluated") and not r.get("balanced"))

    # Cross-check vs Sprint 1/2 bare-SVP enolate & GA checkpoints
    ga_old = json.loads((CKPT_DIR / "monomer_glycolaldehyde.json").read_text())
    en_old = json.loads((CKPT_DIR / "monomer_glycolaldehyde_enolate.json").read_text())
    enolate_basis_check = {}
    if "glycolaldehyde_enolate_SVPD" in valleys and valleys["glycolaldehyde_enolate_SVPD"].get("E_tzvpd_ha") is not None:
        de_en_opt_kcal = (valleys["glycolaldehyde_enolate_SVPD"]["E_opt_ha"] - en_old["energy_ha_svp"]) * HA_TO_KCAL
        de_en_sp_kcal = (valleys["glycolaldehyde_enolate_SVPD"]["E_tzvpd_ha"] - en_old["energy_ha_tzvp_sp"]) * HA_TO_KCAL
        enolate_basis_check = {
            "old_svp_E_opt_ha": en_old["energy_ha_svp"],
            "new_svpd_E_opt_ha": valleys["glycolaldehyde_enolate_SVPD"]["E_opt_ha"],
            "svpd_minus_svp_kcal_mol": round(de_en_opt_kcal, 3),
            "old_tzvp_E_sp_ha": en_old["energy_ha_tzvp_sp"],
            "new_tzvpd_E_sp_ha": valleys["glycolaldehyde_enolate_SVPD"]["E_tzvpd_ha"],
            "tzvpd_minus_tzvp_kcal_mol": round(de_en_sp_kcal, 3),
        }
    ga_check = {}
    if "glycolaldehyde" in valleys and valleys["glycolaldehyde"].get("E_tzvp_ha") is not None:
        ga_check = {
            "old_svp_grid3_E_opt_ha": ga_old["energy_ha_svp"],
            "new_svp_grid2_E_opt_ha": valleys["glycolaldehyde"]["E_opt_ha"],
            "diff_opt_kcal_mol": round((valleys["glycolaldehyde"]["E_opt_ha"] - ga_old["energy_ha_svp"]) * HA_TO_KCAL, 4),
            "old_tzvp_E_sp_ha": ga_old["energy_ha_tzvp_sp"],
            "new_tzvp_E_sp_ha": valleys["glycolaldehyde"]["E_tzvp_ha"],
            "diff_sp_kcal_mol": round((valleys["glycolaldehyde"]["E_tzvp_ha"] - ga_old["energy_ha_tzvp_sp"]) * HA_TO_KCAL, 4),
        }

    payload = {
        "schema_version": "2.1",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 4,
        "exp22_sprint": 1,
        "expert_id": "quantum_chemist",
        "method_neutral_opt_hess": f"DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb={LEBEDEV_ORDER}, grid={GRID_OPT_HESS}, {qc.DF_AUXBASIS})",
        "method_anion_opt_hess": f"DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb={LEBEDEV_ORDER}, grid={GRID_OPT_HESS}, {qc.DF_AUXBASIS})",
        "method_sp": f"DF-B3LYP/def2-TZVP (neutrals) & def2-TZVPD (ALL anions + neutral partners) + IEF-PCM(eps=78.4, leb={LEBEDEV_ORDER}, grid={GRID_SP}, {qc.DF_AUXBASIS})",
        "method_sp_eps60p9": f"Additional SP at IEF-PCM(eps={EPS_353K:.2f}) for 353.15 K liquid-water dielectric sensitivity disclosure",
        "thermo_engine": "quantum_core.native_pyscf_thermo_summary + pyscf.hessian.thermo (positive real freqs filtered) + Grimme qRRHO",
        "symmetry_flag": False,
        "dipole_origin": "center_of_mass",
        "cpu_threads": 1,
        "declared_assumptions": [
            "Matches Sprint 2 grid_level=2, lebedev_order=17 for opt/Hessian and grid_level=3, lebedev_order=17 for SPs (upgraded to grid_level=3 on opt/Hess if soft imaginary modes occur).",
            "IEF-PCM eps=78.4 used for opt/Hessian and 298.15 K SPs; physical 353.15 K water dielectric eps=60.9 disclosed via explicit extra SPs (E_sp_eps60p9_ha) where converged.",
            "Bare-anion continuum IEF-PCM lacks explicit first-shell OH-(H2O)3 H-bonds, so bare-continuum GA deprotonation dG/pKa is a diagnostic rather than exact experimental pKa.",
            "All anions (charge < 0) strictly use def2-SVPD opt/Hessian and def2-TZVPD SP via quantum_core.choose_basis_for_charge.",
            "All dipole moments are origin-independent center-of-mass dipoles via quantum_core.com_dipole_debye.",
        ],
        "n_species_targeted": 8,
        "n_species_completed": len(valleys),
        "n_species_verified_n_imag_0": n_verified,
        "sprint2_verified_valleys": s2_verified_names,
        "new_verified_valleys": new_verified_names,
        "combined_unique_verified_valleys": combined_unique,
        "n_combined_unique_verified_valleys": len(combined_unique),
        "n_reactions_evaluated": sum(1 for r in reactions if r.get("evaluated")),
        "n_balance_errors": n_bal_err,
        "enolate_diffuse_basis_cross_check": enolate_basis_check,
        "glycolaldehyde_grid_cross_check": ga_check,
        "valleys": valleys,
        "isomer_screen": isomer_screen,
        "reactions": reactions,
        "total_wall_s": round(total_wall_s, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")

    # Expert board deliverable
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for k, v in valleys.items():
        summary_rows.append({
            "name": k,
            "charge": v["charge"],
            "basis_opt": v["basis_opt"],
            "opt_converged": v.get("opt_converged"),
            "max_force_eV_A": v.get("max_force_eV_A"),
            "n_imag": v.get("n_imag"),
            "min_real_freq_cm1": v.get("min_real_freq_cm1"),
            "E_opt_ha": v.get("E_opt_ha"),
            "E_sp_ha": v.get("E_sp_ha"),
            "E_sp_eps60p9_ha": v.get("E_sp_eps60p9_ha"),
            "dipole_com_debye": v.get("dipole_tzvpd_debye") if v["charge"] < 0 else v.get("dipole_tzvp_debye"),
            "verified": v.get("verified"),
            "total_wall_s": v.get("total_wall_s"),
        })
    board_payload = {
        "schema_version": "1.0",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 4,
        "exp22_sprint": 1,
        "expert_id": "quantum_chemist",
        "rung": 4,
        "status": "PASS" if len(combined_unique) >= 10 and n_bal_err == 0 else "PARTIAL",
        "rubric_check": {
            "min_verified_valleys_n_imag_0": 10,
            "observed_combined_verified_valleys": len(combined_unique),
            "observed_new_verified_valleys": n_verified,
            "valley_max_force_eV_A_limit": 0.025,
            "n_balance_errors": n_bal_err,
            "anion_diffuse_basis_enforced": True,
            "symmetry_false_enforced": True,
        },
        "artifacts": [
            "src/rung4_exp22_s1_valleys.py",
            "results/rung4_self_copying_loop/exp22_s1_formose_valleys.json",
        ],
        "valleys_summary": summary_rows,
        "reactions": [
            {
                "id": r["id"],
                "label": r["label"],
                "evaluated": r.get("evaluated", False),
                "balanced": r.get("balanced"),
                "sp_basis_balanced": r.get("sp_basis_balanced"),
                "dG_298K_qrrho_si_kcal_mol": r.get("dG_1M_qrrho_sigma_ideal_298K_kcal_mol"),
                "dG_353K_qrrho_si_kcal_mol": r.get("dG_1M_qrrho_sigma_ideal_353K_kcal_mol"),
                "dG_353K_eps60p9_kcal_mol": r.get("dG_1M_qrrho_sigma_ideal_353K_eps60p9_kcal_mol"),
                "bare_continuum_pKa_est_298K": r.get("bare_continuum_pKa_est_298K"),
            }
            for r in reactions
        ],
        "enolate_diffuse_basis_cross_check": enolate_basis_check,
        "glycolaldehyde_grid_cross_check": ga_check,
        "declared_assumptions": payload["declared_assumptions"],
        "total_wall_s": round(total_wall_s, 2),
    }
    BOARD_JSON.write_text(json.dumps(board_payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default="", help="Comma-separated target names to compute (others loaded from cache).")
    parser.add_argument("--force", action="store_true", help="Force rerun of selected targets.")
    args = parser.parse_args()
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    t0 = time.time()
    INCR_DIR.mkdir(parents=True, exist_ok=True)
    sprint2 = json.loads(SPRINT2_PATH.read_text())
    targets = _build_targets()

    isomer_screen: Dict[str, Dict[str, Any]] = {}
    valleys: Dict[str, Dict[str, Any]] = {}

    def _register(spec_item: Dict[str, Any], rec_item: Dict[str, Any]) -> None:
        if spec_item["name"].startswith("glycolaldehyde_enediol_"):
            isomer_screen[spec_item["name"]] = rec_item
            cands = [v for v in isomer_screen.values() if v.get("verified")]
            if cands:
                valleys["glycolaldehyde_enediol"] = min(
                    cands,
                    key=lambda x: x["thermo_298K_qrrho"]["G_tzvp_1M_sigma_ideal_ha"],
                )
            else:
                valleys["glycolaldehyde_enediol"] = rec_item
        else:
            valleys[spec_item["name"]] = rec_item

    # Pre-load any already-completed checkpoints
    for spec in targets:
        ckpt_file = INCR_DIR / f"{spec['name']}.json"
        if ckpt_file.exists() and (not args.force or spec["name"] not in only_set):
            cached = json.loads(ckpt_file.read_text())
            if cached.get("name") == spec["name"]:
                _register(spec, cached)

    for spec in targets:
        if only_set and spec["name"] not in only_set:
            continue
        if time.time() - t0 > TOTAL_WALL_CAP_S:
            print(f"[GLOBAL_TIME_CAP] Stopping before {spec['name']} (elapsed={time.time()-t0:.1f}s)", flush=True)
            break
        rec = _solve_molecule(spec, force_rerun=args.force)
        _register(spec, rec)

        pool: Dict[str, Dict[str, Any]] = {}
        for k, v in sprint2["valleys"].items():
            vv = dict(v)
            vv["verified"] = (v.get("n_imag") == 0)
            pool[k] = vv
        for k, v in valleys.items():
            pool[k] = v
        reactions = _evaluate_reactions(pool)
        cum_wall = sum(float(v.get("total_wall_s", 0.0)) for v in valleys.values()) + sum(
            float(v.get("total_wall_s", 0.0))
            for k, v in isomer_screen.items()
            if v is not valleys.get("glycolaldehyde_enediol")
        )
        _write_outputs(valleys, isomer_screen, reactions, sprint2, cum_wall)

    # Ensure outputs are written even if everything was cached
    pool = {}
    for k, v in sprint2["valleys"].items():
        vv = dict(v)
        vv["verified"] = (v.get("n_imag") == 0)
        pool[k] = vv
    for k, v in valleys.items():
        pool[k] = v
    reactions = _evaluate_reactions(pool)
    cum_wall = sum(float(v.get("total_wall_s", 0.0)) for v in valleys.values()) + sum(
        float(v.get("total_wall_s", 0.0))
        for k, v in isomer_screen.items()
        if v is not valleys.get("glycolaldehyde_enediol")
    )
    _write_outputs(valleys, isomer_screen, reactions, sprint2, cum_wall)
    print(f"\n[COMPLETE] Session wall: {time.time() - t0:.1f}s | Cumulative: {cum_wall:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
