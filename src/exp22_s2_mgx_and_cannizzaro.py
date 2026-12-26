#!/usr/bin/env python3
"""Mission Spine II — Rung 4 Sprint 2 (`exp22_rung4_self_copying_loop_marathon`).

[SME-3D] Prebiotic Tar Chemist:
  1. `MGX` (methylglyoxal, CH3-CO-CHO, 9 atoms, q=0, spin=0) — competing formose tar valley.
     - 2-stage relax: RHF/3-21G IEF-PCM(eps=78.4, leb=11) -> DF-B3LYP/def2-SVP
       IEF-PCM(eps=78.4, grid=2, leb=17, fmax=0.008 eV/A) from perturbed >=0.15 A start.
     - Exact analytical Hessian (`N_imag == 0`).
     - Dual DF-B3LYP/def2-TZVP SPs (`eps=78.4` and `eps=60.9`, grid=3, leb=17).
  2. `TS_R09_cannizzaro_OH` (`CH2(OH)O- + CH2O -> HCOOH + CH3O-`, 10 atoms, q=-1, spin=0)
     — #1 formose-killing anionic Cannizzaro hydride-transfer transition state.
     - STRICT diffuse anion basis policy: `RHF/3-21++G` seed -> `DF-B3LYP/def2-SVPD`
       IEF-PCM(eps=78.4, grid=2, leb=17) Baker P-RFO (`maxF <= 0.015 eV/A`) + exact
       `def2-SVPD` Hessian (`N_imag == 1`, `nu* < -50 cm^-1`, hydride shuttle check).
     - Basis-balanced `def2-TZVPD` SPs (`eps=78.4` and `eps=60.9`, grid=3, leb=17) vs
       separated `CH2(OH)O_minus_SVPD + CH2O` and `HCOOH + CH3O_minus_SVPD`.
     - Zero non-diffuse anion energies anywhere.

Run single-core:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYSCF_MAX_MEMORY=3500 \
    python src/exp22_s2_mgx_and_cannizzaro.py --phase all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS
from pyscf import dft, gto, scf
from pyscf.hessian import thermo as pyscf_thermo

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
import quantum_core as qc  # noqa: E402

# Physical & conversion constants (exact SI / NIST values aligned with sprint4_formose_valleys*.json)
HA_TO_KCAL = 627.5094740631
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
HA_BOHR_TO_EV_A = 51.42206747632595
R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.08205736608096
H_SI = 6.62607015e-34
C_CMS = 2.99792458e10
KB_SI = 1.380649e-23
NA_SI = 6.02214076e23
J_PER_HA = 4.3597447222071e-18
CAL_TO_J = 4.184
QRRHO_OMEGA0_CM1 = 100.0
QRRHO_BAV = 1.0e-44

OUT_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = OUT_DIR / "checkpoints"
BOARD_DIR = OUT_DIR / "expert_board"
MAIN_OUT = OUT_DIR / "exp22_s2_mgx_and_cannizzaro.json"
BOARD_OUT = BOARD_DIR / "exp22_s2_cannizzaro_mgx.json"
REF_VALLEYS_A = OUT_DIR / "sprint4_formose_valleys.json"
REF_VALLEYS_B = OUT_DIR / "sprint4_formose_valleys_b.json"

COVALENT_CUTOFFS = {
    ("C", "C"): 1.85,
    ("C", "O"): 1.75,
    ("C", "H"): 1.30,
    ("O", "H"): 1.25,
    ("O", "O"): 1.65,
    ("H", "H"): 0.95,
}


LOG_PATH = CKPT_DIR / "exp22_s2_mgx_and_cannizzaro.log"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    line = f"[{ts}Z] {msg}"
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")
    except OSError:
        pass
    try:
        print(line, flush=True)
    except (BrokenPipeError, OSError):
        pass


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def std_1atm_to_1m_kcal(T_K: float) -> float:
    return R_KCAL_MOL_K * T_K * math.log(R_L_ATM_MOL_K * T_K)


def format_xyz(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    lines = [str(len(symbols)), comment]
    for s, xyz in zip(symbols, coords_ang):
        lines.append(f"{s:<2s}  {xyz[0]:12.7f}  {xyz[1]:12.7f}  {xyz[2]:12.7f}")
    return "\n".join(lines)


def formula_counts(symbols: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    return dict(sorted(counts.items()))


def bonded_pairs(symbols: Sequence[str], coords_ang: np.ndarray) -> List[str]:
    pairs: List[str] = []
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            key = tuple(sorted((symbols[i], symbols[j])))
            cut = COVALENT_CUTOFFS.get(key, 1.8)
            d = float(np.linalg.norm(coords_ang[i] - coords_ang[j]))
            if d <= cut:
                pairs.append(f"{key[0]}-{key[1]}")
    return sorted(pairs)


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 /= np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.degrees(np.arctan2(y, x)))


def angle_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1 = p0 - p1
    v2 = p2 - p1
    cos_t = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_t)))


def s_vib_ho_j(w_cm1: float, T_K: float) -> float:
    x = H_SI * C_CMS * w_cm1 / (KB_SI * T_K)
    if x > 700.0:
        return 0.0
    return KB_SI * NA_SI * (x / (math.exp(x) - 1.0) - math.log(1.0 - math.exp(-x)))


def s_vib_rr_j(w_cm1: float, T_K: float) -> float:
    nu = C_CMS * w_cm1
    mu = H_SI / (8.0 * math.pi**2 * nu)
    mu_p = mu * QRRHO_BAV / (mu + QRRHO_BAV)
    return KB_SI * NA_SI * (0.5 + math.log(math.sqrt(8.0 * math.pi**3 * mu_p * KB_SI * T_K / H_SI**2)))


def compute_thermo_block(
    mol: gto.Mole,
    energy_opt_ha: float,
    freq_au_pos: np.ndarray,
    freq_cm1_pos: np.ndarray,
    sigma_ideal: int,
    T_K: float,
    qrrho: bool = False,
    e_tzvp_ha: Optional[float] = None,
    e_tzvpd_ha: Optional[float] = None,
    e_tzvp_eps60p9_ha: Optional[float] = None,
    e_tzvpd_eps60p9_ha: Optional[float] = None,
) -> Dict[str, Any]:
    class _MockMF:
        def __init__(self, m: gto.Mole, e: float) -> None:
            self.mol = m
            self.e_tot = float(e)
            self.spin = m.spin

    th = pyscf_thermo.thermo(_MockMF(mol, energy_opt_ha), freq_au_pos, float(T_K), 101325.0)
    sigma_pyscf = int(th["sym_number"][0]) if "sym_number" in th else 1
    zpe_ha = float(th["ZPE"][0])
    h_1atm_ha = float(th["H_tot"][0])
    g_1atm_raw_ha = float(th["G_tot"][0])
    s_tot_raw_ha_k = float(th["S_tot"][0])
    s_rot_raw_ha_k = float(th["S_rot"][0]) if "S_rot" in th else 0.0
    s_tot_cal = s_tot_raw_ha_k * HA_TO_KCAL * 1000.0
    s_rot_cal = s_rot_raw_ha_k * HA_TO_KCAL * 1000.0

    g_corr_1atm_ha = g_1atm_raw_ha - float(energy_opt_ha)
    if qrrho:
        ds_j = 0.0
        for w in freq_cm1_pos:
            if w > 0.0:
                wt = 1.0 / (1.0 + (QRRHO_OMEGA0_CM1 / float(w)) ** 4)
                ds_j += (wt * s_vib_ho_j(float(w), T_K) + (1.0 - wt) * s_vib_rr_j(float(w), T_K)) - s_vib_ho_j(float(w), T_K)
        dg_qrrho_ha = -T_K * (ds_j / NA_SI) / J_PER_HA
        g_corr_1atm_ha += dg_qrrho_ha
        g_1atm_raw_ha += dg_qrrho_ha
        s_tot_cal += ds_j / CAL_TO_J

    std_kcal = std_1atm_to_1m_kcal(T_K)
    sigma_corr_kcal = R_KCAL_MOL_K * T_K * math.log(float(sigma_ideal) / float(sigma_pyscf))
    shift_1m_ha = std_kcal / HA_TO_KCAL
    shift_sig_ha = sigma_corr_kcal / HA_TO_KCAL

    g_1m_raw_ha = float(energy_opt_ha) + g_corr_1atm_ha + shift_1m_ha
    g_1m_sig_ha = g_1m_raw_ha + shift_sig_ha

    def _sp_g(e_sp: Optional[float]) -> Optional[float]:
        if e_sp is None:
            return None
        return float(e_sp) + g_corr_1atm_ha + shift_1m_ha + shift_sig_ha

    return {
        "T_K": float(T_K),
        "P_atm": 1.0,
        "qrrho": bool(qrrho),
        "sigma_pyscf": sigma_pyscf,
        "sigma_ideal": int(sigma_ideal),
        "sigma_mismatch": bool(sigma_pyscf != int(sigma_ideal)),
        "sigma_corr_to_ideal_kcal_mol": round(sigma_corr_kcal, 6),
        "n_pos_modes": int(len(freq_au_pos)),
        "ZPE_kcal_mol": round(zpe_ha * HA_TO_KCAL, 6),
        "ZPE_ha": zpe_ha,
        "S_tot_cal_mol_K": round(s_tot_cal, 4),
        "S_rot_cal_mol_K": round(s_rot_cal, 4),
        "G_corr_1atm_raw_ha": g_corr_1atm_ha,
        "G_corr_1atm_raw_kcal_mol": round(g_corr_1atm_ha * HA_TO_KCAL, 6),
        "std_1atm_to_1M_kcal_mol": round(std_kcal, 6),
        "H_1atm_raw_ha": h_1atm_ha,
        "G_1atm_raw_ha": g_1atm_raw_ha,
        "G_1M_raw_ha": g_1m_raw_ha,
        "G_1M_sigma_ideal_ha": g_1m_sig_ha,
        "G_tzvp_1M_sigma_ideal_ha": _sp_g(e_tzvp_ha),
        "G_tzvpd_1M_sigma_ideal_ha": _sp_g(e_tzvpd_ha),
        "G_tzvp_eps60p9_1M_sigma_ideal_ha": _sp_g(e_tzvp_eps60p9_ha),
        "G_tzvpd_eps60p9_1M_sigma_ideal_ha": _sp_g(e_tzvpd_eps60p9_ha),
    }


def harmonic_analysis_sorted(
    mol: gto.Mole, hess_4d: np.ndarray, imag_thresh_cm1: float = -0.5
) -> Dict[str, Any]:
    har = pyscf_thermo.harmonic_analysis(mol, hess_4d)
    freq_au_raw = np.asarray(har["freq_au"])
    freq_cm1_raw = np.asarray(har["freq_wavenumber"])
    norm_modes = np.asarray(har["norm_mode"])  # shape (n_modes, n_atoms, 3)

    imag_items: List[Tuple[float, int, float]] = []
    real_items: List[Tuple[float, float]] = []
    for idx, (fa, fc) in enumerate(zip(freq_au_raw, freq_cm1_raw)):
        if abs(float(np.imag(fc))) > 1e-6 or float(np.real(fc)) < 0.0:
            mag = abs(float(np.imag(fc))) if abs(float(np.imag(fc))) > 1e-6 else abs(float(np.real(fc)))
            signed_cm1 = -mag
            imag_items.append((signed_cm1, idx, float(np.real(fa)) if abs(np.imag(fa)) < 1e-9 else -abs(np.imag(fa))))
        else:
            real_items.append((float(np.real(fc)), float(np.real(fa))))

    imag_items.sort(key=lambda x: x[0])
    real_items.sort(key=lambda x: x[0])

    # Strictly significant imaginary modes (nu < imag_thresh_cm1)
    sig_imag = [x for x in imag_items if x[0] < imag_thresh_cm1]
    all_neg = [x for x in imag_items if x[0] < 0.0]

    imag_mode_cart = None
    imag_mode_idx = None
    if sig_imag:
        imag_mode_idx = sig_imag[0][1]
        vec = np.real(norm_modes[imag_mode_idx]).astype(float)
        nrm = float(np.linalg.norm(vec))
        if nrm > 0:
            vec = vec / nrm
        imag_mode_cart = vec

    return {
        "n_imag": len(sig_imag),
        "n_imag_all_neg": len(all_neg),
        "n_real_modes": len(real_items),
        "freqs_imag_cm1": [round(x[0], 3) for x in sig_imag],
        "freqs_all_neg_cm1": [round(x[0], 3) for x in all_neg],
        "freqs_real_cm1": [round(x[0], 3) for x in real_items],
        "freq_au_real": [round(x[1], 8) for x in real_items],
        "freq_au_pos_arr": np.array([x[1] for x in real_items if x[1] > 0.0], dtype=float),
        "freq_cm1_pos_arr": np.array([x[0] for x in real_items if x[1] > 0.0], dtype=float),
        "imag_mode_cart": imag_mode_cart,
        "imag_mode_idx": imag_mode_idx,
    }


def build_rhf_pcm_mf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int = 0,
    spin: int = 0,
    eps: float = 78.4,
    lebedev_order: int = 11,
    conv_tol: float = 1e-8,
    dm0: Optional[np.ndarray] = None,
    use_df: bool = False,
) -> Any:
    if int(charge) < 0 and ("+" not in basis and "D" not in basis and "aug" not in basis.lower()):
        raise ValueError(f"REFUSED non-diffuse basis {basis!r} for anion charge={charge}!")
    mol = qc.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)
    mf = scf.RHF(mol) if int(spin) == 0 else scf.UHF(mol)
    if use_df:
        mf = mf.density_fit(auxbasis=qc.DF_AUXBASIS)
    mf = mf.PCM()
    mf.with_solvent.method = "IEF-PCM"
    mf.with_solvent.eps = float(eps)
    mf.with_solvent.lebedev_order = int(lebedev_order)
    mf.with_solvent.verbose = 0
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = 160
    mf.verbose = 0
    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()
    if not mf.converged:
        mf.level_shift = 0.25
        mf.damp = 0.30
        mf.max_cycle = 240
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    return mf


class PySCFPCMCalculator(Calculator):
    """ASE Calculator wrapper with dm0 reuse for fast geometry relaxation."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        method: str,
        basis: str,
        charge: int = 0,
        spin: int = 0,
        eps: float = 78.4,
        grid_level: int = 2,
        lebedev_order: int = 17,
        conv_tol: float = 1e-8,
        use_df: bool = True,
    ) -> None:
        super().__init__()
        self.method = method
        self.basis = basis
        self.charge = int(charge)
        self.spin = int(spin)
        self.eps = float(eps)
        self.grid_level = int(grid_level)
        self.lebedev_order = int(lebedev_order)
        self.conv_tol = float(conv_tol)
        self.use_df = bool(use_df)
        self.dm0: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.eval_count = 0

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        symbols = atoms.get_chemical_symbols()
        coords = atoms.get_positions()
        if self.method.upper() == "RHF":
            mf = build_rhf_pcm_mf(
                symbols, coords, basis=self.basis, charge=self.charge, spin=self.spin,
                eps=self.eps, lebedev_order=self.lebedev_order, conv_tol=self.conv_tol,
                dm0=self.dm0, use_df=self.use_df,
            )
        else:
            mf = qc.build_df_solvent_mf(
                symbols, coords, xc=self.method, basis=self.basis, charge=self.charge, spin=self.spin,
                solvent_model="IEF-PCM", eps=self.eps, conv_tol=self.conv_tol,
                grid_level=self.grid_level, lebedev_order=self.lebedev_order,
                dm0=self.dm0,
            )
        if not mf.converged:
            # Retry cold without dm0
            if self.method.upper() == "RHF":
                mf = build_rhf_pcm_mf(
                    symbols, coords, basis=self.basis, charge=self.charge, spin=self.spin,
                    eps=self.eps, lebedev_order=self.lebedev_order, conv_tol=self.conv_tol,
                    dm0=None, use_df=self.use_df,
                )
            else:
                mf = qc.build_df_solvent_mf(
                    symbols, coords, xc=self.method, basis=self.basis, charge=self.charge, spin=self.spin,
                    solvent_model="IEF-PCM", eps=self.eps, conv_tol=self.conv_tol,
                    grid_level=self.grid_level, lebedev_order=self.lebedev_order,
                    dm0=None,
                )
        if not mf.converged:
            raise RuntimeError(f"SCF failed to converge ({self.method}/{self.basis})")
        self.dm0 = mf.make_rdm1()
        self.last_mf = mf
        self.eval_count += 1
        grad_ha_bohr = mf.nuc_grad_method().kernel()
        ha_to_ev = 27.211386245988
        self.results["energy"] = float(mf.e_tot) * ha_to_ev
        self.results["forces"] = -np.asarray(grad_ha_bohr, dtype=float) * HA_BOHR_TO_EV_A


# ---------------------------------------------------------------------------
# Baker P-RFO transition state optimizer with TR projection & Bofill update
# ---------------------------------------------------------------------------
def build_tr_basis(coords_bohr: np.ndarray) -> np.ndarray:
    """Return orthonormal `(3N, 6)` basis of Cartesian translations and infinitesimal rotations."""
    n = coords_bohr.shape[0]
    com = np.mean(coords_bohr, axis=0)
    r = coords_bohr - com
    vecs = []
    # 3 translations
    for a in range(3):
        v = np.zeros((n, 3))
        v[:, a] = 1.0
        vecs.append(v.reshape(-1))
    # 3 rotations
    for axis in np.eye(3):
        v = np.cross(r, axis[None, :])
        vecs.append(v.reshape(-1))
    Q, _ = np.linalg.qr(np.column_stack(vecs))
    # Keep columns with significant norm (non-linear -> 6)
    keep = []
    for v in vecs:
        u = v.copy()
        for q in keep:
            u -= np.dot(u, q) * q
        nrm = float(np.linalg.norm(u))
        if nrm > 1e-8:
            keep.append(u / nrm)
    return np.column_stack(keep)


def bofill_update(H: np.ndarray, dx: np.ndarray, dg: np.ndarray) -> np.ndarray:
    """Bofill (1994) TS Hessian update blending Murtagh-Sargent and Powell symmetric updates."""
    dx = dx.reshape(-1)
    dg = dg.reshape(-1)
    dx2 = float(np.dot(dx, dx))
    if dx2 < 1e-12:
        return H
    y = dg - H @ dx
    y2 = float(np.dot(y, y))
    ydx = float(np.dot(y, dx))
    dH_p = (np.outer(y, dx) + np.outer(dx, y)) / dx2 - (ydx / (dx2 * dx2)) * np.outer(dx, dx)
    if y2 > 1e-16 and abs(ydx) > 1e-10:
        phi = (ydx * ydx) / (y2 * dx2)
        phi = max(0.0, min(1.0, phi))
        dH_ms = np.outer(y, y) / ydx
        dH = phi * dH_ms + (1.0 - phi) * dH_p
    else:
        dH = dH_p
    H_new = H + dH
    return 0.5 * (H_new + H_new.T)


def baker_prfo_step(
    coords_bohr: np.ndarray,
    grad_bohr: np.ndarray,
    hess_bohr: np.ndarray,
    prev_follow_vec: Optional[np.ndarray] = None,
    trust_radius_bohr: float = 0.25,
    max_atom_step_bohr: float = 0.28,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute one Baker P-RFO step in the (3N-6) TR-projected internal subspace."""
    n = coords_bohr.shape[0]
    dim = 3 * n
    Q_tr = build_tr_basis(coords_bohr)
    P = np.eye(dim) - Q_tr @ Q_tr.T

    # Orthonormal basis for internal subspace via SVD/eig of P
    evals_p, evecs_p = np.linalg.eigh(P)
    U_int = evecs_p[:, evals_p > 0.5]  # shape (3N, 3N-6)

    H_int = U_int.T @ hess_bohr @ U_int
    H_int = 0.5 * (H_int + H_int.T)
    g_int = U_int.T @ grad_bohr.reshape(-1)

    evals, evecs = np.linalg.eigh(H_int)  # ascending
    F = evecs.T @ g_int

    n_neg = int(np.sum(evals < -1e-4))
    # Mode selection
    if prev_follow_vec is not None:
        cart_modes = U_int @ evecs  # (3N, m)
        overlaps = np.abs(cart_modes.T @ prev_follow_vec.reshape(-1))
        follow_idx = int(np.argmax(overlaps))
        best_ov = float(overlaps[follow_idx])
        if best_ov < 0.35:
            follow_idx = 0
    else:
        follow_idx = 0
        best_ov = 1.0

    # 1) Maximize along follow_idx (2x2 RFO)
    b_k = float(evals[follow_idx])
    f_k = float(F[follow_idx])
    M_max = np.array([[b_k, f_k], [f_k, 0.0]], dtype=float)
    w_max = np.linalg.eigvalsh(M_max)
    lam_p = float(w_max[-1])  # largest root >= 0
    denom_p = b_k - lam_p
    if abs(denom_p) < 1e-10:
        dx_k = -np.sign(f_k) * min(0.05, trust_radius_bohr) if f_k != 0 else 0.0
    else:
        dx_k = -f_k / denom_p

    mode_cap = max(0.10, min(0.20, trust_radius_bohr))
    dx_k = float(np.clip(dx_k, -mode_cap, mode_cap))

    # 2) Minimize along remaining modes
    other_idx = [i for i in range(len(evals)) if i != follow_idx]
    b_o = evals[other_idx]
    f_o = F[other_idx]
    m_o = len(other_idx)
    M_min = np.zeros((m_o + 1, m_o + 1), dtype=float)
    M_min[:m_o, :m_o] = np.diag(b_o)
    M_min[:m_o, m_o] = f_o
    M_min[m_o, :m_o] = f_o
    w_min = np.linalg.eigvalsh(M_min)
    lam_n = float(w_min[0])  # smallest root <= 0
    dx_mode = np.zeros(len(evals), dtype=float)
    dx_mode[follow_idx] = dx_k
    for j_loc, j in enumerate(other_idx):
        denom = float(b_o[j_loc]) - lam_n
        if abs(denom) < 1e-10:
            dx_mode[j] = 0.0
        else:
            dx_mode[j] = float(np.clip(-float(f_o[j_loc]) / denom, -mode_cap, mode_cap))

    dx_int = evecs @ dx_mode
    dx_cart = U_int @ dx_int

    # Trust radius and per-atom displacement caps
    step_norm = float(np.linalg.norm(dx_cart))
    atom_norms = np.linalg.norm(dx_cart.reshape(n, 3), axis=1)
    max_atom = float(np.max(atom_norms))
    scale = 1.0
    if step_norm > trust_radius_bohr:
        scale = min(scale, trust_radius_bohr / step_norm)
    if max_atom * scale > max_atom_step_bohr:
        scale = min(scale, max_atom_step_bohr / max_atom)
    dx_cart = dx_cart * scale

    dx_int_scaled = U_int.T @ dx_cart
    de_pred_ha = float(np.dot(g_int, dx_int_scaled) + 0.5 * np.dot(dx_int_scaled, H_int @ dx_int_scaled))

    follow_vec = U_int @ evecs[:, follow_idx]
    follow_vec = follow_vec / float(np.linalg.norm(follow_vec))
    info = {
        "n_neg_evals_hess": n_neg,
        "follow_idx": follow_idx,
        "follow_eval_ha_bohr2": round(b_k, 6),
        "lowest3_evals": [round(float(x), 6) for x in evals[:3]],
        "follow_overlap": round(best_ov, 4),
        "raw_step_norm_bohr": round(step_norm, 5),
        "scale": round(scale, 4),
        "max_atom_step_A": round(float(np.max(np.linalg.norm(dx_cart.reshape(n, 3), axis=1))) * BOHR_TO_ANG, 5),
        "dE_pred_ha": de_pred_ha,
    }
    return dx_cart.reshape(n, 3), follow_vec, info


def run_baker_prfo(
    label: str,
    symbols: Sequence[str],
    coords_init_ang: np.ndarray,
    eval_fn: Any,
    hess_fn: Any,
    hess_init_2d: Optional[np.ndarray] = None,
    max_steps: int = 24,
    fmax_ev_a: float = 0.015,
    trust_init: float = 0.22,
    ckpt_path: Optional[Path] = None,
    follow_vec_init: Optional[np.ndarray] = None,
    refresh_hess_every: int = 0,
    wall_budget_s: float = 420.0,
) -> Dict[str, Any]:
    """Run Baker P-RFO transition state optimization in Bohr units."""
    t_start = time.time()
    coords_bohr = np.asarray(coords_init_ang, dtype=float) * ANG_TO_BOHR
    dm0 = None
    history: List[Dict[str, Any]] = []

    e_ha, grad_2d, dm0, scf_s = eval_fn(coords_bohr * BOHR_TO_ANG, dm0)
    grad_vec = grad_2d.reshape(-1)
    maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
    maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A

    if hess_init_2d is not None:
        H = 0.5 * (hess_init_2d + hess_init_2d.T)
        hess_source = "provided_init"
    else:
        log(f"[{label}] Computing initial exact Hessian...")
        H, hess_s = hess_fn(coords_bohr * BOHR_TO_ANG, dm0)
        hess_source = f"exact_step0_{hess_s:.1f}s"

    follow_vec = follow_vec_init
    trust = float(trust_init)
    converged = (maxf <= fmax_ev_a)
    prev_coords_bohr = None
    prev_grad_vec = None
    prev_e_ha = None

    log(f"[{label}] P-RFO start: E={e_ha:.7f} Ha, maxF={maxf:.5f} eV/A (comp={maxf_comp:.5f}), eval={scf_s:.1f}s, H={hess_source}")

    for step in range(max_steps):
        if converged:
            break
        if time.time() - t_start > wall_budget_s:
            log(f"[{label}] Wall budget {wall_budget_s:.0f}s reached at step {step}; stopping cleanly.")
            break

        if step > 0 and refresh_hess_every > 0 and (step % refresh_hess_every == 0):
            log(f"[{label}] Step {step}: refreshing exact Hessian...")
            H, hs = hess_fn(coords_bohr * BOHR_TO_ANG, dm0)
            log(f"[{label}] Exact Hessian refresh done in {hs:.1f}s")

        dx_3d, follow_vec, sinfo = baker_prfo_step(
            coords_bohr, grad_vec, H,
            prev_follow_vec=follow_vec,
            trust_radius_bohr=trust,
            max_atom_step_bohr=min(0.28, trust * 1.15),
        )
        prev_coords_bohr = coords_bohr.copy()
        prev_grad_vec = grad_vec.copy()
        prev_e_ha = e_ha

        coords_bohr = coords_bohr + dx_3d
        e_ha, grad_2d, dm0, eval_s = eval_fn(coords_bohr * BOHR_TO_ANG, dm0)
        grad_vec = grad_2d.reshape(-1)
        maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
        maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A
        rmsf = float(np.sqrt(np.mean(grad_vec**2))) * HA_BOHR_TO_EV_A

        # Update Bofill Hessian
        dx_vec = (coords_bohr - prev_coords_bohr).reshape(-1)
        dg_vec = grad_vec - prev_grad_vec
        H = bofill_update(H, dx_vec, dg_vec)

        # Gentle trust-radius adaptation from quadratic energy agreement
        de_act = e_ha - prev_e_ha
        de_pred = sinfo["dE_pred_ha"]
        ratio = (de_act / de_pred) if abs(de_pred) > 1e-6 else 1.0
        if (0.5 <= ratio <= 1.8) and (sinfo["scale"] < 1.0):
            trust = min(0.30, trust * 1.25)
        elif (ratio < 0.0 or ratio > 3.0) and maxf > 0.03:
            trust = max(0.06, trust * 0.65)

        rec = {
            "step": step + 1,
            "E_ha": round(e_ha, 8),
            "dE_ha": round(de_act, 8),
            "maxF_eV_A": round(maxf, 6),
            "maxF_comp_eV_A": round(maxf_comp, 6),
            "rmsF_eV_A": round(rmsf, 6),
            "trust_bohr": round(trust, 4),
            "ratio_act_pred": round(ratio, 3),
            "eval_s": round(eval_s, 2),
            "d_C1_Ht_A": round(float(np.linalg.norm((coords_bohr[0] - coords_bohr[5]) * BOHR_TO_ANG)), 4) if len(symbols) == 10 else None,
            "d_C2_Ht_A": round(float(np.linalg.norm((coords_bohr[6] - coords_bohr[5]) * BOHR_TO_ANG)), 4) if len(symbols) == 10 else None,
            "d_C1_O1_A": round(float(np.linalg.norm((coords_bohr[0] - coords_bohr[1]) * BOHR_TO_ANG)), 4) if len(symbols) == 10 else None,
            "d_C2_O3_A": round(float(np.linalg.norm((coords_bohr[6] - coords_bohr[7]) * BOHR_TO_ANG)), 4) if len(symbols) == 10 else None,
            "d_O2_H2_A": round(float(np.linalg.norm((coords_bohr[2] - coords_bohr[4]) * BOHR_TO_ANG)), 4) if len(symbols) == 10 else None,
            **sinfo,
        }
        history.append(rec)
        log(
            f"[{label}] step {step+1:02d}: E={e_ha:.7f} maxF={maxf:.5f} eV/A (comp={maxf_comp:.5f}) "
            f"nNeg={sinfo['n_neg_evals_hess']} eval={sinfo['follow_eval_ha_bohr2']:+.4f} "
            f"dCH=({rec['d_C1_Ht_A']},{rec['d_C2_Ht_A']}) trust={trust:.3f} {eval_s:.1f}s"
        )
        if ckpt_path is not None:
            save_json(ckpt_path, {
                "label": label,
                "symbols": list(symbols),
                "coords_ang": (coords_bohr * BOHR_TO_ANG).tolist(),
                "E_ha": e_ha,
                "maxF_eV_A": maxf,
                "maxF_comp_eV_A": maxf_comp,
                "converged": bool(maxf <= fmax_ev_a),
                "history": history,
            })
        if maxf <= fmax_ev_a:
            converged = True
            break

    return {
        "converged": converged,
        "steps": len(history),
        "coords_ang": coords_bohr * BOHR_TO_ANG,
        "E_ha": float(e_ha),
        "maxF_eV_A": float(maxf),
        "maxF_comp_eV_A": float(maxf_comp),
        "history": history,
        "H_final_2d": H,
        "dm0": dm0,
        "wall_s": round(time.time() - t_start, 2),
    }


def hydride_mode_diagnostics(
    symbols: Sequence[str], coords_ang: np.ndarray, mode_cart: Optional[np.ndarray]
) -> Dict[str, Any]:
    """Quantify whether the imaginary mode corresponds to hydride C1 -> H_t -> C2 shuttling."""
    if mode_cart is None:
        return {"is_hydride_shuttle": False, "reason": "no_imag_mode"}
    m = np.asarray(mode_cart, dtype=float).reshape(len(symbols), 3)
    m = m / float(np.linalg.norm(m))
    # Atom indices: 0=C1, 1=O1, 2=O2, 3=H1, 4=H2, 5=H_t, 6=C2, 7=O3, 8=H3, 9=H4
    u_c1c2 = coords_ang[6] - coords_ang[0]
    u_c1c2 /= np.linalg.norm(u_c1c2)
    h_frac = float(np.sum(m[5] ** 2))
    h_proj = float(abs(np.dot(m[5], u_c1c2)) / max(float(np.linalg.norm(m[5])), 1e-12))

    # Internal coordinate directional derivative of q = d(C1-H_t) - d(C2-H_t)
    u_c1h = (coords_ang[5] - coords_ang[0]) / np.linalg.norm(coords_ang[5] - coords_ang[0])
    u_c2h = (coords_ang[5] - coords_ang[6]) / np.linalg.norm(coords_ang[5] - coords_ang[6])
    dq_c1h = float(np.dot(m[5] - m[0], u_c1h))
    dq_c2h = float(np.dot(m[5] - m[6], u_c2h))
    o2h2_stretch = float(abs(np.dot(m[4] - m[2], (coords_ang[4] - coords_ang[2]) / np.linalg.norm(coords_ang[4] - coords_ang[2]))))
    # Opposite signs => one C-H breaks while the other forms!
    anti_corr = (dq_c1h * dq_c2h) < 0.0
    is_hydride = bool(anti_corr and h_frac >= 0.25 and h_proj >= 0.55 and o2h2_stretch < 0.25)
    return {
        "is_hydride_shuttle": is_hydride,
        "Ht_disp_norm_sq_fraction": round(h_frac, 4),
        "Ht_alignment_with_C1_C2": round(h_proj, 4),
        "dq_C1_Ht": round(dq_c1h, 4),
        "dq_C2_Ht": round(dq_c2h, 4),
        "opposite_sign_C1H_C2H": bool(anti_corr),
        "O2_H2_stretch_amp": round(o2h2_stretch, 4),
        "O2_H2_dist_A": round(float(np.linalg.norm(coords_ang[4] - coords_ang[2])), 4),
        "C1_Ht_dist_A": round(float(np.linalg.norm(coords_ang[5] - coords_ang[0])), 4),
        "C2_Ht_dist_A": round(float(np.linalg.norm(coords_ang[5] - coords_ang[6])), 4),
        "C1_Ht_C2_angle_deg": round(angle_deg(coords_ang[0], coords_ang[5], coords_ang[6]), 2),
        "C1_O1_dist_A": round(float(np.linalg.norm(coords_ang[1] - coords_ang[0])), 4),
        "C1_O2_dist_A": round(float(np.linalg.norm(coords_ang[2] - coords_ang[0])), 4),
        "C2_O3_dist_A": round(float(np.linalg.norm(coords_ang[7] - coords_ang[6])), 4),
        "O1_O3_dist_A": round(float(np.linalg.norm(coords_ang[7] - coords_ang[1])), 4),
        "O1_C1_C2_O3_dihedral_deg": round(dihedral_deg(coords_ang[1], coords_ang[0], coords_ang[6], coords_ang[7]), 2),
        "O1_C1_O2_H2_dihedral_deg": round(dihedral_deg(coords_ang[1], coords_ang[0], coords_ang[2], coords_ang[4]), 2),
    }


def eckart_kappa(V1_kcal: float, V2_kcal: float, nu_imag_abs_cm1: float, T_K: float) -> Tuple[float, float]:
    """Return `(kappa_wigner, kappa_eckart_1D)` for a barrier with forward/reverse heights V1, V2 > 0."""
    u = H_SI * C_CMS * abs(nu_imag_abs_cm1) / (KB_SI * T_K)
    kappa_w = 1.0 + (u * u) / 24.0
    if V1_kcal <= 0.5 or V2_kcal <= 0.5 or nu_imag_abs_cm1 <= 1.0:
        return float(kappa_w), float("nan")
    # Convert to dimensionless energy units of kB*T
    kbt_kcal = R_KCAL_MOL_K * T_K
    v1 = V1_kcal / kbt_kcal
    v2 = V2_kcal / kbt_kcal
    hnu = u  # h*c*|nu*| / (kB*T)
    s1 = math.sqrt(v1)
    s2 = math.sqrt(v2)
    c_scale = 2.0 * s1 * s2 / ((s1 + s2) * hnu)
    d2 = (2.0 * s1 * s2 / hnu) ** 2 - 0.25

    def log_cosh(x: float) -> float:
        ax = abs(x)
        if ax > 50.0:
            return ax - math.log(2.0)
        return math.log(math.cosh(ax))

    if d2 >= 0.0:
        delta = 2.0 * math.pi * math.sqrt(d2)
        delta_is_real = True
    else:
        delta = 2.0 * math.pi * math.sqrt(-d2)
        delta_is_real = False

    # Integrate over xi = E / (kB*T) shifted relative to barrier top: eps = xi - v1
    # Lower bound xi_0 = max(0, v1 - v2)
    xi_0 = max(0.0, v1 - v2)
    xi_max = v1 + 25.0
    # Split integration on [xi_0, v1] and [v1, xi_max] with Gauss-Legendre 64 points each
    nodes, weights = np.polynomial.legendre.leggauss(64)

    def integrand(xi: float) -> float:
        if xi <= xi_0:
            return 0.0
        a = 2.0 * math.pi * c_scale * math.sqrt(xi)
        b = 2.0 * math.pi * c_scale * math.sqrt(max(0.0, xi - (v1 - v2)))
        # P(E) = (cosh(a+b) - cosh(a-b)) / (cosh(a+b) + cosh(delta))
        # Use log-sum-exp for stability at huge arguments
        apb = a + b
        amb = abs(a - b)
        if delta_is_real:
            lnum = log_cosh(apb) + math.log(max(1e-300, 1.0 - math.exp(log_cosh(amb) - log_cosh(apb))))
            mden = max(log_cosh(apb), log_cosh(delta))
            lden = mden + math.log(math.exp(log_cosh(apb) - mden) + math.exp(log_cosh(delta) - mden))
            p = math.exp(lnum - lden)
        else:
            num = math.cosh(apb) - math.cosh(amb) if apb < 50.0 else math.exp(apb - math.log(2.0))
            den = (math.cosh(apb) + math.cos(delta)) if apb < 50.0 else math.exp(apb - math.log(2.0))
            p = num / den if den > 0 else 0.0
        expo = v1 - xi
        if expo > 500.0:
            return 0.0
        return p * math.exp(expo)

    total = 0.0
    for lo, hi in [(xi_0, v1), (v1, xi_max)]:
        if hi <= lo:
            continue
        mid = 0.5 * (hi + lo)
        half = 0.5 * (hi - lo)
        for t, w in zip(nodes, weights):
            total += half * float(w) * integrand(mid + half * float(t))
    return float(kappa_w), float(total)


# ---------------------------------------------------------------------------
# Phase 1: MGX (methylglyoxal, CH3-CO-CHO, 9 atoms, q=0, spin=0)
# ---------------------------------------------------------------------------
def build_mgx_seed() -> Tuple[List[str], np.ndarray, Dict[str, float]]:
    # s-trans (anti O=C-C=O) methylglyoxal, CH3-C(=O)-C(=O)H
    symbols = ["C", "C", "C", "O", "O", "H", "H", "H", "H"]
    ideal = np.array([
        [-1.380, -0.560,  0.000],  # C1 methyl
        [ 0.000,  0.000,  0.000],  # C2 ketone
        [ 1.250, -0.880,  0.000],  # C3 aldehyde
        [ 0.140,  1.210,  0.000],  # O1 ketone =O
        [ 1.170, -2.090,  0.000],  # O2 aldehyde =O
        [-2.060,  0.290,  0.000],  # H1 methyl (eclipsing O1)
        [-1.530, -1.170,  0.890],  # H2 methyl
        [-1.530, -1.170, -0.890],  # H3 methyl
        [ 2.210, -0.320,  0.000],  # H4 aldehyde
    ], dtype=float)
    rng = np.random.default_rng(20261226)
    dirs = rng.normal(size=ideal.shape)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = rng.uniform(0.16, 0.22, size=(len(symbols), 1))
    perturbed = ideal + dirs * radii
    deltas = np.linalg.norm(perturbed - ideal, axis=1)
    stats = {
        "initial_perturb_min_A": round(float(np.min(deltas)), 4),
        "initial_perturb_max_A": round(float(np.max(deltas)), 4),
        "initial_perturb_rmsd_A": round(float(np.sqrt(np.mean(deltas**2))), 4),
    }
    return symbols, perturbed, stats


def _attach_bfgs_logger(opt: BFGS, atoms: Atoms, label: str, ckpt_path: Path, every: int = 1) -> None:
    def _cb() -> None:
        f = atoms.get_forces()
        maxf = float(np.max(np.linalg.norm(f, axis=1)))
        e_ev = float(atoms.get_potential_energy())
        e_ha = e_ev / 27.211386245988
        if opt.nsteps % every == 0 or maxf <= 0.01:
            log(f"[{label}] step {opt.nsteps:02d}: E={e_ha:.7f} Ha maxF={maxf:.5f} eV/A")
        save_json(ckpt_path, {
            "label": label,
            "step": int(opt.nsteps),
            "symbols": atoms.get_chemical_symbols(),
            "coords_ang": atoms.get_positions().tolist(),
            "E_ha": e_ha,
            "maxF_eV_A": maxf,
        })
    opt.attach(_cb, interval=1)


def run_mgx(stop_after: str = "sp") -> Dict[str, Any]:
    ckpt_path = CKPT_DIR / "exp22_s2_MGX.json"
    opt_ckpt = CKPT_DIR / "exp22_s2_MGX_opt.json"
    hess_ckpt = CKPT_DIR / "exp22_s2_MGX_hess.json"
    step_ckpt = CKPT_DIR / "exp22_s2_MGX_step.json"

    existing = load_json_if_exists(ckpt_path)
    if existing and existing.get("n_imag") == 0 and existing.get("E_tzvp_eps60p9_ha") is not None:
        log("[MGX] Valid full checkpoint already exists; reusing.")
        return existing

    # Phase 1a: opt
    opt_data = load_json_if_exists(opt_ckpt)
    if opt_data and opt_data.get("opt_converged_stage2"):
        log("[MGX] Reusing converged opt checkpoint.")
        symbols = opt_data["symbols"]
        coords = np.array(opt_data["coords_ang"], dtype=float)
        pstats = opt_data["pstats"]
        bonds_init = opt_data["bonds_init"]
        opt1_steps = opt_data["opt1_steps"]
        opt2_steps = opt_data["opt2_steps"]
        maxf = opt_data["maxF_eV_A"]
        stage1_wall = opt_data["stage1_wall_s"]
        stage2_wall = opt_data["stage2_wall_s"]
        stage1_ok = opt_data["opt_converged_stage1"]
    else:
        t0 = time.time()
        symbols, coords_start, pstats = build_mgx_seed()
        bonds_init = bonded_pairs(symbols, coords_start)
        log(f"[MGX] Start: 9 atoms q=0, perturb min/max/rmsd = {pstats}, bonds={bonds_init}")

        # Stage 1: RHF/3-21G IEF-PCM(eps=78.4, leb=11)
        atoms = Atoms(symbols=symbols, positions=coords_start)
        calc1 = PySCFPCMCalculator("RHF", "3-21G", charge=0, spin=0, eps=78.4, lebedev_order=11, conv_tol=1e-8, use_df=False)
        atoms.calc = calc1
        opt1 = BFGS(atoms, logfile=None, maxstep=0.25)
        _attach_bfgs_logger(opt1, atoms, "MGX_RHF321G", step_ckpt, every=5)
        opt1.run(fmax=0.025, steps=35)
        t1 = time.time()
        stage1_wall = t1 - t0
        stage1_ok = bool(opt1.nsteps < 35)
        opt1_steps = int(opt1.nsteps)
        log(f"[MGX] Stage 1 RHF/3-21G PCM done: steps={opt1_steps}, E={calc1.last_mf.e_tot:.7f}, wall={stage1_wall:.1f}s")

        # Stage 2a: DF-B3LYP/def2-SVP fast pre-polish (grid=1, leb=11, conv_tol=1e-7, fmax=0.03)
        calc2a = PySCFPCMCalculator("B3LYP", "def2-SVP", charge=0, spin=0, eps=78.4, grid_level=1, lebedev_order=11, conv_tol=1e-7, use_df=True)
        atoms.calc = calc2a
        opt2a = BFGS(atoms, logfile=None, maxstep=0.20)
        _attach_bfgs_logger(opt2a, atoms, "MGX_SVP_g1", step_ckpt, every=2)
        opt2a.run(fmax=0.03, steps=18)

        # Stage 2b: DF-B3LYP/def2-SVP target tier (grid=2, leb=17, conv_tol=1e-8, fmax=0.008)
        calc2 = PySCFPCMCalculator("B3LYP", "def2-SVP", charge=0, spin=0, eps=78.4, grid_level=2, lebedev_order=17, conv_tol=1e-8, use_df=True)
        calc2.dm0 = calc2a.dm0
        atoms.calc = calc2
        opt2 = BFGS(atoms, logfile=None, maxstep=0.15)
        _attach_bfgs_logger(opt2, atoms, "MGX_SVP_g2", step_ckpt, every=1)
        opt2.run(fmax=0.008, steps=25)
        t2 = time.time()
        stage2_wall = t2 - t1
        opt2_steps = int(opt2a.nsteps + opt2.nsteps)
        coords = atoms.get_positions().copy()
        maxf = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
        log(f"[MGX] Stage 2 DF-B3LYP/def2-SVP PCM done: steps={opt2a.nsteps}+{opt2.nsteps}, maxF={maxf:.5f} eV/A, wall={stage2_wall:.1f}s")
        opt_data = {
            "symbols": symbols,
            "coords_ang": coords.tolist(),
            "pstats": pstats,
            "bonds_init": bonds_init,
            "opt_converged_stage1": stage1_ok,
            "opt_converged_stage2": bool(maxf <= 0.008),
            "opt1_steps": opt1_steps,
            "opt2_steps": opt2_steps,
            "maxF_eV_A": maxf,
            "stage1_wall_s": round(stage1_wall, 2),
            "stage2_wall_s": round(stage2_wall, 2),
        }
        save_json(opt_ckpt, opt_data)
    if stop_after == "opt":
        return opt_data

    # Phase 1b: exact Hessian
    hess_data = load_json_if_exists(hess_ckpt)
    if hess_data and hess_data.get("n_imag") == 0:
        log("[MGX] Reusing verified N_imag=0 Hessian checkpoint.")
        coords = np.array(hess_data["coords_ang"], dtype=float)
        h_4d = np.array(hess_data["hess_4d"], dtype=float)
        har = {
            "n_imag": hess_data["n_imag"],
            "n_imag_all_neg": hess_data["n_imag_all_neg"],
            "n_real_modes": hess_data["n_real_modes"],
            "freqs_imag_cm1": hess_data["freqs_imag_cm1"],
            "freqs_real_cm1": hess_data["freqs_real_cm1"],
            "freq_au_real": hess_data["freq_au_real"],
            "freq_au_pos_arr": np.array(hess_data["freq_au_pos_arr"], dtype=float),
            "freq_cm1_pos_arr": np.array(hess_data["freq_cm1_pos_arr"], dtype=float),
        }
        e_opt = float(hess_data["E_opt_ha"])
        dip_opt_mag = float(hess_data["dipole_opt_com_debye"])
        hess_wall = float(hess_data["hess_wall_s"])
        hess_retries = int(hess_data["hess_retries"])
        maxf = float(hess_data["maxF_eV_A"])
        opt2_steps = int(hess_data["opt2_steps"])
        mf_final = qc.build_df_solvent_mf(
            symbols, coords, xc="B3LYP", basis="def2-SVP", charge=0, spin=0,
            solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=2, lebedev_order=17,
        )
    else:
        hess_retries = 0
        atoms = Atoms(symbols=symbols, positions=coords.copy())
        dm0_cur = None
        while True:
            t_sc = time.time()
            mf_final = qc.build_df_solvent_mf(
                symbols, coords, xc="B3LYP", basis="def2-SVP", charge=0, spin=0,
                solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=2, lebedev_order=17,
                dm0=dm0_cur,
            )
            if not mf_final.converged:
                raise RuntimeError("MGX final def2-SVP SCF did not converge")
            dm0_cur = mf_final.make_rdm1()
            dip_opt_mag, _ = qc.com_dipole_debye(mf_final, symbols, coords)
            log(f"[MGX] Tight SCF done ({time.time()-t_sc:.1f}s), E={mf_final.e_tot:.8f} Ha; starting exact Hessian...")
            th0 = time.time()
            h_4d = qc.hess_2d_to_4d(mf_final.Hessian().kernel(), len(symbols))
            hess_wall = time.time() - th0
            har = harmonic_analysis_sorted(mf_final.mol, h_4d, imag_thresh_cm1=-0.5)
            log(f"[MGX] Exact Hessian ({hess_wall:.1f}s): N_imag={har['n_imag']}, all_neg={har['freqs_all_neg_cm1']}, min3={har['freqs_real_cm1'][:3]}")
            if har["n_imag"] == 0 or hess_retries >= 1 or har["imag_mode_cart"] is None:
                break
            hess_retries += 1
            coords = coords + 0.16 * har["imag_mode_cart"]
            atoms.set_positions(coords)
            calc_r = PySCFPCMCalculator("B3LYP", "def2-SVP", charge=0, spin=0, eps=78.4, grid_level=2, lebedev_order=17, conv_tol=1e-9, use_df=True)
            calc_r.dm0 = dm0_cur
            atoms.calc = calc_r
            opt_r = BFGS(atoms, logfile=None, maxstep=0.15)
            _attach_bfgs_logger(opt_r, atoms, f"MGX_retry{hess_retries}", step_ckpt, every=1)
            opt_r.run(fmax=0.005, steps=20)
            opt2_steps += int(opt_r.nsteps)
            coords = atoms.get_positions().copy()
            dm0_cur = calc_r.dm0
            maxf = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
            log(f"[MGX] Retry {hess_retries} re-relaxed: steps={opt_r.nsteps}, maxF={maxf:.5f} eV/A")
        e_opt = float(mf_final.e_tot)
        hess_data = {
            "symbols": symbols,
            "coords_ang": coords.tolist(),
            "E_opt_ha": e_opt,
            "dipole_opt_com_debye": dip_opt_mag,
            "n_imag": har["n_imag"],
            "n_imag_all_neg": har["n_imag_all_neg"],
            "n_real_modes": har["n_real_modes"],
            "freqs_imag_cm1": har["freqs_imag_cm1"],
            "freqs_real_cm1": har["freqs_real_cm1"],
            "freq_au_real": har["freq_au_real"],
            "freq_au_pos_arr": har["freq_au_pos_arr"].tolist(),
            "freq_cm1_pos_arr": har["freq_cm1_pos_arr"].tolist(),
            "hess_4d": h_4d.tolist(),
            "hess_wall_s": round(hess_wall, 2),
            "hess_retries": hess_retries,
            "maxF_eV_A": maxf,
            "opt2_steps": opt2_steps,
        }
        save_json(hess_ckpt, hess_data)
    if stop_after == "hess":
        return hess_data

    # Phase 1c: Dual DF-B3LYP/def2-TZVP SPs (eps=78.4 & eps=60.9, grid=3, leb=17, conv_tol=1e-9)
    tsp0 = time.time()
    mf_tz_78 = qc.build_df_solvent_mf(
        symbols, coords, xc="B3LYP", basis="def2-TZVP", charge=0, spin=0,
        solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=3, lebedev_order=17,
    )
    if not mf_tz_78.converged:
        raise RuntimeError("MGX def2-TZVP eps=78.4 SCF did not converge")
    dip_78, dip_78_vec = qc.com_dipole_debye(mf_tz_78, symbols, coords)
    mf_tz_60 = qc.build_df_solvent_mf(
        symbols, coords, xc="B3LYP", basis="def2-TZVP", charge=0, spin=0,
        solvent_model="IEF-PCM", eps=60.9, conv_tol=1e-9, grid_level=3, lebedev_order=17,
        dm0=mf_tz_78.make_rdm1(),
    )
    if not mf_tz_60.converged:
        raise RuntimeError("MGX def2-TZVP eps=60.9 SCF did not converge")
    dip_60, _ = qc.com_dipole_debye(mf_tz_60, symbols, coords)
    sp_wall = time.time() - tsp0
    log(f"[MGX] def2-TZVP SPs: E78={mf_tz_78.e_tot:.8f}, E60={mf_tz_60.e_tot:.8f}, dip={dip_78:.3f} D, wall={sp_wall:.1f}s")

    bonds_final = bonded_pairs(symbols, coords)
    e_tz78 = float(mf_tz_78.e_tot)
    e_tz60 = float(mf_tz_60.e_tot)
    sigma_ideal = 1

    rec = {
        "name": "MGX",
        "formula_name": "methylglyoxal (CH3-CO-CHO)",
        "group": "tar_mgx",
        "formula_counts": formula_counts(symbols),
        "n_atoms": len(symbols),
        "n_electrons": int(mf_final.mol.nelectron),
        "charge": 0,
        "spin": 0,
        "symbols": symbols,
        "coords_ang": [[round(float(x), 7) for x in row] for row in coords],
        "xyz_ang": format_xyz(symbols, coords, f"MGX q=0 E_TZVP={e_tz78:.8f} N_imag={har['n_imag']}"),
        "start_source": "ideal_s_trans_internal_coords",
        **pstats,
        "opt_converged_stage1": stage1_ok,
        "opt_converged_stage2": bool(maxf <= 0.008),
        "opt_steps": [opt1_steps, opt2_steps],
        "hess_retries": hess_retries,
        "max_force_eV_A": round(maxf, 6),
        "bonds_match_template": bool(bonds_init == bonds_final),
        "bonds_initial": bonds_init,
        "bonds_final": bonds_final,
        "diagnostics": {
            "O1_C2_C3_O2_dihedral_deg": round(dihedral_deg(coords[3], coords[1], coords[2], coords[4]), 2),
            "C1_C2_C3_O2_dihedral_deg": round(dihedral_deg(coords[0], coords[1], coords[2], coords[4]), 2),
            "C2_C3_bond_A": round(float(np.linalg.norm(coords[1] - coords[2])), 4),
            "C1_C2_bond_A": round(float(np.linalg.norm(coords[0] - coords[1])), 4),
            "C2_O1_bond_A": round(float(np.linalg.norm(coords[1] - coords[3])), 4),
            "C3_O2_bond_A": round(float(np.linalg.norm(coords[2] - coords[4])), 4),
        },
        "basis_opt": "def2-SVP",
        "basis_sp_primary": "def2-TZVP",
        "method_opt_hess": "DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb=17, grid=2, def2-universal-jkfit)",
        "method_sp": "DF-B3LYP/def2-TZVP + IEF-PCM(eps=78.4 & 60.9, leb=17, grid=3, def2-universal-jkfit)",
        "symmetry_pyscf_flag": False,
        "dipole_origin": "center_of_mass",
        "E_opt_ha": e_opt,
        "E_svp_ha": e_opt,
        "E_tzvp_ha": e_tz78,
        "E_tzvp_eps60p9_ha": e_tz60,
        "E_tzvpd_ha": None,
        "E_tzvpd_eps60p9_ha": None,
        "dipole_opt_com_debye": round(dip_opt_mag, 4),
        "dipole_tzvp_debye": round(dip_78, 4),
        "dipole_com_debye": round(dip_78, 4),
        "dipole_com_vec_debye": dip_78_vec,
        "dipole_com_eps60p9_debye": round(dip_60, 4),
        "n_imag": har["n_imag"],
        "n_imag_strict_0p5cm1": har["n_imag"],
        "n_imag_all_neg": har["n_imag_all_neg"],
        "n_real_modes": har["n_real_modes"],
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "freqs_real_max3_cm1": har["freqs_real_cm1"][-3:],
        "freq_au_real": har["freq_au_real"],
        "sigma_pyscf": 1,
        "sigma_ideal": sigma_ideal,
        "sigma_mismatch": False,
        "native_pyscf_thermo_check_298K": qc.native_pyscf_thermo_summary(
            symbols, coords, e_opt, h_4d, basis="def2-SVP", charge=0, spin=0, T_K=298.15
        ),
        "thermo_298K_rrho": compute_thermo_block(
            mf_final.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"],
            sigma_ideal, 298.15, qrrho=False, e_tzvp_ha=e_tz78, e_tzvp_eps60p9_ha=e_tz60
        ),
        "thermo_298K_qrrho": compute_thermo_block(
            mf_final.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"],
            sigma_ideal, 298.15, qrrho=True, e_tzvp_ha=e_tz78, e_tzvp_eps60p9_ha=e_tz60
        ),
        "thermo_353K_rrho": compute_thermo_block(
            mf_final.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"],
            sigma_ideal, 353.15, qrrho=False, e_tzvp_ha=e_tz78, e_tzvp_eps60p9_ha=e_tz60
        ),
        "thermo_353K_qrrho": compute_thermo_block(
            mf_final.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"],
            sigma_ideal, 353.15, qrrho=True, e_tzvp_ha=e_tz78, e_tzvp_eps60p9_ha=e_tz60
        ),
        "stage1_wall_s": round(stage1_wall, 2),
        "stage2_wall_s": round(stage2_wall, 2),
        "hess_wall_s": round(hess_wall, 2),
        "sp_wall_s": round(sp_wall, 2),
        "total_wall_s": round(stage1_wall + stage2_wall + hess_wall + sp_wall, 2),
    }
    save_json(ckpt_path, rec)
    log(f"[MGX] Full checkpoint saved -> {ckpt_path} (total {rec['total_wall_s']:.1f}s)")
    return rec


# ---------------------------------------------------------------------------
# Phase 2: TS_R09_cannizzaro_OH (CH2(OH)O- + CH2O -> HCOOH + CH3O-, q=-1)
# ---------------------------------------------------------------------------
def build_cannizzaro_seed(conformer: str = "anti") -> Tuple[List[str], np.ndarray]:
    """Construct clean Cannizzaro hydride-transfer TS guess (anti O1/O3 avoids repulsion)."""
    symbols = ["C", "O", "O", "H", "H", "H", "C", "O", "H", "H"]
    # Indices: 0=C1, 1=O1(alk->C=O), 2=O2(OH), 3=H1(C1-H), 4=H2(O2-H), 5=H_t, 6=C2, 7=O3(C=O->alk), 8=H3, 9=H4
    ht = np.array([0.0, 0.0, 0.0])
    d_c1h = 1.35
    d_c2h = 1.35
    bend = math.radians(18.0)  # C1-H_t-C2 = 162 deg
    c1 = np.array([-d_c1h, 0.0, 0.0])
    c2 = np.array([d_c2h * math.cos(bend), d_c2h * math.sin(bend), 0.0])

    # Local frame at C1 pointing toward H_t
    e1 = (ht - c1) / np.linalg.norm(ht - c1)
    p1 = np.array([0.0, 1.0, 0.0])
    p1 = p1 - np.dot(p1, e1) * e1
    p1 /= np.linalg.norm(p1)
    p2 = np.cross(e1, p1)

    def place(origin: np.ndarray, axis: np.ndarray, ref1: np.ndarray, ref2: np.ndarray, r: float, theta_deg: float, phi_deg: float) -> np.ndarray:
        th = math.radians(theta_deg)
        ph = math.radians(phi_deg)
        d = math.cos(th) * axis + math.sin(th) * (math.cos(ph) * ref1 + math.sin(ph) * ref2)
        return origin + r * d

    o1 = place(c1, e1, p1, p2, 1.30, 102.0, 0.0)
    o2 = place(c1, e1, p1, p2, 1.40, 103.0, 122.0)
    h1 = place(c1, e1, p1, p2, 1.11, 102.0, -120.0)

    # H2 on O2 syn to O1 (forms lowest-energy Z-HCOOH directly)
    u_o2c1 = (c1 - o2) / np.linalg.norm(c1 - o2)
    u_o2_ref = (o1 - c1) - np.dot(o1 - c1, u_o2c1) * u_o2c1
    u_o2_ref /= np.linalg.norm(u_o2_ref)
    u_o2_ref2 = np.cross(u_o2c1, u_o2_ref)
    h2 = place(o2, u_o2c1, u_o2_ref, u_o2_ref2, 0.97, 107.0, 0.0)

    # Local frame at C2 pointing toward H_t
    e2 = (ht - c2) / np.linalg.norm(ht - c2)
    q1 = np.array([0.0, -1.0, 0.0]) if conformer == "anti" else np.array([0.0, 1.0, 0.0])
    q1 = q1 - np.dot(q1, e2) * e2
    q1 /= np.linalg.norm(q1)
    q2 = np.cross(e2, q1)

    phi_o3 = 18.0 if conformer == "anti" else 115.0  # slight twist breaks symmetry
    o3 = place(c2, e2, q1, q2, 1.29, 104.0, phi_o3)
    h3 = place(c2, e2, q1, q2, 1.11, 103.0, phi_o3 + 120.0)
    h4 = place(c2, e2, q1, q2, 1.11, 103.0, phi_o3 - 120.0)

    coords = np.array([c1, o1, o2, h1, h2, ht, c2, o3, h3, h4], dtype=float)
    # Sanity check: no atomic clashes
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if d < 0.90:
                raise ValueError(f"Seed clash {i}-{j} ({symbols[i]}-{symbols[j]}): {d:.3f} A")
    return symbols, coords


def load_reference_valleys() -> Dict[str, Dict[str, Any]]:
    refs: Dict[str, Dict[str, Any]] = {}
    for path in (REF_VALLEYS_A, REF_VALLEYS_B):
        d = load_json_if_exists(path)
        if d and "valleys" in d:
            for k in ("CH2O", "HCOOH", "CH2(OH)O_minus_SVPD", "CH3O_minus_SVPD"):
                if k in d["valleys"]:
                    refs[k] = d["valleys"][k]
    required = ("CH2O", "HCOOH", "CH2(OH)O_minus_SVPD", "CH3O_minus_SVPD")
    missing = [k for k in required if k not in refs]
    if missing:
        raise RuntimeError(f"Missing reference valleys: {missing}")
    return refs


def run_cannizzaro_ts(stop_after: str = "sp") -> Dict[str, Any]:
    t0 = time.time()
    opt_basis, sp_basis = qc.choose_basis_for_charge(-1)
    assert opt_basis == "def2-SVPD" and sp_basis == "def2-TZVPD", f"Non-diffuse basis forbidden: {opt_basis}/{sp_basis}"
    log(f"[TS_R09] Mandatory diffuse anion tier enforced: {opt_basis} -> {sp_basis}")

    symbols, coords_start = build_cannizzaro_seed("anti")
    seed_ckpt = CKPT_DIR / "exp22_s2_TS_R09_seed_rhf321ppg.json"
    prfo_ckpt = CKPT_DIR / "exp22_s2_TS_R09_prfo_svpd.json"
    prfo_done_ckpt = CKPT_DIR / "exp22_s2_TS_R09_prfo_done.json"

    # Step 2a-2b: RHF/3-21++G TS seed (reuse checkpoint if complete)
    seed_saved = load_json_if_exists(seed_ckpt)
    if seed_saved and seed_saved.get("seed_hess_2d") is not None and seed_saved.get("coords_ang") is not None:
        log("[TS_R09] Reusing completed RHF/3-21++G TS seed checkpoint.")
        coords_seed = np.array(seed_saved["coords_ang"], dtype=float)
        seed_hess_2d = np.array(seed_saved["seed_hess_2d"], dtype=float)
        seed_follow_vec = np.array(seed_saved["seed_follow_vec"], dtype=float) if seed_saved.get("seed_follow_vec") is not None else None
        rhf_seed_ok = bool(seed_saved.get("seed_rhf_verified_n_imag_1", False))
        har_seed = {"n_imag": seed_saved["n_imag"], "freqs_imag_cm1": seed_saved["freqs_imag_cm1"], "freqs_real_cm1": seed_saved.get("freqs_real_min5_cm1", [])}
        seed_diag = seed_saved.get("hydride_diagnostics", {})
    else:
        log(
            f"[TS_R09] Anti seed built: d(C1-Ht)={np.linalg.norm(coords_start[0]-coords_start[5]):.3f} A, "
            f"d(C2-Ht)={np.linalg.norm(coords_start[6]-coords_start[5]):.3f} A, "
            f"O1...O3={np.linalg.norm(coords_start[1]-coords_start[7]):.3f} A, "
            f"dih(O1-C1-C2-O3)={dihedral_deg(coords_start[1],coords_start[0],coords_start[6],coords_start[7]):.1f} deg"
        )
        t_seed0 = time.time()
        log("[TS_R09] Step 2a: Constrained RHF/3-21++G IEF-PCM pre-opt (fixing C1, Ht, C2)...")
        from ase.constraints import FixAtoms

        atoms_s = Atoms(symbols=symbols, positions=coords_start.copy())
        atoms_s.set_constraint(FixAtoms(indices=[0, 5, 6]))
        calc_rhf = PySCFPCMCalculator("RHF", "3-21++G", charge=-1, spin=0, eps=78.4, lebedev_order=11, conv_tol=1e-8, use_df=False)
        atoms_s.calc = calc_rhf
        opt_s = BFGS(atoms_s, logfile=None, maxstep=0.25)
        opt_s.run(fmax=0.04, steps=18)
        coords_pre = atoms_s.get_positions().copy()
        log(f"[TS_R09] Step 2a done: steps={opt_s.nsteps}, E={calc_rhf.last_mf.e_tot:.6f}, wall={time.time()-t_seed0:.1f}s")

        def rhf_eval(c_ang: np.ndarray, dm0_in: Any):
            ts = time.time()
            mf = build_rhf_pcm_mf(symbols, c_ang, basis="3-21++G", charge=-1, spin=0, eps=78.4, lebedev_order=11, conv_tol=1e-8, dm0=dm0_in, use_df=False)
            if not mf.converged:
                mf = build_rhf_pcm_mf(symbols, c_ang, basis="3-21++G", charge=-1, spin=0, eps=78.4, lebedev_order=11, conv_tol=1e-8, dm0=None, use_df=False)
            if not mf.converged:
                raise RuntimeError("RHF/3-21++G SCF failed to converge")
            g = mf.nuc_grad_method().kernel()
            return float(mf.e_tot), np.asarray(g, dtype=float), mf.make_rdm1(), time.time() - ts

        def rhf_hess(c_ang: np.ndarray, dm0_in: Any):
            ts = time.time()
            mf = build_rhf_pcm_mf(symbols, c_ang, basis="3-21++G", charge=-1, spin=0, eps=78.4, lebedev_order=11, conv_tol=1e-8, dm0=dm0_in, use_df=False)
            h4 = qc.hess_2d_to_4d(mf.Hessian().kernel(), len(symbols))
            return qc.hess_4d_to_2d(h4), time.time() - ts

        log("[TS_R09] Step 2b: RHF/3-21++G exact Hessian + Baker P-RFO...")
        h_pre_2d, h_pre_s = rhf_hess(coords_pre, calc_rhf.dm0)
        mol_rhf_pre = qc.build_pyscf_mol(symbols, coords_pre, basis="3-21++G", charge=-1, spin=0)
        har_pre = harmonic_analysis_sorted(mol_rhf_pre, qc.hess_2d_to_4d(h_pre_2d, len(symbols)), imag_thresh_cm1=-10.0)
        hdiag_pre = hydride_mode_diagnostics(symbols, coords_pre, har_pre["imag_mode_cart"])
        log(f"[TS_R09] Pre-check RHF/3-21++G Hessian ({h_pre_s:.1f}s): N_imag={har_pre['n_imag']}, imag={har_pre['freqs_imag_cm1']}, hydride={hdiag_pre['is_hydride_shuttle']} (Ht_frac={hdiag_pre.get('Ht_disp_norm_sq_fraction')}, align={hdiag_pre.get('Ht_alignment_with_C1_C2')})")

        prfo_rhf = run_baker_prfo(
            "TS_R09_RHF321ppG",
            symbols,
            coords_pre,
            rhf_eval,
            rhf_hess,
            hess_init_2d=h_pre_2d,
            max_steps=18,
            fmax_ev_a=0.015,
            trust_init=0.22,
            ckpt_path=seed_ckpt,
            follow_vec_init=har_pre["imag_mode_cart"].reshape(-1) if har_pre["imag_mode_cart"] is not None else None,
            wall_budget_s=240.0,
        )
        coords_seed = prfo_rhf["coords_ang"]
        h_seed_2d, h_seed_s = rhf_hess(coords_seed, prfo_rhf["dm0"])
        mol_rhf = qc.build_pyscf_mol(symbols, coords_seed, basis="3-21++G", charge=-1, spin=0)
        har_seed = harmonic_analysis_sorted(mol_rhf, qc.hess_2d_to_4d(h_seed_2d, len(symbols)), imag_thresh_cm1=-10.0)
        seed_diag = hydride_mode_diagnostics(symbols, coords_seed, har_seed["imag_mode_cart"])
        rhf_seed_ok = bool(prfo_rhf["converged"] and har_seed["n_imag"] == 1 and seed_diag["is_hydride_shuttle"])
        seed_hess_2d = 0.85 * h_seed_2d
        seed_follow_vec = har_seed["imag_mode_cart"].reshape(-1) if har_seed["imag_mode_cart"] is not None else None
        log(
            f"[TS_R09] RHF/3-21++G seed summary: conv={prfo_rhf['converged']} steps={prfo_rhf['steps']} "
            f"maxF={prfo_rhf['maxF_eV_A']:.5f} N_imag={har_seed['n_imag']} imag={har_seed['freqs_imag_cm1']} "
            f"hydride={seed_diag['is_hydride_shuttle']} dCH=({seed_diag['C1_Ht_dist_A']},{seed_diag['C2_Ht_dist_A']}) "
            f"hess_s={h_seed_s:.1f}s total_seed_s={time.time()-t_seed0:.1f}s"
        )
        seed_saved = {
            "label": "TS_R09_seed_rhf321ppg",
            "note": "Diffuse seed ONLY — zero RHF energies used in thermodynamics or barriers.",
            "basis": "3-21++G",
            "converged": prfo_rhf["converged"],
            "seed_rhf_verified_n_imag_1": rhf_seed_ok,
            "maxF_eV_A": prfo_rhf["maxF_eV_A"],
            "n_imag": har_seed["n_imag"],
            "freqs_imag_cm1": har_seed["freqs_imag_cm1"],
            "freqs_real_min5_cm1": har_seed["freqs_real_cm1"][:5],
            "hydride_diagnostics": seed_diag,
            "symbols": symbols,
            "coords_ang": coords_seed.tolist(),
            "seed_hess_2d": seed_hess_2d.tolist(),
            "seed_follow_vec": seed_follow_vec.tolist() if seed_follow_vec is not None else None,
            "steps": prfo_rhf["steps"],
            "history": prfo_rhf["history"],
            "seed_wall_s": round(time.time() - t_seed0, 2),
        }
        save_json(seed_ckpt, seed_saved)
    if stop_after == "seed":
        return seed_saved

    # Step 2c: Baker P-RFO in DF-B3LYP/def2-SVPD IEF-PCM(eps=78.4, grid=2, leb=17)
    def dft_eval(c_ang: np.ndarray, dm0_in: Any):
        ts = time.time()
        mf = qc.build_df_solvent_mf(
            symbols, c_ang, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-8, grid_level=2, lebedev_order=17,
            dm0=dm0_in,
        )
        if not mf.converged:
            mf = qc.build_df_solvent_mf(
                symbols, c_ang, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
                solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-8, grid_level=2, lebedev_order=17,
                dm0=None,
            )
        if not mf.converged:
            raise RuntimeError("DF-B3LYP/def2-SVPD SCF failed to converge")
        g = mf.nuc_grad_method().kernel()
        return float(mf.e_tot), np.asarray(g, dtype=float), mf.make_rdm1(), time.time() - ts

    def dft_hess(c_ang: np.ndarray, dm0_in: Any):
        ts = time.time()
        mf = qc.build_df_solvent_mf(
            symbols, c_ang, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=2, lebedev_order=17,
            dm0=dm0_in,
        )
        h4 = qc.hess_2d_to_4d(mf.Hessian().kernel(), len(symbols))
        return qc.hess_4d_to_2d(h4), time.time() - ts

    prfo_saved = load_json_if_exists(prfo_done_ckpt)
    if prfo_saved and prfo_saved.get("coords_ang") is not None:
        log("[TS_R09] Reusing completed def2-SVPD Baker P-RFO checkpoint.")
        prfo_dft = {
            "converged": bool(prfo_saved["converged"]),
            "steps": int(prfo_saved["steps"]),
            "coords_ang": np.array(prfo_saved["coords_ang"], dtype=float),
            "E_ha": float(prfo_saved["E_ha"]),
            "maxF_eV_A": float(prfo_saved["maxF_eV_A"]),
            "maxF_comp_eV_A": float(prfo_saved["maxF_comp_eV_A"]),
            "history": prfo_saved["history"],
            "dm0": None,
            "wall_s": float(prfo_saved["wall_s"]),
        }
    else:
        log("[TS_R09] Step 2c: DF-B3LYP/def2-SVPD IEF-PCM(eps=78.4, grid=2, leb=17) Baker P-RFO...")
        prfo_dft = run_baker_prfo(
            "TS_R09_SVPD",
            symbols,
            coords_seed,
            dft_eval,
            dft_hess,
            hess_init_2d=seed_hess_2d,
            max_steps=16,
            fmax_ev_a=0.015,
            trust_init=0.20,
            ckpt_path=prfo_ckpt,
            follow_vec_init=seed_follow_vec,
            wall_budget_s=420.0,
        )
        save_json(prfo_done_ckpt, {
            "converged": prfo_dft["converged"],
            "steps": prfo_dft["steps"],
            "coords_ang": prfo_dft["coords_ang"].tolist(),
            "E_ha": prfo_dft["E_ha"],
            "maxF_eV_A": prfo_dft["maxF_eV_A"],
            "maxF_comp_eV_A": prfo_dft["maxF_comp_eV_A"],
            "history": prfo_dft["history"],
            "wall_s": prfo_dft["wall_s"],
        })
    if stop_after == "prfo":
        return {"converged": prfo_dft["converged"], "maxF_eV_A": prfo_dft["maxF_eV_A"], "steps": prfo_dft["steps"]}

    coords_ts = prfo_dft["coords_ang"]
    hess_g2_ckpt = CKPT_DIR / "exp22_s2_TS_R09_hess_g2.json"
    hg2_saved = load_json_if_exists(hess_g2_ckpt)
    if hg2_saved and hg2_saved.get("hess_4d") is not None and hg2_saved.get("coords_ang") == coords_ts.tolist():
        log("[TS_R09] Reusing exact def2-SVPD g2/l17 Hessian checkpoint.")
        h_ts_4d = np.array(hg2_saved["hess_4d"], dtype=float)
        hess_ts_wall = float(hg2_saved["hess_wall_s"])
        dip_opt_mag = float(hg2_saved["dipole_opt_com_debye"])
        dip_opt_vec = hg2_saved["dipole_opt_com_vec_debye"]
        mf_ts = qc.build_df_solvent_mf(
            symbols, coords_ts, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=2, lebedev_order=17,
        )
        har_ts = harmonic_analysis_sorted(mf_ts.mol, h_ts_4d, imag_thresh_cm1=-0.5)
        hdiag_ts = hydride_mode_diagnostics(symbols, coords_ts, har_ts["imag_mode_cart"])
    else:
        # Final tight SCF + exact DF-B3LYP/def2-SVPD analytical Hessian
        log("[TS_R09] Step 2d: Tight SCF (1e-9) + exact DF-B3LYP/def2-SVPD g2/l17 Hessian...")
        mf_ts = qc.build_df_solvent_mf(
            symbols, coords_ts, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=2, lebedev_order=17,
            dm0=prfo_dft["dm0"],
        )
        if not mf_ts.converged:
            raise RuntimeError("TS_R09 final def2-SVPD SCF failed to converge")
        dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_ts, symbols, coords_ts)
        log(f"[TS_R09] Final tight SCF done: E={mf_ts.e_tot:.8f} Ha, dip={dip_opt_mag:.3f} D; starting exact Hessian...")
        th0 = time.time()
        h_ts_4d = qc.hess_2d_to_4d(mf_ts.Hessian().kernel(), len(symbols))
        hess_ts_wall = time.time() - th0
        har_ts = harmonic_analysis_sorted(mf_ts.mol, h_ts_4d, imag_thresh_cm1=-0.5)
        hdiag_ts = hydride_mode_diagnostics(symbols, coords_ts, har_ts["imag_mode_cart"])
        log(
            f"[TS_R09] Exact def2-SVPD g2/l17 Hessian ({hess_ts_wall:.1f}s): N_imag={har_ts['n_imag']}, "
            f"freqs_imag={har_ts['freqs_imag_cm1']}, min5_real={har_ts['freqs_real_cm1'][:5]}, "
            f"hydride={hdiag_ts['is_hydride_shuttle']} (Ht_frac={hdiag_ts.get('Ht_disp_norm_sq_fraction')}, "
            f"align={hdiag_ts.get('Ht_alignment_with_C1_C2')})"
        )
        save_json(hess_g2_ckpt, {
            "basis": "def2-SVPD",
            "grid_level": 2,
            "lebedev_order": 17,
            "E_opt_ha": float(mf_ts.e_tot),
            "dipole_opt_com_debye": dip_opt_mag,
            "dipole_opt_com_vec_debye": dip_opt_vec,
            "hess_wall_s": round(hess_ts_wall, 2),
            "n_imag": har_ts["n_imag"],
            "n_imag_all_neg": har_ts["n_imag_all_neg"],
            "freqs_imag_cm1": har_ts["freqs_imag_cm1"],
            "freqs_real_cm1": har_ts["freqs_real_cm1"],
            "hydride_diagnostics": hdiag_ts,
            "imag_mode_cart": har_ts["imag_mode_cart"].tolist() if har_ts["imag_mode_cart"] is not None else None,
            "hess_4d": h_ts_4d.tolist(),
            "coords_ang": coords_ts.tolist(),
        })

    polish_rounds = 0
    if False:  # auto-polish disabled for honest inspection and timeout safety
        polish_rounds = 1
        log("[TS_R09] Running polish P-RFO from exact def2-SVPD Hessian...")
        prfo_pol = run_baker_prfo(
            "TS_R09_SVPD_polish",
            symbols,
            coords_ts,
            dft_eval,
            dft_hess,
            hess_init_2d=qc.hess_4d_to_2d(h_ts_4d),
            max_steps=8,
            fmax_ev_a=0.015,
            trust_init=0.14,
            ckpt_path=prfo_ckpt,
            follow_vec_init=har_ts["imag_mode_cart"].reshape(-1) if har_ts["imag_mode_cart"] is not None else seed_follow_vec,
            wall_budget_s=240.0,
        )
        coords_ts = prfo_pol["coords_ang"]
        prfo_dft["converged"] = prfo_pol["converged"]
        prfo_dft["maxF_eV_A"] = prfo_pol["maxF_eV_A"]
        prfo_dft["maxF_comp_eV_A"] = prfo_pol["maxF_comp_eV_A"]
        prfo_dft["steps"] += prfo_pol["steps"]
        prfo_dft["history"].extend(prfo_pol["history"])
        mf_ts = qc.build_df_solvent_mf(
            symbols, coords_ts, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=2, lebedev_order=17,
            dm0=prfo_pol["dm0"],
        )
        dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_ts, symbols, coords_ts)
        th0 = time.time()
        h_ts_4d = qc.hess_2d_to_4d(mf_ts.Hessian().kernel(), len(symbols))
        hess_ts_wall += time.time() - th0
        har_ts = harmonic_analysis_sorted(mf_ts.mol, h_ts_4d, imag_thresh_cm1=-0.5)
        hdiag_ts = hydride_mode_diagnostics(symbols, coords_ts, har_ts["imag_mode_cart"])
        log(
            f"[TS_R09] Polish exact def2-SVPD Hessian: N_imag={har_ts['n_imag']}, "
            f"freqs_imag={har_ts['freqs_imag_cm1']}, maxF={prfo_dft['maxF_eV_A']:.5f}, "
            f"hydride={hdiag_ts['is_hydride_shuttle']}"
        )

    nu_star = har_ts["freqs_imag_cm1"][0] if har_ts["freqs_imag_cm1"] else None
    ts_verified = bool(
        prfo_dft["converged"]
        and prfo_dft["maxF_eV_A"] <= 0.015
        and har_ts["n_imag"] == 1
        and (nu_star is not None and nu_star < -50.0)
        and hdiag_ts["is_hydride_shuttle"]
    )

    # Step 2e: Dual DF-B3LYP/def2-TZVPD SPs (eps=78.4 & 60.9, grid=3, leb=17, conv_tol=1e-9)
    e_tzvpd_78 = None
    e_tzvpd_60 = None
    dip_78 = None
    dip_78_vec = None
    dip_60 = None
    sp_wall = 0.0
    if prfo_dft["converged"] or prfo_dft["maxF_eV_A"] <= 0.05:
        log("[TS_R09] Step 2e: Dual DF-B3LYP/def2-TZVPD SPs (eps=78.4 & 60.9, grid=3, leb=17)...")
        tsp0 = time.time()
        mf_tz78 = qc.build_df_solvent_mf(
            symbols, coords_ts, xc="B3LYP", basis="def2-TZVPD", charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=3, lebedev_order=17,
        )
        if mf_tz78.converged:
            e_tzvpd_78 = float(mf_tz78.e_tot)
            dip_78, dip_78_vec = qc.com_dipole_debye(mf_tz78, symbols, coords_ts)
            mf_tz60 = qc.build_df_solvent_mf(
                symbols, coords_ts, xc="B3LYP", basis="def2-TZVPD", charge=-1, spin=0,
                solvent_model="IEF-PCM", eps=60.9, conv_tol=1e-9, grid_level=3, lebedev_order=17,
                dm0=mf_tz78.make_rdm1(),
            )
            if mf_tz60.converged:
                e_tzvpd_60 = float(mf_tz60.e_tot)
                dip_60, _ = qc.com_dipole_debye(mf_tz60, symbols, coords_ts)
        sp_wall = time.time() - tsp0
        log(f"[TS_R09] def2-TZVPD SPs: E78={e_tzvpd_78}, E60={e_tzvpd_60}, dip={dip_78}, wall={sp_wall:.1f}s")

    e_opt = float(mf_ts.e_tot)
    sigma_ideal = 1
    th_298_rrho = compute_thermo_block(
        mf_ts.mol, e_opt, har_ts["freq_au_pos_arr"], har_ts["freq_cm1_pos_arr"],
        sigma_ideal, 298.15, qrrho=False, e_tzvpd_ha=e_tzvpd_78, e_tzvpd_eps60p9_ha=e_tzvpd_60
    )
    th_298_qrrho = compute_thermo_block(
        mf_ts.mol, e_opt, har_ts["freq_au_pos_arr"], har_ts["freq_cm1_pos_arr"],
        sigma_ideal, 298.15, qrrho=True, e_tzvpd_ha=e_tzvpd_78, e_tzvpd_eps60p9_ha=e_tzvpd_60
    )
    th_353_rrho = compute_thermo_block(
        mf_ts.mol, e_opt, har_ts["freq_au_pos_arr"], har_ts["freq_cm1_pos_arr"],
        sigma_ideal, 353.15, qrrho=False, e_tzvpd_ha=e_tzvpd_78, e_tzvpd_eps60p9_ha=e_tzvpd_60
    )
    th_353_qrrho = compute_thermo_block(
        mf_ts.mol, e_opt, har_ts["freq_au_pos_arr"], har_ts["freq_cm1_pos_arr"],
        sigma_ideal, 353.15, qrrho=True, e_tzvpd_ha=e_tzvpd_78, e_tzvpd_eps60p9_ha=e_tzvpd_60
    )

    # Barrier & kinetics vs basis-balanced def2-TZVPD endpoints!
    refs = load_reference_valleys()
    r1 = refs["CH2(OH)O_minus_SVPD"]
    r2 = refs["CH2O"]
    p1 = refs["HCOOH"]
    p2 = refs["CH3O_minus_SVPD"]

    # Verify exact atom, charge, spin conservation
    r_counts = {k: r1["formula_counts"].get(k, 0) + r2["formula_counts"].get(k, 0) for k in ("C", "H", "O")}
    p_counts = {k: p1["formula_counts"].get(k, 0) + p2["formula_counts"].get(k, 0) for k in ("C", "H", "O")}
    ts_counts = formula_counts(symbols)
    spin_bal = qc.verify_reaction_spin_balance([r1["spin"], r2["spin"]], 0, [p1["spin"], p2["spin"]])
    atoms_ok = (r_counts == ts_counts == p_counts)
    charge_ok = ((r1["charge"] + r2["charge"]) == -1 == (p1["charge"] + p2["charge"]))

    barriers: Dict[str, Any] = {
        "reaction": "CH2(OH)O- + CH2O -> HCOOH + CH3O-",
        "basis_balanced": "def2-TZVPD//def2-SVPD",
        "atoms_ok": atoms_ok,
        "charge_ok": charge_ok,
        "spin_balance": spin_bal,
        "formula_counts": ts_counts,
    }
    if e_tzvpd_78 is not None and e_tzvpd_60 is not None:
        dE_f_78 = (e_tzvpd_78 - (r1["E_tzvpd_ha"] + r2["E_tzvpd_ha"])) * HA_TO_KCAL
        dE_r_78 = (e_tzvpd_78 - (p1["E_tzvpd_ha"] + p2["E_tzvpd_ha"])) * HA_TO_KCAL
        dE_f_60 = (e_tzvpd_60 - (r1["E_tzvpd_eps60p9_ha"] + r2["E_tzvpd_eps60p9_ha"])) * HA_TO_KCAL
        dE_rxn_78 = ((p1["E_tzvpd_ha"] + p2["E_tzvpd_ha"]) - (r1["E_tzvpd_ha"] + r2["E_tzvpd_ha"])) * HA_TO_KCAL

        dG_f_298_rrho = (th_298_rrho["G_tzvpd_1M_sigma_ideal_ha"] - (r1["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL
        dG_r_298_rrho = (th_298_rrho["G_tzvpd_1M_sigma_ideal_ha"] - (p1["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL
        dG_f_298_qrrho = (th_298_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - (r1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL
        dG_r_298_qrrho = (th_298_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - (p1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL

        dG_f_353_qrrho_60 = (th_353_qrrho["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - (r1["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] + r2["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"])) * HA_TO_KCAL
        dG_f_353_qrrho_78 = (th_353_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - (r1["thermo_353K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_353K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL
        dG_r_353_qrrho_60 = (th_353_qrrho["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - (p1["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] + p2["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"])) * HA_TO_KCAL
        dG_rxn_298_qrrho = ((p1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + p2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"]) - (r1["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + r2["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL

        # ZPE-corrected electronic heights for asymmetric Eckart 1D tunneling
        zpe_r = r1["thermo_298K_rrho"]["ZPE_kcal_mol"] + r2["thermo_298K_rrho"]["ZPE_kcal_mol"]
        zpe_p = p1["thermo_298K_rrho"]["ZPE_kcal_mol"] + p2["thermo_298K_rrho"]["ZPE_kcal_mol"]
        zpe_ts = th_298_rrho["ZPE_kcal_mol"]
        V1_zpe = dE_f_78 + (zpe_ts - zpe_r)
        V2_zpe = dE_r_78 + (zpe_ts - zpe_p)

        kinetics: Dict[str, Any] = {}
        if nu_star is not None and nu_star < 0.0:
            for tag, T_K, dG_act in [
                ("298K_eps78p4", 298.15, dG_f_298_qrrho),
                ("353K_eps60p9", 353.15, dG_f_353_qrrho_60),
            ]:
                kw, ke = eckart_kappa(V1_zpe, V2_zpe, abs(nu_star), T_K)
                tun_mode, kappa_prim, breakdown, note = qc.choose_primary_tunneling(nu_star, kw, ke)
                k_eyring = (KB_SI * T_K / H_SI) * math.exp(-dG_act / (R_KCAL_MOL_K * T_K))
                k_tun = kappa_prim * k_eyring
                k_eff = qc.diffusion_capped_rate(k_tun, T_K=T_K, molecularity=2)
                kinetics[tag] = {
                    "T_K": T_K,
                    "dG_act_qrrho_kcal_mol": round(dG_act, 4),
                    "kappa_wigner": round(kw, 4),
                    "kappa_eckart": round(ke, 4) if math.isfinite(ke) else None,
                    "primary_tunneling_model": tun_mode,
                    "kappa_primary": round(kappa_prim, 4),
                    "eckart_breakdown": breakdown,
                    "eckart_note": note,
                    "k_TST_M1_s1": k_eyring,
                    "k_tun_M1_s1": k_tun,
                    "k_eff_diff_capped_M1_s1": k_eff,
                }

        barriers.update({
            "dE_fwd_eps78p4_kcal_mol": round(dE_f_78, 4),
            "dE_rev_eps78p4_kcal_mol": round(dE_r_78, 4),
            "dE_fwd_eps60p9_kcal_mol": round(dE_f_60, 4),
            "dE_rxn_eps78p4_kcal_mol": round(dE_rxn_78, 4),
            "V1_ZPE_kcal_mol": round(V1_zpe, 4),
            "V2_ZPE_kcal_mol": round(V2_zpe, 4),
            "dG_fwd_298K_1M_rrho_kcal_mol": round(dG_f_298_rrho, 4),
            "dG_rev_298K_1M_rrho_kcal_mol": round(dG_r_298_rrho, 4),
            "dG_fwd_298K_1M_qrrho_kcal_mol": round(dG_f_298_qrrho, 4),
            "dG_rev_298K_1M_qrrho_kcal_mol": round(dG_r_298_qrrho, 4),
            "dG_rxn_298K_1M_qrrho_kcal_mol": round(dG_rxn_298_qrrho, 4),
            "dG_fwd_353K_1M_qrrho_eps60p9_kcal_mol": round(dG_f_353_qrrho_60, 4),
            "dG_fwd_353K_1M_qrrho_eps78p4_kcal_mol": round(dG_f_353_qrrho_78, 4),
            "dG_rev_353K_1M_qrrho_eps60p9_kcal_mol": round(dG_r_353_qrrho_60, 4),
            "eps_shift_353K_60p9_minus_78p4_kcal_mol": round(dG_f_353_qrrho_60 - dG_f_353_qrrho_78, 4),
            "kinetics": kinetics,
        })

    # Convert imag_mode_cart to pure JSON lists
    imag_mode_list = (
        [[round(float(x), 7) for x in row] for row in har_ts["imag_mode_cart"]]
        if har_ts["imag_mode_cart"] is not None
        else None
    )

    rec = {
        "name": "TS_R09_cannizzaro_OH",
        "reaction": "CH2(OH)O- + CH2O -> HCOOH + CH3O-",
        "group": "tar_cannizzaro_ts",
        "conformer": "anti_O1_O3",
        "formula_counts": ts_counts,
        "n_atoms": len(symbols),
        "n_electrons": int(mf_ts.mol.nelectron),
        "charge": -1,
        "spin": 0,
        "symbols": symbols,
        "coords_ang": [[round(float(x), 7) for x in row] for row in coords_ts],
        "xyz_ang": format_xyz(symbols, coords_ts, f"TS_R09_cannizzaro_OH q=-1 basis=def2-SVPD->def2-TZVPD N_imag={har_ts['n_imag']} nu={nu_star}"),
        "seed_method": "RHF/3-21++G IEF-PCM(eps=78.4, leb=11) [diffuse seed ONLY; zero RHF energies used in thermodynamics]",
        "seed_rhf_verified_n_imag_1": rhf_seed_ok,
        "seed_rhf_n_imag": har_seed["n_imag"],
        "seed_rhf_freqs_imag_cm1": har_seed["freqs_imag_cm1"],
        "basis_tier": "svpd_tzvpd",
        "basis_opt": opt_basis,
        "basis_sp_primary": sp_basis,
        "method_opt_hess": "DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb=17, grid=2, def2-universal-jkfit)",
        "method_sp": "DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb=17, grid=3, def2-universal-jkfit)",
        "symmetry_pyscf_flag": False,
        "dipole_origin": "center_of_mass",
        "opt_converged": bool(prfo_dft["converged"]),
        "opt_steps": int(prfo_dft["steps"]),
        "polish_rounds": polish_rounds,
        "max_force_eV_A": round(float(prfo_dft["maxF_eV_A"]), 6),
        "max_force_comp_eV_A": round(float(prfo_dft["maxF_comp_eV_A"]), 6),
        "ts_verified": ts_verified,
        "irc_verified": False,
        "irc_status": "deferred_to_next_sprint_save_imag_mode_cart",
        "E_opt_ha": e_opt,
        "E_svpd_ha": e_opt,
        "E_tzvpd_ha": e_tzvpd_78,
        "E_tzvpd_eps60p9_ha": e_tzvpd_60,
        "dipole_opt_com_debye": round(dip_opt_mag, 4),
        "dipole_opt_com_vec_debye": dip_opt_vec,
        "dipole_tzvpd_debye": round(dip_78, 4) if dip_78 is not None else None,
        "dipole_com_debye": round(dip_78, 4) if dip_78 is not None else None,
        "dipole_com_vec_debye": dip_78_vec,
        "dipole_com_eps60p9_debye": round(dip_60, 4) if dip_60 is not None else None,
        "n_imag": har_ts["n_imag"],
        "n_imag_all_neg": har_ts["n_imag_all_neg"],
        "n_real_modes": har_ts["n_real_modes"],
        "freqs_imag_cm1": har_ts["freqs_imag_cm1"],
        "nu_imag_cm1": nu_star,
        "freqs_real_min5_cm1": har_ts["freqs_real_cm1"][:5],
        "freqs_real_max3_cm1": har_ts["freqs_real_cm1"][-3:],
        "freq_au_real": har_ts["freq_au_real"],
        "imag_mode_cart": imag_mode_list,
        "hydride_diagnostics": hdiag_ts,
        "sigma_pyscf": 1,
        "sigma_ideal": sigma_ideal,
        "sigma_mismatch": False,
        "native_pyscf_thermo_check_298K": qc.native_pyscf_thermo_summary(
            symbols, coords_ts, e_opt, h_ts_4d, basis="def2-SVPD", charge=-1, spin=0, T_K=298.15
        ),
        "thermo_298K_rrho": th_298_rrho,
        "thermo_298K_qrrho": th_298_qrrho,
        "thermo_353K_rrho": th_353_rrho,
        "thermo_353K_qrrho": th_353_qrrho,
        "barriers_vs_s4_valleys": barriers,
        "prfo_history": prfo_dft["history"],
        "prfo_wall_s": prfo_dft["wall_s"],
        "hess_wall_s": round(hess_ts_wall, 2),
        "sp_wall_s": round(sp_wall, 2),
        "total_wall_s": round(time.time() - t0, 2),
    }
    save_json(CKPT_DIR / "exp22_s2_TS_R09_cannizzaro_OH.json", rec)
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["mgx_opt", "mgx_hess", "mgx", "ts_seed", "ts_prfo", "ts_hess_g1", "ts_prfo_exact", "ts_final", "ts", "board", "all"],
        default="all",
    )
    args = parser.parse_args()

    t_all = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = load_json_if_exists(MAIN_OUT) or {
        "schema_version": "3.0-exp22-s2",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 2,
        "expert_id": "prebiotic_tar_chemist_sme3d",
        "method_neutral_opt_hess": "DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb=17, grid=2, def2-universal-jkfit)",
        "method_anion_opt_hess": "DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb=17, grid=2, def2-universal-jkfit)",
        "method_sp_neutral": "DF-B3LYP/def2-TZVP + IEF-PCM(eps=78.4 & 60.9, leb=17, grid=3, def2-universal-jkfit)",
        "method_sp_anion": "DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb=17, grid=3, def2-universal-jkfit)",
        "zero_non_diffuse_anion_energies": True,
        "symmetry_flag": False,
        "dipole_origin": "center_of_mass",
        "valleys": {},
        "transition_states": {},
    }

    if args.phase == "mgx_opt":
        run_mgx(stop_after="opt")
        return
    if args.phase == "mgx_hess":
        run_mgx(stop_after="hess")
        return
    if args.phase == "ts_seed":
        run_cannizzaro_ts(stop_after="seed")
        return
    if args.phase == "ts_prfo":
        run_cannizzaro_ts(stop_after="prfo")
        return
    if args.phase == "ts_hess_g1":
        p_done = load_json_if_exists(CKPT_DIR / "exp22_s2_TS_R09_prfo_done.json")
        if not p_done:
            raise RuntimeError("Missing exp22_s2_TS_R09_prfo_done.json")
        syms = ["C", "O", "O", "H", "H", "H", "C", "O", "H", "H"]
        coords = np.array(p_done["coords_ang"], dtype=float)
        t_s = time.time()
        mf = qc.build_df_solvent_mf(
            syms, coords, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-8, grid_level=1, lebedev_order=11,
        )
        log(f"[TS_R09_g1_hess] SCF done ({time.time()-t_s:.1f}s) E={mf.e_tot:.8f}; computing exact SVPD g1/l11 Hessian...")
        th = time.time()
        h4 = qc.hess_2d_to_4d(mf.Hessian().kernel(), len(syms))
        hw = time.time() - th
        har = harmonic_analysis_sorted(mf.mol, h4, imag_thresh_cm1=-0.5)
        hdiag = hydride_mode_diagnostics(syms, coords, har["imag_mode_cart"])
        log(
            f"[TS_R09_g1_hess] Done ({hw:.1f}s): N_imag={har['n_imag']}, imag={har['freqs_imag_cm1']}, "
            f"min5={har['freqs_real_cm1'][:5]}, hydride={hdiag['is_hydride_shuttle']} "
            f"(Ht_frac={hdiag.get('Ht_disp_norm_sq_fraction')}, align={hdiag.get('Ht_alignment_with_C1_C2')})"
        )
        save_json(CKPT_DIR / "exp22_s2_TS_R09_hess_g1.json", {
            "basis": "def2-SVPD",
            "grid_level": 1,
            "lebedev_order": 11,
            "E_ha": float(mf.e_tot),
            "hess_wall_s": round(hw, 2),
            "n_imag": har["n_imag"],
            "freqs_imag_cm1": har["freqs_imag_cm1"],
            "freqs_real_cm1": har["freqs_real_cm1"],
            "hydride_diagnostics": hdiag,
            "imag_mode_cart": har["imag_mode_cart"].tolist() if har["imag_mode_cart"] is not None else None,
            "hess_2d": qc.hess_4d_to_2d(h4).tolist(),
            "coords_ang": coords.tolist(),
        })
        return
    if args.phase == "ts_prfo_exact":
        hg1 = load_json_if_exists(CKPT_DIR / "exp22_s2_TS_R09_hess_g1.json")
        if not hg1:
            raise RuntimeError("Missing exp22_s2_TS_R09_hess_g1.json")
        syms = ["C", "O", "O", "H", "H", "H", "C", "O", "H", "H"]
        p_done_old = load_json_if_exists(CKPT_DIR / "exp22_s2_TS_R09_prfo_done.json") or {}
        coords0 = np.array(p_done_old.get("coords_ang", hg1["coords_ang"]), dtype=float)
        h2d0 = np.array(hg1["hess_2d"], dtype=float)
        fv0 = np.array(hg1["imag_mode_cart"], dtype=float).reshape(-1) if hg1.get("imag_mode_cart") is not None else None
        old_hist = list(p_done_old.get("history", []))
        def dft_eval_ex(c_ang: np.ndarray, dm0_in: Any):
            ts = time.time()
            mf = qc.build_df_solvent_mf(
                syms, c_ang, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
                solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=2, lebedev_order=17,
                dm0=dm0_in,
            )
            if not mf.converged:
                mf = qc.build_df_solvent_mf(
                    syms, c_ang, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
                    solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=2, lebedev_order=17,
                    dm0=None,
                )
            if not mf.converged:
                raise RuntimeError("DF-B3LYP/def2-SVPD SCF failed")
            g = mf.nuc_grad_method().kernel()
            return float(mf.e_tot), np.asarray(g, dtype=float), mf.make_rdm1(), time.time() - ts
        def dft_hess_ex(c_ang: np.ndarray, dm0_in: Any):
            ts = time.time()
            mf = qc.build_df_solvent_mf(
                syms, c_ang, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0,
                solvent_model="IEF-PCM", eps=78.4, conv_tol=1e-9, grid_level=2, lebedev_order=17,
                dm0=dm0_in,
            )
            return qc.hess_4d_to_2d(qc.hess_2d_to_4d(mf.Hessian().kernel(), len(syms))), time.time() - ts
        res = run_baker_prfo(
            "TS_R09_SVPD_tight", syms, coords0, dft_eval_ex, dft_hess_ex,
            hess_init_2d=h2d0, max_steps=7, fmax_ev_a=0.015, trust_init=0.045,
            ckpt_path=CKPT_DIR / "exp22_s2_TS_R09_prfo_svpd_tight.json",
            follow_vec_init=fv0, wall_budget_s=420.0,
        )
        save_json(CKPT_DIR / "exp22_s2_TS_R09_prfo_done.json", {
            "converged": res["converged"],
            "steps": len(old_hist) + res["steps"],
            "coords_ang": res["coords_ang"].tolist(),
            "E_ha": res["E_ha"],
            "maxF_eV_A": res["maxF_eV_A"],
            "maxF_comp_eV_A": res["maxF_comp_eV_A"],
            "history": old_hist + res["history"],
            "wall_s": round(float(p_done_old.get("wall_s", 0.0)) + res["wall_s"], 2),
        })
        return
    if args.phase == "ts_final":
        # Run final exact def2-SVPD g2/l17 Hessian + dual def2-TZVPD SPs + barriers + board
        ts = run_cannizzaro_ts(stop_after="sp")
        payload["transition_states"]["TS_R09_cannizzaro_OH"] = ts
        save_json(MAIN_OUT, payload)

    if args.phase in ("mgx", "all"):
        mgx = run_mgx(stop_after="sp")
        payload["valleys"]["MGX"] = mgx
        save_json(MAIN_OUT, payload)

    if args.phase in ("ts", "all"):
        ts = run_cannizzaro_ts(stop_after="sp")
        payload["transition_states"]["TS_R09_cannizzaro_OH"] = ts
        save_json(MAIN_OUT, payload)

    payload["total_wall_s"] = round(time.time() - t_all, 2)
    save_json(MAIN_OUT, payload)

    # Build compact expert board digest
    mgx_d = payload["valleys"].get("MGX")
    ts_d = payload["transition_states"].get("TS_R09_cannizzaro_OH")
    board: Dict[str, Any] = {
        "schema_version": "1.0",
        "expert_id": "prebiotic_tar_chemist_sme3d",
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 2,
        "rung": 4,
        "artifact_main": "results/rung4_self_copying_loop/exp22_s2_mgx_and_cannizzaro.json",
        "script": "src/exp22_s2_mgx_and_cannizzaro.py",
        "diffuse_anion_policy_verified": True,
        "non_diffuse_anion_energies_used": 0,
        "mgx_summary": None,
        "ts_r09_summary": None,
        "declared_limitations": [
            "TS_R09_cannizzaro_OH IRC verification deferred (imag_mode_cart saved in pure JSON for follow-up IRC).",
            "Bare-anion continuum IEF-PCM lacks explicit first-shell water H-bonds (note ~7-11 pKa shift on absolute bare-anion thermodynamics; hydride transfer is charge-conserved q=-1 -> q=-1).",
            "Only the anti O1/O3 conformer of TS_R09_cannizzaro_OH was explored; syn/cyclic H-bonded conformer remains unchecked.",
        ],
    }
    if mgx_d:
        board["mgx_summary"] = {
            "verified_n_imag_0": bool(mgx_d["n_imag"] == 0),
            "n_imag": mgx_d["n_imag"],
            "basis_opt": mgx_d["basis_opt"],
            "basis_sp": mgx_d["basis_sp_primary"],
            "E_tzvp_eps78p4_ha": mgx_d["E_tzvp_ha"],
            "E_tzvp_eps60p9_ha": mgx_d["E_tzvp_eps60p9_ha"],
            "G_tzvp_298K_1M_qrrho_ha": mgx_d["thermo_298K_qrrho"]["G_tzvp_1M_sigma_ideal_ha"],
            "G_tzvp_353K_eps60p9_1M_qrrho_ha": mgx_d["thermo_353K_qrrho"]["G_tzvp_eps60p9_1M_sigma_ideal_ha"],
            "dipole_com_debye": mgx_d["dipole_com_debye"],
            "max_force_eV_A": mgx_d["max_force_eV_A"],
            "wall_s": mgx_d["total_wall_s"],
        }
    if ts_d:
        bar = ts_d["barriers_vs_s4_valleys"]
        board["ts_r09_summary"] = {
            "ts_verified": ts_d["ts_verified"],
            "irc_verified": ts_d["irc_verified"],
            "opt_converged": ts_d["opt_converged"],
            "max_force_eV_A": ts_d["max_force_eV_A"],
            "basis_opt": ts_d["basis_opt"],
            "basis_sp": ts_d["basis_sp_primary"],
            "n_imag": ts_d["n_imag"],
            "nu_imag_cm1": ts_d["nu_imag_cm1"],
            "hydride_shuttle_verified": ts_d["hydride_diagnostics"]["is_hydride_shuttle"],
            "C1_Ht_A": ts_d["hydride_diagnostics"]["C1_Ht_dist_A"],
            "C2_Ht_A": ts_d["hydride_diagnostics"]["C2_Ht_dist_A"],
            "O1_O3_A": ts_d["hydride_diagnostics"]["O1_O3_dist_A"],
            "E_tzvpd_eps78p4_ha": ts_d["E_tzvpd_ha"],
            "E_tzvpd_eps60p9_ha": ts_d["E_tzvpd_eps60p9_ha"],
            "dG_fwd_298K_1M_qrrho_kcal_mol": bar.get("dG_fwd_298K_1M_qrrho_kcal_mol"),
            "dG_rev_298K_1M_qrrho_kcal_mol": bar.get("dG_rev_298K_1M_qrrho_kcal_mol"),
            "dG_fwd_353K_1M_qrrho_eps60p9_kcal_mol": bar.get("dG_fwd_353K_1M_qrrho_eps60p9_kcal_mol"),
            "eps_shift_353K_kcal_mol": bar.get("eps_shift_353K_60p9_minus_78p4_kcal_mol"),
            "kinetics": bar.get("kinetics"),
            "wall_s": ts_d["total_wall_s"],
        }
    save_json(BOARD_OUT, board)
    log(f"[DONE] Wrote {MAIN_OUT} and {BOARD_OUT} (total {payload['total_wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
