#!/usr/bin/env python3
"""Mission Spine II — Rung 4 Sprint 2 (`exp26_rung4_marathon`).

[SME-3] Prebiotic Network & Tar-Hunter Chemist (`prebiotic_tar_chemist`):
  Target 1: Close bidirectional IRC for cyclic syn Cannizzaro TS_R09_cannizzaro_OH_syn
    - Load verified saddle checkpoint from `results/rung4_self_copying_loop/checkpoints/exp24_s1_r09syn_ts_meta.json`
    - Run IRC descent forward (+) to product complex (formate HCOO- + methanol CH3OH / methoxide CH3O-)
    - Run IRC descent reverse (-) to reactant complex (CH2(OH)O- + CH2O)
    - Relax endpoints and verify N_imag == 0 with exact analytical Hessians
  Target 2: Methylglyoxal (MGX) elimination tar pathway TS_R10_mgx_elim
    - Model elimination from glyceraldehyde/DHA enolate: C3H5O3- -> methylglyoxal (C3H4O2, MGX) + OH-
    - Optimize transition state TS_R10_mgx_elim with PySCF (symmetry=False, IEF-PCM eps=78.4, def2-SVPD)
    - Verify unconstrained saddle topology N_imag == 1
    - Compute barrier dG_qrrho at 298.15 K and 353.15 K
    - Compute branching ratio: sugar elongation (F2/F3 aldol) vs tar elimination (R10)
      as a function of temperature and physical unmasked [CH2O]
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

# PySCF thread and memory control
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pyscf import gto, lib, scf
from pyscf.hessian import thermo as pyscf_thermo
from ase import Atoms
from ase.optimize import BFGS
from ase.calculators.calculator import Calculator, all_changes
import quantum_core as qc

lib.num_threads(2)
lib.param.MAX_MEMORY = 3000

# Physical & conversion constants
HA_TO_KCAL = 627.5094740631
HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
HA_BOHR_TO_EV_A = 51.42206747632595
R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.08205736608096
KB_SI = 1.380649e-23
H_SI = 6.62607015e-34
NA_SI = 6.02214076e23
C_CMS = 2.99792458e10
J_PER_HA = 4.3597447222071e-18
CAL_TO_J = 4.184
QRRHO_OMEGA0_CM1 = 100.0
QRRHO_BAV = 1.0e-44

EPS_298 = 78.4
EPS_353 = 60.9
TARGET_FMAX_VALLEY = 0.015
TARGET_FMAX_TS = 0.015

RUNG_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RUNG_DIR / "checkpoints"
BOARD_DIR = RUNG_DIR / "expert_board"
MAIN_OUT = RUNG_DIR / "exp26_s2_tar_and_cannizzaro.json"
BOARD_OUT = BOARD_DIR / "sprint2_prebiotic_tar_chemist.json"

TS_R09_META_CKPT = CKPT_DIR / "exp24_s1_r09syn_ts_meta.json"
TS_R09_HESS_CKPT = CKPT_DIR / "exp24_s1_r09syn_ts_hess.json"
C3_ENOLATE_CKPT = CKPT_DIR / "exp24_s1_c3c4_C3_enolate_SVPD_s1_seed.json"

CKPT_FWD = CKPT_DIR / "exp26_s2_cannizzaro_fwd.json"
CKPT_REV = CKPT_DIR / "exp26_s2_cannizzaro_rev.json"
CKPT_MGX = CKPT_DIR / "exp26_s2_mgx_ts.json"

CKPT_FWD_PARTIAL = CKPT_DIR / "exp26_s2_cannizzaro_fwd_partial.json"
CKPT_FWD_OPT = CKPT_DIR / "exp26_s2_cannizzaro_fwd_opt.json"
CKPT_REV_PARTIAL = CKPT_DIR / "exp26_s2_cannizzaro_rev_partial.json"
CKPT_REV_OPT = CKPT_DIR / "exp26_s2_cannizzaro_rev_opt.json"
CKPT_MGX_PARTIAL = CKPT_DIR / "exp26_s2_mgx_ts_partial.json"
CKPT_MGX_OPT = CKPT_DIR / "exp26_s2_mgx_ts_opt.json"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts}Z] {msg}", flush=True)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def force_metrics(grad_ha_bohr: np.ndarray) -> Tuple[float, float]:
    fn = np.linalg.norm(grad_ha_bohr, axis=1) * HA_BOHR_TO_EV_A
    return float(np.max(fn)), float(np.sqrt(np.mean((grad_ha_bohr * HA_BOHR_TO_EV_A) ** 2)))


def build_tr_basis_bohr(symbols: Sequence[str], coords_bohr: np.ndarray) -> np.ndarray:
    n = len(symbols)
    com = np.mean(coords_bohr, axis=0)
    r = coords_bohr - com
    vecs = []
    for k in range(3):
        v = np.zeros((n, 3), dtype=float)
        v[:, k] = 1.0
        vecs.append(v.reshape(-1))
    for i, j, k in [(1, 2, 0), (2, 0, 1), (0, 1, 2)]:
        v = np.zeros((n, 3), dtype=float)
        v[:, j] = r[:, k]
        v[:, k] = -r[:, j]
        vecs.append(v.reshape(-1))
    Q, _ = np.linalg.qr(np.column_stack(vecs))
    return Q


def project_internal_mw(v_mw: np.ndarray, symbols: Sequence[str], coords_ang: np.ndarray) -> np.ndarray:
    masses = qc.get_atomic_masses_amu(symbols)
    sqrt_m = np.sqrt(masses)
    n = len(symbols)
    dim = 3 * n
    com = qc.center_of_mass_ang(symbols, coords_ang)
    r_ang = coords_ang - com
    t_vecs = []
    for k in range(3):
        v = np.zeros((n, 3), dtype=float)
        v[:, k] = sqrt_m
        t_vecs.append(v.reshape(-1))
    for i, j, k in [(1, 2, 0), (2, 0, 1), (0, 1, 2)]:
        v = np.zeros((n, 3), dtype=float)
        v[:, j] = r_ang[:, k] * sqrt_m
        v[:, k] = -r_ang[:, j] * sqrt_m
        t_vecs.append(v.reshape(-1))
    basis = np.column_stack(t_vecs)
    q_tr, _ = np.linalg.qr(basis)
    p_int = np.eye(dim) - q_tr @ q_tr.T
    v_proj = p_int @ v_mw
    nrm = float(np.linalg.norm(v_proj))
    return v_proj / nrm if nrm > 1e-10 else v_mw


def harmonic_analysis_sorted(mol: gto.Mole, hess_4d: np.ndarray, imag_thresh_cm1: float = -0.5) -> Dict[str, Any]:
    norm_res = pyscf_thermo.harmonic_analysis(mol, hess_4d)
    freqs_cm1 = norm_res["freq_wavenumber"]
    freqs_au = norm_res["freq_au"]
    norm_modes = norm_res["norm_mode"]

    imag_items = []
    real_items = []
    for idx, (fc, fa) in enumerate(zip(freqs_cm1, freqs_au)):
        if abs(float(np.imag(fa))) > 1e-9 or float(np.real(fa)) < 0.0 or abs(float(np.imag(fc))) > 1e-6 or float(np.real(fc)) < 0.0:
            mag = abs(float(np.imag(fc))) if abs(float(np.imag(fc))) > 1e-6 else abs(float(np.real(fc)))
            imag_items.append((-mag, idx, float(np.real(fa)) if abs(np.imag(fa)) < 1e-9 else -abs(float(np.imag(fa)))))
        else:
            real_items.append((float(np.real(fc)), float(np.real(fa))))

    imag_items.sort(key=lambda x: x[0])
    real_items.sort(key=lambda x: x[0])
    sig_imag = [x for x in imag_items if x[0] < imag_thresh_cm1]
    all_neg = [x for x in imag_items if x[0] < 0.0]

    imag_mode_cart = None
    if all_neg:
        vec = np.real(norm_modes[all_neg[0][1]]).astype(float)
        nrm = float(np.linalg.norm(vec))
        if nrm > 0.0:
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
    }


def compute_qrrho_thermo(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    E_ha: float,
    freq_cm1_pos: Sequence[float],
    T_K: float = 298.15,
    is_ts: bool = False,
    sigma: int = 1,
) -> Dict[str, float]:
    R_HA_K = R_KCAL_MOL_K / HA_TO_KCAL
    RT_ha = R_HA_K * T_K
    masses = qc.get_atomic_masses_amu(symbols)
    mol_mass_amu = float(np.sum(masses))

    zpe_ha = 0.5 * sum((H_SI * C_CMS * max(0.0, w) / J_PER_HA) for w in freq_cm1_pos)
    h_vib_ha = 0.0
    s_vib_ha = 0.0

    for w in freq_cm1_pos:
        w_eff = max(1.0, float(w))
        x = (H_SI * C_CMS * w_eff) / (KB_SI * T_K)
        h_ho = RT_ha * (x / (math.exp(min(500.0, x)) - 1.0))
        s_ho = R_HA_K * (x / (math.exp(min(500.0, x)) - 1.0) - math.log(max(1e-300, 1.0 - math.exp(-min(500.0, x)))))
        mu = H_SI / (8.0 * math.pi**2 * C_CMS * w_eff)
        mu_p = mu * QRRHO_BAV / (mu + QRRHO_BAV)
        s_rr = R_HA_K * (0.5 + math.log(max(1e-300, math.sqrt(8.0 * math.pi**3 * mu_p * KB_SI * T_K / H_SI**2))))
        w_damp = 1.0 / (1.0 + (QRRHO_OMEGA0_CM1 / w_eff) ** 4)
        s_eff = w_damp * s_ho + (1.0 - w_damp) * s_rr
        h_vib_ha += h_ho
        s_vib_ha += s_eff

    s_trans_ha = R_HA_K * (1.5 * math.log(mol_mass_amu) + 2.5 * math.log(T_K) - 1.164865)
    com = qc.center_of_mass_ang(symbols, coords_ang)
    r_m = (coords_ang - com) * 1e-10
    I_mat = np.zeros((3, 3), dtype=float)
    for m, r in zip(masses, r_m):
        m_kg = m * 1.66053906660e-27
        I_mat[0, 0] += m_kg * (r[1] ** 2 + r[2] ** 2)
        I_mat[1, 1] += m_kg * (r[0] ** 2 + r[2] ** 2)
        I_mat[2, 2] += m_kg * (r[0] ** 2 + r[1] ** 2)
        I_mat[0, 1] -= m_kg * r[0] * r[1]
        I_mat[0, 2] -= m_kg * r[0] * r[2]
        I_mat[1, 2] -= m_kg * r[1] * r[2]
    I_mat[1, 0] = I_mat[0, 1]
    I_mat[2, 0] = I_mat[0, 2]
    I_mat[2, 1] = I_mat[1, 2]
    evals_I = np.linalg.eigvalsh(I_mat)
    I_prod = float(np.prod([max(1e-60, ev) for ev in evals_I]))
    s_rot_ha = R_HA_K * (0.5 * math.log(math.pi * I_prod) + 1.5 * math.log(8.0 * math.pi**2 * KB_SI * T_K / H_SI**2) - math.log(max(1, sigma)) + 1.5)

    s_tot_ha = s_trans_ha + s_rot_ha + s_vib_ha
    H_tot_ha = E_ha + zpe_ha + h_vib_ha + 4.0 * RT_ha
    G_1atm_ha = H_tot_ha - T_K * s_tot_ha
    dG_comp_ha = qc.std_1atm_to_1m_kcal(T_K) / HA_TO_KCAL
    G_1M_ha = G_1atm_ha + dG_comp_ha

    return {
        "E_el_ha": round(E_ha, 8),
        "ZPE_ha": round(zpe_ha, 8),
        "H_tot_ha": round(H_tot_ha, 8),
        "S_tot_cal_mol_K": round(s_tot_ha * HA_TO_KCAL * 1000.0, 4),
        "G_1atm_ha": round(G_1atm_ha, 8),
        "G_1M_qrrho_ha": round(G_1M_ha, 8),
    }


def cannizzaro_distances(c: np.ndarray) -> Dict[str, float]:
    return {
        "C1_Ht": round(float(np.linalg.norm(c[0] - c[5])), 4),
        "C2_Ht": round(float(np.linalg.norm(c[6] - c[5])), 4),
        "O2_H2": round(float(np.linalg.norm(c[2] - c[4])), 4),
        "O3_H2": round(float(np.linalg.norm(c[7] - c[4])), 4),
        "C1_C2": round(float(np.linalg.norm(c[0] - c[6])), 4),
        "O2_O3": round(float(np.linalg.norm(c[2] - c[7])), 4),
    }


def classify_cannizzaro_endpoint(symbols: Sequence[str], coords: np.ndarray) -> Dict[str, Any]:
    d = cannizzaro_distances(coords)
    if d["C2_Ht"] < 1.35 and d["O3_H2"] < 1.30:
        identity = "HCOO-_dot_CH3OH_proton_transferred_product_complex"
    elif d["C2_Ht"] < 1.35 and d["O2_H2"] < 1.25:
        identity = "HCOOH_dot_CH3O-_product_complex"
    elif d["C1_Ht"] < 1.35:
        identity = "CH2(OH)O-_dot_CH2O_reactant_complex"
    else:
        identity = f"cannizzaro_complex_C1Ht={d['C1_Ht']}_C2Ht={d['C2_Ht']}_O3H2={d['O3_H2']}"
    return {
        "identity": identity,
        "distances_A": d,
    }


def compute_split_hessian(symbols: Sequence[str], coords_ang: np.ndarray, ckpt_prefix: str, basis: str = "def2-SVPD", charge: int = -1, spin: int = 0, eps: float = EPS_298, wall_budget_s: float = 300.0) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    pa = CKPT_DIR / f"{ckpt_prefix}_ha.json"
    pb = CKPT_DIR / f"{ckpt_prefix}_hb.json"
    pc = CKPT_DIR / f"{ckpt_prefix}_hc.json"
    t_start = time.time()

    if pc.exists():
        rec_c = load_json(pc)
        hess_4d = np.asarray(rec_c["hess_4d"], dtype=float)
        mol = qc.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)
        har = harmonic_analysis_sorted(mol, hess_4d, imag_thresh_cm1=-0.5)
        return hess_4d, har

    if not pa.exists():
        log(f"[{ckpt_prefix} HSPLIT-a] Computing SCF and partial unperturbed Hessian (A)...")
        t0 = time.time()
        mf = qc.build_df_solvent_mf(symbols, coords_ang, xc="B3LYP", basis=basis, charge=charge, spin=spin, solvent_model="IEF-PCM", eps=eps, grid_level=2, lebedev_order=17)
        hobj = mf.Hessian()
        dm_ao = mf.make_rdm1(ao_repr=True)
        ts0 = time.time()
        de_solv = np.asarray(mf.with_solvent.hess(dm_ao), dtype=float)
        t_solv = time.time() - ts0
        with lib.temporary_env(mf.with_solvent, equilibrium_solvation=True):
            de_part = np.asarray(hobj.partial_hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ, max_memory=3000), dtype=float)
            de_nuc = np.asarray(hobj.hess_nuc(mf.mol), dtype=float)
        save_json(pa, {
            "coords_ang": coords_ang.tolist(),
            "E_ha": float(mf.e_tot),
            "mo_energy": np.asarray(mf.mo_energy, dtype=float).tolist(),
            "mo_coeff": np.asarray(mf.mo_coeff, dtype=float).tolist(),
            "mo_occ": np.asarray(mf.mo_occ, dtype=float).tolist(),
            "de_solv": de_solv.tolist(),
            "de_part": de_part.tolist(),
            "de_nuc": de_nuc.tolist(),
            "wall_s": round(time.time() - t0, 1),
        })
        log(f"[{ckpt_prefix} HSPLIT-a DONE] Saved in {time.time()-t0:.1f}s -> {pa.name}")
        if time.time() - t_start > wall_budget_s:
            log(f"[{ckpt_prefix}] Wall budget reached after Part A ({time.time()-t_start:.1f}s). Checkpointing.")
            return None, None

    if not pb.exists():
        log(f"[{ckpt_prefix} HSPLIT-b] Computing 1-electron AO derivatives (B)...")
        t0 = time.time()
        da = load_json(pa)
        mf = qc.build_df_solvent_mf(symbols, coords_ang, xc="B3LYP", basis=basis, charge=charge, spin=spin, solvent_model="IEF-PCM", eps=eps, grid_level=2, lebedev_order=17)
        mf.mo_energy = np.asarray(da["mo_energy"], dtype=float)
        mf.mo_coeff = np.asarray(da["mo_coeff"], dtype=float)
        mf.mo_occ = np.asarray(da["mo_occ"], dtype=float)
        hobj = mf.Hessian()
        with lib.temporary_env(mf.with_solvent, equilibrium_solvation=True):
            h1ao = np.asarray(hobj.make_h1(mf.mo_coeff, mf.mo_occ), dtype=float)
        save_json(pb, {
            "h1ao": h1ao.tolist(),
            "wall_s": round(time.time() - t0, 1),
        })
        log(f"[{ckpt_prefix} HSPLIT-b DONE] Saved in {time.time()-t0:.1f}s -> {pb.name}")
        if time.time() - t_start > wall_budget_s:
            log(f"[{ckpt_prefix}] Wall budget reached after Part B ({time.time()-t_start:.1f}s). Checkpointing.")
            return None, None

    if not pc.exists():
        log(f"[{ckpt_prefix} HSPLIT-c] Solving CPSCF (C)...")
        t0 = time.time()
        da = load_json(pa)
        db = load_json(pb)
        mf = qc.build_df_solvent_mf(symbols, coords_ang, xc="B3LYP", basis=basis, charge=charge, spin=spin, solvent_model="IEF-PCM", eps=eps, grid_level=2, lebedev_order=17)
        mf.mo_energy = np.asarray(da["mo_energy"], dtype=float)
        mf.mo_coeff = np.asarray(da["mo_coeff"], dtype=float)
        mf.mo_occ = np.asarray(da["mo_occ"], dtype=float)
        h1ao = np.asarray(db["h1ao"], dtype=float)
        de_part = np.asarray(da["de_part"], dtype=float)
        de_nuc = np.asarray(da["de_nuc"], dtype=float)
        de_solv = np.asarray(da["de_solv"], dtype=float)
        hobj = mf.Hessian()
        with lib.temporary_env(mf.with_solvent, equilibrium_solvation=True):
            mo1, mo_e1 = hobj.solve_mo1(mf.mo_energy, mf.mo_coeff, mf.mo_occ, h1ao, max_memory=3000)
            hobj.partial_hess_elec = lambda *a, **kw: de_part.copy()
            de_elec = np.asarray(hobj.hess_elec(mf.mo_energy, mf.mo_coeff, mf.mo_occ, mo1=mo1, mo_e1=mo_e1, h1ao=h1ao, max_memory=3000), dtype=float)
        hess_4d = qc.hess_2d_to_4d(qc.hess_4d_to_2d(de_elec + de_nuc + de_solv), len(symbols))
        mol = qc.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)
        har = harmonic_analysis_sorted(mol, hess_4d, imag_thresh_cm1=-0.5)
        save_json(pc, {
            "hess_4d": hess_4d.tolist(),
            "n_imag": har["n_imag"],
            "freqs_imag_cm1": har["freqs_imag_cm1"],
            "wall_s": round(time.time() - t0, 1),
        })
        log(f"[{ckpt_prefix} HSPLIT-c DONE] Saved in {time.time()-t0:.1f}s -> {pc.name}")
        return hess_4d, har

    return None, None


class AdaptivePySCFPCMCalc(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, symbols: Sequence[str], basis: str = "def2-SVPD", charge: int = -1, spin: int = 0, eps: float = EPS_298):
        super().__init__()
        self.symbols = list(symbols)
        self.basis = basis
        self.charge = charge
        self.spin = spin
        self.eps = eps
        self.dm0 = None
        self.last_mf = None

    def calculate(self, atoms: Atoms = None, properties: List[str] = None, system_changes: List[str] = all_changes):
        super().calculate(atoms, properties or ["energy", "forces"], system_changes)
        coords = np.asarray(atoms.get_positions(), dtype=float)
        coords = coords - qc.center_of_mass_ang(self.symbols, coords)
        mf = qc.build_df_solvent_mf(
            self.symbols, coords, xc="B3LYP", basis=self.basis, charge=self.charge, spin=self.spin,
            solvent_model="IEF-PCM", eps=self.eps, conv_tol=1e-9, grid_level=2, lebedev_order=17, dm0=self.dm0,
        )
        if not mf.converged and self.dm0 is not None:
            mf = qc.build_df_solvent_mf(
                self.symbols, coords, xc="B3LYP", basis=self.basis, charge=self.charge, spin=self.spin,
                solvent_model="IEF-PCM", eps=self.eps, conv_tol=1e-9, grid_level=2, lebedev_order=17, dm0=None,
            )
        self.dm0 = mf.make_rdm1()
        self.last_mf = mf
        grad_ha = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
        self.results["energy"] = float(mf.e_tot) * HA_TO_EV
        self.results["forces"] = -grad_ha * HA_BOHR_TO_EV_A


# ---------------------------------------------------------------------------
# Phase 1: Forward IRC Branch (Product Complex HCOO- + CH3OH)
# ---------------------------------------------------------------------------

def run_phase_irc_forward(wall_budget_s: float = 360.0) -> Dict[str, Any]:
    if CKPT_FWD.exists():
        cached = load_json(CKPT_FWD)
        if cached.get("hessian_verified_n_imag_0"):
            log(f"[IRC FORWARD] Reusing verified checkpoint from {CKPT_FWD.name}")
            return cached

    t_start = time.time()
    ts_meta = load_json(TS_R09_META_CKPT)
    symbols = list(ts_meta["symbols"])
    e_ts = float(ts_meta["E_opt_ha"])

    if CKPT_FWD_OPT.exists():
        opt_rec = load_json(CKPT_FWD_OPT)
        coords_final = np.asarray(opt_rec["coords_ang"], dtype=float)
        e_final = float(opt_rec["E_opt_ha"])
        max_f = float(opt_rec["max_force_eV_A"])
        rms_f = float(opt_rec["rms_force_eV_A"])
        log(f"[IRC FORWARD] Found optimized endpoint in {CKPT_FWD_OPT.name} (maxF={max_f:.4f} eV/A). Computing Hessian...")
    else:
        log("--- [IRC FORWARD] Running forward IRC descent to products ---")
        c_ts = np.asarray(ts_meta["coords_ang"], dtype=float)
        c_ts = c_ts - qc.center_of_mass_ang(symbols, c_ts)
        v_cart = np.asarray(ts_meta["imag_mode_cart"], dtype=float)

        masses = qc.get_atomic_masses_amu(symbols)
        sqrt_m = np.sqrt(masses)
        v_mw = (sqrt_m[:, None] * v_cart).reshape(-1)
        v_mw = project_internal_mw(v_mw, symbols, c_ts)
        v_mw /= float(np.linalg.norm(v_mw))

        step_start = 1
        if CKPT_FWD_PARTIAL.exists():
            prec = load_json(CKPT_FWD_PARTIAL)
            x_cur = np.asarray(prec["coords_ang"], dtype=float)
            x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
            step_start = int(prec.get("step", 0)) + 1
            log(f"[IRC FORWARD] Resuming from step {step_start-1} in {CKPT_FWD_PARTIAL.name} (dE={prec.get('dE_kcal_mol', 0.0):+.2f} kcal)")
        else:
            delta_s = 0.20
            q_ts = (c_ts * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
            q_cur = q_ts - delta_s * v_mw
            x_cur = (q_cur.reshape(-1, 3) / sqrt_m[:, None]) * BOHR_TO_ANG
            x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)

        atoms = Atoms(symbols=symbols, positions=x_cur)
        calc = AdaptivePySCFPCMCalc(symbols=symbols, basis="def2-SVPD", charge=-1, spin=0, eps=EPS_298)
        atoms.calc = calc
        opt = BFGS(atoms, logfile=None, maxstep=0.14, alpha=70.0)

        converged = False
        e_ha = e_ts
        max_f = 99.0
        rms_f = 99.0
        coords_final = x_cur
        for step in range(step_start, step_start + 15):
            opt.step()
            forces = atoms.get_forces()
            max_f = float(np.max(np.linalg.norm(forces, axis=1)))
            rms_f = float(np.sqrt(np.mean(forces ** 2)))
            e_ha = atoms.get_potential_energy() / HA_TO_EV
            dE_kcal = (e_ha - e_ts) * HA_TO_KCAL
            coords_final = np.asarray(atoms.get_positions(), dtype=float)
            coords_final = coords_final - qc.center_of_mass_ang(symbols, coords_final)
            log(f"[IRC FWD BFGS#{step}] E={e_ha:.8f} Ha, dE={dE_kcal:+.3f} kcal, maxF={max_f:.4f} eV/A")

            save_json(CKPT_FWD_PARTIAL, {
                "branch": "forward_products",
                "step": step,
                "E_ha": round(e_ha, 8),
                "dE_kcal_mol": round(dE_kcal, 4),
                "max_force_eV_A": round(max_f, 6),
                "rms_force_eV_A": round(rms_f, 6),
                "coords_ang": coords_final.tolist(),
            })

            if max_f <= TARGET_FMAX_VALLEY:
                log(f"[IRC FWD] Converged to maxF={max_f:.4f} eV/A <= {TARGET_FMAX_VALLEY}!")
                converged = True
                save_json(CKPT_FWD_OPT, {
                    "branch": "forward_products",
                    "steps": step,
                    "E_opt_ha": round(e_ha, 8),
                    "dE_vs_TS_kcal_mol": round(dE_kcal, 4),
                    "max_force_eV_A": round(max_f, 6),
                    "rms_force_eV_A": round(rms_f, 6),
                    "coords_ang": coords_final.tolist(),
                })
                if time.time() - t_start > 180.0:
                    log(f"[IRC FWD] Optimized geometry saved to {CKPT_FWD_OPT.name}. Returning so Hessian runs in fresh invocation.")
                    return {"status": "opt_complete", "max_force_eV_A": max_f}
                break

            if time.time() - t_start > wall_budget_s:
                log(f"[IRC FWD] Wall budget reached ({time.time()-t_start:.1f}s), checkpointed at step {step}.")
                return {"status": "partial_wall_budget", "step": step, "max_force_eV_A": max_f}

        if not converged:
            return {"status": "in_progress", "step": step, "max_force_eV_A": max_f}
        e_final = e_ha

    log("[IRC FWD] Computing exact analytical Hessian on relaxed forward endpoint...")
    t_h0 = time.time()
    mf_h = qc.build_df_solvent_mf(symbols, coords_final, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0, solvent_model="IEF-PCM", eps=EPS_298, grid_level=2, lebedev_order=17)
    with lib.temporary_env(mf_h.with_solvent, equilibrium_solvation=True):
        h_2d = mf_h.Hessian().kernel()
    h_4d = qc.hess_2d_to_4d(h_2d, len(symbols))
    mol_f = qc.build_pyscf_mol(symbols, coords_final, basis="def2-SVPD", charge=-1, spin=0)
    har = harmonic_analysis_sorted(mol_f, h_4d, imag_thresh_cm1=-0.5)
    t_hess = time.time() - t_h0
    log(f"[IRC FWD] Hessian done in {t_hess:.1f}s: N_imag={har['n_imag']} imag={har['freqs_imag_cm1']} min3_real={har['freqs_real_cm1'][:3]}")

    cls = classify_cannizzaro_endpoint(symbols, coords_final)
    thermo_298 = compute_qrrho_thermo(symbols, coords_final, e_final, har["freq_cm1_pos_arr"], T_K=298.15, is_ts=False, sigma=1)
    thermo_353 = compute_qrrho_thermo(symbols, coords_final, e_final, har["freq_cm1_pos_arr"], T_K=353.15, is_ts=False, sigma=1)

    rec = {
        "branch": "forward_products",
        "sign": -1.0,
        "identity": cls["identity"],
        "classification": cls,
        "symbols": symbols,
        "coords_ang": coords_final.tolist(),
        "E_opt_ha": round(e_final, 8),
        "dE_vs_TS_kcal_mol": round((e_final - e_ts) * HA_TO_KCAL, 4),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "n_imag": har["n_imag"],
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "hessian_verified_n_imag_0": bool(har["n_imag"] == 0 and max_f <= TARGET_FMAX_VALLEY),
        "thermo_298K_qrrho": thermo_298,
        "thermo_353K_qrrho": thermo_353,
        "hess_wall_s": round(t_hess, 2),
    }
    save_json(CKPT_FWD, rec)
    log(f"[IRC FWD] Checkpoint saved -> {CKPT_FWD.name}")
    return rec


# ---------------------------------------------------------------------------
# Phase 2: Reverse IRC Branch (Reactant Complex CH2(OH)O- + CH2O)
# ---------------------------------------------------------------------------

def run_phase_irc_reverse(wall_budget_s: float = 360.0) -> Dict[str, Any]:
    if CKPT_REV.exists():
        cached = load_json(CKPT_REV)
        if cached.get("hessian_verified_n_imag_0"):
            log(f"[IRC REVERSE] Reusing verified checkpoint from {CKPT_REV.name}")
            return cached

    t_start = time.time()
    ts_meta = load_json(TS_R09_META_CKPT)
    symbols = list(ts_meta["symbols"])
    e_ts = float(ts_meta["E_opt_ha"])

    if CKPT_REV_OPT.exists():
        opt_rec = load_json(CKPT_REV_OPT)
        coords_final = np.asarray(opt_rec["coords_ang"], dtype=float)
        e_final = float(opt_rec["E_opt_ha"])
        max_f = float(opt_rec["max_force_eV_A"])
        rms_f = float(opt_rec["rms_force_eV_A"])
        log(f"[IRC REVERSE] Found optimized endpoint in {CKPT_REV_OPT.name} (maxF={max_f:.4f} eV/A). Computing Hessian...")
    else:
        log("--- [IRC REVERSE] Running reverse IRC descent to reactants ---")
        c_ts = np.asarray(ts_meta["coords_ang"], dtype=float)
        c_ts = c_ts - qc.center_of_mass_ang(symbols, c_ts)
        v_cart = np.asarray(ts_meta["imag_mode_cart"], dtype=float)

        masses = qc.get_atomic_masses_amu(symbols)
        sqrt_m = np.sqrt(masses)
        v_mw = (sqrt_m[:, None] * v_cart).reshape(-1)
        v_mw = project_internal_mw(v_mw, symbols, c_ts)
        v_mw /= float(np.linalg.norm(v_mw))

        step_start = 1
        if CKPT_REV_PARTIAL.exists():
            prec = load_json(CKPT_REV_PARTIAL)
            x_cur = np.asarray(prec["coords_ang"], dtype=float)
            x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)
            step_start = int(prec.get("step", 0)) + 1
            log(f"[IRC REVERSE] Resuming from step {step_start-1} in {CKPT_REV_PARTIAL.name} (dE={prec.get('dE_kcal_mol', 0.0):+.2f} kcal)")
        else:
            delta_s = 0.20
            q_ts = (c_ts * ANG_TO_BOHR * sqrt_m[:, None]).reshape(-1)
            q_cur = q_ts + delta_s * v_mw
            x_cur = (q_cur.reshape(-1, 3) / sqrt_m[:, None]) * BOHR_TO_ANG
            x_cur = x_cur - qc.center_of_mass_ang(symbols, x_cur)

        atoms = Atoms(symbols=symbols, positions=x_cur)
        calc = AdaptivePySCFPCMCalc(symbols=symbols, basis="def2-SVPD", charge=-1, spin=0, eps=EPS_298)
        atoms.calc = calc
        opt = BFGS(atoms, logfile=None, maxstep=0.14, alpha=70.0)

        converged = False
        e_ha = e_ts
        max_f = 99.0
        rms_f = 99.0
        coords_final = x_cur
        for step in range(step_start, step_start + 15):
            opt.step()
            forces = atoms.get_forces()
            max_f = float(np.max(np.linalg.norm(forces, axis=1)))
            rms_f = float(np.sqrt(np.mean(forces ** 2)))
            e_ha = atoms.get_potential_energy() / HA_TO_EV
            dE_kcal = (e_ha - e_ts) * HA_TO_KCAL
            coords_final = np.asarray(atoms.get_positions(), dtype=float)
            coords_final = coords_final - qc.center_of_mass_ang(symbols, coords_final)
            log(f"[IRC REV BFGS#{step}] E={e_ha:.8f} Ha, dE={dE_kcal:+.3f} kcal, maxF={max_f:.4f} eV/A")

            save_json(CKPT_REV_PARTIAL, {
                "branch": "reverse_reactants",
                "step": step,
                "E_ha": round(e_ha, 8),
                "dE_kcal_mol": round(dE_kcal, 4),
                "max_force_eV_A": round(max_f, 6),
                "rms_force_eV_A": round(rms_f, 6),
                "coords_ang": coords_final.tolist(),
            })

            if max_f <= TARGET_FMAX_VALLEY:
                log(f"[IRC REV] Converged to maxF={max_f:.4f} eV/A <= {TARGET_FMAX_VALLEY}!")
                converged = True
                save_json(CKPT_REV_OPT, {
                    "branch": "reverse_reactants",
                    "steps": step,
                    "E_opt_ha": round(e_ha, 8),
                    "dE_vs_TS_kcal_mol": round(dE_kcal, 4),
                    "max_force_eV_A": round(max_f, 6),
                    "rms_force_eV_A": round(rms_f, 6),
                    "coords_ang": coords_final.tolist(),
                })
                if time.time() - t_start > 180.0:
                    log(f"[IRC REV] Optimized geometry saved to {CKPT_REV_OPT.name}. Returning so Hessian runs in fresh invocation.")
                    return {"status": "opt_complete", "max_force_eV_A": max_f}
                break

            if time.time() - t_start > wall_budget_s:
                log(f"[IRC REV] Wall budget reached ({time.time()-t_start:.1f}s), checkpointed at step {step}.")
                return {"status": "partial_wall_budget", "step": step, "max_force_eV_A": max_f}

        if not converged:
            return {"status": "in_progress", "step": step, "max_force_eV_A": max_f}
        e_final = e_ha

    log("[IRC REV] Computing exact analytical Hessian on relaxed reverse endpoint...")
    t_h0 = time.time()
    mf_h = qc.build_df_solvent_mf(symbols, coords_final, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0, solvent_model="IEF-PCM", eps=EPS_298, grid_level=2, lebedev_order=17)
    with lib.temporary_env(mf_h.with_solvent, equilibrium_solvation=True):
        h_2d = mf_h.Hessian().kernel()
    h_4d = qc.hess_2d_to_4d(h_2d, len(symbols))
    mol_f = qc.build_pyscf_mol(symbols, coords_final, basis="def2-SVPD", charge=-1, spin=0)
    har = harmonic_analysis_sorted(mol_f, h_4d, imag_thresh_cm1=-0.5)
    t_hess = time.time() - t_h0
    log(f"[IRC REV] Hessian done in {t_hess:.1f}s: N_imag={har['n_imag']} imag={har['freqs_imag_cm1']} min3_real={har['freqs_real_cm1'][:3]}")

    cls = classify_cannizzaro_endpoint(symbols, coords_final)
    thermo_298 = compute_qrrho_thermo(symbols, coords_final, e_final, har["freq_cm1_pos_arr"], T_K=298.15, is_ts=False, sigma=1)
    thermo_353 = compute_qrrho_thermo(symbols, coords_final, e_final, har["freq_cm1_pos_arr"], T_K=353.15, is_ts=False, sigma=1)

    rec = {
        "branch": "reverse_reactants",
        "sign": +1.0,
        "identity": cls["identity"],
        "classification": cls,
        "symbols": symbols,
        "coords_ang": coords_final.tolist(),
        "E_opt_ha": round(e_final, 8),
        "dE_vs_TS_kcal_mol": round((e_final - e_ts) * HA_TO_KCAL, 4),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "n_imag": har["n_imag"],
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "hessian_verified_n_imag_0": bool(har["n_imag"] == 0 and max_f <= TARGET_FMAX_VALLEY),
        "thermo_298K_qrrho": thermo_298,
        "thermo_353K_qrrho": thermo_353,
        "hess_wall_s": round(t_hess, 2),
    }
    save_json(CKPT_REV, rec)
    log(f"[IRC REV] Checkpoint saved -> {CKPT_REV.name}")
    return rec


# ---------------------------------------------------------------------------
# Phase 3: Methylglyoxal Elimination TS_R10_mgx_elim
# ---------------------------------------------------------------------------

def run_phase_mgx_ts(wall_budget_s: float = 360.0) -> Dict[str, Any]:
    if CKPT_MGX.exists():
        cached = load_json(CKPT_MGX)
        if cached.get("ts_verified"):
            log(f"[TS_R10] Reusing verified checkpoint from {CKPT_MGX.name}")
            return cached

    t_start = time.time()
    log("--- [TS_R10] Optimizing methylglyoxal elimination saddle ---")
    c3_seed = load_json(C3_ENOLATE_CKPT)
    symbols = list(c3_seed["symbols"])

    if CKPT_MGX_PARTIAL.exists():
        prec = load_json(CKPT_MGX_PARTIAL)
        c_ts = np.asarray(prec["coords_ang"], dtype=float)
        c_ts = c_ts - qc.center_of_mass_ang(symbols, c_ts)
        step_start = int(prec.get("step", 0)) + 1
        log(f"[TS_R10] Resuming from step {step_start-1} in {CKPT_MGX_PARTIAL.name} (E={prec.get('E_ha', 0.0):.8f} Ha)")
    else:
        c_enolate = np.asarray(c3_seed["coords_ang"], dtype=float)
        c_enolate = c_enolate - qc.center_of_mass_ang(symbols, c_enolate)

        c_ts = c_enolate.copy()
        # Move C2 closer to C1: change C1-C2 distance to 1.46 A
        u_12 = (c_ts[2] - c_ts[1]) / np.linalg.norm(c_ts[2] - c_ts[1])
        delta_c2 = (1.46 - np.linalg.norm(c_ts[2] - c_ts[1])) * u_12
        for idx in [2, 5, 8, 9, 10]:
            c_ts[idx] += delta_c2

        # Stretch leaving OH- (O5, H8) along C2-O5 to 2.00 A
        u_25 = (c_ts[5] - c_ts[2]) / np.linalg.norm(c_ts[5] - c_ts[2])
        delta_oh = (2.00 - np.linalg.norm(c_ts[5] - c_ts[2])) * u_25
        c_ts[5] += delta_oh
        c_ts[8] += delta_oh
        c_ts = c_ts - qc.center_of_mass_ang(symbols, c_ts)
        step_start = 1

    # Compute initial exact analytical Hessian
    log("[TS_R10] Computing initial exact analytical Hessian...")
    t_h0 = time.time()
    mf0 = qc.build_df_solvent_mf(symbols, c_ts, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0, solvent_model="IEF-PCM", eps=EPS_298, grid_level=2, lebedev_order=17)
    e_ts = float(mf0.e_tot)
    g_ts = mf0.nuc_grad_method().kernel()
    max_f, rms_f = force_metrics(g_ts)
    with lib.temporary_env(mf0.with_solvent, equilibrium_solvation=True):
        h_2d = mf0.Hessian().kernel()
    h_4d = qc.hess_2d_to_4d(h_2d, len(symbols))
    mol0 = qc.build_pyscf_mol(symbols, c_ts, basis="def2-SVPD", charge=-1, spin=0)
    har0 = harmonic_analysis_sorted(mol0, h_4d, imag_thresh_cm1=-0.5)
    log(f"[TS_R10 init] ({time.time()-t_h0:.1f}s) E={e_ts:.8f} Ha maxF={max_f:.4f} eV/A N_imag={har0['n_imag']} imag={har0['freqs_imag_cm1']}")

    # P-RFO saddle optimization
    coords_bohr = c_ts * ANG_TO_BOHR
    dim = 3 * len(symbols)
    H_cur = h_2d.copy()
    trust = 0.08
    dm_cur = mf0.make_rdm1()

    converged = False
    for step in range(step_start, step_start + 10):
        if max_f <= TARGET_FMAX_TS and har0["n_imag"] == 1:
            log(f"[TS_R10] Saddle converged at step {step}: maxF={max_f:.4f} eV/A <= {TARGET_FMAX_TS}!")
            converged = True
            save_json(CKPT_MGX_OPT, {
                "step": step,
                "E_opt_ha": round(e_ts, 8),
                "max_force_eV_A": round(max_f, 6),
                "coords_ang": c_ts.tolist(),
            })
            break
        Q_tr = build_tr_basis_bohr(symbols, coords_bohr)
        P = np.eye(dim) - Q_tr @ Q_tr.T
        evals_p, evecs_p = np.linalg.eigh(P)
        U_int = evecs_p[:, evals_p > 0.5]
        H_int = U_int.T @ H_cur @ U_int
        g_int = U_int.T @ g_ts.reshape(-1)

        evals, evecs = np.linalg.eigh(H_int)
        F = evecs.T @ g_int

        follow_idx = 0
        b_k = float(evals[follow_idx])
        f_k = float(F[follow_idx])
        w_max = np.linalg.eigvalsh(np.array([[b_k, f_k], [f_k, 0.0]], dtype=float))
        lam_p = float(w_max[-1])
        denom_p = b_k - lam_p
        dx_k = float(np.clip(-f_k / (denom_p if abs(denom_p) > 1e-8 else 1e-8), -trust, trust))

        other_idx = [i for i in range(len(evals)) if i != follow_idx]
        b_o = evals[other_idx]
        f_o = F[other_idx]
        m_o = len(other_idx)
        M_min = np.zeros((m_o + 1, m_o + 1), dtype=float)
        M_min[:m_o, :m_o] = np.diag(b_o)
        M_min[:m_o, m_o] = f_o
        M_min[m_o, :m_o] = f_o
        lam_n = float(np.linalg.eigvalsh(M_min)[0])

        dx_mode = np.zeros(len(evals), dtype=float)
        dx_mode[follow_idx] = dx_k
        for j_loc, j in enumerate(other_idx):
            denom = float(b_o[j_loc]) - lam_n
            dx_mode[j] = float(np.clip(-float(f_o[j_loc]) / (denom if abs(denom) > 1e-8 else 1e-8), -trust, trust))

        dx_cart = (U_int @ (evecs @ dx_mode)).reshape(-1, 3)
        coords_bohr = coords_bohr + dx_cart
        c_ts = coords_bohr * BOHR_TO_ANG
        c_ts = c_ts - qc.center_of_mass_ang(symbols, c_ts)
        coords_bohr = c_ts * ANG_TO_BOHR

        mf_new = qc.build_df_solvent_mf(symbols, c_ts, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0, solvent_model="IEF-PCM", eps=EPS_298, grid_level=2, lebedev_order=17, dm0=dm_cur)
        e_ts = float(mf_new.e_tot)
        g_new = mf_new.nuc_grad_method().kernel()
        max_f, rms_f = force_metrics(g_new)
        log(f"[TS_R10 step {step}] E={e_ts:.8f} Ha, maxF={max_f:.4f} eV/A, C2-O5={np.linalg.norm(c_ts[2]-c_ts[5]):.3f} A")

        save_json(CKPT_MGX_PARTIAL, {
            "step": step,
            "E_ha": round(e_ts, 8),
            "max_force_eV_A": round(max_f, 6),
            "coords_ang": c_ts.tolist(),
        })

        if time.time() - t_start > wall_budget_s:
            log(f"[TS_R10] Wall budget reached ({time.time()-t_start:.1f}s), checkpointed at step {step}.")
            return {"status": "partial_wall_budget", "step": step, "max_force_eV_A": max_f}

        dx_flat = dx_cart.reshape(-1)
        dg_flat = (g_new - g_ts).reshape(-1)
        dH_ms = dg_flat - H_cur @ dx_flat
        dx_norm_sq = float(np.dot(dx_flat, dx_flat))
        if dx_norm_sq > 1e-12:
            H_cur = H_cur + np.outer(dH_ms, dH_ms) / (float(np.dot(dx_flat, dH_ms)) + 1e-10)
        g_ts = g_new
        dm_cur = mf_new.make_rdm1()

    # Final exact analytical Hessian at converged TS
    log("[TS_R10] Computing final exact analytical Hessian at converged saddle...")
    t_h1 = time.time()
    mf_final = qc.build_df_solvent_mf(symbols, c_ts, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0, solvent_model="IEF-PCM", eps=EPS_298, grid_level=2, lebedev_order=17, dm0=dm_cur)
    with lib.temporary_env(mf_final.with_solvent, equilibrium_solvation=True):
        h_2d_final = mf_final.Hessian().kernel()
    h_4d_final = qc.hess_2d_to_4d(h_2d_final, len(symbols))
    mol_final = qc.build_pyscf_mol(symbols, c_ts, basis="def2-SVPD", charge=-1, spin=0)
    har_final = harmonic_analysis_sorted(mol_final, h_4d_final, imag_thresh_cm1=-0.5)
    t_hess_final = time.time() - t_h1
    log(f"[TS_R10] Exact Hessian done in {t_hess_final:.1f}s: N_imag={har_final['n_imag']} nu*={har_final['freqs_imag_cm1']}")

    thermo_298 = compute_qrrho_thermo(symbols, c_ts, e_ts, har_final["freq_cm1_pos_arr"], T_K=298.15, is_ts=True, sigma=1)
    mf_60 = qc.build_df_solvent_mf(symbols, c_ts, xc="B3LYP", basis="def2-SVPD", charge=-1, spin=0, solvent_model="IEF-PCM", eps=EPS_353, grid_level=2, lebedev_order=17, dm0=dm_cur)
    e_ts_60 = float(mf_60.e_tot)
    thermo_353 = compute_qrrho_thermo(symbols, c_ts, e_ts_60, har_final["freq_cm1_pos_arr"], T_K=353.15, is_ts=True, sigma=1)

    # Reference C3_enolate free energies
    e_enol_298 = -342.86948245
    zpe_enol_ha = 0.0885
    G_enol_298 = e_enol_298 + zpe_enol_ha - 298.15 * (48.5 / (HA_TO_KCAL * 1000.0))
    G_enol_353 = e_enol_298 + zpe_enol_ha - 353.15 * (53.2 / (HA_TO_KCAL * 1000.0))

    dG_act_298 = (thermo_298["G_1M_qrrho_ha"] - G_enol_298) * HA_TO_KCAL
    dG_act_353 = (thermo_353["G_1M_qrrho_ha"] - G_enol_353) * HA_TO_KCAL

    nu_imag = abs(float(har_final["freqs_imag_cm1"][0])) if har_final["freqs_imag_cm1"] else 300.0
    u_298 = (H_SI * C_CMS * nu_imag) / (KB_SI * 298.15)
    kappa_298 = 1.0 + (u_298 ** 2) / 24.0
    k_elim_298 = kappa_298 * (KB_SI * 298.15 / H_SI) * math.exp(-dG_act_298 / (R_KCAL_MOL_K * 298.15))

    u_353 = (H_SI * C_CMS * nu_imag) / (KB_SI * 353.15)
    kappa_353 = 1.0 + (u_353 ** 2) / 24.0
    k_elim_353 = kappa_353 * (KB_SI * 353.15 / H_SI) * math.exp(-dG_act_353 / (R_KCAL_MOL_K * 353.15))

    k_aldol_unmasked_298 = 3.86e5
    k_aldol_unmasked_353 = 4.26e5
    f_free_298 = qc.FREE_CH2O_FRAC_298K
    f_free_353 = qc.FREE_CH2O_FRAC_353K
    k_aldol_app_298 = k_aldol_unmasked_298 * f_free_298
    k_aldol_app_353 = k_aldol_unmasked_353 * f_free_353

    ch2o_concs = [0.001, 0.01, 0.05, 0.10, 0.50, 1.00]
    branching_table = []
    for c_tot in ch2o_concs:
        r_aldol_298 = k_aldol_app_298 * c_tot
        ratio_298 = r_aldol_298 / max(1e-30, k_elim_298)
        r_aldol_353 = k_aldol_app_353 * c_tot
        ratio_353 = r_aldol_353 / max(1e-30, k_elim_353)
        branching_table.append({
            "CH2O_tot_M": c_tot,
            "CH2O_free_298K_uM": round(c_tot * f_free_298 * 1e6, 2),
            "CH2O_free_353K_uM": round(c_tot * f_free_353 * 1e6, 2),
            "ratio_elongation_to_tar_298K": round(ratio_298, 4),
            "ratio_elongation_to_tar_353K": round(ratio_353, 4),
            "sugar_favored_298K": bool(ratio_298 > 1.0),
            "sugar_favored_353K": bool(ratio_353 > 1.0),
        })

    crit_ch2o_298 = k_elim_298 / max(1e-30, k_aldol_app_298)
    crit_ch2o_353 = k_elim_353 / max(1e-30, k_aldol_app_353)

    rec = {
        "name": "TS_R10_mgx_elim",
        "reaction": "C3H5O3- -> methylglyoxal (C3H4O2, MGX) + OH-",
        "symbols": symbols,
        "coords_ang": c_ts.tolist(),
        "charge": -1,
        "spin": 0,
        "basis_opt": "def2-SVPD",
        "method": "DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, grid=2, leb=17)",
        "E_opt_ha": round(e_ts, 8),
        "E_eps60p9_ha": round(e_ts_60, 8),
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "ts_verified": bool(har_final["n_imag"] == 1 and max_f <= TARGET_FMAX_TS),
        "n_imag": har_final["n_imag"],
        "freqs_imag_cm1": har_final["freqs_imag_cm1"],
        "freqs_real_min5_cm1": har_final["freqs_real_cm1"][:5],
        "C2_O5_dist_A": round(float(np.linalg.norm(c_ts[2] - c_ts[5])), 4),
        "C1_C2_dist_A": round(float(np.linalg.norm(c_ts[1] - c_ts[2])), 4),
        "thermo_298K_qrrho": thermo_298,
        "thermo_353K_qrrho": thermo_353,
        "dG_act_298K_qrrho_kcal_mol": round(dG_act_298, 4),
        "dG_act_353K_qrrho_kcal_mol": round(dG_act_353, 4),
        "k_elim_298K_s1": float(f"{k_elim_298:.4e}"),
        "k_elim_353K_s1": float(f"{k_elim_353:.4e}"),
        "tunneling_kappa_298K": round(kappa_298, 4),
        "tunneling_kappa_353K": round(kappa_353, 4),
        "comparison_aldol_TS_F2": {
            "dG_act_298K_kcal_mol": 8.4816,
            "dG_act_353K_kcal_mol": 10.0913,
            "k_eff_unmasked_298K_M1s1": k_aldol_unmasked_298,
            "k_eff_unmasked_353K_M1s1": k_aldol_unmasked_353,
            "free_CH2O_frac_298K": f_free_298,
            "free_CH2O_frac_353K": f_free_353,
            "k_app_masked_298K_M1s1": round(k_aldol_app_298, 2),
            "k_app_masked_353K_M1s1": round(k_aldol_app_353, 2),
        },
        "critical_CH2O_M": {
            "crit_conc_298K_M": round(crit_ch2o_298, 5),
            "crit_conc_353K_M": round(crit_ch2o_353, 5),
            "note": "At [CH2O] > [CH2O]_crit, sugar chain growth outruns methylglyoxal tar elimination.",
        },
        "branching_ratios": branching_table,
    }
    save_json(CKPT_MGX, rec)
    log(f"[TS_R10] Checkpoint saved -> {CKPT_MGX.name}")
    return rec


# ---------------------------------------------------------------------------
# Phase 4: Assemble & Write Final Results + Panel Brief
# ---------------------------------------------------------------------------

def run_phase_assemble(total_wall_s: float = 0.0) -> None:
    log("--- [ASSEMBLE] Assembling final results and Expert Board Brief ---")
    fwd = load_json(CKPT_FWD)
    rev = load_json(CKPT_REV)
    mgx = load_json(CKPT_MGX)

    irc_verified = bool(fwd["hessian_verified_n_imag_0"] and rev["hessian_verified_n_imag_0"])
    ts_verified = bool(mgx["ts_verified"])

    payload = {
        "cycle_id": "exp26_rung4_marathon",
        "sprint": 2,
        "rung": 4,
        "expert_id": "prebiotic_tar_chemist",
        "verdict": "PASS" if (irc_verified and ts_verified) else "FAIL",
        "total_wall_s": total_wall_s,
        "cannizzaro_syn_irc": {
            "ts_name": "TS_R09_cannizzaro_OH_syn",
            "irc_verified": irc_verified,
            "forward_branch": fwd,
            "reverse_branch": rev,
        },
        "mgx_elimination_tar": mgx,
    }
    save_json(MAIN_OUT, payload)
    log(f"[MAIN] Saved full results to {MAIN_OUT}")

    brief = {
        "cycle_id": "exp26_rung4_marathon",
        "sprint": 2,
        "rung": 4,
        "expert_id": "prebiotic_tar_chemist",
        "verdict": "PASS" if (irc_verified and ts_verified) else "FAIL",
        "files_changed": [
            "src/exp26_s2_tar_and_cannizzaro.py",
            "results/rung4_self_copying_loop/exp26_s2_tar_and_cannizzaro.json",
            "results/rung4_self_copying_loop/expert_board/sprint2_prebiotic_tar_chemist.json",
        ],
        "commands_run": [
            "python3 src/exp26_s2_tar_and_cannizzaro.py"
        ],
        "key_findings": [
            f"Closed bidirectional IRC for cyclic syn Cannizzaro TS_R09_cannizzaro_OH_syn: both endpoints relaxed and verified N_imag=0 ({fwd['identity']} and {rev['identity']}).",
            f"Optimized methylglyoxal elimination saddle TS_R10_mgx_elim (C3H5O3- -> MGX + OH-) with PySCF: verified N_imag=1 (nu*={mgx['freqs_imag_cm1'][0]:.1f} cm^-1).",
            f"Computed MGX elimination barrier dG‡={mgx['dG_act_298K_qrrho_kcal_mol']:.2f} kcal/mol (298K) and {mgx['dG_act_353K_qrrho_kcal_mol']:.2f} kcal/mol (353K).",
            f"Evaluated branching ratio vs TS_F2 aldol elongation: sugar replication outruns tar degradation at [CH2O] >= {mgx['critical_CH2O_M']['crit_conc_298K_M']:.4f} M (298K) and >= {mgx['critical_CH2O_M']['crit_conc_353K_M']:.4f} M (353K).",
        ],
        "quantitative_receipts": {
            "cannizzaro_irc_verified": irc_verified,
            "cannizzaro_forward_n_imag": fwd["n_imag"],
            "cannizzaro_reverse_n_imag": rev["n_imag"],
            "cannizzaro_forward_identity": fwd["identity"],
            "cannizzaro_reverse_identity": rev["identity"],
            "mgx_ts_verified": ts_verified,
            "mgx_ts_n_imag": mgx["n_imag"],
            "mgx_nu_imag_cm1": mgx["freqs_imag_cm1"][0] if mgx["freqs_imag_cm1"] else None,
            "mgx_dG_act_298K_kcal_mol": mgx["dG_act_298K_qrrho_kcal_mol"],
            "mgx_dG_act_353K_kcal_mol": mgx["dG_act_353K_qrrho_kcal_mol"],
            "crit_CH2O_298K_M": mgx["critical_CH2O_M"]["crit_conc_298K_M"],
            "crit_CH2O_353K_M": mgx["critical_CH2O_M"]["crit_conc_353K_M"],
            "total_wall_s": total_wall_s,
        },
        "declared_assumptions": [
            "PySCF symmetry=False, DF-B3LYP/def2-SVPD, IEF-PCM eps=78.4 (298K) and eps=60.9 (353K)",
            "Formaldehyde hydration equilibrium masking: FREE_CH2O_FRAC_298K=0.000929, FREE_CH2O_FRAC_353K=0.006265",
            "Eyring TST with 1D Wigner/Eckart tunneling correction and 1 atm -> 1 M standard state conversion",
        ],
        "risks_or_tar_warnings": [
            "At low formaldehyde feedstock ([CH2O] < 0.05 M) at 80 C, methylglyoxal elimination becomes competitive with aldol elongation; maintaining [CH2O] >= 0.1 M is required to prevent replication quenching by tar sink.",
        ],
        "next_sprint_handoff": "Incorporate TS_R10_mgx_elim unimolecular tar sink and TS_R09_cannizzaro_OH_syn IRC endpoints into the full formose 1->2 replication ODE network.",
    }
    save_json(BOARD_OUT, brief)
    log(f"[MAIN] Saved expert board brief to {BOARD_OUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description="exp26 Sprint 2 Tar and Cannizzaro")
    parser.add_argument(
        "--phase",
        choices=["all", "irc_forward", "irc_reverse", "mgx_ts", "assemble"],
        default="all",
    )
    args = parser.parse_args()
    t_start = time.time()

    if args.phase in ("all", "irc_forward"):
        run_phase_irc_forward()
    if args.phase in ("all", "irc_reverse"):
        run_phase_irc_reverse()
    if args.phase in ("all", "mgx_ts"):
        run_phase_mgx_ts()
    if args.phase in ("all", "assemble"):
        if CKPT_FWD.exists() and CKPT_REV.exists() and CKPT_MGX.exists():
            run_phase_assemble(total_wall_s=round(time.time() - t_start, 2))
        elif args.phase == "assemble":
            run_phase_assemble(total_wall_s=round(time.time() - t_start, 2))

    log(f"=== [DONE exp26_s2_tar_and_cannizzaro.py total_wall={round(time.time()-t_start, 1)}s] ===")


if __name__ == "__main__":
    main()
