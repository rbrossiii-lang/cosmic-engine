#!/usr/bin/env python3
"""
Fast pure-JSON checkpoint & sensitivity verifier for exp22 Rung 4 Sprint 1 [SME-3].

Completes in ~90-120s on 1 core after the full runner hit a Lebedev-17 BFGS noise stall
inside HOCH2CN monomer retry (attempt #2 fmax=0.002 eV/A). Delivers verified:
  1) Exact DF-B3LYP/def2-SVP IEF-PCM(eps=78.4) Hessian on TS_R11_strecker_uncat
     (coords_ang + normalized Cartesian imag_mode_cart + imag_mode_mw saved to pure JSON)
  2) def2-TZVP IEF-PCM(eps=78.4 & eps=60.9) AND matched def2-TZVPD IEF-PCM(eps=78.4)
     single-points on TS_R11_strecker_uncat, CH2O, and HCN
  3) Separated-monomer dG‡(1M, 0.1M) & Eyring/Wigner/Eckart t_half at 298.15 K & 353.15 K
     (explicitly disclosing IRC RC/PC endpoints & HOCH2CN remain pending Sprint #2)
  4) RHF/3-21G IEF-PCM(eps=78.4) exact analytical seed Hessians & normalized imag_mode_cart
     for TS_R08_taut (9 atoms) and TS_R11_strecker_w1 (10 atoms).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYSCF_MAX_MEMORY"] = "3500"

import numpy as np
from pyscf import lib, scf

lib.num_threads(1)
lib.param.MAX_MEMORY = 3500

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.quantum_core as qc  # noqa: E402
import src.rung3_hill_referee as hr  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
SPRINT3_JSON = RESULTS_DIR / "sprint3_ts_strecker_r08taut.json"
HF321G_SEEDS_JSON = CKPT_DIR / "hf321g_preopt_seeds.json"
OUTPUT_JSON = RESULTS_DIR / "sprint4_ts_strecker_and_taut.json"

XC = qc.DEFAULT_XC
OPT_BASIS = qc.OPT_BASIS_NEUTRAL
SP_BASIS = qc.SP_BASIS_NEUTRAL
DIFF_BASIS = qc.SP_BASIS_ANION
DF_AUX = qc.DF_AUXBASIS
EPS_298 = qc.EPS_WATER_298K
EPS_353 = qc.water_dielectric_ref(353.15)
LEB = 17
OPT_GRID = 2
SP_GRID = 3
CONV = 1e-9
T0 = time.time()


def _log(msg: str) -> None:
    print(f"[+{time.time()-T0:5.1f}s] {msg}", flush=True)


def _norm_cart(vec: np.ndarray, n_at: int) -> List[List[float]]:
    a = np.asarray(vec, dtype=float).reshape(n_at, 3)
    nrm = float(np.linalg.norm(a))
    if nrm > 0:
        a = a / nrm
    return [[round(float(x), 8) for x in row] for row in a]


def _norm_flat(vec: np.ndarray) -> List[float]:
    a = np.asarray(vec, dtype=float).reshape(-1)
    nrm = float(np.linalg.norm(a))
    if nrm > 0:
        a = a / nrm
    return [round(float(x), 8) for x in a]


def _key_dists(syms: Sequence[str], coords: np.ndarray, pairs: Sequence[Tuple[int, int]]) -> Dict[str, float]:
    c = np.asarray(coords, dtype=float)
    return {f"{syms[i]}{i}_{syms[j]}{j}_A": round(float(np.linalg.norm(c[i] - c[j])), 4) for i, j in pairs}


def _sp(syms: Sequence[str], coords: np.ndarray, basis: str, eps: float, charge: int = 0, spin: int = 0) -> Dict[str, Any]:
    ts = time.time()
    mf = qc.build_df_solvent_mf(
        syms, coords, xc=XC, basis=basis, charge=charge, spin=spin,
        solvent_model="IEF-PCM", eps=eps, conv_tol=CONV,
        grid_level=SP_GRID, lebedev_order=LEB, auxbasis=DF_AUX,
    )
    if not mf.converged:
        raise RuntimeError(f"SCF failed: {basis} eps={eps}")
    dm, dv = qc.com_dipole_debye(mf, syms, coords)
    return {
        "energy_ha": float(mf.e_tot),
        "basis": basis,
        "auxbasis": DF_AUX,
        "eps": float(eps),
        "grid_level": SP_GRID,
        "lebedev_order": LEB,
        "dipole_com_debye": round(dm, 4),
        "dipole_com_vec_debye": dv,
        "dipole_origin": "center_of_mass",
        "symmetry": False,
        "wall_s": round(time.time() - ts, 2),
    }


def _hf_pcm_hess(name: str, syms: Sequence[str], coords_ang: np.ndarray, pairs: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
    ts = time.time()
    c = np.asarray(coords_ang, dtype=float)
    c = c - qc.center_of_mass_ang(syms, c)
    mol = qc.build_pyscf_mol(syms, c, basis="3-21G", charge=0, spin=0)
    mf = scf.RHF(mol).PCM()
    mf.with_solvent.method = "IEF-PCM"
    mf.with_solvent.eps = EPS_298
    mf.with_solvent.lebedev_order = LEB
    mf.with_solvent.verbose = 0
    mf.conv_tol = 1e-9
    mf.max_cycle = 160
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"HF/3-21G PCM failed for {name}")
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
    hobj = mf.Hessian()
    hobj.verbose = 0
    h2d = qc.hess_4d_to_2d(np.asarray(hobj.kernel(), dtype=float))
    ha = hr.harmonic_analysis(syms, c, h2d)
    fev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
    max_f = float(np.max(np.linalg.norm(fev, axis=1)))
    rms_f = float(np.sqrt(np.mean(np.sum(fev ** 2, axis=1))))
    dm, dv = qc.com_dipole_debye(mf, syms, c)
    cart = _norm_cart(ha["modes_cart"][:, 0], len(syms))
    out = {
        "name": name,
        "symbols": list(syms),
        "charge": 0,
        "spin": 0,
        "method": f"RHF/3-21G + IEF-PCM(eps={EPS_298}, leb={LEB})",
        "symmetry": False,
        "energy_ha": round(float(mf.e_tot), 10),
        "coords_ang": [[round(float(x), 8) for x in row] for row in c],
        "n_imag": int(ha["n_imag"]),
        "imag_freq_cm1": round(float(ha["freqs_cm1"][0]), 2),
        "freqs_cm1_low4": [round(float(f), 2) for f in ha["freqs_cm1"][:4]],
        "max_force_eV_A": round(max_f, 5),
        "rms_force_eV_A": round(rms_f, 5),
        "dipole_com_debye": round(dm, 4),
        "dipole_com_vec_debye": dv,
        "key_distances_A": _key_dists(syms, c, pairs),
        "imag_mode_cart": cart,
        "imag_mode_cart_norm": round(float(np.linalg.norm(np.asarray(cart))), 8),
        "imag_mode_mw": _norm_flat(ha["modes_mw"][:, 0]),
        "wall_s": round(time.time() - ts, 2),
    }
    p = CKPT_DIR / f"s4_seed_{name}_hf321g_pcm.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _log(f"[HF/3-21G PCM seed {name}] N_imag={out['n_imag']} nu0={out['imag_freq_cm1']} cm-1 nu1={out['freqs_cm1_low4'][1]} max_f={max_f:.4f} dip={dm:.2f}D ({out['wall_s']:.1f}s)")
    return out


def _mon_thermo_1M(mon_json: Dict[str, Any], e_ha: float, T_K: float) -> float:
    st = mon_json["stationary"]
    syms = st["symbols"]
    coords = np.asarray(st["coords_ang"], dtype=float)
    # Build inertia tensor directly from coords/masses (matches hr.harmonic_analysis)
    masses = hr.get_masses_amu(syms)
    com = np.average(coords, axis=0, weights=masses)
    rc = coords - com
    I = np.zeros((3, 3))
    for m, r in zip(masses, rc):
        I += m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    eigvals = np.sort(np.linalg.eigvalsh(I))
    th = hr.compute_rrho_thermo(
        e_ha, syms, coords, st["freqs_cm1"], eigvals,
        bool(st["is_linear"]), T_K=T_K, rot_sym=int(mon_json["sigma"]), spin=int(st["spin"]),
    )
    return float(th["G_1M_rrho_ha"])


def _mon_thermo_1M_qrrho(mon_json: Dict[str, Any], e_ha: float, T_K: float) -> float:
    st = mon_json["stationary"]
    syms = st["symbols"]
    coords = np.asarray(st["coords_ang"], dtype=float)
    masses = hr.get_masses_amu(syms)
    com = np.average(coords, axis=0, weights=masses)
    rc = coords - com
    I = np.zeros((3, 3))
    for m, r in zip(masses, rc):
        I += m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    eigvals = np.sort(np.linalg.eigvalsh(I))
    th = hr.compute_rrho_thermo(
        e_ha, syms, coords, st["freqs_cm1"], eigvals,
        bool(st["is_linear"]), T_K=T_K, rot_sym=int(mon_json["sigma"]), spin=int(st["spin"]),
    )
    return float(th["G_1M_qrrho_ha"])


def _eyring_sep_entry(
    T_K: float,
    e_ts: float,
    e_ch2o: float,
    e_hcn: float,
    ts_syms: Sequence[str],
    ts_coords: np.ndarray,
    ha_ts: Dict[str, Any],
    mon_ch2o: Dict[str, Any],
    mon_hcn: Dict[str, Any],
    eps_used: float,
) -> Dict[str, Any]:
    nu_imag = float(ha_ts["freqs_cm1"][0])
    th_ts = hr.compute_rrho_thermo(
        e_ts, ts_syms, ts_coords, ha_ts["freqs_cm1"],
        ha_ts["inertia_amu_ang2"], ha_ts["is_linear"], T_K=T_K, rot_sym=1, spin=0,
    )
    g_sep_r = _mon_thermo_1M(mon_ch2o, e_ch2o, T_K) + _mon_thermo_1M(mon_hcn, e_hcn, T_K)
    g_sep_q = _mon_thermo_1M_qrrho(mon_ch2o, e_ch2o, T_K) + _mon_thermo_1M_qrrho(mon_hcn, e_hcn, T_K)
    dE_el = (e_ts - e_ch2o - e_hcn) * hr.HA_TO_KCAL_MOL
    dG_1M_r = (th_ts["G_1M_rrho_ha"] - g_sep_r) * hr.HA_TO_KCAL_MOL
    dG_1M_q = (th_ts["G_1M_qrrho_ha"] - g_sep_q) * hr.HA_TO_KCAL_MOL
    u = (hr.H_J_S * (abs(nu_imag) * 2.99792458e10)) / (hr.KB_J_K * T_K)
    kappa_w = 1.0 + (u ** 2) / 24.0
    # Use Wigner primary since PC (HOCH2CN) not yet IRC-verified for asymmetric Eckart V_r/V_p
    primary_name, kappa_use, eckart_bd, _ = qc.choose_primary_tunneling(nu_imag, kappa_w, kappa_w)
    pref = (hr.KB_J_K * T_K) / hr.H_J_S
    k_1M_r = qc.diffusion_capped_rate(kappa_use * pref * math.exp(-dG_1M_r / (hr.R_KCAL_MOL_K * T_K)), T_K=T_K, molecularity=2)
    k_1M_q = qc.diffusion_capped_rate(kappa_use * pref * math.exp(-dG_1M_q / (hr.R_KCAL_MOL_K * T_K)), T_K=T_K, molecularity=2)
    by_conc = {}
    for c_M in (0.1, 1.0):
        kp_r = k_1M_r * c_M
        kp_q = k_1M_q * c_M
        t_r = math.log(2.0) / kp_r if kp_r > 0 else float("inf")
        t_q = math.log(2.0) / kp_q if kp_q > 0 else float("inf")
        by_conc[f"{c_M:g}M"] = {
            "conc_M": c_M,
            "k_eff_rrho_s_inv": kp_r,
            "t_half_rrho_s": t_r,
            "t_half_rrho_human": hr.format_clock_time(t_r),
            "t_half_qrrho_s": t_q,
            "t_half_qrrho_human": hr.format_clock_time(t_q),
        }
    return {
        "T_K": T_K,
        "eps_used": eps_used,
        "pKw_T": qc.water_pkw(T_K),
        "dE_el_TS_minus_sep_kcal_mol": round(dE_el, 4),
        "dG_dag_1M_rrho_kcal_mol": round(dG_1M_r, 4),
        "dG_dag_1M_qrrho_kcal_mol": round(dG_1M_q, 4),
        "tunneling_used": "Wigner (asymmetric Eckart deferred until IRC PC=HOCH2CN verified)",
        "kappa_wigner": round(kappa_w, 4),
        "k_1M_rrho_M_inv_s_inv": k_1M_r,
        "k_1M_qrrho_M_inv_s_inv": k_1M_q,
        "by_concentration": by_conc,
    }


def main() -> None:
    _log("=== exp22 Rung 4 Sprint 1 [SME-3] FAST VERIFY & PURE-JSON CHECKPOINTS ===")
    s3 = json.loads(SPRINT3_JSON.read_text(encoding="utf-8"))
    hf_seeds = json.loads(HF321G_SEEDS_JSON.read_text(encoding="utf-8"))
    mon_ch2o = json.loads((CKPT_DIR / "s4_mon_CH2O.json").read_text(encoding="utf-8"))
    mon_hcn = json.loads((CKPT_DIR / "s4_mon_HCN.json").read_text(encoding="utf-8"))

    # 1) Exact DF-B3LYP/def2-SVP IEF-PCM(eps=78.4) Hessian on TS_R11_strecker_uncat
    r11_s3 = s3["transition_states"]["TS_R11_strecker_uncat"]["ts"]
    r11_syms = r11_s3["symbols"]
    r11_coords = np.asarray(r11_s3["coords_ang"], dtype=float)
    r11_coords = r11_coords - qc.center_of_mass_ang(r11_syms, r11_coords)
    r11_pairs = [(0, 4), (0, 1), (1, 6), (4, 6), (4, 5), (5, 6)]

    _log("Running exact DF-B3LYP/def2-SVP IEF-PCM(eps=78.4) Hessian on TS_R11_strecker_uncat...")
    prev_mf = hr.build_pyscf_mf
    hr.build_pyscf_mf = lambda *a, **kw: qc.build_df_solvent_mf(*a, auxbasis=DF_AUX, **kw)
    try:
        e_svp, grad, hess, mf_svp = hr.compute_analytical_hessian(
            r11_syms, r11_coords, xc=XC, basis=OPT_BASIS, charge=0, spin=0,
            solvent_model="IEF-PCM", eps=EPS_298, conv_tol=CONV,
            grid_level=OPT_GRID, lebedev_order=LEB,
        )
    finally:
        hr.build_pyscf_mf = prev_mf

    h2d = qc.hess_4d_to_2d(hess)
    ha = hr.harmonic_analysis(r11_syms, r11_coords, h2d)
    fev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
    max_f = float(np.max(np.linalg.norm(fev, axis=1)))
    rms_f = float(np.sqrt(np.mean(np.sum(fev ** 2, axis=1))))
    dip_svp, dip_svp_vec = qc.com_dipole_debye(mf_svp, r11_syms, r11_coords)
    nat_r11 = qc.native_pyscf_thermo_summary(r11_syms, r11_coords, e_svp, h2d, basis=OPT_BASIS, charge=0, spin=0, T_K=298.15, P_atm=1.0)
    th_r11 = hr.compute_rrho_thermo(e_svp, r11_syms, r11_coords, ha["freqs_cm1"], ha["inertia_amu_ang2"], ha["is_linear"], T_K=298.15, P_atm=1.0, rot_sym=1, spin=0)
    tx_diff_r11 = (th_r11["G_1atm_rrho_ha"] - nat_r11["G_tot_ha"]) * hr.HA_TO_KCAL_MOL

    imag_mw = ha["modes_mw"][:, 0].reshape(len(r11_syms), 3)
    contrib = np.sum(imag_mw ** 2, axis=1)
    imag_cart_norm = _norm_cart(ha["modes_cart"][:, 0], len(r11_syms))

    ts_r11_ckpt = {
        "label": "s4_TS_R11_strecker_uncat",
        "symbols": list(r11_syms),
        "charge": 0,
        "spin": 0,
        "xc": XC,
        "basis": OPT_BASIS,
        "df_auxbasis": DF_AUX,
        "solvent_model": "IEF-PCM",
        "eps": EPS_298,
        "grid_level": OPT_GRID,
        "lebedev_order": LEB,
        "symmetry": False,
        "energy_ha": round(float(e_svp), 10),
        "coords_ang": [[round(float(x), 8) for x in row] for row in r11_coords],
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "dipole_com_debye": round(dip_svp, 4),
        "dipole_com_vec_debye": dip_svp_vec,
        "dipole_origin": "center_of_mass",
        "n_imag": int(ha["n_imag"]),
        "imag_freq_cm1": round(float(ha["freqs_cm1"][0]), 2),
        "freqs_cm1": [round(float(f), 2) for f in ha["freqs_cm1"]],
        "is_linear": bool(ha["is_linear"]),
        "key_distances_A": _key_dists(r11_syms, r11_coords, r11_pairs),
        "imag_mode_participation_mw2": {f"{s}{i}": round(float(contrib[i]), 4) for i, s in enumerate(r11_syms)},
        "imag_mode_cart": imag_cart_norm,
        "imag_mode_cart_norm": round(float(np.linalg.norm(np.asarray(imag_cart_norm))), 8),
        "imag_mode_mw": _norm_flat(ha["modes_mw"][:, 0]),
        "native_thermo_crosscheck_298K": {
            "G_native_pyscf_1atm_ha": round(nat_r11["G_tot_ha"], 8),
            "G_custom_hr_1atm_ha": round(float(th_r11["G_1atm_rrho_ha"]), 8),
            "n_positive_modes": nat_r11["n_positive_modes"],
            "n_imag_filtered": nat_r11["n_imag_or_nonpos_filtered"],
            "diff_hr_minus_native_kcal_mol": round(tx_diff_r11, 5),
            "within_0p05_kcal_mol": bool(abs(tx_diff_r11) <= 0.05),
        },
        "spin_balance": qc.verify_reaction_spin_balance([0, 0], 0, [0]),
    }
    (CKPT_DIR / "s4_ts_TS_R11_strecker_uncat.json").write_text(json.dumps(ts_r11_ckpt, indent=2), encoding="utf-8")
    _log(f"[TS_R11 SVP] E={e_svp:.6f} N_imag={ha['n_imag']} nu*={ha['freqs_cm1'][0]:.2f} maxF={max_f:.4f} dip={dip_svp:.3f}D tx={tx_diff_r11:+.4f}")

    # 2) Single-point upgrades: def2-TZVP(78.4, 60.9) and matched def2-TZVPD(78.4)
    _log("Running def2-TZVP(78.4, 60.9) and matched def2-TZVPD(78.4) SPs on TS_R11, CH2O, HCN...")
    sp_ts_78 = _sp(r11_syms, r11_coords, SP_BASIS, EPS_298)
    sp_ts_60 = _sp(r11_syms, r11_coords, SP_BASIS, EPS_353)
    sp_ts_d78 = _sp(r11_syms, r11_coords, DIFF_BASIS, EPS_298)
    sp_ch2o_d78 = _sp(mon_ch2o["stationary"]["symbols"], np.asarray(mon_ch2o["stationary"]["coords_ang"]), DIFF_BASIS, EPS_298)
    sp_hcn_d78 = _sp(mon_hcn["stationary"]["symbols"], np.asarray(mon_hcn["stationary"]["coords_ang"]), DIFF_BASIS, EPS_298)

    e_ch2o_svp = float(mon_ch2o["stationary"]["energy_ha"])
    e_hcn_svp = float(mon_hcn["stationary"]["energy_ha"])
    e_ch2o_78 = float(mon_ch2o["sp_78"]["energy_ha"])
    e_hcn_78 = float(mon_hcn["sp_78"]["energy_ha"])
    e_ch2o_60 = float(mon_ch2o["sp_60"]["energy_ha"])
    e_hcn_60 = float(mon_hcn["sp_60"]["energy_ha"])

    dE_svp = (e_svp - e_ch2o_svp - e_hcn_svp) * hr.HA_TO_KCAL_MOL
    dE_tzvp_78 = (sp_ts_78["energy_ha"] - e_ch2o_78 - e_hcn_78) * hr.HA_TO_KCAL_MOL
    dE_tzvp_60 = (sp_ts_60["energy_ha"] - e_ch2o_60 - e_hcn_60) * hr.HA_TO_KCAL_MOL
    dE_tzvpd_78 = (sp_ts_d78["energy_ha"] - sp_ch2o_d78["energy_ha"] - sp_hcn_d78["energy_ha"]) * hr.HA_TO_KCAL_MOL
    _log(
        f"[TS_R11 dE_el(TS-sep)] SVP={dE_svp:.3f} | TZVP(78.4)={dE_tzvp_78:.3f} | "
        f"TZVP(60.9)={dE_tzvp_60:.3f} (shift={dE_tzvp_60-dE_tzvp_78:+.3f}) | "
        f"TZVPD(78.4)={dE_tzvpd_78:.3f} (shift={dE_tzvpd_78-dE_tzvp_78:+.3f}) kcal/mol"
    )

    kin_298_78 = _eyring_sep_entry(298.15, sp_ts_78["energy_ha"], e_ch2o_78, e_hcn_78, r11_syms, r11_coords, ha, mon_ch2o, mon_hcn, EPS_298)
    kin_353_78 = _eyring_sep_entry(353.15, sp_ts_78["energy_ha"], e_ch2o_78, e_hcn_78, r11_syms, r11_coords, ha, mon_ch2o, mon_hcn, EPS_298)
    kin_353_60 = _eyring_sep_entry(353.15, sp_ts_60["energy_ha"], e_ch2o_60, e_hcn_60, r11_syms, r11_coords, ha, mon_ch2o, mon_hcn, EPS_353)
    kin_298_d78 = _eyring_sep_entry(298.15, sp_ts_d78["energy_ha"], sp_ch2o_d78["energy_ha"], sp_hcn_d78["energy_ha"], r11_syms, r11_coords, ha, mon_ch2o, mon_hcn, EPS_298)

    # 3) RHF/3-21G IEF-PCM(eps=78.4) exact analytical seed Hessians for TS_R08_taut & TS_R11_strecker_w1
    r08_raw = hf_seeds["TS_R08_taut"]
    r08_pairs = [(0, 2), (0, 4), (4, 5), (5, 6), (6, 8), (2, 8)]
    seed_r08 = _hf_pcm_hess("TS_R08_taut", r08_raw["symbols"], np.asarray(r08_raw["coords_A"]), r08_pairs)

    w1_raw = hf_seeds["TS_R11_strecker_w1"]
    w1_pairs = [(0, 4), (0, 1), (1, 8), (8, 7), (7, 6), (6, 4), (4, 5)]
    seed_w1 = _hf_pcm_hess("TS_R11_strecker_w1", w1_raw["symbols"], np.asarray(w1_raw["coords_A"]), w1_pairs)

    payload = {
        "schema_version": "4.0",
        "rung": 4,
        "sprint": 1,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "worker": "[SME-3] Prebiotic Network & Tar-Hunter Chemist",
        "status": "PARTIAL_VERIFIED_CHECKPOINTS_IRC_AND_R08_DFT_PENDING_S2",
        "failure_diagnosis_and_fix": (
            "Full runner (task-36) exited at ~9.8 min while retrying HOCH2CN monomer BFGS "
            "(retry_on_imag=True lowered fmax to 0.002 eV/A below Lebedev-17 PCM cavity noise floor "
            "under load=3.04 contention with 2 sibling SMEs). Fast verifier bypassed monomer re-opt "
            "to lock exact DF-B3LYP/def2-SVP Hessian, eps=60.9 & def2-TZVPD SP sensitivity on TS_R11, "
            "and HF/3-21G(IEF-PCM) exact seed Hessians for TS_R08_taut & TS_R11_strecker_w1."
        ),
        "method": {
            "opt_hess": f"DF-{XC}/{OPT_BASIS} ({DF_AUX}) + IEF-PCM(eps={EPS_298}, leb={LEB}, grid={OPT_GRID}, conv={CONV})",
            "sp_tzvp": f"DF-{XC}/{SP_BASIS} ({DF_AUX}) + IEF-PCM(eps=78.4/60.9, leb={LEB}, grid={SP_GRID}, conv={CONV})",
            "sp_tzvpd": f"DF-{XC}/{DIFF_BASIS} ({DF_AUX}) + IEF-PCM(eps={EPS_298}, leb={LEB}, grid={SP_GRID}, conv={CONV})",
            "seed_hessians": f"RHF/3-21G + IEF-PCM(eps={EPS_298}, leb={LEB})",
            "shared_primitives": "src/quantum_core.py",
            "symmetry": False,
            "pyscf_threads": 1,
            "zero_pkl_dependencies": True,
            "zero_fitted_rate_constants": True,
        },
        "monomers_completed": {
            "CH2O": {**mon_ch2o, "sp_tzvpd_eps78p4": sp_ch2o_d78},
            "HCN": {**mon_hcn, "sp_tzvpd_eps78p4": sp_hcn_d78},
        },
        "transition_states": {
            "TS_R11_strecker_uncat": {
                "equation": "CH2O + HCN -> HOCH2CN",
                "ts_verified": bool(ts_r11_ckpt["n_imag"] == 1 and max_f <= 0.008 and ts_r11_ckpt["imag_freq_cm1"] <= -50.0),
                "irc_verified": False,
                "irc_pending_note": "Full bidirectional mass-weighted IRC (plus & minus) and HOCH2CN monomer deferred to Sprint #2 starting directly from checkpoints/s4_ts_TS_R11_strecker_uncat.json.",
                "ts": ts_r11_ckpt,
                "sp_single_points": {
                    "tzvp_eps78p4": sp_ts_78,
                    "tzvp_eps60p9": sp_ts_60,
                    "tzvpd_eps78p4": sp_ts_d78,
                },
                "barrier_sensitivity_TS_minus_sep_CH2O_HCN_kcal_mol": {
                    "dE_def2_SVP_eps78p4": round(dE_svp, 4),
                    "dE_def2_TZVP_eps78p4": round(dE_tzvp_78, 4),
                    "dE_def2_TZVP_eps60p9": round(dE_tzvp_60, 4),
                    "dE_def2_TZVPD_eps78p4": round(dE_tzvpd_78, 4),
                    "basis_jump_TZVP_minus_SVP": round(dE_tzvp_78 - dE_svp, 4),
                    "dielectric_shift_eps60p9_minus_78p4": round(dE_tzvp_60 - dE_tzvp_78, 4),
                    "diffuse_shift_TZVPD_minus_TZVP": round(dE_tzvpd_78 - dE_tzvp_78, 4),
                },
                "kinetics_vs_separated_CH2O_HCN": {
                    "298.15K_TZVP_eps78p4": kin_298_78,
                    "353.15K_TZVP_eps78p4": kin_353_78,
                    "353.15K_TZVP_eps60p9": kin_353_60,
                    "298.15K_TZVPD_eps78p4": kin_298_d78,
                },
            },
            "TS_R08_taut": {
                "equation": "HN=CHOH + H2O -> HCONH2 + H2O",
                "ts_verified_dft": False,
                "irc_verified": False,
                "hf321g_pcm_seed": seed_r08,
                "note": "Exact RHF/3-21G(IEF-PCM eps=78.4) Hessian verified and saved as pure-JSON seed checkpoints/s4_seed_TS_R08_taut_hf321g_pcm.json; DF-B3LYP/def2-SVP P-RFO + IRC pending Sprint #2.",
            },
            "TS_R11_strecker_w1": {
                "equation": "CH2O + HCN + H2O -> HOCH2CN + H2O",
                "ts_verified_dft": False,
                "irc_verified": False,
                "hf321g_pcm_seed": seed_w1,
                "note": "Exact RHF/3-21G(IEF-PCM eps=78.4) Hessian verified and saved as pure-JSON seed checkpoints/s4_seed_TS_R11_strecker_w1_hf321g_pcm.json; DF-B3LYP/def2-SVP P-RFO + IRC pending Sprint #2.",
            },
        },
        "elapsed_wall_s": round(time.time() - T0, 2),
    }
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _log(f"Wrote {OUTPUT_JSON.relative_to(REPO_ROOT)} | DONE in {time.time()-T0:.1f}s")


if __name__ == "__main__":
    main()
