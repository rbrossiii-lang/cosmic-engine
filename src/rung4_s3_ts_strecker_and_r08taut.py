#!/usr/bin/env python3
"""
Rung 4 Sprint 3 — Quantum TS Worker A (prebiotic_tar_chemist)
1) Finish tight convergence of TS_R11_strecker_uncat (CH2O + HCN -> HOCH2CN,
   7 atoms, q=0, DF-B3LYP/def2-SVP + IEF-PCM eps=78.4, grid=2, leb=17,
   auxbasis=def2-universal-jkfit) from Sprint 2 checkpoints:
     - s2_prfo_TS_R11_strecker_uncat_state.pkl (step 34, max_f=0.0225 eV/A)
     - s2_TS_R11_strecker_uncat_ts_only.pkl (exact SVP Hessian, N_imag=1, -458.65 cm^-1)
   Verify N_imag==1 & nu* <= -50 cm^-1 & max_f <= 0.02 eV/A (target <= 0.008 eV/A),
   run bidirectional IRC (15 frames), optimize basis/grid-matched monomers
   (CH2O, HCN, HOCH2CN), upgrade RC/TS/PC/monomers to def2-TZVP SP (grid=3, leb=17),
   compute closure error, Eyring/Wigner/Eckart kinetics (298.15 K & 353.15 K),
   H/D KIE (all active H & H6-only), native PySCF thermo cross-check,
   and atom/charge/spin balance.
   Also run gas-phase CCSD(T)/cc-pVDZ (plus RHF, MP2, CCSD, B3LYP/cc-pVDZ,
   B3LYP/def2-TZVP) single-point barrier cross-check on TS_R11_strecker_uncat
   vs separated CH2O + HCN (and RC / HOCH2CN when time allows), reporting
   Lee-Taylor T1 diagnostic.
2) If >= 4.0 minutes remain after Task 1, refine TS_R08_taut
   (HN=CHOH + H2O -> HCONH2 + H2O, 9 atoms, q=0) from
   checkpoints/hf321g_preopt_seeds.json['TS_R08_taut'] with exact Hessian,
   bidirectional IRC, monomers, def2-TZVP SP, kinetics & closure.

Reuses src/rung4_hcn_and_tar_races.py (BUG-R4-01..07 fixed) and
src/rung3_hill_referee.py. Strictly 1 single-threaded PySCF process.
Zero hardcoded /home/ paths.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from pyscf import lib

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.rung3_hill_referee as hr  # noqa: E402
import src.rung4_ccsdt_and_metal as cm  # noqa: E402
import src.rung4_hcn_and_tar_races as r4  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
BOARD_DIR = RESULTS_DIR / "expert_board"
OUTPUT_JSON = RESULTS_DIR / "sprint3_ts_strecker_r08taut.json"
BOARD_JSON = BOARD_DIR / "sprint3_ts_worker_a.json"
LOG_FILE = CKPT_DIR / "s3_worker_a.log"

SOFT_BUDGET_S = 7.6 * 60.0  # Keep strictly inside 10.5 min wall budget from 14:59:02Z start
MIN_REMAINING_FOR_R08_S = 4.0 * 60.0

RUN_START = 0.0


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as lf:
            lf.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


def _key_distances(symbols: Sequence[str], coords_ang: np.ndarray, pairs: Sequence[Tuple[int, int]]) -> Dict[str, float]:
    c = np.asarray(coords_ang, dtype=float)
    out: Dict[str, float] = {}
    for i, j in pairs:
        out[f"{symbols[i]}{i}_{symbols[j]}{j}_A"] = round(float(np.linalg.norm(c[i] - c[j])), 4)
    return out


def _build_monomer_with_optional_seed(
    name: str,
    tier: str = "svp_tzvp",
    seed_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Optimize & verify monomer at exact (tier, auxbasis, grid=2, leb=17) + SP (grid=3, leb=17)."""
    opt_basis, sp_basis = r4.basis_pair_for_tier(tier)
    safe = name.replace("=", "_").replace("(", "").replace(")", "").replace("-", "m")
    pkl_path = CKPT_DIR / f"s2_mon_{safe}_{tier}.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            rec = pickle.load(f)
        _log(
            f"[monomer {name} | {tier}] cached E_opt={rec['opt']['energy_ha']:.6f} "
            f"E_sp={rec['sp']['energy_ha']:.6f} N_imag={rec['opt']['n_imag']}"
        )
        return rec

    spec = r4.MONOMER_DEFS[name]
    if seed_override is not None:
        init_coords = np.asarray(seed_override, dtype=float).copy()
        seed_src = "irc_endpoint_coords"
    else:
        s_coords = r4._load_sme1_seed_coords(name)
        if s_coords is not None:
            init_coords = s_coords
            seed_src = "sprint1_formose_valleys.json_coords_only"
        else:
            init_coords = np.asarray(spec["coords"], dtype=float)
            seed_src = "MONOMER_DEFS_guess"
    init_coords = init_coords - r4.center_of_mass_ang(spec["symbols"], init_coords)

    with r4.df_pcm_env():
        opt = hr.relax_minimum(
            spec["symbols"],
            init_coords,
            xc=r4.XC,
            basis=opt_basis,
            charge=spec["charge"],
            spin=spec["spin"],
            solvent_model=r4.SOLVENT_MODEL,
            eps=r4.EPS_298,
            conv_tol=r4.CONV_TOL_FINAL,
            grid_level=r4.OPT_GRID_LEVEL,
            lebedev_order=r4.LEBEDEV_ORDER,
            fmax_eV_A=0.008,
            max_steps=50,
            maxstep_A=0.15,
            verify_hessian=True,
            label=f"s3_mon_{safe}_{tier}",
        )
    opt["coords_ang"] = opt["coords_ang"] - r4.center_of_mass_ang(opt["symbols"], opt["coords_ang"])
    r4._refresh_com_dipole(opt)

    sp = r4.compute_sp(
        opt["symbols"], opt["coords_ang"], sp_basis=sp_basis,
        charge=spec["charge"], spin=spec["spin"],
    )
    tx = r4.native_pyscf_thermo_crosscheck(opt, T_K=298.15, P_atm=1.0, rot_sym=spec["sigma"])

    rec = {
        "name": name,
        "tier": tier,
        "opt_basis": opt_basis,
        "sp_basis": sp_basis,
        "sigma": int(spec["sigma"]),
        "seed_source": seed_src,
        "opt": opt,
        "sp": sp,
        "native_thermo_crosscheck": tx,
        "c2_symmetry_check": None,
    }
    json_path = CKPT_DIR / f"s2_mon_{safe}_{tier}.json"
    with open(pkl_path, "wb") as f:
        pickle.dump(rec, f)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": name,
                "tier": tier,
                "sigma": int(spec["sigma"]),
                "seed_source": seed_src,
                "stationary": r4._serialize_stationary(opt),
                "sp": sp,
                "native_thermo_crosscheck": tx,
            },
            f,
            indent=2,
        )
    _log(
        f"[monomer {name} | {tier}] DONE E_opt={opt['energy_ha']:.6f} E_sp={sp['energy_ha']:.6f} "
        f"N_imag={opt['n_imag']} min_f={opt['freqs_cm1'][0]:.1f} "
        f"tx={tx['diff_hr_minus_native_kcal_mol']:+.4f} ({opt['wall_s'] + sp['wall_s']:.1f}s)"
    )
    return rec


def _finish_ts_prfo_from_exact_seed(
    name: str,
    symbols: Sequence[str],
    init_coords: np.ndarray,
    init_e_ha: float,
    init_grad: np.ndarray,
    init_H_2d: np.ndarray,
    init_dm0: Optional[np.ndarray],
    prev_mode_mw: Optional[np.ndarray],
    opt_basis: str = r4.OPT_BASIS_NEUTRAL,
    charge: int = 0,
    spin: int = 0,
    max_steps: int = 12,
    init_trust_A: float = 0.025,
    tight_fmax_eV_A: float = 0.008,
    tight_rms_eV_A: float = 0.0035,
    accept_fmax_eV_A: float = 0.020,
    imag_freq_ceiling_cm1: float = -50.0,
    deadline_epoch: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Tightly finish P-RFO from a near-converged geometry + exact analytical Hessian,
    with strict spike rejection (halves trust radius on PCM Lebedev-17 force spikes).
    Saves best geometry seen and always runs final exact analytical Hessian.
    """
    t0 = time.time()
    masses = hr.get_masses_amu(symbols)
    cur_coords = np.asarray(init_coords, dtype=float).copy()
    cur_coords = cur_coords - r4.center_of_mass_ang(symbols, cur_coords)
    e_ha = float(init_e_ha)
    grad = np.asarray(init_grad, dtype=float).copy()
    H_2d = hr.hess_4d_to_2d(init_H_2d)
    dm0 = init_dm0
    trust_A = float(init_trust_A)
    mode_mw = prev_mode_mw
    hess_exact_here = False
    n_exact_hess = 0
    history: List[Dict[str, Any]] = []

    def _forces(g: np.ndarray) -> Tuple[float, float]:
        fev = -g * hr.HA_PER_BOHR_TO_EV_PER_ANG
        return float(np.max(np.linalg.norm(fev, axis=1))), float(np.sqrt(np.mean(np.sum(fev ** 2, axis=1))))

    best_f, best_rms = _forces(grad)
    best_state = (cur_coords.copy(), e_ha, grad.copy(), H_2d.copy(), dm0, mode_mw)
    converged_tight = False
    mf_final = None
    ha_final = None

    with r4.df_pcm_env():
        for step in range(max_steps):
            max_f, rms_f = _forces(grad)
            history.append({
                "step": step,
                "energy_ha": round(e_ha, 8),
                "max_force_eV_A": round(max_f, 5),
                "rms_force_eV_A": round(rms_f, 5),
                "trust_A": round(trust_A, 4),
                "coords_ang": [[round(float(x), 6) for x in r] for r in cur_coords],
            })
            _log(f"  [{name} s3-prfo#{step}] E={e_ha:.6f} max_f={max_f:.4f} rms_f={rms_f:.4f} trust={trust_A:.4f}")

            if max_f <= best_f:
                best_f, best_rms = max_f, rms_f
                best_state = (cur_coords.copy(), e_ha, grad.copy(), H_2d.copy(), dm0, mode_mw)

            if max_f <= tight_fmax_eV_A and rms_f <= tight_rms_eV_A:
                converged_tight = True
                break

            if step >= 5 and best_f <= accept_fmax_eV_A and max_f > best_f * 0.98 and trust_A <= 0.008:
                _log(f"  [{name}] plateaued near Lebedev-17 noise floor; taking best step (max_f={best_f:.4f} eV/A).")
                break

            if deadline_epoch is not None and time.time() >= deadline_epoch:
                _log(f"  [{name}] hit soft deadline at s3-prfo#{step}; using best step (max_f={best_f:.4f} eV/A).")
                break

            dx_ang, chosen_mode, _k, overlap, n_neg = hr.prfo_step(
                symbols, cur_coords, grad, H_2d, masses,
                prev_mode_mw=mode_mw, max_step_A=trust_A,
            )
            step_disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
            if step_disp < 1e-5:
                break

            cand_coords = cur_coords + dx_ang
            cand_coords = cand_coords - r4.center_of_mass_ang(symbols, cand_coords)
            try:
                e_new, grad_new, mf_new = hr.compute_energy_grad(
                    symbols, cand_coords, xc=r4.XC, basis=opt_basis, charge=charge, spin=spin,
                    solvent_model=r4.SOLVENT_MODEL, eps=r4.EPS_298, conv_tol=r4.CONV_TOL_FINAL,
                    grid_level=r4.OPT_GRID_LEVEL, lebedev_order=r4.LEBEDEV_ORDER, dm0=dm0,
                )
            except RuntimeError:
                trust_A = max(0.004, trust_A * 0.5)
                continue

            new_max_f, new_rms_f = _forces(grad_new)
            # Spike rejection: PCM Lebedev-17 cavity discretization can spike forces sharply
            if abs(e_new - e_ha) > 0.005 or (new_max_f > max(0.15, 2.5 * max_f) and trust_A > 0.005):
                _log(
                    f"  [{name}] REJECTED spike step (dE={e_new - e_ha:+.6f} Ha, "
                    f"new_max_f={new_max_f:.4f} vs {max_f:.4f}); halving trust"
                )
                trust_A = max(0.004, trust_A * 0.5)
                continue

            dx_bohr_flat = (cand_coords - cur_coords).reshape(-1) * hr.ANG_TO_BOHR
            dg_flat = (grad_new - grad).reshape(-1)
            cur_coords = cand_coords
            e_ha, grad, mf_final = e_new, grad_new, mf_new
            dm0 = mf_final.make_rdm1()
            mode_mw = chosen_mode
            hess_exact_here = False
            H_2d = hr.bofill_hessian_update(H_2d, dx_bohr_flat, dg_flat)
            if new_max_f < max_f:
                trust_A = min(0.030, trust_A * 1.1)
            else:
                trust_A = max(0.004, trust_A * 0.6)

        # Roll back to best geometry seen if final step drifted slightly higher
        cur_f, _ = _forces(grad)
        if best_f < cur_f:
            _log(f"  [{name}] restoring best geometry (max_f={best_f:.4f} < {cur_f:.4f} eV/A)")
            cur_coords, e_ha, grad, H_2d, dm0, mode_mw = best_state

        _log(f"  [{name}] running FINAL EXACT {opt_basis} (g={r4.OPT_GRID_LEVEL}, l={r4.LEBEDEV_ORDER}) analytical Hessian...")
        e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
            symbols, cur_coords, xc=r4.XC, basis=opt_basis, charge=charge, spin=spin,
            solvent_model=r4.SOLVENT_MODEL, eps=r4.EPS_298, conv_tol=r4.CONV_TOL_FINAL,
            grid_level=r4.OPT_GRID_LEVEL, lebedev_order=r4.LEBEDEV_ORDER, dm0=dm0,
        )
        H_2d = hr.hess_4d_to_2d(hess)
        n_exact_hess += 1
        hess_exact_here = True
        ha_final = hr.harmonic_analysis(symbols, cur_coords, H_2d, masses_amu=masses)

    cur_coords = cur_coords - r4.center_of_mass_ang(symbols, cur_coords)
    dip_mag, dip_vec = r4.com_dipole_debye(mf_final, symbols, cur_coords)
    max_f, rms_f = _forces(grad)
    imag_freq = float(ha_final["freqs_cm1"][0])
    converged_accept = bool(max_f <= accept_fmax_eV_A)
    ts_verified = bool(converged_accept and ha_final["n_imag"] == 1 and imag_freq <= imag_freq_ceiling_cm1)

    imag_vec_mw = ha_final["modes_mw"][:, 0].reshape(len(symbols), 3)
    atom_contrib = np.sum(imag_vec_mw ** 2, axis=1)
    h_contrib = {int(i): float(atom_contrib[i]) for i, s in enumerate(symbols) if s == "H"}

    ts_res = {
        "label": f"s3_{name}",
        "symbols": list(symbols),
        "coords_ang": cur_coords,
        "energy_ha": float(e_ha),
        "charge": int(charge),
        "spin": int(spin),
        "xc": r4.XC,
        "basis": opt_basis,
        "solvent_model": r4.SOLVENT_MODEL,
        "eps": float(r4.EPS_298),
        "grid_level": int(r4.OPT_GRID_LEVEL),
        "lebedev_order": int(r4.LEBEDEV_ORDER),
        "seed_hess_used": "s2_exact_def2_SVP_hessian_on_ts_only_pkl",
        "converged": converged_accept,
        "converged_tight_0p008": bool(converged_tight and max_f <= tight_fmax_eV_A),
        "ts_verified": ts_verified,
        "n_steps": len(history),
        "n_exact_hessians": int(n_exact_hess),
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_debye": dip_mag,
        "dipole_com_debye": dip_mag,
        "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass",
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": ha_final["freqs_cm1"],
        "imag_freq_cm1": imag_freq,
        "n_imag": int(ha_final["n_imag"]),
        "n_imag_strict_1cm1": int(ha_final["n_imag_strict_1cm1"]),
        "imag_mode_mw": ha_final["modes_mw"][:, 0],
        "imag_mode_cart": ha_final["modes_cart"][:, 0],
        "h_imag_participation": h_contrib,
        "is_linear": bool(ha_final["is_linear"]),
        "inertia_amu_ang2": ha_final["inertia_amu_ang2"],
        "opt_history": history,
        "wall_s": round(time.time() - t0, 2),
    }
    _log(
        f"[{name}] TS FINAL verified={ts_verified} (tight={ts_res['converged_tight_0p008']}) "
        f"E={e_ha:.6f} N_imag={ts_res['n_imag']} nu*={imag_freq:.2f} cm-1 "
        f"max_f={max_f:.4f} rms_f={rms_f:.4f} dip_COM={dip_mag:.3f}D ({ts_res['wall_s']:.1f}s)"
    )
    return ts_res


def _compute_single_h_kie(
    r_res: Dict[str, Any],
    ts_res: Dict[str, Any],
    p_res: Dict[str, Any],
    h_index: int,
) -> Dict[str, Any]:
    """Compute single-proton H->D KIE at 298.15 K and 353.15 K from cached Hessians."""
    kin_h = hr.compute_eyring_tunneling_kinetics(
        r_res, ts_res, p_res,
        T_list_K=(298.15, 353.15),
        reactant_sigma=1, ts_sigma=1, product_sigma=1,
        deuterated_indices=[int(h_index)],
    )
    return {
        "h_index": int(h_index),
        "298.15K": kin_h["by_temperature"]["298.15K"]["KIE_H_to_D"],
        "353.15K": kin_h["by_temperature"]["353.15K"]["KIE_H_to_D"],
    }


def _run_ccsdt_ts_crosscheck(
    ts_res: Dict[str, Any],
    r_res: Dict[str, Any],
    p_res: Dict[str, Any],
    mon_ch2o: Dict[str, Any],
    mon_hcn: Dict[str, Any],
    mon_hoch2cn: Dict[str, Any],
    ts_sp_tzvp_pcm: Dict[str, Any],
    r_sp_tzvp_pcm: Dict[str, Any],
    p_sp_tzvp_pcm: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Gas-phase CCSD(T)/cc-pVDZ single-point cross-check on identical relaxed geometries
    (zero PCM/gas mixing!). Also reports B3LYP/cc-pVDZ and B3LYP/def2-TZVP gas barriers
    plus PCM B3LYP/def2-TZVP barrier side-by-side for full transparency.
    """
    _log("[CCSD(T)] Starting gas-phase RHF/MP2/CCSD(T)/cc-pVDZ + B3LYP/cc-pVDZ,def2-TZVP SPs...")
    t0 = time.time()

    def _sp_entry(label: str, syms: Sequence[str], coords: np.ndarray, q: int, spn: int, n_imag: int) -> Dict[str, Any]:
        spec = {
            "name": label,
            "symbols": list(syms),
            "coords_ang": np.asarray(coords, dtype=float),
            "charge": int(q),
            "spin": int(spn),
            "source_file": "sprint3_ts_strecker_r08taut",
            "n_imag": int(n_imag),
        }
        return cm.run_gas_benchmarks_for_species(spec, run_tz_mp2=False, run_tz_ccsdt=False)

    sp_ch2o = _sp_entry("CH2O", mon_ch2o["opt"]["symbols"], mon_ch2o["opt"]["coords_ang"], 0, 0, mon_ch2o["opt"]["n_imag"])
    _log(f"  [CCSD(T)] CH2O done T1={sp_ch2o['diagnostics']['T1_cc-pVDZ']:.5f} ({sp_ch2o['total_wall_s']:.1f}s)")
    sp_hcn = _sp_entry("HCN", mon_hcn["opt"]["symbols"], mon_hcn["opt"]["coords_ang"], 0, 0, mon_hcn["opt"]["n_imag"])
    _log(f"  [CCSD(T)] HCN done T1={sp_hcn['diagnostics']['T1_cc-pVDZ']:.5f} ({sp_hcn['total_wall_s']:.1f}s)")
    sp_prod = _sp_entry("HOCH2CN", mon_hoch2cn["opt"]["symbols"], mon_hoch2cn["opt"]["coords_ang"], 0, 0, mon_hoch2cn["opt"]["n_imag"])
    _log(f"  [CCSD(T)] HOCH2CN done T1={sp_prod['diagnostics']['T1_cc-pVDZ']:.5f} ({sp_prod['total_wall_s']:.1f}s)")
    sp_ts = _sp_entry("TS_R11_strecker_uncat", ts_res["symbols"], ts_res["coords_ang"], 0, 0, ts_res["n_imag"])
    _log(f"  [CCSD(T)] TS_R11_strecker_uncat done T1={sp_ts['diagnostics']['T1_cc-pVDZ']:.5f} ({sp_ts['total_wall_s']:.1f}s)")
    sp_rc = _sp_entry("RC_R11_strecker_uncat", r_res["symbols"], r_res["coords_ang"], 0, 0, r_res["n_imag"])
    _log(f"  [CCSD(T)] RC_R11_strecker_uncat done T1={sp_rc['diagnostics']['T1_cc-pVDZ']:.5f} ({sp_rc['total_wall_s']:.1f}s)")

    methods = ("RHF_cc-pVDZ", "MP2_cc-pVDZ", "CCSD_cc-pVDZ", "CCSD(T)_cc-pVDZ", "B3LYP_cc-pVDZ", "B3LYP_def2-TZVP")
    dE_ts_vs_sep: Dict[str, float] = {}
    dE_ts_vs_rc: Dict[str, float] = {}
    dE_rxn_sep: Dict[str, float] = {}
    for m in methods:
        e_sep = sp_ch2o["energies_ha"][m] + sp_hcn["energies_ha"][m]
        dE_ts_vs_sep[m] = round((sp_ts["energies_ha"][m] - e_sep) * hr.HA_TO_KCAL_MOL, 4)
        dE_ts_vs_rc[m] = round((sp_ts["energies_ha"][m] - sp_rc["energies_ha"][m]) * hr.HA_TO_KCAL_MOL, 4)
        dE_rxn_sep[m] = round((sp_prod["energies_ha"][m] - e_sep) * hr.HA_TO_KCAL_MOL, 4)

    dE_pcm_tzvp_sep = round(
        (ts_sp_tzvp_pcm["energy_ha"] - mon_ch2o["sp"]["energy_ha"] - mon_hcn["sp"]["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4
    )
    dE_pcm_tzvp_rc = round(
        (ts_sp_tzvp_pcm["energy_ha"] - r_sp_tzvp_pcm["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4
    )
    dE_pcm_tzvp_rxn = round(
        (mon_hoch2cn["sp"]["energy_ha"] - mon_ch2o["sp"]["energy_ha"] - mon_hcn["sp"]["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4
    )

    # PCM solvation differential effect (same geometry, exact gas B3LYP/def2-TZVP vs DF-PCM B3LYP/def2-TZVP)
    solv_ddE_sep = round(dE_pcm_tzvp_sep - dE_ts_vs_sep["B3LYP_def2-TZVP"], 4)
    solv_ddE_rc = round(dE_pcm_tzvp_rc - dE_ts_vs_rc["B3LYP_def2-TZVP"], 4)
    # Composite CCSD(T)/cc-pVDZ(gas) + PCM solvation shift
    dE_composite_sep = round(dE_ts_vs_sep["CCSD(T)_cc-pVDZ"] + solv_ddE_sep, 4)
    dE_composite_rc = round(dE_ts_vs_rc["CCSD(T)_cc-pVDZ"] + solv_ddE_rc, 4)

    t1_vals = {
        "CH2O": sp_ch2o["diagnostics"]["T1_cc-pVDZ"],
        "HCN": sp_hcn["diagnostics"]["T1_cc-pVDZ"],
        "HOCH2CN": sp_prod["diagnostics"]["T1_cc-pVDZ"],
        "RC_R11_strecker_uncat": sp_rc["diagnostics"]["T1_cc-pVDZ"],
        "TS_R11_strecker_uncat": sp_ts["diagnostics"]["T1_cc-pVDZ"],
    }
    max_t1 = max(t1_vals.values())

    return {
        "level": "Gas-phase CCSD(T)/cc-pVDZ (frozen 1s core C/N/O) // DF-B3LYP/def2-SVP(IEF-PCM eps=78.4)",
        "symmetry_flag": False,
        "core_freezing": "1s frozen for C/N/O; H all correlated",
        "T1_formula": "Lee & Taylor (1989): ||t1||_F / sqrt(N_corr_elec); single-ref threshold < 0.02",
        "T1_diagnostics_cc_pVDZ": t1_vals,
        "max_T1_cc_pVDZ": max_t1,
        "all_T1_single_ref_ok": bool(max_t1 < 0.02),
        "ts_T1_single_ref_ok": bool(sp_ts["diagnostics"]["T1_cc-pVDZ"] < 0.02),
        "dE_gas_TS_minus_sep_CH2O_HCN_kcal_mol": dE_ts_vs_sep,
        "dE_gas_TS_minus_RC_kcal_mol": dE_ts_vs_rc,
        "dE_gas_rxn_HOCH2CN_minus_sep_kcal_mol": dE_rxn_sep,
        "dE_B3LYP_TZVP_minus_CCSDT_DZ_sep_kcal_mol": round(
            dE_ts_vs_sep["B3LYP_def2-TZVP"] - dE_ts_vs_sep["CCSD(T)_cc-pVDZ"], 4
        ),
        "dE_B3LYP_TZVP_minus_CCSDT_DZ_rc_kcal_mol": round(
            dE_ts_vs_rc["B3LYP_def2-TZVP"] - dE_ts_vs_rc["CCSD(T)_cc-pVDZ"], 4
        ),
        "dE_B3LYP_TZVP_minus_CCSDT_DZ_rxn_kcal_mol": round(
            dE_rxn_sep["B3LYP_def2-TZVP"] - dE_rxn_sep["CCSD(T)_cc-pVDZ"], 4
        ),
        "dE_PCM_DF_B3LYP_TZVP_TS_minus_sep_kcal_mol": dE_pcm_tzvp_sep,
        "dE_PCM_DF_B3LYP_TZVP_TS_minus_RC_kcal_mol": dE_pcm_tzvp_rc,
        "dE_PCM_DF_B3LYP_TZVP_rxn_kcal_mol": dE_pcm_tzvp_rxn,
        "PCM_solvation_shift_on_barrier_sep_kcal_mol": solv_ddE_sep,
        "PCM_solvation_shift_on_barrier_rc_kcal_mol": solv_ddE_rc,
        "composite_CCSDT_plus_PCM_shift_sep_kcal_mol": dE_composite_sep,
        "composite_CCSDT_plus_PCM_shift_rc_kcal_mol": dE_composite_rc,
        "note": (
            "Strict gas-phase comparison avoids PCM/gas mixing. Because TS_R11_strecker_uncat "
            "is strongly zwitterionic in IEF-PCM, gas-phase electronic barrier vs neutral CH2O+HCN "
            "is much higher than in water; PCM_solvation_shift captures dielectric stabilization "
            "(B3LYP/TZVP PCM minus exact-JK B3LYP/TZVP gas at identical geometries)."
        ),
        "species_wavefunctions": {
            "CH2O": sp_ch2o,
            "HCN": sp_hcn,
            "HOCH2CN": sp_prod,
            "RC_R11_strecker_uncat": sp_rc,
            "TS_R11_strecker_uncat": sp_ts,
        },
        "wall_s": round(time.time() - t0, 2),
    }


def _complete_irc_sp_kinetics(
    name: str,
    spec: Dict[str, Any],
    ts_res: Dict[str, Any],
    monomer_caches: Dict[str, Dict[str, Dict[str, Any]]],
    dist_pairs: Sequence[Tuple[int, int]],
) -> Dict[str, Any]:
    """Run bidirectional IRC, monomers, TZVP SPs, native thermo cross-checks, kinetics, KIE."""
    t0 = time.time()
    tier = spec["tier"]
    opt_basis, sp_basis = r4.basis_pair_for_tier(tier)
    syms = spec["symbols"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])

    # Conservation checks
    r_mon_syms = [s for m in spec["reactant_monomers"] for s in r4.MONOMER_DEFS[m]["symbols"]]
    r_mon_q = sum(int(r4.MONOMER_DEFS[m]["charge"]) for m in spec["reactant_monomers"])
    r_mon_sp = [int(r4.MONOMER_DEFS[m]["spin"]) for m in spec["reactant_monomers"]]
    p_mon_syms = [s for m in spec["product_monomers"] for s in r4.MONOMER_DEFS[m]["symbols"]]
    p_mon_q = sum(int(r4.MONOMER_DEFS[m]["charge"]) for m in spec["product_monomers"])
    p_mon_sp = [int(r4.MONOMER_DEFS[m]["spin"]) for m in spec["product_monomers"]]
    acb_mon = hr.verify_atom_charge_balance(
        r_mon_syms, r_mon_q, sum(r_mon_sp),
        syms, charge, spin,
        p_mon_syms, p_mon_q, sum(p_mon_sp),
    )
    spin_strict = r4.verify_reaction_spin_balance(r_mon_sp, spin, p_mon_sp)
    acb_mon["spin_strict_check"] = spin_strict
    if not (acb_mon["balanced"] and spin_strict["spin_ok"]):
        raise ValueError(f"{name} failed atom/charge/spin conservation: {acb_mon}")

    # Bidirectional IRC (15 frames, ±0.10 A along mass-weighted imaginary mode)
    _log(f"[{name}] starting bidirectional IRC (±0.10 A, 15 frames, fmax=0.015 eV/A)...")
    with r4.df_pcm_env():
        irc_res = hr.verify_irc_connectivity(
            syms,
            ts_res,
            reactant_ref=None,
            product_ref=None,
            delta_A=0.10,
            irc_fmax_eV_A=0.015,
            n_path_frames=15,
            max_steps_stage1=12,
            max_steps_stage2=35,
        )

    ep_a = irc_res["reactant_endpoint"]
    ep_b = irc_res["product_endpoint"]

    # Optimize basis/grid-matched monomers (seed HOCH2CN from matching IRC endpoint if single-molecule product!)
    mc = monomer_caches.setdefault(tier, {})
    for m in spec["reactant_monomers"]:
        if m not in mc:
            mc[m] = _build_monomer_with_optional_seed(m, tier=tier)

    # Identify which endpoint matches reactant vs product via covalent bonds
    r_target_bonds = Counter()
    for m in spec["reactant_monomers"]:
        mo = mc[m]["opt"]
        r_target_bonds.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))

    ba = Counter(hr.covalent_bond_signature(syms, ep_a["coords_ang"]))
    bb = Counter(hr.covalent_bond_signature(syms, ep_b["coords_ang"]))

    def _bond_dist(c1: Counter, c2: Counter) -> int:
        return sum(abs(c1[k] - c2[k]) for k in (set(c1.keys()) | set(c2.keys())))

    # For HOCH2CN seed, check which endpoint is closer to product monomer count (1 fragment vs 2)
    prod_seed_override = None
    if spec["product_monomers"] == ["HOCH2CN"]:
        # Compare against reference HOCH2CN guess bond signature
        ref_p_sig = Counter(hr.covalent_bond_signature(
            r4.MONOMER_DEFS["HOCH2CN"]["symbols"],
            np.asarray(r4.MONOMER_DEFS["HOCH2CN"]["coords"], dtype=float),
        ))
        da_p = _bond_dist(ba, ref_p_sig)
        db_p = _bond_dist(bb, ref_p_sig)
        if db_p <= da_p and db_p <= 1:
            prod_seed_override = ep_b["coords_ang"]
        elif da_p < db_p and da_p <= 1:
            prod_seed_override = ep_a["coords_ang"]

    for m in spec["product_monomers"]:
        if m not in mc:
            so = prod_seed_override if (m == "HOCH2CN" and prod_seed_override is not None) else None
            mc[m] = _build_monomer_with_optional_seed(m, tier=tier, seed_override=so)

    p_target_bonds = Counter()
    for m in spec["product_monomers"]:
        mo = mc[m]["opt"]
        p_target_bonds.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))

    score_ab = _bond_dist(ba, r_target_bonds) + _bond_dist(bb, p_target_bonds)
    score_ba = _bond_dist(bb, r_target_bonds) + _bond_dist(ba, p_target_bonds)
    swapped = score_ba < score_ab
    if swapped:
        r_res, p_res = ep_b, ep_a
        raw_f = list(reversed(irc_res["xyz_path_frames"]))
        e_ref = float(r_res["energy_ha"])
        frames = [
            {
                "frame": idx,
                "label": "reactant" if idx == 0 else ("TS" if idx == len(raw_f) // 2 else ("product" if idx == len(raw_f) - 1 else f"path_{idx}")),
                "energy_ha": fr["energy_ha"],
                "rel_energy_kcal_mol": round((fr["energy_ha"] - e_ref) * hr.HA_TO_KCAL_MOL, 4),
                "coords_ang": fr["coords_ang"],
            }
            for idx, fr in enumerate(raw_f)
        ]
    else:
        r_res, p_res = ep_a, ep_b
        frames = irc_res["xyz_path_frames"]

    r_res["coords_ang"] = r_res["coords_ang"] - r4.center_of_mass_ang(syms, r_res["coords_ang"])
    p_res["coords_ang"] = p_res["coords_ang"] - r4.center_of_mass_ang(syms, p_res["coords_ang"])
    r4._refresh_com_dipole(r_res)
    r4._refresh_com_dipole(p_res)

    r_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(syms, r_res["coords_ang"])]
    p_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(syms, p_res["coords_ang"])]
    bond_change = r_bonds != p_bonds
    bond_mismatch = int(min(score_ab, score_ba))
    _log(
        f"[{name}] IRC DONE connected={irc_res['irc_connected']} bond_change={bond_change} "
        f"swapped={swapped} r_Nimag={r_res['n_imag']} p_Nimag={p_res['n_imag']} "
        f"mismatch={bond_mismatch} r_bonds={r_bonds} p_bonds={p_bonds}"
    )

    # Upgrade RC, TS, PC to def2-TZVP SP (grid=3, leb=17)
    _log(f"[{name}] running DF-{r4.XC}/{sp_basis} (grid={r4.SP_GRID_LEVEL}, leb={r4.LEBEDEV_ORDER}) IEF-PCM SPs...")
    sp_r = r4.compute_sp(syms, r_res["coords_ang"], sp_basis=sp_basis, charge=charge, spin=spin)
    sp_t = r4.compute_sp(syms, ts_res["coords_ang"], sp_basis=sp_basis, charge=charge, spin=spin)
    sp_p = r4.compute_sp(syms, p_res["coords_ang"], sp_basis=sp_basis, charge=charge, spin=spin)

    # Native PySCF thermo.thermo() cross-checks (BUG-R4-03 + BUG-R4-07 fixed)
    tx_r = r4.native_pyscf_thermo_crosscheck(r_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_t = r4.native_pyscf_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_p = r4.native_pyscf_thermo_crosscheck(p_res, T_K=298.15, P_atm=1.0, rot_sym=1)

    # Kinetics (opt basis & SP//opt basis)
    sep_mons = [mc[m] for m in spec["reactant_monomers"]]
    kin_opt = hr.compute_eyring_tunneling_kinetics(
        r_res, ts_res, p_res, T_list_K=(298.15, 353.15),
        reactant_sigma=1, ts_sigma=1, product_sigma=1,
    )
    kin_opt = r4._enrich_kinetics(
        kin_opt, sep_mons, ts_res, r_res, p_res,
        n_solvent_partners=spec["n_solvent_partners"],
        partner_conc_M=spec["partner_conc_M"],
    )

    e_ov_sp = {
        "reactant": sp_r["energy_ha"],
        "ts": sp_t["energy_ha"],
        "product": sp_p["energy_ha"],
        "sep": [m["sp"]["energy_ha"] for m in sep_mons],
    }
    kin_sp = hr.compute_eyring_tunneling_kinetics(
        r_res, ts_res, p_res, T_list_K=(298.15, 353.15),
        reactant_sigma=1, ts_sigma=1, product_sigma=1,
        energy_override_ha=e_ov_sp,
    )
    kin_sp = r4._enrich_kinetics(
        kin_sp, sep_mons, ts_res, r_res, p_res,
        n_solvent_partners=spec["n_solvent_partners"],
        partner_conc_M=spec["partner_conc_M"],
        e_override=e_ov_sp,
    )

    # Separated-monomer dG_rxn (SP//opt)
    p_mons = [mc[m] for m in spec["product_monomers"]]
    dG_rxn_sep = {}
    for T_K in (298.15, 353.15):
        g_p = sum(r4._g1M_from_monomer(m, T_K) for m in p_mons)
        g_r = sum(r4._g1M_from_monomer(m, T_K) for m in sep_mons)
        dG_rxn_sep[f"{T_K:.2f}K"] = round((g_p - g_r) * hr.HA_TO_KCAL_MOL, 4)

    acb_irc = hr.verify_atom_charge_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"],
        ts_res["symbols"], ts_res["charge"], ts_res["spin"],
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )
    acb_irc["spin_strict_check"] = r4.verify_reaction_spin_balance([r_res["spin"]], ts_res["spin"], [p_res["spin"]])

    # Bonus single-H KIE for the highest-participation H atom
    top_h_idx = max(ts_res["h_imag_participation"].items(), key=lambda kv: kv[1])[0] if ts_res["h_imag_participation"] else None
    kie_top_h = _compute_single_h_kie(r_res, ts_res, p_res, int(top_h_idx)) if top_h_idx is not None else None

    k298 = kin_sp["by_temperature"]["298.15K"]
    k353 = kin_sp["by_temperature"]["353.15K"]

    rc_ser = r4._serialize_stationary(r_res)
    ts_ser = r4._serialize_stationary(ts_res)
    pc_ser = r4._serialize_stationary(p_res)
    rc_ser["key_distances_A"] = _key_distances(syms, r_res["coords_ang"], dist_pairs)
    ts_ser["key_distances_A"] = _key_distances(syms, ts_res["coords_ang"], dist_pairs)
    pc_ser["key_distances_A"] = _key_distances(syms, p_res["coords_ang"], dist_pairs)
    ts_ser["h_imag_participation"] = {str(k): round(float(v), 4) for k, v in ts_res["h_imag_participation"].items()}
    ts_ser["dipole_com_vec_debye"] = ts_res["dipole_com_vec_debye"]

    # Honest irc_verified: requires both minima, distinct, balanced, spin ok, and real bond change
    irc_honest_ok = bool(
        irc_res["irc_connected"]
        and acb_irc["balanced"]
        and acb_irc["spin_strict_check"]["spin_ok"]
        and bond_change
        and bond_mismatch == 0
    )

    record = {
        "id": name,
        "equation": spec["equation"],
        "category": spec["category"],
        "ring_type": spec["ring_type"],
        "basis_tier": tier,
        "opt_basis": opt_basis,
        "sp_basis": sp_basis,
        "reactant_monomers": spec["reactant_monomers"],
        "product_monomers": spec["product_monomers"],
        "n_atoms": len(syms),
        "charge": charge,
        "spin": spin,
        "ts_verified": bool(ts_res["ts_verified"]),
        "ts_converged_tight_0p008": bool(ts_res.get("converged_tight_0p008", False)),
        "irc_verified": irc_honest_ok,
        "irc_connected_raw": bool(irc_res["irc_connected"]),
        "bond_change_observed": bool(bond_change),
        "bond_signature_mismatch_score": bond_mismatch,
        "reactant_bonds": r_bonds,
        "product_bonds": p_bonds,
        "irc_orientation_swapped": bool(swapped),
        "atom_charge_balance": acb_mon,
        "atom_charge_balance_irc": acb_irc,
        "reactant": rc_ser,
        "ts": ts_ser,
        "product": pc_ser,
        "xyz_blocks": {
            "reactant": r4._build_xyz_block(syms, r_res["coords_ang"], f"{name} RC {opt_basis} E={r_res['energy_ha']:.6f}"),
            "ts": r4._build_xyz_block(syms, ts_res["coords_ang"], f"{name} TS {opt_basis} nu*={ts_res['imag_freq_cm1']:.2f}cm-1 E={ts_res['energy_ha']:.6f}"),
            "product": r4._build_xyz_block(syms, p_res["coords_ang"], f"{name} PC {opt_basis} E={p_res['energy_ha']:.6f}"),
        },
        "sp_single_points": {"reactant": sp_r, "ts": sp_t, "product": sp_p},
        "native_thermo_crosscheck": {"reactant": tx_r, "ts": tx_t, "product": tx_p},
        "dG_rxn_separated_1M_298K_sp_kcal_mol": dG_rxn_sep["298.15K"],
        "dG_rxn_separated_1M_353K_sp_kcal_mol": dG_rxn_sep["353.15K"],
        "thermodynamic_closure_err_298K_kcal_mol": k298["thermodynamic_closure_err_kcal_mol"],
        "thermodynamic_closure_err_353K_kcal_mol": k353["thermodynamic_closure_err_kcal_mol"],
        "KIE_top_H_only": kie_top_h,
        "kinetics_opt": kin_opt,
        "kinetics_sp": kin_sp,
        "irc_path_summary": {
            "both_endpoints_minima": bool(irc_res["both_endpoints_minima"]),
            "endpoints_distinct": bool(irc_res["endpoints_distinct"]),
            "delta_A": irc_res["delta_A"],
            "n_path_frames": len(frames),
            "ts_frame_index": len(frames) // 2,
            "xyz_path_frames": frames,
        },
        "wall_s": round(time.time() - t0, 2),
        "_raw": {"r_res": r_res, "p_res": p_res, "sp_r": sp_r, "sp_t": sp_t, "sp_p": sp_p},
    }

    # Save s3 checkpoint (keep s2 history intact)
    with open(CKPT_DIR / f"s3_ts_{name}.pkl", "wb") as fp:
        pickle.dump({"record": {k: v for k, v in record.items() if k != "_raw"}, "ts_res": ts_res, "r_res": r_res, "p_res": p_res}, fp)
    with open(CKPT_DIR / f"s3_ts_{name}.json", "w", encoding="utf-8") as fj:
        json.dump({k: v for k, v in record.items() if k != "_raw"}, fj, indent=2)

    _log(
        f"[{name}] COMPLETE TZVP//SVP | irc_verified={irc_honest_ok} (mismatch={bond_mismatch}) | "
        f"298K dG‡(complex)={k298['dG_dag_fwd_rrho_kcal_mol']:.4f} dG‡(1M)={k298['separated_multimolecular']['dG_dag_1M_rrho_kcal_mol']:.4f} "
        f"dG_rxn(complex)={k298['dG_rxn_rrho_kcal_mol']:.4f} t1/2={k298['primary_half_life_human']} "
        f"({k298['primary_tunneling_method']}) closure={k298['thermodynamic_closure_err_kcal_mol']:.1e} "
        f"tx_ts={tx_t['diff_hr_minus_native_kcal_mol']:+.4f}"
    )
    return record


def _save_outputs(
    ts_records: Dict[str, Any],
    monomer_caches: Dict[str, Dict[str, Dict[str, Any]]],
    ccsdt_xchk: Optional[Dict[str, Any]],
    r08_status: Dict[str, Any],
    t_start: float,
) -> None:
    clean_ts = {k: {kk: vv for kk, vv in v.items() if kk != "_raw"} for k, v in ts_records.items()}
    mon_summary: Dict[str, Any] = {}
    max_tx_err = 0.0
    for tier, mc in monomer_caches.items():
        mon_summary[tier] = {}
        for mname, m in mc.items():
            tx = m["native_thermo_crosscheck"]
            max_tx_err = max(max_tx_err, abs(tx["diff_hr_minus_native_kcal_mol"]))
            mon_summary[tier][mname] = {
                "sigma": m["sigma"],
                "seed_source": m["seed_source"],
                "stationary": r4._serialize_stationary(m["opt"]),
                "sp": m["sp"],
                "native_thermo_crosscheck": tx,
            }
    for v in clean_ts.values():
        for part in ("reactant", "ts", "product"):
            tx = v.get("native_thermo_crosscheck", {}).get(part)
            if tx:
                max_tx_err = max(max_tx_err, abs(tx["diff_hr_minus_native_kcal_mol"]))

    # Comparison vs Rung 3 anchor
    h2h: Dict[str, Any] = {}
    for k, v in clean_ts.items():
        if v.get("kinetics_sp"):
            b298 = v["kinetics_sp"]["by_temperature"]["298.15K"]
            b353 = v["kinetics_sp"]["by_temperature"]["353.15K"]
            dg = float(b298["dG_dag_fwd_rrho_kcal_mol"])
            kp = float(b298["primary_k_s_inv"])
            h2h[k] = {
                "basis": f"{v['sp_basis']}//{v['opt_basis']}",
                "dG_dag_unimol_298K_kcal_mol": dg,
                "ddG_dag_minus_TS8_kcal_mol": round(dg - r4.RUNG3_TS8_ANCHOR["dG_dag_fwd_rrho_kcal_mol"], 4),
                "dG_dag_1M_298K_kcal_mol": b298["separated_multimolecular"]["dG_dag_1M_rrho_kcal_mol"],
                "dG_dag_partner_conc_298K_kcal_mol": b298["separated_multimolecular"]["dG_dag_at_partner_conc_rrho_kcal_mol"],
                "t_half_unimol_298K_human": b298["primary_half_life_human"],
                "t_half_unimol_353K_human": b353["primary_half_life_human"],
                "t_half_partner_conc_298K_human": b298["separated_multimolecular"]["half_life_pseudo_human"],
                "unimol_rate_ratio_over_TS8_eckart": kp / r4.RUNG3_TS8_ANCHOR["k_eckart_298K_s_inv"],
            }

    payload = {
        "schema_version": "3.0",
        "rung": 4,
        "sprint": 3,
        "cycle_id": "exp21_rung4_self_copying_loop_marathon",
        "worker": "Quantum TS Worker A (prebiotic_tar_chemist)",
        "method": {
            "opt_hess_irc": f"DF-{r4.XC}/{r4.OPT_BASIS_NEUTRAL} (auxbasis={r4.DF_AUXBASIS}) + {r4.SOLVENT_MODEL}(eps={r4.EPS_298}, leb={r4.LEBEDEV_ORDER}, grid={r4.OPT_GRID_LEVEL}, conv_tol={r4.CONV_TOL_FINAL})",
            "sp_upgrade": f"DF-{r4.XC}/{r4.SP_BASIS_NEUTRAL} (auxbasis={r4.DF_AUXBASIS}) + {r4.SOLVENT_MODEL}(eps={r4.EPS_298}, leb={r4.LEBEDEV_ORDER}, grid={r4.SP_GRID_LEVEL}, conv_tol={r4.CONV_TOL_FINAL})",
            "ccsdt_ts_crosscheck": "Gas-phase CCSD(T)/cc-pVDZ (frozen 1s core) // DF-B3LYP/def2-SVP(IEF-PCM)",
            "symmetry": False,
            "pyscf_threads": 1,
            "zero_fitted_rate_constants": True,
        },
        "declared_assumptions": [
            f"T=298.15 K (pKw={r4.PKW_298}) and 353.15 K (pKw={r4.PKW_353}); eps=78.4 reused at 353.15 K (real liquid water ~{r4.EPS_353_REF}).",
            "RRHO primary with Grimme quasi-RRHO side-by-side; Wigner conservative primary when |nu*|>1800 cm^-1 or kappa_eckart>1000.",
            "Gas-phase CCSD(T)/cc-pVDZ evaluates identical PCM-relaxed geometries to prevent solvent/gas mixing; PCM shift estimated via B3LYP/def2-TZVP(PCM) minus B3LYP/def2-TZVP(gas).",
        ],
        "summary": {
            "ts_verified_n_imag_1": [k for k, v in clean_ts.items() if v.get("ts_verified")],
            "ts_irc_verified": [k for k, v in clean_ts.items() if v.get("irc_verified")],
            "ccsdt_ts_crosscheck_completed": ccsdt_xchk is not None,
            "ts_r08_taut_status": r08_status,
            "max_thermo_crosscheck_err_kcal_mol": round(max_tx_err, 5),
            "total_scf_calls": r4._SCF_COUNT,
            "elapsed_wall_s": round(time.time() - t_start, 2),
        },
        "rung3_anchor": r4.RUNG3_TS8_ANCHOR,
        "head_to_head_vs_TS8": h2h,
        "monomers_by_basis_tier": mon_summary,
        "transition_states": clean_ts,
        "ccsdt_ts_crosscheck": ccsdt_xchk,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _log(f"Wrote {OUTPUT_JSON.relative_to(REPO_ROOT)} (elapsed={time.time() - t_start:.1f}s)")


def main() -> None:
    global RUN_START
    RUN_START = time.time()
    deadline_epoch = RUN_START + SOFT_BUDGET_S

    _log(f"=== Rung 4 Sprint 3 Worker A START | soft_budget={SOFT_BUDGET_S/60.0:.1f} min ===")
    ts_specs = r4.build_ts_specs()
    monomer_caches: Dict[str, Dict[str, Dict[str, Any]]] = {"svp_tzvp": {}}
    ts_records: Dict[str, Any] = {}
    ccsdt_xchk: Optional[Dict[str, Any]] = None
    r08_status: Dict[str, Any] = {"status": "NOT_STARTED"}

    # ------------------------------------------------------------------
    # TASK 1: Finish TS_R11_strecker_uncat from Sprint 2 checkpoints
    # ------------------------------------------------------------------
    spec_r11 = ts_specs["TS_R11_strecker_uncat"]
    st_pkl = CKPT_DIR / "s2_prfo_TS_R11_strecker_uncat_state.pkl"
    ts_only_pkl = CKPT_DIR / "s2_TS_R11_strecker_uncat_ts_only.pkl"
    with open(st_pkl, "rb") as f:
        st34 = pickle.load(f)
    with open(ts_only_pkl, "rb") as f:
        ts35 = pickle.load(f)

    s3_ts_only_pkl = CKPT_DIR / "s3_TS_R11_strecker_uncat_ts_only.pkl"
    if s3_ts_only_pkl.exists():
        with open(s3_ts_only_pkl, "rb") as f:
            ts_r11 = pickle.load(f)
        _log(f"[TS_R11_strecker_uncat] loaded s3_ts_only cache verified={ts_r11['ts_verified']} max_f={ts_r11['max_force_eV_A']:.4f}")
    else:
        _log(
            f"[TS_R11_strecker_uncat] resuming from step 34 (max_f={st34['history'][-1]['max_force_eV_A']:.4f} eV/A) "
            f"+ exact Hessian from s2 ts_only (N_imag={ts35['n_imag']}, nu*={ts35['imag_freq_cm1']:.2f} cm-1)"
        )
        ts_r11 = _finish_ts_prfo_from_exact_seed(
            "TS_R11_strecker_uncat",
            spec_r11["symbols"],
            init_coords=st34["coords_ang"],
            init_e_ha=st34["e_ha"],
            init_grad=st34["grad"],
            init_H_2d=ts35["hessian_ha_bohr2"],
            init_dm0=st34["dm0"],
            prev_mode_mw=ts35["imag_mode_mw"],
            opt_basis=r4.OPT_BASIS_NEUTRAL,
            charge=0,
            spin=0,
            max_steps=12,
            init_trust_A=0.025,
            tight_fmax_eV_A=0.008,
            tight_rms_eV_A=0.0035,
            accept_fmax_eV_A=0.020,
            imag_freq_ceiling_cm1=-50.0,
            deadline_epoch=deadline_epoch - 300.0,
        )
        with open(s3_ts_only_pkl, "wb") as f:
            pickle.dump(ts_r11, f)

    r11_pairs = [(0, 4), (0, 1), (1, 6), (4, 6), (4, 5)]
    if ts_r11["ts_verified"]:
        rec_r11 = _complete_irc_sp_kinetics("TS_R11_strecker_uncat", spec_r11, ts_r11, monomer_caches, r11_pairs)
        ts_records["TS_R11_strecker_uncat"] = rec_r11
        _save_outputs(ts_records, monomer_caches, ccsdt_xchk, r08_status, RUN_START)

        # CCSD(T)/cc-pVDZ gas-phase TS barrier cross-check
        rem_for_cc = deadline_epoch - time.time()
        if rem_for_cc >= 35.0:
            raw = rec_r11["_raw"]
            mc_n = monomer_caches["svp_tzvp"]
            ccsdt_xchk = _run_ccsdt_ts_crosscheck(
                ts_r11, raw["r_res"], raw["p_res"],
                mc_n["CH2O"], mc_n["HCN"], mc_n["HOCH2CN"],
                raw["sp_t"], raw["sp_r"], raw["sp_p"],
            )
            _save_outputs(ts_records, monomer_caches, ccsdt_xchk, r08_status, RUN_START)
        else:
            _log(f"[CCSD(T)] skipped — only {rem_for_cc:.1f}s remaining")
    else:
        _log(f"[TS_R11_strecker_uncat] WARNING: not verified (max_f={ts_r11['max_force_eV_A']:.4f}, N_imag={ts_r11['n_imag']}, nu*={ts_r11['imag_freq_cm1']:.2f})")
        ts_records["TS_R11_strecker_uncat"] = {
            "id": "TS_R11_strecker_uncat",
            "equation": spec_r11["equation"],
            "ts_verified": False,
            "irc_verified": False,
            "ts": r4._serialize_stationary(ts_r11),
            "failure_reason": f"max_f={ts_r11['max_force_eV_A']:.4f} eV/A, N_imag={ts_r11['n_imag']}, nu*={ts_r11['imag_freq_cm1']:.2f}",
        }
        _save_outputs(ts_records, monomer_caches, ccsdt_xchk, r08_status, RUN_START)

    # ------------------------------------------------------------------
    # TASK 2: Refine TS_R08_taut ONLY if >= 4.0 minutes remain
    # ------------------------------------------------------------------
    rem_s = deadline_epoch - time.time()
    _log(f"[Budget check] elapsed={(time.time()-RUN_START)/60.0:.2f} min, remaining={rem_s/60.0:.2f} min (need >= 4.00 min for TS_R08_taut)")
    if rem_s >= MIN_REMAINING_FOR_R08_S:
        spec_r08 = ts_specs["TS_R08_taut"]
        _log("[TS_R08_taut] Starting P-RFO from HF/3-21G seed (9 atoms C1H5N1O2, q=0, DF-B3LYP/def2-SVP IEF-PCM)...")
        ts_r08, hit_budget = r4.find_ts_checkpointed(
            "TS_R08_taut",
            spec_r08["symbols"],
            np.asarray(spec_r08["coords_A"], dtype=float),
            opt_basis=r4.OPT_BASIS_NEUTRAL,
            charge=0,
            spin=0,
            max_steps=35,
            max_step_A=0.06,
            hess_refresh_every=20,
            fmax_eV_A=0.015,
            rms_fmax_eV_A=0.008,
            imag_freq_ceiling_cm1=-50.0,
            deadline_epoch=deadline_epoch - 30.0,
        )
        if hit_budget or ts_r08 is None:
            r08_status = {
                "status": "PARTIAL_PRFO_CHECKPOINTED",
                "reason": f"Hit soft wall-clock budget; saved resume checkpoint at checkpoints/s2_prfo_TS_R08_taut_state.pkl",
            }
        elif ts_r08["ts_verified"]:
            r08_pairs = [(0, 2), (0, 4), (4, 5), (5, 6), (6, 8), (2, 8)]
            if (deadline_epoch - time.time()) >= 150.0:
                rec_r08 = _complete_irc_sp_kinetics("TS_R08_taut", spec_r08, ts_r08, monomer_caches, r08_pairs)
                ts_records["TS_R08_taut"] = rec_r08
                r08_status = {"status": "COMPLETE", "ts_verified": True, "irc_verified": rec_r08["irc_verified"]}
            else:
                with open(CKPT_DIR / "s3_TS_R08_taut_ts_only.pkl", "wb") as f:
                    pickle.dump(ts_r08, f)
                ts_records["TS_R08_taut"] = {
                    "id": "TS_R08_taut",
                    "equation": spec_r08["equation"],
                    "ts_verified": True,
                    "irc_verified": False,
                    "ts": r4._serialize_stationary(ts_r08),
                    "reason": "TS converged & N_imag=1 verified; <150 s left for IRC + monomers + TZVP SP.",
                }
                r08_status = {"status": "TS_ONLY_VERIFIED_IRC_DEFERRED", "ts_verified": True, "irc_verified": False}
        else:
            ts_records["TS_R08_taut"] = {
                "id": "TS_R08_taut",
                "equation": spec_r08["equation"],
                "ts_verified": False,
                "irc_verified": False,
                "ts": r4._serialize_stationary(ts_r08),
                "reason": f"max_f={ts_r08['max_force_eV_A']:.4f}, N_imag={ts_r08['n_imag']}, nu*={ts_r08['imag_freq_cm1']:.2f}",
            }
            r08_status = {"status": "TS_UNVERIFIED", "ts_verified": False, "irc_verified": False}
    else:
        r08_status = {
            "status": "DEFERRED_FOR_BUDGET",
            "remaining_min_after_task1": round(rem_s / 60.0, 2),
            "threshold_min": 4.0,
        }

    _save_outputs(ts_records, monomer_caches, ccsdt_xchk, r08_status, RUN_START)
    _log(f"=== Rung 4 Sprint 3 Worker A DONE | elapsed={(time.time()-RUN_START)/60.0:.2f} min ===")


if __name__ == "__main__":
    main()
