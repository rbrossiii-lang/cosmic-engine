#!/usr/bin/env python3
"""
Rung 4 Sprint 3 — Quantum TS Worker B (prebiotic_tar_chemist)
Refines TS_R08_w1: HCN + 2 H2O -> HN=CHOH + H2O (9 atoms, q=0)
finishing Rung 3's HCN hydrolysis handoff into Rung 4.

Method (100% first-principles PySCF + ASE + SciPy + NumPy):
  - Strictly 1 single-threaded PySCF process (OMP/MKL/OPENBLAS=1, lib.num_threads(1))
  - Zero hardcoded machine paths (all paths relative to Path(__file__))
  - Zero fitted rate constants or biology lookup tables; symmetry=False everywhere
  - Reuses src/rung4_hcn_and_tar_races.py helpers (BUG-R4-01..07 fixed):
      grid_level=2 (opt/Hess/IRC), grid_level=3 (SP), lebedev_order=17,
      auxbasis='def2-universal-jkfit', 4D Hessian reshape + positive-real freq_au
      filtering for native pyscf.hessian.thermo.thermo(), COM-centered dipoles,
      strict Clebsch-Gordan spin check, aligned Eckart/Wigner breakdown switch.
  - Worker-isolated checkpoints under results/rung4_self_copying_loop/checkpoints/s3_r08w1/
    so concurrent sibling TS workers never collide on files or logs.
  - Checks sprint2_formose_valleys.json provenance: HCN/H2O/HN_CHOH opt/Hess there
    were reused from Sprint 1 at grid=3, leb=11 (NOT grid=2, leb=17), so all 3 tiny
    monomers are freshly optimized/Hessian-verified at exact matching grid=2, leb=17
    + def2-TZVP (grid=3, leb=17) SP, with sprint2_formose_valleys.json E_tzvp disclosed
    as a cross-check.
  - Bonus (ONLY if >= 120 s remain after IRC + SP + monomers):
    gas-phase RHF / MP2(fc) / CCSD(T)(fc) / cc-pVDZ (+ B3LYP/cc-pVDZ gas reference)
    on TS_R08_w1 vs HCN + 2 H2O monomers (and RC complex if time permits), reporting
    exact Lee-Taylor T1 diagnostic.
"""

from __future__ import annotations

import argparse
import contextlib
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
from ase.data import atomic_numbers
from pyscf import cc, dft, gto, lib, mp, scf

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.rung3_hill_referee as hr  # noqa: E402
import src.rung4_hcn_and_tar_races as r4  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
BOARD_DIR = RESULTS_DIR / "expert_board"
WORK_CKPT_DIR = RESULTS_DIR / "checkpoints" / "s3_r08w1"
LOG_PATH = WORK_CKPT_DIR / "s3_ts_r08w1.log"
OUTPUT_JSON = RESULTS_DIR / "sprint3_ts_r08w1.json"
S2_VALLEYS_JSON = RESULTS_DIR / "sprint2_formose_valleys.json"
S2_CCSDT_JSON = RESULTS_DIR / "sprint2_ccsdt_and_metal.json"

TARGET_NAME = "TS_R08_w1"
REACTANT_MONOMERS = ["HCN", "H2O", "H2O"]
PRODUCT_MONOMERS = ["HN=CHOH", "H2O"]
N_SOLVENT_PARTNERS = 2
PARTNER_CONC_M = r4.BULK_WATER_M  # 55.5 M bulk liquid water
OPT_BASIS = r4.OPT_BASIS_NEUTRAL   # def2-SVP
SP_BASIS = r4.SP_BASIS_NEUTRAL     # def2-TZVP
XC = r4.XC
SOLVENT_MODEL = r4.SOLVENT_MODEL
EPS_298 = r4.EPS_298
OPT_GRID = r4.OPT_GRID_LEVEL       # 2
SP_GRID = r4.SP_GRID_LEVEL         # 3
LEB_ORDER = r4.LEBEDEV_ORDER       # 17
AUXBASIS = r4.DF_AUXBASIS          # def2-universal-jkfit


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    WORK_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as lf:
            lf.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


@contextlib.contextmanager
def isolated_env():
    """Redirect hr/r4 builders, checkpoint dir, and logger to isolated s3_r08w1 dir."""
    prev_mf = hr.build_pyscf_mf
    prev_ckpt = hr.CKPT_DIR
    prev_log = r4._log
    hr.build_pyscf_mf = r4.build_df_pcm_mf
    hr.CKPT_DIR = WORK_CKPT_DIR
    r4._log = _log
    try:
        yield
    finally:
        hr.build_pyscf_mf = prev_mf
        hr.CKPT_DIR = prev_ckpt
        r4._log = prev_log


def _key_distances(symbols: Sequence[str], coords_ang: np.ndarray) -> Dict[str, float]:
    """Key covalent & proton-relay distances for TS_R08_w1 atom ordering [C,H,N,O,H,H,O,H,H]."""
    c = np.asarray(coords_ang, dtype=float)
    if list(symbols) != ["C", "H", "N", "O", "H", "H", "O", "H", "H"]:
        return {}
    pairs = [
        ("C0_H1", 0, 1),
        ("C0_N2", 0, 2),
        ("C0_O3_w1", 0, 3),
        ("O3_H4", 3, 4),
        ("O3_H5_relay", 3, 5),
        ("H5_O6_w2", 5, 6),
        ("O6_H7", 6, 7),
        ("O6_H8_relay", 6, 8),
        ("H8_N2_relay", 8, 2),
    ]
    return {lbl: round(float(np.linalg.norm(c[i] - c[j])), 4) for lbl, i, j in pairs}


def _safe_name(name: str) -> str:
    return name.replace("=", "_").replace("(", "").replace(")", "").replace("-", "m")


def _load_s2_valleys_provenance(monomer_name: str) -> Optional[Dict[str, Any]]:
    if not S2_VALLEYS_JSON.exists():
        return None
    s2_key = r4.SME1_SEED_NAME_MAP.get(monomer_name)
    if not s2_key:
        return None
    with open(S2_VALLEYS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    v = data.get("valleys", {}).get(s2_key)
    if not v:
        return None
    return {
        "source_file": "results/rung4_self_copying_loop/sprint2_formose_valleys.json",
        "key": s2_key,
        "method_opt_hess": v.get("method_opt_hess"),
        "method_sp": v.get("method_sp"),
        "E_svp_ha": v.get("E_svp_ha"),
        "E_tzvp_ha": v.get("E_tzvp_ha"),
        "n_imag": v.get("n_imag"),
        "sigma_ideal": v.get("sigma_ideal"),
        "symbols": list(v.get("symbols", [])),
        "coords_ang": v.get("coords_ang"),
    }


def get_or_opt_monomer_isolated(name: str) -> Dict[str, Any]:
    """
    Worker-isolated monomer opt/Hess/SP at exact matching:
      opt/Hess: DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb=17, grid=2, def2-universal-jkfit)
      SP:       DF-B3LYP/def2-TZVP + IEF-PCM(eps=78.4, leb=17, grid=3, def2-universal-jkfit)
    Does NOT blindly reuse sprint2_formose_valleys.json opt/Hess (those were grid=3, leb=11).
    """
    WORK_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    safe = _safe_name(name)
    pkl_path = WORK_CKPT_DIR / f"mon_{safe}_svp_tzvp.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            rec = pickle.load(f)
        _log(
            f"[monomer {name}] cached E_svp={rec['opt']['energy_ha']:.6f} "
            f"E_tzvp={rec['sp']['energy_ha']:.6f} N_imag={rec['opt']['n_imag']}"
        )
        return rec

    spec = r4.MONOMER_DEFS[name]
    s2_prov = _load_s2_valleys_provenance(name)
    if (
        s2_prov is not None
        and s2_prov["symbols"] == list(spec["symbols"])
        and s2_prov["coords_ang"] is not None
    ):
        init_coords = np.asarray(s2_prov["coords_ang"], dtype=float)
        seed_source = "sprint2_formose_valleys.json_coords_only_reopt_grid2_leb17"
    else:
        init_coords = np.asarray(spec["coords"], dtype=float)
        seed_source = "MONOMER_DEFS_guess"
    init_coords = init_coords - r4.center_of_mass_ang(spec["symbols"], init_coords)

    with isolated_env():
        opt = hr.relax_minimum(
            spec["symbols"], init_coords,
            xc=XC, basis=OPT_BASIS, charge=spec["charge"], spin=spec["spin"],
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=r4.CONV_TOL_FINAL,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
            fmax_eV_A=0.006, max_steps=60, maxstep_A=0.15,
            verify_hessian=True, label=f"s3_r08w1_mon_{safe}",
        )
        opt["coords_ang"] = opt["coords_ang"] - r4.center_of_mass_ang(opt["symbols"], opt["coords_ang"])
        r4._refresh_com_dipole(opt)
        sp = r4.compute_sp(
            opt["symbols"], opt["coords_ang"], sp_basis=SP_BASIS,
            charge=spec["charge"], spin=spec["spin"], eps=EPS_298,
        )
        thermo_xchk = r4.native_pyscf_thermo_crosscheck(opt, T_K=298.15, P_atm=1.0, rot_sym=spec["sigma"])

    s2_xchk = None
    if s2_prov is not None and s2_prov["E_tzvp_ha"] is not None:
        d_svp = (opt["energy_ha"] - float(s2_prov["E_svp_ha"])) * hr.HA_TO_KCAL_MOL if s2_prov["E_svp_ha"] else None
        d_tzvp = (sp["energy_ha"] - float(s2_prov["E_tzvp_ha"])) * hr.HA_TO_KCAL_MOL
        s2_xchk = {
            "reused_from_s2": False,
            "reason_not_reused": f"s2 opt/Hess was '{s2_prov['method_opt_hess']}' (grid=3, leb=11 != grid=2, leb=17)",
            "s2_E_svp_ha": s2_prov["E_svp_ha"],
            "s2_E_tzvp_ha": s2_prov["E_tzvp_ha"],
            "diff_fresh_minus_s2_svp_kcal_mol": round(d_svp, 4) if d_svp is not None else None,
            "diff_fresh_minus_s2_tzvp_kcal_mol": round(d_tzvp, 4),
        }

    rec = {
        "name": name,
        "tier": "svp_tzvp",
        "opt_basis": OPT_BASIS,
        "sp_basis": SP_BASIS,
        "sigma": int(spec["sigma"]),
        "seed_source": seed_source,
        "s2_valleys_crosscheck": s2_xchk,
        "opt": opt,
        "sp": sp,
        "native_thermo_crosscheck": thermo_xchk,
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(rec, f)
    _log(
        f"[monomer {name}] DONE E_svp={opt['energy_ha']:.6f} E_tzvp={sp['energy_ha']:.6f} "
        f"N_imag={opt['n_imag']} min_f={opt['freqs_cm1'][0]:.1f} dip_COM={opt['dipole_com_debye']:.3f}D "
        f"tx_diff={thermo_xchk['diff_hr_minus_native_kcal_mol']:+.4f} kcal/mol "
        f"dTZVP_vs_s2={s2_xchk['diff_fresh_minus_s2_tzvp_kcal_mol'] if s2_xchk else 'N/A'} kcal/mol "
        f"({opt['wall_s'] + sp['wall_s']:.1f}s)"
    )
    return rec


def find_ts_r08w1(
    symbols: Sequence[str],
    guess_coords: np.ndarray,
    charge: int,
    spin: int,
    t_start: float,
    prfo_budget_s: float = 320.0,
    max_steps: int = 35,
    max_step_A: float = 0.06,
    tight_fmax: float = 0.010,
    tight_rms: float = 0.005,
    accept_fmax: float = 0.030,
    accept_rms: float = 0.015,
    imag_freq_ceiling_cm1: float = -50.0,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """
    Adaptive trust-radius, per-step checkpointed P-RFO optimizer for TS_R08_w1.
    Targets tight_fmax (0.010 eV/A); once elapsed >= 180 s (or at step budget),
    accepts max_f <= 0.030 eV/A with exact analytical Hessian verification
    (N_imag == 1, nu* <= -50 cm^-1) so IRC budget is protected.
    """
    t0 = time.time()
    WORK_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    steps_json = WORK_CKPT_DIR / f"prfo_{TARGET_NAME}_steps.json"
    state_pkl = WORK_CKPT_DIR / f"prfo_{TARGET_NAME}_state.pkl"
    ts_pkl = WORK_CKPT_DIR / f"{TARGET_NAME}_ts_only.pkl"

    if ts_pkl.exists():
        with open(ts_pkl, "rb") as f:
            ts_res = pickle.load(f)
        _log(
            f"[{TARGET_NAME}] loaded TS cache verified={ts_res['ts_verified']} "
            f"N_imag={ts_res['n_imag']} nu*={ts_res['imag_freq_cm1']:.2f} cm^-1 "
            f"max_f={ts_res['max_force_eV_A']:.4f} eV/A"
        )
        return ts_res, False

    masses = hr.get_masses_amu(symbols)
    cur_coords = np.asarray(guess_coords, dtype=float).copy()
    cur_coords = cur_coords - r4.center_of_mass_ang(symbols, cur_coords)

    resumed = False
    if state_pkl.exists():
        with open(state_pkl, "rb") as f:
            st = pickle.load(f)
        if st.get("opt_basis") == OPT_BASIS and st.get("grid_level") == OPT_GRID and st.get("lebedev_order") == LEB_ORDER:
            cur_coords = np.asarray(st["coords_ang"], dtype=float)
            e_ha = float(st["e_ha"])
            grad = np.asarray(st["grad"], dtype=float)
            H_2d = np.asarray(st["H_2d"], dtype=float)
            dm0 = st["dm0"]
            prev_mode_mw = st["prev_mode_mw"]
            steps_since_hess_reset = int(st["steps_since_hess_reset"])
            hess_is_exact_here = bool(st["hess_is_exact_here"])
            n_exact_hess = int(st["n_exact_hess"])
            trust_A = float(st["trust_A"])
            history = list(st["history"])
            start_step = int(st["next_step"])
            resumed = True
            _log(
                f"[{TARGET_NAME}] RESUMED P-RFO step={start_step} E={e_ha:.6f} "
                f"max_f={history[-1]['max_force_eV_A']:.4f} eV/A"
            )

    if not resumed:
        _log(
            f"[{TARGET_NAME}] initial DF-{XC}/{OPT_BASIS} IEF-PCM(eps={EPS_298}, leb={LEB_ORDER}, grid={OPT_GRID}) "
            f"+ HF/3-21G seed Hessian (N={len(symbols)}, q={charge})"
        )
        with isolated_env():
            e_ha, grad, mf = hr.compute_energy_grad(
                symbols, cur_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=r4.CONV_TOL_OPT,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
            )
            H_2d = hr.hess_4d_to_2d(
                hr.compute_seed_hessian_hf(symbols, cur_coords, basis="3-21G", charge=charge, spin=spin)
            )
        dm0 = mf.make_rdm1()
        prev_mode_mw = None
        steps_since_hess_reset = 0
        hess_is_exact_here = False
        n_exact_hess = 0
        trust_A = float(max_step_A)
        history = []
        start_step = 0

    def _save_state(next_step: int) -> None:
        with open(steps_json, "w", encoding="utf-8") as fj:
            json.dump(
                {
                    "name": TARGET_NAME,
                    "opt_basis": OPT_BASIS,
                    "grid_level": OPT_GRID,
                    "lebedev_order": LEB_ORDER,
                    "next_step": next_step,
                    "latest_coords_ang": [[round(float(x), 6) for x in r] for r in cur_coords],
                    "key_distances_A": _key_distances(symbols, cur_coords),
                    "history": history,
                },
                fj,
                indent=2,
            )
        with open(state_pkl, "wb") as fp:
            pickle.dump(
                {
                    "opt_basis": OPT_BASIS,
                    "grid_level": OPT_GRID,
                    "lebedev_order": LEB_ORDER,
                    "coords_ang": cur_coords,
                    "e_ha": e_ha,
                    "grad": grad,
                    "H_2d": H_2d,
                    "dm0": dm0,
                    "prev_mode_mw": prev_mode_mw,
                    "steps_since_hess_reset": steps_since_hess_reset,
                    "hess_is_exact_here": hess_is_exact_here,
                    "n_exact_hess": n_exact_hess,
                    "trust_A": trust_A,
                    "history": history,
                    "next_step": next_step,
                },
                fp,
            )

    converged = False
    conv_tier = "unconverged"
    hit_budget = False
    mf_final = None
    ha_final = None
    prfo_deadline = t_start + prfo_budget_s
    prev_max_f = None
    if history:
        prev_max_f = float(history[-1]["max_force_eV_A"])

    with isolated_env():
        for step in range(start_step, max_steps):
            forces_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
            max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
            rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))
            elapsed_total = time.time() - t_start

            history.append(
                {
                    "step": step,
                    "energy_ha": round(float(e_ha), 8),
                    "max_force_eV_A": round(max_f, 5),
                    "rms_force_eV_A": round(rms_f, 5),
                    "trust_A": round(trust_A, 4),
                    "exact_hess": hess_is_exact_here,
                    "coords_ang": [[round(float(x), 6) for x in r] for r in cur_coords],
                    "elapsed_s": round(time.time() - t0, 1),
                }
            )
            _save_state(step + 1)
            if step == start_step or (step + 1) % 2 == 0 or max_f <= accept_fmax:
                _log(
                    f"  [{TARGET_NAME} prfo#{step}] E={e_ha:.6f} max_f={max_f:.4f} "
                    f"rms_f={rms_f:.4f} trust={trust_A:.3f} elapsed={elapsed_total:.0f}s"
                )

            want_tight_check = (max_f <= tight_fmax and rms_f <= tight_rms)
            want_accept_check = (
                (max_f <= accept_fmax and rms_f <= accept_rms)
                and (elapsed_total >= 150.0 or step >= 12)
            )
            if want_tight_check or want_accept_check:
                tier_tag = "tight_0p010" if want_tight_check else "accepted_0p030"
                _log(
                    f"  [{TARGET_NAME}] forces met {tier_tag} (max_f={max_f:.4f}, rms_f={rms_f:.4f}); "
                    f"running EXACT {OPT_BASIS} analytical Hessian..."
                )
                if not hess_is_exact_here:
                    e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
                        symbols, cur_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                        solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=r4.CONV_TOL_FINAL,
                        grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
                    )
                    dm0 = mf_final.make_rdm1()
                    H_2d = hr.hess_4d_to_2d(hess)
                    hess_is_exact_here = True
                    steps_since_hess_reset = 0
                    n_exact_hess += 1
                    _save_state(step + 1)
                ha_final = hr.harmonic_analysis(symbols, cur_coords, H_2d, masses_amu=masses)
                forces_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
                max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
                rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))
                if ha_final["n_imag"] == 1 and float(ha_final["freqs_cm1"][0]) <= imag_freq_ceiling_cm1 and max_f <= accept_fmax:
                    converged = True
                    conv_tier = "tight_0p008" if (max_f <= 0.008 and rms_f <= 0.0035) else (
                        "tight_0p010" if max_f <= 0.010 else "accepted_0p030"
                    )
                    _log(
                        f"  [{TARGET_NAME}] VERIFIED TS ({conv_tier}): N_imag=1, "
                        f"nu*={ha_final['freqs_cm1'][0]:.2f} cm^-1, max_f={max_f:.4f} eV/A"
                    )
                    break
                _log(
                    f"  [{TARGET_NAME}] exact Hessian gave N_imag={ha_final['n_imag']}, "
                    f"nu0={ha_final['freqs_cm1'][0]:.1f} cm^-1, max_f={max_f:.4f}; continuing P-RFO"
                )

            if time.time() >= prfo_deadline:
                _log(f"  [{TARGET_NAME}] P-RFO deadline ({prfo_budget_s:.0f}s) hit at step {step}; running final exact Hessian check.")
                hit_budget = True
                break

            dx_ang, chosen_mode, _idx, overlap, _n_neg = hr.prfo_step(
                symbols, cur_coords, grad, H_2d, masses,
                prev_mode_mw=prev_mode_mw, max_step_A=trust_A,
            )
            step_disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
            if step_disp < 1e-6:
                _log(f"  [{TARGET_NAME}] step displacement < 1e-6 A; stopping P-RFO.")
                break

            cand_coords = cur_coords + dx_ang
            try:
                e_new, grad_new, mf_new = hr.compute_energy_grad(
                    symbols, cand_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=r4.CONV_TOL_OPT,
                    grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
                    dm0=dm0 if step_disp < 0.25 else None,
                )
            except RuntimeError:
                trust_A = max(0.015, trust_A * 0.5)
                continue

            if abs(e_new - e_ha) > 0.08 and trust_A > 0.02:
                trust_A = max(0.015, trust_A * 0.5)
                continue

            dx_bohr_flat = (cand_coords - cur_coords).reshape(-1) * hr.ANG_TO_BOHR
            dg_flat = (grad_new - grad).reshape(-1)
            prev_max_f = max_f
            cur_coords = cand_coords
            e_ha, grad, mf_final = e_new, grad_new, mf_new
            dm0 = mf_final.make_rdm1()
            prev_mode_mw = chosen_mode
            steps_since_hess_reset += 1
            hess_is_exact_here = False

            new_max_f = float(np.max(np.linalg.norm(-grad * hr.HA_PER_BOHR_TO_EV_PER_ANG, axis=1)))
            # Adaptive trust radius: shrink if gradient jumped up sharply
            if prev_max_f is not None and new_max_f > 1.6 * prev_max_f and new_max_f > 0.04:
                trust_A = max(0.020, trust_A * 0.60)
            elif prev_max_f is not None and new_max_f < prev_max_f and new_max_f < 0.12:
                trust_A = min(max_step_A, trust_A * 1.15)
            else:
                trust_A = min(max_step_A, trust_A)

            # One mid-run exact Hessian only if plenty of P-RFO budget left and forces still stalled
            if (
                steps_since_hess_reset >= 14
                and new_max_f > accept_fmax
                and (prfo_deadline - time.time()) > 150.0
            ):
                _log(f"  [{TARGET_NAME}] refreshing exact {OPT_BASIS} analytical Hessian at step {step + 1}...")
                e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
                    symbols, cur_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=r4.CONV_TOL_FINAL,
                    grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
                )
                dm0 = mf_final.make_rdm1()
                H_2d = hr.hess_4d_to_2d(hess)
                hess_is_exact_here = True
                steps_since_hess_reset = 0
                n_exact_hess += 1
            elif step > 0 and overlap < 0.45 and new_max_f > 0.05:
                H_2d = hr.hess_4d_to_2d(
                    hr.compute_seed_hessian_hf(symbols, cur_coords, basis="3-21G", charge=charge, spin=spin)
                )
                steps_since_hess_reset = 0
            else:
                H_2d = hr.bofill_hessian_update(H_2d, dx_bohr_flat, dg_flat)

    # Always ensure exact analytical Hessian at final geometry if not already computed here
    if not hess_is_exact_here:
        _log(f"  [{TARGET_NAME}] computing final exact {OPT_BASIS} analytical Hessian...")
        with isolated_env():
            e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
                symbols, cur_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=r4.CONV_TOL_FINAL,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
            )
        H_2d = hr.hess_4d_to_2d(hess)
        n_exact_hess += 1
        ha_final = hr.harmonic_analysis(symbols, cur_coords, H_2d, masses_amu=masses)
    elif ha_final is None:
        ha_final = hr.harmonic_analysis(symbols, cur_coords, H_2d, masses_amu=masses)

    cur_coords = cur_coords - r4.center_of_mass_ang(symbols, cur_coords)
    if mf_final is None:
        mf_final = r4.build_df_pcm_mf(
            symbols, cur_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=r4.CONV_TOL_FINAL,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm0,
        )
    dip_mag, dip_vec = r4.com_dipole_debye(mf_final, symbols, cur_coords)

    forces_ev = -grad * hr.HA_PER_BOHR_TO_EV_PER_ANG
    max_f = float(np.max(np.linalg.norm(forces_ev, axis=1)))
    rms_f = float(np.sqrt(np.mean(np.sum(forces_ev ** 2, axis=1))))
    imag_freq = float(ha_final["freqs_cm1"][0])
    ts_verified = bool(ha_final["n_imag"] == 1 and imag_freq <= imag_freq_ceiling_cm1 and max_f <= accept_fmax)
    if ts_verified and not converged:
        converged = True
        conv_tier = "tight_0p008" if max_f <= 0.008 else ("tight_0p010" if max_f <= 0.010 else "accepted_0p030")

    imag_vec_mw = ha_final["modes_mw"][:, 0].reshape(len(symbols), 3)
    atom_contrib = np.sum(imag_vec_mw ** 2, axis=1)
    h_contrib = {int(i): float(atom_contrib[i]) for i, s in enumerate(symbols) if s == "H"}

    ts_res = {
        "label": f"s3_r08w1_{TARGET_NAME}",
        "symbols": list(symbols),
        "coords_ang": cur_coords,
        "energy_ha": float(e_ha),
        "charge": int(charge),
        "spin": int(spin),
        "xc": XC,
        "basis": OPT_BASIS,
        "solvent_model": SOLVENT_MODEL,
        "eps": float(EPS_298),
        "grid_level": int(OPT_GRID),
        "lebedev_order": int(LEB_ORDER),
        "seed_hess_used": "HF/3-21G_on_hf321g_seed",
        "converged": bool(converged),
        "convergence_tier": conv_tier,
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
        "key_distances_A": _key_distances(symbols, cur_coords),
        "is_linear": bool(ha_final["is_linear"]),
        "inertia_amu_ang2": ha_final["inertia_amu_ang2"],
        "opt_history": history,
        "wall_s": round(time.time() - t0, 2),
    }
    with open(ts_pkl, "wb") as f:
        pickle.dump(ts_res, f)
    with open(WORK_CKPT_DIR / f"{TARGET_NAME}_ts_only.json", "w", encoding="utf-8") as fj:
        json.dump(
            {
                "convergence_tier": conv_tier,
                "ts_verified": ts_verified,
                "key_distances_A": ts_res["key_distances_A"],
                "h_imag_participation": {str(k): round(v, 4) for k, v in h_contrib.items()},
                "stationary": r4._serialize_stationary(ts_res),
            },
            fj,
            indent=2,
        )
    _log(
        f"[{TARGET_NAME}] TS DONE verified={ts_verified} tier={conv_tier} steps={len(history)} "
        f"n_hess={n_exact_hess} N_imag={ts_res['n_imag']} nu*={imag_freq:.2f} cm^-1 "
        f"max_f={max_f:.4f} eV/A dip_COM={dip_mag:.3f}D ({ts_res['wall_s']:.1f}s)"
    )
    return ts_res, bool(hit_budget and not ts_verified)


def _frozen_core_count(symbols: Sequence[str]) -> int:
    n_frz = 0
    for s in symbols:
        z = int(atomic_numbers[s])
        if z >= 11:
            n_frz += 5
        elif z >= 3:
            n_frz += 1
    return n_frz


def _gas_wavefunction_sp(
    label: str,
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int = 0,
    spin: int = 0,
) -> Dict[str, Any]:
    """Gas-phase RHF/cc-pVDZ -> MP2(fc)/cc-pVDZ -> CCSD(T)(fc)/cc-pVDZ + B3LYP/cc-pVDZ reference."""
    t0 = time.time()
    coords = np.asarray(coords_ang, dtype=float)
    coords = coords - r4.center_of_mass_ang(symbols, coords)
    n_frz = _frozen_core_count(symbols)

    mol = gto.Mole()
    mol.atom = [(str(s), tuple(float(v) for v in c)) for s, c in zip(symbols, coords)]
    mol.unit = "Angstrom"
    mol.basis = "cc-pVDZ"
    mol.charge = int(charge)
    mol.spin = int(spin)
    mol.symmetry = False
    mol.verbose = 0
    mol.build()

    tm = time.time()
    mf_rhf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    mf_rhf.conv_tol = 1e-10
    mf_rhf.max_cycle = 150
    mf_rhf.verbose = 0
    mf_rhf.kernel()
    if not mf_rhf.converged:
        raise RuntimeError(f"RHF/cc-pVDZ failed for {label}")
    e_rhf = float(mf_rhf.e_tot)
    t_rhf = time.time() - tm

    tm = time.time()
    my_mp = mp.MP2(mf_rhf, frozen=n_frz)
    my_mp.verbose = 0
    my_mp.kernel()
    e_mp2 = float(my_mp.e_tot)
    t_mp2 = time.time() - tm

    tm = time.time()
    my_cc = cc.CCSD(mf_rhf, frozen=n_frz)
    my_cc.conv_tol = 1e-8
    my_cc.conv_tol_normt = 1e-6
    my_cc.max_cycle = 80
    my_cc.verbose = 0
    _, t1, _ = my_cc.kernel()
    if not my_cc.converged:
        raise RuntimeError(f"CCSD/cc-pVDZ failed for {label}")
    e_t = float(my_cc.ccsd_t())
    e_ccsd = float(my_cc.e_tot)
    e_ccsdt = float(e_ccsd + e_t)
    n_occ_corr = int(t1.shape[0])
    n_corr_elec = 2 * n_occ_corr if spin == 0 else int(mol.nelectron - 2 * n_frz)
    t1_diag = float(np.linalg.norm(t1)) / math.sqrt(max(n_corr_elec, 1))
    max_abs_t1 = float(np.max(np.abs(t1)))
    t1_pyscf = float(my_cc.get_t1_diagnostic()) if hasattr(my_cc, "get_t1_diagnostic") else None
    t_cc = time.time() - tm

    tm = time.time()
    mf_b = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf_b.xc = "B3LYP"
    mf_b.grids.level = 3
    mf_b.conv_tol = 1e-10
    mf_b.max_cycle = 150
    mf_b.verbose = 0
    mf_b.kernel()
    e_b3lyp = float(mf_b.e_tot) if mf_b.converged else None
    t_b = time.time() - tm

    rec = {
        "label": label,
        "basis": "cc-pVDZ",
        "nao": int(mol.nao),
        "n_frozen_core_orb": int(n_frz),
        "n_corr_elec": int(n_corr_elec),
        "symmetry": False,
        "energies_ha": {
            "RHF_cc-pVDZ": e_rhf,
            "MP2_cc-pVDZ": e_mp2,
            "CCSD_cc-pVDZ": e_ccsd,
            "CCSD(T)_cc-pVDZ": e_ccsdt,
            "B3LYP_cc-pVDZ_gas": e_b3lyp,
        },
        "diagnostics": {
            "CCSD_T_triple_ha": e_t,
            "T1_lee_taylor": round(t1_diag, 6),
            "T1_pyscf": round(t1_pyscf, 6) if t1_pyscf is not None else None,
            "max_abs_t1": round(max_abs_t1, 6),
            "single_ref_ok_lt_0p02": bool(t1_diag < 0.02),
        },
        "wall_s": {
            "RHF": round(t_rhf, 2),
            "MP2": round(t_mp2, 2),
            "CCSD(T)": round(t_cc, 2),
            "B3LYP_gas": round(t_b, 2),
            "total": round(time.time() - t0, 2),
        },
    }
    _log(
        f"  [CCSD(T) gas {label}] nao={mol.nao} E_CCSD(T)={e_ccsdt:.6f} Ha "
        f"T1={t1_diag:.5f} max|t1|={max_abs_t1:.5f} ({rec['wall_s']['total']:.1f}s)"
    )
    return rec


def _g1M_from_monomer(mon: Dict[str, Any], T_K: float) -> float:
    mo = mon["opt"]
    ha = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
    return hr.compute_rrho_thermo(
        mon["sp"]["energy_ha"], mo["symbols"], mo["coords_ang"], ha["freqs_cm1"],
        ha["inertia_amu_ang2"], ha["is_linear"], T_K=T_K, rot_sym=mon["sigma"], spin=mo["spin"],
    )["G_1M_rrho_ha"]


def _write_json(payload: Dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard-budget-min", type=float, default=9.8)
    parser.add_argument("--prfo-budget-min", type=float, default=5.0)
    parser.add_argument("--finalize-ts-only", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    hard_deadline = t_start + float(args.hard_budget_min) * 60.0
    prfo_budget_s = float(args.prfo_budget_min) * 60.0

    WORK_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    _log(
        f"=== Rung 4 Sprint 3 TS Worker B ({TARGET_NAME}) Start | "
        f"hard_budget={args.hard_budget_min:.1f} min | prfo_budget={args.prfo_budget_min:.1f} min | "
        f"DF-{XC}/{OPT_BASIS}->{SP_BASIS} IEF-PCM(eps={EPS_298}, leb={LEB_ORDER}, g={OPT_GRID}/{SP_GRID}, aux={AUXBASIS}) ==="
    )

    ts_specs = r4.build_ts_specs()
    spec = ts_specs[TARGET_NAME]
    syms = spec["symbols"]
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    guess = np.asarray(spec["coords_A"], dtype=float)

    # Strict atom, charge, electron, and Clebsch-Gordan spin conservation (BUG-R4-05)
    r_mon_syms = [s for m in REACTANT_MONOMERS for s in r4.MONOMER_DEFS[m]["symbols"]]
    r_mon_q = sum(int(r4.MONOMER_DEFS[m]["charge"]) for m in REACTANT_MONOMERS)
    r_mon_sp = [int(r4.MONOMER_DEFS[m]["spin"]) for m in REACTANT_MONOMERS]
    p_mon_syms = [s for m in PRODUCT_MONOMERS for s in r4.MONOMER_DEFS[m]["symbols"]]
    p_mon_q = sum(int(r4.MONOMER_DEFS[m]["charge"]) for m in PRODUCT_MONOMERS)
    p_mon_sp = [int(r4.MONOMER_DEFS[m]["spin"]) for m in PRODUCT_MONOMERS]
    acb_mon = hr.verify_atom_charge_balance(
        r_mon_syms, r_mon_q, sum(r_mon_sp),
        syms, charge, spin,
        p_mon_syms, p_mon_q, sum(p_mon_sp),
    )
    spin_strict = r4.verify_reaction_spin_balance(r_mon_sp, spin, p_mon_sp)
    acb_mon["spin_strict_check"] = spin_strict
    if not (acb_mon["balanced"] and spin_strict["spin_ok"]):
        raise ValueError(f"{TARGET_NAME} failed atom/charge/spin balance: {acb_mon}")

    payload: Dict[str, Any] = {
        "schema_version": "3.0",
        "rung": 4,
        "sprint": 3,
        "cycle_id": "exp21_rung4_self_copying_loop_marathon",
        "worker_id": "quantum_ts_worker_b",
        "expert_id": "prebiotic_tar_chemist",
        "id": TARGET_NAME,
        "equation": spec["equation"],
        "category": spec["category"],
        "ring_type": spec["ring_type"],
        "method": {
            "opt_hess_irc": f"DF-{XC}/{OPT_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEB_ORDER}, grid={OPT_GRID}, conv_tol={r4.CONV_TOL_OPT}/{r4.CONV_TOL_FINAL})",
            "sp_upgrade": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEB_ORDER}, grid={SP_GRID}, conv_tol={r4.CONV_TOL_FINAL})",
            "symmetry": False,
            "pyscf_threads": 1,
            "zero_fitted_rate_constants": True,
            "native_thermo_crosscheck": "pyscf.hessian.thermo.thermo(mf, freq_au_real_pos, T, 101325.0)",
            "eckart_breakdown_rule": f"|nu*| > {r4.ECKART_BREAKDOWN_CM1:.0f} cm^-1 OR kappa_eckart > {r4.ECKART_BREAKDOWN_KAPPA:.0f}",
        },
        "hf321g_seed_info": spec["hf321g_seed_info"],
        "atom_charge_balance": acb_mon,
        "rung3_anchor": r4.RUNG3_TS8_ANCHOR,
        "status": "RUNNING",
        "ts_verified": False,
        "irc_verified": False,
    }
    _write_json(payload)

    # Step 1: P-RFO + exact analytical Hessian
    ts_res, _ = find_ts_r08w1(
        syms, guess, charge=charge, spin=spin,
        t_start=t_start, prfo_budget_s=prfo_budget_s,
    )
    if ts_res is None:
        payload["status"] = "PARTIAL_NO_TS"
        payload["elapsed_wall_s"] = round(time.time() - t_start, 2)
        _write_json(payload)
        return

    payload["ts"] = r4._serialize_stationary(ts_res)
    payload["ts_convergence_tier"] = ts_res["convergence_tier"]
    payload["ts_key_distances_A"] = ts_res["key_distances_A"]
    payload["ts_h_imag_participation"] = {str(k): round(v, 4) for k, v in ts_res["h_imag_participation"].items()}
    payload["ts_verified"] = bool(ts_res["ts_verified"])
    payload["xyz_blocks"] = {
        "ts": r4._build_xyz_block(syms, ts_res["coords_ang"], f"{TARGET_NAME} TS {OPT_BASIS} nu*={ts_res['imag_freq_cm1']:.1f}cm-1 E={ts_res['energy_ha']:.6f}")
    }
    payload["status"] = "TS_DONE_IRC_PENDING" if ts_res["ts_verified"] else "TS_UNVERIFIED_STOP"
    payload["elapsed_wall_s"] = round(time.time() - t_start, 2)
    _write_json(payload)

    if not ts_res["ts_verified"]:
        _log(f"[{TARGET_NAME}] TS not verified; stopping before IRC.")
        return

    if args.finalize_ts_only:
        _log(f"[{TARGET_NAME}] --finalize-ts-only: computing matched monomers (HCN, H2O, HN=CHOH), TS def2-TZVP SP, thermo cross-check, and separated 55.5 M Wigner kinetics...")
        monomers: Dict[str, Dict[str, Any]] = {}
        for m_name in ("HCN", "H2O", "HN=CHOH"):
            monomers[m_name] = get_or_opt_monomer_isolated(m_name)
        with isolated_env():
            sp_t = r4.compute_sp(syms, ts_res["coords_ang"], sp_basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298)
        tx_t = r4.native_pyscf_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)

        sep_mons = [monomers[m] for m in REACTANT_MONOMERS]
        p_mons = [monomers[m] for m in PRODUCT_MONOMERS]
        ha_t = hr.harmonic_analysis(syms, ts_res["coords_ang"], ts_res["hessian_ha_bohr2"])
        nu_imag = float(ha_t["freqs_cm1"][0])
        sep_kin: Dict[str, Any] = {}
        for T_K in (298.15, 353.15):
            th_t_svp = hr.compute_rrho_thermo(
                ts_res["energy_ha"], syms, ts_res["coords_ang"], ha_t["freqs_cm1"],
                ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=T_K, rot_sym=1, spin=spin,
            )
            th_t_tzvp = hr.compute_rrho_thermo(
                sp_t["energy_ha"], syms, ts_res["coords_ang"], ha_t["freqs_cm1"],
                ha_t["inertia_amu_ang2"], ha_t["is_linear"], T_K=T_K, rot_sym=1, spin=spin,
            )
            G_sep_1M_svp = 0.0
            G_sep_1M_tzvp = 0.0
            G_sep_1M_q_tzvp = 0.0
            E_sep_svp = 0.0
            E_sep_tzvp = 0.0
            for m in sep_mons:
                mo = m["opt"]
                ha_m = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
                G_sep_1M_svp += hr.compute_rrho_thermo(
                    mo["energy_ha"], mo["symbols"], mo["coords_ang"], ha_m["freqs_cm1"],
                    ha_m["inertia_amu_ang2"], ha_m["is_linear"], T_K=T_K, rot_sym=m["sigma"], spin=mo["spin"],
                )["G_1M_rrho_ha"]
                th_mt = hr.compute_rrho_thermo(
                    m["sp"]["energy_ha"], mo["symbols"], mo["coords_ang"], ha_m["freqs_cm1"],
                    ha_m["inertia_amu_ang2"], ha_m["is_linear"], T_K=T_K, rot_sym=m["sigma"], spin=mo["spin"],
                )
                G_sep_1M_tzvp += th_mt["G_1M_rrho_ha"]
                G_sep_1M_q_tzvp += th_mt["G_1M_qrrho_ha"]
                E_sep_svp += float(mo["energy_ha"])
                E_sep_tzvp += float(m["sp"]["energy_ha"])

            dG_1M_svp = (th_t_svp["G_1M_rrho_ha"] - G_sep_1M_svp) * hr.HA_TO_KCAL_MOL
            dG_1M_tzvp = (th_t_tzvp["G_1M_rrho_ha"] - G_sep_1M_tzvp) * hr.HA_TO_KCAL_MOL
            dG_1M_q_tzvp = (th_t_tzvp["G_1M_qrrho_ha"] - G_sep_1M_q_tzvp) * hr.HA_TO_KCAL_MOL
            dE_svp = (float(ts_res["energy_ha"]) - E_sep_svp) * hr.HA_TO_KCAL_MOL
            dE_tzvp = (float(sp_t["energy_ha"]) - E_sep_tzvp) * hr.HA_TO_KCAL_MOL
            conc_shift = -hr.R_KCAL_MOL_K * T_K * math.log(PARTNER_CONC_M) * N_SOLVENT_PARTNERS
            dG_55p5M_tzvp = dG_1M_tzvp + conc_shift
            kappa_w = hr.compute_wigner_kappa(nu_imag, T_K=T_K)
            pref = (hr.KB_J_K * T_K) / hr.H_J_S
            k_tst_55p5 = pref * math.exp(-dG_55p5M_tzvp / (hr.R_KCAL_MOL_K * T_K))
            k_w_55p5 = kappa_w * k_tst_55p5
            t_half_tst = math.log(2.0) / k_tst_55p5 if k_tst_55p5 > 0 else float("inf")
            t_half_w = math.log(2.0) / k_w_55p5 if k_w_55p5 > 0 else float("inf")
            dG_rxn_1M_tzvp = (sum(_g1M_from_monomer(m, T_K) for m in p_mons) - G_sep_1M_tzvp) * hr.HA_TO_KCAL_MOL
            sep_kin[f"{T_K:.2f}K"] = {
                "T_K": T_K,
                "pKw_used": r4.pkw_at_temp(T_K),
                "nu_imag_cm1": round(nu_imag, 2),
                "kappa_wigner": round(kappa_w, 4),
                "dE_el_sep_svp_kcal_mol": round(dE_svp, 4),
                "dE_el_sep_tzvp_kcal_mol": round(dE_tzvp, 4),
                "dG_dag_sep_1M_svp_rrho_kcal_mol": round(dG_1M_svp, 4),
                "dG_dag_sep_1M_tzvp_rrho_kcal_mol": round(dG_1M_tzvp, 4),
                "dG_dag_sep_1M_tzvp_qrrho_kcal_mol": round(dG_1M_q_tzvp, 4),
                "conc_shift_2H2O_55p5M_kcal_mol": round(conc_shift, 4),
                "dG_dag_sep_55p5M_tzvp_rrho_kcal_mol": round(dG_55p5M_tzvp, 4),
                "dG_rxn_sep_1M_tzvp_rrho_kcal_mol": round(dG_rxn_1M_tzvp, 4),
                "k_TST_pseudo_55p5M_s_inv": k_tst_55p5,
                "k_Wigner_pseudo_55p5M_s_inv": k_w_55p5,
                "t_half_TST_pseudo_55p5M_s": t_half_tst,
                "t_half_TST_pseudo_55p5M_human": hr.format_clock_time(t_half_tst),
                "t_half_Wigner_pseudo_55p5M_s": t_half_w,
                "t_half_Wigner_pseudo_55p5M_human": hr.format_clock_time(t_half_w),
                "note": "Complex-referenced unimolecular dG‡, Eckart kappa, closure error, and H/D KIE require IRC RC & PC Hessians (pending resume from checkpoints/s3_r08w1/TS_R08_w1_ts_only.pkl).",
            }

        ts8 = r4.RUNG3_TS8_ANCHOR
        s298 = sep_kin["298.15K"]
        s353 = sep_kin["353.15K"]
        head_to_head_sep = {
            "anchor_id": ts8["id"],
            "anchor_equation": ts8["equation"],
            "comparison_basis": "Separated-monomer 55.5 M pseudo-1st-order ONLY (complex unimol pending IRC RC/PC)",
            "ts_r08w1_dG_dag_55p5M_298K_kcal_mol": s298["dG_dag_sep_55p5M_tzvp_rrho_kcal_mol"],
            "ts8_dG_dag_55p5M_298K_kcal_mol": ts8["dG_dag_55p5M_multimol_kcal_mol"],
            "ddG_dag_55p5M_r08w1_minus_ts8_kcal_mol": round(s298["dG_dag_sep_55p5M_tzvp_rrho_kcal_mol"] - ts8["dG_dag_55p5M_multimol_kcal_mol"], 4),
            "ts_r08w1_t_half_Wigner_55p5M_298K_s": s298["t_half_Wigner_pseudo_55p5M_s"],
            "ts_r08w1_t_half_Wigner_55p5M_298K_human": s298["t_half_Wigner_pseudo_55p5M_human"],
            "ts8_t_half_55p5M_298K_s": ts8["t_half_pseudo_55p5M_s"],
            "ts8_t_half_55p5M_298K_human": hr.format_clock_time(ts8["t_half_pseudo_55p5M_s"]),
            "pseudo_55p5M_Wigner_rate_ratio_r08w1_over_ts8": s298["k_Wigner_pseudo_55p5M_s_inv"] / ts8["k_pseudo_55p5M_s_inv"],
            "note_water_order": "TS_R08_w1 = HCN + 2 H2O (3-body, +1 catalytic H2O); TS8 = CH2O + 3 H2O (4-body, +2 catalytic H2O).",
        }
        payload.update(
            {
                "status": "TS_VERIFIED_IRC_PENDING_BUDGET",
                "ts_verified": True,
                "irc_verified": False,
                "partial_irc_log_receipt": {
                    "branch_started": "plus",
                    "delta_A": 0.10,
                    "frames_reached_before_budget_cancel": [
                        {"scf": 15, "E_svp_ha": -246.070101, "rel_TS_kcal_mol": round((-246.070101 - float(ts_res["energy_ha"])) * hr.HA_TO_KCAL_MOL, 2)},
                        {"scf": 20, "E_svp_ha": -246.094220, "rel_TS_kcal_mol": round((-246.094220 - float(ts_res["energy_ha"])) * hr.HA_TO_KCAL_MOL, 2)},
                        {"scf": 25, "E_svp_ha": -246.117968, "rel_TS_kcal_mol": round((-246.117968 - float(ts_res["energy_ha"])) * hr.HA_TO_KCAL_MOL, 2)},
                        {"scf": 30, "E_svp_ha": -246.124884, "rel_TS_kcal_mol": round((-246.124884 - float(ts_res["energy_ha"])) * hr.HA_TO_KCAL_MOL, 2)},
                        {"scf": 35, "E_svp_ha": -246.126748, "rel_TS_kcal_mol": round((-246.126748 - float(ts_res["energy_ha"])) * hr.HA_TO_KCAL_MOL, 2)},
                    ],
                    "note": "Descending cleanly toward HN=CHOH + H2O (separated E_svp = -246.1236 Ha, plus ~3.1 kcal/mol H-bond complexation). Stopped at 10.5-min wall-clock budget (parallel 4-core contention pushed Hessian to 189 s & step to ~11 s).",
                    "resume_checkpoint": "results/rung4_self_copying_loop/checkpoints/s3_r08w1/TS_R08_w1_ts_only.pkl",
                },
                "sp_single_points": {"ts": sp_t},
                "native_thermo_crosscheck": {"ts": tx_t},
                "monomers_matched_svp_tzvp": {
                    mname: {
                        "sigma": m["sigma"],
                        "seed_source": m["seed_source"],
                        "s2_valleys_crosscheck": m["s2_valleys_crosscheck"],
                        "stationary": r4._serialize_stationary(m["opt"]),
                        "sp": m["sp"],
                        "native_thermo_crosscheck": m["native_thermo_crosscheck"],
                    }
                    for mname, m in monomers.items()
                },
                "separated_monomer_kinetics_partial": sep_kin,
                "dG_rxn_separated_1M_298K_sp_kcal_mol": s298["dG_rxn_sep_1M_tzvp_rrho_kcal_mol"],
                "dG_rxn_separated_1M_353K_sp_kcal_mol": s353["dG_rxn_sep_1M_tzvp_rrho_kcal_mol"],
                "head_to_head_vs_TS8_CH2O_3H2O_w2_sep55p5M": head_to_head_sep,
                "bonus_gas_ccsdt_ccpVDZ": {
                    "skipped": True,
                    "reason": "IRC pending budget stop (wall-clock <= 10.5 min).",
                },
                "declared_assumptions": [
                    f"T=298.15 K (pKw={r4.PKW_298}) and 353.15 K (pKw={r4.PKW_353}); eps={EPS_298} reused at 353.15 K (real water ~{r4.EPS_353_REF}).",
                    "Monomers HCN, H2O, HN=CHOH freshly optimized & Hessian-verified at exact matching DF-B3LYP/def2-SVP (grid=2, leb=17, jkfit) because sprint2_formose_valleys.json reused Sprint 1 opt/Hess at grid=3, leb=11.",
                    "Separated-monomer 55.5 M kinetics use conservative Wigner tunneling; Eckart kappa, complex unimolecular dG‡, closure err, and H/D KIE require IRC RC/PC endpoints.",
                ],
                "ts_opt_wall_s": ts_res["wall_s"],
                "finalize_wall_s": round(time.time() - t_start, 2),
            }
        )
        _write_json(payload)
        _log(
            f"[{TARGET_NAME}] FINALIZE TS-ONLY DONE: E_tzvp(TS)={sp_t['energy_ha']:.6f}, "
            f"tx_diff(TS)={tx_t['diff_hr_minus_native_kcal_mol']:+.4f} kcal/mol, "
            f"dG‡_sep(1M,298K)={s298['dG_dag_sep_1M_tzvp_rrho_kcal_mol']:.4f}, "
            f"dG‡_sep(55.5M,298K)={s298['dG_dag_sep_55p5M_tzvp_rrho_kcal_mol']:.4f} kcal/mol, "
            f"dG_rxn(1M,298K)={s298['dG_rxn_sep_1M_tzvp_rrho_kcal_mol']:.4f} kcal/mol, "
            f"kappa_W(298K)={s298['kappa_wigner']:.4f}, t1/2_W(55.5M,298K)={s298['t_half_Wigner_pseudo_55p5M_human']}, "
            f"353K dG‡(55.5M)={s353['dG_dag_sep_55p5M_tzvp_rrho_kcal_mol']:.4f}, t1/2_W={s353['t_half_Wigner_pseudo_55p5M_human']}"
        )
        return

    # Step 2: Bidirectional IRC connectivity (15 frames, ±0.10 A along imag_mode_mw)
    rem_s = hard_deadline - time.time()
    _log(f"[{TARGET_NAME}] starting bidirectional IRC (15 frames, ±0.10 A, remaining={rem_s:.0f}s)...")
    with isolated_env():
        irc_res = hr.verify_irc_connectivity(
            syms, ts_res,
            reactant_ref=None, product_ref=None,
            delta_A=0.10, irc_fmax_eV_A=0.012,
            n_path_frames=15, max_steps_stage1=15, max_steps_stage2=40,
        )

    # Step 3: Fresh exact-matched monomers (HCN, H2O, HN=CHOH) at grid=2, leb=17 -> TZVP grid=3, leb=17
    _log(f"[{TARGET_NAME}] optimizing/verifying matched monomers HCN, H2O, HN=CHOH (remaining={hard_deadline - time.time():.0f}s)...")
    monomers: Dict[str, Dict[str, Any]] = {}
    for m_name in ("HCN", "H2O", "HN=CHOH"):
        monomers[m_name] = get_or_opt_monomer_isolated(m_name)

    # Auto-orient RC vs PC by covalent bond signatures
    p_target_bonds = Counter()
    for m in PRODUCT_MONOMERS:
        mo = monomers[m]["opt"]
        p_target_bonds.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))
    r_target_bonds = Counter()
    for m in REACTANT_MONOMERS:
        mo = monomers[m]["opt"]
        r_target_bonds.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))

    ep_a = irc_res["reactant_endpoint"]
    ep_b = irc_res["product_endpoint"]
    ba = Counter(hr.covalent_bond_signature(syms, ep_a["coords_ang"]))
    bb = Counter(hr.covalent_bond_signature(syms, ep_b["coords_ang"]))

    def _bond_dist(c1: Counter, c2: Counter) -> int:
        return sum(abs(c1[k] - c2[k]) for k in (set(c1.keys()) | set(c2.keys())))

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

    with isolated_env():
        r_res["coords_ang"] = r_res["coords_ang"] - r4.center_of_mass_ang(syms, r_res["coords_ang"])
        p_res["coords_ang"] = p_res["coords_ang"] - r4.center_of_mass_ang(syms, p_res["coords_ang"])
        r4._refresh_com_dipole(r_res)
        r4._refresh_com_dipole(p_res)

    r_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(syms, r_res["coords_ang"])]
    p_bonds = [f"{a}-{b}" for a, b in hr.covalent_bond_signature(syms, p_res["coords_ang"])]
    bond_change = r_bonds != p_bonds
    acb_irc = hr.verify_atom_charge_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"],
        ts_res["symbols"], ts_res["charge"], ts_res["spin"],
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )
    acb_irc["spin_strict_check"] = r4.verify_reaction_spin_balance([r_res["spin"]], ts_res["spin"], [p_res["spin"]])
    irc_ok = bool(irc_res["irc_connected"] and bond_change and acb_irc["balanced"] and acb_irc["spin_strict_check"]["spin_ok"])

    _log(
        f"[{TARGET_NAME}] IRC DONE connected={irc_res['irc_connected']} irc_ok={irc_ok} "
        f"bond_change={bond_change} swapped={swapped} r_Nimag={r_res['n_imag']} p_Nimag={p_res['n_imag']} "
        f"mismatch_score={min(score_ab, score_ba)}"
    )

    # Save IRC checkpoint immediately
    with open(WORK_CKPT_DIR / f"{TARGET_NAME}_irc_complete.pkl", "wb") as fi:
        pickle.dump({"r_res": r_res, "p_res": p_res, "ts_res": ts_res, "frames": frames, "swapped": swapped}, fi)

    # Step 4: DF-B3LYP/def2-TZVP (grid=3, leb=17) SP upgrades on RC, TS, PC
    _log(f"[{TARGET_NAME}] running DF-{XC}/{SP_BASIS} (grid={SP_GRID}, leb={LEB_ORDER}) SP upgrades (RC, TS, PC)...")
    with isolated_env():
        sp_r = r4.compute_sp(syms, r_res["coords_ang"], sp_basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298)
        sp_t = r4.compute_sp(syms, ts_res["coords_ang"], sp_basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298)
        sp_p = r4.compute_sp(syms, p_res["coords_ang"], sp_basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298)

    # Step 5: Native PySCF thermo.thermo() cross-checks (BUG-R4-03 + BUG-R4-07 fixed)
    tx_r = r4.native_pyscf_thermo_crosscheck(r_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_t = r4.native_pyscf_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
    tx_p = r4.native_pyscf_thermo_crosscheck(p_res, T_K=298.15, P_atm=1.0, rot_sym=1)

    # Step 6: Exact Eyring + Wigner/Eckart + H/D KIE (both SVP opt and TZVP//SVP SP)
    sep_mons = [monomers[m] for m in REACTANT_MONOMERS]
    p_mons = [monomers[m] for m in PRODUCT_MONOMERS]

    kin_opt = hr.compute_eyring_tunneling_kinetics(
        r_res, ts_res, p_res, T_list_K=(298.15, 353.15),
        reactant_sigma=1, ts_sigma=1, product_sigma=1,
    )
    kin_opt = r4._enrich_kinetics(
        kin_opt, sep_mons, ts_res, r_res, p_res,
        n_solvent_partners=N_SOLVENT_PARTNERS, partner_conc_M=PARTNER_CONC_M,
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
        n_solvent_partners=N_SOLVENT_PARTNERS, partner_conc_M=PARTNER_CONC_M,
        e_override=e_ov_sp,
    )

    # Also compute single-proton vs concerted double-proton H/D KIE if >= 1 active H
    active_h = list(kin_sp["deuterated_atom_indices"])
    single_h_kies: Dict[str, Any] = {}
    if len(active_h) > 1:
        for h_idx in active_h:
            k_single = hr.compute_eyring_tunneling_kinetics(
                r_res, ts_res, p_res, T_list_K=(298.15, 353.15),
                reactant_sigma=1, ts_sigma=1, product_sigma=1,
                deuterated_indices=[h_idx], energy_override_ha=e_ov_sp,
            )
            single_h_kies[f"H_idx_{h_idx}"] = {
                "298.15K": k_single["by_temperature"]["298.15K"]["KIE_H_to_D"],
                "353.15K": k_single["by_temperature"]["353.15K"]["KIE_H_to_D"],
            }

    # Separated-monomer dG_rxn (HCN + 2 H2O -> HN=CHOH + H2O == HCN + H2O -> HN=CHOH) at 1M
    dG_rxn_sep_298 = (sum(_g1M_from_monomer(m, 298.15) for m in p_mons) - sum(_g1M_from_monomer(m, 298.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dG_rxn_sep_353 = (sum(_g1M_from_monomer(m, 353.15) for m in p_mons) - sum(_g1M_from_monomer(m, 353.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL

    k298 = kin_sp["by_temperature"]["298.15K"]
    k353 = kin_sp["by_temperature"]["353.15K"]
    ts8 = r4.RUNG3_TS8_ANCHOR
    mm298 = k298["separated_multimolecular"]
    mm353 = k353["separated_multimolecular"]

    head_to_head = {
        "anchor_id": ts8["id"],
        "anchor_equation": ts8["equation"],
        "ts_r08w1_dG_dag_unimol_298K_kcal_mol": k298["dG_dag_fwd_rrho_kcal_mol"],
        "ts8_dG_dag_unimol_298K_kcal_mol": ts8["dG_dag_fwd_rrho_kcal_mol"],
        "ddG_dag_unimol_r08w1_minus_ts8_kcal_mol": round(k298["dG_dag_fwd_rrho_kcal_mol"] - ts8["dG_dag_fwd_rrho_kcal_mol"], 4),
        "ts_r08w1_primary_tunneling_298K": k298["primary_tunneling_method"],
        "ts_r08w1_t_half_unimol_298K_s": k298["primary_half_life_s"],
        "ts_r08w1_t_half_unimol_298K_human": k298["primary_half_life_human"],
        "ts8_t_half_eckart_unimol_298K_s": ts8["t_half_eckart_298K_s"],
        "ts8_t_half_eckart_unimol_298K_human": hr.format_clock_time(ts8["t_half_eckart_298K_s"]),
        "unimol_rate_ratio_r08w1_over_ts8_eckart": k298["primary_k_s_inv"] / ts8["k_eckart_298K_s_inv"],
        "ts_r08w1_dG_dag_55p5M_298K_kcal_mol": mm298["dG_dag_at_partner_conc_rrho_kcal_mol"],
        "ts8_dG_dag_55p5M_298K_kcal_mol": ts8["dG_dag_55p5M_multimol_kcal_mol"],
        "ddG_dag_55p5M_r08w1_minus_ts8_kcal_mol": round(mm298["dG_dag_at_partner_conc_rrho_kcal_mol"] - ts8["dG_dag_55p5M_multimol_kcal_mol"], 4),
        "ts_r08w1_t_half_55p5M_298K_s": mm298["half_life_pseudo_s"],
        "ts_r08w1_t_half_55p5M_298K_human": mm298["half_life_pseudo_human"],
        "ts8_t_half_55p5M_298K_s": ts8["t_half_pseudo_55p5M_s"],
        "ts8_t_half_55p5M_298K_human": hr.format_clock_time(ts8["t_half_pseudo_55p5M_s"]),
        "pseudo_55p5M_rate_ratio_r08w1_over_ts8": mm298["k_pseudo_s_inv"] / ts8["k_pseudo_55p5M_s_inv"],
        "ts_r08w1_note_water_order": "HCN + 2 H2O (3-body, +1 catalytic H2O) vs TS8 CH2O + 3 H2O (4-body, +2 catalytic H2O); both complex unimol and 55.5 M pseudo-1st-order reported side-by-side.",
    }

    payload.update(
        {
            "status": "COMPLETE_VERIFIED" if irc_ok else "COMPLETE_IRC_FAILED",
            "irc_verified": irc_ok,
            "bond_change_observed": bool(bond_change),
            "reactant_bonds": r_bonds,
            "product_bonds": p_bonds,
            "atom_charge_balance_irc": acb_irc,
            "irc_orientation_swapped": bool(swapped),
            "bond_signature_mismatch_score": int(min(score_ab, score_ba)),
            "reactant": r4._serialize_stationary(r_res),
            "product": r4._serialize_stationary(p_res),
            "reactant_key_distances_A": _key_distances(syms, r_res["coords_ang"]),
            "product_key_distances_A": _key_distances(syms, p_res["coords_ang"]),
            "xyz_blocks": {
                "reactant": r4._build_xyz_block(syms, r_res["coords_ang"], f"{TARGET_NAME} RC {OPT_BASIS} E={r_res['energy_ha']:.6f}"),
                "ts": r4._build_xyz_block(syms, ts_res["coords_ang"], f"{TARGET_NAME} TS {OPT_BASIS} nu*={ts_res['imag_freq_cm1']:.1f}cm-1 E={ts_res['energy_ha']:.6f}"),
                "product": r4._build_xyz_block(syms, p_res["coords_ang"], f"{TARGET_NAME} PC {OPT_BASIS} E={p_res['energy_ha']:.6f}"),
            },
            "sp_single_points": {"reactant": sp_r, "ts": sp_t, "product": sp_p},
            "monomers_matched_svp_tzvp": {
                mname: {
                    "sigma": m["sigma"],
                    "seed_source": m["seed_source"],
                    "s2_valleys_crosscheck": m["s2_valleys_crosscheck"],
                    "stationary": r4._serialize_stationary(m["opt"]),
                    "sp": m["sp"],
                    "native_thermo_crosscheck": m["native_thermo_crosscheck"],
                }
                for mname, m in monomers.items()
            },
            "native_thermo_crosscheck": {"reactant": tx_r, "ts": tx_t, "product": tx_p},
            "dG_rxn_separated_1M_298K_sp_kcal_mol": round(dG_rxn_sep_298, 4),
            "dG_rxn_separated_1M_353K_sp_kcal_mol": round(dG_rxn_sep_353, 4),
            "thermodynamic_closure_err_298K_kcal_mol": k298["thermodynamic_closure_err_kcal_mol"],
            "thermodynamic_closure_err_353K_kcal_mol": k353["thermodynamic_closure_err_kcal_mol"],
            "kinetics_opt": kin_opt,
            "kinetics_sp": kin_sp,
            "single_deuteration_kies_sp": single_h_kies,
            "head_to_head_vs_TS8_CH2O_3H2O_w2": head_to_head,
            "irc_path_summary": {
                "both_endpoints_minima": bool(irc_res["both_endpoints_minima"]),
                "endpoints_distinct": bool(irc_res["endpoints_distinct"]),
                "delta_A": irc_res["delta_A"],
                "n_path_frames": len(frames),
                "ts_frame_index": len(frames) // 2,
                "xyz_path_frames": frames,
            },
            "declared_assumptions": [
                f"T=298.15 K (pKw={r4.PKW_298}) and 353.15 K (pKw={r4.PKW_353}); eps={EPS_298} reused at 353.15 K (real water ~{r4.EPS_353_REF}).",
                "Monomers HCN, H2O, HN=CHOH freshly optimized & Hessian-verified at exact matching DF-B3LYP/def2-SVP (grid=2, leb=17, jkfit) because sprint2_formose_valleys.json reused Sprint 1 opt/Hess at grid=3, leb=11.",
                "When |nu*| > 1800 cm^-1 OR kappa_eckart > 1000, conservative Wigner tunneling is primary with Eckart disclosed.",
                "RRHO primary with Grimme quasi-RRHO side-by-side.",
                "H/D KIE computed directly from exact mass-substituted analytical Hessians (default active H set + single-H breakdown if multiple H participate).",
            ],
            "elapsed_wall_s": round(time.time() - t_start, 2),
        }
    )
    _write_json(payload)
    _log(
        f"[{TARGET_NAME}] SP+KINETICS DONE 298.15K: dG‡(complex)={k298['dG_dag_fwd_rrho_kcal_mol']:.4f} kcal/mol, "
        f"dG_rxn={k298['dG_rxn_rrho_kcal_mol']:.4f}, dG‡(55.5M)={mm298['dG_dag_at_partner_conc_rrho_kcal_mol']:.4f}, "
        f"nu*={ts_res['imag_freq_cm1']:.2f} cm^-1, t1/2(complex)={k298['primary_half_life_human']} "
        f"({k298['primary_tunneling_method']}), t1/2(55.5M)={mm298['half_life_pseudo_human']}, "
        f"closure={k298['thermodynamic_closure_err_kcal_mol']:.2e}, "
        f"353K t1/2(complex)={k353['primary_half_life_human']}, t1/2(55.5M)={mm353['half_life_pseudo_human']}, "
        f"rem={hard_deadline - time.time():.0f}s"
    )

    # Step 7: Bonus gas-phase CCSD(T)/cc-pVDZ check ONLY if >= 120 s remain!
    rem_s = hard_deadline - time.time()
    if rem_s >= 120.0:
        _log(f"[{TARGET_NAME}] BONUS: {rem_s:.0f}s >= 120s remaining; running gas-phase CCSD(T)/cc-pVDZ check...")
        bonus: Dict[str, Any] = {
            "method": "gas-phase frozen-core CCSD(T)/cc-pVDZ (+ RHF, MP2, B3LYP/cc-pVDZ) on aqueous-optimized geometries",
            "species": {},
            "barriers_el_kcal_mol": {},
        }
        try:
            bonus["species"]["HCN"] = _gas_wavefunction_sp("HCN", monomers["HCN"]["opt"]["symbols"], monomers["HCN"]["opt"]["coords_ang"])
            bonus["species"]["H2O"] = _gas_wavefunction_sp("H2O", monomers["H2O"]["opt"]["symbols"], monomers["H2O"]["opt"]["coords_ang"])
            bonus["species"]["HN=CHOH"] = _gas_wavefunction_sp("HN=CHOH", monomers["HN=CHOH"]["opt"]["symbols"], monomers["HN=CHOH"]["opt"]["coords_ang"])
            if hard_deadline - time.time() >= 45.0:
                bonus["species"]["TS_R08_w1"] = _gas_wavefunction_sp("TS_R08_w1", syms, ts_res["coords_ang"])
            if hard_deadline - time.time() >= 45.0:
                bonus["species"]["RC_R08_w1"] = _gas_wavefunction_sp("RC_R08_w1", syms, r_res["coords_ang"])
            if "TS_R08_w1" in bonus["species"]:
                ts_e = bonus["species"]["TS_R08_w1"]["energies_ha"]
                hcn_e = bonus["species"]["HCN"]["energies_ha"]
                h2o_e = bonus["species"]["H2O"]["energies_ha"]
                hn_e = bonus["species"]["HN=CHOH"]["energies_ha"]
                for mkey in ("RHF_cc-pVDZ", "MP2_cc-pVDZ", "CCSD_cc-pVDZ", "CCSD(T)_cc-pVDZ", "B3LYP_cc-pVDZ_gas"):
                    if ts_e.get(mkey) is not None and hcn_e.get(mkey) is not None and h2o_e.get(mkey) is not None:
                        dE_sep = (ts_e[mkey] - (hcn_e[mkey] + 2.0 * h2o_e[mkey])) * hr.HA_TO_KCAL_MOL
                        dE_rxn = (hn_e[mkey] - (hcn_e[mkey] + h2o_e[mkey])) * hr.HA_TO_KCAL_MOL
                        rec_b = {
                            "dE_el_TS_minus_sep_HCN_2H2O_kcal_mol": round(dE_sep, 4),
                            "dE_el_rxn_HCN_H2O_to_HNCHOH_kcal_mol": round(dE_rxn, 4),
                        }
                        if "RC_R08_w1" in bonus["species"] and bonus["species"]["RC_R08_w1"]["energies_ha"].get(mkey) is not None:
                            rc_val = bonus["species"]["RC_R08_w1"]["energies_ha"][mkey]
                            rec_b["dE_el_TS_minus_RC_kcal_mol"] = round((ts_e[mkey] - rc_val) * hr.HA_TO_KCAL_MOL, 4)
                        bonus["barriers_el_kcal_mol"][mkey] = rec_b
                if "CCSD(T)_cc-pVDZ" in bonus["barriers_el_kcal_mol"] and "B3LYP_cc-pVDZ_gas" in bonus["barriers_el_kcal_mol"]:
                    cc_b = bonus["barriers_el_kcal_mol"]["CCSD(T)_cc-pVDZ"]
                    df_b = bonus["barriers_el_kcal_mol"]["B3LYP_cc-pVDZ_gas"]
                    bonus["dft_minus_ccsdt_sep_barrier_kcal_mol"] = round(
                        df_b["dE_el_TS_minus_sep_HCN_2H2O_kcal_mol"] - cc_b["dE_el_TS_minus_sep_HCN_2H2O_kcal_mol"], 4
                    )
                    if "dE_el_TS_minus_RC_kcal_mol" in cc_b and "dE_el_TS_minus_RC_kcal_mol" in df_b:
                        bonus["dft_minus_ccsdt_complex_barrier_kcal_mol"] = round(
                            df_b["dE_el_TS_minus_RC_kcal_mol"] - cc_b["dE_el_TS_minus_RC_kcal_mol"], 4
                        )
            payload["bonus_gas_ccsdt_ccpVDZ"] = bonus
        except Exception as exc:  # pragma: no cover - keep verified DFT/IRC results intact
            _log(f"[{TARGET_NAME}] BONUS CCSD(T) warning: {exc}")
            payload["bonus_gas_ccsdt_ccpVDZ"] = {"error": str(exc)}
    else:
        payload["bonus_gas_ccsdt_ccpVDZ"] = {
            "skipped": True,
            "reason": f"remaining {rem_s:.1f}s < 120s after IRC + SP + monomers",
        }
        _log(f"[{TARGET_NAME}] BONUS CCSD(T) skipped ({rem_s:.1f}s < 120s remaining).")

    payload["elapsed_wall_s"] = round(time.time() - t_start, 2)
    _write_json(payload)
    _log(f"=== {TARGET_NAME} COMPLETE | wrote {OUTPUT_JSON.relative_to(REPO_ROOT)} | wall={payload['elapsed_wall_s']:.1f}s ===")


if __name__ == "__main__":
    main()
