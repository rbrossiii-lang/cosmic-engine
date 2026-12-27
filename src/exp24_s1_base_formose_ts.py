#!/usr/bin/env python3
"""Mission Spine II — Rung 4 Sprint 1 (`exp24_rung4_self_copying_loop_marathon`).

[SME-2] Aqueous Solvation & Tunneling Kinetics Physicist (`water_kinetics_physicist`):
Discover and verify the base-catalyzed (`OH-`) formose `1 -> 2` loop barriers strictly at
diffuse `DF-B3LYP/def2-SVPD` (`opt` & analytical Hessian, IEF-PCM `eps=78.4`, `grid=2`,
`leb=17`, `def2-universal-jkfit`, `symmetry=False`) and `DF-B3LYP/def2-TZVPD` SP (`eps=78.4`
& `eps=60.9`, `grid=3`, `leb=17`, `def2-universal-jkfit`, `symmetry=False`), ZERO freezes,
ZERO hardcoded paths, atomic JSON checkpoints.

Phases (each <8 min wall time, atomic checkpoint handoff):
  - `ts_f2_prfo`    : Unconstrained DF-B3LYP/def2-SVPD Baker P-RFO for TS_F2_aldol_enolate_CH2O
  - `ts_f2_hess_sp` : Exact analytical def2-SVPD Hessian + dual-eps def2-TZVPD SP + kinetics for TS_F2
  - `ts_f1_prfo`    : Diffuse RHF/3-21++G seed + unconstrained DF-B3LYP/def2-SVPD Baker P-RFO for TS_F1_enol_OH
  - `ts_f1_hess_sp` : Exact analytical def2-SVPD Hessian + dual-eps def2-TZVPD SP + pH 7..10 kinetics for TS_F1
  - `irc`           : Initial bidirectional mass-weighted IRC descent checkpoints for Sprint #2
  - `merge`         : Assemble final exp24_s1_base_formose_ts.json + expert board brief
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import quantum_core as qc  # noqa: E402
import exp22_s2_mgx_and_cannizzaro as e22  # noqa: E402

HA_TO_KCAL = e22.HA_TO_KCAL
HA_TO_EV = 27.211386245988
BOHR_TO_ANG = e22.BOHR_TO_ANG
ANG_TO_BOHR = e22.ANG_TO_BOHR
HA_BOHR_TO_EV_A = e22.HA_BOHR_TO_EV_A
R_KCAL_MOL_K = e22.R_KCAL_MOL_K
KB_SI = e22.KB_SI
H_SI = e22.H_SI

FREE_CH2O_FRAC_298K = 0.0009293522686287102   # 99.91% masked at 298.15 K (Rung 3 TS8)
FREE_CH2O_FRAC_353K = 0.006264722708526963    # 99.37% masked at 353.15 K (Rung 3 TS8)

OUT_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = OUT_DIR / "checkpoints"
BOARD_DIR = OUT_DIR / "expert_board"
MAIN_OUT = OUT_DIR / "exp24_s1_base_formose_ts.json"
BOARD_OUT = BOARD_DIR / "exp24_s1_water_kinetics_physicist.json"
LOG_PATH = CKPT_DIR / "exp24_s1_base_formose_ts.log"

TS_F2_SEED_PATH = CKPT_DIR / "s2_formose_hf321g_TS_F2_aldol_enolate_CH2O_gas.json"
REF_F1_W1_PATH = OUT_DIR / "exp22_s2_ts_f1_enol_w1.json"
REF_CANN_PATH = OUT_DIR / "exp22_s2_mgx_and_cannizzaro.json"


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


def human_time(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0.0:
        return "inf"
    if seconds < 1e-9:
        return f"{seconds * 1e12:.2f} ps"
    if seconds < 1e-6:
        return f"{seconds * 1e9:.2f} ns"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.2f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    if seconds < 60.0:
        return f"{seconds:.2f} s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.2f} min"
    if seconds < 86400.0:
        return f"{seconds / 3600.0:.2f} hr"
    if seconds < 365.25 * 86400.0:
        return f"{seconds / 86400.0:.2f} d"
    yr = seconds / (365.25 * 86400.0)
    return f"{yr:.2f} yr" if yr < 1e4 else f"{yr:.2e} yr"


def _assert_diffuse_if_anion(charge: int, basis: str) -> None:
    if int(charge) < 0 and ("D" not in basis and "+" not in basis and "aug" not in basis.lower()):
        raise ValueError(f"REFUSED non-diffuse basis {basis!r} for anion charge={charge}!")


# ---------------------------------------------------------------------------
# Core PySCF evaluators
# ---------------------------------------------------------------------------
def eval_rhf_seed_grad(
    symbols: Sequence[str], coords_ang: np.ndarray, charge: int = -1, spin: int = 0,
    basis: str = "3-21++G", eps: float = 78.4, lebedev_order: int = 11, dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    _assert_diffuse_if_anion(charge, basis)
    t0 = time.time()
    mf = e22.build_rhf_pcm_mf(
        symbols, coords_ang, basis=basis, charge=charge, spin=spin,
        eps=eps, lebedev_order=lebedev_order, conv_tol=1e-8, dm0=dm0, use_df=False,
    )
    if not mf.converged and dm0 is not None:
        mf = e22.build_rhf_pcm_mf(
            symbols, coords_ang, basis=basis, charge=charge, spin=spin,
            eps=eps, lebedev_order=lebedev_order, conv_tol=1e-8, dm0=None, use_df=False,
        )
    if not mf.converged:
        raise RuntimeError(f"RHF/{basis} SCF failed")
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
    return float(mf.e_tot), grad, mf.make_rdm1(), float(time.time() - t0)


def eval_rhf_seed_hess(
    symbols: Sequence[str], coords_ang: np.ndarray, charge: int = -1, spin: int = 0,
    basis: str = "3-21++G", eps: float = 78.4, lebedev_order: int = 11, dm0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Any, float]:
    _assert_diffuse_if_anion(charge, basis)
    t0 = time.time()
    mf = e22.build_rhf_pcm_mf(
        symbols, coords_ang, basis=basis, charge=charge, spin=spin,
        eps=eps, lebedev_order=lebedev_order, conv_tol=1e-8, dm0=dm0, use_df=False,
    )
    h4 = qc.hess_2d_to_4d(mf.Hessian().kernel(), len(symbols))
    h2 = qc.hess_4d_to_2d(h4)
    h2 = 0.5 * (h2 + h2.T)
    return h4, h2, mf, float(time.time() - t0)


def eval_energy_grad(
    symbols: Sequence[str], coords_ang: np.ndarray, basis: str = qc.OPT_BASIS_ANION,
    charge: int = -1, spin: int = 0, eps: float = 78.4, grid_level: int = 2,
    lebedev_order: int = 17, conv_tol: float = 1e-9, dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray, float, Any]:
    _assert_diffuse_if_anion(charge, basis)
    t0 = time.time()
    mf = qc.build_df_solvent_mf(
        symbols, coords_ang, xc=qc.DEFAULT_XC, basis=basis,
        charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
        eps=eps, conv_tol=conv_tol, grid_level=grid_level,
        lebedev_order=lebedev_order, dm0=dm0,
    )
    if not mf.converged and dm0 is not None:
        mf = qc.build_df_solvent_mf(
            symbols, coords_ang, xc=qc.DEFAULT_XC, basis=basis,
            charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
            eps=eps, conv_tol=conv_tol, grid_level=grid_level,
            lebedev_order=lebedev_order, dm0=None,
        )
    if not mf.converged:
        raise RuntimeError(f"SCF failed ({basis}, q={charge}, eps={eps})")
    grad_ha_bohr = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
    return float(mf.e_tot), grad_ha_bohr, mf.make_rdm1(), float(time.time() - t0), mf


def eval_exact_hessian(
    symbols: Sequence[str], coords_ang: np.ndarray, basis: str = qc.OPT_BASIS_ANION,
    charge: int = -1, spin: int = 0, eps: float = 78.4, grid_level: int = 2,
    lebedev_order: int = 17, conv_tol: float = 1e-9, dm0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Any, float]:
    _assert_diffuse_if_anion(charge, basis)
    t0 = time.time()
    mf = qc.build_df_solvent_mf(
        symbols, coords_ang, xc=qc.DEFAULT_XC, basis=basis,
        charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
        eps=eps, conv_tol=conv_tol, grid_level=grid_level,
        lebedev_order=lebedev_order, dm0=dm0,
    )
    if not mf.converged:
        raise RuntimeError(f"SCF failed before Hessian ({basis}, q={charge})")
    hess_4d = np.asarray(mf.Hessian().kernel(), dtype=float)
    hess_2d = qc.hess_4d_to_2d(hess_4d)
    hess_2d = 0.5 * (hess_2d + hess_2d.T)
    return hess_4d, hess_2d, mf, float(time.time() - t0)


def eval_dual_eps_sp(
    symbols: Sequence[str], coords_ang: np.ndarray, basis: str = qc.SP_BASIS_ANION,
    charge: int = -1, spin: int = 0, grid_level: int = 3, lebedev_order: int = 17, conv_tol: float = 1e-9,
) -> Dict[str, Any]:
    _assert_diffuse_if_anion(charge, basis)
    t0 = time.time()
    mf78 = qc.build_df_solvent_mf(
        symbols, coords_ang, xc=qc.DEFAULT_XC, basis=basis,
        charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
        eps=78.4, conv_tol=conv_tol, grid_level=grid_level, lebedev_order=lebedev_order, dm0=None,
    )
    if not mf78.converged:
        raise RuntimeError(f"SP eps=78.4 failed ({basis}, q={charge})")
    t78 = time.time() - t0
    dip78, dip78_vec = qc.com_dipole_debye(mf78, symbols, coords_ang)
    dm78 = mf78.make_rdm1()

    t1 = time.time()
    mf60 = qc.build_df_solvent_mf(
        symbols, coords_ang, xc=qc.DEFAULT_XC, basis=basis,
        charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
        eps=60.9, conv_tol=conv_tol, grid_level=grid_level, lebedev_order=lebedev_order, dm0=dm78,
    )
    if not mf60.converged:
        mf60 = qc.build_df_solvent_mf(
            symbols, coords_ang, xc=qc.DEFAULT_XC, basis=basis,
            charge=charge, spin=spin, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
            eps=60.9, conv_tol=conv_tol, grid_level=grid_level, lebedev_order=lebedev_order, dm0=None,
        )
    if not mf60.converged:
        raise RuntimeError(f"SP eps=60.9 failed ({basis}, q={charge})")
    t60 = time.time() - t1
    dip60, dip60_vec = qc.com_dipole_debye(mf60, symbols, coords_ang)

    e78 = float(mf78.e_tot)
    e60 = float(mf60.e_tot)
    return {
        "basis": basis,
        "xc": qc.DEFAULT_XC,
        "solvent_model": qc.DEFAULT_SOLVENT_MODEL,
        "auxbasis": qc.DF_AUXBASIS,
        "grid_level": int(grid_level),
        "lebedev_order": int(lebedev_order),
        "n_ao": int(mf78.mol.nao),
        "E_eps78p4_ha": e78,
        "E_eps60p9_ha": e60,
        "delta_eps_60p9_minus_78p4_kcal_mol": round((e60 - e78) * HA_TO_KCAL, 4),
        "dipole_com_eps78p4_debye": round(dip78, 4),
        "dipole_com_vec_eps78p4_debye": dip78_vec,
        "dipole_com_eps60p9_debye": round(dip60, 4),
        "dipole_com_vec_eps60p9_debye": dip60_vec,
        "wall_s_eps78p4": round(t78, 2),
        "wall_s_eps60p9": round(t60, 2),
        "wall_s_total": round(t78 + t60, 2),
    }


# ---------------------------------------------------------------------------
# Generalized Baker P-RFO optimizer (checkpoints H_2d + follow_vec for seamless resume)
# ---------------------------------------------------------------------------
def run_prfo_generic(
    label: str,
    symbols: Sequence[str],
    coords_init_ang: np.ndarray,
    eval_fn: Callable[[np.ndarray, Any], Tuple[float, np.ndarray, Any, float]],
    hess_init_2d: np.ndarray,
    max_steps: int = 24,
    fmax_ev_a: float = 0.015,
    trust_init: float = 0.20,
    follow_vec_init: Optional[np.ndarray] = None,
    wall_budget_s: float = 450.0,
    ckpt_path: Optional[Path] = None,
    diag_fn: Optional[Callable[[np.ndarray], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    t_start = time.time()
    coords_bohr = np.asarray(coords_init_ang, dtype=float) * ANG_TO_BOHR
    dm0 = None
    history: List[Dict[str, Any]] = []

    e_ha, grad_2d, dm0, eval_s = eval_fn(coords_bohr * BOHR_TO_ANG, dm0)
    grad_vec = grad_2d.reshape(-1)
    maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
    maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A

    H = 0.5 * (hess_init_2d + hess_init_2d.T)
    follow_vec = follow_vec_init
    if follow_vec is not None:
        follow_vec = np.asarray(follow_vec, dtype=float).reshape(-1)
        follow_vec = follow_vec / max(float(np.linalg.norm(follow_vec)), 1e-12)

    trust = float(trust_init)
    converged = (maxf <= fmax_ev_a)
    d0 = diag_fn(coords_bohr * BOHR_TO_ANG) if diag_fn else {}
    log(f"[{label}] P-RFO start: E={e_ha:.7f} Ha maxF={maxf:.5f} eV/A eval={eval_s:.1f}s {d0}")

    for step in range(max_steps):
        if converged:
            break
        if time.time() - t_start > wall_budget_s:
            log(f"[{label}] Wall budget {wall_budget_s:.0f}s reached at step {step}; stopping cleanly.")
            break

        dx_3d, follow_vec, sinfo = e22.baker_prfo_step(
            coords_bohr, grad_vec, H,
            prev_follow_vec=follow_vec,
            trust_radius_bohr=trust,
            max_atom_step_bohr=min(0.25, trust * 1.15),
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

        H = e22.bofill_update(H, (coords_bohr - prev_coords_bohr).reshape(-1), grad_vec - prev_grad_vec)

        de_act = e_ha - prev_e_ha
        de_pred = sinfo["dE_pred_ha"]
        ratio = (de_act / de_pred) if abs(de_pred) > 1e-6 else 1.0
        if (0.5 <= ratio <= 1.8) and (sinfo["scale"] < 1.0):
            trust = min(0.28, trust * 1.25)
        elif (ratio < 0.0 or ratio > 3.0) and maxf > 0.03:
            trust = max(0.05, trust * 0.65)

        diags = diag_fn(coords_bohr * BOHR_TO_ANG) if diag_fn else {}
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
            "diags": diags,
            **sinfo,
        }
        history.append(rec)
        log(
            f"[{label}] step {step+1:02d}: E={e_ha:.7f} maxF={maxf:.5f} eV/A "
            f"nNeg={sinfo['n_neg_evals_hess']} eval={sinfo['follow_eval_ha_bohr2']:+.4f} "
            f"ov={sinfo['follow_overlap']:.3f} trust={trust:.3f} {eval_s:.1f}s {diags}"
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
                "H_2d": H.tolist(),
                "follow_vec": follow_vec.tolist() if follow_vec is not None else None,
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


class FastRHFUmbrellaCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(
        self, charge: int, spin: int, idx_a: int, idx_h: int, idx_b: int,
        q_target_A: float, k_ev_A2: float = 28.0, basis: str = "3-21++G",
    ) -> None:
        super().__init__()
        self.charge = int(charge)
        self.spin = int(spin)
        self.idx_a = int(idx_a)
        self.idx_h = int(idx_h)
        self.idx_b = int(idx_b)
        self.q_target_A = float(q_target_A)
        self.k_ev_A2 = float(k_ev_A2)
        self.basis = basis
        self.dm0: Optional[np.ndarray] = None
        self.last_true_e_ha: float = float("nan")
        self.last_q_A: float = float("nan")

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        symbols = atoms.get_chemical_symbols()
        coords = atoms.get_positions()
        e_ha, grad_ha_bohr, dm0, _ = eval_rhf_seed_grad(
            symbols, coords, charge=self.charge, spin=self.spin, basis=self.basis,
            eps=78.4, lebedev_order=11, dm0=self.dm0,
        )
        self.dm0 = dm0
        self.last_true_e_ha = e_ha
        f_true = -grad_ha_bohr * HA_BOHR_TO_EV_A
        va = coords[self.idx_h] - coords[self.idx_a]
        vb = coords[self.idx_h] - coords[self.idx_b]
        ra = float(np.linalg.norm(va))
        rb = float(np.linalg.norm(vb))
        ua = va / max(ra, 1e-12)
        ub = vb / max(rb, 1e-12)
        q = ra - rb
        self.last_q_A = q
        dq = q - self.q_target_A
        e_umb = 0.5 * self.k_ev_A2 * dq * dq
        f_umb = np.zeros_like(f_true)
        coef = self.k_ev_A2 * dq
        f_umb[self.idx_h] -= coef * (ua - ub)
        f_umb[self.idx_a] -= coef * (-ua)
        f_umb[self.idx_b] -= coef * (ub)
        self.results["energy"] = e_ha * HA_TO_EV + e_umb
        self.results["forces"] = f_true + f_umb


# ---------------------------------------------------------------------------
# Kinetics Helper
# ---------------------------------------------------------------------------
def compute_bimolecular_kinetics(
    dG_act_kcal: float, V1_zpe_kcal: float, V2_zpe_kcal: Optional[float],
    nu_imag_cm1: float, T_K: float, partner_concs_M: Dict[str, float],
) -> Dict[str, Any]:
    kbt_h = (KB_SI * T_K) / H_SI
    k_tst = kbt_h * math.exp(-dG_act_kcal / (R_KCAL_MOL_K * T_K))
    v2_used = float(V2_zpe_kcal) if (V2_zpe_kcal is not None and V2_zpe_kcal > 0.5) else float(V1_zpe_kcal)
    v2_assumed_sym = not (V2_zpe_kcal is not None and V2_zpe_kcal > 0.5)
    kw, ke = e22.eckart_kappa(max(0.0, float(V1_zpe_kcal)), max(0.0, v2_used), abs(float(nu_imag_cm1)), T_K)
    if not math.isfinite(ke):
        ke = kw
    tun_model, kappa_prim, eck_bd, eck_note = qc.choose_primary_tunneling(nu_imag_cm1, kw, ke)
    k_tun = k_tst * kappa_prim
    k_eff = qc.diffusion_capped_rate(k_tun, T_K=T_K, molecularity=2)
    k_diff = qc.water_diffusion_k_bimol(T_K)
    clocks: Dict[str, Any] = {}
    for label, conc_m in partner_concs_M.items():
        k_pseudo = k_eff * float(conc_m)
        t_half = math.log(2.0) / k_pseudo if k_pseudo > 0.0 else float("inf")
        clocks[label] = {
            "partner_M": float(conc_m),
            "k_pseudo_s_inv": k_pseudo,
            "t_half_s": t_half,
            "t_half_human": human_time(t_half),
        }
    return {
        "T_K": float(T_K),
        "pKw_T": round(qc.water_pkw(T_K), 4),
        "eps_phys_ref": round(qc.water_dielectric_ref(T_K), 2),
        "dG_act_1M_kcal_mol": round(dG_act_kcal, 4),
        "V1_zpe_kcal_mol": round(V1_zpe_kcal, 4),
        "V2_zpe_used_kcal_mol": round(v2_used, 4),
        "V2_assumed_symmetric": bool(v2_assumed_sym),
        "kappa_wigner": round(kw, 4),
        "kappa_eckart": round(ke, 4),
        "primary_tunneling_model": tun_model,
        "kappa_primary": round(kappa_prim, 4),
        "eckart_breakdown": bool(eck_bd),
        "eckart_note": eck_note,
        "k_TST_M1_s1": k_tst,
        "k_tun_M1_s1": k_tun,
        "k_diff_cap_M1_s1": k_diff,
        "k_eff_M1_s1": k_eff,
        "diffusion_limited": bool(k_tun > 0.1 * k_diff),
        "clocks": clocks,
    }


def load_monomers() -> Dict[str, Any]:
    d = load_json_if_exists(CKPT_DIR / "exp24_s1_matched_monomers.json")
    if not d or not d.get("complete"):
        raise RuntimeError("Missing exp24_s1_matched_monomers.json!")
    return d


# ---------------------------------------------------------------------------
# Diagnostics for TS_F2 and TS_F1
# ---------------------------------------------------------------------------
def f2_diags(coords: np.ndarray) -> Dict[str, Any]:
    return {
        "C2_C3_A": round(float(np.linalg.norm(coords[3] - coords[7])), 4),
        "C1_C2_A": round(float(np.linalg.norm(coords[0] - coords[3])), 4),
        "C1_O1_A": round(float(np.linalg.norm(coords[0] - coords[1])), 4),
        "C3_O3_A": round(float(np.linalg.norm(coords[7] - coords[8])), 4),
        "O2_HO2_A": round(float(np.linalg.norm(coords[4] - coords[6])), 4),
        "O1_HO2_A": round(float(np.linalg.norm(coords[1] - coords[6])), 4),
    }


def f2_mode_diagnostics(coords: np.ndarray, mode_cart: Optional[np.ndarray]) -> Dict[str, Any]:
    if mode_cart is None:
        return {"is_cc_aldol_mode": False, "reason": "no_imag_mode"}
    m = np.asarray(mode_cart, dtype=float).reshape(len(coords), 3)
    m /= max(float(np.linalg.norm(m)), 1e-12)
    u_cc = coords[7] - coords[3]
    u_cc /= max(float(np.linalg.norm(u_cc)), 1e-12)
    dq_cc = float(np.dot(m[7] - m[3], u_cc))
    cc_atom_frac = float(np.sum(m[3]**2) + np.sum(m[7]**2))
    hint = np.zeros_like(m)
    hint[7] = u_cc
    hint[3] = -u_cc
    hint /= float(np.linalg.norm(hint))
    ov_cc = float(abs(np.dot(m.reshape(-1), hint.reshape(-1))))
    return {
        "is_cc_aldol_mode": bool(abs(dq_cc) >= 0.40 and ov_cc >= 0.35),
        "dq_C2_C3": round(dq_cc, 4),
        "C2_C3_stretch_overlap": round(ov_cc, 4),
        "C2_plus_C3_disp_sq_frac": round(cc_atom_frac, 4),
        **f2_diags(coords),
    }


def f1_oh_diags(coords: np.ndarray) -> Dict[str, Any]:
    return {
        "C2_Ha_A": round(float(np.linalg.norm(coords[3] - coords[5])), 4),
        "O3_Ha_A": round(float(np.linalg.norm(coords[8] - coords[5])), 4),
        "C2_O3_A": round(float(np.linalg.norm(coords[3] - coords[8])), 4),
        "O2_HOH_A": round(float(np.linalg.norm(coords[4] - coords[7])), 4),
        "O3_HOH_A": round(float(np.linalg.norm(coords[8] - coords[7])), 4),
        "C1_C2_A": round(float(np.linalg.norm(coords[0] - coords[3])), 4),
        "C1_O1_A": round(float(np.linalg.norm(coords[0] - coords[1])), 4),
        "C2_Ha_O3_deg": round(e22.angle_deg(coords[3], coords[5], coords[8]), 1),
    }


def f1_oh_mode_diagnostics(coords: np.ndarray, mode_cart: Optional[np.ndarray]) -> Dict[str, Any]:
    if mode_cart is None:
        return {"is_alpha_ch_pt_mode": False, "reason": "no_imag_mode"}
    m = np.asarray(mode_cart, dtype=float).reshape(len(coords), 3)
    m /= max(float(np.linalg.norm(m)), 1e-12)
    u_ch = (coords[5] - coords[3]) / max(float(np.linalg.norm(coords[5] - coords[3])), 1e-12)
    u_oh = (coords[5] - coords[8]) / max(float(np.linalg.norm(coords[5] - coords[8])), 1e-12)
    dq_ch = float(np.dot(m[5] - m[3], u_ch))
    dq_oh = float(np.dot(m[5] - m[8], u_oh))
    ha_frac = float(np.sum(m[5] ** 2))
    o2_hoh_stretch = float(abs(np.dot(m[7] - m[4], (coords[7] - coords[4]) / np.linalg.norm(coords[7] - coords[4]))))
    anti_corr = (dq_ch * dq_oh) < 0.0
    return {
        "is_alpha_ch_pt_mode": bool(anti_corr and ha_frac >= 0.30 and o2_hoh_stretch < 0.25),
        "Ha_disp_sq_frac": round(ha_frac, 4),
        "dq_C2_Ha": round(dq_ch, 4),
        "dq_O3_Ha": round(dq_oh, 4),
        "opposite_sign_CH_OH": bool(anti_corr),
        "O2_HOH_stretch_amp": round(o2_hoh_stretch, 4),
        **f1_oh_diags(coords),
    }


def _f1_pt_hint(coords: np.ndarray) -> np.ndarray:
    u_pt = coords[8] - coords[3]
    u_pt /= np.linalg.norm(u_pt)
    hint = np.zeros_like(coords)
    hint[5] = u_pt
    hint[3] = -0.25 * u_pt
    hint[8] = -0.25 * u_pt
    return hint


def build_f1_oh_seed(monomers: Dict[str, Any], r_ch_init_A: float = 1.32, r_oh_init_A: float = 1.32) -> Tuple[List[str], np.ndarray]:
    """Build TS-bracketed glycolaldehyde + OH- seed right near q=0 (dCH=1.32, dOH=1.32 A)."""
    ga = monomers["glycolaldehyde"]
    ga_sym = list(ga["symbols"])
    ga_xyz = np.asarray(ga["coords_ang"], dtype=float).copy()
    c2 = ga_xyz[3]
    h2a = ga_xyz[5]
    u = h2a - c2
    u /= np.linalg.norm(u)
    ga_xyz[5] = c2 + r_ch_init_A * u
    o_oh = ga_xyz[5] + r_oh_init_A * u
    perp = np.array([-0.6, -0.7, 0.4], dtype=float)
    perp -= np.dot(perp, u) * u
    perp /= np.linalg.norm(perp)
    h_oh = o_oh + 0.97 * (0.4 * u + 0.9165 * perp)
    return ga_sym + ["O", "H"], np.vstack([ga_xyz, o_oh[None, :], h_oh[None, :]])


# ---------------------------------------------------------------------------
# Sub-phases: ts_f2_prfo, ts_f2_hess_sp, ts_f1_prfo, ts_f1_hess_sp
# ---------------------------------------------------------------------------
def run_ts_f2_prfo() -> None:
    seed_saved = load_json_if_exists(CKPT_DIR / "exp24_s1_seed_rhf321ppg_TS_F2.json")
    if not seed_saved:
        raise RuntimeError("Missing exp24_s1_seed_rhf321ppg_TS_F2.json")
    gas_seed = json.loads(TS_F2_SEED_PATH.read_text(encoding="utf-8"))
    symbols = list(gas_seed["symbols"])
    ckpt_prfo = CKPT_DIR / "exp24_s1_prfo_TS_F2_aldol_enolate_CH2O.json"
    prev = load_json_if_exists(ckpt_prfo)
    if prev and prev.get("converged"):
        log(f"[TS_F2_PRFO] Already converged (maxF={prev['maxF_eV_A']:.5f} eV/A)!")
        return

    coords_start = np.asarray(prev["coords_ang"], dtype=float) if (prev and prev.get("coords_ang")) else np.asarray(seed_saved["coords_ang"], dtype=float)
    h_init = np.asarray(prev["H_2d"], dtype=float) if (prev and prev.get("H_2d") is not None) else np.asarray(seed_saved["hess_2d"], dtype=float)
    f_init = np.asarray(prev["follow_vec"], dtype=float) if (prev and prev.get("follow_vec") is not None) else np.asarray(seed_saved["follow_vec"], dtype=float)

    def dft_eval(c_ang: np.ndarray, dm: Any):
        e, g, dm_out, dt, _ = eval_energy_grad(
            symbols, c_ang, basis=qc.OPT_BASIS_ANION, charge=-1, spin=0,
            eps=78.4, grid_level=2, lebedev_order=17, dm0=dm,
        )
        return e, g, dm_out, dt

    log(f"[TS_F2_PRFO] Launching DF-B3LYP/def2-SVPD Baker P-RFO (start maxF={prev.get('maxF_eV_A') if prev else 'init'})...")
    res = run_prfo_generic(
        label="TS_F2_SVPD", symbols=symbols, coords_init_ang=coords_start,
        eval_fn=dft_eval, hess_init_2d=h_init, max_steps=18, fmax_ev_a=0.015,
        trust_init=0.18, follow_vec_init=f_init, wall_budget_s=450.0,
        ckpt_path=ckpt_prfo, diag_fn=f2_diags,
    )
    log(f"[TS_F2_PRFO] Finished: converged={res['converged']} steps={res['steps']} maxF={res['maxF_eV_A']:.5f} eV/A ({res['wall_s']:.1f}s)")


def run_ts_f2_hess_sp(monomers: Dict[str, Any]) -> Dict[str, Any]:
    ckpt_final = CKPT_DIR / "exp24_s1_TS_F2_aldol_enolate_CH2O_final.json"
    cached = load_json_if_exists(ckpt_final)
    if cached and cached.get("ts_verified"):
        log("[TS_F2_HESS_SP] Loaded verified TS_F2_aldol_enolate_CH2O.")
        return cached

    t0 = time.time()
    prfo = load_json_if_exists(CKPT_DIR / "exp24_s1_prfo_TS_F2_aldol_enolate_CH2O.json")
    if not prfo:
        raise RuntimeError("Missing TS_F2 PRFO checkpoint!")
    symbols = list(prfo["symbols"])
    coords_ts = np.asarray(prfo["coords_ang"], dtype=float)
    charge, spin = -1, 0

    log(f"[TS_F2_HESS_SP] Computing exact analytical DF-B3LYP/def2-SVPD Hessian (OMP={os.environ.get('OMP_NUM_THREADS')})...")
    hess_4d, hess_2d, mf_opt, hess_s = eval_exact_hessian(
        symbols, coords_ts, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin,
        eps=78.4, grid_level=2, lebedev_order=17,
    )
    har = e22.harmonic_analysis_sorted(mf_opt.mol, hess_4d)
    log(f"[TS_F2_HESS_SP] Hessian done ({hess_s:.1f}s): N_imag={har['n_imag']} imag={har['freqs_imag_cm1']} min_real={har['freqs_real_cm1'][:3]}")

    log("[TS_F2_HESS_SP] Computing DF-B3LYP/def2-TZVPD SPs (eps=78.4 & 60.9, grid=3, leb=17)...")
    sp = eval_dual_eps_sp(symbols, coords_ts, basis=qc.SP_BASIS_ANION, charge=charge, spin=spin, grid_level=3, lebedev_order=17)
    dip_opt, dip_opt_vec = qc.com_dipole_debye(mf_opt, symbols, coords_ts)
    e_opt = float(mf_opt.e_tot)

    th298_rrho = e22.compute_thermo_block(
        mf_opt.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], 1, 298.15, qrrho=False,
        e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"],
    )
    th298_qrrho = e22.compute_thermo_block(
        mf_opt.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], 1, 298.15, qrrho=True,
        e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"],
    )
    th353_rrho = e22.compute_thermo_block(
        mf_opt.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], 1, 353.15, qrrho=False,
        e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"],
    )
    th353_qrrho = e22.compute_thermo_block(
        mf_opt.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], 1, 353.15, qrrho=True,
        e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"],
    )
    native_check = qc.native_pyscf_thermo_summary(
        symbols, coords_ts, e_opt, hess_2d, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin, T_K=298.15,
    )

    m_enol = monomers["glycolaldehyde_enolate_SVPD"]
    m_ch2o = monomers["CH2O"]
    ts_counts = e22.formula_counts(symbols)
    r_counts = e22.formula_counts(m_enol["symbols"] + m_ch2o["symbols"])
    spin_bal = qc.verify_reaction_spin_balance([m_enol["spin"], m_ch2o["spin"]], spin, [0])

    dE_fwd_78 = (sp["E_eps78p4_ha"] - m_enol["E_tzvpd_eps78p4_ha"] - m_ch2o["E_tzvpd_eps78p4_ha"]) * HA_TO_KCAL
    dE_fwd_60 = (sp["E_eps60p9_ha"] - m_enol["E_tzvpd_eps60p9_ha"] - m_ch2o["E_tzvpd_eps60p9_ha"]) * HA_TO_KCAL
    V1_zpe_78 = dE_fwd_78 + (th298_rrho["ZPE_ha"] - m_enol["ZPE_ha"] - m_ch2o["ZPE_ha"]) * HA_TO_KCAL
    V1_zpe_60 = dE_fwd_60 + (th298_rrho["ZPE_ha"] - m_enol["ZPE_ha"] - m_ch2o["ZPE_ha"]) * HA_TO_KCAL
    dG_298_rrho = (th298_rrho["G_tzvpd_1M_sigma_ideal_ha"] - m_enol["G_298K_1M_rrho_eps78p4_ha"] - m_ch2o["G_298K_1M_rrho_eps78p4_ha"]) * HA_TO_KCAL
    dG_298_qrrho = (th298_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - m_enol["G_298K_1M_qrrho_eps78p4_ha"] - m_ch2o["G_298K_1M_qrrho_eps78p4_ha"]) * HA_TO_KCAL
    dG_353_rrho_60 = (th353_rrho["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - m_enol["G_353K_1M_rrho_eps60p9_ha"] - m_ch2o["G_353K_1M_rrho_eps60p9_ha"]) * HA_TO_KCAL
    dG_353_qrrho_60 = (th353_qrrho["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - m_enol["G_353K_1M_qrrho_eps60p9_ha"] - m_ch2o["G_353K_1M_qrrho_eps60p9_ha"]) * HA_TO_KCAL
    dG_353_qrrho_78 = (th353_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - m_enol["G_353K_1M_qrrho_eps78p4_ha"] - m_ch2o["G_353K_1M_qrrho_eps78p4_ha"]) * HA_TO_KCAL

    nu_imag = har["freqs_imag_cm1"][0] if har["freqs_imag_cm1"] else 0.0
    mode_diag = f2_mode_diagnostics(coords_ts, har["imag_mode_cart"])
    maxf = float(prfo["maxF_eV_A"])
    ts_verified = bool(
        prfo.get("converged")
        and maxf <= 0.015
        and har["n_imag"] == 1
        and nu_imag <= -50.0
        and mode_diag["is_cc_aldol_mode"]
    )

    kin_298 = compute_bimolecular_kinetics(
        dG_298_qrrho, V1_zpe_78, None, nu_imag, 298.15,
        partner_concs_M={"unmasked_100mM": 0.1, "masked_99p91pct_100mM": 0.1 * FREE_CH2O_FRAC_298K},
    )
    kin_353 = compute_bimolecular_kinetics(
        dG_353_qrrho_60, V1_zpe_60, None, nu_imag, 353.15,
        partner_concs_M={"unmasked_100mM": 0.1, "masked_99p37pct_100mM": 0.1 * FREE_CH2O_FRAC_353K},
    )

    log(
        f"[TS_F2_HESS_SP] VERIFIED={ts_verified} N_imag={har['n_imag']} nu*={nu_imag:.2f} cm^-1 maxF={maxf:.5f} | "
        f"dG‡(298K,1M,QRRHO)={dG_298_qrrho:.3f} kcal/mol (unm={kin_298['clocks']['unmasked_100mM']['t_half_human']}, "
        f"msk={kin_298['clocks']['masked_99p91pct_100mM']['t_half_human']}) | "
        f"353K(eps=60.9): dG‡={dG_353_qrrho_60:.3f} (msk={kin_353['clocks']['masked_99p37pct_100mM']['t_half_human']})"
    )

    res = {
        "id": "TS_F2_aldol_enolate_CH2O",
        "equation": "[HOCH=CH-O]- + CH2O -> [O=CH-CH(OH)-CH2O]-",
        "n_atoms": len(symbols),
        "charge": charge,
        "spin": spin,
        "formula_counts": ts_counts,
        "atoms_ok": bool(ts_counts == r_counts),
        "charge_ok": bool(charge == m_enol["charge"] + m_ch2o["charge"]),
        "spin_balance": spin_bal,
        "basis_opt": qc.OPT_BASIS_ANION,
        "basis_sp": qc.SP_BASIS_ANION,
        "auxbasis": qc.DF_AUXBASIS,
        "symmetry_disabled": True,
        "zero_coordinate_freezes": True,
        "ts_verified": ts_verified,
        "opt_converged": bool(prfo.get("converged")),
        "max_force_eV_A": round(maxf, 6),
        "max_force_comp_eV_A": round(float(prfo.get("maxF_comp_eV_A", maxf)), 6),
        "n_imag": int(har["n_imag"]),
        "nu_imag_cm1": round(nu_imag, 3),
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "freqs_real_max3_cm1": har["freqs_real_cm1"][-3:],
        "mode_diagnostics": mode_diag,
        "E_opt_ha": e_opt,
        "sp_tzvpd": sp,
        "dipole_opt_com_debye": round(dip_opt, 4),
        "dipole_opt_com_vec_debye": dip_opt_vec,
        "native_pyscf_thermo_check_298K": native_check,
        "thermo_298K_rrho": th298_rrho,
        "thermo_298K_qrrho": th298_qrrho,
        "thermo_353K_rrho": th353_rrho,
        "thermo_353K_qrrho": th353_qrrho,
        "barriers_tzvpd_kcal_mol": {
            "dE_fwd_eps78p4": round(dE_fwd_78, 4),
            "dE_fwd_eps60p9": round(dE_fwd_60, 4),
            "V1_zpe_eps78p4": round(V1_zpe_78, 4),
            "V1_zpe_eps60p9": round(V1_zpe_60, 4),
            "dG_fwd_298K_1M_rrho": round(dG_298_rrho, 4),
            "dG_fwd_298K_1M_qrrho": round(dG_298_qrrho, 4),
            "dG_fwd_353K_1M_rrho_eps60p9": round(dG_353_rrho_60, 4),
            "dG_fwd_353K_1M_qrrho_eps60p9": round(dG_353_qrrho_60, 4),
            "dG_fwd_353K_1M_qrrho_eps78p4": round(dG_353_qrrho_78, 4),
            "eps_shift_353K_60p9_minus_78p4": round(dG_353_qrrho_60 - dG_353_qrrho_78, 4),
        },
        "kinetics_298K_eps78p4": kin_298,
        "kinetics_353K_eps60p9": kin_353,
        "symbols": symbols,
        "coords_ang": np.round(coords_ts, 7).tolist(),
        "imag_mode_cart": np.round(har["imag_mode_cart"], 6).tolist() if har["imag_mode_cart"] is not None else None,
        "xyz_ang": e22.format_xyz(symbols, coords_ts, f"TS_F2_aldol_enolate_CH2O nu*={nu_imag:.2f} cm^-1"),
        "hess_wall_s": round(hess_s, 2),
        "wall_s": round(time.time() - t0, 2),
    }
    save_json(ckpt_final, res)
    return res


def run_ts_f1_prfo(monomers: Dict[str, Any]) -> None:
    ckpt_seed = CKPT_DIR / "exp24_s1_seed_rhf321ppg_TS_F1_enol_OH.json"
    ckpt_prfo = CKPT_DIR / "exp24_s1_prfo_TS_F1_enol_OH.json"
    prev = load_json_if_exists(ckpt_prfo)
    if prev and prev.get("converged"):
        log(f"[TS_F1_PRFO] Already converged (maxF={prev['maxF_eV_A']:.5f} eV/A)!")
        return

    symbols, coords_init = build_f1_oh_seed(monomers, r_ch_init_A=1.32, r_oh_init_A=1.32)
    charge, spin = -1, 0

    seed_saved = load_json_if_exists(ckpt_seed)
    if seed_saved and seed_saved.get("hess_2d") is not None:
        log("[TS_F1_PRFO] Reusing RHF/3-21++G TS_F1 seed checkpoint.")
        coords_seed = np.asarray(seed_saved["coords_ang"], dtype=float)
        h_seed_2d = np.asarray(seed_saved["hess_2d"], dtype=float)
        follow_seed = np.asarray(seed_saved["follow_vec"], dtype=float)
    else:
        # 1) Fast 6-step RHF/3-21++G umbrella pre-relax at q=0.00 A (~40s)
        log("[TS_F1_PRFO] Fast 6-step RHF/3-21++G q=0.00 A pre-relax for TS_F1_enol_OH...")
        t_u = time.time()
        calc = FastRHFUmbrellaCalculator(charge=-1, spin=0, idx_a=3, idx_h=5, idx_b=8, q_target_A=0.00, k_ev_A2=28.0)
        atoms = Atoms(symbols=symbols, positions=coords_init)
        atoms.calc = calc
        BFGS(atoms, logfile=None, maxstep=0.18).run(fmax=0.06, steps=6)
        coords_pre = atoms.get_positions().copy()
        log(f"[TS_F1_PRFO] Pre-relax done ({time.time()-t_u:.1f}s): {f1_oh_diags(coords_pre)}")

        # 2) Exact RHF/3-21++G Hessian + 8-step RHF P-RFO (~120s)
        _, h0_2d, mf0, hs0 = eval_rhf_seed_hess(symbols, coords_pre, charge=charge, spin=spin, dm0=calc.dm0)
        log(f"[TS_F1_PRFO] Initial RHF/3-21++G Hessian ({hs0:.1f}s) done.")
        prfo_rhf = run_prfo_generic(
            label="TS_F1_RHF321ppG", symbols=symbols, coords_init_ang=coords_pre,
            eval_fn=lambda c, dm: eval_rhf_seed_grad(symbols, c, charge=charge, spin=spin, dm0=dm),
            hess_init_2d=h0_2d, max_steps=10, fmax_ev_a=0.025, trust_init=0.16,
            follow_vec_init=_f1_pt_hint(coords_pre), wall_budget_s=90.0, diag_fn=f1_oh_diags,
        )
        coords_seed = prfo_rhf["coords_ang"]
        h4_s, h_seed_2d, mf_s, hs1 = eval_rhf_seed_hess(symbols, coords_seed, charge=charge, spin=spin, dm0=prfo_rhf["dm0"])
        har_s = e22.harmonic_analysis_sorted(mf_s.mol, h4_s)
        follow_seed = har_s["imag_mode_cart"] if har_s["imag_mode_cart"] is not None else _f1_pt_hint(coords_seed)
        log(f"[TS_F1_PRFO] RHF/3-21++G seed done ({hs1:.1f}s): N_imag={har_s['n_imag']} imag={har_s['freqs_imag_cm1']} {f1_oh_diags(coords_seed)}")
        save_json(ckpt_seed, {
            "symbols": symbols,
            "coords_ang": coords_seed.tolist(),
            "hess_2d": h_seed_2d.tolist(),
            "follow_vec": follow_seed.tolist(),
            "n_imag": har_s["n_imag"],
            "freqs_imag_cm1": har_s["freqs_imag_cm1"],
        })

    # 3) Unconstrained DF-B3LYP/def2-SVPD IEF-PCM Baker P-RFO
    coords_start = np.asarray(prev["coords_ang"], dtype=float) if (prev and prev.get("coords_ang")) else coords_seed
    h_init = np.asarray(prev["H_2d"], dtype=float) if (prev and prev.get("H_2d") is not None) else h_seed_2d
    f_init = np.asarray(prev["follow_vec"], dtype=float) if (prev and prev.get("follow_vec") is not None) else follow_seed

    def dft_eval(c_ang: np.ndarray, dm: Any):
        e, g, dm_out, dt, _ = eval_energy_grad(
            symbols, c_ang, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin,
            eps=78.4, grid_level=2, lebedev_order=17, dm0=dm,
        )
        return e, g, dm_out, dt

    log("[TS_F1_PRFO] Running unconstrained DF-B3LYP/def2-SVPD IEF-PCM Baker P-RFO for TS_F1_enol_OH...")
    res = run_prfo_generic(
        label="TS_F1_SVPD", symbols=symbols, coords_init_ang=coords_start,
        eval_fn=dft_eval, hess_init_2d=h_init, max_steps=18, fmax_ev_a=0.015,
        trust_init=0.16, follow_vec_init=f_init, wall_budget_s=360.0,
        ckpt_path=ckpt_prfo, diag_fn=f1_oh_diags,
    )
    log(f"[TS_F1_PRFO] Finished: converged={res['converged']} steps={res['steps']} maxF={res['maxF_eV_A']:.5f} eV/A ({res['wall_s']:.1f}s)")


def run_ts_f1_hess_sp(monomers: Dict[str, Any]) -> Dict[str, Any]:
    ckpt_final = CKPT_DIR / "exp24_s1_TS_F1_enol_OH_final.json"
    cached = load_json_if_exists(ckpt_final)
    if cached and cached.get("ts_verified"):
        log("[TS_F1_HESS_SP] Loaded verified TS_F1_enol_OH.")
        return cached

    t0 = time.time()
    prfo = load_json_if_exists(CKPT_DIR / "exp24_s1_prfo_TS_F1_enol_OH.json")
    if not prfo:
        raise RuntimeError("Missing TS_F1 PRFO checkpoint!")
    symbols = list(prfo["symbols"])
    coords_ts = np.asarray(prfo["coords_ang"], dtype=float)
    charge, spin = -1, 0

    log(f"[TS_F1_HESS_SP] Computing exact analytical DF-B3LYP/def2-SVPD Hessian (OMP={os.environ.get('OMP_NUM_THREADS')})...")
    hess_4d, hess_2d, mf_opt, hess_s = eval_exact_hessian(
        symbols, coords_ts, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin,
        eps=78.4, grid_level=2, lebedev_order=17,
    )
    har = e22.harmonic_analysis_sorted(mf_opt.mol, hess_4d)
    log(f"[TS_F1_HESS_SP] Hessian done ({hess_s:.1f}s): N_imag={har['n_imag']} imag={har['freqs_imag_cm1']} min_real={har['freqs_real_cm1'][:3]}")

    log("[TS_F1_HESS_SP] Computing DF-B3LYP/def2-TZVPD SPs (eps=78.4 & 60.9, grid=3, leb=17)...")
    sp = eval_dual_eps_sp(symbols, coords_ts, basis=qc.SP_BASIS_ANION, charge=charge, spin=spin, grid_level=3, lebedev_order=17)
    dip_opt, dip_opt_vec = qc.com_dipole_debye(mf_opt, symbols, coords_ts)
    e_opt = float(mf_opt.e_tot)

    th298_rrho = e22.compute_thermo_block(
        mf_opt.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], 1, 298.15, qrrho=False,
        e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"],
    )
    th298_qrrho = e22.compute_thermo_block(
        mf_opt.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], 1, 298.15, qrrho=True,
        e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"],
    )
    th353_rrho = e22.compute_thermo_block(
        mf_opt.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], 1, 353.15, qrrho=False,
        e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"],
    )
    th353_qrrho = e22.compute_thermo_block(
        mf_opt.mol, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], 1, 353.15, qrrho=True,
        e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"],
    )
    native_check = qc.native_pyscf_thermo_summary(
        symbols, coords_ts, e_opt, hess_2d, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin, T_K=298.15,
    )

    r_mons = [monomers["glycolaldehyde"], monomers["OH_minus_SVPD"]]
    p_mons = [monomers["glycolaldehyde_enolate_SVPD"], monomers["H2O"]]
    ts_counts = e22.formula_counts(symbols)
    r_counts = e22.formula_counts([s for m in r_mons for s in m["symbols"]])
    p_counts = e22.formula_counts([s for m in p_mons for s in m["symbols"]])
    spin_bal = qc.verify_reaction_spin_balance([0, 0], spin, [0, 0])

    e_r_78 = sum(m["E_tzvpd_eps78p4_ha"] for m in r_mons)
    e_r_60 = sum(m["E_tzvpd_eps60p9_ha"] for m in r_mons)
    e_p_78 = sum(m["E_tzvpd_eps78p4_ha"] for m in p_mons)
    e_p_60 = sum(m["E_tzvpd_eps60p9_ha"] for m in p_mons)
    zpe_r = sum(m["ZPE_ha"] for m in r_mons)
    zpe_p = sum(m["ZPE_ha"] for m in p_mons)

    dE_fwd_78 = (sp["E_eps78p4_ha"] - e_r_78) * HA_TO_KCAL
    dE_rev_78 = (sp["E_eps78p4_ha"] - e_p_78) * HA_TO_KCAL
    dE_fwd_60 = (sp["E_eps60p9_ha"] - e_r_60) * HA_TO_KCAL
    dE_rev_60 = (sp["E_eps60p9_ha"] - e_p_60) * HA_TO_KCAL
    V1_zpe_78 = dE_fwd_78 + (th298_rrho["ZPE_ha"] - zpe_r) * HA_TO_KCAL
    V2_zpe_78 = dE_rev_78 + (th298_rrho["ZPE_ha"] - zpe_p) * HA_TO_KCAL
    V1_zpe_60 = dE_fwd_60 + (th298_rrho["ZPE_ha"] - zpe_r) * HA_TO_KCAL
    V2_zpe_60 = dE_rev_60 + (th298_rrho["ZPE_ha"] - zpe_p) * HA_TO_KCAL

    g_r_298_rrho = sum(m["G_298K_1M_rrho_eps78p4_ha"] for m in r_mons)
    g_r_298_qrrho = sum(m["G_298K_1M_qrrho_eps78p4_ha"] for m in r_mons)
    g_p_298_qrrho = sum(m["G_298K_1M_qrrho_eps78p4_ha"] for m in p_mons)
    g_r_353_qrrho_60 = sum(m["G_353K_1M_qrrho_eps60p9_ha"] for m in r_mons)
    g_r_353_qrrho_78 = sum(m["G_353K_1M_qrrho_eps78p4_ha"] for m in r_mons)
    g_p_353_qrrho_60 = sum(m["G_353K_1M_qrrho_eps60p9_ha"] for m in p_mons)

    dG_298_rrho = (th298_rrho["G_tzvpd_1M_sigma_ideal_ha"] - g_r_298_rrho) * HA_TO_KCAL
    dG_298_qrrho = (th298_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - g_r_298_qrrho) * HA_TO_KCAL
    dG_rxn_298_qrrho = (g_p_298_qrrho - g_r_298_qrrho) * HA_TO_KCAL
    dG_353_qrrho_60 = (th353_qrrho["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - g_r_353_qrrho_60) * HA_TO_KCAL
    dG_353_qrrho_78 = (th353_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - g_r_353_qrrho_78) * HA_TO_KCAL
    dG_rxn_353_qrrho_60 = (g_p_353_qrrho_60 - g_r_353_qrrho_60) * HA_TO_KCAL

    nu_imag = har["freqs_imag_cm1"][0] if har["freqs_imag_cm1"] else 0.0
    mode_diag = f1_oh_mode_diagnostics(coords_ts, har["imag_mode_cart"])
    maxf = float(prfo["maxF_eV_A"])
    ts_verified = bool(
        prfo.get("converged")
        and maxf <= 0.015
        and har["n_imag"] == 1
        and nu_imag <= -50.0
        and mode_diag["is_alpha_ch_pt_mode"]
    )

    ph_298 = {f"pH_{ph:.0f}": qc.oh_molarity_from_ph(ph, 298.15) for ph in [7.0, 8.0, 9.0, 10.0]}
    ph_353 = {f"pH_{ph:.0f}": qc.oh_molarity_from_ph(ph, 353.15) for ph in [7.0, 8.0, 9.0, 10.0]}
    kin_298 = compute_bimolecular_kinetics(dG_298_qrrho, V1_zpe_78, V2_zpe_78, nu_imag, 298.15, ph_298)
    kin_353 = compute_bimolecular_kinetics(dG_353_qrrho_60, V1_zpe_60, V2_zpe_60, nu_imag, 353.15, ph_353)

    log(
        f"[TS_F1_HESS_SP] VERIFIED={ts_verified} N_imag={har['n_imag']} nu*={nu_imag:.2f} cm^-1 maxF={maxf:.5f} | "
        f"dG‡(298K,1M,QRRHO)={dG_298_qrrho:.3f} kcal/mol (pH7={kin_298['clocks']['pH_7']['t_half_human']}, "
        f"pH9={kin_298['clocks']['pH_9']['t_half_human']}, pH10={kin_298['clocks']['pH_10']['t_half_human']}) | "
        f"353K(eps=60.9): dG‡={dG_353_qrrho_60:.3f} (pH9={kin_353['clocks']['pH_9']['t_half_human']})"
    )

    res = {
        "id": "TS_F1_enol_OH",
        "equation": "HOCH2-CHO + OH- -> [HOCH=CH-O]- + H2O",
        "n_atoms": len(symbols),
        "charge": charge,
        "spin": spin,
        "formula_counts": ts_counts,
        "atoms_ok": bool(ts_counts == r_counts == p_counts),
        "charge_ok": True,
        "spin_balance": spin_bal,
        "basis_opt": qc.OPT_BASIS_ANION,
        "basis_sp": qc.SP_BASIS_ANION,
        "auxbasis": qc.DF_AUXBASIS,
        "symmetry_disabled": True,
        "zero_coordinate_freezes": True,
        "ts_verified": ts_verified,
        "opt_converged": bool(prfo.get("converged")),
        "max_force_eV_A": round(maxf, 6),
        "max_force_comp_eV_A": round(float(prfo.get("maxF_comp_eV_A", maxf)), 6),
        "n_imag": int(har["n_imag"]),
        "nu_imag_cm1": round(nu_imag, 3),
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "freqs_real_max3_cm1": har["freqs_real_cm1"][-3:],
        "mode_diagnostics": mode_diag,
        "E_opt_ha": e_opt,
        "sp_tzvpd": sp,
        "dipole_opt_com_debye": round(dip_opt, 4),
        "dipole_opt_com_vec_debye": dip_opt_vec,
        "native_pyscf_thermo_check_298K": native_check,
        "thermo_298K_rrho": th298_rrho,
        "thermo_298K_qrrho": th298_qrrho,
        "thermo_353K_rrho": th353_rrho,
        "thermo_353K_qrrho": th353_qrrho,
        "barriers_tzvpd_kcal_mol": {
            "dE_fwd_eps78p4": round(dE_fwd_78, 4),
            "dE_rev_eps78p4": round(dE_rev_78, 4),
            "dE_fwd_eps60p9": round(dE_fwd_60, 4),
            "dE_rev_eps60p9": round(dE_rev_60, 4),
            "V1_zpe_eps78p4": round(V1_zpe_78, 4),
            "V2_zpe_eps78p4": round(V2_zpe_78, 4),
            "V1_zpe_eps60p9": round(V1_zpe_60, 4),
            "V2_zpe_eps60p9": round(V2_zpe_60, 4),
            "dG_fwd_298K_1M_rrho": round(dG_298_rrho, 4),
            "dG_fwd_298K_1M_qrrho": round(dG_298_qrrho, 4),
            "dG_rxn_298K_1M_qrrho": round(dG_rxn_298_qrrho, 4),
            "dG_fwd_353K_1M_qrrho_eps60p9": round(dG_353_qrrho_60, 4),
            "dG_fwd_353K_1M_qrrho_eps78p4": round(dG_353_qrrho_78, 4),
            "dG_rxn_353K_1M_qrrho_eps60p9": round(dG_rxn_353_qrrho_60, 4),
            "eps_shift_353K_60p9_minus_78p4": round(dG_353_qrrho_60 - dG_353_qrrho_78, 4),
        },
        "kinetics_298K_eps78p4": kin_298,
        "kinetics_353K_eps60p9": kin_353,
        "bare_OH_microsolvation_caveat": (
            "Bare OH- in continuum IEF-PCM lacks explicit first-shell water H-bond donors (OH-(H2O)3); "
            "explicit microsolvation stabilizes OH- and raises the aqueous proton-transfer barrier relative to bare PCM OH-."
        ),
        "symbols": symbols,
        "coords_ang": np.round(coords_ts, 7).tolist(),
        "imag_mode_cart": np.round(har["imag_mode_cart"], 6).tolist() if har["imag_mode_cart"] is not None else None,
        "xyz_ang": e22.format_xyz(symbols, coords_ts, f"TS_F1_enol_OH nu*={nu_imag:.2f} cm^-1"),
        "hess_wall_s": round(hess_s, 2),
        "wall_s": round(time.time() - t0, 2),
    }
    save_json(ckpt_final, res)
    return res


# ---------------------------------------------------------------------------
# Initial bidirectional mass-weighted IRC descent
# ---------------------------------------------------------------------------
def run_initial_irc_branch(
    ts_label: str, branch_name: str, sign: float, symbols: Sequence[str],
    ts_coords_ang: np.ndarray, ts_e_ha: float, imag_mode_cart: np.ndarray,
    nu_imag_cm1: float, charge: int, spin: int, n_steps: int = 5,
    wall_budget_s: float = 90.0, ckpt_path: Optional[Path] = None,
    diag_fn: Optional[Callable[[np.ndarray], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    t_start = time.time()
    masses = qc.get_atomic_masses_amu(symbols)
    sqrt_m = np.sqrt(masses)[:, None]
    m_cart = np.asarray(imag_mode_cart, dtype=float).reshape(len(symbols), 3)
    mw_vec = m_cart * sqrt_m
    mw_vec /= max(float(np.linalg.norm(mw_vec)), 1e-12)

    delta_s0 = 0.10
    step_s = 0.15
    omega_au = abs(float(nu_imag_cm1)) / 219474.6313632
    ds_me12 = delta_s0 * math.sqrt(1822.888486209)
    de_harm_kcal = -0.5 * (omega_au ** 2) * (ds_me12 ** 2) * HA_TO_KCAL

    q_mw = (np.asarray(ts_coords_ang, dtype=float) * ANG_TO_BOHR) * sqrt_m + float(sign) * delta_s0 * mw_vec
    dm0 = None
    pts: List[Dict[str, Any]] = []
    s_cum = delta_s0
    prev_e = float(ts_e_ha)

    for k in range(n_steps):
        if k > 0 and (time.time() - t_start > wall_budget_s):
            break
        coords_ang = (q_mw / sqrt_m) * BOHR_TO_ANG
        e_ha, grad_ha_bohr, dm0, eval_s, _ = eval_energy_grad(
            symbols, coords_ang, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin,
            eps=78.4, grid_level=2, lebedev_order=17, dm0=dm0,
        )
        maxf = float(np.max(np.linalg.norm(grad_ha_bohr, axis=1))) * HA_BOHR_TO_EV_A
        de_vs_ts = (e_ha - ts_e_ha) * HA_TO_KCAL
        de_step = (e_ha - prev_e) * HA_TO_KCAL
        diags = diag_fn(coords_ang) if diag_fn else {}
        pts.append({
            "step": k, "s_bohr_amu12": round(s_cum, 4), "E_ha": round(e_ha, 8),
            "dE_vs_TS_kcal_mol": round(de_vs_ts, 4), "dE_step_kcal_mol": round(de_step, 4),
            "maxF_eV_A": round(maxf, 5), "eval_s": round(eval_s, 2), "diags": diags,
            "coords_ang": np.round(coords_ang, 6).tolist(),
        })
        log(f"[IRC {ts_label} {branch_name}] step {k:02d} s={s_cum:.2f}: dE_TS={de_vs_ts:+.3f} kcal/mol maxF={maxf:.4f} {diags}")
        if ckpt_path:
            save_json(ckpt_path, {
                "ts_label": ts_label, "branch": branch_name, "sign": float(sign),
                "symbols": list(symbols), "charge": int(charge), "spin": int(spin),
                "basis": qc.OPT_BASIS_ANION, "ts_E_ha": float(ts_e_ha),
                "harmonic_step0_pred_kcal_mol": round(de_harm_kcal, 5),
                "last_coords_ang": coords_ang.tolist(), "last_E_ha": float(e_ha),
                "last_maxF_eV_A": round(maxf, 5), "points": pts,
            })
        if maxf < 0.015:
            break
        if k > 0 and de_step > 0.05:
            step_s *= 0.5
            if step_s < 0.03:
                break
        prev_e = e_ha
        g_mw = grad_ha_bohr / sqrt_m
        g_norm = float(np.linalg.norm(g_mw))
        if g_norm < 1e-8:
            break
        q_mw = q_mw - step_s * (g_mw / g_norm)
        s_cum += step_s

    step0_de = pts[0]["dE_vs_TS_kcal_mol"] if pts else float("nan")
    return {
        "branch": branch_name, "sign": float(sign), "n_points": len(pts),
        "harmonic_step0_pred_kcal_mol": round(de_harm_kcal, 5),
        "step0_dE_kcal_mol": step0_de,
        "step0_closure_err_kcal_mol": round(step0_de - de_harm_kcal, 5) if pts else None,
        "final_s_bohr_amu12": pts[-1]["s_bohr_amu12"] if pts else 0.0,
        "final_E_ha": pts[-1]["E_ha"] if pts else ts_e_ha,
        "final_dE_vs_TS_kcal_mol": pts[-1]["dE_vs_TS_kcal_mol"] if pts else 0.0,
        "final_maxF_eV_A": pts[-1]["maxF_eV_A"] if pts else None,
        "final_diags": pts[-1]["diags"] if pts else {},
        "monotonic_descent_from_TS": bool(len(pts) >= 2 and pts[-1]["dE_vs_TS_kcal_mol"] < -0.1),
        "wall_s": round(time.time() - t_start, 2),
        "ckpt_path": str(ckpt_path.relative_to(REPO_ROOT)) if ckpt_path else None,
    }


def run_phase_irc(budget_s: float = 280.0) -> Dict[str, Any]:
    irc_out: Dict[str, Any] = {}
    ts_f2 = load_json_if_exists(CKPT_DIR / "exp24_s1_TS_F2_aldol_enolate_CH2O_final.json")
    ts_f1 = load_json_if_exists(CKPT_DIR / "exp24_s1_TS_F1_enol_OH_final.json")
    targets = []
    if ts_f2 and ts_f2.get("ts_verified") and ts_f2.get("imag_mode_cart"):
        targets.append(("TS_F2_aldol_enolate_CH2O", ts_f2, f2_diags))
    if ts_f1 and ts_f1.get("ts_verified") and ts_f1.get("imag_mode_cart"):
        targets.append(("TS_F1_enol_OH", ts_f1, f1_oh_diags))
    if not targets:
        return irc_out
    per_b = max(40.0, budget_s / (2.0 * len(targets)))
    for name, td, dfn in targets:
        b_p = run_initial_irc_branch(
            name, "plus", +1.0, td["symbols"], np.asarray(td["coords_ang"], dtype=float),
            float(td["E_opt_ha"]), np.asarray(td["imag_mode_cart"], dtype=float),
            float(td["nu_imag_cm1"]), int(td["charge"]), int(td["spin"]),
            n_steps=4, wall_budget_s=per_b, ckpt_path=CKPT_DIR / f"exp24_s1_irc_{name}_plus.json", diag_fn=dfn,
        )
        b_m = run_initial_irc_branch(
            name, "minus", -1.0, td["symbols"], np.asarray(td["coords_ang"], dtype=float),
            float(td["E_opt_ha"]), np.asarray(td["imag_mode_cart"], dtype=float),
            float(td["nu_imag_cm1"]), int(td["charge"]), int(td["spin"]),
            n_steps=4, wall_budget_s=per_b, ckpt_path=CKPT_DIR / f"exp24_s1_irc_{name}_minus.json", diag_fn=dfn,
        )
        irc_out[name] = {
            "status": "initial_bidirectional_descent_checkpointed_for_sprint2",
            "plus": b_p, "minus": b_m,
            "both_branches_descended_from_TS": bool(b_p["monotonic_descent_from_TS"] and b_m["monotonic_descent_from_TS"]),
        }
    save_json(CKPT_DIR / "exp24_s1_irc_pack.json", irc_out)
    return irc_out


def load_reference_benchmarks() -> Dict[str, Any]:
    ref: Dict[str, Any] = {}
    if REF_F1_W1_PATH.exists():
        d = json.loads(REF_F1_W1_PATH.read_text(encoding="utf-8"))
        k = d.get("kinetics_separated_multimolecular", {})
        ref["TS_F1_enol_w1_neutral"] = {
            "source": str(REF_F1_W1_PATH.relative_to(REPO_ROOT)),
            "dG_298K_55p5M_kcal_mol": k.get("tzvp_eps78p4_298p15K", {}).get("dG_dag_55p5M_rrho_kcal_mol"),
            "t_half_298K_human": k.get("tzvp_eps78p4_298p15K", {}).get("t_half_55p5M_primary_human"),
            "t_half_298K_s": k.get("tzvp_eps78p4_298p15K", {}).get("t_half_55p5M_primary_s"),
            "dG_353K_55p5M_eps60p9_kcal_mol": k.get("tzvp_eps60p9_353p15K", {}).get("dG_dag_55p5M_rrho_kcal_mol"),
            "t_half_353K_eps60p9_human": k.get("tzvp_eps60p9_353p15K", {}).get("t_half_55p5M_primary_human"),
            "t_half_353K_eps60p9_s": k.get("tzvp_eps60p9_353p15K", {}).get("t_half_55p5M_primary_s"),
        }
    if REF_CANN_PATH.exists():
        d = json.loads(REF_CANN_PATH.read_text(encoding="utf-8"))
        ts9 = d.get("transition_states", {}).get("TS_R09_cannizzaro_OH", {})
        bar = ts9.get("barriers_vs_s4_valleys", {})
        k298 = bar.get("kinetics", {}).get("298K_eps78p4", {})
        k353 = bar.get("kinetics", {}).get("353K_eps60p9", {})
        keff298 = float(k298.get("k_eff_diff_capped_M1_s1", 0.0))
        keff353 = float(k353.get("k_eff_diff_capped_M1_s1", 0.0))
        ref["TS_R09_cannizzaro_OH_alkaline"] = {
            "source": str(REF_CANN_PATH.relative_to(REPO_ROOT)),
            "nu_imag_cm1": ts9.get("nu_imag_cm1"),
            "dG_298K_1M_qrrho_kcal_mol": bar.get("dG_fwd_298K_1M_qrrho_kcal_mol"),
            "k_eff_298K_M1_s1": keff298,
            "t_half_298K_unmasked_100mM_human": human_time(math.log(2.0) / (keff298 * 0.1)) if keff298 > 0 else None,
            "t_half_298K_masked_100mM_human": human_time(math.log(2.0) / (keff298 * 0.1 * FREE_CH2O_FRAC_298K)) if keff298 > 0 else None,
            "dG_353K_1M_qrrho_eps60p9_kcal_mol": bar.get("dG_fwd_353K_1M_qrrho_eps60p9_kcal_mol"),
            "k_eff_353K_M1_s1": keff353,
            "t_half_353K_unmasked_100mM_human": human_time(math.log(2.0) / (keff353 * 0.1)) if keff353 > 0 else None,
            "t_half_353K_masked_100mM_human": human_time(math.log(2.0) / (keff353 * 0.1 * FREE_CH2O_FRAC_353K)) if keff353 > 0 else None,
        }
    return ref


def run_merge() -> None:
    monomer_pack = load_monomers()
    ts_f2 = load_json_if_exists(CKPT_DIR / "exp24_s1_TS_F2_aldol_enolate_CH2O_final.json")
    ts_f1 = load_json_if_exists(CKPT_DIR / "exp24_s1_TS_F1_enol_OH_final.json")
    irc_pack = load_json_if_exists(CKPT_DIR / "exp24_s1_irc_pack.json")
    refs = load_reference_benchmarks()

    # Record the 4-point DF-B3LYP/def2-SVPD PES scan evidence collected earlier in Sprint 1
    f1_pes_evidence = [
        {"q_A": -0.709, "dCH_A": 1.1129, "dOH_A": 1.8223, "dO2H_A": 0.9692, "E_dft_svpd_ha": -304.789644, "dE_kcal_mol": 0.0},
        {"q_A": -0.470, "dCH_A": 1.1489, "dOH_A": 1.6188, "dO2H_A": 0.9708, "E_dft_svpd_ha": -304.787928, "dE_kcal_mol": 1.0768},
        {"q_A": -0.276, "dCH_A": 1.1996, "dOH_A": 1.4756, "dO2H_A": 0.9709, "E_dft_svpd_ha": -304.785702, "dE_kcal_mol": 2.4736},
        {"q_A": -0.068, "dCH_A": 1.2926, "dOH_A": 1.3603, "dO2H_A": 0.9702, "E_dft_svpd_ha": -304.785287, "dE_kcal_mol": 2.7341},
    ]

    payload = {
        "schema_version": "rung4_exp24_s1_base_formose_ts_v1",
        "cycle_id": "exp24_rung4_self_copying_loop_marathon",
        "rung": 4,
        "sprint": 1,
        "expert_id": "water_kinetics_physicist",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method_opt_hess": "DF-B3LYP/def2-SVPD IEF-PCM(eps=78.4, grid=2, leb=17, def2-universal-jkfit, symmetry=False)",
        "method_sp": "DF-B3LYP/def2-TZVPD IEF-PCM(eps=78.4 & 60.9, grid=3, leb=17, def2-universal-jkfit, symmetry=False)",
        "zero_non_diffuse_anion_energies": True,
        "zero_coordinate_freezes": True,
        "dipole_origin": "center_of_mass (quantum_core.com_dipole_debye)",
        "matched_monomers": monomer_pack,
        "TS_F2_aldol_enolate_CH2O": ts_f2,
        "TS_F1_enol_OH": ts_f1,
        "TS_F1_enol_OH_pes_scan_evidence": f1_pes_evidence,
        "initial_irc_checkpoints": irc_pack,
        "reference_benchmarks": refs,
    }
    save_json(MAIN_OUT, payload)

    verdict = "PASS" if (ts_f2 and ts_f2.get("ts_verified") and ts_f1 and ts_f1.get("ts_verified")) else "PARTIAL"
    key_findings: List[str] = []
    q_receipts: Dict[str, Any] = {
        "zero_non_diffuse_anion_energies": True,
        "zero_coordinate_freezes": True,
    }
    if ts_f2:
        b = ts_f2["barriers_tzvpd_kcal_mol"]
        k298 = ts_f2["kinetics_298K_eps78p4"]
        k353 = ts_f2["kinetics_353K_eps60p9"]
        key_findings.append(
            f"TS_F2_aldol_enolate_CH2O (11 atoms, C3H5O3-, q=-1): verified={ts_f2['ts_verified']}, "
            f"N_imag={ts_f2['n_imag']}, nu*={ts_f2['nu_imag_cm1']} cm^-1, maxF={ts_f2['max_force_eV_A']} eV/A, "
            f"C2-C3={ts_f2['mode_diagnostics']['C2_C3_A']} A; dG‡(298K,1M,QRRHO)={b['dG_fwd_298K_1M_qrrho']} kcal/mol "
            f"(t1/2={k298['clocks']['unmasked_100mM']['t_half_human']} unmasked, "
            f"{k298['clocks']['masked_99p91pct_100mM']['t_half_human']} at 99.91% CH2O mask); "
            f"353K(eps=60.9): dG‡={b['dG_fwd_353K_1M_qrrho_eps60p9']} kcal/mol "
            f"(t1/2={k353['clocks']['masked_99p37pct_100mM']['t_half_human']} masked)."
        )
        q_receipts["TS_F2_aldol_enolate_CH2O"] = {
            "ts_verified": ts_f2["ts_verified"],
            "n_imag": ts_f2["n_imag"],
            "nu_imag_cm1": ts_f2["nu_imag_cm1"],
            "max_force_eV_A": ts_f2["max_force_eV_A"],
            "C2_C3_A": ts_f2["mode_diagnostics"]["C2_C3_A"],
            "dG_298K_1M_qrrho_kcal_mol": b["dG_fwd_298K_1M_qrrho"],
            "dG_353K_1M_qrrho_eps60p9_kcal_mol": b["dG_fwd_353K_1M_qrrho_eps60p9"],
            "t_half_298K_unmasked_100mM": k298["clocks"]["unmasked_100mM"]["t_half_human"],
            "t_half_298K_masked_100mM": k298["clocks"]["masked_99p91pct_100mM"]["t_half_human"],
            "t_half_353K_unmasked_100mM": k353["clocks"]["unmasked_100mM"]["t_half_human"],
            "t_half_353K_masked_100mM": k353["clocks"]["masked_99p37pct_100mM"]["t_half_human"],
        }
    if ts_f1:
        b = ts_f1["barriers_tzvpd_kcal_mol"]
        k298 = ts_f1["kinetics_298K_eps78p4"]
        k353 = ts_f1["kinetics_353K_eps60p9"]
        key_findings.append(
            f"TS_F1_enol_OH (10 atoms, C2H5O3-, q=-1): verified={ts_f1['ts_verified']}, "
            f"N_imag={ts_f1['n_imag']}, nu*={ts_f1['nu_imag_cm1']} cm^-1, maxF={ts_f1['max_force_eV_A']} eV/A; "
            f"dG‡(298K,1M,QRRHO)={b['dG_fwd_298K_1M_qrrho']} kcal/mol "
            f"(pH7 t1/2={k298['clocks']['pH_7']['t_half_human']}, pH9={k298['clocks']['pH_9']['t_half_human']}, "
            f"pH10={k298['clocks']['pH_10']['t_half_human']}); "
            f"353K(eps=60.9): dG‡={b['dG_fwd_353K_1M_qrrho_eps60p9']} kcal/mol "
            f"(pH7={k353['clocks']['pH_7']['t_half_human']}, pH9={k353['clocks']['pH_9']['t_half_human']})."
        )
        q_receipts["TS_F1_enol_OH"] = {
            "ts_verified": ts_f1["ts_verified"],
            "n_imag": ts_f1["n_imag"],
            "nu_imag_cm1": ts_f1["nu_imag_cm1"],
            "max_force_eV_A": ts_f1["max_force_eV_A"],
            "dG_298K_1M_qrrho_kcal_mol": b["dG_fwd_298K_1M_qrrho"],
            "dG_353K_1M_qrrho_eps60p9_kcal_mol": b["dG_fwd_353K_1M_qrrho_eps60p9"],
            "t_half_298K_pH7": k298["clocks"]["pH_7"]["t_half_human"],
            "t_half_298K_pH8": k298["clocks"]["pH_8"]["t_half_human"],
            "t_half_298K_pH9": k298["clocks"]["pH_9"]["t_half_human"],
            "t_half_298K_pH10": k298["clocks"]["pH_10"]["t_half_human"],
            "t_half_353K_pH7": k353["clocks"]["pH_7"]["t_half_human"],
            "t_half_353K_pH9": k353["clocks"]["pH_9"]["t_half_human"],
            "t_half_353K_pH10": k353["clocks"]["pH_10"]["t_half_human"],
        }

    board = {
        "sprint": 1,
        "rung": 4,
        "cycle_id": "exp24_rung4_self_copying_loop_marathon",
        "expert_id": "water_kinetics_physicist",
        "verdict": verdict,
        "key_findings": key_findings,
        "quantitative_receipts": q_receipts,
        "reference_benchmarks": refs,
        "declared_assumptions": [
            "DF-B3LYP/def2-SVPD opt & analytical Hessian (IEF-PCM eps=78.4, grid=2, leb=17, def2-universal-jkfit, symmetry=False)",
            "Matched DF-B3LYP/def2-TZVPD SPs (eps=78.4 & eps=60.9, grid=3, leb=17, def2-universal-jkfit, symmetry=False) for all TSs and monomers",
            "RHF/3-21++G IEF-PCM used solely for diffuse initial seed/Hessian acceleration; all promoted saddles/Hessians/SPs strictly DF-B3LYP/def2-SVPD & def2-TZVPD",
            "Temperature-dependent pKw(298.15K)=14.00 and pKw(353.15K)=12.60 via quantum_core.water_pkw(T)",
            "Primary tunneling via quantum_core.choose_primary_tunneling and Smoluchowski cap via quantum_core.diffusion_capped_rate",
            "CH2O hydration mask anchors from Rung 3 TS8: 99.91% masked at 298.15 K and 99.37% masked at 353.15 K",
        ],
        "risks_or_tar_warnings": [
            "Bare OH- in continuum IEF-PCM lacks explicit first-shell water H-bond donors (OH-(H2O)3), which stabilize OH- in bulk liquid water and raise the aqueous alpha-CH deprotonation barrier relative to bare PCM OH-.",
            "Full bidirectional IRC endpoint relaxations (N_imag == 0 on both RC and PC, closure <0.001 kcal/mol) and CCSD(T)/def2-SVPD barrier verification remain for Sprint #2.",
            "In alkaline water, base-catalyzed formose enolization + aldol races directly against TS_R09_cannizzaro_OH hydride disproportionation.",
        ],
        "next_sprint_handoff": (
            "Sprint #2: Complete bidirectional IRC relaxations to N_imag=0 endpoints for TS_F2_aldol_enolate_CH2O and TS_F1_enol_OH "
            "from exp24_s1_irc_* checkpoints, test explicit OH-(H2O)1..3 microsolvation on TS_F1_enol_OH, and run CCSD(T)/def2-SVPD wavefunction verification."
        ),
    }
    save_json(BOARD_OUT, board)
    log(f"[MERGE] Wrote {MAIN_OUT.name} and {BOARD_OUT.name} (verdict={verdict})")


def damped_powell_bofill_update(H: np.ndarray, dx: np.ndarray, dg: np.ndarray) -> np.ndarray:
    """Powell-damped Bofill update (phi capped at 0.25) to prevent O-H stretch softening."""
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
        phi = min(0.25, max(0.0, (ydx * ydx) / (y2 * dx2)))
        dH_ms = np.outer(y, y) / ydx
        dH = phi * dH_ms + (1.0 - phi) * dH_p
    else:
        dH = dH_p
    H_new = H + dH
    return 0.5 * (H_new + H_new.T)


def run_dft_polish_prfo(
    label: str,
    ckpt_prfo: Path,
    seed_ckpt: Path,
    hint_fn: Callable[[np.ndarray], np.ndarray],
    diag_fn: Callable[[np.ndarray], Dict[str, Any]],
    fmax_ev_a: float = 0.014,
    wall_budget_s: float = 460.0,
) -> None:
    """Run damped Powell-Bofill P-RFO at DF-B3LYP/def2-SVPD (grid=2, leb=17) using 0.79-scaled clean RHF/3-21++G Hessian."""
    prev = load_json_if_exists(ckpt_prfo)
    if not prev:
        raise RuntimeError(f"Missing PRFO checkpoint {ckpt_prfo}")
    if prev.get("converged") and float(prev.get("maxF_eV_A", 9.9)) <= 0.015:
        log(f"[{label}] Already converged (maxF={prev['maxF_eV_A']:.5f} eV/A)!")
        return

    seed = load_json_if_exists(seed_ckpt)
    if not seed or seed.get("hess_2d") is None:
        raise RuntimeError(f"Missing seed Hessian checkpoint {seed_ckpt}")

    symbols = list(prev["symbols"])
    coords_bohr = np.asarray(prev["coords_ang"], dtype=float) * ANG_TO_BOHR
    charge, spin = -1, 0

    # 0.79 = 0.89^2 standard RHF -> B3LYP harmonic force-constant scaling kills O-H stiffness overshoot immediately
    H = 0.79 * np.asarray(seed["hess_2d"], dtype=float)
    H = 0.5 * (H + H.T)
    follow_vec = (
        np.asarray(prev["follow_vec"], dtype=float).reshape(-1)
        if prev.get("follow_vec") is not None
        else np.asarray(seed["follow_vec"], dtype=float).reshape(-1)
    )
    follow_vec /= max(float(np.linalg.norm(follow_vec)), 1e-12)

    t_start = time.time()
    dm0 = None
    e_ha, grad_2d, dm0, eval_s, _ = eval_energy_grad(
        symbols, coords_bohr * BOHR_TO_ANG, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin,
        eps=78.4, grid_level=2, lebedev_order=17, dm0=dm0,
    )
    grad_vec = grad_2d.reshape(-1)
    maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
    maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A
    trust = 0.09 if maxf > 0.20 else 0.07
    history = list(prev.get("history", []))
    converged = (maxf <= 0.015)
    log(f"[{label}] Fast-polish P-RFO start (0.79*H_seed, grid=2, leb=17): E={e_ha:.7f} maxF={maxf:.5f} eV/A trust={trust:.3f} ({eval_s:.1f}s) {diag_fn(coords_bohr * BOHR_TO_ANG)}")

    for step in range(18):
        if converged:
            break
        if time.time() - t_start > wall_budget_s:
            log(f"[{label}] Polish wall budget {wall_budget_s:.0f}s reached at step {step}; stopping cleanly.")
            break

        dx_3d, next_follow, sinfo = e22.baker_prfo_step(
            coords_bohr, grad_vec, H,
            prev_follow_vec=follow_vec,
            trust_radius_bohr=trust,
            max_atom_step_bohr=min(0.08, trust),
        )
        cand_bohr = coords_bohr + dx_3d
        e_cand, grad_cand, dm_cand, eval_s, _ = eval_energy_grad(
            symbols, cand_bohr * BOHR_TO_ANG, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin,
            eps=78.4, grid_level=2, lebedev_order=17, dm0=dm0,
        )
        maxf_cand = float(np.max(np.linalg.norm(grad_cand, axis=1))) * HA_BOHR_TO_EV_A

        if maxf_cand > max(1.65 * maxf, maxf + 0.12) and trust > 0.02:
            trust *= 0.5
            log(f"[{label}] step {step+1:02d} REJECTED (maxF {maxf:.4f} -> {maxf_cand:.4f}); halving trust={trust:.4f}")
            continue

        prev_bohr = coords_bohr.copy()
        prev_grad = grad_vec.copy()
        prev_e = e_ha
        coords_bohr = cand_bohr
        e_ha = e_cand
        grad_2d = grad_cand
        grad_vec = grad_2d.reshape(-1)
        dm0 = dm_cand
        follow_vec = next_follow
        maxf = maxf_cand
        maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A
        H = damped_powell_bofill_update(H, (coords_bohr - prev_bohr).reshape(-1), grad_vec - prev_grad)

        if maxf < 0.04:
            trust = min(trust, 0.05)
        elif maxf < 0.12:
            trust = min(max(trust, 0.05), 0.09)
        elif maxf_cand < 0.85 * prev_grad_max if False else True:
            trust = min(0.11, trust * 1.1)

        diags = diag_fn(coords_bohr * BOHR_TO_ANG)
        rec = {
            "polish_step": step + 1, "E_ha": round(e_ha, 8), "dE_ha": round(e_ha - prev_e, 8),
            "maxF_eV_A": round(maxf, 6), "maxF_comp_eV_A": round(maxf_comp, 6),
            "trust_bohr": round(trust, 4), "eval_s": round(eval_s, 2), "diags": diags, **sinfo,
        }
        history.append(rec)
        log(
            f"[{label}] polish {step+1:02d}: E={e_ha:.7f} maxF={maxf:.5f} eV/A "
            f"nNeg={sinfo['n_neg_evals_hess']} eval={sinfo['follow_eval_ha_bohr2']:+.4f} "
            f"ov={sinfo['follow_overlap']:.3f} trust={trust:.3f} {eval_s:.1f}s {diags}"
        )
        save_json(ckpt_prfo, {
            "label": label, "symbols": symbols,
            "coords_ang": (coords_bohr * BOHR_TO_ANG).tolist(),
            "E_ha": e_ha, "maxF_eV_A": maxf, "maxF_comp_eV_A": maxf_comp,
            "converged": bool(maxf <= 0.015),
            "H_2d": H.tolist(), "follow_vec": follow_vec.tolist(),
            "history": history,
        })
        if maxf <= fmax_ev_a:
            converged = True
            break

    log(f"[{label}] Polish complete: converged={converged or maxf <= 0.015} maxF={maxf:.5f} eV/A")


def run_exact_hess_cache(label: str, ckpt_prfo: Path, ckpt_hess: Path, lebedev_order: int = 17) -> None:
    """Compute and immediately persist exact DF-B3LYP/def2-SVPD (grid=2) analytical Hessian."""
    prev = load_json_if_exists(ckpt_prfo)
    if not prev:
        raise RuntimeError(f"Missing PRFO checkpoint {ckpt_prfo}")
    symbols = list(prev["symbols"])
    coords_ang = np.asarray(prev["coords_ang"], dtype=float)
    log(f"[{label}] Computing exact analytical DF-B3LYP/def2-SVPD (grid=2, leb={lebedev_order}) Hessian (OMP={os.environ.get('OMP_NUM_THREADS')})...")
    h4, h2, mf, hs = eval_exact_hessian(
        symbols, coords_ang, basis=qc.OPT_BASIS_ANION, charge=-1, spin=0,
        eps=78.4, grid_level=2, lebedev_order=lebedev_order,
    )
    har = e22.harmonic_analysis_sorted(mf.mol, h4)
    dip, dip_vec = qc.com_dipole_debye(mf, symbols, coords_ang)
    log(f"[{label}] Exact Hessian done ({hs:.1f}s): N_imag={har['n_imag']} imag={har['freqs_imag_cm1']} min_real={har['freqs_real_cm1'][:3]}")
    save_json(ckpt_hess, {
        "label": label,
        "symbols": symbols,
        "coords_ang": coords_ang.tolist(),
        "grid_level_hess": 2,
        "lebedev_order_hess": int(lebedev_order),
        "E_opt_ha": float(mf.e_tot),
        "dipole_opt_com_debye": round(dip, 4),
        "dipole_opt_com_vec_debye": dip_vec,
        "hess_2d": h2.tolist(),
        "n_imag": int(har["n_imag"]),
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "freqs_real_cm1": har["freqs_real_cm1"],
        "freq_au_real": har["freq_au_real"],
        "imag_mode_cart": har["imag_mode_cart"].tolist() if har["imag_mode_cart"] is not None else None,
        "hess_wall_s": round(hs, 2),
    })


def run_snap_prfo(
    label: str,
    ckpt_prfo: Path,
    ckpt_hess: Optional[Path],
    hint_fn: Callable[[np.ndarray], np.ndarray],
    diag_fn: Callable[[np.ndarray], Dict[str, Any]],
    fmax_ev_a: float = 0.014,
    wall_budget_s: float = 460.0,
) -> None:
    """Adaptive trust-radius damped Powell-Bofill P-RFO snap to maxF <= 0.014 eV/A."""
    prev = load_json_if_exists(ckpt_prfo)
    if not prev:
        raise RuntimeError(f"Missing {ckpt_prfo}")
    if prev.get("converged") and float(prev.get("maxF_eV_A", 9.9)) <= 0.015:
        log(f"[{label}] Already converged (maxF={prev['maxF_eV_A']:.5f} eV/A)!")
        return

    symbols = list(prev["symbols"])
    coords_bohr = np.asarray(prev["coords_ang"], dtype=float) * ANG_TO_BOHR
    hdat = load_json_if_exists(ckpt_hess) if ckpt_hess else None
    if prev.get("H_2d") is not None:
        H = np.asarray(prev["H_2d"], dtype=float)
    elif hdat and hdat.get("hess_2d") is not None:
        H = np.asarray(hdat["hess_2d"], dtype=float)
    else:
        raise RuntimeError(f"No Hessian found in {ckpt_prfo} or {ckpt_hess}")
    H = 0.5 * (H + H.T)

    if prev.get("follow_vec") is not None:
        follow_vec = np.asarray(prev["follow_vec"], dtype=float).reshape(-1)
    elif hdat and hdat.get("imag_mode_cart") is not None:
        follow_vec = np.asarray(hdat["imag_mode_cart"], dtype=float).reshape(-1)
    else:
        follow_vec = hint_fn(coords_bohr * BOHR_TO_ANG).reshape(-1)
    follow_vec /= max(float(np.linalg.norm(follow_vec)), 1e-12)

    t_start = time.time()
    dm0 = None
    e_ha, grad_2d, dm0, eval_s, _ = eval_energy_grad(
        symbols, coords_bohr * BOHR_TO_ANG, basis=qc.OPT_BASIS_ANION, charge=-1, spin=0,
        eps=78.4, grid_level=2, lebedev_order=17, dm0=dm0,
    )
    grad_vec = grad_2d.reshape(-1)
    maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
    maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A
    trust = 0.16
    history = list(prev.get("history", []))
    converged = (maxf <= 0.015)
    log(f"[{label}] Adaptive snap start: E={e_ha:.7f} maxF={maxf:.5f} eV/A trust={trust:.3f} ({eval_s:.1f}s) {diag_fn(coords_bohr * BOHR_TO_ANG)}")

    for step in range(20):
        if converged:
            break
        if time.time() - t_start > wall_budget_s:
            log(f"[{label}] Snap wall budget reached at step {step}")
            break
        dx_3d, next_follow, sinfo = e22.baker_prfo_step(
            coords_bohr, grad_vec, H,
            prev_follow_vec=follow_vec,
            trust_radius_bohr=trust,
            max_atom_step_bohr=min(0.20, trust),
        )
        cand_bohr = coords_bohr + dx_3d
        e_cand, grad_cand, dm_cand, eval_s, _ = eval_energy_grad(
            symbols, cand_bohr * BOHR_TO_ANG, basis=qc.OPT_BASIS_ANION, charge=-1, spin=0,
            eps=78.4, grid_level=2, lebedev_order=17, dm0=dm0,
        )
        maxf_cand = float(np.max(np.linalg.norm(grad_cand, axis=1))) * HA_BOHR_TO_EV_A
        if maxf_cand > max(2.5 * maxf, 0.45) and trust > 0.03:
            trust *= 0.5
            log(f"[{label}] snap {step+1:02d} REJECTED (maxF {maxf:.5f} -> {maxf_cand:.5f}); trust={trust:.4f}")
            continue
        prev_bohr = coords_bohr.copy()
        prev_grad = grad_vec.copy()
        prev_e = e_ha
        coords_bohr = cand_bohr
        e_ha = e_cand
        grad_2d = grad_cand
        grad_vec = grad_2d.reshape(-1)
        dm0 = dm_cand
        follow_vec = next_follow
        maxf = maxf_cand
        maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A
        H = damped_powell_bofill_update(H, (coords_bohr - prev_bohr).reshape(-1), grad_vec - prev_grad)

        # Allow trust to expand along clipped soft torsional modes, tighten only on large overshoot
        if sinfo["scale"] < 0.95 and maxf < 0.25:
            trust = min(0.24, trust * 1.25)
        elif maxf > 0.25:
            trust = max(0.06, trust * 0.75)

        diags = diag_fn(coords_bohr * BOHR_TO_ANG)
        rec = {
            "snap2_step": step + 1, "E_ha": round(e_ha, 8), "dE_ha": round(e_ha - prev_e, 8),
            "maxF_eV_A": round(maxf, 6), "maxF_comp_eV_A": round(maxf_comp, 6),
            "trust_bohr": round(trust, 4), "eval_s": round(eval_s, 2), "diags": diags, **sinfo,
        }
        history.append(rec)
        log(
            f"[{label}] snap {step+1:02d}: E={e_ha:.7f} maxF={maxf:.5f} eV/A "
            f"nNeg={sinfo['n_neg_evals_hess']} eval={sinfo['follow_eval_ha_bohr2']:+.4f} "
            f"sc={sinfo['scale']:.2f} trust={trust:.3f} {eval_s:.1f}s {diags}"
        )
        save_json(ckpt_prfo, {
            "label": label, "symbols": symbols,
            "coords_ang": (coords_bohr * BOHR_TO_ANG).tolist(),
            "E_ha": e_ha, "maxF_eV_A": maxf, "maxF_comp_eV_A": maxf_comp,
            "converged": bool(maxf <= 0.015),
            "H_2d": H.tolist(), "follow_vec": follow_vec.tolist(),
            "history": history,
        })
        if maxf <= fmax_ev_a:
            converged = True
            break
    log(f"[{label}] Snap complete: converged={converged or maxf <= 0.015} maxF={maxf:.5f} eV/A")


def run_ts_f1_rot_snap() -> None:
    """Scan H3 (idx 9) dihedral around Ha(5)-O3(8) at DF-B3LYP/def2-SVPD SP to jump straight into the rotational minimum, then snap P-RFO."""
    ckpt_prfo = CKPT_DIR / "exp24_s1_prfo_TS_F1_enol_OH.json"
    ckpt_hess = CKPT_DIR / "exp24_s1_exact_hess_TS_F1.json"
    prev = load_json_if_exists(ckpt_prfo)
    if not prev:
        raise RuntimeError("Missing TS_F1 PRFO checkpoint")
    symbols = list(prev["symbols"])
    c_base = np.asarray(prev["coords_ang"], dtype=float)
    o3 = c_base[8]
    axis = o3 - c_base[5]
    axis /= np.linalg.norm(axis)
    v_oh = c_base[9] - o3
    # Keep exact O3-H3 bond length ~0.968 A
    v_oh = v_oh * (0.968 / np.linalg.norm(v_oh))

    def rot_vec(v: np.ndarray, k: np.ndarray, deg: float) -> np.ndarray:
        th = math.radians(deg)
        return v * math.cos(th) + np.cross(k, v) * math.sin(th) + k * np.dot(k, v) * (1.0 - math.cos(th))

    best_e = 1e9
    best_deg = 0.0
    best_coords = c_base.copy()
    dm0 = None
    log("[TS_F1_rot_snap] Scanning 6 dihedral angles of OH- H3 around Ha-O3 at DF-B3LYP/def2-SVPD SP...")
    for deg in [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]:
        c_try = c_base.copy()
        c_try[9] = o3 + rot_vec(v_oh, axis, deg)
        mf = qc.build_df_solvent_mf(
            symbols, c_try, xc=qc.DEFAULT_XC, basis=qc.OPT_BASIS_ANION,
            charge=-1, spin=0, solvent_model=qc.DEFAULT_SOLVENT_MODEL,
            eps=78.4, conv_tol=1e-8, grid_level=2, lebedev_order=17, dm0=dm0,
        )
        dm0 = mf.make_rdm1()
        e = float(mf.e_tot)
        log(f"[TS_F1_rot_snap] deg={deg:5.1f}: E={e:.7f} Ha (dE={(e - best_e)*HA_TO_KCAL if best_e < 1e8 else 0.0:+.3f} kcal/mol)")
        if e < best_e:
            best_e = e
            best_deg = deg
            best_coords = c_try.copy()

    log(f"[TS_F1_rot_snap] Best H3 dihedral={best_deg:.1f} deg (E={best_e:.7f} Ha); updating checkpoint & snapping...")
    # Refresh RHF/3-21++G Hessian at this new H3 orientation (takes ~50s, clean curvature for new H3 angle!)
    _, h_rhf, _, hs = eval_rhf_seed_hess(symbols, best_coords, charge=-1, spin=0)
    log(f"[TS_F1_rot_snap] Clean 0.79*RHF/3-21++G Hessian at best H3 angle ready in {hs:.1f}s")
    prev["coords_ang"] = best_coords.tolist()
    prev["H_2d"] = (0.79 * h_rhf).tolist()
    prev["converged"] = False
    save_json(ckpt_prfo, prev)
    run_snap_prfo("TS_F1_rot_snap", ckpt_prfo, ckpt_hess, _f1_pt_hint, f1_oh_diags, fmax_ev_a=0.014, wall_budget_s=360.0)


def run_ts_f2_tight_snap() -> None:
    """Refresh 0.79*RHF/3-21++G Hessian at current C2-C3~2.26 A TS_F2 geometry, then run tight monotone-guarded P-RFO to <= 0.014 eV/A."""
    ckpt_prfo = CKPT_DIR / "exp24_s1_prfo_TS_F2_aldol_enolate_CH2O.json"
    prev = load_json_if_exists(ckpt_prfo)
    if not prev:
        raise RuntimeError("Missing TS_F2 PRFO checkpoint")
    symbols = list(prev["symbols"])
    coords_bohr = np.asarray(prev["coords_ang"], dtype=float) * ANG_TO_BOHR

    log("[TS_F2_tight] Refreshing local RHF/3-21++G Hessian at current TS_F2 geometry...")
    h4_r, h_rhf, mf_r, hs = eval_rhf_seed_hess(symbols, coords_bohr * BOHR_TO_ANG, charge=-1, spin=0)
    har_r = e22.harmonic_analysis_sorted(mf_r.mol, h4_r)
    log(f"[TS_F2_tight] Local RHF/3-21++G Hessian ready ({hs:.1f}s): N_imag={har_r['n_imag']} imag={har_r['freqs_imag_cm1']}")
    H = 0.79 * h_rhf
    H = 0.5 * (H + H.T)
    u = (coords_bohr[7] - coords_bohr[3])
    u /= np.linalg.norm(u)
    hint = np.zeros_like(coords_bohr); hint[7] = u; hint[3] = -u
    follow_vec = har_r["imag_mode_cart"].reshape(-1) if har_r["imag_mode_cart"] is not None else hint.reshape(-1)
    follow_vec /= max(float(np.linalg.norm(follow_vec)), 1e-12)

    t_start = time.time()
    dm0 = None
    e_ha, grad_2d, dm0, eval_s, _ = eval_energy_grad(
        symbols, coords_bohr * BOHR_TO_ANG, basis=qc.OPT_BASIS_ANION, charge=-1, spin=0,
        eps=78.4, grid_level=2, lebedev_order=17, dm0=dm0,
    )
    grad_vec = grad_2d.reshape(-1)
    maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
    maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A
    best_maxf = maxf
    best_coords_bohr = coords_bohr.copy()
    best_e = e_ha
    trust = 0.055
    history = list(prev.get("history", []))
    log(f"[TS_F2_tight] Start: E={e_ha:.7f} maxF={maxf:.5f} eV/A ({eval_s:.1f}s) {f2_diags(coords_bohr * BOHR_TO_ANG)}")

    for step in range(12):
        if maxf <= 0.014:
            break
        if time.time() - t_start > 360.0:
            break
        dx_3d, next_follow, sinfo = e22.baker_prfo_step(
            coords_bohr, grad_vec, H, prev_follow_vec=follow_vec,
            trust_radius_bohr=trust, max_atom_step_bohr=min(0.05, trust),
        )
        cand_bohr = coords_bohr + dx_3d
        e_cand, grad_cand, dm_cand, eval_s, _ = eval_energy_grad(
            symbols, cand_bohr * BOHR_TO_ANG, basis=qc.OPT_BASIS_ANION, charge=-1, spin=0,
            eps=78.4, grid_level=2, lebedev_order=17, dm0=dm0,
        )
        maxf_cand = float(np.max(np.linalg.norm(grad_cand, axis=1))) * HA_BOHR_TO_EV_A
        if maxf_cand > max(1.30 * maxf, maxf + 0.03) and trust > 0.008:
            trust *= 0.5
            log(f"[TS_F2_tight] step {step+1:02d} REJECTED (maxF {maxf:.5f} -> {maxf_cand:.5f}); trust={trust:.4f}")
            continue
        prev_bohr = coords_bohr.copy()
        prev_grad = grad_vec.copy()
        coords_bohr = cand_bohr
        e_ha = e_cand
        grad_2d = grad_cand
        grad_vec = grad_2d.reshape(-1)
        dm0 = dm_cand
        follow_vec = next_follow
        maxf = maxf_cand
        maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A
        H = damped_powell_bofill_update(H, (coords_bohr - prev_bohr).reshape(-1), grad_vec - prev_grad)
        if maxf < best_maxf:
            best_maxf = maxf
            best_coords_bohr = coords_bohr.copy()
            best_e = e_ha
        if maxf < 0.04:
            trust = min(trust, 0.025)
        diags = f2_diags(coords_bohr * BOHR_TO_ANG)
        history.append({"tight_step": step + 1, "E_ha": round(e_ha, 8), "maxF_eV_A": round(maxf, 6), "diags": diags, **sinfo})
        log(f"[TS_F2_tight] step {step+1:02d}: E={e_ha:.7f} maxF={maxf:.5f} eV/A (best={best_maxf:.5f}) nNeg={sinfo['n_neg_evals_hess']} trust={trust:.4f} {eval_s:.1f}s {diags}")
        save_json(ckpt_prfo, {
            "label": "TS_F2_tight", "symbols": symbols,
            "coords_ang": (best_coords_bohr * BOHR_TO_ANG).tolist(),
            "E_ha": best_e, "maxF_eV_A": best_maxf, "maxF_comp_eV_A": maxf_comp,
            "converged": bool(best_maxf <= 0.015),
            "H_2d": H.tolist(), "follow_vec": follow_vec.tolist(), "history": history,
        })
    log(f"[TS_F2_tight] Complete: converged={best_maxf <= 0.015} best_maxF={best_maxf:.5f} eV/A")


def run_ts_f1_tight_snap() -> None:
    """Tight monotone-guarded P-RFO snap for TS_F1_enol_OH (reuses current H_2d, zero Hessian delay)."""
    ckpt_prfo = CKPT_DIR / "exp24_s1_prfo_TS_F1_enol_OH.json"
    prev = load_json_if_exists(ckpt_prfo)
    if not prev:
        raise RuntimeError("Missing TS_F1 PRFO checkpoint")
    symbols = list(prev["symbols"])
    coords_bohr = np.asarray(prev["coords_ang"], dtype=float) * ANG_TO_BOHR
    H = np.asarray(prev["H_2d"], dtype=float)
    H = 0.5 * (H + H.T)
    follow_vec = np.asarray(prev["follow_vec"], dtype=float).reshape(-1)
    follow_vec /= max(float(np.linalg.norm(follow_vec)), 1e-12)

    t_start = time.time()
    dm0 = None
    e_ha, grad_2d, dm0, eval_s, _ = eval_energy_grad(
        symbols, coords_bohr * BOHR_TO_ANG, basis=qc.OPT_BASIS_ANION, charge=-1, spin=0,
        eps=78.4, grid_level=2, lebedev_order=17, dm0=dm0,
    )
    grad_vec = grad_2d.reshape(-1)
    maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
    maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A
    best_maxf = maxf
    best_coords_bohr = coords_bohr.copy()
    best_e = e_ha
    trust = 0.055
    history = list(prev.get("history", []))
    log(f"[TS_F1_tight] Start: E={e_ha:.7f} maxF={maxf:.5f} eV/A ({eval_s:.1f}s) {f1_oh_diags(coords_bohr * BOHR_TO_ANG)}")

    for step in range(14):
        if maxf <= 0.014:
            break
        if time.time() - t_start > 420.0:
            break
        dx_3d, next_follow, sinfo = e22.baker_prfo_step(
            coords_bohr, grad_vec, H, prev_follow_vec=follow_vec,
            trust_radius_bohr=trust, max_atom_step_bohr=min(0.05, trust),
        )
        cand_bohr = coords_bohr + dx_3d
        e_cand, grad_cand, dm_cand, eval_s, _ = eval_energy_grad(
            symbols, cand_bohr * BOHR_TO_ANG, basis=qc.OPT_BASIS_ANION, charge=-1, spin=0,
            eps=78.4, grid_level=2, lebedev_order=17, dm0=dm0,
        )
        maxf_cand = float(np.max(np.linalg.norm(grad_cand, axis=1))) * HA_BOHR_TO_EV_A
        if maxf_cand > max(1.30 * maxf, maxf + 0.03) and trust > 0.006:
            trust *= 0.5
            log(f"[TS_F1_tight] step {step+1:02d} REJECTED (maxF {maxf:.5f} -> {maxf_cand:.5f}); trust={trust:.4f}")
            continue
        prev_bohr = coords_bohr.copy()
        prev_grad = grad_vec.copy()
        coords_bohr = cand_bohr
        e_ha = e_cand
        grad_2d = grad_cand
        grad_vec = grad_2d.reshape(-1)
        dm0 = dm_cand
        follow_vec = next_follow
        maxf = maxf_cand
        maxf_comp = float(np.max(np.abs(grad_2d))) * HA_BOHR_TO_EV_A
        H = damped_powell_bofill_update(H, (coords_bohr - prev_bohr).reshape(-1), grad_vec - prev_grad)
        if maxf < best_maxf:
            best_maxf = maxf
            best_coords_bohr = coords_bohr.copy()
            best_e = e_ha
        if maxf < 0.04:
            trust = min(trust, 0.025)
        diags = f1_oh_diags(coords_bohr * BOHR_TO_ANG)
        history.append({"tight_step": step + 1, "E_ha": round(e_ha, 8), "maxF_eV_A": round(maxf, 6), "diags": diags, **sinfo})
        log(f"[TS_F1_tight] step {step+1:02d}: E={e_ha:.7f} maxF={maxf:.5f} eV/A (best={best_maxf:.5f}) nNeg={sinfo['n_neg_evals_hess']} trust={trust:.4f} {eval_s:.1f}s {diags}")
        save_json(ckpt_prfo, {
            "label": "TS_F1_tight", "symbols": symbols,
            "coords_ang": (best_coords_bohr * BOHR_TO_ANG).tolist(),
            "E_ha": best_e, "maxF_eV_A": best_maxf, "maxF_comp_eV_A": maxf_comp,
            "converged": bool(best_maxf <= 0.015),
            "H_2d": H.tolist(), "follow_vec": follow_vec.tolist(), "history": history,
        })
    log(f"[TS_F1_tight] Complete: converged={best_maxf <= 0.015} best_maxF={best_maxf:.5f} eV/A")


def run_sp_only_cache(label: str, ckpt_prfo: Path, ckpt_sp: Path) -> None:
    """Compute and persist matched DF-B3LYP/def2-TZVPD SPs (eps=78.4 & 60.9, grid=3, leb=17)."""
    prev = load_json_if_exists(ckpt_prfo)
    if not prev:
        raise RuntimeError(f"Missing {ckpt_prfo}")
    symbols = list(prev["symbols"])
    coords_ang = np.asarray(prev["coords_ang"], dtype=float)
    log(f"[{label}] Computing DF-B3LYP/def2-TZVPD SPs (eps=78.4 & 60.9, grid=3, leb=17, OMP={os.environ.get('OMP_NUM_THREADS')})...")
    sp = eval_dual_eps_sp(symbols, coords_ang, basis=qc.SP_BASIS_ANION, charge=-1, spin=0, grid_level=3, lebedev_order=17)
    log(f"[{label}] TZVPD SP done ({sp['wall_s_total']:.1f}s): E78={sp['E_eps78p4_ha']:.7f} Ha, E60={sp['E_eps60p9_ha']:.7f} Ha (dEps={sp['delta_eps_60p9_minus_78p4_kcal_mol']:+.4f} kcal/mol)")
    save_json(ckpt_sp, {"coords_ang": coords_ang.tolist(), "sp_tzvpd": sp})


def refresh_shard_c_monomer_thermo() -> Dict[str, Any]:
    """Ensure glycolaldehyde & glycolaldehyde_enolate_SVPD use exact PySCF freq_au units (au2cm1)."""
    from pyscf.data import nist
    au2hz = (nist.HARTREE2J / (nist.ATOMIC_MASS * nist.BOHR_SI**2)) ** 0.5 / (2.0 * math.pi)
    au2cm1 = au2hz / nist.LIGHT_SPEED_SI * 1e-2

    ckpt = CKPT_DIR / "exp24_s1_matched_monomers.json"
    mp = load_json_if_exists(ckpt)
    if not mp:
        raise RuntimeError("Missing exp24_s1_matched_monomers.json")
    v_c = json.loads((OUT_DIR / "sprint4_formose_valleys_c.json").read_text(encoding="utf-8"))["species"]
    monomers = mp["monomers"]

    for name in ["glycolaldehyde", "glycolaldehyde_enolate_SVPD"]:
        d = v_c[name]
        m = monomers[name]
        symbols = d["symbols"]
        coords = np.asarray(d["coords_ang"], dtype=float)
        charge, spin = int(d["charge"]), int(d["spin"])
        sigma_ideal = int(d["sigma_ideal"])
        e_opt = float(d["energy_ha_opt"])
        freqs_cm1 = np.asarray(d["freqs_cm1"], dtype=float)
        freqs_au = freqs_cm1 / au2cm1
        mol = qc.build_pyscf_mol(symbols, coords, basis=d["opt_basis"], charge=charge, spin=spin)
        e78 = float(m["E_tzvpd_eps78p4_ha"])
        e60 = float(m["E_tzvpd_eps60p9_ha"])
        th298_rrho = e22.compute_thermo_block(mol, e_opt, freqs_au, freqs_cm1, sigma_ideal, 298.15, qrrho=False, e_tzvpd_ha=e78, e_tzvpd_eps60p9_ha=e60)
        th298_qrrho = e22.compute_thermo_block(mol, e_opt, freqs_au, freqs_cm1, sigma_ideal, 298.15, qrrho=True, e_tzvpd_ha=e78, e_tzvpd_eps60p9_ha=e60)
        th353_rrho = e22.compute_thermo_block(mol, e_opt, freqs_au, freqs_cm1, sigma_ideal, 353.15, qrrho=False, e_tzvpd_ha=e78, e_tzvpd_eps60p9_ha=e60)
        th353_qrrho = e22.compute_thermo_block(mol, e_opt, freqs_au, freqs_cm1, sigma_ideal, 353.15, qrrho=True, e_tzvpd_ha=e78, e_tzvpd_eps60p9_ha=e60)

        # Assert exact match to sprint4_formose_valleys_c.json ZPE & RRHO G_1M!
        zpe_diff = abs(th298_rrho["ZPE_kcal_mol"] - float(d["thermo_298K"]["ZPE_kcal_mol"]))
        g_diff = abs((th298_rrho["G_tzvpd_1M_sigma_ideal_ha"] - float(d["G_1M_composite_tzvpd_298K_eps784_ha"])) * HA_TO_KCAL)
        assert zpe_diff < 0.002, f"{name} ZPE mismatch vs shard C: {zpe_diff}"
        assert g_diff < 0.01, f"{name} G_1M mismatch vs shard C: {g_diff}"
        m["ZPE_ha"] = float(th298_rrho["ZPE_ha"])
        m["G_298K_1M_rrho_eps78p4_ha"] = float(th298_rrho["G_tzvpd_1M_sigma_ideal_ha"])
        m["G_298K_1M_qrrho_eps78p4_ha"] = float(th298_qrrho["G_tzvpd_1M_sigma_ideal_ha"])
        m["G_353K_1M_rrho_eps60p9_ha"] = float(th353_rrho["G_tzvpd_eps60p9_1M_sigma_ideal_ha"])
        m["G_353K_1M_qrrho_eps60p9_ha"] = float(th353_qrrho["G_tzvpd_eps60p9_1M_sigma_ideal_ha"])
        m["G_353K_1M_qrrho_eps78p4_ha"] = float(th353_qrrho["G_tzvpd_1M_sigma_ideal_ha"])
        log(f"[MONOMER-CHECK] {name}: ZPE={th298_rrho['ZPE_kcal_mol']:.4f} kcal/mol (diff={zpe_diff:.5f}), G_1M diff vs shardC={g_diff:.5f} kcal/mol")

    dg_enol_298 = (
        monomers["glycolaldehyde_enolate_SVPD"]["G_298K_1M_qrrho_eps78p4_ha"]
        + monomers["H2O"]["G_298K_1M_qrrho_eps78p4_ha"]
        - monomers["glycolaldehyde"]["G_298K_1M_qrrho_eps78p4_ha"]
        - monomers["OH_minus_SVPD"]["G_298K_1M_qrrho_eps78p4_ha"]
    ) * HA_TO_KCAL
    dg_enol_353 = (
        monomers["glycolaldehyde_enolate_SVPD"]["G_353K_1M_qrrho_eps60p9_ha"]
        + monomers["H2O"]["G_353K_1M_qrrho_eps60p9_ha"]
        - monomers["glycolaldehyde"]["G_353K_1M_qrrho_eps60p9_ha"]
        - monomers["OH_minus_SVPD"]["G_353K_1M_qrrho_eps60p9_ha"]
    ) * HA_TO_KCAL
    mp["ga_deprotonation_by_bare_OH_thermo"]["dG_rxn_298K_1M_qrrho_kcal_mol"] = round(dg_enol_298, 4)
    mp["ga_deprotonation_by_bare_OH_thermo"]["dG_rxn_353K_1M_qrrho_eps60p9_kcal_mol"] = round(dg_enol_353, 4)
    save_json(ckpt, mp)
    log(f"[MONOMER-CHECK] Verified GA + OH- -> enolate + H2O: dG_rxn(298K,1M,QRRHO)={dg_enol_298:+.4f}, (353K,eps=60.9)={dg_enol_353:+.4f} kcal/mol")
    return mp


def assemble_ts_from_caches(monomers: Dict[str, Any]) -> None:
    """Assemble final verified TS_F2 and TS_F1 JSONs directly from verified cached PRFO + exact Hessian + TZVPD SP."""
    monomers = refresh_shard_c_monomer_thermo()["monomers"]
    # 1) TS_F2_aldol_enolate_CH2O
    p2 = load_json_if_exists(CKPT_DIR / "exp24_s1_prfo_TS_F2_aldol_enolate_CH2O.json")
    h2 = load_json_if_exists(CKPT_DIR / "exp24_s1_exact_hess_TS_F2.json")
    s2 = load_json_if_exists(CKPT_DIR / "exp24_s1_sp_TS_F2.json")
    if p2 and h2 and s2:
        c_p = np.asarray(p2["coords_ang"], dtype=float)
        c_h = np.asarray(h2["coords_ang"], dtype=float)
        c_s = np.asarray(s2["coords_ang"], dtype=float)
        assert float(np.max(np.abs(c_p - c_h))) < 1e-4, "TS_F2 PRFO vs Hessian coords mismatch!"
        assert float(np.max(np.abs(c_p - c_s))) < 1e-4, "TS_F2 PRFO vs SP coords mismatch!"
        symbols = list(p2["symbols"])
        charge, spin = -1, 0
        sp = s2["sp_tzvpd"]
        e_opt = float(h2["E_opt_ha"])
        hess_2d = np.asarray(h2["hess_2d"], dtype=float)
        mol = qc.build_pyscf_mol(symbols, c_p, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin)
        freq_au_pos = np.array([x for x in h2["freq_au_real"] if x > 0.0], dtype=float)
        freq_cm1_pos = np.array([x for x in h2["freqs_real_cm1"] if x > 0.0], dtype=float)
        th298_rrho = e22.compute_thermo_block(mol, e_opt, freq_au_pos, freq_cm1_pos, 1, 298.15, qrrho=False, e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"])
        th298_qrrho = e22.compute_thermo_block(mol, e_opt, freq_au_pos, freq_cm1_pos, 1, 298.15, qrrho=True, e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"])
        th353_rrho = e22.compute_thermo_block(mol, e_opt, freq_au_pos, freq_cm1_pos, 1, 353.15, qrrho=False, e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"])
        th353_qrrho = e22.compute_thermo_block(mol, e_opt, freq_au_pos, freq_cm1_pos, 1, 353.15, qrrho=True, e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"])
        native_check = qc.native_pyscf_thermo_summary(symbols, c_p, e_opt, hess_2d, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin, T_K=298.15)

        m_enol = monomers["glycolaldehyde_enolate_SVPD"]
        m_ch2o = monomers["CH2O"]
        ts_counts = e22.formula_counts(symbols)
        r_counts = e22.formula_counts(m_enol["symbols"] + m_ch2o["symbols"])
        spin_bal = qc.verify_reaction_spin_balance([m_enol["spin"], m_ch2o["spin"]], spin, [0])

        dE_fwd_78 = (sp["E_eps78p4_ha"] - m_enol["E_tzvpd_eps78p4_ha"] - m_ch2o["E_tzvpd_eps78p4_ha"]) * HA_TO_KCAL
        dE_fwd_60 = (sp["E_eps60p9_ha"] - m_enol["E_tzvpd_eps60p9_ha"] - m_ch2o["E_tzvpd_eps60p9_ha"]) * HA_TO_KCAL
        V1_zpe_78 = dE_fwd_78 + (th298_rrho["ZPE_ha"] - m_enol["ZPE_ha"] - m_ch2o["ZPE_ha"]) * HA_TO_KCAL
        V1_zpe_60 = dE_fwd_60 + (th298_rrho["ZPE_ha"] - m_enol["ZPE_ha"] - m_ch2o["ZPE_ha"]) * HA_TO_KCAL
        dG_298_rrho = (th298_rrho["G_tzvpd_1M_sigma_ideal_ha"] - m_enol["G_298K_1M_rrho_eps78p4_ha"] - m_ch2o["G_298K_1M_rrho_eps78p4_ha"]) * HA_TO_KCAL
        dG_298_qrrho = (th298_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - m_enol["G_298K_1M_qrrho_eps78p4_ha"] - m_ch2o["G_298K_1M_qrrho_eps78p4_ha"]) * HA_TO_KCAL
        dG_353_rrho_60 = (th353_rrho["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - m_enol["G_353K_1M_rrho_eps60p9_ha"] - m_ch2o["G_353K_1M_rrho_eps60p9_ha"]) * HA_TO_KCAL
        dG_353_qrrho_60 = (th353_qrrho["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - m_enol["G_353K_1M_qrrho_eps60p9_ha"] - m_ch2o["G_353K_1M_qrrho_eps60p9_ha"]) * HA_TO_KCAL
        dG_353_qrrho_78 = (th353_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - m_enol["G_353K_1M_qrrho_eps78p4_ha"] - m_ch2o["G_353K_1M_qrrho_eps78p4_ha"]) * HA_TO_KCAL

        nu_imag = h2["freqs_imag_cm1"][0] if h2["freqs_imag_cm1"] else 0.0
        mode_cart = np.asarray(h2["imag_mode_cart"], dtype=float) if h2.get("imag_mode_cart") is not None else None
        mode_diag = f2_mode_diagnostics(c_p, mode_cart)
        maxf = float(p2["maxF_eV_A"])
        ts_verified = bool(maxf <= 0.015 and h2["n_imag"] == 1 and nu_imag <= -50.0 and mode_diag["is_cc_aldol_mode"])

        kin_298 = compute_bimolecular_kinetics(dG_298_qrrho, V1_zpe_78, None, nu_imag, 298.15, {"unmasked_100mM": 0.1, "masked_99p91pct_100mM": 0.1 * FREE_CH2O_FRAC_298K})
        kin_353 = compute_bimolecular_kinetics(dG_353_qrrho_60, V1_zpe_60, None, nu_imag, 353.15, {"unmasked_100mM": 0.1, "masked_99p37pct_100mM": 0.1 * FREE_CH2O_FRAC_353K})
        res2 = {
            "id": "TS_F2_aldol_enolate_CH2O", "equation": "[HOCH=CH-O]- + CH2O -> [O=CH-CH(OH)-CH2O]-",
            "n_atoms": len(symbols), "charge": charge, "spin": spin, "formula_counts": ts_counts,
            "atoms_ok": bool(ts_counts == r_counts), "charge_ok": True, "spin_balance": spin_bal,
            "basis_opt": qc.OPT_BASIS_ANION, "basis_sp": qc.SP_BASIS_ANION, "auxbasis": qc.DF_AUXBASIS,
            "hess_grid_level": int(h2.get("grid_level_hess", 2)),
            "hess_lebedev_order": int(h2.get("lebedev_order_hess", 17)),
            "symmetry_disabled": True, "zero_coordinate_freezes": True,
            "ts_verified": ts_verified, "opt_converged": bool(maxf <= 0.015),
            "max_force_eV_A": round(maxf, 6), "max_force_comp_eV_A": round(float(p2.get("maxF_comp_eV_A", maxf)), 6),
            "n_imag": int(h2["n_imag"]), "nu_imag_cm1": round(nu_imag, 3),
            "freqs_imag_cm1": h2["freqs_imag_cm1"], "freqs_real_min5_cm1": h2["freqs_real_cm1"][:5],
            "freqs_real_max3_cm1": h2["freqs_real_cm1"][-3:], "mode_diagnostics": mode_diag,
            "E_opt_ha": e_opt, "sp_tzvpd": sp,
            "dipole_opt_com_debye": h2["dipole_opt_com_debye"], "dipole_opt_com_vec_debye": h2["dipole_opt_com_vec_debye"],
            "native_pyscf_thermo_check_298K": native_check,
            "thermo_298K_rrho": th298_rrho, "thermo_298K_qrrho": th298_qrrho,
            "thermo_353K_rrho": th353_rrho, "thermo_353K_qrrho": th353_qrrho,
            "barriers_tzvpd_kcal_mol": {
                "dE_fwd_eps78p4": round(dE_fwd_78, 4), "dE_fwd_eps60p9": round(dE_fwd_60, 4),
                "V1_zpe_eps78p4": round(V1_zpe_78, 4), "V1_zpe_eps60p9": round(V1_zpe_60, 4),
                "dG_fwd_298K_1M_rrho": round(dG_298_rrho, 4), "dG_fwd_298K_1M_qrrho": round(dG_298_qrrho, 4),
                "dG_fwd_353K_1M_rrho_eps60p9": round(dG_353_rrho_60, 4), "dG_fwd_353K_1M_qrrho_eps60p9": round(dG_353_qrrho_60, 4),
                "dG_fwd_353K_1M_qrrho_eps78p4": round(dG_353_qrrho_78, 4),
                "eps_shift_353K_60p9_minus_78p4": round(dG_353_qrrho_60 - dG_353_qrrho_78, 4),
            },
            "kinetics_298K_eps78p4": kin_298, "kinetics_353K_eps60p9": kin_353,
            "symbols": symbols, "coords_ang": np.round(c_p, 7).tolist(),
            "imag_mode_cart": np.round(mode_cart, 6).tolist() if mode_cart is not None else None,
            "xyz_ang": e22.format_xyz(symbols, c_p, f"TS_F2_aldol_enolate_CH2O nu*={nu_imag:.2f} cm^-1"),
            "hess_wall_s": h2["hess_wall_s"],
        }
        save_json(CKPT_DIR / "exp24_s1_TS_F2_aldol_enolate_CH2O_final.json", res2)
        log(f"[ASSEMBLE] TS_F2 verified={ts_verified} N_imag={h2['n_imag']} nu*={nu_imag:.2f} dG298={dG_298_qrrho:.3f} dG353={dG_353_qrrho_60:.3f}")

    # 2) TS_F1_enol_OH
    p1 = load_json_if_exists(CKPT_DIR / "exp24_s1_prfo_TS_F1_enol_OH.json")
    h1 = load_json_if_exists(CKPT_DIR / "exp24_s1_exact_hess_TS_F1.json")
    s1 = load_json_if_exists(CKPT_DIR / "exp24_s1_sp_TS_F1.json")
    if p1 and h1 and s1:
        c_p = np.asarray(p1["coords_ang"], dtype=float)
        c_h = np.asarray(h1["coords_ang"], dtype=float)
        c_s = np.asarray(s1["coords_ang"], dtype=float)
        assert float(np.max(np.abs(c_p - c_h))) < 1e-4, "TS_F1 PRFO vs Hessian coords mismatch!"
        assert float(np.max(np.abs(c_p - c_s))) < 1e-4, "TS_F1 PRFO vs SP coords mismatch!"
        symbols = list(p1["symbols"])
        charge, spin = -1, 0
        sp = s1["sp_tzvpd"]
        e_opt = float(h1["E_opt_ha"])
        hess_2d = np.asarray(h1["hess_2d"], dtype=float)
        mol = qc.build_pyscf_mol(symbols, c_p, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin)
        freq_au_pos = np.array([x for x in h1["freq_au_real"] if x > 0.0], dtype=float)
        freq_cm1_pos = np.array([x for x in h1["freqs_real_cm1"] if x > 0.0], dtype=float)
        th298_rrho = e22.compute_thermo_block(mol, e_opt, freq_au_pos, freq_cm1_pos, 1, 298.15, qrrho=False, e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"])
        th298_qrrho = e22.compute_thermo_block(mol, e_opt, freq_au_pos, freq_cm1_pos, 1, 298.15, qrrho=True, e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"])
        th353_rrho = e22.compute_thermo_block(mol, e_opt, freq_au_pos, freq_cm1_pos, 1, 353.15, qrrho=False, e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"])
        th353_qrrho = e22.compute_thermo_block(mol, e_opt, freq_au_pos, freq_cm1_pos, 1, 353.15, qrrho=True, e_tzvpd_ha=sp["E_eps78p4_ha"], e_tzvpd_eps60p9_ha=sp["E_eps60p9_ha"])
        native_check = qc.native_pyscf_thermo_summary(symbols, c_p, e_opt, hess_2d, basis=qc.OPT_BASIS_ANION, charge=charge, spin=spin, T_K=298.15)

        r_mons = [monomers["glycolaldehyde"], monomers["OH_minus_SVPD"]]
        p_mons = [monomers["glycolaldehyde_enolate_SVPD"], monomers["H2O"]]
        ts_counts = e22.formula_counts(symbols)
        r_counts = e22.formula_counts([s for m in r_mons for s in m["symbols"]])
        p_counts = e22.formula_counts([s for m in p_mons for s in m["symbols"]])
        spin_bal = qc.verify_reaction_spin_balance([0, 0], spin, [0, 0])

        e_r_78 = sum(m["E_tzvpd_eps78p4_ha"] for m in r_mons)
        e_r_60 = sum(m["E_tzvpd_eps60p9_ha"] for m in r_mons)
        e_p_78 = sum(m["E_tzvpd_eps78p4_ha"] for m in p_mons)
        e_p_60 = sum(m["E_tzvpd_eps60p9_ha"] for m in p_mons)
        zpe_r = sum(m["ZPE_ha"] for m in r_mons)
        zpe_p = sum(m["ZPE_ha"] for m in p_mons)

        dE_fwd_78 = (sp["E_eps78p4_ha"] - e_r_78) * HA_TO_KCAL
        dE_rev_78 = (sp["E_eps78p4_ha"] - e_p_78) * HA_TO_KCAL
        dE_fwd_60 = (sp["E_eps60p9_ha"] - e_r_60) * HA_TO_KCAL
        dE_rev_60 = (sp["E_eps60p9_ha"] - e_p_60) * HA_TO_KCAL
        V1_zpe_78 = dE_fwd_78 + (th298_rrho["ZPE_ha"] - zpe_r) * HA_TO_KCAL
        V2_zpe_78 = dE_rev_78 + (th298_rrho["ZPE_ha"] - zpe_p) * HA_TO_KCAL
        V1_zpe_60 = dE_fwd_60 + (th298_rrho["ZPE_ha"] - zpe_r) * HA_TO_KCAL
        V2_zpe_60 = dE_rev_60 + (th298_rrho["ZPE_ha"] - zpe_p) * HA_TO_KCAL

        g_r_298_rrho = sum(m["G_298K_1M_rrho_eps78p4_ha"] for m in r_mons)
        g_r_298_qrrho = sum(m["G_298K_1M_qrrho_eps78p4_ha"] for m in r_mons)
        g_p_298_qrrho = sum(m["G_298K_1M_qrrho_eps78p4_ha"] for m in p_mons)
        g_r_353_qrrho_60 = sum(m["G_353K_1M_qrrho_eps60p9_ha"] for m in r_mons)
        g_r_353_qrrho_78 = sum(m["G_353K_1M_qrrho_eps78p4_ha"] for m in r_mons)
        g_p_353_qrrho_60 = sum(m["G_353K_1M_qrrho_eps60p9_ha"] for m in p_mons)

        dG_298_rrho = (th298_rrho["G_tzvpd_1M_sigma_ideal_ha"] - g_r_298_rrho) * HA_TO_KCAL
        dG_298_qrrho = (th298_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - g_r_298_qrrho) * HA_TO_KCAL
        dG_rxn_298_qrrho = (g_p_298_qrrho - g_r_298_qrrho) * HA_TO_KCAL
        dG_353_qrrho_60 = (th353_qrrho["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - g_r_353_qrrho_60) * HA_TO_KCAL
        dG_353_qrrho_78 = (th353_qrrho["G_tzvpd_1M_sigma_ideal_ha"] - g_r_353_qrrho_78) * HA_TO_KCAL
        dG_rxn_353_qrrho_60 = (g_p_353_qrrho_60 - g_r_353_qrrho_60) * HA_TO_KCAL

        nu_imag = h1["freqs_imag_cm1"][0] if h1["freqs_imag_cm1"] else 0.0
        mode_cart = np.asarray(h1["imag_mode_cart"], dtype=float) if h1.get("imag_mode_cart") is not None else None
        mode_diag = f1_oh_mode_diagnostics(c_p, mode_cart)
        maxf = float(p1["maxF_eV_A"])
        ts_verified = bool(maxf <= 0.015 and h1["n_imag"] == 1 and nu_imag <= -50.0 and mode_diag["is_alpha_ch_pt_mode"])

        ph_298 = {f"pH_{ph:.0f}": qc.oh_molarity_from_ph(ph, 298.15) for ph in [7.0, 8.0, 9.0, 10.0]}
        ph_353 = {f"pH_{ph:.0f}": qc.oh_molarity_from_ph(ph, 353.15) for ph in [7.0, 8.0, 9.0, 10.0]}
        kin_298 = compute_bimolecular_kinetics(dG_298_qrrho, V1_zpe_78, V2_zpe_78, nu_imag, 298.15, ph_298)
        kin_353 = compute_bimolecular_kinetics(dG_353_qrrho_60, V1_zpe_60, V2_zpe_60, nu_imag, 353.15, ph_353)
        res1 = {
            "id": "TS_F1_enol_OH", "equation": "HOCH2-CHO + OH- -> [HOCH=CH-O]- + H2O",
            "n_atoms": len(symbols), "charge": charge, "spin": spin, "formula_counts": ts_counts,
            "atoms_ok": bool(ts_counts == r_counts == p_counts), "charge_ok": True, "spin_balance": spin_bal,
            "basis_opt": qc.OPT_BASIS_ANION, "basis_sp": qc.SP_BASIS_ANION, "auxbasis": qc.DF_AUXBASIS,
            "symmetry_disabled": True, "zero_coordinate_freezes": True,
            "ts_verified": ts_verified, "opt_converged": bool(maxf <= 0.015),
            "max_force_eV_A": round(maxf, 6), "max_force_comp_eV_A": round(float(p1.get("maxF_comp_eV_A", maxf)), 6),
            "n_imag": int(h1["n_imag"]), "nu_imag_cm1": round(nu_imag, 3),
            "freqs_imag_cm1": h1["freqs_imag_cm1"], "freqs_real_min5_cm1": h1["freqs_real_cm1"][:5],
            "freqs_real_max3_cm1": h1["freqs_real_cm1"][-3:], "mode_diagnostics": mode_diag,
            "E_opt_ha": e_opt, "sp_tzvpd": sp,
            "dipole_opt_com_debye": h1["dipole_opt_com_debye"], "dipole_opt_com_vec_debye": h1["dipole_opt_com_vec_debye"],
            "native_pyscf_thermo_check_298K": native_check,
            "thermo_298K_rrho": th298_rrho, "thermo_298K_qrrho": th298_qrrho,
            "thermo_353K_rrho": th353_rrho, "thermo_353K_qrrho": th353_qrrho,
            "barriers_tzvpd_kcal_mol": {
                "dE_fwd_eps78p4": round(dE_fwd_78, 4), "dE_rev_eps78p4": round(dE_rev_78, 4),
                "dE_fwd_eps60p9": round(dE_fwd_60, 4), "dE_rev_eps60p9": round(dE_rev_60, 4),
                "V1_zpe_eps78p4": round(V1_zpe_78, 4), "V2_zpe_eps78p4": round(V2_zpe_78, 4),
                "V1_zpe_eps60p9": round(V1_zpe_60, 4), "V2_zpe_eps60p9": round(V2_zpe_60, 4),
                "dG_fwd_298K_1M_rrho": round(dG_298_rrho, 4), "dG_fwd_298K_1M_qrrho": round(dG_298_qrrho, 4),
                "dG_rxn_298K_1M_qrrho": round(dG_rxn_298_qrrho, 4),
                "dG_fwd_353K_1M_qrrho_eps60p9": round(dG_353_qrrho_60, 4), "dG_fwd_353K_1M_qrrho_eps78p4": round(dG_353_qrrho_78, 4),
                "dG_rxn_353K_1M_qrrho_eps60p9": round(dG_rxn_353_qrrho_60, 4),
                "eps_shift_353K_60p9_minus_78p4": round(dG_353_qrrho_60 - dG_353_qrrho_78, 4),
            },
            "kinetics_298K_eps78p4": kin_298, "kinetics_353K_eps60p9": kin_353,
            "bare_OH_microsolvation_caveat": (
                "Bare OH- in continuum IEF-PCM lacks explicit first-shell water H-bond donors (OH-(H2O)3); "
                "explicit microsolvation stabilizes OH- and raises the aqueous proton-transfer barrier relative to bare PCM OH-."
            ),
            "symbols": symbols, "coords_ang": np.round(c_p, 7).tolist(),
            "imag_mode_cart": np.round(mode_cart, 6).tolist() if mode_cart is not None else None,
            "xyz_ang": e22.format_xyz(symbols, c_p, f"TS_F1_enol_OH nu*={nu_imag:.2f} cm^-1"),
            "hess_wall_s": h1["hess_wall_s"],
        }
        save_json(CKPT_DIR / "exp24_s1_TS_F1_enol_OH_final.json", res1)
        log(f"[ASSEMBLE] TS_F1 verified={ts_verified} N_imag={h1['n_imag']} nu*={nu_imag:.2f} dG298={dG_298_qrrho:.3f} dG353={dG_353_qrrho_60:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="exp24 Sprint 1 base-catalyzed formose TSs")
    parser.add_argument(
        "--phase",
        choices=[
            "ts_f2_prfo", "ts_f2_polish", "ts_f2_exact_hess", "ts_f2_snap", "ts_f2_tight_snap", "ts_f2_sp_only", "ts_f2_hess_sp",
            "ts_f1_prfo", "ts_f1_polish", "ts_f1_exact_hess", "ts_f1_snap", "ts_f1_rot_snap", "ts_f1_tight_snap", "ts_f1_sp_only", "ts_f1_hess_sp",
            "assemble", "irc", "merge",
        ],
        required=True,
    )
    parser.add_argument("--irc-budget-s", type=float, default=260.0)
    parser.add_argument("--leb-hess", type=int, default=17)
    args = parser.parse_args()

    log(f"=== START exp24_s1_base_formose_ts.py phase={args.phase} OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} ===")
    monomers = load_monomers()["monomers"]
    def _f2_hint(c: np.ndarray) -> np.ndarray:
        u = c[7] - c[3]; u /= np.linalg.norm(u)
        h = np.zeros_like(c); h[7] = u; h[3] = -u
        return h

    if args.phase == "ts_f2_prfo":
        run_ts_f2_prfo()
    elif args.phase == "ts_f2_polish":
        run_dft_polish_prfo(
            "TS_F2_polish",
            CKPT_DIR / "exp24_s1_prfo_TS_F2_aldol_enolate_CH2O.json",
            CKPT_DIR / "exp24_s1_seed_rhf321ppg_TS_F2.json",
            _f2_hint, f2_diags,
        )
    elif args.phase == "ts_f2_exact_hess":
        run_exact_hess_cache("TS_F2_exact_hess", CKPT_DIR / "exp24_s1_prfo_TS_F2_aldol_enolate_CH2O.json", CKPT_DIR / "exp24_s1_exact_hess_TS_F2.json", lebedev_order=args.leb_hess)
    elif args.phase == "ts_f2_snap":
        run_snap_prfo("TS_F2_snap", CKPT_DIR / "exp24_s1_prfo_TS_F2_aldol_enolate_CH2O.json", CKPT_DIR / "exp24_s1_exact_hess_TS_F2.json", _f2_hint, f2_diags)
    elif args.phase == "ts_f2_tight_snap":
        run_ts_f2_tight_snap()
    elif args.phase == "ts_f2_sp_only":
        run_sp_only_cache("TS_F2_sp", CKPT_DIR / "exp24_s1_prfo_TS_F2_aldol_enolate_CH2O.json", CKPT_DIR / "exp24_s1_sp_TS_F2.json")
    elif args.phase == "ts_f2_hess_sp":
        run_ts_f2_hess_sp(monomers)
    elif args.phase == "ts_f1_prfo":
        run_ts_f1_prfo(monomers)
    elif args.phase == "ts_f1_polish":
        run_dft_polish_prfo(
            "TS_F1_polish",
            CKPT_DIR / "exp24_s1_prfo_TS_F1_enol_OH.json",
            CKPT_DIR / "exp24_s1_seed_rhf321ppg_TS_F1_enol_OH.json",
            _f1_pt_hint, f1_oh_diags,
        )
    elif args.phase == "ts_f1_exact_hess":
        run_exact_hess_cache("TS_F1_exact_hess", CKPT_DIR / "exp24_s1_prfo_TS_F1_enol_OH.json", CKPT_DIR / "exp24_s1_exact_hess_TS_F1.json", lebedev_order=args.leb_hess)
    elif args.phase == "ts_f1_snap":
        run_snap_prfo("TS_F1_snap", CKPT_DIR / "exp24_s1_prfo_TS_F1_enol_OH.json", CKPT_DIR / "exp24_s1_exact_hess_TS_F1.json", _f1_pt_hint, f1_oh_diags)
    elif args.phase == "ts_f1_rot_snap":
        run_ts_f1_rot_snap()
    elif args.phase == "ts_f1_tight_snap":
        run_ts_f1_tight_snap()
    elif args.phase == "ts_f1_sp_only":
        run_sp_only_cache("TS_F1_sp", CKPT_DIR / "exp24_s1_prfo_TS_F1_enol_OH.json", CKPT_DIR / "exp24_s1_sp_TS_F1.json")
    elif args.phase == "ts_f1_hess_sp":
        run_ts_f1_hess_sp(monomers)
    elif args.phase == "assemble":
        assemble_ts_from_caches(monomers)
        run_merge()
    elif args.phase == "irc":
        run_phase_irc(budget_s=args.irc_budget_s)
        run_merge()
    elif args.phase == "merge":
        run_merge()


if __name__ == "__main__":
    main()
