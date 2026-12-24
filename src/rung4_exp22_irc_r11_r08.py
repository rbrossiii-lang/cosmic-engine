#!/usr/bin/env python3
"""
Rung 4 exp22 Sprint #1 — [SME-2] water_kinetics_physicist
Full bidirectional Gonzalez-Schlegel (GS2) IRC verification + endpoint relaxation
(N_imag = 0, analytical Hessian), def2-TZVP SP upgrades, eps=60.9 (353.15 K)
dielectric sensitivity checks, explicit Boys-Bernardi 3-body counterpoise BSSE
check on TS_R08_w1, and Eyring / Wigner / asymmetric Eckart kinetics for:
  1) TS_R11_strecker_uncat: CH2O + HCN -> HOCH2CN (7 atoms, q=0, spin=0)
  2) TS_R08_w1:             HCN + 2 H2O -> HN=CHOH + H2O (9 atoms, q=0, spin=0)

Rules enforced:
  - Strictly 1 single-threaded PySCF process (OMP/OPENBLAS/MKL/NUMEXPR=1, lib.num_threads(1))
  - symmetry=False everywhere, NO FixAtoms, NO hardcoded /home/ paths
  - Explicit auxbasis='def2-universal-jkfit', DF-B3LYP/def2-SVP IEF-PCM(eps=78.4, leb=17, g=2)
  - SP upgrades: DF-B3LYP/def2-TZVP IEF-PCM(eps=78.4 & eps=60.9, leb=17, g=3)
  - Per-step checkpointing to:
      results/rung4_self_copying_loop/checkpoints/exp22_irc_r11.json
      results/rung4_self_copying_loop/checkpoints/exp22_irc_r08w1.json
  - Does NOT overwrite any sprint3_* files.
  - irc_verified=true ONLY if BOTH GS2 branches converge cleanly AND both relaxed
    endpoints confirm N_imag=0 with matching reactant/product covalent bond signatures.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import contextlib
import json
import math
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS
from pyscf import dft, gto, lib
from scipy import optimize

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.rung3_hill_referee as hr  # noqa: E402
import src.rung4_hcn_and_tar_races as r4  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_ROOT = RESULTS_DIR / "checkpoints"
EXP22_CKPT_DIR = CKPT_ROOT / "exp22_irc"
LOG_PATH = EXP22_CKPT_DIR / "exp22_irc.log"

S3_R11_JSON = RESULTS_DIR / "sprint3_ts_strecker_r08taut.json"
S3_R08_JSON = RESULTS_DIR / "sprint3_ts_r08w1.json"

IRC_R11_JSON = CKPT_ROOT / "exp22_irc_r11.json"
IRC_R08_JSON = CKPT_ROOT / "exp22_irc_r08w1.json"
OUTPUT_JSON = RESULTS_DIR / "exp22_s1_irc_r11_r08.json"

XC = r4.XC                          # B3LYP
OPT_BASIS = r4.OPT_BASIS_NEUTRAL    # def2-SVP
SP_BASIS = r4.SP_BASIS_NEUTRAL      # def2-TZVP
SOLVENT_MODEL = r4.SOLVENT_MODEL    # IEF-PCM
AUXBASIS = r4.DF_AUXBASIS           # def2-universal-jkfit
EPS_298 = 78.4
EPS_353 = 60.9
OPT_GRID = r4.OPT_GRID_LEVEL        # 2
SP_GRID = r4.SP_GRID_LEVEL          # 3
LEB_ORDER = r4.LEBEDEV_ORDER        # 17
CONV_OPT = r4.CONV_TOL_OPT          # 1e-8
CONV_FINAL = r4.CONV_TOL_FINAL      # 1e-9
BULK_WATER_M = 55.5


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    EXP22_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as lf:
            lf.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


@contextlib.contextmanager
def isolated_env():
    """Redirect hr/r4 builders, checkpoint dir, and logger to isolated exp22_irc dir."""
    prev_mf = hr.build_pyscf_mf
    prev_ckpt = hr.CKPT_DIR
    prev_log = r4._log
    hr.build_pyscf_mf = r4.build_df_pcm_mf
    hr.CKPT_DIR = EXP22_CKPT_DIR
    r4._log = _log
    try:
        yield
    finally:
        hr.build_pyscf_mf = prev_mf
        hr.CKPT_DIR = prev_ckpt
        r4._log = prev_log


def _forces_metrics(grad_ha_bohr: np.ndarray) -> Tuple[float, float]:
    fev = -np.asarray(grad_ha_bohr, dtype=float) * hr.HA_PER_BOHR_TO_EV_PER_ANG
    norms = np.linalg.norm(fev, axis=1)
    return float(np.max(norms)), float(np.sqrt(np.mean(norms ** 2)))


def _mass_vectors(symbols: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    masses = hr.get_masses_amu(symbols)
    sqrt_m = np.repeat(np.sqrt(masses), 3)
    inv_sqrt_m = 1.0 / sqrt_m
    return masses, sqrt_m, inv_sqrt_m


def _ang_to_mw(coords_ang: np.ndarray, sqrt_m: np.ndarray) -> np.ndarray:
    return np.asarray(coords_ang, dtype=float).reshape(-1) * hr.ANG_TO_BOHR * sqrt_m


def _mw_to_ang(x_mw: np.ndarray, inv_sqrt_m: np.ndarray) -> np.ndarray:
    return (np.asarray(x_mw, dtype=float) * inv_sqrt_m * hr.BOHR_TO_ANG).reshape(-1, 3)


def _grad_to_mw(grad_ha_bohr: np.ndarray, inv_sqrt_m: np.ndarray) -> np.ndarray:
    return np.asarray(grad_ha_bohr, dtype=float).reshape(-1) * inv_sqrt_m


def _hess_to_mw(hess_ha_bohr2: np.ndarray, inv_sqrt_m: np.ndarray) -> np.ndarray:
    h2 = hr.hess_4d_to_2d(hess_ha_bohr2)
    hmw = (inv_sqrt_m[:, None] * h2) * inv_sqrt_m[None, :]
    return 0.5 * (hmw + hmw.T)


def _bond_list(symbols: Sequence[str], coords_ang: np.ndarray) -> List[str]:
    return [f"{a}-{b}" for a, b in hr.covalent_bond_signature(symbols, coords_ang)]


def _bond_dist_score(c1: Counter, c2: Counter) -> int:
    return sum(abs(c1[k] - c2[k]) for k in (set(c1.keys()) | set(c2.keys())))


def _key_distances_r11(symbols: Sequence[str], coords_ang: np.ndarray) -> Dict[str, float]:
    c = np.asarray(coords_ang, dtype=float)
    if list(symbols) != ["C", "O", "H", "H", "C", "N", "H"]:
        return {}
    pairs = [
        ("C0_C4", 0, 4),
        ("C0_O1", 0, 1),
        ("O1_H6", 1, 6),
        ("C4_H6", 4, 6),
        ("N5_H6", 5, 6),
        ("C4_N5", 4, 5),
        ("C0_H2", 0, 2),
        ("C0_H3", 0, 3),
        ("C4_H2", 4, 2),
    ]
    return {lbl: round(float(np.linalg.norm(c[i] - c[j])), 4) for lbl, i, j in pairs}


def _key_distances_r08(symbols: Sequence[str], coords_ang: np.ndarray) -> Dict[str, float]:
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


def _key_dist_fn(rxn_id: str):
    return _key_distances_r11 if "R11" in rxn_id else _key_distances_r08


def _interfrag_max_min_dist(symbols: Sequence[str], coords_ang: np.ndarray) -> float:
    """Largest distance from a fragment to the rest (simple connectivity BFS proxy)."""
    c = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    if n <= 1:
        return 0.0
    # Build connected components using covalent cutoff 1.35 * sum(radii)
    from ase.data import atomic_numbers, covalent_radii
    rad = [float(covalent_radii[atomic_numbers[s]]) for s in symbols]
    adj = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(c[i] - c[j]))
            if d <= 1.35 * (rad[i] + rad[j]):
                adj[i][j] = adj[j][i] = True
    comps: List[List[int]] = []
    seen = [False] * n
    for i in range(n):
        if seen[i]:
            continue
        stack = [i]
        comp = []
        seen[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(n):
                if adj[u][v] and not seen[v]:
                    seen[v] = True
                    stack.append(v)
        comps.append(comp)
    if len(comps) <= 1:
        return 0.0
    worst = 0.0
    for idx_a, ca in enumerate(comps):
        best_to_other = float("inf")
        for idx_b, cb in enumerate(comps):
            if idx_a == idx_b:
                continue
            for ia in ca:
                for ib in cb:
                    d = float(np.linalg.norm(c[ia] - c[ib]))
                    if d < best_to_other:
                        best_to_other = d
        worst = max(worst, best_to_other)
    return worst


# ---------------------------------------------------------------------------
# Fast DM-cached ASE Minimum Optimizer (N_imag = 0 Analytical Hessian)
# ---------------------------------------------------------------------------
class _DMCachedPySCFCalc(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        symbols: Sequence[str],
        charge: int,
        spin: int,
        basis: str = OPT_BASIS,
        eps: float = EPS_298,
        grid_level: int = OPT_GRID,
        lebedev_order: int = LEB_ORDER,
        conv_tol: float = CONV_FINAL,
        dm0: Any = None,
    ):
        super().__init__()
        self.symbols = list(symbols)
        self.charge = int(charge)
        self.spin = int(spin)
        self.basis = basis
        self.eps = float(eps)
        self.grid_level = int(grid_level)
        self.lebedev_order = int(lebedev_order)
        self.conv_tol = float(conv_tol)
        self.dm0 = dm0
        self.last_coords: Optional[np.ndarray] = None
        self.last_mf = None
        self.last_e_ha = 0.0
        self.last_grad = None
        self.n_calls = 0

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        coords = atoms.get_positions().copy()
        use_dm = self.dm0
        if self.last_coords is not None and float(np.max(np.linalg.norm(coords - self.last_coords, axis=1))) > 0.35:
            use_dm = None
        with isolated_env():
            try:
                e_ha, grad, mf = hr.compute_energy_grad(
                    self.symbols, coords, xc=XC, basis=self.basis,
                    charge=self.charge, spin=self.spin,
                    solvent_model=SOLVENT_MODEL, eps=self.eps,
                    conv_tol=self.conv_tol, grid_level=self.grid_level,
                    lebedev_order=self.lebedev_order, dm0=use_dm,
                )
            except RuntimeError:
                e_ha, grad, mf = hr.compute_energy_grad(
                    self.symbols, coords, xc=XC, basis=self.basis,
                    charge=self.charge, spin=self.spin,
                    solvent_model=SOLVENT_MODEL, eps=self.eps,
                    conv_tol=self.conv_tol, grid_level=self.grid_level,
                    lebedev_order=self.lebedev_order, dm0=None,
                )
        self.dm0 = mf.make_rdm1()
        self.last_coords = coords
        self.last_mf = mf
        self.last_e_ha = float(e_ha)
        self.last_grad = grad
        self.n_calls += 1
        self.results["energy"] = float(e_ha) * hr.HA_TO_EV
        self.results["forces"] = -np.asarray(grad, dtype=float) * hr.HA_PER_BOHR_TO_EV_PER_ANG


def relax_minimum_dm0(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int = 0,
    spin: int = 0,
    fmax_eV_A: float = 0.008,
    max_steps: int = 80,
    maxstep_A: float = 0.12,
    dm0: Any = None,
    label: str = "min",
    retry_on_imag: bool = True,
) -> Dict[str, Any]:
    """Optimize minimum reusing converged density matrices, then verify N_imag=0 analytically."""
    t0 = time.time()
    cur_coords = np.asarray(coords_ang, dtype=float).copy()
    cur_coords = cur_coords - r4.center_of_mass_ang(symbols, cur_coords)
    n_steps_total = 0
    n_scf_calls = 0
    cur_dm0 = dm0
    converged = False
    ha = None
    hess = None
    mf_final = None
    e_ha = 0.0
    grad = np.zeros_like(cur_coords)

    for attempt in range(2 if retry_on_imag else 1):
        atoms = Atoms(symbols=list(symbols), positions=cur_coords)
        calc = _DMCachedPySCFCalc(
            symbols, charge=charge, spin=spin, basis=OPT_BASIS, eps=EPS_298,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=CONV_FINAL, dm0=cur_dm0,
        )
        atoms.calc = calc
        opt = BFGS(atoms, logfile=None, maxstep=maxstep_A)
        fmax_use = fmax_eV_A if attempt == 0 else min(fmax_eV_A, 0.004)
        converged = bool(opt.run(fmax=fmax_use, steps=max_steps))
        n_steps_total += int(opt.nsteps)
        n_scf_calls += int(calc.n_calls)
        cur_coords = atoms.get_positions().copy()
        cur_coords = cur_coords - r4.center_of_mass_ang(symbols, cur_coords)
        cur_dm0 = calc.dm0
        mf_final = calc.last_mf
        e_ha = calc.last_e_ha
        grad = calc.last_grad
        max_f, _ = _forces_metrics(grad)
        _log(
            f"  [relax {label} att={attempt}] conv={converged} steps={opt.nsteps} "
            f"scf={calc.n_calls} E={e_ha:.6f} max_f={max_f:.4f} eV/A; running exact Hessian..."
        )
        with isolated_env():
            e_ha, grad, hess, mf_final = hr.compute_analytical_hessian(
                symbols, cur_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_FINAL,
                grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
                mf=mf_final if (attempt == 0 and np.max(np.linalg.norm(cur_coords - calc.last_coords, axis=1)) < 1e-6) else None,
                dm0=cur_dm0,
            )
        cur_dm0 = mf_final.make_rdm1()
        ha = hr.harmonic_analysis(symbols, cur_coords, hess)
        _log(
            f"  [relax {label} att={attempt}] HESS N_imag={ha['n_imag']} "
            f"nu0={ha['freqs_cm1'][0]:.2f} cm^-1"
        )
        if ha["n_imag"] == 0:
            break
        if attempt == 0 and retry_on_imag:
            mode0 = ha["modes_cart"][:, 0].reshape(-1, 3)
            max_disp = float(np.max(np.linalg.norm(mode0, axis=1)))
            cur_coords = cur_coords + mode0 * (0.08 / max(max_disp, 1e-8))
            cur_coords = cur_coords - r4.center_of_mass_ang(symbols, cur_coords)

    max_f, rms_f = _forces_metrics(grad)
    dip_mag, dip_vec = r4.com_dipole_debye(mf_final, symbols, cur_coords)
    res = {
        "label": label,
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
        "converged": bool(converged),
        "n_steps": int(n_steps_total),
        "n_scf_calls": int(n_scf_calls),
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_debye": dip_mag,
        "dipole_com_debye": dip_mag,
        "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass",
        "hessian_ha_bohr2": hr.hess_4d_to_2d(hess),
        "freqs_cm1": ha["freqs_cm1"],
        "n_imag": int(ha["n_imag"]),
        "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "wall_s": round(time.time() - t0, 2),
        "_dm0": cur_dm0,
    }
    return res


# ---------------------------------------------------------------------------
# True Mass-Weighted Gonzalez-Schlegel 2nd-Order (GS2) IRC Integrator
# ---------------------------------------------------------------------------
def _gs2_sphere_step(
    symbols: Sequence[str],
    x_cur: np.ndarray,
    x_star: np.ndarray,
    g_cur_mw: np.ndarray,
    H_mw: np.ndarray,
    radius: float,
    t_dir: np.ndarray,
    masses: np.ndarray,
    inv_sqrt_m: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """
    Solve exact constrained GS2 quadratic step on hypersphere ||x - x_star|| = radius
    inside the Eckart-projected vibrational subspace, returning (x_new, lam, perp_grad_norm).
    """
    coords_cur = _mw_to_ang(x_cur, inv_sqrt_m)
    Q, _, _ = hr.build_eckart_tr_basis(coords_cur, masses)
    n_tr = Q.shape[1]
    n3 = len(x_cur)
    P = np.eye(n3) - Q @ Q.T

    p_v = P @ (x_cur - x_star)
    p_norm = float(np.linalg.norm(p_v))
    if p_norm > 1e-12:
        p_v = p_v * (radius / p_norm)
    g_v = P @ g_cur_mw

    # Measure current perpendicular gradient on the sphere
    g_perp = g_v - (float(np.dot(g_v, p_v)) / max(radius * radius, 1e-24)) * p_v
    perp_norm = float(np.linalg.norm(g_perp))

    H_v = 0.5 * (P @ H_mw @ P + (P @ H_mw @ P).T)
    evals, evecs = np.linalg.eigh(H_v)
    tr_ov = np.sum((Q.T @ evecs) ** 2, axis=0)
    tr_idx = set(int(i) for i in np.argsort(tr_ov)[-n_tr:])
    vib_idx = [i for i in range(n3) if i not in tr_idx]
    h_u = evals[vib_idx]
    U = evecs[:, vib_idx]

    g_prime_v = g_v - H_v @ p_v
    g_u = U.T @ g_prime_v
    g2 = g_u ** 2

    h_min = float(h_u[0])
    # Solve sum_i g2[i] / (h_u[i] - lam)^2 = radius^2 for lam < h_min
    lam = h_min - 1.0
    if float(np.sum(g2)) > 1e-24:
        def f_sec(lv: float) -> float:
            d = h_u - lv
            return float(np.sum(g2 / (d * d)) - radius * radius)

        # Find upper bound just below h_min where f_sec > 0
        eps_hi = 1e-7
        while eps_hi < 1e-1 and f_sec(h_min - eps_hi) <= 0.0:
            eps_hi *= 0.1
        # Check degenerate hard case where g_u[0] ~ 0
        if f_sec(h_min - eps_hi) <= 0.0:
            lam = h_min
            d_rest = h_u[1:] - lam
            p_rest = -g_u[1:] / np.maximum(d_rest, 1e-12)
            rem2 = max(0.0, radius * radius - float(np.sum(p_rest ** 2)))
            p0_sign = 1.0 if float(np.dot(p_v, U[:, 0])) >= 0.0 else -1.0
            p_new_u = np.concatenate([[p0_sign * math.sqrt(rem2)], p_rest])
        else:
            lam_hi = h_min - eps_hi
            step_lo = max(1.0, float(np.linalg.norm(g_u)) / max(radius, 1e-8))
            lam_lo = h_min - step_lo
            for _ in range(60):
                if f_sec(lam_lo) < 0.0:
                    break
                step_lo *= 2.5
                lam_lo = h_min - step_lo
            if f_sec(lam_lo) < 0.0:
                lam = float(optimize.brentq(f_sec, lam_lo, lam_hi, xtol=1e-12, rtol=1e-12, maxiter=200))
            else:
                lam = lam_lo
            p_new_u = -g_u / (h_u - lam)
        p_new_v = U @ p_new_u
    else:
        p_new_v = p_v.copy()

    # Re-normalize strictly onto sphere radius
    pn = float(np.linalg.norm(p_new_v))
    if pn > 1e-12:
        p_new_v = p_new_v * (radius / pn)

    # Guard against jumping backward onto x_k or taking too huge a chord in negative curvature
    t_v = P @ t_dir
    tn = float(np.linalg.norm(t_v))
    if tn > 1e-12:
        t_v = t_v / tn
    if float(np.dot(p_new_v, t_v)) < 0.15 * radius and float(np.linalg.norm(g_perp)) > 1e-12:
        # Safe perpendicular steepest descent on the sphere
        alpha = min(0.45 * radius / float(np.linalg.norm(g_perp)), 2.0)
        p_try = p_v - alpha * g_perp
        p_new_v = p_try * (radius / max(float(np.linalg.norm(p_try)), 1e-12))

    chord = p_new_v - p_v
    chord_len = float(np.linalg.norm(chord))
    max_chord = 0.75 * radius
    if chord_len > max_chord:
        p_try = p_v + chord * (max_chord / chord_len)
        p_new_v = p_try * (radius / max(float(np.linalg.norm(p_try)), 1e-12))

    x_new = x_star + p_new_v
    return x_new, float(lam), perp_norm


def _save_irc_checkpoint(
    rxn_id: str,
    json_path: Path,
    pkl_path: Path,
    state: Dict[str, Any],
) -> None:
    """Persist both human-readable JSON (per-step progress) and binary PKL (exact dm0/H_mw resume)."""
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    EXP22_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    json_state = {
        "schema_version": "1.0",
        "rxn_id": rxn_id,
        "method": f"GS2 mass-weighted IRC | DF-{XC}/{OPT_BASIS} ({AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEB_ORDER}, g={OPT_GRID})",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "symbols": state["symbols"],
        "charge": state["charge"],
        "spin": state["spin"],
        "ts_energy_ha": state["ts_energy_ha"],
        "ts_imag_freq_cm1": state["ts_imag_freq_cm1"],
        "ts_imag_mode_cart": [round(float(v), 7) for v in state["ts_imag_mode_cart"]],
        "ts_imag_mode_mw": [round(float(v), 7) for v in state["ts_imag_mode_mw"]],
        "branches": {},
    }
    for br_name in ("plus", "minus"):
        br = state["branches"][br_name]
        json_state["branches"][br_name] = {
            "status": br["status"],
            "converged_valley_handoff": bool(br["converged_valley_handoff"]),
            "stop_reason": br["stop_reason"],
            "n_macro_steps": len(br["steps"]) - 1 if len(br["steps"]) > 0 else 0,
            "n_scf_evals": int(br["n_scf_evals"]),
            "s_current_mw": round(float(br["s_current_mw"]), 5),
            "steps": br["steps"],
        }

    tmp_j = json_path.with_suffix(".json.tmp")
    with open(tmp_j, "w", encoding="utf-8") as fj:
        json.dump(json_state, fj, indent=2)
    os.replace(tmp_j, json_path)

    tmp_p = pkl_path.with_suffix(".pkl.tmp")
    with open(tmp_p, "wb") as fp:
        pickle.dump(state, fp)
    os.replace(tmp_p, pkl_path)


def run_gs2_irc_bidirectional(
    rxn_id: str,
    ts_res: Dict[str, Any],
    json_path: Path,
    pkl_path: Path,
    s_init_mw: float,
    s_min_mw: float = 0.05,
    s_max_mw: float = 0.45,
    max_steps_per_branch: int = 28,
    max_micro: int = 2,
    perp_tol_mw: float = 0.0025,
    deadline_epoch: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Run bidirectional mass-weighted Gonzalez-Schlegel (GS2) IRC with per-step checkpointing
    and automatic resumption.
    """
    symbols = list(ts_res["symbols"])
    charge = int(ts_res["charge"])
    spin = int(ts_res["spin"])
    masses, sqrt_m, inv_sqrt_m = _mass_vectors(symbols)
    ts_coords = np.asarray(ts_res["coords_ang"], dtype=float).copy()
    ts_coords = ts_coords - r4.center_of_mass_ang(symbols, ts_coords)
    ts_e_ha = float(ts_res["energy_ha"])
    ts_H_mw = _hess_to_mw(ts_res["hessian_ha_bohr2"], inv_sqrt_m)
    v_mw = np.asarray(ts_res["imag_mode_mw"], dtype=float).copy()
    v_mw = v_mw / max(float(np.linalg.norm(v_mw)), 1e-12)
    v_cart = np.asarray(ts_res["imag_mode_cart"], dtype=float).copy()
    ts_dm0 = ts_res.get("_dm0")
    kdist_fn = _key_dist_fn(rxn_id)

    # Check if resumable checkpoint matches exact TS energy & symbols
    if pkl_path.exists():
        with open(pkl_path, "rb") as fp:
            state = pickle.load(fp)
        if state.get("symbols") == symbols and abs(float(state.get("ts_energy_ha", 0.0)) - ts_e_ha) < 1e-5:
            _log(
                f"[{rxn_id} GS2] RESUMED checkpoint | plus={state['branches']['plus']['status']} "
                f"({len(state['branches']['plus']['steps']) - 1} steps) | "
                f"minus={state['branches']['minus']['status']} ({len(state['branches']['minus']['steps']) - 1} steps)"
            )
        else:
            state = None
    else:
        state = None

    if state is None:
        x_ts = _ang_to_mw(ts_coords, sqrt_m)
        ts_bonds = _bond_list(symbols, ts_coords)
        ts_step_rec = {
            "step": 0,
            "s_cum_mw": 0.0,
            "step_size_mw": 0.0,
            "energy_ha": round(ts_e_ha, 8),
            "rel_TS_kcal_mol": 0.0,
            "dE_step_kcal_mol": 0.0,
            "max_force_eV_A": round(float(ts_res["max_force_eV_A"]), 5),
            "rms_force_eV_A": round(float(ts_res["rms_force_eV_A"]), 5),
            "g_mw_norm": 0.0,
            "perp_grad_mw": 0.0,
            "cos_theta": None,
            "n_micro": 0,
            "bonds": ts_bonds,
            "key_distances_A": kdist_fn(symbols, ts_coords),
            "coords_ang": [[round(float(v), 6) for v in row] for row in ts_coords],
        }
        state = {
            "rxn_id": rxn_id,
            "symbols": symbols,
            "charge": charge,
            "spin": spin,
            "ts_energy_ha": ts_e_ha,
            "ts_imag_freq_cm1": float(ts_res["imag_freq_cm1"]),
            "ts_imag_mode_cart": v_cart,
            "ts_imag_mode_mw": v_mw,
            "branches": {},
        }
        for br_name, sign in (("plus", +1.0), ("minus", -1.0)):
            state["branches"][br_name] = {
                "sign": sign,
                "status": "pending",
                "converged_valley_handoff": False,
                "stop_reason": "",
                "s_current_mw": float(s_init_mw),
                "s_cum_mw": 0.0,
                "n_scf_evals": 0,
                "x_cur": x_ts.copy(),
                "e_cur": ts_e_ha,
                "g_cur_mw": np.zeros_like(x_ts),
                "prev_disp_mw": None,
                "H_mw": ts_H_mw.copy(),
                "dm0": ts_dm0,
                "steps": [dict(ts_step_rec)],
            }
        _save_irc_checkpoint(rxn_id, json_path, pkl_path, state)

    def _eval_point(x_mw: np.ndarray, dm_guess: Any) -> Tuple[float, np.ndarray, Any, float]:
        coords_ang = _mw_to_ang(x_mw, inv_sqrt_m)
        with isolated_env():
            try:
                e_val, g_cart, mf_val = hr.compute_energy_grad(
                    symbols, coords_ang, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_OPT,
                    grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm_guess,
                )
            except RuntimeError:
                e_val, g_cart, mf_val = hr.compute_energy_grad(
                    symbols, coords_ang, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_OPT,
                    grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=None,
                )
        g_mw = _grad_to_mw(g_cart, inv_sqrt_m)
        max_f, _ = _forces_metrics(g_cart)
        return float(e_val), g_mw, mf_val.make_rdm1(), max_f

    for br_name in ("plus", "minus"):
        br = state["branches"][br_name]
        if br["status"] == "done":
            _log(f"[{rxn_id} GS2 {br_name}] already done ({len(br['steps']) - 1} steps, stop={br['stop_reason']})")
            continue

        br["status"] = "running"
        _log(
            f"[{rxn_id} GS2 {br_name}] START/RESUME step={len(br['steps']) - 1} "
            f"s_cur={br['s_current_mw']:.3f} E_rel={(br['e_cur'] - ts_e_ha) * hr.HA_TO_KCAL_MOL:+.2f} kcal/mol"
        )
        while (len(br["steps"]) - 1) < max_steps_per_branch:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                br["status"] = "budget_paused"
                br["stop_reason"] = "wall_clock_budget_paused"
                _save_irc_checkpoint(rxn_id, json_path, pkl_path, state)
                _log(f"[{rxn_id} GS2 {br_name}] PAUSED at wall-clock budget (step={len(br['steps']) - 1})")
                break

            step_idx = len(br["steps"])  # 1-based macro-step index
            x_k = br["x_cur"]
            e_k = float(br["e_cur"])
            g_k = br["g_cur_mw"]
            H_k = br["H_mw"]
            dm_k = br["dm0"]
            s_try = float(br["s_current_mw"])

            # Tangent direction in mass-weighted coordinates (Eckart projected)
            coords_k = _mw_to_ang(x_k, inv_sqrt_m)
            Q_k, _, _ = hr.build_eckart_tr_basis(coords_k, masses)
            P_k = np.eye(len(x_k)) - Q_k @ Q_k.T
            if step_idx == 1:
                t_k = P_k @ (br["sign"] * v_mw)
            else:
                gv_k = P_k @ g_k
                gn_k = float(np.linalg.norm(gv_k))
                if gn_k < 1e-8:
                    br["status"] = "done"
                    br["converged_valley_handoff"] = True
                    br["stop_reason"] = "gradient_near_zero"
                    _save_irc_checkpoint(rxn_id, json_path, pkl_path, state)
                    break
                t_k = -gv_k / gn_k
            t_norm = float(np.linalg.norm(t_k))
            if t_norm < 1e-12:
                br["status"] = "done"
                br["converged_valley_handoff"] = True
                br["stop_reason"] = "tangent_vanished"
                _save_irc_checkpoint(rxn_id, json_path, pkl_path, state)
                break
            t_k = t_k / t_norm

            accepted = False
            best_cand = None
            while s_try >= s_min_mw - 1e-9:
                r = 0.5 * s_try
                x_star = x_k + r * t_k
                # Predictor on sphere opposite x_k
                x_m = x_star + r * t_k
                dm_m = dm_k
                H_work = H_k.copy()
                x_prev_eval = x_k
                g_prev_eval = g_k
                perp_last = 0.0
                e_m = e_k
                g_m = g_k
                max_f_m = 0.0
                n_mic_used = 0
                # Allow 3 micro-iterations near the saddle crest where curvature rotates fast
                mic_lim = max_micro + 1 if step_idx <= 3 else max_micro
                for m in range(mic_lim):
                    e_m, g_m, dm_m, max_f_m = _eval_point(x_m, dm_m)
                    br["n_scf_evals"] += 1
                    n_mic_used += 1
                    # Bofill update using latest evaluation displacement (skip TS step 1 mic 0 if g_k=0? Still informative!)
                    dx_ev = x_m - x_prev_eval
                    dg_ev = g_m - g_prev_eval
                    if float(np.linalg.norm(dx_ev)) > 1e-4 and float(np.linalg.norm(dg_ev)) > 1e-6:
                        H_work = hr.bofill_hessian_update(H_work, dx_ev, dg_ev)
                    x_prev_eval = x_m
                    g_prev_eval = g_m

                    x_next, _lam, perp_last = _gs2_sphere_step(
                        symbols, x_m, x_star, g_m, H_work, r, t_k, masses, inv_sqrt_m,
                    )
                    if m >= 1 and perp_last <= perp_tol_mw:
                        break
                    if m == mic_lim - 1:
                        break
                    # Check if predictor step already satisfies sphere optimality tightly
                    if m == 0 and perp_last <= 0.5 * perp_tol_mw and e_m < e_k:
                        break
                    x_m = x_next

                # Accept strictly downhill step (allow tiny 1e-5 Ha PCM grid ripple only near valley floor)
                dE_ha = e_m - e_k
                cand = (x_m, e_m, g_m, dm_m, H_work, max_f_m, perp_last, n_mic_used, s_try)
                if best_cand is None or e_m < best_cand[1]:
                    best_cand = cand
                if dE_ha <= 0.0 or (max_f_m <= 0.06 and dE_ha <= 2e-5):
                    accepted = True
                    break
                # Energy went up -> halve step size and retry from x_k
                _log(
                    f"  [{rxn_id} GS2 {br_name}#{step_idx}] dE={dE_ha * hr.HA_TO_KCAL_MOL:+.3f} kcal/mol "
                    f"at s={s_try:.3f}; halving step"
                )
                s_try = 0.5 * s_try
                if s_try < s_min_mw - 1e-9:
                    break

            if not accepted:
                # Valley floor reached (even s_min could not descend further beyond PCM grid ripple)
                br["status"] = "done"
                br["converged_valley_handoff"] = True
                br["stop_reason"] = f"valley_floor_nondecreasing_at_smin_{s_min_mw:.2f}"
                if best_cand is not None and best_cand[1] < e_k:
                    # Keep slight downhill candidate if it existed
                    x_m, e_m, g_m, dm_m, H_work, max_f_m, perp_last, n_mic_used, s_used = best_cand
                    br["x_cur"], br["e_cur"], br["g_cur_mw"], br["dm0"], br["H_mw"] = x_m, e_m, g_m, dm_m, H_work
                _save_irc_checkpoint(rxn_id, json_path, pkl_path, state)
                _log(
                    f"[{rxn_id} GS2 {br_name}] VALLEY FLOOR at step={step_idx - 1} "
                    f"E_rel={(br['e_cur'] - ts_e_ha) * hr.HA_TO_KCAL_MOL:+.2f} kcal/mol ({br['stop_reason']})"
                )
                break

            x_new, e_new, g_new, dm_new, H_new, max_f_new, perp_new, n_mic, s_used = cand
            disp_mw = x_new - x_k
            disp_norm = float(np.linalg.norm(disp_mw))
            cos_th = None
            if br["prev_disp_mw"] is not None:
                pn = float(np.linalg.norm(br["prev_disp_mw"]))
                if pn > 1e-10 and disp_norm > 1e-10:
                    cos_th = float(np.dot(disp_mw, br["prev_disp_mw"]) / (disp_norm * pn))

            dE_step_kcal = (e_new - e_k) * hr.HA_TO_KCAL_MOL
            rel_ts_kcal = (e_new - ts_e_ha) * hr.HA_TO_KCAL_MOL
            coords_new = _mw_to_ang(x_new, inv_sqrt_m)
            # Re-center coords for logging only (keep x_cur in consistent Eckart frame)
            coords_disp = coords_new - r4.center_of_mass_ang(symbols, coords_new)
            _, rms_f_new = _forces_metrics(g_new.reshape(-1, 3) / inv_sqrt_m.reshape(-1, 3))
            bonds_new = _bond_list(symbols, coords_disp)

            br["x_cur"] = x_new
            br["e_cur"] = e_new
            br["g_cur_mw"] = g_new
            br["dm0"] = dm_new
            br["H_mw"] = H_new
            br["prev_disp_mw"] = disp_mw
            br["s_cum_mw"] += disp_norm

            # Adaptive step sizing
            if cos_th is not None and cos_th > 0.85 and max_f_new > 0.15:
                s_next = min(s_max_mw, s_used * 1.25)
            elif cos_th is not None and cos_th < 0.2:
                s_next = max(s_min_mw, s_used * 0.70)
            else:
                s_next = min(s_max_mw, max(s_min_mw, s_used))
            br["s_current_mw"] = s_next

            step_rec = {
                "step": step_idx,
                "s_cum_mw": round(float(br["s_cum_mw"]), 5),
                "step_size_mw": round(float(s_used), 4),
                "energy_ha": round(float(e_new), 8),
                "rel_TS_kcal_mol": round(float(rel_ts_kcal), 4),
                "dE_step_kcal_mol": round(float(dE_step_kcal), 4),
                "max_force_eV_A": round(float(max_f_new), 5),
                "rms_force_eV_A": round(float(rms_f_new), 5),
                "g_mw_norm": round(float(np.linalg.norm(g_new)), 6),
                "perp_grad_mw": round(float(perp_new), 6),
                "cos_theta": round(float(cos_th), 4) if cos_th is not None else None,
                "n_micro": int(n_mic),
                "bonds": bonds_new,
                "key_distances_A": kdist_fn(symbols, coords_disp),
                "coords_ang": [[round(float(v), 6) for v in row] for row in coords_disp],
            }
            br["steps"].append(step_rec)
            _save_irc_checkpoint(rxn_id, json_path, pkl_path, state)

            _log(
                f"  [{rxn_id} GS2 {br_name}#{step_idx}] s={s_used:.3f} scf={n_mic} "
                f"E_rel={rel_ts_kcal:+.2f} dE={dE_step_kcal:+.2f} maxF={max_f_new:.4f} "
                f"g_perp={perp_new:.4f} cos={f'{cos_th:.2f}' if cos_th is not None else 'N/A'}"
            )

            # Check stopping criteria (gradient settled into valley)
            inter_sep = _interfrag_max_min_dist(symbols, coords_disp)
            if max_f_new <= 0.055 and step_idx >= 4:
                br["status"] = "done"
                br["converged_valley_handoff"] = True
                br["stop_reason"] = f"grad_settled_maxF_{max_f_new:.4f}_eV_A"
            elif abs(dE_step_kcal) < 0.06 and max_f_new <= 0.12 and step_idx >= 6:
                br["status"] = "done"
                br["converged_valley_handoff"] = True
                br["stop_reason"] = f"energy_flat_dE_{dE_step_kcal:.3f}_maxF_{max_f_new:.4f}"
            elif cos_th is not None and cos_th < -0.5 and step_idx >= 4:
                br["status"] = "done"
                br["converged_valley_handoff"] = True
                br["stop_reason"] = f"direction_reversal_cos_{cos_th:.2f}"
            elif inter_sep > 5.0 and max_f_new < 0.10 and step_idx >= 5:
                br["status"] = "done"
                br["converged_valley_handoff"] = True
                br["stop_reason"] = f"separated_fragments_{inter_sep:.2f}_A"
            if br["status"] == "done":
                _save_irc_checkpoint(rxn_id, json_path, pkl_path, state)
                _log(
                    f"[{rxn_id} GS2 {br_name}] CONVERGED handoff at step={step_idx} "
                    f"E_rel={rel_ts_kcal:+.2f} kcal/mol ({br['stop_reason']})"
                )
                break

        if br["status"] == "running" and (len(br["steps"]) - 1) >= max_steps_per_branch:
            br["status"] = "done"
            br["converged_valley_handoff"] = bool(br["steps"][-1]["max_force_eV_A"] <= 0.25)
            br["stop_reason"] = f"max_steps_{max_steps_per_branch}_reached"
            _save_irc_checkpoint(rxn_id, json_path, pkl_path, state)
            _log(
                f"[{rxn_id} GS2 {br_name}] HIT max_steps={max_steps_per_branch} "
                f"maxF={br['steps'][-1]['max_force_eV_A']:.4f} eV/A handoff={br['converged_valley_handoff']}"
            )

    return state


# ---------------------------------------------------------------------------
# TS Re-Verification (plus optional brief P-RFO tighten if maxF > 0.0175)
# ---------------------------------------------------------------------------
def load_xyz_from_s3_json(path: Path, ts_key: Optional[str] = None) -> Tuple[List[str], np.ndarray, int, int]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if ts_key is not None:
        node = data["transition_states"][ts_key]["ts"]
    else:
        node = data["ts"]
    return list(node["symbols"]), np.asarray(node["coords_ang"], dtype=float), int(node["charge"]), int(node["spin"])


def verify_ts_saddle(
    rxn_id: str,
    symbols: Sequence[str],
    init_coords: np.ndarray,
    charge: int,
    spin: int,
    tighten_if_gt_eV_A: Optional[float] = None,
    max_tighten_steps: int = 3,
    accept_max_f_eV_A: float = 0.030,
) -> Dict[str, Any]:
    """Verify exact analytical Hessian on TS geometry (N_imag=1, nu* <= -50 cm^-1)."""
    pkl_path = EXP22_CKPT_DIR / f"{rxn_id}_ts_verified.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            res = pickle.load(f)
        _log(
            f"[{rxn_id} TS] cached verified={res['ts_verified']} E={res['energy_ha']:.6f} "
            f"N_imag={res['n_imag']} nu*={res['imag_freq_cm1']:.2f} maxF={res['max_force_eV_A']:.5f} eV/A"
        )
        return res

    t0 = time.time()
    cur_coords = np.asarray(init_coords, dtype=float).copy()
    cur_coords = cur_coords - r4.center_of_mass_ang(symbols, cur_coords)
    masses = hr.get_masses_amu(symbols)
    _log(f"[{rxn_id} TS] running exact DF-{XC}/{OPT_BASIS} IEF-PCM(eps={EPS_298}, g={OPT_GRID}, l={LEB_ORDER}) analytical Hessian...")
    with isolated_env():
        e_ha, grad, hess, mf = hr.compute_analytical_hessian(
            symbols, cur_coords, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
            solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_FINAL,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER,
        )
    dm0 = mf.make_rdm1()
    H_2d = hr.hess_4d_to_2d(hess)
    ha = hr.harmonic_analysis(symbols, cur_coords, H_2d, masses_amu=masses)
    max_f, rms_f = _forces_metrics(grad)
    _log(
        f"[{rxn_id} TS] initial check E={e_ha:.6f} N_imag={ha['n_imag']} "
        f"nu*={ha['freqs_cm1'][0]:.2f} cm^-1 maxF={max_f:.5f} rmsF={rms_f:.5f} eV/A"
    )

    n_tighten = 0
    if (
        tighten_if_gt_eV_A is not None
        and max_f > tighten_if_gt_eV_A
        and ha["n_imag"] == 1
        and float(ha["freqs_cm1"][0]) <= -50.0
    ):
        _log(f"[{rxn_id} TS] maxF={max_f:.5f} > {tighten_if_gt_eV_A:.4f}; running up to {max_tighten_steps} brief P-RFO tighten steps...")
        best_pack = (cur_coords.copy(), e_ha, grad.copy(), H_2d.copy(), dm0, mf, ha, max_f, rms_f)
        mode_mw = ha["modes_mw"][:, 0]
        trust_A = 0.015
        c_try, e_try, g_try, H_try, dm_try = cur_coords.copy(), e_ha, grad.copy(), H_2d.copy(), dm0
        with isolated_env():
            for st in range(max_tighten_steps):
                dx_ang, chosen_mode, _k, _ov, _nn = hr.prfo_step(
                    symbols, c_try, g_try, H_try, masses, prev_mode_mw=mode_mw, max_step_A=trust_A,
                )
                if float(np.max(np.linalg.norm(dx_ang, axis=1))) < 1e-5:
                    break
                c_next = c_try + dx_ang
                c_next = c_next - r4.center_of_mass_ang(symbols, c_next)
                e_next, g_next, mf_next = hr.compute_energy_grad(
                    symbols, c_next, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_FINAL,
                    grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm_try,
                )
                mf_f, rms_n = _forces_metrics(g_next)
                _log(f"  [{rxn_id} tighten#{st+1}] E={e_next:.6f} maxF={mf_f:.5f} rmsF={rms_n:.5f}")
                if abs(e_next - e_try) > 0.004 or mf_f > max(0.08, 2.0 * max_f):
                    trust_A *= 0.5
                    continue
                dx_b = (c_next - c_try).reshape(-1) * hr.ANG_TO_BOHR
                dg_b = (g_next - g_try).reshape(-1)
                H_try = hr.bofill_hessian_update(H_try, dx_b, dg_b)
                c_try, e_try, g_try, dm_try, mode_mw = c_next, e_next, g_next, mf_next.make_rdm1(), chosen_mode
                n_tighten += 1
                if mf_f <= 0.008:
                    break
        # Re-verify tightened point only if force improved
        mf_check, _ = _forces_metrics(g_try)
        if mf_check < max_f * 0.95:
            _log(f"[{rxn_id} TS] force improved {max_f:.5f} -> {mf_check:.5f} eV/A; verifying exact Hessian...")
            with isolated_env():
                e_n, g_n, hess_n, mf_n = hr.compute_analytical_hessian(
                    symbols, c_try, xc=XC, basis=OPT_BASIS, charge=charge, spin=spin,
                    solvent_model=SOLVENT_MODEL, eps=EPS_298, conv_tol=CONV_FINAL,
                    grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm_try,
                )
            H_n = hr.hess_4d_to_2d(hess_n)
            ha_n = hr.harmonic_analysis(symbols, c_try, H_n, masses_amu=masses)
            max_fn, rms_fn = _forces_metrics(g_n)
            if ha_n["n_imag"] == 1 and float(ha_n["freqs_cm1"][0]) <= -50.0 and max_fn <= accept_max_f_eV_A:
                cur_coords, e_ha, grad, H_2d, dm0, mf, ha, max_f, rms_f = (
                    c_try, e_n, g_n, H_n, mf_n.make_rdm1(), mf_n, ha_n, max_fn, rms_fn
                )
                _log(f"[{rxn_id} TS] accepted tightened saddle: nu*={ha['freqs_cm1'][0]:.2f} cm^-1 maxF={max_f:.5f} eV/A")
            else:
                _log(f"[{rxn_id} TS] keeping initial Sprint 3 saddle (tightened check N_imag={ha_n['n_imag']}, maxF={max_fn:.5f})")

    dip_mag, dip_vec = r4.com_dipole_debye(mf, symbols, cur_coords)
    imag_freq = float(ha["freqs_cm1"][0])
    imag_vec_mw = ha["modes_mw"][:, 0].reshape(len(symbols), 3)
    atom_contrib = np.sum(imag_vec_mw ** 2, axis=1)
    h_contrib = {int(i): float(atom_contrib[i]) for i, s in enumerate(symbols) if s == "H"}
    ts_verified = bool(ha["n_imag"] == 1 and imag_freq <= -50.0 and max_f <= accept_max_f_eV_A)

    res = {
        "label": f"exp22_{rxn_id}",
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
        "converged": bool(max_f <= accept_max_f_eV_A),
        "ts_verified": ts_verified,
        "n_steps": int(n_tighten),
        "max_force_eV_A": max_f,
        "rms_force_eV_A": rms_f,
        "dipole_debye": dip_mag,
        "dipole_com_debye": dip_mag,
        "dipole_com_vec_debye": dip_vec,
        "dipole_origin": "center_of_mass",
        "hessian_ha_bohr2": H_2d,
        "freqs_cm1": ha["freqs_cm1"],
        "imag_freq_cm1": imag_freq,
        "n_imag": int(ha["n_imag"]),
        "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "imag_mode_mw": ha["modes_mw"][:, 0],
        "imag_mode_cart": ha["modes_cart"][:, 0],
        "h_imag_participation": h_contrib,
        "is_linear": bool(ha["is_linear"]),
        "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "wall_s": round(time.time() - t0, 2),
        "_dm0": dm0,
    }
    EXP22_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    with open(pkl_path, "wb") as f:
        pickle.dump(res, f)
    _log(
        f"[{rxn_id} TS] DONE verified={ts_verified} E={e_ha:.6f} N_imag={res['n_imag']} "
        f"nu*={imag_freq:.2f} cm^-1 maxF={max_f:.5f} eV/A dip_COM={dip_mag:.3f}D ({res['wall_s']:.1f}s)"
    )
    return res


# ---------------------------------------------------------------------------
# Monomer Cache (matching grid=2/3, leb=17, def2-universal-jkfit)
# ---------------------------------------------------------------------------
def get_or_opt_monomer(name: str, seed_override: Optional[np.ndarray] = None, s3_seed_coords: Optional[np.ndarray] = None) -> Dict[str, Any]:
    safe = name.replace("=", "_").replace("(", "").replace(")", "").replace("-", "m")
    pkl_path = EXP22_CKPT_DIR / f"mon_{safe}_svp_tzvp.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            rec = pickle.load(f)
        _log(f"[mon {name}] cached E_svp={rec['opt']['energy_ha']:.6f} E_tzvp={rec['sp']['energy_ha']:.6f} N_imag={rec['opt']['n_imag']}")
        return rec

    spec = r4.MONOMER_DEFS[name]
    if seed_override is not None:
        init_coords = np.asarray(seed_override, dtype=float)
        seed_src = "irc_endpoint_coords"
    elif s3_seed_coords is not None:
        init_coords = np.asarray(s3_seed_coords, dtype=float)
        seed_src = "sprint3_ts_r08w1.json_coords"
    else:
        init_coords = np.asarray(spec["coords"], dtype=float)
        seed_src = "r4.MONOMER_DEFS_guess"

    opt = relax_minimum_dm0(
        spec["symbols"], init_coords, charge=spec["charge"], spin=spec["spin"],
        fmax_eV_A=0.006, max_steps=60, maxstep_A=0.12, label=f"exp22_mon_{safe}",
    )
    with isolated_env():
        sp_78 = r4.compute_sp(opt["symbols"], opt["coords_ang"], sp_basis=SP_BASIS, charge=spec["charge"], spin=spec["spin"], eps=EPS_298)
        sp_61 = r4.compute_sp(opt["symbols"], opt["coords_ang"], sp_basis=SP_BASIS, charge=spec["charge"], spin=spec["spin"], eps=EPS_353)
        tx = r4.native_pyscf_thermo_crosscheck(opt, T_K=298.15, P_atm=1.0, rot_sym=spec["sigma"])

    opt_clean = {k: v for k, v in opt.items() if k != "_dm0"}
    rec = {
        "name": name,
        "sigma": int(spec["sigma"]),
        "seed_source": seed_src,
        "opt": opt_clean,
        "sp": sp_78,
        "sp_eps60p9": sp_61,
        "native_thermo_crosscheck": tx,
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(rec, f)
    _log(
        f"[mon {name}] DONE E_svp={opt_clean['energy_ha']:.6f} E_tzvp_78={sp_78['energy_ha']:.6f} "
        f"E_tzvp_61={sp_61['energy_ha']:.6f} dEps={(sp_61['energy_ha'] - sp_78['energy_ha']) * hr.HA_TO_KCAL_MOL:+.4f} kcal/mol "
        f"N_imag={opt_clean['n_imag']} dip={opt_clean['dipole_com_debye']:.3f}D"
    )
    return rec


# ---------------------------------------------------------------------------
# Gas-Phase Boys-Bernardi 3-Body Counterpoise BSSE Check (TS_R08_w1)
# ---------------------------------------------------------------------------
def _gas_df_b3lyp_sp(
    label: str,
    atom_list: List[Tuple[str, Tuple[float, float, float]]],
    basis: str,
    charge: int = 0,
    spin: int = 0,
    grid_level: int = 3,
) -> Dict[str, Any]:
    t0 = time.time()
    mol = gto.Mole()
    mol.atom = atom_list
    mol.unit = "Angstrom"
    mol.basis = basis
    mol.charge = int(charge)
    mol.spin = int(spin)
    mol.symmetry = False
    mol.verbose = 0
    mol.build()

    mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf = mf.density_fit(auxbasis=AUXBASIS)
    mf.xc = XC
    mf.grids.level = int(grid_level)
    mf.conv_tol = 1e-10
    mf.max_cycle = 150
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        mf.level_shift = 0.2
        mf.damp = 0.25
        mf.max_cycle = 220
        mf.kernel()
        if mf.converged:
            mf.level_shift = 0.0
            mf.damp = 0.0
            mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"Gas DF-B3LYP/{basis} SP failed to converge for {label}")
    return {
        "label": label,
        "basis": basis,
        "nao": int(mol.nao),
        "nelectron": int(mol.nelectron),
        "energy_ha": float(mf.e_tot),
        "wall_s": round(time.time() - t0, 2),
    }


def run_boys_bernardi_bsse_r08w1(
    ts_symbols: Sequence[str],
    ts_coords_ang: np.ndarray,
    monomers: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Explicit 3-body Boys-Bernardi counterpoise BSSE check on TS_R08_w1 geometry:
      Fragment A (HCN):       indices [0, 1, 2], q=0, spin=0
      Fragment B (H2O_nuc):   indices [3, 4, 5], q=0, spin=0
      Fragment C (H2O_relay): indices [6, 7, 8], q=0, spin=0
    Evaluated strictly in gas phase at DF-B3LYP/def2-SVP and DF-B3LYP/def2-TZVP
    (auxbasis=def2-universal-jkfit, grid=3, symmetry=False).
    """
    pkl_path = EXP22_CKPT_DIR / "r08w1_bsse_cp.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            res = pickle.load(f)
        _log("[TS_R08_w1 BSSE] loaded cached counterpoise check.")
        return res

    t0 = time.time()
    coords = np.asarray(ts_coords_ang, dtype=float)
    frags = {
        "HCN": [0, 1, 2],
        "H2O_nuc": [3, 4, 5],
        "H2O_relay": [6, 7, 8],
    }
    mon_map = {"HCN": "HCN", "H2O_nuc": "H2O", "H2O_relay": "H2O"}
    all_idx = list(range(len(ts_symbols)))

    def _atoms(real_idx: List[int], ghost_idx: List[int]) -> List[Tuple[str, Tuple[float, float, float]]]:
        out: List[Tuple[str, Tuple[float, float, float]]] = []
        for i in real_idx:
            out.append((str(ts_symbols[i]), tuple(float(v) for v in coords[i])))
        for i in ghost_idx:
            out.append((f"X-{ts_symbols[i]}", tuple(float(v) for v in coords[i])))
        return out

    def _mon_atoms(m_name: str) -> List[Tuple[str, Tuple[float, float, float]]]:
        mo = monomers[m_name]["opt"]
        return [(str(s), tuple(float(v) for v in c)) for s, c in zip(mo["symbols"], mo["coords_ang"])]

    by_basis: Dict[str, Any] = {}
    for basis in (OPT_BASIS, SP_BASIS):
        _log(f"[TS_R08_w1 BSSE] running gas DF-{XC}/{basis} (grid=3, {AUXBASIS}) Boys-Bernardi 3-body CP...")
        e_abc = _gas_df_b3lyp_sp(f"TS_ABC_{basis}", _atoms(all_idx, []), basis=basis)
        frag_data: Dict[str, Any] = {}
        bsse_total_kcal = 0.0
        sum_e_bare = 0.0
        sum_e_ghost = 0.0
        sum_e_rel = 0.0
        sum_def_kcal = 0.0
        mon_rel_cache: Dict[str, Dict[str, Any]] = {}
        for mn in ("HCN", "H2O"):
            mon_rel_cache[mn] = _gas_df_b3lyp_sp(f"rel_{mn}_{basis}", _mon_atoms(mn), basis=basis)

        for fname, ridx in frags.items():
            gidx = [i for i in all_idx if i not in ridx]
            sp_bare = _gas_df_b3lyp_sp(f"{fname}_bare_{basis}", _atoms(ridx, []), basis=basis)
            sp_ghost = _gas_df_b3lyp_sp(f"{fname}_ghost_{basis}", _atoms(ridx, gidx), basis=basis)
            sp_rel = mon_rel_cache[mon_map[fname]]
            bsse_f = (sp_bare["energy_ha"] - sp_ghost["energy_ha"]) * hr.HA_TO_KCAL_MOL
            def_f = (sp_bare["energy_ha"] - sp_rel["energy_ha"]) * hr.HA_TO_KCAL_MOL
            bsse_total_kcal += bsse_f
            sum_e_bare += sp_bare["energy_ha"]
            sum_e_ghost += sp_ghost["energy_ha"]
            sum_e_rel += sp_rel["energy_ha"]
            sum_def_kcal += def_f
            frag_data[fname] = {
                "atom_indices": ridx,
                "E_frag_bare_TSgeom_ha": sp_bare["energy_ha"],
                "E_frag_ghost_TSgeom_ha": sp_ghost["energy_ha"],
                "E_monomer_relaxed_ha": sp_rel["energy_ha"],
                "nao_bare": sp_bare["nao"],
                "nao_ghost": sp_ghost["nao"],
                "bsse_fragment_kcal_mol": round(bsse_f, 4),
                "deformation_energy_kcal_mol": round(def_f, 4),
            }

        e_int_raw_kcal = (e_abc["energy_ha"] - sum_e_bare) * hr.HA_TO_KCAL_MOL
        e_int_cp_kcal = (e_abc["energy_ha"] - sum_e_ghost) * hr.HA_TO_KCAL_MOL
        dE_bar_raw_kcal = (e_abc["energy_ha"] - sum_e_rel) * hr.HA_TO_KCAL_MOL
        dE_bar_cp_kcal = dE_bar_raw_kcal + bsse_total_kcal
        by_basis[basis] = {
            "E_TS_supermolecule_gas_ha": e_abc["energy_ha"],
            "nao_supermolecule": e_abc["nao"],
            "fragments": frag_data,
            "E_int_raw_kcal_mol": round(e_int_raw_kcal, 4),
            "E_int_CP_corrected_kcal_mol": round(e_int_cp_kcal, 4),
            "total_3body_BSSE_kcal_mol": round(bsse_total_kcal, 4),
            "sum_deformation_kcal_mol": round(sum_def_kcal, 4),
            "dE_barrier_gas_raw_vs_relaxed_kcal_mol": round(dE_bar_raw_kcal, 4),
            "dE_barrier_gas_CP_vs_relaxed_kcal_mol": round(dE_bar_cp_kcal, 4),
        }
        _log(
            f"  [BSSE {basis}] dE_raw={dE_bar_raw_kcal:.2f} kcal/mol | "
            f"BSSE_3body={bsse_total_kcal:.2f} kcal/mol | dE_CP={dE_bar_cp_kcal:.2f} kcal/mol"
        )

    svp = by_basis[OPT_BASIS]
    tzvp = by_basis[SP_BASIS]
    out = {
        "method": f"Gas-phase Boys-Bernardi 3-body CP at DF-{XC}/{{def2-SVP, def2-TZVP}} ({AUXBASIS}, grid=3, symmetry=False)",
        "geometry_source": "TS_R08_w1 verified DF-B3LYP/def2-SVP IEF-PCM(eps=78.4) saddle",
        "relaxed_monomer_geometry_source": "exp22 DF-B3LYP/def2-SVP IEF-PCM(eps=78.4) N_imag=0 monomers",
        "sign_convention": "BSSE_f = E_f(bare) - E_f(ghost) >= 0; E_CP = E_raw + BSSE_total (removes artificial basis-set overbinding).",
        "by_basis": by_basis,
        "gas_TZVP_minus_SVP_shift": {
            "raw_barrier_shift_kcal_mol": round(tzvp["dE_barrier_gas_raw_vs_relaxed_kcal_mol"] - svp["dE_barrier_gas_raw_vs_relaxed_kcal_mol"], 4),
            "CP_barrier_shift_kcal_mol": round(tzvp["dE_barrier_gas_CP_vs_relaxed_kcal_mol"] - svp["dE_barrier_gas_CP_vs_relaxed_kcal_mol"], 4),
            "BSSE_reduction_SVP_to_TZVP_kcal_mol": round(svp["total_3body_BSSE_kcal_mol"] - tzvp["total_3body_BSSE_kcal_mol"], 4),
            "E_int_raw_shift_kcal_mol": round(tzvp["E_int_raw_kcal_mol"] - svp["E_int_raw_kcal_mol"], 4),
            "E_int_CP_shift_kcal_mol": round(tzvp["E_int_CP_corrected_kcal_mol"] - svp["E_int_CP_corrected_kcal_mol"], 4),
        },
        "wall_s": round(time.time() - t0, 2),
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(out, f)
    return out


# ---------------------------------------------------------------------------
# Complete Reaction Pipeline (Endpoint Relaxation, SP, eps=60.9, Kinetics)
# ---------------------------------------------------------------------------
def _enrich_kinetics_with_conc_table(
    kin: Dict[str, Any],
    rxn_id: str,
    sep_mons: Sequence[Dict[str, Any]],
    ts_res: Dict[str, Any],
    r_res: Dict[str, Any],
    p_res: Dict[str, Any],
    e_override: Dict[str, Any],
    n_solvent_partners: int,
    partner_conc_M: float,
    eps_used: float,
    report_0p1M_and_1M: bool = False,
) -> Dict[str, Any]:
    """Run r4._enrich_kinetics and add explicit 0.1 M / 1.0 M (or 55.5 M) clock tables."""
    kin = r4._enrich_kinetics(
        kin, sep_mons, ts_res, r_res, p_res,
        n_solvent_partners=n_solvent_partners,
        partner_conc_M=partner_conc_M,
        e_override=e_override,
    )
    for T_key, entry in kin["by_temperature"].items():
        T = float(entry["T_K"])
        entry["eps_electronic_used"] = float(eps_used)
        if eps_used != EPS_298:
            entry["pcm_eps_disclosure"] = (
                f"Electronic SP energies evaluated at IEF-PCM eps={eps_used} "
                f"(RRHO frequencies/thermal corrections from eps=78.4 optimized geometries)."
            )
        if report_0p1M_and_1M and "separated_multimolecular" in entry:
            sm = entry["separated_multimolecular"]
            dG_1M = float(sm["dG_dag_1M_rrho_kcal_mol"])
            k_1M = float(sm["k_std_1M_primary"])
            k_1M_tst = float(sm["k_std_1M_TST"])
            k_1M_wig = float(sm["k_std_1M_Wigner"])
            k_1M_eck = float(sm["k_std_1M_Eckart"])
            by_conc = {}
            for c_val, c_lbl in ((1.0, "1.0M"), (0.1, "0.1M")):
                shift = -hr.R_KCAL_MOL_K * T * math.log(c_val)
                k_ps = k_1M * c_val
                k_ps_tst = k_1M_tst * c_val
                k_ps_wig = k_1M_wig * c_val
                k_ps_eck = k_1M_eck * c_val
                t_ps = math.log(2.0) / k_ps if k_ps > 0 else float("inf")
                t_eq = 1.0 / k_ps if k_ps > 0 else float("inf")
                t_ps_tst = math.log(2.0) / k_ps_tst if k_ps_tst > 0 else float("inf")
                t_ps_wig = math.log(2.0) / k_ps_wig if k_ps_wig > 0 else float("inf")
                t_ps_eck = math.log(2.0) / k_ps_eck if k_ps_eck > 0 else float("inf")
                by_conc[c_lbl] = {
                    "conc_M": c_val,
                    "dG_dag_eff_kcal_mol": round(dG_1M + shift, 4),
                    "conc_shift_kcal_mol": round(shift, 4),
                    "k_pseudo_1st_TST_s_inv": k_ps_tst,
                    "k_pseudo_1st_Wigner_s_inv": k_ps_wig,
                    "k_pseudo_1st_Eckart_s_inv": k_ps_eck,
                    "t_half_pseudo_TST_human": hr.format_clock_time(t_ps_tst),
                    "t_half_pseudo_Wigner_human": hr.format_clock_time(t_ps_wig),
                    "t_half_pseudo_Eckart_human": hr.format_clock_time(t_ps_eck),
                    "t_half_pseudo_primary_s": t_ps,
                    "t_half_pseudo_primary_human": hr.format_clock_time(t_ps),
                    "t_half_equal_conc_2nd_order_s": t_eq,
                    "t_half_equal_conc_2nd_order_human": hr.format_clock_time(t_eq),
                }
            sm["standard_states_0p1M_and_1M"] = by_conc
    return kin


def finalize_reaction(
    rxn_id: str,
    equation: str,
    ts_res: Dict[str, Any],
    irc_state: Dict[str, Any],
    reactant_monomers: List[str],
    product_monomers: List[str],
    mon_cache: Dict[str, Dict[str, Any]],
    s3_mon_seeds: Dict[str, np.ndarray],
    n_solvent_partners: int,
    partner_conc_M: float,
    report_0p1M_and_1M: bool = False,
    run_bsse: bool = False,
) -> Dict[str, Any]:
    """Relax both GS2 IRC endpoints, verify N_imag=0 & bond match, SP(78.4 & 60.9), kinetics, BSSE."""
    t0 = time.time()
    syms = list(ts_res["symbols"])
    charge = int(ts_res["charge"])
    spin = int(ts_res["spin"])
    kdist_fn = _key_dist_fn(rxn_id)

    both_branches_done = (
        irc_state["branches"]["plus"]["status"] == "done"
        and irc_state["branches"]["minus"]["status"] == "done"
    )
    both_handoff = (
        irc_state["branches"]["plus"]["converged_valley_handoff"]
        and irc_state["branches"]["minus"]["converged_valley_handoff"]
    )

    # Relax both IRC endpoints (cache PKLs so resume never repeats Hessians)
    endpoints: Dict[str, Dict[str, Any]] = {}
    for br_name in ("plus", "minus"):
        br = irc_state["branches"][br_name]
        ep_pkl = EXP22_CKPT_DIR / f"{rxn_id}_ep_{br_name}.pkl"
        if ep_pkl.exists():
            with open(ep_pkl, "rb") as f:
                ep = pickle.load(f)
            _log(
                f"[{rxn_id} ep {br_name}] cached E={ep['energy_ha']:.6f} "
                f"N_imag={ep['n_imag']} maxF={ep['max_force_eV_A']:.5f} bonds={_bond_list(syms, ep['coords_ang'])}"
            )
            endpoints[br_name] = ep
            continue
        last_coords = np.asarray(br["steps"][-1]["coords_ang"], dtype=float)
        _log(f"[{rxn_id} ep {br_name}] relaxing IRC endpoint (from step {len(br['steps']) - 1}, maxF={br['steps'][-1]['max_force_eV_A']:.4f})...")
        ep = relax_minimum_dm0(
            syms, last_coords, charge=charge, spin=spin,
            fmax_eV_A=0.008, max_steps=80, maxstep_A=0.12,
            dm0=br.get("dm0"), label=f"exp22_{rxn_id}_ep_{br_name}",
        )
        ep_clean = {k: v for k, v in ep.items() if k != "_dm0"}
        with open(ep_pkl, "wb") as f:
            pickle.dump(ep_clean, f)
        _log(
            f"[{rxn_id} ep {br_name}] DONE E={ep_clean['energy_ha']:.6f} N_imag={ep_clean['n_imag']} "
            f"nu0={ep_clean['freqs_cm1'][0]:.2f} maxF={ep_clean['max_force_eV_A']:.5f} "
            f"bonds={_bond_list(syms, ep_clean['coords_ang'])} ({ep_clean['wall_s']:.1f}s)"
        )
        endpoints[br_name] = ep_clean

    # Ensure matched monomers exist
    for m in reactant_monomers:
        if m not in mon_cache:
            mon_cache[m] = get_or_opt_monomer(m, s3_seed_coords=s3_mon_seeds.get(m))

    # Optionally seed HOCH2CN from closer endpoint
    ba = Counter(hr.covalent_bond_signature(syms, endpoints["plus"]["coords_ang"]))
    bb = Counter(hr.covalent_bond_signature(syms, endpoints["minus"]["coords_ang"]))
    for m in product_monomers:
        if m not in mon_cache:
            so = None
            if m == "HOCH2CN":
                ref_sig = Counter(hr.covalent_bond_signature(
                    r4.MONOMER_DEFS["HOCH2CN"]["symbols"],
                    np.asarray(r4.MONOMER_DEFS["HOCH2CN"]["coords"], dtype=float),
                ))
                da = _bond_dist_score(ba, ref_sig)
                db = _bond_dist_score(bb, ref_sig)
                if da <= db and da == 0:
                    so = endpoints["plus"]["coords_ang"]
                elif db < da and db == 0:
                    so = endpoints["minus"]["coords_ang"]
            mon_cache[m] = get_or_opt_monomer(m, seed_override=so, s3_seed_coords=s3_mon_seeds.get(m))

    # Orientation assignment by covalent bond signature matching
    r_sig = Counter()
    for m in reactant_monomers:
        mo = mon_cache[m]["opt"]
        r_sig.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))
    p_sig = Counter()
    for m in product_monomers:
        mo = mon_cache[m]["opt"]
        p_sig.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))

    score_pm = _bond_dist_score(ba, r_sig) + _bond_dist_score(bb, p_sig)  # plus=R, minus=P
    score_mp = _bond_dist_score(bb, r_sig) + _bond_dist_score(ba, p_sig)  # minus=R, plus=P
    if score_mp < score_pm:
        r_side, p_side = "minus", "plus"
        bond_mismatch = score_mp
    else:
        r_side, p_side = "plus", "minus"
        bond_mismatch = score_pm

    r_res = endpoints[r_side]
    p_res = endpoints[p_side]
    r_bonds = _bond_list(syms, r_res["coords_ang"])
    p_bonds = _bond_list(syms, p_res["coords_ang"])
    both_minima = bool(r_res["n_imag"] == 0 and p_res["n_imag"] == 0)
    distinct = bool(r_bonds != p_bonds or hr.sorted_element_distance_rmsd(syms, r_res["coords_ang"], p_res["coords_ang"]) > 0.20)
    bond_change = bool(r_bonds != p_bonds)

    # Atom/charge/spin balance
    r_ms = [s for m in reactant_monomers for s in r4.MONOMER_DEFS[m]["symbols"]]
    r_mq = sum(int(r4.MONOMER_DEFS[m]["charge"]) for m in reactant_monomers)
    r_msp = [int(r4.MONOMER_DEFS[m]["spin"]) for m in reactant_monomers]
    p_ms = [s for m in product_monomers for s in r4.MONOMER_DEFS[m]["symbols"]]
    p_mq = sum(int(r4.MONOMER_DEFS[m]["charge"]) for m in product_monomers)
    p_msp = [int(r4.MONOMER_DEFS[m]["spin"]) for m in product_monomers]
    acb = hr.verify_atom_charge_balance(r_ms, r_mq, sum(r_msp), syms, charge, spin, p_ms, p_mq, sum(p_msp))
    acb["spin_strict_check"] = r4.verify_reaction_spin_balance(r_msp, spin, p_msp)
    acb_irc = hr.verify_atom_charge_balance(r_res["symbols"], r_res["charge"], r_res["spin"], syms, charge, spin, p_res["symbols"], p_res["charge"], p_res["spin"])
    acb_irc["spin_strict_check"] = r4.verify_reaction_spin_balance([r_res["spin"]], spin, [p_res["spin"]])

    # TZVP SP upgrades at BOTH eps=78.4 and eps=60.9
    _log(f"[{rxn_id}] computing DF-{XC}/{SP_BASIS} IEF-PCM SPs at eps=78.4 and eps=60.9...")
    with isolated_env():
        sp_r_78 = r4.compute_sp(syms, r_res["coords_ang"], sp_basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298)
        sp_t_78 = r4.compute_sp(syms, ts_res["coords_ang"], sp_basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298)
        sp_p_78 = r4.compute_sp(syms, p_res["coords_ang"], sp_basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_298)

        sp_r_61 = r4.compute_sp(syms, r_res["coords_ang"], sp_basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_353)
        sp_t_61 = r4.compute_sp(syms, ts_res["coords_ang"], sp_basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_353)
        sp_p_61 = r4.compute_sp(syms, p_res["coords_ang"], sp_basis=SP_BASIS, charge=charge, spin=spin, eps=EPS_353)

        tx_r = r4.native_pyscf_thermo_crosscheck(r_res, T_K=298.15, P_atm=1.0, rot_sym=1)
        tx_t = r4.native_pyscf_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
        tx_p = r4.native_pyscf_thermo_crosscheck(p_res, T_K=298.15, P_atm=1.0, rot_sym=1)

    sep_mons = [mon_cache[m] for m in reactant_monomers]
    prod_mons = [mon_cache[m] for m in product_monomers]

    # Kinetics: SVP (eps=78.4), TZVP//SVP (eps=78.4), and TZVP//SVP (eps=60.9 @ 353.15 K)
    e_ov_78 = {
        "reactant": sp_r_78["energy_ha"],
        "ts": sp_t_78["energy_ha"],
        "product": sp_p_78["energy_ha"],
        "sep": [m["sp"]["energy_ha"] for m in sep_mons],
    }
    e_ov_61 = {
        "reactant": sp_r_61["energy_ha"],
        "ts": sp_t_61["energy_ha"],
        "product": sp_p_61["energy_ha"],
        "sep": [m["sp_eps60p9"]["energy_ha"] for m in sep_mons],
    }
    e_ov_svp = {
        "reactant": r_res["energy_ha"],
        "ts": ts_res["energy_ha"],
        "product": p_res["energy_ha"],
        "sep": [m["opt"]["energy_ha"] for m in sep_mons],
    }

    kin_svp = _enrich_kinetics_with_conc_table(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(298.15, 353.15), reactant_sigma=1, ts_sigma=1, product_sigma=1),
        rxn_id, sep_mons, ts_res, r_res, p_res, e_ov_svp, n_solvent_partners, partner_conc_M, EPS_298, report_0p1M_and_1M,
    )
    kin_tzvp_78 = _enrich_kinetics_with_conc_table(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(298.15, 353.15), reactant_sigma=1, ts_sigma=1, product_sigma=1, energy_override_ha=e_ov_78),
        rxn_id, sep_mons, ts_res, r_res, p_res, e_ov_78, n_solvent_partners, partner_conc_M, EPS_298, report_0p1M_and_1M,
    )
    kin_tzvp_61_353 = _enrich_kinetics_with_conc_table(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(353.15,), reactant_sigma=1, ts_sigma=1, product_sigma=1, energy_override_ha=e_ov_61),
        rxn_id, sep_mons, ts_res, r_res, p_res, e_ov_61, n_solvent_partners, partner_conc_M, EPS_353, report_0p1M_and_1M,
    )

    # Separated-monomer dG_rxn (TZVP//SVP, eps=78.4 and 60.9)
    def _g_mon(mon: Dict[str, Any], e_ha: float, T_K: float) -> float:
        mo = mon["opt"]
        ha = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
        return hr.compute_rrho_thermo(
            e_ha, mo["symbols"], mo["coords_ang"], ha["freqs_cm1"],
            ha["inertia_amu_ang2"], ha["is_linear"], T_K=T_K, rot_sym=mon["sigma"], spin=mo["spin"],
        )["G_1M_rrho_ha"]

    dG_rxn_sep_78_298 = round((sum(_g_mon(m, m["sp"]["energy_ha"], 298.15) for m in prod_mons) - sum(_g_mon(m, m["sp"]["energy_ha"], 298.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL, 4)
    dG_rxn_sep_78_353 = round((sum(_g_mon(m, m["sp"]["energy_ha"], 353.15) for m in prod_mons) - sum(_g_mon(m, m["sp"]["energy_ha"], 353.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL, 4)
    dG_rxn_sep_61_353 = round((sum(_g_mon(m, m["sp_eps60p9"]["energy_ha"], 353.15) for m in prod_mons) - sum(_g_mon(m, m["sp_eps60p9"]["energy_ha"], 353.15) for m in sep_mons)) * hr.HA_TO_KCAL_MOL, 4)

    # Explicit dielectric shift summary (eps=60.9 minus eps=78.4 at identical geometries)
    dE_ts_rc_78 = (sp_t_78["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_ts_rc_61 = (sp_t_61["energy_ha"] - sp_r_61["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_ts_sep_78 = (sp_t_78["energy_ha"] - sum(m["sp"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dE_ts_sep_61 = (sp_t_61["energy_ha"] - sum(m["sp_eps60p9"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dE_rxn_rc_78 = (sp_p_78["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_rxn_rc_61 = (sp_p_61["energy_ha"] - sp_r_61["energy_ha"]) * hr.HA_TO_KCAL_MOL

    dE_sep_svp = (ts_res["energy_ha"] - sum(m["opt"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dE_rc_svp = (ts_res["energy_ha"] - r_res["energy_ha"]) * hr.HA_TO_KCAL_MOL

    dielectric_shift_summary = {
        "eps_ref": EPS_298,
        "eps_353K_real": EPS_353,
        "TS_abs_shift_eps60p9_minus_78p4_kcal_mol": round((sp_t_61["energy_ha"] - sp_t_78["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
        "RC_abs_shift_eps60p9_minus_78p4_kcal_mol": round((sp_r_61["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
        "PC_abs_shift_eps60p9_minus_78p4_kcal_mol": round((sp_p_61["energy_ha"] - sp_p_78["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
        "sep_reactants_abs_shift_kcal_mol": round(sum(m["sp_eps60p9"]["energy_ha"] - m["sp"]["energy_ha"] for m in sep_mons) * hr.HA_TO_KCAL_MOL, 4),
        "ddE_barrier_TS_minus_RC_kcal_mol": round(dE_ts_rc_61 - dE_ts_rc_78, 4),
        "ddE_barrier_TS_minus_sep_kcal_mol": round(dE_ts_sep_61 - dE_ts_sep_78, 4),
        "ddE_rxn_PC_minus_RC_kcal_mol": round(dE_rxn_rc_61 - dE_rxn_rc_78, 4),
        "TS_dipole_COM_eps78p4_D": sp_t_78["dipole_com_debye"],
        "TS_dipole_COM_eps60p9_D": sp_t_61["dipole_com_debye"],
        "basis_shift_TZVP_minus_SVP_TS_minus_sep_kcal_mol": round(dE_ts_sep_78 - dE_sep_svp, 4),
        "basis_shift_TZVP_minus_SVP_TS_minus_RC_kcal_mol": round(dE_ts_rc_78 - dE_rc_svp, 4),
    }

    bsse_res = run_boys_bernardi_bsse_r08w1(syms, ts_res["coords_ang"], mon_cache) if run_bsse else None

    k298 = kin_tzvp_78["by_temperature"]["298.15K"]
    k353_78 = kin_tzvp_78["by_temperature"]["353.15K"]
    k353_61 = kin_tzvp_61_353["by_temperature"]["353.15K"]
    closure_298 = float(k298["thermodynamic_closure_err_kcal_mol"])
    closure_353 = float(k353_78["thermodynamic_closure_err_kcal_mol"])

    # Strict honest verification gate
    irc_verified = bool(
        ts_res["ts_verified"]
        and both_branches_done
        and both_handoff
        and both_minima
        and distinct
        and bond_change
        and bond_mismatch == 0
        and acb["balanced"]
        and acb["spin_strict_check"]["spin_ok"]
        and acb_irc["balanced"]
        and acb_irc["spin_strict_check"]["spin_ok"]
        and closure_298 <= 0.001
        and closure_353 <= 0.001
    )

    # Top H-atom KIE check
    top_h = max(ts_res["h_imag_participation"].items(), key=lambda kv: kv[1])[0] if ts_res["h_imag_participation"] else None
    kie_top_h = None
    if top_h is not None:
        kh = hr.compute_eyring_tunneling_kinetics(
            r_res, ts_res, p_res, T_list_K=(298.15, 353.15),
            reactant_sigma=1, ts_sigma=1, product_sigma=1,
            deuterated_indices=[int(top_h)], energy_override_ha=e_ov_78,
        )
        kie_top_h = {
            "h_index": int(top_h),
            "298.15K": kh["by_temperature"]["298.15K"]["KIE_H_to_D"],
            "353.15K": kh["by_temperature"]["353.15K"]["KIE_H_to_D"],
        }

    # Serialize stationaries without private/large numpy matrices
    rc_ser = r4._serialize_stationary(r_res)
    ts_ser = r4._serialize_stationary({k: v for k, v in ts_res.items() if k != "_dm0"})
    pc_ser = r4._serialize_stationary(p_res)
    rc_ser["key_distances_A"] = kdist_fn(syms, r_res["coords_ang"])
    ts_ser["key_distances_A"] = kdist_fn(syms, ts_res["coords_ang"])
    pc_ser["key_distances_A"] = kdist_fn(syms, p_res["coords_ang"])
    ts_ser["h_imag_participation"] = {str(k): round(float(v), 4) for k, v in ts_res["h_imag_participation"].items()}
    ts_ser["imag_mode_cart"] = [round(float(v), 7) for v in ts_res["imag_mode_cart"]]
    ts_ser["dipole_com_vec_debye"] = ts_res["dipole_com_vec_debye"]

    record: Dict[str, Any] = {
        "id": rxn_id,
        "equation": equation,
        "n_atoms": len(syms),
        "charge": charge,
        "spin": spin,
        "ts_verified": bool(ts_res["ts_verified"]),
        "ts_converged_tight_0p008": bool(ts_res["max_force_eV_A"] <= 0.008),
        "irc_verified": irc_verified,
        "irc_diagnostics": {
            "method": "Gonzalez-Schlegel 2nd-order (GS2) mass-weighted IRC + BFGS endpoint relaxation (N_imag=0)",
            "checkpoint_file": str(IRC_R11_JSON.relative_to(REPO_ROOT) if "R11" in rxn_id else IRC_R08_JSON.relative_to(REPO_ROOT)),
            "both_branches_done": both_branches_done,
            "both_branches_valley_handoff": both_handoff,
            "plus_status": irc_state["branches"]["plus"]["status"],
            "plus_stop_reason": irc_state["branches"]["plus"]["stop_reason"],
            "plus_n_macro_steps": len(irc_state["branches"]["plus"]["steps"]) - 1,
            "plus_n_scf_evals": int(irc_state["branches"]["plus"]["n_scf_evals"]),
            "minus_status": irc_state["branches"]["minus"]["status"],
            "minus_stop_reason": irc_state["branches"]["minus"]["stop_reason"],
            "minus_n_macro_steps": len(irc_state["branches"]["minus"]["steps"]) - 1,
            "minus_n_scf_evals": int(irc_state["branches"]["minus"]["n_scf_evals"]),
            "reactant_side_branch": r_side,
            "product_side_branch": p_side,
            "both_endpoints_n_imag_0": both_minima,
            "endpoints_distinct": distinct,
            "bond_change_observed": bond_change,
            "bond_signature_mismatch_score": int(bond_mismatch),
            "reactant_bonds": r_bonds,
            "product_bonds": p_bonds,
        },
        "atom_charge_balance": acb,
        "atom_charge_balance_irc": acb_irc,
        "reactant": rc_ser,
        "ts": ts_ser,
        "product": pc_ser,
        "xyz_blocks": {
            "reactant": r4._build_xyz_block(syms, r_res["coords_ang"], f"{rxn_id} RC {OPT_BASIS} E={r_res['energy_ha']:.6f}"),
            "ts": r4._build_xyz_block(syms, ts_res["coords_ang"], f"{rxn_id} TS {OPT_BASIS} nu*={ts_res['imag_freq_cm1']:.2f}cm-1 E={ts_res['energy_ha']:.6f}"),
            "product": r4._build_xyz_block(syms, p_res["coords_ang"], f"{rxn_id} PC {OPT_BASIS} E={p_res['energy_ha']:.6f}"),
        },
        "sp_single_points_eps78p4": {"reactant": sp_r_78, "ts": sp_t_78, "product": sp_p_78},
        "sp_single_points_eps60p9": {"reactant": sp_r_61, "ts": sp_t_61, "product": sp_p_61},
        "dielectric_and_basis_shifts": dielectric_shift_summary,
        "native_thermo_crosscheck": {"reactant": tx_r, "ts": tx_t, "product": tx_p},
        "thermodynamic_closure_err_298K_kcal_mol": closure_298,
        "thermodynamic_closure_err_353K_kcal_mol": closure_353,
        "dG_rxn_separated_1M_eps78p4_298K_kcal_mol": dG_rxn_sep_78_298,
        "dG_rxn_separated_1M_eps78p4_353K_kcal_mol": dG_rxn_sep_78_353,
        "dG_rxn_separated_1M_eps60p9_353K_kcal_mol": dG_rxn_sep_61_353,
        "KIE_top_H_only": kie_top_h,
        "kinetics_svp_eps78p4": kin_svp,
        "kinetics_tzvp_eps78p4": kin_tzvp_78,
        "kinetics_tzvp_eps60p9_353K": kin_tzvp_61_353,
        "wall_s_finalize": round(time.time() - t0, 2),
    }
    if bsse_res is not None:
        record["boys_bernardi_bsse_3body"] = bsse_res

    _log(
        f"[{rxn_id}] FINALIZED | irc_verified={irc_verified} (min={both_minima}, bond_chg={bond_change}, mismatch={bond_mismatch}) | "
        f"298K dG‡_cx={k298['dG_dag_fwd_rrho_kcal_mol']:.3f} dG‡_1M={k298['separated_multimolecular']['dG_dag_1M_rrho_kcal_mol']:.3f} "
        f"dG_rxn_cx={k298['dG_rxn_rrho_kcal_mol']:.3f} t1/2_cx={k298['primary_half_life_human']} "
        f"ddE_eps(TS-RC)={dielectric_shift_summary['ddE_barrier_TS_minus_RC_kcal_mol']:+.3f} "
        f"closure={closure_298:.1e}"
    )
    return record


def _load_s3_r08_monomer_seeds() -> Dict[str, np.ndarray]:
    with open(S3_R08_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    for k, v in d.get("monomers_matched_svp_tzvp", {}).items():
        if "stationary" in v and "coords_ang" in v["stationary"]:
            out[k] = np.asarray(v["stationary"]["coords_ang"], dtype=float)
    return out


def _serialize_monomer(m: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": m["name"],
        "sigma": m["sigma"],
        "seed_source": m["seed_source"],
        "stationary": r4._serialize_stationary(m["opt"]),
        "sp_eps78p4": m["sp"],
        "sp_eps60p9": m["sp_eps60p9"],
        "native_thermo_crosscheck": m["native_thermo_crosscheck"],
    }


def _save_final_payload(
    results: Dict[str, Any],
    mon_ser: Dict[str, Any],
    r08_bsse_standalone: Optional[Dict[str, Any]],
    r08_eps_standalone: Optional[Dict[str, Any]],
    t_start: float,
) -> Dict[str, Any]:
    with open(S3_R08_JSON, "r", encoding="utf-8") as f:
        s3_r08_data = json.load(f)
    r3_anchor = s3_r08_data.get("rung3_anchor", {})

    r08_vs_ts8 = None
    if "TS_R08_w1" in results and r3_anchor and "kinetics_tzvp_eps78p4" in results["TS_R08_w1"]:
        r08_298 = results["TS_R08_w1"]["kinetics_tzvp_eps78p4"]["by_temperature"]["298.15K"]
        r08_353_78 = results["TS_R08_w1"]["kinetics_tzvp_eps78p4"]["by_temperature"]["353.15K"]
        r08_353_61 = results["TS_R08_w1"]["kinetics_tzvp_eps60p9_353K"]["by_temperature"]["353.15K"]
        r08_vs_ts8 = {
            "anchor_id": r3_anchor.get("id"),
            "anchor_t_half_unimol_298K_s": r3_anchor.get("t_half_eckart_298K_s"),
            "anchor_dG_dag_55p5M_298K_kcal_mol": r3_anchor.get("dG_dag_55p5M_multimol_kcal_mol"),
            "anchor_t_half_55p5M_298K_s": r3_anchor.get("t_half_pseudo_55p5M_s"),
            "ts_r08w1_298K_eps78p4_dG_cx_kcal_mol": r08_298["dG_dag_fwd_rrho_kcal_mol"],
            "ts_r08w1_298K_eps78p4_t_half_cx_human": r08_298["primary_half_life_human"],
            "ts_r08w1_298K_eps78p4_dG_55p5M_kcal_mol": r08_298["separated_multimolecular"]["dG_dag_at_partner_conc_rrho_kcal_mol"],
            "ts_r08w1_298K_eps78p4_t_half_55p5M_human": r08_298["separated_multimolecular"]["half_life_pseudo_human"],
            "ts_r08w1_353K_eps78p4_dG_55p5M_kcal_mol": r08_353_78["separated_multimolecular"]["dG_dag_at_partner_conc_rrho_kcal_mol"],
            "ts_r08w1_353K_eps78p4_t_half_55p5M_human": r08_353_78["separated_multimolecular"]["half_life_pseudo_human"],
            "ts_r08w1_353K_eps60p9_dG_55p5M_kcal_mol": r08_353_61["separated_multimolecular"]["dG_dag_at_partner_conc_rrho_kcal_mol"],
            "ts_r08w1_353K_eps60p9_t_half_55p5M_human": r08_353_61["separated_multimolecular"]["half_life_pseudo_human"],
        }

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "rung": 4,
        "sprint": 1,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "expert_id": "water_kinetics_physicist",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": {
            "opt_hess_irc": f"DF-{XC}/{OPT_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEB_ORDER}, grid={OPT_GRID}, conv_tol={CONV_FINAL})",
            "irc_algorithm": "Mass-weighted Gonzalez-Schlegel 2nd-order (GS2) with Bofill Hessian updates + Eckart TR projection + BFGS endpoint relaxation (N_imag=0)",
            "sp_upgrade_298K_353K": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_298}, leb={LEB_ORDER}, grid={SP_GRID}, conv_tol={CONV_FINAL})",
            "sp_dielectric_353K": f"DF-{XC}/{SP_BASIS} (auxbasis={AUXBASIS}) + {SOLVENT_MODEL}(eps={EPS_353}, leb={LEB_ORDER}, grid={SP_GRID}, conv_tol={CONV_FINAL})",
            "bsse_method": f"Gas-phase Boys-Bernardi 3-body counterpoise DF-{XC}/{{def2-SVP, def2-TZVP}} (auxbasis={AUXBASIS}, grid=3, symmetry=False)",
            "symmetry": False,
            "frozen_atoms": False,
            "pyscf_threads": 1,
            "zero_fitted_rate_constants": True,
        },
        "summary": {
            "ts_ids_processed": list(results.keys()),
            "ts_verified": [k for k, v in results.items() if v.get("ts_verified")],
            "irc_verified": [k for k, v in results.items() if v.get("irc_verified")],
            "all_both_irc_verified": bool(
                "TS_R11_strecker_uncat" in results
                and "TS_R08_w1" in results
                and results["TS_R11_strecker_uncat"].get("irc_verified")
                and results["TS_R08_w1"].get("irc_verified")
            ),
            "total_wall_s": round(time.time() - t_start, 2),
        },
        "transition_states": results,
        "monomers": mon_ser,
        "head_to_head_vs_TS8_anchor": r08_vs_ts8,
        "r08_w1_boys_bernardi_bsse_3body": r08_bsse_standalone,
        "r08_w1_eps60p9_and_separated_kinetics": r08_eps_standalone,
        "declared_assumptions": [
            "Symmetry=False, no FixAtoms, 1 PySCF thread, explicit auxbasis=def2-universal-jkfit everywhere.",
            "353.15 K eps=60.9 sensitivity keeps DF-B3LYP/def2-SVP(eps=78.4) RRHO thermal corrections and swaps electronic energies to DF-B3LYP/def2-TZVP(eps=60.9).",
            "Boys-Bernardi 3-body counterpoise BSSE on TS_R08_w1 is evaluated strictly in gas phase (zero PCM/gas mixing) with ghost atoms using identical basis/auxbasis/grid=3.",
            "TS_R11_strecker_uncat Sprint 3 CCSD(T)/cc-pVDZ T1 diagnostic = 0.024566 (>0.020 preferred, <=0.025 hard flag in locked_rubric.json) — DFT zwitterionic barrier carries multi-reference/method caveat.",
            "Standard-state compression RT ln(24.46) = +1.894 kcal/mol (298.15 K) and +2.243 kcal/mol (353.15 K) applied via compute_rrho_thermo G_1M_rrho_ha; k_diff(T) = 7e9 * (T/298.15) M^-1 s^-1 (ignores viscosity drop, conservative).",
        ],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def _compute_r08_bsse_and_eps60p9(mon_cache: Dict[str, Dict[str, Any]], s3_mon_seeds: Dict[str, np.ndarray]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run TS_R08_w1 gas-phase Boys-Bernardi 3-body BSSE + eps=78.4/60.9 separated SP kinetics."""
    syms08, c08, q08, sp08 = load_xyz_from_s3_json(S3_R08_JSON, ts_key=None)
    c08 = c08 - r4.center_of_mass_ang(syms08, c08)
    for m in ("HCN", "H2O", "HN=CHOH"):
        if m not in mon_cache:
            mon_cache[m] = get_or_opt_monomer(m, s3_seed_coords=s3_mon_seeds.get(m))

    bsse_res = run_boys_bernardi_bsse_r08w1(syms08, c08, mon_cache)

    _log("[TS_R08_w1 eps] computing DF-B3LYP/def2-TZVP IEF-PCM SPs at eps=78.4 and eps=60.9 on Sprint 3 TS geometry...")
    with isolated_env():
        sp_ts_78 = r4.compute_sp(syms08, c08, sp_basis=SP_BASIS, charge=q08, spin=sp08, eps=EPS_298)
        sp_ts_61 = r4.compute_sp(syms08, c08, sp_basis=SP_BASIS, charge=q08, spin=sp08, eps=EPS_353)

    # Also grab Sprint 3 TS frequencies to evaluate separated-monomer 55.5 M Eyring/Wigner half-lives at eps=78.4 & eps=60.9
    with open(S3_R08_JSON, "r", encoding="utf-8") as f:
        s3_r08 = json.load(f)
    s3_ts = s3_r08["ts"]
    ts_freqs = np.asarray(s3_ts["freqs_cm1"], dtype=float)
    nu_imag = float(ts_freqs[0])
    # Compute principal moments of inertia directly from coords
    masses = hr.get_masses_amu(syms08)
    _, is_lin_ts, inertia_ts = hr.build_eckart_tr_basis(c08, masses)

    def _g_mon(mon: Dict[str, Any], e_ha: float, T_K: float) -> float:
        mo = mon["opt"]
        ha = hr.harmonic_analysis(mo["symbols"], mo["coords_ang"], mo["hessian_ha_bohr2"])
        return hr.compute_rrho_thermo(
            e_ha, mo["symbols"], mo["coords_ang"], ha["freqs_cm1"],
            ha["inertia_amu_ang2"], ha["is_linear"], T_K=T_K, rot_sym=mon["sigma"], spin=mo["spin"],
        )["G_1M_rrho_ha"]

    def _sep_kin(e_ts: float, e_hcn: float, e_h2o: float, e_prod: float, T_K: float, eps_lbl: float) -> Dict[str, Any]:
        th_ts = hr.compute_rrho_thermo(
            e_ts, syms08, c08, ts_freqs, inertia_ts, is_lin_ts, T_K=T_K, rot_sym=1, spin=sp08,
        )
        g_r = _g_mon(mon_cache["HCN"], e_hcn, T_K) + 2.0 * _g_mon(mon_cache["H2O"], e_h2o, T_K)
        g_p = _g_mon(mon_cache["HN=CHOH"], e_prod, T_K) + _g_mon(mon_cache["H2O"], e_h2o, T_K)
        dG_1M = (th_ts["G_1M_rrho_ha"] - g_r) * hr.HA_TO_KCAL_MOL
        dG_rxn_1M = (g_p - g_r) * hr.HA_TO_KCAL_MOL
        conc_shift = -2.0 * hr.R_KCAL_MOL_K * T_K * math.log(BULK_WATER_M)
        dG_55 = dG_1M + conc_shift
        pref = (hr.KB_J_K * T_K) / hr.H_J_S
        kw = hr.compute_wigner_kappa(nu_imag, T_K=T_K)
        k_tst_55 = pref * math.exp(-dG_55 / (hr.R_KCAL_MOL_K * T_K))
        k_wig_55 = kw * k_tst_55
        t_tst_55 = math.log(2.0) / k_tst_55 if k_tst_55 > 0 else float("inf")
        t_wig_55 = math.log(2.0) / k_wig_55 if k_wig_55 > 0 else float("inf")
        return {
            "T_K": T_K,
            "eps": eps_lbl,
            "dE_el_sep_kcal_mol": round((e_ts - e_hcn - 2.0 * e_h2o) * hr.HA_TO_KCAL_MOL, 4),
            "dG_dag_sep_1M_kcal_mol": round(dG_1M, 4),
            "conc_shift_2H2O_55p5M_kcal_mol": round(conc_shift, 4),
            "dG_dag_sep_55p5M_kcal_mol": round(dG_55, 4),
            "dG_rxn_sep_1M_kcal_mol": round(dG_rxn_1M, 4),
            "kappa_wigner": round(kw, 4),
            "k_TST_55p5M_s_inv": k_tst_55,
            "k_Wigner_55p5M_s_inv": k_wig_55,
            "t_half_TST_55p5M_s": t_tst_55,
            "t_half_TST_55p5M_human": hr.format_clock_time(t_tst_55),
            "t_half_Wigner_55p5M_s": t_wig_55,
            "t_half_Wigner_55p5M_human": hr.format_clock_time(t_wig_55),
        }

    hcn78, hcn61 = mon_cache["HCN"]["sp"]["energy_ha"], mon_cache["HCN"]["sp_eps60p9"]["energy_ha"]
    h2o78, h2o61 = mon_cache["H2O"]["sp"]["energy_ha"], mon_cache["H2O"]["sp_eps60p9"]["energy_ha"]
    prd78, prd61 = mon_cache["HN=CHOH"]["sp"]["energy_ha"], mon_cache["HN=CHOH"]["sp_eps60p9"]["energy_ha"]
    k_298_78 = _sep_kin(sp_ts_78["energy_ha"], hcn78, h2o78, prd78, 298.15, EPS_298)
    k_353_78 = _sep_kin(sp_ts_78["energy_ha"], hcn78, h2o78, prd78, 353.15, EPS_298)
    k_353_61 = _sep_kin(sp_ts_61["energy_ha"], hcn61, h2o61, prd61, 353.15, EPS_353)

    eps_block = {
        "note": "Separated-monomer 55.5 M kinetics using Sprint 3 TS_R08_w1 geometry/freqs (N_imag=1, -1274.6 cm^-1) and exp22 matched DF-B3LYP/def2-TZVP(eps=78.4 & 60.9) SPs; complex-referenced Eckart requires full R08_w1 GS2 IRC.",
        "sp_ts_eps78p4": sp_ts_78,
        "sp_ts_eps60p9": sp_ts_61,
        "dielectric_shift_eps60p9_minus_78p4": {
            "TS_abs_kcal_mol": round((sp_ts_61["energy_ha"] - sp_ts_78["energy_ha"]) * hr.HA_TO_KCAL_MOL, 4),
            "sep_reactants_abs_kcal_mol": round(((hcn61 - hcn78) + 2.0 * (h2o61 - h2o78)) * hr.HA_TO_KCAL_MOL, 4),
            "ddE_barrier_sep_kcal_mol": round(k_353_61["dE_el_sep_kcal_mol"] - k_353_78["dE_el_sep_kcal_mol"], 4),
            "ddG_dag_55p5M_353K_kcal_mol": round(k_353_61["dG_dag_sep_55p5M_kcal_mol"] - k_353_78["dG_dag_sep_55p5M_kcal_mol"], 4),
            "ddG_rxn_1M_353K_kcal_mol": round(k_353_61["dG_rxn_sep_1M_kcal_mol"] - k_353_78["dG_rxn_sep_1M_kcal_mol"], 4),
            "TS_dipole_COM_eps78p4_D": sp_ts_78["dipole_com_debye"],
            "TS_dipole_COM_eps60p9_D": sp_ts_61["dipole_com_debye"],
        },
        "separated_55p5M_kinetics": {
            "298.15K_eps78p4": k_298_78,
            "353.15K_eps78p4": k_353_78,
            "353.15K_eps60p9": k_353_61,
        },
    }
    _log(
        f"[TS_R08_w1 eps] ddE_sep(60.9-78.4)={eps_block['dielectric_shift_eps60p9_minus_78p4']['ddE_barrier_sep_kcal_mol']:+.4f} kcal/mol | "
        f"t1/2_Wig(55.5M) 298K={k_298_78['t_half_Wigner_55p5M_human']} | "
        f"353K(78.4)={k_353_78['t_half_Wigner_55p5M_human']} | 353K(60.9)={k_353_61['t_half_Wigner_55p5M_human']}"
    )
    return bsse_res, eps_block


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        choices=("all", "r11", "r08", "finalize", "r11_irc", "r11_finalize", "r08_bsse_eps", "r08_irc_only"),
        default="all",
    )
    parser.add_argument("--max-wall-min", type=float, default=8.0)
    parser.add_argument("--r11-budget-min", type=float, default=6.2)
    parser.add_argument("--r08-irc-budget-min", type=float, default=6.0)
    args = parser.parse_args()

    t_start = time.time()
    hard_deadline = t_start + float(args.max_wall_min) * 60.0
    EXP22_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    _log(
        f"=== exp22 Sprint #1 [SME-2] water_kinetics_physicist | target={args.target} | "
        f"max_wall={args.max_wall_min:.1f} min | DF-{XC}/{OPT_BASIS}->{SP_BASIS} IEF-PCM(78.4/60.9) ==="
    )

    s3_mon_seeds = _load_s3_r08_monomer_seeds()
    mon_cache: Dict[str, Dict[str, Any]] = {}
    results: Dict[str, Any] = {}
    r08_bsse_standalone: Optional[Dict[str, Any]] = None
    r08_eps_standalone: Optional[Dict[str, Any]] = None

    if OUTPUT_JSON.exists():
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            existing = json.load(f)
        results = existing.get("transition_states", {})
        r08_bsse_standalone = existing.get("r08_w1_boys_bernardi_bsse_3body")
        r08_eps_standalone = existing.get("r08_w1_eps60p9_and_separated_kinetics")
        mon_ser = existing.get("monomers", {})
    else:
        mon_ser = {}

    if args.target in ("all", "r11", "r11_irc", "r11_finalize", "finalize"):
        syms11, c11, q11, sp11 = load_xyz_from_s3_json(S3_R11_JSON, ts_key="TS_R11_strecker_uncat")
        ts11 = verify_ts_saddle("TS_R11_strecker_uncat", syms11, c11, q11, sp11, tighten_if_gt_eV_A=None, accept_max_f_eV_A=0.008)
        r11_deadline = min(hard_deadline, t_start + float(args.r11_budget_min) * 60.0) if args.target == "all" else hard_deadline
        if args.target in ("all", "r11", "r11_irc"):
            irc11 = run_gs2_irc_bidirectional(
                "TS_R11_strecker_uncat", ts11, IRC_R11_JSON, EXP22_CKPT_DIR / "exp22_irc_r11.pkl",
                s_init_mw=0.35, s_min_mw=0.05, s_max_mw=0.40,
                max_steps_per_branch=25, max_micro=2, perp_tol_mw=0.0020,
                deadline_epoch=r11_deadline,
            )
        else:
            with open(EXP22_CKPT_DIR / "exp22_irc_r11.pkl", "rb") as f:
                irc11 = pickle.load(f)
        if args.target in ("all", "r11", "r11_finalize", "finalize"):
            results["TS_R11_strecker_uncat"] = finalize_reaction(
                "TS_R11_strecker_uncat", "CH2O + HCN -> HOCH2CN",
                ts11, irc11, ["CH2O", "HCN"], ["HOCH2CN"],
                mon_cache, s3_mon_seeds, n_solvent_partners=0, partner_conc_M=0.1,
                report_0p1M_and_1M=True, run_bsse=False,
            )

    if args.target == "r08_bsse_eps":
        r08_bsse_standalone, r08_eps_standalone = _compute_r08_bsse_and_eps60p9(mon_cache, s3_mon_seeds)

    if args.target in ("all", "r08", "r08_irc_only", "finalize"):
        syms08, c08, q08, sp08 = load_xyz_from_s3_json(S3_R08_JSON, ts_key=None)
        ts08 = verify_ts_saddle("TS_R08_w1", syms08, c08, q08, sp08, tighten_if_gt_eV_A=0.0175, max_tighten_steps=3, accept_max_f_eV_A=0.030)
        r08_deadline = min(hard_deadline, time.time() + float(args.r08_irc_budget_min) * 60.0)
        if args.target in ("all", "r08", "r08_irc_only"):
            irc08 = run_gs2_irc_bidirectional(
                "TS_R08_w1", ts08, IRC_R08_JSON, EXP22_CKPT_DIR / "exp22_irc_r08w1.pkl",
                s_init_mw=0.22, s_min_mw=0.05, s_max_mw=0.35,
                max_steps_per_branch=30, max_micro=2, perp_tol_mw=0.0025,
                deadline_epoch=r08_deadline,
            )
        else:
            with open(EXP22_CKPT_DIR / "exp22_irc_r08w1.pkl", "rb") as f:
                irc08 = pickle.load(f)
        if args.target in ("all", "r08", "finalize"):
            results["TS_R08_w1"] = finalize_reaction(
                "TS_R08_w1", "HCN + 2 H2O -> HN=CHOH + H2O",
                ts08, irc08, ["HCN", "H2O", "H2O"], ["HN=CHOH", "H2O"],
                mon_cache, s3_mon_seeds, n_solvent_partners=2, partner_conc_M=BULK_WATER_M,
                report_0p1M_and_1M=False, run_bsse=True,
            )

    for k, m in mon_cache.items():
        mon_ser[k] = _serialize_monomer(m)

    if args.target != "r11_irc":
        payload = _save_final_payload(results, mon_ser, r08_bsse_standalone, r08_eps_standalone, t_start)
        _log(
            f"=== DONE exp22 Sprint #1 ({args.target}) | wrote {OUTPUT_JSON.relative_to(REPO_ROOT)} | "
            f"irc_verified={payload['summary']['irc_verified']} | wall={payload['summary']['total_wall_s']:.1f}s ==="
        )
    else:
        _log(f"=== DONE exp22 Sprint #1 ({args.target}) | checkpoint saved | wall={time.time() - t_start:.1f}s ===")


if __name__ == "__main__":
    main()
