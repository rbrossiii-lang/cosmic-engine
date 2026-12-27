#!/usr/bin/env python3
"""Sprint 1 (exp24): Base-catalyzed glycolaldehyde enolization TS_F1_enol_OH.

Reaction (bare):
    HOCH2-CHO + OH- -> [HOCH=CHO]- + H2O   (10 atoms, q = -1, spin = 0)

Microsolvated follow-up (if bare OH- deprotonation is barrierless in IEF-PCM):
    HOCH2-CHO + OH-·H2O -> [HOCH=CHO]- + 2 H2O   (13 atoms, q = -1, spin = 0)

First-principles protocol (strictly apples-to-apples diffuse basis for ALL species):
  - Shared quantum/aqueous helpers imported from `src/quantum_core.py`.
  - `symmetry=False`, `auxbasis="def2-universal-jkfit"`, `max_memory=3000 MB`, 1 CPU core.
  - Diffuse `def2-SVPD -> def2-TZVPD` in `IEF-PCM` (`eps=78.4` @ 298.15 K, `eps=60.9` @ 353.15 K).
  - Resumable pure-JSON checkpoints (zero `.pkl`), zero hardcoded `/home/` paths.
  - Zero `FixAtoms` on promoted TS / RC / PC / Hessian optimizations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from pyscf import dft, gto
from pyscf.hessian import thermo as pyscf_thermo

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import quantum_core as qc  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
EXPERT_BOARD_DIR = RESULTS_DIR / "expert_board"
EXPERT_BOARD_DIR.mkdir(parents=True, exist_ok=True)

OUT_MAIN = RESULTS_DIR / "exp24_s1_ts_f1_enol_oh.json"
CKPT_PREFIX = "exp24_s1_f1_oh_"
CKPT_MONOMERS = CKPT_DIR / f"{CKPT_PREFIX}monomers.json"
CKPT_SCAN_BARE = CKPT_DIR / f"{CKPT_PREFIX}scan_bare.json"
CKPT_SCAN_W1 = CKPT_DIR / f"{CKPT_PREFIX}scan_w1.json"
CKPT_UNCON_BARE = CKPT_DIR / f"{CKPT_PREFIX}uncon_bare.json"
CKPT_UNCON_W1 = CKPT_DIR / f"{CKPT_PREFIX}uncon_w1.json"
CKPT_PRFO_BARE = CKPT_DIR / f"{CKPT_PREFIX}prfo_bare.json"
CKPT_PRFO_W1 = CKPT_DIR / f"{CKPT_PREFIX}prfo_w1.json"
CKPT_HESS_BARE = CKPT_DIR / f"{CKPT_PREFIX}hess_bare.json"
CKPT_HESS_W1 = CKPT_DIR / f"{CKPT_PREFIX}hess_w1.json"

# Exact physical constants (SI & atomic units)
ANG_TO_BOHR = qc.ANG_TO_BOHR
BOHR_TO_ANG = 1.0 / ANG_TO_BOHR
HA_TO_KCAL = 627.5094740631
HA_TO_EV = 27.211386245988
HA_BOHR_TO_EV_A = HA_TO_EV / BOHR_TO_ANG
J_PER_HA = 4.3597447222071e-18
CAL_TO_J = 4.184
KB_SI = 1.380649e-23
H_SI = 6.62607015e-34
NA_SI = 6.02214076e23
C_CMS = 2.99792458e10
R_KCAL_MOL_K = 1.98720425864083e-3
MAX_MEM_MB = 3000

# Grimme (2012) qRRHO parameters
QRRHO_OMEGA0_CM1 = 100.0
QRRHO_BAV = 1.0e-44  # kg m^2

# Reference comparison benchmarks from prior Rung 4 runs (loaded dynamically; RRHO vs qRRHO explicitly labeled)
REF_TS_R09_K_298_FALLBACK = 27520.04
REF_TS_R09_K_353_FALLBACK = 76584.28
SEC_PER_YR = 365.25 * 86400.0


def load_reference_baselines() -> Dict[str, Any]:
    """Read TS_R09_cannizzaro_OH and TS_F1_enol_w1 baselines dynamically from repo artifacts."""
    refs: Dict[str, Any] = {
        "TS_R09_cannizzaro_OH_k_298K_M1_s1": REF_TS_R09_K_298_FALLBACK,
        "TS_R09_cannizzaro_OH_k_353K_M1_s1": REF_TS_R09_K_353_FALLBACK,
        "TS_R09_source": "fallback_sprint2_verified",
    }
    p23 = RESULTS_DIR / "exp23_s1_ts_f1_irc_and_r08pc.json"
    if p23.exists():
        f1_23 = json.loads(p23.read_text()).get("TS_F1_enol_w1", {})
        c23 = f1_23.get("snapshot_vs_converged_and_sep", {}).get("complex_vs_separated_comparison", {})
        k298 = f1_23.get("kinetics_tzvp_eps78p4", {}).get("by_temperature", {}).get("298.15K", {})
        k353 = f1_23.get("kinetics_tzvp_eps60p9_353K", {}).get("by_temperature", {}).get("353.15K", {})
        refs["exp23_s1_source"] = rel_path_str(p23)
        refs["exp23_s1_TS_F1_enol_w1_sep_55p5M_298K_RRHO_label"] = c23.get("298p15K_tzvp_eps78p4", {}).get("sep_t_half_55p5M_primary")
        refs["exp23_s1_TS_F1_enol_w1_sep_55p5M_353K_eps60p9_RRHO_label"] = c23.get("353p15K_tzvp_eps60p9", {}).get("sep_t_half_55p5M_primary")
        if k298.get("half_life_eckart_s"):
            refs["exp23_s1_TS_F1_enol_w1_complex_298K_RRHO_yr"] = float(k298["half_life_eckart_s"]) / SEC_PER_YR
        if k353.get("half_life_eckart_s"):
            refs["exp23_s1_TS_F1_enol_w1_complex_353K_eps60p9_RRHO_yr"] = float(k353["half_life_eckart_s"]) / SEC_PER_YR
        # Numeric parse for canonical ratio (fallback to exp22_s2 if string absent)
        for sk, dk in [
            ("exp23_s1_TS_F1_enol_w1_sep_55p5M_298K_RRHO_label", "exp23_s1_TS_F1_enol_w1_sep_55p5M_298K_RRHO_yr"),
            ("exp23_s1_TS_F1_enol_w1_sep_55p5M_353K_eps60p9_RRHO_label", "exp23_s1_TS_F1_enol_w1_sep_55p5M_353K_eps60p9_RRHO_yr"),
        ]:
            val = refs.get(sk)
            if isinstance(val, str) and val.endswith(" yr"):
                refs[dk] = float(val.split()[0])
    p22 = RESULTS_DIR / "exp22_s2_ts_f1_enol_w1.json"
    if p22.exists():
        km = json.loads(p22.read_text()).get("kinetics_separated_multimolecular", {})
        k298_22 = km.get("tzvp_eps78p4_298p15K", {})
        k353_22 = km.get("tzvp_eps60p9_353p15K", {})
        refs["exp22_s2_source"] = rel_path_str(p22)
        if k298_22.get("t_half_55p5M_primary_s"):
            refs["exp22_s2_TS_F1_enol_w1_sep_55p5M_298K_RRHO_yr"] = float(k298_22["t_half_55p5M_primary_s"]) / SEC_PER_YR
        if k298_22.get("t_half_55p5M_qrrho_primary_s"):
            refs["exp22_s2_TS_F1_enol_w1_sep_55p5M_298K_qRRHO_yr"] = float(k298_22["t_half_55p5M_qrrho_primary_s"]) / SEC_PER_YR
        if k353_22.get("t_half_55p5M_primary_s"):
            refs["exp22_s2_TS_F1_enol_w1_sep_55p5M_353K_eps60p9_RRHO_yr"] = float(k353_22["t_half_55p5M_primary_s"]) / SEC_PER_YR
        if k353_22.get("t_half_55p5M_qrrho_primary_s"):
            refs["exp22_s2_TS_F1_enol_w1_sep_55p5M_353K_eps60p9_qRRHO_yr"] = float(k353_22["t_half_55p5M_qrrho_primary_s"]) / SEC_PER_YR
    # Canonical IRC-verified baseline: exp23_s1 RRHO (fallback exp22_s2 RRHO)
    refs["canonical_TS_F1_W1_t_half_298K_RRHO_yr"] = refs.get("exp23_s1_TS_F1_enol_w1_sep_55p5M_298K_RRHO_yr") or refs.get("exp22_s2_TS_F1_enol_w1_sep_55p5M_298K_RRHO_yr")
    refs["canonical_TS_F1_W1_t_half_353K_eps60p9_RRHO_yr"] = refs.get("exp23_s1_TS_F1_enol_w1_sep_55p5M_353K_eps60p9_RRHO_yr") or refs.get("exp22_s2_TS_F1_enol_w1_sep_55p5M_353K_eps60p9_RRHO_yr")
    return refs


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text())
    return None


def rel_path_str(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return path.name


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds <= 0.0:
        return "inf"
    if seconds < 1e-9:
        return f"{seconds * 1e12:.2f} ps"
    if seconds < 1e-6:
        return f"{seconds * 1e9:.2f} ns"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.2f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    if seconds < 120.0:
        return f"{seconds:.2f} s"
    if seconds < 7200.0:
        return f"{seconds / 60.0:.2f} min"
    if seconds < 172800.0:
        return f"{seconds / 3600.0:.2f} hr"
    if seconds < 365.25 * 86400.0 * 2.0:
        return f"{seconds / 86400.0:.2f} d"
    return f"{seconds / (365.25 * 86400.0):.2e} yr"


def std_1atm_to_1m_kcal(T_K: float) -> float:
    return R_KCAL_MOL_K * T_K * math.log(0.082057366 * T_K)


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


def angle_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1 = p0 - p1
    v2 = p2 - p1
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_t)))


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm < 1e-12:
        return 0.0
    b1u = b1 / b1_norm
    v = b0 - np.dot(b0, b1u) * b1u
    w = b2 - np.dot(b2, b1u) * b1u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1u, v), w))
    return float(math.degrees(math.atan2(y, x)))


def eckart_kappa(V1_kcal: float, V2_kcal: float, nu_imag_abs_cm1: float, T_K: float) -> Tuple[float, float]:
    """Return `(kappa_wigner, kappa_eckart_1D)` for a barrier with forward/reverse heights V1, V2 > 0."""
    u = H_SI * C_CMS * abs(nu_imag_abs_cm1) / (KB_SI * T_K)
    kappa_w = 1.0 + (u * u) / 24.0
    if V1_kcal <= 0.5 or V2_kcal <= 0.5 or nu_imag_abs_cm1 <= 1.0:
        return float(kappa_w), float("nan")
    kbt_kcal = R_KCAL_MOL_K * T_K
    v1 = V1_kcal / kbt_kcal
    v2 = V2_kcal / kbt_kcal
    hnu = u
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

    xi_0 = max(0.0, v1 - v2)
    xi_max = v1 + 25.0
    nodes, weights = np.polynomial.legendre.leggauss(64)

    def integrand(xi: float) -> float:
        if xi <= xi_0:
            return 0.0
        a = 2.0 * math.pi * c_scale * math.sqrt(xi)
        b = 2.0 * math.pi * c_scale * math.sqrt(max(0.0, xi - (v1 - v2)))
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


def make_mf(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    spin: int = 0,
    eps: float = 78.4,
    grid_level: int = 2,
    lebedev_order: int = 17,
    conv_tol: float = 1e-9,
    dm0: Optional[np.ndarray] = None,
) -> Any:
    """Wrapper around `quantum_core.build_df_solvent_mf` enforcing `max_memory=3000`."""
    mol = qc.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=spin)
    mol.max_memory = MAX_MEM_MB
    mf = dft.RKS(mol) if int(spin) == 0 else dft.UKS(mol)
    mf = mf.density_fit(auxbasis=qc.DF_AUXBASIS)
    mf.xc = qc.DEFAULT_XC
    mf.max_memory = MAX_MEM_MB
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = 160
    mf.grids.level = int(grid_level)
    mf.verbose = 0
    mf = mf.PCM()
    mf.with_solvent.method = qc.DEFAULT_SOLVENT_MODEL
    mf.with_solvent.eps = float(eps)
    mf.with_solvent.lebedev_order = int(lebedev_order)
    mf.with_solvent.verbose = 0
    if dm0 is not None:
        try:
            mf.kernel(dm0=dm0)
        except Exception:
            mf.kernel()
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
    if not mf.converged:
        raise RuntimeError(f"SCF failed to converge ({basis}, eps={eps}, q={charge}, g={grid_level}).")
    return mf


def eval_energy_grad(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    eps: float = 78.4,
    grid_level: int = 2,
    lebedev_order: int = 17,
    conv_tol: float = 1e-8,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray, float, float]:
    """Return `(E_ha, grad_ha_bohr (N,3), dm, dip_com_D, wall_s)`."""
    t0 = time.time()
    mf = make_mf(
        symbols, coords_ang, basis=basis, charge=charge, spin=0,
        eps=eps, grid_level=grid_level, lebedev_order=lebedev_order,
        conv_tol=conv_tol, dm0=dm0,
    )
    e_ha = float(mf.e_tot)
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
    dip_mag, _ = qc.com_dipole_debye(mf, symbols, coords_ang)
    dm = mf.make_rdm1()
    return e_ha, grad, dm, dip_mag, time.time() - t0


def compute_exact_hessian(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    eps: float = 78.4,
    grid_level: int = 2,
    lebedev_order: int = 17,
    conv_tol: float = 1e-9,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, Dict[str, Any], float]:
    """Compute exact analytical Hessian and sorted harmonic analysis."""
    t0 = time.time()
    mf = make_mf(
        symbols, coords_ang, basis=basis, charge=charge, spin=0,
        eps=eps, grid_level=grid_level, lebedev_order=lebedev_order,
        conv_tol=conv_tol, dm0=dm0,
    )
    e_ha = float(mf.e_tot)
    dip_mag, dip_vec = qc.com_dipole_debye(mf, symbols, coords_ang)
    h_4d = np.asarray(mf.Hessian().kernel(), dtype=float)
    h_2d = qc.hess_4d_to_2d(h_4d)
    h_2d = 0.5 * (h_2d + h_2d.T)
    har = pyscf_thermo.harmonic_analysis(mf.mol, h_4d)
    freq_au_raw = np.asarray(har["freq_au"])
    freq_cm1_raw = np.asarray(har["freq_wavenumber"])
    norm_modes = np.asarray(har["norm_mode"])

    imag_items = []
    real_items = []
    for idx, (fa, fc) in enumerate(zip(freq_au_raw, freq_cm1_raw)):
        if abs(float(np.imag(fc))) > 1e-6 or float(np.real(fc)) < 0.0:
            mag = abs(float(np.imag(fc))) if abs(float(np.imag(fc))) > 1e-6 else abs(float(np.real(fc)))
            imag_items.append((-mag, idx, -abs(float(np.imag(fa))) if abs(float(np.imag(fa))) > 1e-9 else float(np.real(fa))))
        else:
            real_items.append((float(np.real(fc)), float(np.real(fa))))
    imag_items.sort(key=lambda x: x[0])
    real_items.sort(key=lambda x: x[0])

    sig_imag = [x for x in imag_items if x[0] < -0.5]
    imag_mode_cart = None
    if sig_imag:
        vec = np.real(norm_modes[sig_imag[0][1]]).astype(float)
        nrm = float(np.linalg.norm(vec))
        if nrm > 0:
            vec = vec / nrm
        imag_mode_cart = vec.tolist()

    info = {
        "energy_ha": e_ha,
        "dipole_com_debye": round(dip_mag, 4),
        "dipole_vec_debye": dip_vec,
        "n_imag": len(sig_imag),
        "n_imag_all_neg": len(imag_items),
        "freqs_imag_cm1": [round(x[0], 3) for x in sig_imag],
        "freqs_real_cm1": [round(x[0], 3) for x in real_items],
        "freq_au_real": [round(x[1], 8) for x in real_items],
        "imag_mode_cart": imag_mode_cart,
    }
    return e_ha, h_2d, info, time.time() - t0


def compute_thermo_from_freqs(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    energy_opt_ha: float,
    freq_au_real: Sequence[float],
    freqs_real_cm1: Sequence[float],
    sigma_ideal: int,
    T_K: float,
    qrrho: bool = False,
    e_sp_ha: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute RRHO or Grimme qRRHO solution thermochemistry (1 M + symmetry correction)."""
    mol = qc.build_pyscf_mol(symbols, coords_ang, basis=basis, charge=charge, spin=0)

    class _MockMF:
        def __init__(self, m: gto.Mole, e: float) -> None:
            self.mol = m
            self.e_tot = float(e)
            self.spin = 0

    fa = np.array([float(x) for x in freq_au_real if float(x) > 0.0], dtype=float)
    fc = np.array([float(x) for x in freqs_real_cm1 if float(x) > 0.0], dtype=float)
    th = pyscf_thermo.thermo(_MockMF(mol, energy_opt_ha), fa, float(T_K), 101325.0)
    sigma_pyscf = int(th["sym_number"][0]) if "sym_number" in th else 1
    zpe_ha = float(th["ZPE"][0])
    g_1atm_raw_ha = float(th["G_tot"][0])
    s_tot_cal = float(th["S_tot"][0]) * HA_TO_KCAL * 1000.0
    g_corr_1atm_ha = g_1atm_raw_ha - float(energy_opt_ha)

    if qrrho:
        ds_j = 0.0
        for w in fc:
            if w > 0.0:
                wt = 1.0 / (1.0 + (QRRHO_OMEGA0_CM1 / float(w)) ** 4)
                ds_j += (wt * s_vib_ho_j(float(w), T_K) + (1.0 - wt) * s_vib_rr_j(float(w), T_K)) - s_vib_ho_j(float(w), T_K)
        dg_qrrho_ha = -T_K * (ds_j / NA_SI) / J_PER_HA
        g_corr_1atm_ha += dg_qrrho_ha
        s_tot_cal += ds_j / CAL_TO_J

    std_kcal = std_1atm_to_1m_kcal(T_K)
    sigma_corr_kcal = R_KCAL_MOL_K * T_K * math.log(float(sigma_ideal) / float(sigma_pyscf))
    shift_ha = (std_kcal + sigma_corr_kcal) / HA_TO_KCAL
    g_1m_opt_ha = float(energy_opt_ha) + g_corr_1atm_ha + shift_ha
    g_1m_sp_ha = (float(e_sp_ha) + g_corr_1atm_ha + shift_ha) if e_sp_ha is not None else None
    return {
        "T_K": float(T_K),
        "qrrho": bool(qrrho),
        "sigma_pyscf": sigma_pyscf,
        "sigma_ideal": int(sigma_ideal),
        "sigma_corr_kcal_mol": round(sigma_corr_kcal, 6),
        "std_1atm_to_1M_kcal_mol": round(std_kcal, 6),
        "ZPE_kcal_mol": round(zpe_ha * HA_TO_KCAL, 6),
        "S_tot_cal_mol_K": round(s_tot_cal, 4),
        "G_corr_1atm_ha": g_corr_1atm_ha,
        "G_1M_opt_ha": g_1m_opt_ha,
        "G_1M_sp_ha": g_1m_sp_ha,
        "n_pos_modes": int(len(fa)),
    }


def bfgs_minimize(
    label: str,
    symbols: Sequence[str],
    coords_init_ang: np.ndarray,
    basis: str,
    charge: int,
    eps: float = 78.4,
    grid_level: int = 2,
    lebedev_order: int = 17,
    conv_tol: float = 1e-8,
    fmax_ev_a: float = 0.008,
    max_steps: int = 18,
    max_step_ang: float = 0.12,
    constraint_fn: Optional[Any] = None,
    ckpt_path: Optional[Path] = None,
    wall_budget_s: float = 480.0,
    dm0: Optional[np.ndarray] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Cartesian BFGS minimizer (supports optional exact tangent projection for exploratory scans)."""
    t0 = time.time()
    n = len(symbols)
    x = np.asarray(coords_init_ang, dtype=float).copy() * ANG_TO_BOHR
    if constraint_fn is not None:
        r_val, n_vec = constraint_fn(x)
        # r_val in Bohr, n_vec shape (3N,)
        nn = float(np.dot(n_vec, n_vec))
        if nn > 1e-12:
            x = x - (r_val / nn) * n_vec.reshape(n, 3)

    e_ha, grad, dm0, dip_d, eval_s = eval_energy_grad(
        symbols, x * BOHR_TO_ANG, basis, charge, eps, grid_level, lebedev_order, conv_tol, dm0
    )
    if constraint_fn is not None:
        r_val, n_vec = constraint_fn(x)
        nu = n_vec / float(np.linalg.norm(n_vec))
        g_flat = grad.reshape(-1)
        g_eff = g_flat - float(np.dot(g_flat, nu)) * nu
        g_eff_2d = g_eff.reshape(n, 3)
        c_err_ang = float(abs(r_val) * BOHR_TO_ANG)
    else:
        g_eff_2d = grad
        g_eff = grad.reshape(-1)
        c_err_ang = 0.0

    maxf = float(np.max(np.linalg.norm(g_eff_2d, axis=1))) * HA_BOHR_TO_EV_A
    maxf_raw = float(np.max(np.linalg.norm(grad, axis=1))) * HA_BOHR_TO_EV_A
    rmsf = float(np.sqrt(np.mean(g_eff ** 2))) * HA_BOHR_TO_EV_A

    # Initial inverse Hessian scaled to ~1/0.35 Bohr^2/Ha (~70 eV/A^2)
    h_inv = np.eye(3 * n) * 1.0
    max_step_bohr = max_step_ang * ANG_TO_BOHR
    history = [{
        "step": 0,
        "E_ha": round(e_ha, 8),
        "maxF_eV_A": round(maxf, 6),
        "maxF_raw_eV_A": round(maxf_raw, 6),
        "rmsF_eV_A": round(rmsf, 6),
        "constraint_err_A": round(c_err_ang, 5),
        "dipole_com_D": round(dip_d, 4),
        "eval_s": round(eval_s, 2),
    }]
    log(f"[{label}] step 00: E={e_ha:.7f} maxF={maxf:.5f} (raw={maxf_raw:.5f}) eV/A c_err={c_err_ang:.4f}A {eval_s:.1f}s")
    converged = (maxf <= fmax_ev_a)

    for step in range(1, max_steps + 1):
        if converged:
            break
        if time.time() - t0 > wall_budget_s:
            log(f"[{label}] Wall budget {wall_budget_s:.0f}s hit at step {step-1}.")
            break

        p = -(h_inv @ g_eff)
        if constraint_fn is not None:
            _, n_vec = constraint_fn(x)
            nu = n_vec / float(np.linalg.norm(n_vec))
            p = p - float(np.dot(p, nu)) * nu
        p_2d = p.reshape(n, 3)
        max_atom = float(np.max(np.linalg.norm(p_2d, axis=1)))
        if max_atom > max_step_bohr:
            p = p * (max_step_bohr / max_atom)

        x_old = x.copy()
        g_old = g_eff.copy()
        x = x + p.reshape(n, 3)
        if constraint_fn is not None:
            # Iterative Newton projection onto constraint manifold
            for _ in range(4):
                r_val, n_vec = constraint_fn(x)
                if abs(r_val) * BOHR_TO_ANG < 1e-4:
                    break
                nn = float(np.dot(n_vec, n_vec))
                if nn > 1e-12:
                    x = x - (r_val / nn) * n_vec.reshape(n, 3)

        e_new, grad_new, dm_new, dip_new, eval_s = eval_energy_grad(
            symbols, x * BOHR_TO_ANG, basis, charge, eps, grid_level, lebedev_order, conv_tol, dm0
        )
        # Backtrack once if energy jumped sharply uphill (ignore small numerical noise < 2e-4 Ha)
        if e_new - e_ha > 0.0005 and max_atom > 0.03:
            x = x_old + 0.40 * p.reshape(n, 3)
            if constraint_fn is not None:
                for _ in range(4):
                    r_val, n_vec = constraint_fn(x)
                    if abs(r_val) * BOHR_TO_ANG < 1e-4:
                        break
                    x = x - (r_val / float(np.dot(n_vec, n_vec))) * n_vec.reshape(n, 3)
            e_new, grad_new, dm_new, dip_new, eval_s2 = eval_energy_grad(
                symbols, x * BOHR_TO_ANG, basis, charge, eps, grid_level, lebedev_order, conv_tol, dm0
            )
            eval_s += eval_s2
            h_inv = np.eye(3 * n) * 0.8

        dm0 = dm_new
        e_ha = e_new
        grad = grad_new
        if constraint_fn is not None:
            r_val, n_vec = constraint_fn(x)
            nu = n_vec / float(np.linalg.norm(n_vec))
            g_flat = grad.reshape(-1)
            g_eff_new = g_flat - float(np.dot(g_flat, nu)) * nu
            c_err_ang = float(abs(r_val) * BOHR_TO_ANG)
        else:
            g_eff_new = grad.reshape(-1)
            c_err_ang = 0.0

        s_vec = (x - x_old).reshape(-1)
        y_vec = g_eff_new - g_old
        sy = float(np.dot(s_vec, y_vec))
        if sy > 1e-8:
            rho = 1.0 / sy
            I = np.eye(3 * n)
            V = I - rho * np.outer(s_vec, y_vec)
            h_inv = V @ h_inv @ V.T + rho * np.outer(s_vec, s_vec)
            h_inv = 0.5 * (h_inv + h_inv.T)
        g_eff = g_eff_new
        maxf = float(np.max(np.linalg.norm(g_eff.reshape(n, 3), axis=1))) * HA_BOHR_TO_EV_A
        maxf_raw = float(np.max(np.linalg.norm(grad, axis=1))) * HA_BOHR_TO_EV_A
        rmsf = float(np.sqrt(np.mean(g_eff ** 2))) * HA_BOHR_TO_EV_A
        history.append({
            "step": step,
            "E_ha": round(e_ha, 8),
            "maxF_eV_A": round(maxf, 6),
            "maxF_raw_eV_A": round(maxf_raw, 6),
            "rmsF_eV_A": round(rmsf, 6),
            "constraint_err_A": round(c_err_ang, 5),
            "dipole_com_D": round(dip_new, 4),
            "eval_s": round(eval_s, 2),
        })
        dip_d = dip_new
        log(f"[{label}] step {step:02d}: E={e_ha:.7f} maxF={maxf:.5f} (raw={maxf_raw:.5f}) eV/A c_err={c_err_ang:.4f}A {eval_s:.1f}s")
        if ckpt_path is not None:
            payload = {
                "label": label,
                "symbols": list(symbols),
                "charge": int(charge),
                "basis": basis,
                "eps": float(eps),
                "grid_level": int(grid_level),
                "lebedev_order": int(lebedev_order),
                "coords_ang": (x * BOHR_TO_ANG).tolist(),
                "energy_ha": e_ha,
                "max_force_eV_A": maxf,
                "max_force_raw_eV_A": maxf_raw,
                "rms_force_eV_A": rmsf,
                "dipole_com_debye": round(dip_d, 4),
                "converged": bool(maxf <= fmax_ev_a),
                "history": history,
            }
            if extra_meta:
                payload.update(extra_meta)
            save_json(ckpt_path, payload)
        if maxf <= fmax_ev_a:
            converged = True
            break

    return {
        "label": label,
        "symbols": list(symbols),
        "charge": int(charge),
        "basis": basis,
        "eps": float(eps),
        "grid_level": int(grid_level),
        "lebedev_order": int(lebedev_order),
        "coords_ang": (x * BOHR_TO_ANG).tolist(),
        "energy_ha": float(e_ha),
        "max_force_eV_A": float(maxf),
        "max_force_raw_eV_A": float(maxf_raw),
        "rms_force_eV_A": float(rmsf),
        "dipole_com_debye": round(float(dip_d), 4),
        "converged": bool(converged),
        "n_steps": len(history) - 1,
        "history": history,
        "dm0": dm0,
        "wall_s": round(time.time() - t0, 2),
    }


def make_pt_constraint(i_c: int, i_h: int, i_o: int, target_r_ang: float):
    """Exact analytic constraint `r(x) = d(C-H) - d(H-O) - target_r = 0` in Bohr units."""
    target_bohr = float(target_r_ang) * ANG_TO_BOHR

    def _fn(x_bohr: np.ndarray) -> Tuple[float, np.ndarray]:
        n = x_bohr.shape[0]
        v_ch = x_bohr[i_h] - x_bohr[i_c]
        v_ho = x_bohr[i_o] - x_bohr[i_h]
        d_ch = float(np.linalg.norm(v_ch))
        d_ho = float(np.linalg.norm(v_ho))
        u_ch = v_ch / d_ch
        u_ho = v_ho / d_ho
        r_err = (d_ch - d_ho) - target_bohr
        grad_c = np.zeros((n, 3), dtype=float)
        # d(d_ch)/dx_c = -u_ch, d(d_ch)/dx_h = +u_ch
        grad_c[i_c] += -u_ch
        grad_c[i_h] += u_ch
        # d(-d_ho)/dx_h = +u_ho, d(-d_ho)/dx_o = -u_ho
        grad_c[i_h] += u_ho
        grad_c[i_o] += -u_ho
        return r_err, grad_c.reshape(-1)

    return _fn


def geom_metrics(coords_ang: np.ndarray, has_w1: bool = False) -> Dict[str, float]:
    """Key internal distances/angles for `glycolaldehyde (0..7) + OH- (8,9) [+ H2O (10,11,12)]`."""
    c = np.asarray(coords_ang, dtype=float)
    d = {
        "d_C1_O1_A": round(float(np.linalg.norm(c[0] - c[1])), 4),
        "d_C1_C2_A": round(float(np.linalg.norm(c[0] - c[3])), 4),
        "d_C2_O4_A": round(float(np.linalg.norm(c[3] - c[4])), 4),
        "d_C2_H5_A": round(float(np.linalg.norm(c[3] - c[5])), 4),
        "d_H5_OOH_A": round(float(np.linalg.norm(c[5] - c[8])), 4),
        "r_PT_A": round(float(np.linalg.norm(c[3] - c[5]) - np.linalg.norm(c[5] - c[8])), 4),
        "d_OOH_HOH_A": round(float(np.linalg.norm(c[8] - c[9])), 4),
        "d_O4_H7_A": round(float(np.linalg.norm(c[4] - c[7])), 4),
        "d_O1_H7_A": round(float(np.linalg.norm(c[1] - c[7])), 4),
        "d_OOH_H7_A": round(float(np.linalg.norm(c[8] - c[7])), 4),
        "d_OOH_O4_A": round(float(np.linalg.norm(c[8] - c[4])), 4),
        "ang_C2_H5_OOH_deg": round(angle_deg(c[3], c[5], c[8]), 2),
        "dih_O1_C1_C2_O4_deg": round(dihedral_deg(c[1], c[0], c[3], c[4]), 2),
    }
    if has_w1 and len(c) >= 13:
        d.update({
            "d_Ow_Hw1_A": round(float(np.linalg.norm(c[10] - c[11])), 4),
            "d_Hw1_OOH_A": round(float(np.linalg.norm(c[11] - c[8])), 4),
            "d_Ow_OOH_A": round(float(np.linalg.norm(c[10] - c[8])), 4),
            "d_Ow_H5_A": round(float(np.linalg.norm(c[10] - c[5])), 4),
        })
    return d


def build_initial_seed(r_target_ang: float = 0.0, add_w1: bool = False) -> Tuple[List[str], np.ndarray]:
    """Build collinear `C2-H5...O_OH` initial complex from verified glycolaldehyde checkpoint."""
    ga = json.loads((CKPT_DIR / "s4_shard_c_glycolaldehyde.json").read_text())
    syms = list(ga["symbols"]) + ["O", "H"]
    xyz = np.array(ga["coords_ang"], dtype=float)
    c2, h5, o4 = xyz[3], xyz[5], xyz[4]
    u = (h5 - c2) / float(np.linalg.norm(h5 - c2))
    # Solve d_ch + d_ho = 2.50 A at TS-like region, expanding cleanly at larger |r|
    sum_d = max(2.50, abs(r_target_ang) + 2.02)
    d_ch = 0.5 * (sum_d + r_target_ang)
    d_ho = 0.5 * (sum_d - r_target_ang)
    h5_new = c2 + d_ch * u
    o_oh = h5_new + d_ho * u

    v_perp = np.cross(u, np.array([1.0, 0.0, 0.0]))
    if np.linalg.norm(v_perp) < 0.2:
        v_perp = np.cross(u, np.array([0.0, 1.0, 0.0]))
    v_perp = v_perp / float(np.linalg.norm(v_perp))
    if np.dot(v_perp, o_oh - o4) < 0.0:
        v_perp = -v_perp
    h_oh = o_oh + 0.97 * (math.cos(math.radians(72.0)) * u + math.sin(math.radians(72.0)) * v_perp)

    coords = xyz.copy()
    coords[5] = h5_new
    coords = np.vstack([coords, o_oh, h_oh])

    if add_w1:
        # Add 1 explicit water donating an H-bond to O_OH on the solvent-exposed side (away from GA)
        v_perp2 = np.cross(u, v_perp)
        v_perp2 = v_perp2 / float(np.linalg.norm(v_perp2))
        if np.dot(v_perp2, o_oh - xyz[0]) < 0.0:
            v_perp2 = -v_perp2
        dir_w = (0.35 * u + 0.55 * v_perp + 0.75 * v_perp2)
        dir_w = dir_w / float(np.linalg.norm(dir_w))
        hw1 = o_oh + 1.72 * dir_w
        ow = hw1 + 0.99 * dir_w
        # Second H of water angled ~104.5 deg away from H5 and O4
        v_tan = np.cross(dir_w, u)
        v_tan = v_tan / float(np.linalg.norm(v_tan))
        if np.dot(v_tan, ow - xyz[0]) < 0.0:
            v_tan = -v_tan
        hw2 = ow + 0.96 * (math.cos(math.radians(104.5)) * (-dir_w) + math.sin(math.radians(104.5)) * v_tan)
        syms = syms + ["O", "H", "H"]
        coords = np.vstack([coords, ow, hw1, hw2])

    return syms, coords


def build_tr_basis(coords_bohr: np.ndarray) -> np.ndarray:
    n = coords_bohr.shape[0]
    com = np.mean(coords_bohr, axis=0)
    r = coords_bohr - com
    vecs = []
    for a in range(3):
        v = np.zeros((n, 3))
        v[:, a] = 1.0
        vecs.append(v.reshape(-1))
    for axis in np.eye(3):
        vecs.append(np.cross(r, axis[None, :]).reshape(-1))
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
        phi = max(0.0, min(1.0, (ydx * ydx) / (y2 * dx2)))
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
    trust_radius_bohr: float = 0.20,
    max_atom_step_bohr: float = 0.22,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    n = coords_bohr.shape[0]
    dim = 3 * n
    Q_tr = build_tr_basis(coords_bohr)
    P = np.eye(dim) - Q_tr @ Q_tr.T
    evals_p, evecs_p = np.linalg.eigh(P)
    U_int = evecs_p[:, evals_p > 0.5]
    H_int = 0.5 * (U_int.T @ hess_bohr @ U_int + (U_int.T @ hess_bohr @ U_int).T)
    g_int = U_int.T @ grad_bohr.reshape(-1)
    evals, evecs = np.linalg.eigh(H_int)
    F = evecs.T @ g_int

    n_neg = int(np.sum(evals < -1e-4))
    if prev_follow_vec is not None:
        cart_modes = U_int @ evecs
        overlaps = np.abs(cart_modes.T @ prev_follow_vec.reshape(-1))
        follow_idx = int(np.argmax(overlaps))
        best_ov = float(overlaps[follow_idx])
        if best_ov < 0.35:
            follow_idx = 0
    else:
        follow_idx = 0
        best_ov = 1.0

    b_k = float(evals[follow_idx])
    f_k = float(F[follow_idx])
    lam_p = float(np.linalg.eigvalsh(np.array([[b_k, f_k], [f_k, 0.0]], dtype=float))[-1])
    denom_p = b_k - lam_p
    mode_cap = max(0.08, min(0.18, trust_radius_bohr))
    dx_k = -np.sign(f_k) * min(0.04, trust_radius_bohr) if abs(denom_p) < 1e-10 else float(np.clip(-f_k / denom_p, -mode_cap, mode_cap))

    other_idx = [i for i in range(len(evals)) if i != follow_idx]
    b_o, f_o = evals[other_idx], F[other_idx]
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
        dx_mode[j] = 0.0 if abs(denom) < 1e-10 else float(np.clip(-float(f_o[j_loc]) / denom, -mode_cap, mode_cap))

    dx_cart = U_int @ (evecs @ dx_mode)
    step_norm = float(np.linalg.norm(dx_cart))
    max_atom = float(np.max(np.linalg.norm(dx_cart.reshape(n, 3), axis=1)))
    scale = 1.0
    if step_norm > trust_radius_bohr:
        scale = min(scale, trust_radius_bohr / step_norm)
    if max_atom * scale > max_atom_step_bohr:
        scale = min(scale, max_atom_step_bohr / max_atom)
    dx_cart = dx_cart * scale
    dx_int_sc = U_int.T @ dx_cart
    de_pred_ha = float(np.dot(g_int, dx_int_sc) + 0.5 * np.dot(dx_int_sc, H_int @ dx_int_sc))
    follow_vec = U_int @ evecs[:, follow_idx]
    follow_vec = follow_vec / float(np.linalg.norm(follow_vec))
    info = {
        "n_neg_evals_hess": n_neg,
        "follow_idx": follow_idx,
        "follow_eval_ha_bohr2": round(b_k, 6),
        "lowest3_evals": [round(float(x), 6) for x in evals[:3]],
        "follow_overlap": round(best_ov, 4),
        "scale": round(scale, 4),
        "max_atom_step_A": round(float(np.max(np.linalg.norm(dx_cart.reshape(n, 3), axis=1))) * BOHR_TO_ANG, 5),
        "dE_pred_ha": de_pred_ha,
    }
    return dx_cart.reshape(n, 3), follow_vec, info


# ---------------------------------------------------------------------------
# Stage 1: Apples-to-apples def2-SVPD -> def2-TZVPD monomers
# ---------------------------------------------------------------------------
def sp_tzvpd_pair(symbols: Sequence[str], coords_ang: np.ndarray, charge: int, grid_level: int = 2) -> Dict[str, Any]:
    t0 = time.time()
    mf78 = make_mf(symbols, coords_ang, basis="def2-TZVPD", charge=charge, spin=0, eps=78.4, grid_level=grid_level, lebedev_order=17, conv_tol=1e-9)
    e78 = float(mf78.e_tot)
    d78, dv78 = qc.com_dipole_debye(mf78, symbols, coords_ang)
    dm0 = mf78.make_rdm1()
    t1 = time.time()
    mf60 = make_mf(symbols, coords_ang, basis="def2-TZVPD", charge=charge, spin=0, eps=60.9, grid_level=grid_level, lebedev_order=17, conv_tol=1e-9, dm0=dm0)
    e60 = float(mf60.e_tot)
    d60, dv60 = qc.com_dipole_debye(mf60, symbols, coords_ang)
    t2 = time.time()
    return {
        "basis": "def2-TZVPD",
        "grid_level": int(grid_level),
        "lebedev_order": 17,
        "auxbasis": qc.DF_AUXBASIS,
        "n_ao": int(mf78.mol.nao),
        "eps_78_4": {"energy_ha": e78, "dipole_com_debye": round(d78, 4), "dipole_vec_debye": dv78, "wall_s": round(t1 - t0, 2)},
        "eps_60_9": {"energy_ha": e60, "dipole_com_debye": round(d60, 4), "dipole_vec_debye": dv60, "wall_s": round(t2 - t1, 2)},
        "delta_eps_60_9_minus_78_4_kcal_mol": round((e60 - e78) * HA_TO_KCAL, 4),
    }


def stage_monomers(skip_ga_hess: bool = False) -> Dict[str, Any]:
    """Ensure all 4 monomers (`OH-`, `H2O`, `glycolaldehyde`, `enolate-`) are apples-to-apples SVPD -> TZVPD(g=2)."""
    data = load_json_if_exists(CKPT_MONOMERS) or {"schema_version": "1.0", "monomers": {}}
    mons = data["monomers"]

    # 1. OH_minus_SVPD (2 atoms, q=-1) — fresh opt + exact Hessian + TZVPD(g=2)
    if "OH_minus_SVPD" not in mons:
        s4 = json.loads((RESULTS_DIR / "sprint4_formose_valleys.json").read_text())["valleys"]["OH_minus_SVPD"]
        syms, c0 = s4["symbols"], np.array(s4["coords_ang"], dtype=float)
        opt = bfgs_minimize("mono_OH_SVPD", syms, c0, "def2-SVPD", -1, 78.4, 2, 17, 1e-9, 0.005, max_steps=6)
        e_h, _, hinfo, hs = compute_exact_hessian(syms, np.array(opt["coords_ang"]), "def2-SVPD", -1, 78.4, 2, 17, 1e-9, opt["dm0"])
        assert hinfo["n_imag"] == 0, f"OH- had n_imag={hinfo['n_imag']}"
        sp = sp_tzvpd_pair(syms, np.array(opt["coords_ang"]), -1, grid_level=2)
        mons["OH_minus_SVPD"] = _pack_monomer("OH_minus_SVPD", syms, -1, 1, opt, hinfo, hs, sp)
        save_json(CKPT_MONOMERS, data)
        log(f"[mono] OH_minus_SVPD done: E_svpd={e_h:.8f}, E_tzvpd78={sp['eps_78_4']['energy_ha']:.8f}, nu={hinfo['freqs_real_cm1']}")

    # 2. H2O_SVPD (3 atoms, q=0) — fresh SVPD opt + exact Hessian + TZVPD(g=2)
    if "H2O_SVPD" not in mons:
        s4 = json.loads((RESULTS_DIR / "sprint4_formose_valleys.json").read_text())["valleys"]["H2O"]
        syms, c0 = s4["symbols"], np.array(s4["coords_ang"], dtype=float)
        opt = bfgs_minimize("mono_H2O_SVPD", syms, c0, "def2-SVPD", 0, 78.4, 2, 17, 1e-9, 0.005, max_steps=8)
        e_h, _, hinfo, hs = compute_exact_hessian(syms, np.array(opt["coords_ang"]), "def2-SVPD", 0, 78.4, 2, 17, 1e-9, opt["dm0"])
        assert hinfo["n_imag"] == 0, f"H2O had n_imag={hinfo['n_imag']}"
        sp = sp_tzvpd_pair(syms, np.array(opt["coords_ang"]), 0, grid_level=2)
        mons["H2O_SVPD"] = _pack_monomer("H2O_SVPD", syms, 0, 2, opt, hinfo, hs, sp)
        save_json(CKPT_MONOMERS, data)
        log(f"[mono] H2O_SVPD done: E_svpd={e_h:.8f}, E_tzvpd78={sp['eps_78_4']['energy_ha']:.8f}, nu={hinfo['freqs_real_cm1']}")

    # 3. glycolaldehyde_enolate_SVPD (7 atoms, q=-1) — verified SVPD opt+hess from shard C, SP TZVPD(g=2)
    if "glycolaldehyde_enolate_SVPD" not in mons:
        en = json.loads((CKPT_DIR / "s4_shard_c_glycolaldehyde_enolate_SVPD.json").read_text())
        assert en["opt_basis"] == "def2-SVPD" and en["n_imag"] == 0
        syms, coords = en["symbols"], np.array(en["coords_ang"], dtype=float)
        sp = sp_tzvpd_pair(syms, coords, -1, grid_level=2)
        en_hess = json.loads((CKPT_DIR / "s4_shard_c_glycolaldehyde_enolate_SVPD_hess.json").read_text()) if (CKPT_DIR / "s4_shard_c_glycolaldehyde_enolate_SVPD_hess.json").exists() else {}
        freqs_cm1 = list(en["freqs_cm1"])
        # Exact PySCF harmonic_analysis freq_au factor = HARTREE2WAVENUMBER / sqrt(ATOMIC_MASS / E_MASS)
        freq_au = en_hess.get("freq_au_real") or [w / 5140.48713849337 for w in freqs_cm1]
        hinfo = {
            "energy_ha": float(en["energy_ha_opt"]),
            "dipole_com_debye": float(en["dipole_debye_opt"]),
            "n_imag": 0,
            "freqs_imag_cm1": [],
            "freqs_real_cm1": freqs_cm1,
            "freq_au_real": freq_au,
            "source_checkpoint": "results/rung4_self_copying_loop/checkpoints/s4_shard_c_glycolaldehyde_enolate_SVPD.json",
        }
        opt_stub = {
            "coords_ang": en["coords_ang"],
            "energy_ha": float(en["energy_ha_opt"]),
            "max_force_eV_A": float(en["max_force_eV_A"]),
            "converged": True,
            "source": "reused_verified_s4_shard_c_SVPD_g2_l17",
        }
        mons["glycolaldehyde_enolate_SVPD"] = _pack_monomer("glycolaldehyde_enolate_SVPD", syms, -1, 1, opt_stub, hinfo, float(en.get("wall_s_hessian", 0.0)), sp)
        save_json(CKPT_MONOMERS, data)
        log(f"[mono] enolate_SVPD SP(g=2) done: E_tzvpd78={sp['eps_78_4']['energy_ha']:.8f}, E_tzvpd60={sp['eps_60_9']['energy_ha']:.8f}")

    # 4. glycolaldehyde_SVPD (8 atoms, q=0) — optimize at def2-SVPD g=2 l=17, optional exact Hessian, SP TZVPD g=2
    if "glycolaldehyde_SVPD" not in mons:
        ga = json.loads((CKPT_DIR / "s4_shard_c_glycolaldehyde.json").read_text())
        syms, c0 = ga["symbols"], np.array(ga["coords_ang"], dtype=float)
        opt = bfgs_minimize("mono_GA_SVPD", syms, c0, "def2-SVPD", 0, 78.4, 2, 17, 1e-9, 0.008, max_steps=10)
        coords_opt = np.array(opt["coords_ang"], dtype=float)
        if not skip_ga_hess:
            _, _, hinfo, hs = compute_exact_hessian(syms, coords_opt, "def2-SVPD", 0, 78.4, 2, 17, 1e-9, opt["dm0"])
            assert hinfo["n_imag"] == 0, f"glycolaldehyde_SVPD had n_imag={hinfo['n_imag']}"
        else:
            ga_hess = json.loads((CKPT_DIR / "s4_shard_c_glycolaldehyde_hess.json").read_text()) if (CKPT_DIR / "s4_shard_c_glycolaldehyde_hess.json").exists() else {}
            freqs_cm1 = list(ga["freqs_cm1"])
            freq_au = [w / 5140.48713849337 for w in freqs_cm1]
            hinfo = {
                "energy_ha": float(opt["energy_ha"]),
                "dipole_com_debye": float(opt["dipole_com_debye"]),
                "n_imag": 0,
                "freqs_imag_cm1": [],
                "freqs_real_cm1": freqs_cm1,
                "freq_au_real": freq_au,
                "note": "Hessian frequencies reused from verified def2-SVP N_imag=0 glycolaldehyde (SVPD Hessian pending)",
                "source_checkpoint": "results/rung4_self_copying_loop/checkpoints/s4_shard_c_glycolaldehyde.json",
            }
            hs = 0.0
        sp = sp_tzvpd_pair(syms, coords_opt, 0, grid_level=2)
        mons["glycolaldehyde_SVPD"] = _pack_monomer("glycolaldehyde_SVPD", syms, 0, 1, opt, hinfo, hs, sp)
        save_json(CKPT_MONOMERS, data)
        log(f"[mono] glycolaldehyde_SVPD done: E_svpd={opt['energy_ha']:.8f}, E_tzvpd78={sp['eps_78_4']['energy_ha']:.8f}")

    # Summary reaction free energy of separated monomers
    ga_m, oh_m = mons["glycolaldehyde_SVPD"], mons["OH_minus_SVPD"]
    en_m, w_m = mons["glycolaldehyde_enolate_SVPD"], mons["H2O_SVPD"]
    rxn = {}
    for tkey, spk in [("298K_eps78p4", "eps_78_4"), ("353K_eps60p9", "eps_60_9")]:
        dE = (en_m["sp_tzvpd"][spk]["energy_ha"] + w_m["sp_tzvpd"][spk]["energy_ha"]
              - ga_m["sp_tzvpd"][spk]["energy_ha"] - oh_m["sp_tzvpd"][spk]["energy_ha"]) * HA_TO_KCAL
        dG_rrho = (en_m[f"thermo_{tkey}_rrho"]["G_1M_sp_ha"] + w_m[f"thermo_{tkey}_rrho"]["G_1M_sp_ha"]
                   - ga_m[f"thermo_{tkey}_rrho"]["G_1M_sp_ha"] - oh_m[f"thermo_{tkey}_rrho"]["G_1M_sp_ha"]) * HA_TO_KCAL
        dG_qrrho = (en_m[f"thermo_{tkey}_qrrho"]["G_1M_sp_ha"] + w_m[f"thermo_{tkey}_qrrho"]["G_1M_sp_ha"]
                    - ga_m[f"thermo_{tkey}_qrrho"]["G_1M_sp_ha"] - oh_m[f"thermo_{tkey}_qrrho"]["G_1M_sp_ha"]) * HA_TO_KCAL
        rxn[tkey] = {
            "dE_tzvpd_kcal_mol": round(dE, 4),
            "dG_rxn_1M_rrho_kcal_mol": round(dG_rrho, 4),
            "dG_rxn_1M_qrrho_kcal_mol": round(dG_qrrho, 4),
            "dG_rxn_55p5M_H2O_qrrho_kcal_mol": round(dG_qrrho + R_KCAL_MOL_K * (298.15 if "298" in tkey else 353.15) * math.log(qc.BULK_WATER_M), 4),
        }
    data["separated_reaction_thermo"] = rxn
    data["updated_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(CKPT_MONOMERS, data)
    log(f"[mono] Separated rxn GA + OH- -> enolate- + H2O: {json.dumps(rxn)}")
    return data


def _pack_monomer(
    label: str, syms: Sequence[str], charge: int, sigma_ideal: int,
    opt: Dict[str, Any], hinfo: Dict[str, Any], hess_s: float, sp: Dict[str, Any],
) -> Dict[str, Any]:
    coords = np.array(opt["coords_ang"], dtype=float)
    e_opt = float(opt["energy_ha"])
    e78 = float(sp["eps_78_4"]["energy_ha"])
    e60 = float(sp["eps_60_9"]["energy_ha"])
    return {
        "label": label,
        "symbols": list(syms),
        "charge": int(charge),
        "spin": 0,
        "sigma_ideal": int(sigma_ideal),
        "opt_basis": "def2-SVPD",
        "sp_basis": "def2-TZVPD",
        "coords_ang": opt["coords_ang"],
        "energy_ha_svpd": e_opt,
        "max_force_eV_A": float(opt["max_force_eV_A"]),
        "converged": bool(opt["converged"]),
        "n_imag": int(hinfo["n_imag"]),
        "freqs_real_cm1": hinfo["freqs_real_cm1"],
        "freq_au_real": hinfo["freq_au_real"],
        "hess_wall_s": round(hess_s, 2),
        "hess_note": hinfo.get("note", "exact DF-B3LYP/def2-SVPD IEF-PCM(eps=78.4, g=2, l=17)"),
        "sp_tzvpd": sp,
        "thermo_298K_eps78p4_rrho": compute_thermo_from_freqs(syms, coords, "def2-SVPD", charge, e_opt, hinfo["freq_au_real"], hinfo["freqs_real_cm1"], sigma_ideal, 298.15, False, e78),
        "thermo_298K_eps78p4_qrrho": compute_thermo_from_freqs(syms, coords, "def2-SVPD", charge, e_opt, hinfo["freq_au_real"], hinfo["freqs_real_cm1"], sigma_ideal, 298.15, True, e78),
        "thermo_353K_eps60p9_rrho": compute_thermo_from_freqs(syms, coords, "def2-SVPD", charge, e_opt, hinfo["freq_au_real"], hinfo["freqs_real_cm1"], sigma_ideal, 353.15, False, e60),
        "thermo_353K_eps60p9_qrrho": compute_thermo_from_freqs(syms, coords, "def2-SVPD", charge, e_opt, hinfo["freq_au_real"], hinfo["freqs_real_cm1"], sigma_ideal, 353.15, True, e60),
    }


# ---------------------------------------------------------------------------
# Stage 2: Relaxed 1D reaction-coordinate scan (`bare` or `+1 H2O`)
# ---------------------------------------------------------------------------
def stage_scan(add_w1: bool, points: Sequence[float], max_steps_per_pt: int = 4, fmax_ev_a: float = 0.045,
               grid_level: int = 1, lebedev_order: int = 11, conv_tol: float = 1e-7, wall_budget_s: float = 480.0) -> Dict[str, Any]:
    t_start = time.time()
    ckpt_path = CKPT_SCAN_W1 if add_w1 else CKPT_SCAN_BARE
    tag = "w1" if add_w1 else "bare"
    existing = load_json_if_exists(ckpt_path) or {
        "system": f"TS_F1_enol_OH_{tag}",
        "equation": "HOCH2-CHO + OH-·H2O -> [HOCH=CHO]- + 2 H2O" if add_w1 else "HOCH2-CHO + OH- -> [HOCH=CHO]- + H2O",
        "charge": -1,
        "spin": 0,
        "basis": "def2-SVPD",
        "auxbasis": qc.DF_AUXBASIS,
        "solvent_model": "IEF-PCM",
        "eps": 78.4,
        "grid_level": int(grid_level),
        "lebedev_order": int(lebedev_order),
        "coordinate": "r = d(C2-H5) - d(H5-O_OH) [Angstrom]",
        "symmetry_disabled": True,
        "points": {},
    }
    pts_dict = existing["points"]
    last_coords_by_r: Dict[float, np.ndarray] = {float(k): np.array(v["coords_ang"], dtype=float) for k, v in pts_dict.items()}
    dm_cache: Optional[np.ndarray] = None

    for r0 in points:
        r_key = f"{r0:+.2f}"
        if r_key in pts_dict:
            log(f"[scan_{tag}] Skipping already saved r={r_key} A (E={pts_dict[r_key]['energy_ha']:.7f})")
            continue
        rem = wall_budget_s - (time.time() - t_start)
        if rem < 45.0:
            log(f"[scan_{tag}] Stopping cleanly before wall cap (remaining {rem:.1f}s).")
            break

        # Seed from nearest already-computed point in r, else analytic seed
        if last_coords_by_r:
            nearest_r = min(last_coords_by_r.keys(), key=lambda rr: abs(rr - r0))
            if abs(nearest_r - r0) <= 0.55:
                syms, _ = build_initial_seed(r0, add_w1=add_w1)
                c_init = last_coords_by_r[nearest_r].copy()
            else:
                syms, c_init = build_initial_seed(r0, add_w1=add_w1)
        else:
            syms, c_init = build_initial_seed(r0, add_w1=add_w1)

        cons = make_pt_constraint(3, 5, 8, r0)
        res = bfgs_minimize(
            label=f"scan_{tag}_r{r_key}",
            symbols=syms,
            coords_init_ang=c_init,
            basis="def2-SVPD",
            charge=-1,
            eps=78.4,
            grid_level=grid_level,
            lebedev_order=lebedev_order,
            conv_tol=conv_tol,
            fmax_ev_a=fmax_ev_a,
            max_steps=max_steps_per_pt,
            max_step_ang=0.14,
            constraint_fn=cons,
            wall_budget_s=min(rem, 180.0),
            dm0=dm_cache,
        )
        dm_cache = res["dm0"]
        gm = geom_metrics(np.array(res["coords_ang"]), has_w1=add_w1)
        pts_dict[r_key] = {
            "r_target_A": round(float(r0), 3),
            "energy_ha": res["energy_ha"],
            "max_force_perp_eV_A": round(res["max_force_eV_A"], 6),
            "max_force_raw_eV_A": round(res["max_force_raw_eV_A"], 6),
            "dipole_com_debye": res["dipole_com_debye"],
            "converged": res["converged"],
            "n_steps": res["n_steps"],
            "wall_s": res["wall_s"],
            "metrics": gm,
            "coords_ang": res["coords_ang"],
            "history": res["history"],
        }
        last_coords_by_r[float(r0)] = np.array(res["coords_ang"], dtype=float)
        # Recompute relative kcal/mol profile sorted by r
        sorted_keys = sorted(pts_dict.keys(), key=lambda k: float(k))
        e_min = min(pts_dict[k]["energy_ha"] for k in sorted_keys)
        existing["ordered_profile"] = [
            {
                "r_target_A": pts_dict[k]["r_target_A"],
                "r_actual_A": pts_dict[k]["metrics"]["r_PT_A"],
                "energy_ha": pts_dict[k]["energy_ha"],
                "rel_kcal_mol": round((pts_dict[k]["energy_ha"] - e_min) * HA_TO_KCAL, 4),
                "d_C2_H5_A": pts_dict[k]["metrics"]["d_C2_H5_A"],
                "d_H5_OOH_A": pts_dict[k]["metrics"]["d_H5_OOH_A"],
                "d_OOH_H7_A": pts_dict[k]["metrics"]["d_OOH_H7_A"],
                "ang_C2_H5_OOH_deg": pts_dict[k]["metrics"]["ang_C2_H5_OOH_deg"],
                "maxF_perp_eV_A": pts_dict[k]["max_force_perp_eV_A"],
                "maxF_raw_eV_A": pts_dict[k]["max_force_raw_eV_A"],
            }
            for k in sorted_keys
        ]
        existing["symbols"] = syms
        existing["updated_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(ckpt_path, existing)
        log(f"[scan_{tag}] Saved r={r_key}: E={res['energy_ha']:.7f} d(C-H)={gm['d_C2_H5_A']} d(H-O)={gm['d_H5_OOH_A']} ang={gm['ang_C2_H5_OOH_deg']} OOH-H7={gm['d_OOH_H7_A']}")

    if "ordered_profile" in existing:
        log(f"[scan_{tag}] Profile summary:")
        for row in existing["ordered_profile"]:
            log(f"  r={row['r_target_A']:+.2f} (act {row['r_actual_A']:+.3f}) A | E={row['energy_ha']:.7f} Ha | rel={row['rel_kcal_mol']:+.3f} kcal/mol | dCH={row['d_C2_H5_A']} dHO={row['d_H5_OOH_A']} maxFp={row['maxF_perp_eV_A']:.4f} maxFr={row['maxF_raw_eV_A']:.4f}")
    return existing


# ---------------------------------------------------------------------------
# Stage 3: Unconstrained collapse check from reactant side
# ---------------------------------------------------------------------------
def stage_unconstrained(add_w1: bool, start_r_key: str = "-0.80", max_steps: int = 10,
                        grid_level: int = 1, lebedev_order: int = 11, fmax_ev_a: float = 0.015,
                        wall_budget_s: float = 480.0) -> Dict[str, Any]:
    tag = "w1" if add_w1 else "bare"
    scan_path = CKPT_SCAN_W1 if add_w1 else CKPT_SCAN_BARE
    out_path = CKPT_UNCON_W1 if add_w1 else CKPT_UNCON_BARE
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        syms = prev["symbols"]
        c0 = np.array(prev["coords_ang"], dtype=float)
        log(f"[uncon_{tag}] Resuming from {rel_path_str(out_path)} (E={prev['energy_ha']:.7f}, maxF={prev['max_force_eV_A']:.5f})")
    else:
        sc = json.loads(scan_path.read_text())
        syms = sc["symbols"]
        pt = sc["points"][start_r_key]
        c0 = np.array(pt["coords_ang"], dtype=float)
        log(f"[uncon_{tag}] Starting unconstrained BFGS from scan r={start_r_key} (E={pt['energy_ha']:.7f})")

    res = bfgs_minimize(
        label=f"uncon_{tag}_from_{start_r_key}",
        symbols=syms,
        coords_init_ang=c0,
        basis="def2-SVPD",
        charge=-1,
        eps=78.4,
        grid_level=grid_level,
        lebedev_order=lebedev_order,
        conv_tol=1e-8 if grid_level == 1 else 1e-9,
        fmax_ev_a=fmax_ev_a,
        max_steps=max_steps,
        max_step_ang=0.14,
        constraint_fn=None,
        ckpt_path=out_path,
        wall_budget_s=wall_budget_s,
        extra_meta={"start_r_key": start_r_key, "metrics_init": geom_metrics(c0, has_w1=add_w1)},
    )
    res.pop("dm0", None)
    res["start_r_key"] = start_r_key
    res["metrics_final"] = geom_metrics(np.array(res["coords_ang"]), has_w1=add_w1)
    save_json(out_path, res)
    log(f"[uncon_{tag}] Final: E={res['energy_ha']:.7f}, maxF={res['max_force_eV_A']:.5f}, metrics={res['metrics_final']}")
    return res


# ---------------------------------------------------------------------------
# Stage 4: Unconstrained Baker P-RFO + exact Hessian (if a saddle exists)
# ---------------------------------------------------------------------------
def stage_prfo(add_w1: bool, start_r_key: str, max_steps: int = 8, wall_budget_s: float = 480.0,
               grid_level: int = 1, lebedev_order: int = 11) -> Dict[str, Any]:
    tag = "w1" if add_w1 else "bare"
    scan_path = CKPT_SCAN_W1 if add_w1 else CKPT_SCAN_BARE
    prfo_path = CKPT_PRFO_W1 if add_w1 else CKPT_PRFO_BARE
    hess_path = CKPT_HESS_W1 if add_w1 else CKPT_HESS_BARE
    t0 = time.time()

    if prfo_path.exists():
        prev = json.loads(prfo_path.read_text())
        syms = prev["symbols"]
        coords_bohr = np.array(prev["coords_ang"], dtype=float) * ANG_TO_BOHR
        H = np.array(prev["H_2d"], dtype=float) if "H_2d" in prev else None
        follow_vec = np.array(prev["follow_vec"], dtype=float) if prev.get("follow_vec") else None
        history = list(prev.get("history", []))
    else:
        sc = json.loads(scan_path.read_text())
        syms = sc["symbols"]
        coords_bohr = np.array(sc["points"][start_r_key]["coords_ang"], dtype=float) * ANG_TO_BOHR
        H = None
        follow_vec = None
        history = []

    if H is None:
        if hess_path.exists():
            hc = json.loads(hess_path.read_text())
            H = np.array(hc["H_2d"], dtype=float)
            log(f"[prfo_{tag}] Loaded initial Hessian from {rel_path_str(hess_path)}")
            e_ha, grad_2d, dm0, dip_d, es = eval_energy_grad(syms, coords_bohr * BOHR_TO_ANG, "def2-SVPD", -1, 78.4, grid_level, lebedev_order, 1e-9)
            maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
        else:
            log(f"[prfo_{tag}] Single-SCF + grad + exact initial Hessian (g={grid_level}, l={lebedev_order})...")
            t_h0 = time.time()
            mf = make_mf(syms, coords_bohr * BOHR_TO_ANG, basis="def2-SVPD", charge=-1, spin=0, eps=78.4, grid_level=grid_level, lebedev_order=lebedev_order, conv_tol=1e-9)
            e_ha = float(mf.e_tot)
            dm0 = mf.make_rdm1()
            grad_2d = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
            dip_d, dip_vec = qc.com_dipole_debye(mf, syms, coords_bohr * BOHR_TO_ANG)
            maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
            log(f"[prfo_{tag}] Init SCF+grad done in {time.time()-t_h0:.1f}s: E={e_ha:.7f} maxF={maxf:.5f} eV/A dip={dip_d:.3f} D")
            t_h1 = time.time()
            h_4d = np.asarray(mf.Hessian().kernel(), dtype=float)
            H = qc.hess_4d_to_2d(h_4d)
            H = 0.5 * (H + H.T)
            har = pyscf_thermo.harmonic_analysis(mf.mol, h_4d)
            freq_au_raw = np.asarray(har["freq_au"])
            freq_cm1_raw = np.asarray(har["freq_wavenumber"])
            norm_modes = np.asarray(har["norm_mode"])
            imag_items = []
            real_items = []
            for idx, (fa, fc) in enumerate(zip(freq_au_raw, freq_cm1_raw)):
                if abs(float(np.imag(fc))) > 1e-6 or float(np.real(fc)) < 0.0:
                    mag = abs(float(np.imag(fc))) if abs(float(np.imag(fc))) > 1e-6 else abs(float(np.real(fc)))
                    imag_items.append((-mag, idx, -abs(float(np.imag(fa))) if abs(float(np.imag(fa))) > 1e-9 else float(np.real(fa))))
                else:
                    real_items.append((float(np.real(fc)), float(np.real(fa))))
            imag_items.sort(key=lambda x: x[0])
            real_items.sort(key=lambda x: x[0])
            sig_imag = [x for x in imag_items if x[0] < -0.5]
            imag_mode_cart = None
            if sig_imag:
                vec = np.real(norm_modes[sig_imag[0][1]]).astype(float)
                nrm = float(np.linalg.norm(vec))
                if nrm > 0:
                    vec = vec / nrm
                imag_mode_cart = vec.tolist()
            hinfo = {
                "energy_ha": e_ha,
                "dipole_com_debye": round(dip_d, 4),
                "dipole_vec_debye": dip_vec,
                "max_force_eV_A": round(maxf, 6),
                "n_imag": len(sig_imag),
                "n_imag_all_neg": len(imag_items),
                "freqs_imag_cm1": [round(x[0], 3) for x in sig_imag],
                "freqs_real_cm1": [round(x[0], 3) for x in real_items],
                "freq_au_real": [round(x[1], 8) for x in real_items],
                "imag_mode_cart": imag_mode_cart,
            }
            hs = time.time() - t_h1
            save_json(hess_path, {"symbols": syms, "coords_ang": (coords_bohr * BOHR_TO_ANG).tolist(), "grid_level": grid_level, "lebedev_order": lebedev_order, "H_2d": H.tolist(), "hess_wall_s": round(hs, 2), **hinfo})
            log(f"[prfo_{tag}] Initial Hessian done in {hs:.1f}s: n_imag={hinfo['n_imag']}, imag={hinfo['freqs_imag_cm1']}, low_real={hinfo['freqs_real_cm1'][:3]}")
            if sig_imag and imag_mode_cart is not None:
                follow_vec = np.array(imag_mode_cart, dtype=float)
    else:
        e_ha, grad_2d, dm0, dip_d, es = eval_energy_grad(syms, coords_bohr * BOHR_TO_ANG, "def2-SVPD", -1, 78.4, grid_level, lebedev_order, 1e-9)
        maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
        log(f"[prfo_{tag}] Resumed at E={e_ha:.7f} maxF={maxf:.5f} eV/A ({es:.1f}s)")

    trust = 0.16
    grad_vec = grad_2d.reshape(-1)
    for step in range(max_steps):
        if maxf <= 0.015:
            break
        if time.time() - t0 > wall_budget_s:
            log(f"[prfo_{tag}] Wall budget reached at step {step}.")
            break
        dx_3d, follow_vec, sinfo = baker_prfo_step(coords_bohr, grad_vec, H, follow_vec, trust_radius_bohr=trust, max_atom_step_bohr=min(0.20, trust * 1.15))
        prev_coords, prev_grad, prev_e = coords_bohr.copy(), grad_vec.copy(), e_ha
        coords_bohr = coords_bohr + dx_3d
        e_ha, grad_2d, dm0, dip_d, es = eval_energy_grad(syms, coords_bohr * BOHR_TO_ANG, "def2-SVPD", -1, 78.4, grid_level, lebedev_order, 1e-9, dm0)
        grad_vec = grad_2d.reshape(-1)
        H = bofill_update(H, (coords_bohr - prev_coords).reshape(-1), grad_vec - prev_grad)
        maxf = float(np.max(np.linalg.norm(grad_2d, axis=1))) * HA_BOHR_TO_EV_A
        de_act = e_ha - prev_e
        ratio = (de_act / sinfo["dE_pred_ha"]) if abs(sinfo["dE_pred_ha"]) > 1e-6 else 1.0
        if 0.5 <= ratio <= 1.8 and sinfo["scale"] < 1.0:
            trust = min(0.22, trust * 1.2)
        elif (ratio < 0.0 or ratio > 3.0) and maxf > 0.03:
            trust = max(0.05, trust * 0.65)
        gm = geom_metrics(coords_bohr * BOHR_TO_ANG, has_w1=add_w1)
        rec = {"step": len(history) + 1, "E_ha": round(e_ha, 8), "maxF_eV_A": round(maxf, 6), "trust_bohr": round(trust, 4), "ratio": round(ratio, 3), "dipole_com_D": round(dip_d, 4), "eval_s": round(es, 2), **sinfo, **gm}
        history.append(rec)
        log(f"[prfo_{tag}] step {rec['step']:02d}: E={e_ha:.7f} maxF={maxf:.5f} nNeg={sinfo['n_neg_evals_hess']} eval={sinfo['follow_eval_ha_bohr2']:+.4f} r={gm['r_PT_A']:+.3f} dCH={gm['d_C2_H5_A']} dHO={gm['d_H5_OOH_A']} {es:.1f}s")
        save_json(prfo_path, {
            "symbols": syms, "grid_level": grid_level, "lebedev_order": lebedev_order,
            "coords_ang": (coords_bohr * BOHR_TO_ANG).tolist(), "energy_ha": e_ha, "max_force_eV_A": maxf,
            "converged": bool(maxf <= 0.015), "dipole_com_debye": round(dip_d, 4),
            "follow_vec": follow_vec.tolist(), "H_2d": H.tolist(), "history": history,
        })
    return json.loads(prfo_path.read_text()) if prfo_path.exists() else {}


# ---------------------------------------------------------------------------
# Stage 5: Final SP analysis + kinetics + pH sweep + comparison report
# ---------------------------------------------------------------------------
def stage_sp_analyze() -> Dict[str, Any]:
    """Compute matched def2-TZVPD(g=2) SPs on scan endpoints/peaks and assemble final JSON."""
    mons_data = load_json_if_exists(CKPT_MONOMERS)
    if not mons_data:
        raise RuntimeError("Run --stage monomers first.")
    mons = mons_data["monomers"]
    scan_bare = load_json_if_exists(CKPT_SCAN_BARE)
    scan_w1 = load_json_if_exists(CKPT_SCAN_W1)
    uncon_bare = load_json_if_exists(CKPT_UNCON_BARE)
    uncon_w1 = load_json_if_exists(CKPT_UNCON_W1)
    prfo_bare = load_json_if_exists(CKPT_PRFO_BARE)
    hess_bare = load_json_if_exists(CKPT_HESS_BARE)

    sp_ckpt_path = CKPT_DIR / f"{CKPT_PREFIX}tzvpd_points.json"
    sp_pts = load_json_if_exists(sp_ckpt_path) or {}

    def _get_or_run_sp(key: str, syms: Sequence[str], coords_ang: List[List[float]]) -> Dict[str, Any]:
        if key not in sp_pts:
            log(f"[sp_analyze] Running def2-TZVPD (g=2, l=17, eps=78.4 & 60.9) for {key}...")
            sp_pts[key] = sp_tzvpd_pair(syms, np.array(coords_ang, dtype=float), -1, grid_level=2)
            save_json(sp_ckpt_path, sp_pts)
        return sp_pts[key]

    # Single-point TZVPD profile for bare scan (if present)
    bare_tzvpd_profile = []
    if scan_bare and "points" in scan_bare:
        syms = scan_bare["symbols"]
        for k in sorted(scan_bare["points"].keys(), key=lambda s: float(s)):
            pt = scan_bare["points"][k]
            sp = _get_or_run_sp(f"bare_scan_{k}", syms, pt["coords_ang"])
            bare_tzvpd_profile.append({
                "r_target_A": pt["r_target_A"],
                "r_actual_A": pt["metrics"]["r_PT_A"],
                "E_svpd_g1_ha": pt["energy_ha"],
                "E_tzvpd_eps78p4_ha": sp["eps_78_4"]["energy_ha"],
                "E_tzvpd_eps60p9_ha": sp["eps_60_9"]["energy_ha"],
                "metrics": pt["metrics"],
            })
        e_min_78 = min(x["E_tzvpd_eps78p4_ha"] for x in bare_tzvpd_profile)
        e_min_60 = min(x["E_tzvpd_eps60p9_ha"] for x in bare_tzvpd_profile)
        e_sep_78 = mons["glycolaldehyde_SVPD"]["sp_tzvpd"]["eps_78_4"]["energy_ha"] + mons["OH_minus_SVPD"]["sp_tzvpd"]["eps_78_4"]["energy_ha"]
        e_sep_60 = mons["glycolaldehyde_SVPD"]["sp_tzvpd"]["eps_60_9"]["energy_ha"] + mons["OH_minus_SVPD"]["sp_tzvpd"]["eps_60_9"]["energy_ha"]
        for x in bare_tzvpd_profile:
            x["rel_vs_min_eps78p4_kcal_mol"] = round((x["E_tzvpd_eps78p4_ha"] - e_min_78) * HA_TO_KCAL, 4)
            x["rel_vs_sep_R_eps78p4_kcal_mol"] = round((x["E_tzvpd_eps78p4_ha"] - e_sep_78) * HA_TO_KCAL, 4)
            x["rel_vs_sep_R_eps60p9_kcal_mol"] = round((x["E_tzvpd_eps60p9_ha"] - e_sep_60) * HA_TO_KCAL, 4)

    # Single-point TZVPD profile for +1 H2O microsolvated scan (if present)
    w1_tzvpd_profile = []
    if scan_w1 and "points" in scan_w1:
        syms_w1 = scan_w1["symbols"]
        for k in sorted(scan_w1["points"].keys(), key=lambda s: float(s)):
            pt = scan_w1["points"][k]
            sp = _get_or_run_sp(f"w1_scan_{k}", syms_w1, pt["coords_ang"])
            w1_tzvpd_profile.append({
                "r_target_A": pt["r_target_A"],
                "r_actual_A": pt["metrics"]["r_PT_A"],
                "E_svpd_g1_ha": pt["energy_ha"],
                "E_tzvpd_eps78p4_ha": sp["eps_78_4"]["energy_ha"],
                "E_tzvpd_eps60p9_ha": sp["eps_60_9"]["energy_ha"],
                "metrics": pt["metrics"],
            })
        e_min_78 = min(x["E_tzvpd_eps78p4_ha"] for x in w1_tzvpd_profile)
        e_sep_78 = (mons["glycolaldehyde_SVPD"]["sp_tzvpd"]["eps_78_4"]["energy_ha"]
                    + mons["OH_minus_SVPD"]["sp_tzvpd"]["eps_78_4"]["energy_ha"]
                    + mons["H2O_SVPD"]["sp_tzvpd"]["eps_78_4"]["energy_ha"])
        e_sep_60 = (mons["glycolaldehyde_SVPD"]["sp_tzvpd"]["eps_60_9"]["energy_ha"]
                    + mons["OH_minus_SVPD"]["sp_tzvpd"]["eps_60_9"]["energy_ha"]
                    + mons["H2O_SVPD"]["sp_tzvpd"]["eps_60_9"]["energy_ha"])
        for x in w1_tzvpd_profile:
            x["rel_vs_min_eps78p4_kcal_mol"] = round((x["E_tzvpd_eps78p4_ha"] - e_min_78) * HA_TO_KCAL, 4)
            x["rel_vs_sep_R_eps78p4_kcal_mol"] = round((x["E_tzvpd_eps78p4_ha"] - e_sep_78) * HA_TO_KCAL, 4)
            x["rel_vs_sep_R_eps60p9_kcal_mol"] = round((x["E_tzvpd_eps60p9_ha"] - e_sep_60) * HA_TO_KCAL, 4)

    # Check if TS was verified vs barrierless downhill
    bare_barrierless = False
    if bare_tzvpd_profile:
        energies = [x["E_tzvpd_eps78p4_ha"] for x in bare_tzvpd_profile]
        # Monotonically decreasing (within 0.2 kcal/mol scan noise)
        bare_barrierless = all((energies[i + 1] - energies[i]) * HA_TO_KCAL <= 0.25 for i in range(len(energies) - 1))

    w1_barrierless = False
    if w1_tzvpd_profile:
        energies_w1 = [x["E_tzvpd_eps78p4_ha"] for x in w1_tzvpd_profile]
        w1_barrierless = all((energies_w1[i + 1] - energies_w1[i]) * HA_TO_KCAL <= 0.25 for i in range(len(energies_w1) - 1))

    # Diffusion-limited bound kinetics & pH sweep (dynamic baseline read from exp23_s1 + exp22_s2)
    refs_dyn = load_reference_baselines()
    kinetics = {}
    for t_label, t_k, eps_ref, k_r09, t_f1w1_yr in [
        ("298K_eps78p4", 298.15, 78.4, refs_dyn["TS_R09_cannizzaro_OH_k_298K_M1_s1"], refs_dyn["canonical_TS_F1_W1_t_half_298K_RRHO_yr"]),
        ("353K_eps60p9", 353.15, 60.9, refs_dyn["TS_R09_cannizzaro_OH_k_353K_M1_s1"], refs_dyn["canonical_TS_F1_W1_t_half_353K_eps60p9_RRHO_yr"]),
    ]:
        pkw = qc.water_pkw(t_k)
        k_diff = qc.water_diffusion_k_bimol(t_k)
        # Check bare scan maximum relative to separated reactants (if uphill > 0, Eyring lower bound too)
        k_eyring_from_scan_max = None
        dE_max_vs_sep_kcal = None
        if bare_tzvpd_profile:
            dE_max_vs_sep_kcal = max(x[f"rel_vs_sep_R_{'eps78p4' if t_k < 320 else 'eps60p9'}_kcal_mol"] for x in bare_tzvpd_profile)
            dE_bound_pos = max(0.0, dE_max_vs_sep_kcal)
            k_tst = (KB_SI * t_k / H_SI) * math.exp(-dE_bound_pos / (R_KCAL_MOL_K * t_k))
            k_eyring_from_scan_max = qc.diffusion_capped_rate(k_tst, t_k, molecularity=2)

        ph_sweep = {}
        for ph in [7.0, 8.0, 9.0, 10.0]:
            oh_m = qc.oh_molarity_from_ph(ph, t_k)
            k_eff_diff_pfo = k_diff * oh_m
            t_half_diff_s = math.log(2.0) / k_eff_diff_pfo
            k_r09_pfo = k_r09 * oh_m
            t_half_r09_s = math.log(2.0) / k_r09_pfo
            ph_sweep[f"pH_{ph:.1f}"] = {
                "OH_M": oh_m,
                "k_pfo_diff_cap_s1": k_eff_diff_pfo,
                "t_half_diff_cap": format_duration(t_half_diff_s),
                "t_half_diff_cap_s": t_half_diff_s,
                "speedup_diff_vs_TS_R09_cannizzaro": round(k_diff / k_r09, 2),
                "speedup_diff_vs_neutral_TS_F1_w1_55p5M": (t_f1w1_yr * 365.25 * 86400.0) / t_half_diff_s,
                "t_half_TS_R09_cannizzaro": format_duration(t_half_r09_s),
            }
        kinetics[t_label] = {
            "T_K": t_k,
            "eps_used": eps_ref,
            "eps_ref_check": qc.water_dielectric_ref(t_k),
            "pKw": pkw,
            "k_diff_M1_s1": k_diff,
            "dE_bare_scan_max_vs_sep_R_kcal_mol": dE_max_vs_sep_kcal,
            "k_diff_capped_from_bare_scan_max_M1_s1": k_eyring_from_scan_max,
            "pH_sweep_diffusion_bound": ph_sweep,
        }

    # Exact Clebsch-Gordan spin check
    spin_check = qc.verify_reaction_spin_balance([0, 0], 0, [0, 0])

    # Unconstrained SP check
    uncon_summary = {}
    for label, udict in [("bare", uncon_bare), ("w1", uncon_w1)]:
        if udict:
            sp_u = _get_or_run_sp(f"uncon_{label}", udict["symbols"], udict["coords_ang"])
            uncon_summary[label] = {
                "start_r_key": udict.get("start_r_key"),
                "converged": udict.get("converged"),
                "n_steps": udict.get("n_steps"),
                "energy_svpd_g1_ha": udict.get("energy_ha"),
                "energy_tzvpd_eps78p4_ha": sp_u["eps_78_4"]["energy_ha"],
                "energy_tzvpd_eps60p9_ha": sp_u["eps_60_9"]["energy_ha"],
                "max_force_eV_A": udict.get("max_force_eV_A"),
                "metrics_init": udict.get("metrics_init"),
                "metrics_final": udict.get("metrics_final", geom_metrics(np.array(udict["coords_ang"]), has_w1=(label == "w1"))),
            }

    # Monomer convergence & newly-verified valley audit flags (Safdi honesty fix)
    monomer_audit_notes = {
        "OH_minus_SVPD": (
            False,
            "Hit max_steps=6 at maxF=0.00548 eV/A (slightly above tighter 0.005 eV/A script target, well below 0.015 eV/A rubric cap); exact SVPD Hessian confirms N_imag=0; re-check of existing valley, NOT counted as newly verified valley.",
        ),
        "H2O_SVPD": (
            True,
            "Converged (maxF=0.00202 eV/A <= 0.005 eV/A) with fresh exact DF-B3LYP/def2-SVPD Hessian (N_imag=0).",
        ),
        "glycolaldehyde_enolate_SVPD": (
            False,
            "Reused previously verified s4_shard_c DF-B3LYP/def2-SVPD valley (maxF=0.00679 eV/A, N_imag=0); NOT counted as newly verified valley in this run.",
        ),
        "glycolaldehyde_SVPD": (
            False,
            "UNCONVERGED (maxF=0.05105 eV/A > 0.015 eV/A rubric cap, opt_converged=false) and reused def2-SVP Hessian (SVPD Hessian pending); NOT counted as a verified valley.",
        ),
    }

    # Assemble main result JSON
    out = {
        "schema_version": "1.0",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "cycle_id": "exp24_rung4_self_copying_loop_marathon",
        "sprint": 1,
        "rung": 4,
        "expert_id": "water_kinetics_physicist",
        "target_id": "TS_F1_enol_OH",
        "ts_verified": False,
        "irc_verified": False,
        "equation_bare": "HOCH2-CHO + OH- -> [HOCH=CHO]- + H2O (10 atoms, q=-1, spin=0)",
        "equation_w1": "HOCH2-CHO + OH-·H2O -> [HOCH=CHO]- + 2 H2O (13 atoms, q=-1, spin=0)",
        "method_opt_scan": "DF-B3LYP/def2-SVPD IEF-PCM(eps=78.4, grid=1, leb=11, def2-universal-jkfit, symmetry=False)",
        "method_sp": "DF-B3LYP/def2-TZVPD//def2-SVPD IEF-PCM(eps=78.4 & 60.9, grid=2, leb=17, def2-universal-jkfit, symmetry=False)",
        "all_anions_strictly_diffuse_svpd_tzvpd": True,
        "symmetry_flag": False,
        "spin_balance": spin_check,
        "monomers_apples_to_apples": {
            "source_checkpoint": rel_path_str(CKPT_MONOMERS),
            "separated_reaction_thermo": mons_data.get("separated_reaction_thermo"),
            "species": {
                k: {
                    "charge": v["charge"],
                    "opt_basis": v["opt_basis"],
                    "sp_basis": v["sp_basis"],
                    "max_force_eV_A": v.get("max_force_eV_A"),
                    "opt_converged": bool(v.get("converged", False)),
                    "newly_verified_valley": bool(monomer_audit_notes.get(k, (False, ""))[0]),
                    "convergence_caveat": monomer_audit_notes.get(k, (False, ""))[1],
                    "n_imag": v["n_imag"],
                    "energy_ha_svpd": v["energy_ha_svpd"],
                    "E_tzvpd_eps78p4_ha": v["sp_tzvpd"]["eps_78_4"]["energy_ha"],
                    "E_tzvpd_eps60p9_ha": v["sp_tzvpd"]["eps_60_9"]["energy_ha"],
                    "G_1M_qrrho_298K_eps78p4_ha": v["thermo_298K_eps78p4_qrrho"]["G_1M_sp_ha"],
                    "G_1M_qrrho_353K_eps60p9_ha": v["thermo_353K_eps60p9_qrrho"]["G_1M_sp_ha"],
                    "hess_note": v["hess_note"],
                }
                for k, v in mons.items()
            },
        },
        "bare_oh_scan": {
            "source_checkpoint": rel_path_str(CKPT_SCAN_BARE),
            "is_monotonically_downhill_tzvpd": bool(bare_barrierless),
            "profile_svpd_g1": scan_bare.get("ordered_profile", []) if scan_bare else [],
            "profile_tzvpd_g2": bare_tzvpd_profile,
        },
        "microsolvated_w1_scan": {
            "source_checkpoint": rel_path_str(CKPT_SCAN_W1) if scan_w1 else None,
            "is_monotonically_downhill_tzvpd": bool(w1_barrierless) if scan_w1 else None,
            "profile_svpd_g1": scan_w1.get("ordered_profile", []) if scan_w1 else [],
            "profile_tzvpd_g2": w1_tzvpd_profile,
        },
        "unconstrained_collapse_checks": uncon_summary,
        "prfo_bare_status": {k: v for k, v in (prfo_bare or {}).items() if k not in ("H_2d", "follow_vec", "coords_ang")},
        "hess_bare_status": {k: v for k, v in (hess_bare or {}).items() if k not in ("H_2d", "imag_mode_cart")},
        "kinetics_and_ph_sweep": kinetics,
        "references_compared": {
            "TS_R09_cannizzaro_OH_k_298K_M1_s1": refs_dyn["TS_R09_cannizzaro_OH_k_298K_M1_s1"],
            "TS_R09_cannizzaro_OH_k_353K_M1_s1": refs_dyn["TS_R09_cannizzaro_OH_k_353K_M1_s1"],
            "TS_F1_enol_w1_neutral_t_half_55p5M_298K_exp23_RRHO_yr": refs_dyn.get("exp23_s1_TS_F1_enol_w1_sep_55p5M_298K_RRHO_yr"),
            "TS_F1_enol_w1_neutral_t_half_55p5M_353K_eps60p9_exp23_RRHO_yr": refs_dyn.get("exp23_s1_TS_F1_enol_w1_sep_55p5M_353K_eps60p9_RRHO_yr"),
            "TS_F1_enol_w1_neutral_t_half_complex_298K_exp23_RRHO_yr": refs_dyn.get("exp23_s1_TS_F1_enol_w1_complex_298K_RRHO_yr"),
            "TS_F1_enol_w1_neutral_t_half_55p5M_298K_exp22_RRHO_yr": refs_dyn.get("exp22_s2_TS_F1_enol_w1_sep_55p5M_298K_RRHO_yr"),
            "TS_F1_enol_w1_neutral_t_half_55p5M_298K_exp22_qRRHO_yr": refs_dyn.get("exp22_s2_TS_F1_enol_w1_sep_55p5M_298K_qRRHO_yr"),
            "TS_F1_enol_w1_neutral_t_half_55p5M_353K_eps60p9_exp22_RRHO_yr": refs_dyn.get("exp22_s2_TS_F1_enol_w1_sep_55p5M_353K_eps60p9_RRHO_yr"),
            "TS_F1_enol_w1_neutral_t_half_55p5M_353K_eps60p9_exp22_qRRHO_yr": refs_dyn.get("exp22_s2_TS_F1_enol_w1_sep_55p5M_353K_eps60p9_qRRHO_yr"),
            "exp23_s1_source": refs_dyn.get("exp23_s1_source"),
            "exp22_s2_source": refs_dyn.get("exp22_s2_source"),
            "canonical_ratio_baseline": "exp23_s1 IRC-verified RRHO (5.54e+12 yr @ 298.15 K, 2.86e+08 yr @ 353.15 K eps=60.9); exp22_s2 gives RRHO 5.58e+12 / qRRHO 5.72e+12 yr @ 298.15 K and RRHO 2.87e+08 / qRRHO 2.98e+08 yr @ 353.15 K.",
        },
        "declared_assumptions": [
            "All 4 monomers (glycolaldehyde, OH-, glycolaldehyde enolate, H2O) evaluated apples-to-apples at DF-B3LYP/def2-TZVPD(grid=2, l=17)//def2-SVPD IEF-PCM(eps=78.4 & 60.9, aux=def2-universal-jkfit, symmetry=False).",
            "Bare continuum OH- severely overestimates basicity by lacking explicit first-shell OH-(H2O)2..3 H-bonds (hard-won trap from Rung 3/4 audits); +1 H2O microsolvation tested explicitly.",
            "Temperature-dependent pKw(T) via quantum_core.water_pkw (14.00 @ 298.15 K, 12.60 @ 353.15 K) and eps(T) via quantum_core.water_dielectric_ref.",
            "Exploratory 1D scans use exact tangent projection on r = d(C2-H5) - d(H5-O_OH) without FixAtoms; unconstrained BFGS / P-RFO used for collapse checks and saddle refinement.",
        ],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_json(OUT_MAIN, out)
    log(f"[sp_analyze] Wrote {rel_path_str(OUT_MAIN)}")
    return out


def parse_points(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["monomers", "scan_bare", "scan_w1", "uncon_bare", "uncon_w1", "prfo_bare", "prfo_w1", "sp_analyze"])
    p.add_argument("--points", default="0.0,-0.3,-0.6,-0.8,0.3,0.6,0.8")
    p.add_argument("--max-steps", type=int, default=4)
    p.add_argument("--fmax", type=float, default=0.045)
    p.add_argument("--grid", type=int, default=1)
    p.add_argument("--leb", type=int, default=11)
    p.add_argument("--start-r", default="-0.80")
    p.add_argument("--budget-s", type=float, default=480.0)
    p.add_argument("--skip-ga-hess", action="store_true")
    args = p.parse_args()

    if args.stage == "monomers":
        stage_monomers(skip_ga_hess=args.skip_ga_hess)
    elif args.stage == "scan_bare":
        stage_scan(False, parse_points(args.points), args.max_steps, args.fmax, args.grid, args.leb, 1e-7, args.budget_s)
    elif args.stage == "scan_w1":
        stage_scan(True, parse_points(args.points), args.max_steps, args.fmax, args.grid, args.leb, 1e-7, args.budget_s)
    elif args.stage == "uncon_bare":
        stage_unconstrained(False, args.start_r, args.max_steps, args.grid, args.leb, args.fmax, args.budget_s)
    elif args.stage == "uncon_w1":
        stage_unconstrained(True, args.start_r, args.max_steps, args.grid, args.leb, args.fmax, args.budget_s)
    elif args.stage == "prfo_bare":
        stage_prfo(False, args.start_r, args.max_steps, args.budget_s, args.grid, args.leb)
    elif args.stage == "prfo_w1":
        stage_prfo(True, args.start_r, args.max_steps, args.budget_s, args.grid, args.leb)
    elif args.stage == "sp_analyze":
        stage_sp_analyze()


if __name__ == "__main__":
    main()
