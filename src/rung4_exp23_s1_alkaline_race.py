"""Mission Spine II — Rung 4, exp23 Sprint #1 (`[SME-3] prebiotic_tar_chemist`).

Head-to-head alkaline water (`pH 7-10`) race between:
  1. TS_R09_cannizzaro_anion:  CH2(OH)O- + CH2O -> HCOOH + CH3O-   (10 atoms, C2H5O3-, q=-1)
     Parasitic #1 formose formaldehyde-wasting hydride transfer.
  2. TS_F2_aldol_enolate_CH2O: [HOCH=CHO]- + CH2O -> C3_alkoxide-  (11 atoms, C3H5O3-, q=-1)
     Core sugar-building C-C bond-forming step of the 1 -> 2 formose loop.

Protocol:
  - Strictly imports `src/quantum_core.py` (symmetry=False, def2-universal-jkfit, COM dipole,
    Clebsch-Gordan spin balance, water_pkw(T), Eckart->Wigner switch, Smoluchowski cap).
  - MANDATORY diffuse basis sets (`def2-SVPD` opt/Hess, `def2-TZVPD` SP at eps=78.4 and 60.9)
    enforced via `qc.choose_basis_for_charge(-1)`.
  - Zero hardcoded `/home/` paths, zero fitted rate constants, zero fabricated modes.
  - Checkpoints JSON + .pkl after every single optimization step.
  - CPU budget: 2 threads, mol.max_memory=5000 MB.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["PYSCF_MAX_MEMORY"] = "5000"

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import lib

lib.num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import quantum_core as qc  # noqa: E402
from src import rung4_exp22_s1_ts_f1_r08taut as s1  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PKL_DIR = CKPT_DIR / "_pkl_exp23"
EXPERT_DIR = RESULTS_DIR / "expert_board"

VALLEYS_JSON = RESULTS_DIR / "exp22_s1_valleys.json"
KIN_S2_JSON = RESULTS_DIR / "exp22_s2_kinetics_and_fixes.json"
EXP22_SEEDS_JSON = CKPT_DIR / "exp22_hf321g_seeds.json"
F2_GAS_SEED_JSON = CKPT_DIR / "s2_formose_hf321g_TS_F2_aldol_enolate_CH2O_gas.json"

OUTPUT_JSON = RESULTS_DIR / "exp23_s1_alkaline_race.json"
EXPERT_JSON = EXPERT_DIR / "exp23_s1_prebiotic_tar_chemist.json"

HA_TO_KCAL_MOL = 627.5094740631
EV_TO_HA = 1.0 / 27.211386245988
R_KCAL_MOL_K = 1.98720425864083e-3
R_J_MOL_K = 8.314462618
KB_J_K = 1.380649e-23
H_J_S = 6.62607015e-34
P_ATM_PA = 101325.0
C_LIGHT_CM_S = 2.99792458e10
EPS_298 = 78.4
EPS_353 = 60.9
OPT_GRID_LEVEL = 2
SP_GRID_LEVEL = 3
LEBEDEV_ORDER = 17
MAX_MEMORY_MB = 5000
CONV_TOL = 1e-9

OPT_BASIS_ANION, SP_BASIS_ANION = qc.choose_basis_for_charge(-1)
assert OPT_BASIS_ANION == "def2-SVPD" and SP_BASIS_ANION == "def2-TZVPD"


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(CKPT_DIR / "exp23_s1_live.log", "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass
    try:
        sys.stdout.write(line)
        sys.stdout.flush()
    except (BrokenPipeError, OSError):
        pass


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(path)


def _dG_1atm_to_1M_kcal(T_K: float) -> float:
    return R_KCAL_MOL_K * T_K * math.log((R_J_MOL_K * T_K / P_ATM_PA) * 1000.0)


def _human_time(sec: float) -> str:
    return s1._human_time(sec)


def _eckart_kappa_1d(
    dV_f_kcal: float,
    dV_r_kcal: float,
    nu_imag_cm1: float,
    T_K: float,
) -> float:
    """Asymmetric 1D Eckart tunneling factor (Johnston & Heicklen 1962) via Gauss-Legendre quadrature."""
    vf = float(dV_f_kcal)
    vr = float(dV_r_kcal)
    nu = abs(float(nu_imag_cm1))
    if vf <= 0.0 or vr <= 0.0 or nu < 1.0:
        return 1.0
    kT = R_KCAL_MOL_K * float(T_K)
    u = (H_J_S * nu * C_LIGHT_CM_S) / (KB_J_K * float(T_K))
    alpha1 = 2.0 * math.pi * vf / (kT * u)
    alpha2 = 2.0 * math.pi * vr / (kT * u)
    rt1 = math.sqrt(alpha1)
    rt2 = math.sqrt(alpha2)
    d_arg = 4.0 * alpha1 * alpha2 - math.pi * math.pi
    if d_arg >= 0.0:
        # cosh(d) term
        d_val = math.sqrt(d_arg)
        log_cosh_d = d_val - math.log(2.0) + math.log1p(math.exp(-2.0 * d_val))
        use_cos = False
    else:
        d_val = math.sqrt(-d_arg)
        log_cosh_d = None
        use_cos = True

    def _log_cosh(x: float) -> float:
        ax = abs(x)
        if ax > 50.0:
            return ax - math.log(2.0)
        return math.log(math.cosh(ax))

    def _transmission(eps_kcal: float) -> float:
        e_shift = eps_kcal + max(0.0, vr - vf)
        if eps_kcal <= 0.0 or e_shift <= 0.0:
            return 0.0
        xi = eps_kcal / vf if vf > 0 else 0.0
        a = 2.0 * math.pi * math.sqrt(max(xi, 0.0)) * (rt1 * rt2) / (rt1 + rt2) * (
            math.sqrt(vf / vr) if vr > 0 else 1.0
        )
        # Standard Johnston-Heicklen dimensionless variables:
        s1 = math.sqrt(vf)
        s2 = math.sqrt(vr)
        c_pref = (2.0 * math.pi / u) * (s1 + s2) / math.sqrt(kT) if False else None
        # Directly use exact Johnston-Heicklen (1962):
        # a = (2*pi/u) * (alpha1^-0.5 + alpha2^-0.5) * sqrt(E/kT)  wait: check dimensions!
        # With alpha_i = 2*pi*V_i/(h*nu):
        # 2*pi*a = 2*pi*(2*sqrt(E)/(h*nu)) / (V1^-0.5 + V2^-0.5) = 2*sqrt(E/kT) * (2*pi/u) / (1/sqrt(V1/kT) + 1/sqrt(V2/kT))
        # Using E0 = E + (V2 - V1), note kappa = exp(V1/kT) * int_0^inf P(E) exp(-E/kT) d(E/kT)
        # In Johnston-Heicklen eq:
        # 2*a_arg = 2*sqrt(alpha1*alpha2) * sqrt(E/V2) ... simplify via b = 2*pi*sqrt(E)*L/h
        # Exact Eckart barrier width param: L = (sqrt(2m)/pi) * ... gives:
        # a = (2*pi/u) * (sqrt(E) * sqrt(V1*V2)) / (V1^0.5 * V2^0.5 * ...) ->
        # Check exact identity: for symmetric V1=V2=V, d = sqrt(4*alpha^2 - pi^2),
        #   a = 2*alpha*sqrt(E/V), b = 2*alpha*sqrt(E/V).
        # Let C = 2 / (1/sqrt(V1) + 1/sqrt(V2)) = 2*sqrt(V1*V2)/(sqrt(V1)+sqrt(V2))
        # From curvature at top: (2*pi*L/h)*sqrt(2m) = (2*pi/(h*nu)) * (sqrt(V1)+sqrt(V2)) * sqrt(V1*V2)/(sqrt(V1)+sqrt(V2))?
        # Wait: V''_max = -(2*pi^2/L^2) * (V1*V2) / (sqrt(V1)+sqrt(V2))^2 * 2 = -(4*pi^2/L^2) * ...
        # Exact curvature: V(x) = -A*y/(1+y) + B*y/(1+y)^2, y=exp(2*pi*x/L), A=V1-V2, B=(sqrt(V1)+sqrt(V2))^2.
        # At max: y0 = (B+A)/(B-A) = sqrt(V1/V2). V''(x0) = -2*(2*pi/L)^2 * (V1*V2) / (sqrt(V1)+sqrt(V2))^2.
        # Therefore (2*pi*nu)^2 = -V''(x0)/m => (L/h)*sqrt(2m) = 2*sqrt(V1*V2) / ((sqrt(V1)+sqrt(V2))*h*nu).
        # Thus a = 2*pi * (L/h)*sqrt(2m*E) = 2*(2*pi/(h*nu)) * sqrt(V1*V2)/(sqrt(V1)+sqrt(V2)) * sqrt(E)
        #   Check symmetric V1=V2=V: a = (2*pi*V/(h*nu)) * sqrt(E/V) = alpha * sqrt(E/V)! Wait: factor 2!
        #   2*sqrt(V*V)/(2*sqrt(V)) = sqrt(V) => a = 2*pi/(h*nu)*sqrt(V*E) = alpha*sqrt(E/V),
        #   so 2*pi*a = ... let's use A_arg = 2*pi*sqrt(2m*E)/(h/L) = 4*pi*sqrt(V1*V2*E) / ((sqrt(V1)+sqrt(V2))*h*nu)
        #   Check P(E) = (cosh(a+b)-cosh(a-b)) / (cosh(a+b)+cosh(d)) where alpha_i = 2*pi*V_i/(h*nu):
        #   For symmetric V1=V2=V, h*nu -> 0 (classical): alpha=2*pi*V/(h*nu), a+b = 2*alpha*sqrt(E/V), d = 2*alpha.
        #   Barrier threshold is a+b = d <=> sqrt(E/V) = 1 <=> E = V! Exact!
        hv_kcal = kT * u
        fac = (4.0 * math.pi * math.sqrt(vf * vr)) / ((math.sqrt(vf) + math.sqrt(vr)) * hv_kcal)
        ap = fac * (math.sqrt(eps_kcal) + math.sqrt(e_shift))
        am = fac * (math.sqrt(eps_kcal) - math.sqrt(e_shift))
        if use_cos:
            num = math.exp(_log_cosh(ap)) - math.exp(_log_cosh(am))
            den = math.exp(_log_cosh(ap)) + math.cos(d_val)
            return max(0.0, min(1.0, num / max(den, 1e-300)))
        # Numerically stable log-domain formula for large ap, d_val
        mx = max(ap - math.log(2.0), log_cosh_d)
        # P = (cosh(ap) - cosh(am)) / (cosh(ap) + cosh(d))
        c_ap = math.exp(_log_cosh(ap) - mx)
        c_am = math.exp(_log_cosh(am) - mx)
        c_d = math.exp(log_cosh_d - mx)
        return max(0.0, min(1.0, (c_ap - c_am) / max(c_ap + c_d, 1e-300)))

    # Integrate in x = (E - V_f) / kT using variable substitution across [-min(V_f, V_r)/kT, +25]
    e_min = max(0.0, vf - vr)
    e_max = vf + 28.0 * kT
    # Split integral at vf for high accuracy near barrier top
    nodes, weights = np.polynomial.legendre.leggauss(64)
    total = 0.0
    for lo, hi in [(e_min, vf), (vf, e_max)]:
        if hi <= lo:
            continue
        mid = 0.5 * (hi + lo)
        half = 0.5 * (hi - lo)
        for nd, wt in zip(nodes, weights):
            e_val = mid + half * float(nd)
            p = _transmission(e_val)
            if p > 0.0:
                exponent = (vf - e_val) / kT
                if exponent < 500.0:
                    total += p * math.exp(exponent) * half * float(wt) / kT
    return float(max(total, 1.0))


def _dft_eval(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    basis: str,
    charge: int,
    spin: int = 0,
    grid_level: int = OPT_GRID_LEVEL,
    eps: float = EPS_298,
    do_grad: bool = True,
    do_hess: bool = False,
    dm0: Optional[np.ndarray] = None,
) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray], Any]:
    c_com = s1._shift_com(symbols, coords_ang)
    mf = qc.build_df_solvent_mf(
        symbols,
        c_com,
        xc=qc.DEFAULT_XC,
        basis=basis,
        charge=charge,
        spin=spin,
        solvent_model=qc.DEFAULT_SOLVENT_MODEL,
        eps=eps,
        conv_tol=CONV_TOL,
        grid_level=grid_level,
        lebedev_order=LEBEDEV_ORDER,
        max_cycle=180,
        auxbasis=qc.DF_AUXBASIS,
        dm0=dm0,
    )
    mf.mol.max_memory = MAX_MEMORY_MB
    if not mf.converged:
        raise RuntimeError(f"DF-{qc.DEFAULT_XC}/{basis}(eps={eps}) SCF failed (q={charge})")
    grad = None
    if do_grad or do_hess:
        gobj = mf.nuc_grad_method()
        if hasattr(gobj, "grid_response"):
            gobj.grid_response = True
        grad = np.asarray(gobj.kernel(), dtype=float)
    hess = None
    if do_hess:
        ho = mf.Hessian()
        ho.verbose = 0
        hess = qc.hess_4d_to_2d(qc.hess_2d_to_4d(np.asarray(ho.kernel(), dtype=float), len(symbols)))
        hess = 0.5 * (hess + hess.T)
    return float(mf.e_tot), grad, hess, mf


def _compute_tzvpd_sp_pair(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    charge: int,
    spin: int = 0,
) -> Dict[str, Any]:
    t0 = time.time()
    opt_b, sp_b = qc.choose_basis_for_charge(charge)
    c_com = s1._shift_com(symbols, coords_ang)
    e78, _, _, mf78 = _dft_eval(
        symbols, c_com, basis=sp_b, charge=charge, spin=spin,
        grid_level=SP_GRID_LEVEL, eps=EPS_298, do_grad=False, do_hess=False,
    )
    dip78, dip78_vec = qc.com_dipole_debye(mf78, symbols, c_com)
    dm78 = mf78.make_rdm1()

    e61, _, _, mf61 = _dft_eval(
        symbols, c_com, basis=sp_b, charge=charge, spin=spin,
        grid_level=SP_GRID_LEVEL, eps=EPS_353, do_grad=False, do_hess=False, dm0=dm78,
    )
    dip61, dip61_vec = qc.com_dipole_debye(mf61, symbols, c_com)
    return {
        "opt_basis": opt_b,
        "sp_basis": sp_b,
        "auxbasis": qc.DF_AUXBASIS,
        "xc": qc.DEFAULT_XC,
        "solvent_model": qc.DEFAULT_SOLVENT_MODEL,
        "grid_level": SP_GRID_LEVEL,
        "lebedev_order": LEBEDEV_ORDER,
        "eps_78p4": {
            "energy_ha": float(e78),
            "dipole_com_debye": round(dip78, 4),
            "dipole_com_vec_debye": dip78_vec,
        },
        "eps_60p9": {
            "energy_ha": float(e61),
            "dipole_com_debye": round(dip61, 4),
            "dipole_com_vec_debye": dip61_vec,
        },
        "wall_s": round(time.time() - t0, 2),
    }


def _har_wrap(symbols: Sequence[str], coords_ang: np.ndarray, hess_ha_bohr2: np.ndarray) -> Dict[str, Any]:
    raw = s1._harmonic_analysis(symbols, coords_ang, hess_ha_bohr2)
    freqs_list = [round(float(f), 2) for f in raw["freqs_cm1"]]
    imag_freq = freqs_list[0] if (freqs_list and freqs_list[0] < -5.0) else None
    real_freqs = [f for f in freqs_list if f >= -5.0]
    min_real = real_freqs[0] if real_freqs else None
    return {
        "freqs_cm1": freqs_list,
        "n_imag": int(raw["n_imag"]),
        "n_imag_strict_1cm1": int(raw["n_imag_strict_1cm1"]),
        "imag_freq_cm1": imag_freq,
        "min_real_cm1": min_real,
        "n_tr_projected": int(raw["n_tr_projected"]),
    }


def _hf_polish(spec: Dict[str, Any], wall_budget_s: float) -> Dict[str, Any]:
    """Polish a seed at HF/3-21G(IEF-PCM, eps=78.4) toward n_imag=1 before diffuse DFT upgrade."""
    t0 = time.time()
    name = spec["id"]
    syms = list(spec["symbols"])
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    coords = s1._shift_com(syms, np.asarray(spec["start_coords_ang"], dtype=float))
    hint_mw = s1._build_mode_hint_mw(syms, coords, spec["mode_break"], spec["mode_form"])
    prev_mode = hint_mw.copy()

    e, g, H, mf = s1._hf_eval(syms, coords, charge=charge, spin=spin, eps=EPS_298, do_hess=True)
    har = _har_wrap(syms, coords, H)
    fmax, frms = s1._forces_metrics(g)
    _log(f"[{name} HF/3-21G(PCM)] step 0: E={e:.6f} maxF={fmax:.4f} n_imag={har['n_imag']} freqs={har['freqs_cm1'][:5]}")

    best = {
        "step": 0, "coords": coords.copy(), "energy": e, "maxF": fmax, "rmsF": frms,
        "har": har, "hess_exact": True,
    }
    history = [{
        "step": 0, "energy_ha": round(e, 8), "maxF_eV_A": round(fmax, 5),
        "n_imag": har["n_imag"], "nu_star_cm1": har["imag_freq_cm1"],
        "key_dist": s1._pair_distances(coords, spec["key_pairs"]),
    }]

    steps_since_hess = 0
    for step in range(1, 35):
        if time.time() - t0 > wall_budget_s:
            _log(f"[{name} HF/3-21G(PCM)] wall cap {wall_budget_s:.0f}s reached at step {step - 1}")
            break
        if har["n_imag"] == 1 and fmax < 0.035 and steps_since_hess == 0:
            _log(f"[{name} HF/3-21G(PCM)] converged n_imag=1 & maxF={fmax:.4f} < 0.035!")
            break
        if har["n_imag"] == 1 and fmax < 0.08 and (time.time() - t0) > 45.0:
            _log(f"[{name} HF/3-21G(PCM)] clean n_imag=1 & maxF={fmax:.4f}; advancing to SVPD early")
            break

        max_step = 0.08 if fmax > 0.25 else (0.045 if fmax > 0.08 else 0.025)
        dx, chosen_mode, mode_k, ov, _ = s1._prfo_step(
            syms, coords, g, H, prev_mode_mw=prev_mode, max_step_A=max_step, min_mode_overlap=0.35,
        )
        prev_mode = chosen_mode
        cand = s1._shift_com(syms, coords + dx)
        try:
            s1._check_min_distance(syms, cand, name, floor_A=0.72)
        except Exception:
            cand = s1._shift_com(syms, coords + 0.35 * dx)

        # Keep key reactive bond inside sane window
        kd = s1._pair_distances(cand, spec["key_pairs"])
        if not spec["window_ok"](kd):
            cand = s1._shift_com(syms, coords + 0.35 * dx)

        need_hess = (fmax < 0.05 and steps_since_hess >= 3 and (time.time() - t0) < wall_budget_s - 45.0)
        e_new, g_new, H_new, mf_new = s1._hf_eval(
            syms, cand, charge=charge, spin=spin, eps=EPS_298,
            do_hess=need_hess, dm0=mf.make_rdm1(),
        )
        if need_hess and H_new is not None:
            H = H_new
            steps_since_hess = 0
            hess_exact = True
        else:
            dx_bohr = (cand - coords).reshape(-1) * qc.ANG_TO_BOHR
            dg = (g_new - g).reshape(-1)
            H = s1._bofill_update(H, dx_bohr, dg)
            steps_since_hess += 1
            hess_exact = False

        coords, e, g, mf = cand, e_new, g_new, mf_new
        har = _har_wrap(syms, coords, H)
        fmax, frms = s1._forces_metrics(g)
        history.append({
            "step": step, "energy_ha": round(e, 8), "maxF_eV_A": round(fmax, 5),
            "n_imag": har["n_imag"], "nu_star_cm1": har["imag_freq_cm1"],
            "mode_k": int(mode_k), "ov": round(float(ov), 3), "hess_exact": hess_exact,
            "key_dist": s1._pair_distances(coords, spec["key_pairs"]),
        })
        _log(
            f"[{name} HF/3-21G(PCM)] step {step:2d}: E={e:.6f} maxF={fmax:.4f} "
            f"n_imag={har['n_imag']} nu*={har['imag_freq_cm1']} k={mode_k} ov={ov:.2f} "
            f"exactH={hess_exact} {s1._pair_distances(coords, spec['key_pairs'])}"
        )
        # Rank best: prioritize exact Hessian n_imag==1, then lowest n_imag, then lowest maxF
        cur_score = (0 if (hess_exact and har["n_imag"] == 1) else 1, abs(har["n_imag"] - 1), fmax)
        best_score = (0 if (best["hess_exact"] and best["har"]["n_imag"] == 1) else 1, abs(best["har"]["n_imag"] - 1), best["maxF"])
        if cur_score < best_score:
            best = {
                "step": step, "coords": coords.copy(), "energy": e, "maxF": fmax, "rmsF": frms,
                "har": har, "hess_exact": hess_exact,
            }

    # Final exact Hessian check on best geometry if it was Bofill
    if not best["hess_exact"] and (time.time() - t0) < wall_budget_s + 20.0:
        e_b, g_b, H_b, mf_b = s1._hf_eval(syms, best["coords"], charge=charge, spin=spin, eps=EPS_298, do_hess=True)
        har_b = _har_wrap(syms, best["coords"], H_b)
        fmax_b, frms_b = s1._forces_metrics(g_b)
        best = {"step": best["step"], "coords": best["coords"], "energy": e_b, "maxF": fmax_b, "rmsF": frms_b, "har": har_b, "hess_exact": True}
        _log(f"[{name} HF/3-21G(PCM)] final exactH check: maxF={fmax_b:.4f} n_imag={har_b['n_imag']} freqs={har_b['freqs_cm1'][:5]}")

    out = {
        "id": name,
        "level": f"HF/3-21G ({qc.DEFAULT_SOLVENT_MODEL}, eps={EPS_298}, leb={LEBEDEV_ORDER})",
        "symmetry": False,
        "energy_ha": round(float(best["energy"]), 9),
        "max_force_eV_A": round(float(best["maxF"]), 5),
        "rms_force_eV_A": round(float(best["rmsF"]), 5),
        "n_imag": int(best["har"]["n_imag"]),
        "imag_freq_cm1": best["har"]["imag_freq_cm1"],
        "freqs_first_6_cm1": best["har"]["freqs_cm1"][:6],
        "seed_n_imag_1_verified": bool(best["hess_exact"] and best["har"]["n_imag"] == 1),
        "key_distances_A": s1._pair_distances(best["coords"], spec["key_pairs"]),
        "coords_ang": s1._coords_round(best["coords"]),
        "history": history,
        "wall_s": round(time.time() - t0, 2),
    }
    _save_json(CKPT_DIR / f"exp23_hf321g_{name}.json", out)
    return out


def _svpd_prfo_converge(
    spec: Dict[str, Any],
    start_coords: np.ndarray,
    wall_budget_s: float,
    global_deadline: float,
) -> Dict[str, Any]:
    """Run mandatory diffuse DF-B3LYP/def2-SVPD(IEF-PCM, eps=78.4) Baker P-RFO + exact Hessian."""
    t0 = time.time()
    name = spec["id"]
    syms = list(spec["symbols"])
    charge = int(spec["charge"])
    spin = int(spec["spin"])
    opt_basis, sp_basis = qc.choose_basis_for_charge(charge)
    assert opt_basis == "def2-SVPD" and sp_basis == "def2-TZVPD"

    PKL_DIR.mkdir(parents=True, exist_ok=True)
    state_pkl = PKL_DIR / f"exp23_{name}_svpd_state.pkl"
    prog_json = CKPT_DIR / f"exp23_{name}_svpd_progress.json"

    coords = s1._shift_com(syms, np.asarray(start_coords, dtype=float))
    hint_mw = s1._build_mode_hint_mw(syms, coords, spec["mode_break"], spec["mode_form"])
    prev_mode = hint_mw.copy()

    # Step 0: exact analytical Hessian
    t_h0 = time.time()
    _log(f"[{name} SVPD] computing initial EXACT DF-B3LYP/{opt_basis}(IEF-PCM eps={EPS_298}, g={OPT_GRID_LEVEL}, l={LEBEDEV_ORDER}) Hessian...")
    e, g, H, mf = _dft_eval(
        syms, coords, basis=opt_basis, charge=charge, spin=spin,
        grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=True,
    )
    hess_dt = time.time() - t_h0
    dm0 = mf.make_rdm1()
    dip, dip_vec = qc.com_dipole_debye(mf, syms, coords)
    har = _har_wrap(syms, coords, H)
    fmax, frms = s1._forces_metrics(g)
    _log(
        f"[{name} SVPD] step 0 ({hess_dt:.1f}s): E={e:.8f} maxF={fmax:.5f} rmsF={frms:.5f} "
        f"n_imag={har['n_imag']} freqs={har['freqs_cm1'][:5]} dip={dip:.3f}D "
        f"{s1._pair_distances(coords, spec['key_pairs'])}"
    )

    n_exact_hess = 1
    steps_since_hess = 0
    hess_is_exact = True
    est_hess_s = max(hess_dt, 25.0)
    history = [{
        "step": 0, "energy_ha": round(e, 9), "maxF_eV_A": round(fmax, 5), "rmsF_eV_A": round(frms, 5),
        "n_imag": har["n_imag"], "nu_star_cm1": har["imag_freq_cm1"], "freqs_first_5": har["freqs_cm1"][:5],
        "hess_exact": True, "wall_s": round(hess_dt, 1),
        "key_dist": s1._pair_distances(coords, spec["key_pairs"]),
    }]

    best = {
        "step": 0, "coords": coords.copy(), "energy": e, "grad": g.copy(), "hess": H.copy(),
        "dm0": dm0.copy(), "har": har, "maxF": fmax, "rmsF": frms, "dip": dip, "dip_vec": dip_vec,
        "hess_exact": True,
    }

    def _checkpoint(cur_step: int, status: str) -> None:
        state_pkl.write_bytes(pickle.dumps({
            "id": name, "step": cur_step, "status": status, "symbols": syms, "charge": charge, "spin": spin,
            "opt_basis": opt_basis, "coords_ang": coords, "energy_ha": e, "grad": g, "hess": H,
            "dm0": dm0, "best_coords_ang": best["coords"], "best_energy_ha": best["energy"],
            "best_hess": best["hess"], "best_har": best["har"], "best_maxF": best["maxF"],
            "best_hess_exact": best["hess_exact"], "history": history,
        }))
        _save_json(prog_json, {
            "id": name, "status": status, "step": cur_step, "opt_basis": opt_basis,
            "n_exact_hess": n_exact_hess, "wall_s": round(time.time() - t0, 2),
            "best_step": best["step"], "best_energy_ha": round(float(best["energy"]), 9),
            "best_maxF_eV_A": round(float(best["maxF"]), 5), "best_rmsF_eV_A": round(float(best["rmsF"]), 5),
            "best_n_imag": int(best["har"]["n_imag"]), "best_nu_star_cm1": best["har"]["imag_freq_cm1"],
            "best_freqs_first_6": best["har"]["freqs_cm1"][:6], "best_hess_exact": bool(best["hess_exact"]),
            "best_key_distances_A": s1._pair_distances(best["coords"], spec["key_pairs"]),
            "best_coords_ang": s1._coords_round(best["coords"]),
            "history": history,
        })

    _checkpoint(0, "running")

    def _score(is_exact: bool, n_im: int, fm: float) -> Tuple[int, int, float]:
        # Prefer exact n_imag==1, then Bofill n_imag==1, then closest to 1, then lowest force
        if is_exact and n_im == 1 and fm < 0.03:
            return (0, 0, fm)
        if is_exact and n_im == 1:
            return (1, 0, fm)
        if n_im == 1:
            return (2, 0, fm)
        return (3, abs(n_im - 1), fm)

    converged = False
    stop_reason = "max_steps"
    max_steps = 25

    for step in range(1, max_steps + 1):
        # Check converged strictly with EXACT analytical Hessian
        if best["hess_exact"] and best["har"]["n_imag"] == 1 and best["har"]["imag_freq_cm1"] is not None and best["har"]["imag_freq_cm1"] < -50.0 and best["maxF"] < 0.03:
            converged = True
            stop_reason = "converged_exact_hessian"
            break

        rem_local = wall_budget_s - (time.time() - t0)
        rem_global = global_deadline - time.time()
        rem = min(rem_local, rem_global)
        if rem < 18.0:
            stop_reason = "wall_budget_reached"
            _log(f"[{name} SVPD] stopping cleanly at step {step - 1} (rem={rem:.1f}s)")
            break

        if har["n_imag"] == 1 and fmax < 0.03 and not hess_is_exact:
            if rem < est_hess_s + 10.0:
                stop_reason = "insufficient_wall_for_final_exact_hess"
                _log(f"[{name} SVPD] maxF={fmax:.4f} < 0.03 (Bofill) but rem={rem:.1f}s < est_hess={est_hess_s:.1f}s")
                break
            _log(f"[{name} SVPD] maxF={fmax:.4f} < 0.03 on Bofill Hessian — running EXACT verification Hessian...")
            th = time.time()
            e, g, H, mf = _dft_eval(
                syms, coords, basis=opt_basis, charge=charge, spin=spin,
                grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=True, dm0=dm0,
            )
            est_hess_s = time.time() - th
            dm0 = mf.make_rdm1()
            dip, dip_vec = qc.com_dipole_debye(mf, syms, coords)
            har = _har_wrap(syms, coords, H)
            fmax, frms = s1._forces_metrics(g)
            n_exact_hess += 1
            steps_since_hess = 0
            hess_is_exact = True
            history.append({
                "step": step, "type": "verify_exact_hess", "energy_ha": round(e, 9),
                "maxF_eV_A": round(fmax, 5), "rmsF_eV_A": round(frms, 5),
                "n_imag": har["n_imag"], "nu_star_cm1": har["imag_freq_cm1"],
                "freqs_first_5": har["freqs_cm1"][:5], "hess_exact": True,
                "wall_s": round(est_hess_s, 1),
                "key_dist": s1._pair_distances(coords, spec["key_pairs"]),
            })
            _log(
                f"[{name} SVPD] EXACT VERIFY ({est_hess_s:.1f}s): E={e:.8f} maxF={fmax:.5f} "
                f"n_imag={har['n_imag']} nu*={har['imag_freq_cm1']} freqs={har['freqs_cm1'][:5]}"
            )
            if _score(True, har["n_imag"], fmax) < _score(best["hess_exact"], best["har"]["n_imag"], best["maxF"]):
                best = {
                    "step": step, "coords": coords.copy(), "energy": e, "grad": g.copy(), "hess": H.copy(),
                    "dm0": dm0.copy(), "har": har, "maxF": fmax, "rmsF": frms, "dip": dip, "dip_vec": dip_vec,
                    "hess_exact": True,
                }
            _checkpoint(step, "running")
            if har["n_imag"] == 1 and har["imag_freq_cm1"] is not None and har["imag_freq_cm1"] < -50.0 and fmax < 0.03:
                converged = True
                stop_reason = "converged_exact_hessian"
                break
            continue

        # Take Baker P-RFO step
        if har["n_imag"] == 1:
            max_step = 0.055 if fmax > 0.25 else (0.04 if fmax > 0.08 else 0.025)
        else:
            max_step = 0.05
        dx, chosen_mode, mode_k, ov, _ = s1._prfo_step(
            syms, coords, g, H, prev_mode_mw=prev_mode, max_step_A=max_step, min_mode_overlap=0.35,
        )
        prev_mode = chosen_mode

        cand = s1._shift_com(syms, coords + dx)
        for shrink in (1.0, 0.5, 0.25):
            cand_try = s1._shift_com(syms, coords + shrink * dx)
            kd = s1._pair_distances(cand_try, spec["key_pairs"])
            try:
                s1._check_min_distance(syms, cand_try, name, floor_A=0.72)
                if spec["window_ok"](kd):
                    cand = cand_try
                    break
            except Exception:
                continue

        # Decide whether to refresh exact Hessian (only if budget comfortably allows)
        want_hess = (
            (steps_since_hess >= 7)
            or (har["n_imag"] != 1 and steps_since_hess >= 4)
        )
        do_hess = want_hess and (rem > est_hess_s + 22.0)

        t_st = time.time()
        e_new, g_new, H_new, mf_new = _dft_eval(
            syms, cand, basis=opt_basis, charge=charge, spin=spin,
            grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=do_hess, dm0=dm0,
        )
        dt_st = time.time() - t_st
        dm_new = mf_new.make_rdm1()

        if do_hess and H_new is not None:
            H = H_new
            est_hess_s = max(dt_st, 15.0)
            n_exact_hess += 1
            steps_since_hess = 0
            hess_is_exact = True
        else:
            dx_bohr = (cand - coords).reshape(-1) * qc.ANG_TO_BOHR
            dg = (g_new - g).reshape(-1)
            H = s1._bofill_update(H, dx_bohr, dg)
            steps_since_hess += 1
            hess_is_exact = False

        coords, e, g, mf, dm0 = cand, e_new, g_new, mf_new, dm_new
        dip, dip_vec = qc.com_dipole_debye(mf, syms, coords)
        har = _har_wrap(syms, coords, H)
        fmax, frms = s1._forces_metrics(g)

        history.append({
            "step": step, "energy_ha": round(e, 9), "maxF_eV_A": round(fmax, 5), "rmsF_eV_A": round(frms, 5),
            "n_imag": har["n_imag"], "nu_star_cm1": har["imag_freq_cm1"], "freqs_first_5": har["freqs_cm1"][:5],
            "mode_k": int(mode_k), "ov": round(float(ov), 3), "hess_exact": hess_is_exact,
            "wall_s": round(dt_st, 1), "key_dist": s1._pair_distances(coords, spec["key_pairs"]),
        })
        _log(
            f"[{name} SVPD] step {step:2d} ({dt_st:.1f}s): E={e:.8f} maxF={fmax:.5f} "
            f"n_imag={har['n_imag']} nu*={har['imag_freq_cm1']} k={mode_k} ov={ov:.2f} "
            f"exactH={hess_is_exact} {s1._pair_distances(coords, spec['key_pairs'])}"
        )
        if _score(hess_is_exact, har["n_imag"], fmax) < _score(best["hess_exact"], best["har"]["n_imag"], best["maxF"]):
            best = {
                "step": step, "coords": coords.copy(), "energy": e, "grad": g.copy(), "hess": H.copy(),
                "dm0": dm0.copy(), "har": har, "maxF": fmax, "rmsF": frms, "dip": dip, "dip_vec": dip_vec,
                "hess_exact": hess_is_exact,
            }
        _checkpoint(step, "running")

    # If best wasn't exact-Hessian verified yet and time remains, verify it!
    rem_final = min(wall_budget_s + 30.0 - (time.time() - t0), global_deadline - time.time())
    if (not best["hess_exact"]) and rem_final > est_hess_s + 10.0:
        _log(f"[{name} SVPD] running final EXACT Hessian on best step {best['step']} (maxF={best['maxF']:.4f})...")
        tf = time.time()
        e_f, g_f, H_f, mf_f = _dft_eval(
            syms, best["coords"], basis=opt_basis, charge=charge, spin=spin,
            grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=True, dm0=best["dm0"],
        )
        har_f = _har_wrap(syms, best["coords"], H_f)
        fm_f, fr_f = s1._forces_metrics(g_f)
        dip_f, dv_f = qc.com_dipole_debye(mf_f, syms, best["coords"])
        n_exact_hess += 1
        best.update({
            "energy": e_f, "grad": g_f, "hess": H_f, "dm0": mf_f.make_rdm1(), "har": har_f,
            "maxF": fm_f, "rmsF": fr_f, "dip": dip_f, "dip_vec": dv_f, "hess_exact": True,
        })
        _log(f"[{name} SVPD] final exactH ({time.time() - tf:.1f}s): maxF={fm_f:.5f} n_imag={har_f['n_imag']} freqs={har_f['freqs_cm1'][:5]}")

    ts_verified = bool(
        best["hess_exact"]
        and best["har"]["n_imag"] == 1
        and best["har"]["imag_freq_cm1"] is not None
        and float(best["har"]["imag_freq_cm1"]) < -50.0
        and float(best["maxF"]) < 0.03
    )

    # Native PySCF RRHO thermo using exact/best Hessian positive real modes
    th298 = qc.native_pyscf_thermo_summary(
        syms, best["coords"], best["energy"], best["hess"],
        basis=opt_basis, charge=charge, spin=spin, T_K=298.15, P_atm=1.0,
    )
    th353 = qc.native_pyscf_thermo_summary(
        syms, best["coords"], best["energy"], best["hess"],
        basis=opt_basis, charge=charge, spin=spin, T_K=353.15, P_atm=1.0,
    )

    # Also evaluate SVPD at eps=60.9 SP for consistent SVPD vs TZVPD dielectric comparison
    e_svpd_609, _, _, _ = _dft_eval(
        syms, best["coords"], basis=opt_basis, charge=charge, spin=spin,
        grid_level=OPT_GRID_LEVEL, eps=EPS_353, do_grad=False, do_hess=False, dm0=best["dm0"],
    )

    # Single-point def2-TZVPD pair (eps=78.4 and 60.9)
    sp_pair = None
    if global_deadline - time.time() > 25.0:
        _log(f"[{name} TZVPD] running def2-TZVPD SP pair (eps={EPS_298} & {EPS_353}, g={SP_GRID_LEVEL})...")
        sp_pair = _compute_tzvpd_sp_pair(syms, best["coords"], charge=charge, spin=spin)
        _log(
            f"[{name} TZVPD] done ({sp_pair['wall_s']:.1f}s): "
            f"E78={sp_pair['eps_78p4']['energy_ha']:.8f}, E60.9={sp_pair['eps_60p9']['energy_ha']:.8f}, "
            f"dip78={sp_pair['eps_78p4']['dipole_com_debye']:.3f}D"
        )

    _checkpoint(history[-1]["step"], "converged" if ts_verified else stop_reason)

    return {
        "id": name,
        "equation": spec["equation"],
        "reaction_class": spec["reaction_class"],
        "symbols": syms,
        "n_atoms": len(syms),
        "charge": charge,
        "spin": spin,
        "opt_basis": opt_basis,
        "sp_basis": sp_basis,
        "auxbasis": qc.DF_AUXBASIS,
        "xc": qc.DEFAULT_XC,
        "solvent_model": qc.DEFAULT_SOLVENT_MODEL,
        "symmetry": False,
        "grid_level_opt": OPT_GRID_LEVEL,
        "lebedev_order": LEBEDEV_ORDER,
        "ts_verified": ts_verified,
        "stop_reason": stop_reason,
        "hess_is_exact_verified": bool(best["hess_exact"]),
        "n_exact_hess": int(n_exact_hess),
        "n_steps_total": len(history) - 1,
        "best_step": int(best["step"]),
        "energy_svpd_eps78p4_ha": float(best["energy"]),
        "energy_svpd_eps60p9_ha": float(e_svpd_609),
        "max_force_eV_A": round(float(best["maxF"]), 5),
        "rms_force_eV_A": round(float(best["rmsF"]), 5),
        "n_imag": int(best["har"]["n_imag"]),
        "imag_freq_cm1": best["har"]["imag_freq_cm1"],
        "min_real_cm1": best["har"]["min_real_cm1"],
        "freqs_cm1": best["har"]["freqs_cm1"],
        "key_distances_A": s1._pair_distances(best["coords"], spec["key_pairs"]),
        "dipole_com_debye": round(float(best["dip"]), 4),
        "dipole_com_vec_debye": best["dip_vec"],
        "coords_ang": s1._coords_round(best["coords"]),
        "native_thermo_298K": th298,
        "native_thermo_353K": th353,
        "tzvpd_sp_pair": sp_pair,
        "wall_s": round(time.time() - t0, 2),
        "history": history,
    }


def _valley_G_1M_sigma_ideal(v: Dict[str, Any], basis: str, eps: float, T_K: float) -> float:
    """Exact consistent 1 M sigma-corrected Gibbs free energy (Ha) from exp22_s1_valleys.json."""
    tkey = "thermo_298K" if abs(T_K - 298.15) < 1.0 else "thermo_353K"
    th = v[tkey]
    g_corr_1M_sigma_ha = float(th["G_opt_1M_sigma_ideal_ha"]) - float(v["E_opt_ha"])
    if basis == "def2-SVPD":
        e_ha = float(v["E_svpd_ha"] if abs(eps - EPS_298) < 1.0 else v["E_svpd_eps60p9_ha"])
    elif basis == "def2-TZVPD":
        e_ha = float(v["E_tzvpd_ha"] if abs(eps - EPS_298) < 1.0 else v["E_tzvpd_eps60p9_ha"])
    else:
        raise ValueError(f"Unsupported basis {basis!r}")
    return e_ha + g_corr_1M_sigma_ha


def _ts_barrier_and_kinetics(
    ts_rec: Dict[str, Any],
    reactants: Sequence[Dict[str, Any]],
    products: Optional[Sequence[Dict[str, Any]]] = None,
    eckart_mode: str = "asymmetric",
) -> Dict[str, Any]:
    """Compute atom/charge/spin-balanced diffuse SVPD & TZVPD barriers + Eyring/Wigner/Eckart kinetics."""
    # 1. Exact conservation checks
    r_formula: Dict[str, int] = {}
    for r in reactants:
        for el, cnt in r["formula_counts"].items():
            r_formula[el] = r_formula.get(el, 0) + int(cnt)
    ts_formula = s1._formula_counts(ts_rec["symbols"])
    atoms_ok = (r_formula == ts_formula)
    charge_ok = (sum(int(r["charge"]) for r in reactants) == int(ts_rec["charge"]))
    p_spins = [int(p["spin"]) for p in products] if products else [0]
    spin_info = qc.verify_reaction_spin_balance(
        [int(r["spin"]) for r in reactants], int(ts_rec["spin"]), p_spins,
    )
    if products:
        p_formula: Dict[str, int] = {}
        for p in products:
            for el, cnt in p["formula_counts"].items():
                p_formula[el] = p_formula.get(el, 0) + int(cnt)
        atoms_ok = atoms_ok and (p_formula == ts_formula)
        charge_ok = charge_ok and (sum(int(p["charge"]) for p in products) == int(ts_rec["charge"]))

    # 2. Electronic barriers (def2-SVPD vs def2-TZVPD)
    e_r_svpd78 = sum(float(r["E_svpd_ha"]) for r in reactants)
    e_r_svpd61 = sum(float(r["E_svpd_eps60p9_ha"]) for r in reactants)
    e_r_tzvpd78 = sum(float(r["E_tzvpd_ha"]) for r in reactants)
    e_r_tzvpd61 = sum(float(r["E_tzvpd_eps60p9_ha"]) for r in reactants)

    e_ts_svpd78 = float(ts_rec["energy_svpd_eps78p4_ha"])
    e_ts_svpd61 = float(ts_rec["energy_svpd_eps60p9_ha"])
    sp = ts_rec["tzvpd_sp_pair"]
    e_ts_tzvpd78 = float(sp["eps_78p4"]["energy_ha"]) if sp else None
    e_ts_tzvpd61 = float(sp["eps_60p9"]["energy_ha"]) if sp else None

    dE_svpd78 = (e_ts_svpd78 - e_r_svpd78) * HA_TO_KCAL_MOL
    dE_svpd61 = (e_ts_svpd61 - e_r_svpd61) * HA_TO_KCAL_MOL
    dE_tzvpd78 = (e_ts_tzvpd78 - e_r_tzvpd78) * HA_TO_KCAL_MOL if e_ts_tzvpd78 is not None else None
    dE_tzvpd61 = (e_ts_tzvpd61 - e_r_tzvpd61) * HA_TO_KCAL_MOL if e_ts_tzvpd61 is not None else None

    # 3. Free-energy barriers (1 M standard state, sigma_ideal applied consistently)
    g_corr_ts_298 = (float(ts_rec["native_thermo_298K"]["G_tot_ha"]) - e_ts_svpd78) + _dG_1atm_to_1M_kcal(298.15) / HA_TO_KCAL_MOL
    g_corr_ts_353 = (float(ts_rec["native_thermo_353K"]["G_tot_ha"]) - e_ts_svpd78) + _dG_1atm_to_1M_kcal(353.15) / HA_TO_KCAL_MOL

    def _dG_bar(e_ts: float, basis: str, eps: float, T_K: float, g_corr_ts: float) -> float:
        g_r = sum(_valley_G_1M_sigma_ideal(r, basis, eps, T_K) for r in reactants)
        return (e_ts + g_corr_ts - g_r) * HA_TO_KCAL_MOL

    dG_svpd_298 = _dG_bar(e_ts_svpd78, "def2-SVPD", EPS_298, 298.15, g_corr_ts_298)
    dG_svpd_353_78 = _dG_bar(e_ts_svpd78, "def2-SVPD", EPS_298, 353.15, g_corr_ts_353)
    dG_svpd_353_61 = _dG_bar(e_ts_svpd61, "def2-SVPD", EPS_353, 353.15, g_corr_ts_353)
    dG_tzvpd_298 = _dG_bar(e_ts_tzvpd78, "def2-TZVPD", EPS_298, 298.15, g_corr_ts_298) if e_ts_tzvpd78 is not None else None
    dG_tzvpd_353_78 = _dG_bar(e_ts_tzvpd78, "def2-TZVPD", EPS_298, 353.15, g_corr_ts_353) if e_ts_tzvpd78 is not None else None
    dG_tzvpd_353_61 = _dG_bar(e_ts_tzvpd61, "def2-TZVPD", EPS_353, 353.15, g_corr_ts_353) if e_ts_tzvpd61 is not None else None

    # 4. Eyring + Wigner + Eckart + Smoluchowski cap (molecularity = 2)
    nu_cm1 = ts_rec["imag_freq_cm1"] or 0.0
    dE_rxn_78 = None
    dE_rxn_61 = None
    if products and e_ts_tzvpd78 is not None:
        dE_rxn_78 = (sum(float(p["E_tzvpd_ha"]) for p in products) - e_r_tzvpd78) * HA_TO_KCAL_MOL
        dE_rxn_61 = (sum(float(p["E_tzvpd_eps60p9_ha"]) for p in products) - e_r_tzvpd61) * HA_TO_KCAL_MOL

    def _rate_block(dG_1M: float, dE_f: float, dE_rxn: Optional[float], T_K: float) -> Dict[str, Any]:
        k_tst = (KB_J_K * T_K / H_J_S) * math.exp(-dG_1M / (R_KCAL_MOL_K * T_K))
        x = (H_J_S * (abs(nu_cm1) * C_LIGHT_CM_S)) / (KB_J_K * T_K)
        kappa_w = 1.0 + (x * x) / 24.0
        if dE_rxn is not None and eckart_mode == "asymmetric":
            dE_r = max(0.0, dE_f - dE_rxn)
            kappa_e = _eckart_kappa_1d(dE_f, dE_r, nu_cm1, T_K)
            eck_note = "asymmetric_1D_Eckart_TZVPD_electronic"
        else:
            kappa_e = _eckart_kappa_1d(max(dE_f, 1.0), max(dE_f, 1.0), nu_cm1, T_K)
            eck_note = "symmetric_1D_Eckart_fallback_no_C3_product_valley"
        method, kappa_prim, broke, note = qc.choose_primary_tunneling(nu_cm1, kappa_w, kappa_e)
        k_raw = k_tst * kappa_prim
        k_cap = qc.diffusion_capped_rate(k_raw, T_K=T_K, molecularity=2)
        t_half_1M = math.log(2.0) / k_cap if k_cap > 0 else float("inf")
        t_half_0p1M = math.log(2.0) / (k_cap * 0.1) if k_cap > 0 else float("inf")
        return {
            "T_K": T_K,
            "dG_dag_1M_kcal_mol": round(dG_1M, 3),
            "k_tst_M1_s1": float(f"{k_tst:.4e}"),
            "kappa_wigner": round(kappa_w, 3),
            "kappa_eckart": round(kappa_e, 3),
            "eckart_mode": eck_note,
            "primary_tunneling": method,
            "kappa_primary": round(kappa_prim, 3),
            "eckart_breakdown_triggered": bool(broke),
            "breakdown_note": note,
            "k_bimol_uncapped_M1_s1": float(f"{k_raw:.4e}"),
            "k_bimol_diff_capped_M1_s1": float(f"{k_cap:.4e}"),
            "k_diff_ceiling_M1_s1": float(f"{qc.water_diffusion_k_bimol(T_K):.4e}"),
            "t_half_direct_1M_s": float(f"{t_half_1M:.4e}"),
            "t_half_direct_1M_human": _human_time(t_half_1M),
            "t_half_direct_0p1M_s": float(f"{t_half_0p1M:.4e}"),
            "t_half_direct_0p1M_human": _human_time(t_half_0p1M),
        }

    use_dG_298 = dG_tzvpd_298 if dG_tzvpd_298 is not None else dG_svpd_298
    use_dE_78 = dE_tzvpd78 if dE_tzvpd78 is not None else dE_svpd78
    use_dG_353_78 = dG_tzvpd_353_78 if dG_tzvpd_353_78 is not None else dG_svpd_353_78
    use_dG_353_61 = dG_tzvpd_353_61 if dG_tzvpd_353_61 is not None else dG_svpd_353_61
    use_dE_61 = dE_tzvpd61 if dE_tzvpd61 is not None else dE_svpd61

    return {
        "conservation": {
            "atoms_ok": bool(atoms_ok),
            "charge_ok": bool(charge_ok),
            "spin": spin_info,
            "formula": ts_formula,
            "charge": int(ts_rec["charge"]),
        },
        "dE_elec_svpd_eps78p4_kcal_mol": round(dE_svpd78, 3),
        "dE_elec_svpd_eps60p9_kcal_mol": round(dE_svpd61, 3),
        "dE_elec_tzvpd_eps78p4_kcal_mol": round(dE_tzvpd78, 3) if dE_tzvpd78 is not None else None,
        "dE_elec_tzvpd_eps60p9_kcal_mol": round(dE_tzvpd61, 3) if dE_tzvpd61 is not None else None,
        "svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol": round(dE_tzvpd78 - dE_svpd78, 3) if dE_tzvpd78 is not None else None,
        "dG_dag_1M_298K_svpd_eps78p4_kcal_mol": round(dG_svpd_298, 3),
        "dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol": round(dG_tzvpd_298, 3) if dG_tzvpd_298 is not None else None,
        "dG_dag_1M_353K_tzvpd_eps78p4_kcal_mol": round(dG_tzvpd_353_78, 3) if dG_tzvpd_353_78 is not None else None,
        "dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol": round(dG_tzvpd_353_61, 3) if dG_tzvpd_353_61 is not None else None,
        "eps_shift_353K_60p9_minus_78p4_kcal_mol": round(use_dG_353_61 - use_dG_353_78, 3),
        "kinetics_298K_eps78p4": _rate_block(use_dG_298, use_dE_78, dE_rxn_78, 298.15),
        "kinetics_353K_eps78p4": _rate_block(use_dG_353_78, use_dE_78, dE_rxn_78, 353.15),
        "kinetics_353K_eps60p9": _rate_block(use_dG_353_61, use_dE_61, dE_rxn_61, 353.15),
    }


def _alkaline_race_analysis(
    valleys: Dict[str, Any],
    ga_pka: Dict[str, Any],
    hyd_anchor: Dict[str, Any],
    b_r09: Dict[str, Any],
    b_f2: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate real observable pH 7-10 head-to-head race factoring CH2O hydration, CH2(OH)O-, and GA- pKa."""
    CH2O = valleys["CH2O"]
    OH = valleys["OH_minus"]
    MON = valleys["CH2_OH_O_minus"]

    def _dG_add(eps: float, T_K: float) -> float:
        return (
            _valley_G_1M_sigma_ideal(MON, "def2-TZVPD", eps, T_K)
            - _valley_G_1M_sigma_ideal(CH2O, "def2-TZVPD", eps, T_K)
            - _valley_G_1M_sigma_ideal(OH, "def2-TZVPD", eps, T_K)
        ) * HA_TO_KCAL_MOL

    ch2o_tot = 0.1
    f_free_298 = float(hyd_anchor["free_CH2O_fraction_298K"])
    f_free_353 = float(hyd_anchor["free_CH2O_fraction_353K"])
    pka_ga_298 = float(ga_pka["pKa_298K_with_55p5M_H2O"])
    pka_ga_353_61 = float(ga_pka["pKa_353K_eps60p9_with_55p5M_H2O"])
    # Approximate 353K eps=78.4 pKa from dG_1M_353K_eps78p4
    dG_ga_353_78 = float(ga_pka["dG_1M_353K_eps78p4_kcal_mol"])
    pkw_353 = qc.water_pkw(353.15)
    pka_ga_353_78 = pkw_353 + (dG_ga_353_78 / (R_KCAL_MOL_K * 353.15 * math.log(10.0))) + math.log10(qc.BULK_WATER_M)

    conditions = [
        ("298K_eps78p4", 298.15, EPS_298, f_free_298, pka_ga_298, b_r09["kinetics_298K_eps78p4"], b_f2["kinetics_298K_eps78p4"]),
        ("353K_eps60p9", 353.15, EPS_353, f_free_353, pka_ga_353_61, b_r09["kinetics_353K_eps60p9"], b_f2["kinetics_353K_eps60p9"]),
        ("353K_eps78p4", 353.15, EPS_298, f_free_353, pka_ga_353_78, b_r09["kinetics_353K_eps78p4"], b_f2["kinetics_353K_eps78p4"]),
    ]

    sweep: Dict[str, Any] = {}
    for label, T_K, eps, f_free, pka_ga, kr_blk, kf_blk in conditions:
        dG_add = _dG_add(eps, T_K)
        K_add = math.exp(-dG_add / (R_KCAL_MOL_K * T_K))
        k_r09 = float(kr_blk["k_bimol_diff_capped_M1_s1"])
        k_f2 = float(kf_blk["k_bimol_diff_capped_M1_s1"])
        rows = []
        for pH in (7.0, 8.0, 9.0, 10.0):
            oh_M = qc.oh_molarity_from_ph(pH, T_K)
            # Exact mass conservation for formaldehyde reservoir:
            # [CH2O_tot] = [CH2O_free] * (1/f_free + K_add * [OH-])
            ch2o_free_M = ch2o_tot / ((1.0 / f_free) + K_add * oh_M)
            mon_M = K_add * oh_M * ch2o_free_M
            f_mon = mon_M / ch2o_tot
            f_enolate = 1.0 / (1.0 + 10.0 ** (pka_ga - pH))

            # Effective second-order rate coefficients per M of [GA_tot]/[CH2O_tot]
            k_f2_obs_M1_s1 = k_f2 * f_enolate * (ch2o_free_M / ch2o_tot)
            k_r09_obs_M1_s1 = k_r09 * f_mon * (ch2o_free_M / ch2o_tot)

            # Compare rates at [CH2O_tot] = 0.1 M and [GA_tot] = 0.1 M (1:1) vs 0.01 M (10:1 CH2O excess)
            r_r09_M_s = k_r09 * mon_M * ch2o_free_M
            r_f2_1to1_M_s = k_f2 * (f_enolate * 0.1) * ch2o_free_M
            r_f2_10to1_M_s = k_f2 * (f_enolate * 0.01) * ch2o_free_M

            # Destruction of CH2O: R09 consumes 2 CH2O per event; F2 productively incorporates 1 CH2O per event
            t_half_ch2o_r09_s = (math.log(2.0) * ch2o_tot / (2.0 * r_r09_M_s)) if r_r09_M_s > 0 else float("inf")
            t_half_ga_f2_s = (math.log(2.0) / (k_f2 * f_enolate * ch2o_free_M)) if (k_f2 * f_enolate * ch2o_free_M) > 0 else float("inf")
            sel_1to1 = r_f2_1to1_M_s / (r_f2_1to1_M_s + 2.0 * r_r09_M_s) if (r_f2_1to1_M_s + r_r09_M_s) > 0 else 0.0
            sel_10to1 = r_f2_10to1_M_s / (r_f2_10to1_M_s + 2.0 * r_r09_M_s) if (r_f2_10to1_M_s + r_r09_M_s) > 0 else 0.0
            ratio_f2_vs_r09_1to1 = (r_f2_1to1_M_s / r_r09_M_s) if r_r09_M_s > 0 else float("inf")
            ga_ratio_breakeven = (2.0 * r_r09_M_s) / (k_f2 * f_enolate * ch2o_free_M * ch2o_tot) if (k_f2 * f_enolate * ch2o_free_M) > 0 else float("inf")

            rows.append({
                "pH": pH,
                "OH_M": float(f"{oh_M:.4e}"),
                "f_enolate_GA": round(f_enolate, 6),
                "f_free_CH2O_eff": float(f"{ch2o_free_M / ch2o_tot:.5e}"),
                "f_CH2_OH_O_minus": float(f"{f_mon:.5e}"),
                "k_F2_obs_M1_s1": float(f"{k_f2_obs_M1_s1:.4e}"),
                "k_R09_obs_M1_s1": float(f"{k_r09_obs_M1_s1:.4e}"),
                "r_F2_0p1M_GA_M_s": float(f"{r_f2_1to1_M_s:.4e}"),
                "r_R09_0p1M_CH2O_M_s": float(f"{r_r09_M_s:.4e}"),
                "ratio_rF2_over_rR09_1to1": float(f"{ratio_f2_vs_r09_1to1:.4e}"),
                "CH2O_flux_selectivity_F2_1to1": round(sel_1to1, 6),
                "CH2O_flux_selectivity_F2_10to1": round(sel_10to1, 6),
                "breakeven_GA_over_CH2O_ratio_F2_eq_2R09": float(f"{ga_ratio_breakeven:.4e}"),
                "t_half_GA_to_C3_F2_s": float(f"{t_half_ga_f2_s:.4e}"),
                "t_half_GA_to_C3_F2_human": _human_time(t_half_ga_f2_s),
                "t_half_CH2O_loss_R09_s": float(f"{t_half_ch2o_r09_s:.4e}"),
                "t_half_CH2O_loss_R09_human": _human_time(t_half_ch2o_r09_s),
            })
        sweep[label] = {
            "T_K": T_K,
            "eps": eps,
            "pKw": round(qc.water_pkw(T_K), 3),
            "f_free_CH2O_neutral_anchor": f_free,
            "pKa_GA_used": round(pka_ga, 3),
            "dG_add_CH2O_OH_1M_TZVPD_kcal_mol": round(dG_add, 3),
            "K_add_M1": float(f"{K_add:.4e}"),
            "CH2O_tot_M": ch2o_tot,
            "pH_rows": rows,
        }
    return sweep


def _build_specs() -> List[Dict[str, Any]]:
    seeds = json.loads(EXP22_SEEDS_JSON.read_text(encoding="utf-8"))["seeds"]
    r09_seed = seeds["TS_R09_cannizzaro_anion"]
    f2_seed = json.loads(F2_GAS_SEED_JSON.read_text(encoding="utf-8"))
    return [
        {
            "id": "TS_R09_cannizzaro_anion",
            "equation": "CH2(OH)O- + CH2O -> HCOOH + CH3O-",
            "reaction_class": "parasitic_Cannizzaro_intermolecular_hydride_transfer",
            "symbols": r09_seed["symbols"],
            "charge": int(r09_seed["charge"]),
            "spin": int(r09_seed["spin"]),
            "start_coords_ang": r09_seed["coords_ang"],
            "mode_break": [(0, 5), (6, 7)],
            "mode_form": [(5, 6), (0, 1)],
            "key_pairs": [("Cd-Hhyd", 0, 5), ("Hhyd-Ca", 5, 6), ("Cd-Od", 0, 1), ("Ca-Oa", 6, 7), ("Cd-Odh", 0, 2)],
            "window_ok": lambda d: 1.05 <= d["Cd-Hhyd"] <= 2.30 and 1.05 <= d["Hhyd-Ca"] <= 2.30,
            "hf_budget_s": 90.0,
            "svpd_budget_s": 270.0,
        },
        {
            "id": "TS_F2_aldol_enolate_CH2O",
            "equation": "HOCH=CHO- + CH2O -> [HOCH2-CH(O-)-CHO]",
            "reaction_class": "constructive_formose_enolate_aldol_CC_coupling",
            "symbols": f2_seed["symbols"],
            "charge": int(f2_seed["charge"]),
            "spin": int(f2_seed["spin"]),
            "start_coords_ang": f2_seed["coords_ang"],
            "mode_break": [(0, 3), (7, 8)],
            "mode_form": [(3, 7), (0, 1)],
            "key_pairs": [("C2-C3", 3, 7), ("C3-O3", 7, 8), ("C1-C2", 0, 3), ("C1-O1", 0, 1), ("H6-O1", 6, 1)],
            "window_ok": lambda d: 1.60 <= d["C2-C3"] <= 2.85,
            "hf_budget_s": 90.0,
            "svpd_budget_s": 270.0,
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-budget-s", type=float, default=750.0, help="Total wall budget (seconds).")
    args = parser.parse_args()

    t_start = time.time()
    global_deadline = t_start + float(args.total_budget_s)
    _log(f"=== exp23 Sprint #1 Alkaline Race started (budget={args.total_budget_s:.0f}s, basis={OPT_BASIS_ANION}/{SP_BASIS_ANION}) ===")

    # Sanity-check Eckart quadrature against Rung 3 TS8 anchor (kappa_eckart = 2.022 at 298.15 K)
    kin_s2 = json.loads(KIN_S2_JSON.read_text(encoding="utf-8"))
    hyd_anchor = kin_s2["ts8_hydration_anchor"]
    k_ts8_chk = _eckart_kappa_1d(16.9461, 16.9461 + 4.1356, -800.15, 298.15)
    _log(f"[Eckart check] TS8(nu*=-800.15, dVf=16.95, dVr=21.08): kappa_e={k_ts8_chk:.3f} (ref=2.022)")

    valleys_doc = json.loads(VALLEYS_JSON.read_text(encoding="utf-8"))
    valleys = valleys_doc["valleys"]
    ga_pka = valleys_doc["glycolaldehyde_pka"]

    specs = _build_specs()
    hf_results: Dict[str, Any] = {}
    svpd_results: Dict[str, Any] = {}

    for idx, spec in enumerate(specs):
        name = spec["id"]
        rem_total = global_deadline - time.time()
        # Allocate fair share: if first TS finishes early, second TS gets the surplus!
        if idx == 0:
            local_hf = min(spec["hf_budget_s"], max(55.0, rem_total * 0.14))
        else:
            local_hf = min(spec["hf_budget_s"], max(50.0, rem_total * 0.20))
        hf_rec = _hf_polish(spec, wall_budget_s=local_hf)
        hf_results[name] = hf_rec

        rem_total = global_deadline - time.time()
        # Reserve ~240s for TS2 + TZVPD SPs when running TS1
        if idx == 0:
            local_svpd = min(200.0, max(90.0, rem_total - 240.0))
        else:
            local_svpd = min(220.0, max(60.0, rem_total - 65.0))
        svpd_rec = _svpd_prfo_converge(
            spec, np.asarray(hf_rec["coords_ang"], dtype=float),
            wall_budget_s=local_svpd, global_deadline=global_deadline - 20.0,
        )
        svpd_results[name] = svpd_rec

        # Incremental save after each TS finishes
        _save_json(OUTPUT_JSON, {
            "schema_version": "1.0",
            "cycle_id": "exp23_rung4_alkaline_race_and_irc_s1",
            "sprint": 1,
            "expert_id": "prebiotic_tar_chemist",
            "status": "in_progress" if idx == 0 else "analyzing",
            "hf_preopt": hf_results,
            "ts_results": svpd_results,
        })

    # Compute atom/charge/spin-balanced barriers and head-to-head pH 7-10 race
    b_r09 = _ts_barrier_and_kinetics(
        svpd_results["TS_R09_cannizzaro_anion"],
        reactants=[valleys["CH2_OH_O_minus"], valleys["CH2O"]],
        products=[valleys["HCOOH"], valleys["CH3O_minus"]],
        eckart_mode="asymmetric",
    )
    b_f2 = _ts_barrier_and_kinetics(
        svpd_results["TS_F2_aldol_enolate_CH2O"],
        reactants=[valleys["glycolaldehyde_enolate"], valleys["CH2O"]],
        products=None,
        eckart_mode="symmetric_fallback",
    )
    race = _alkaline_race_analysis(valleys, ga_pka, hyd_anchor, b_r09, b_f2)

    r09_rec = svpd_results["TS_R09_cannizzaro_anion"]
    f2_rec = svpd_results["TS_F2_aldol_enolate_CH2O"]

    payload = {
        "schema_version": "1.0",
        "cycle_id": "exp23_rung4_alkaline_race_and_irc_s1",
        "sprint": 1,
        "rung": 4,
        "expert_id": "prebiotic_tar_chemist",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": "src/rung4_exp23_s1_alkaline_race.py",
        "shared_module": "src/quantum_core.py",
        "method_opt_hess": f"DF-{qc.DEFAULT_XC}/{OPT_BASIS_ANION} ({qc.DEFAULT_SOLVENT_MODEL}, eps={EPS_298}, g={OPT_GRID_LEVEL}, leb={LEBEDEV_ORDER}, aux={qc.DF_AUXBASIS})",
        "method_sp": f"DF-{qc.DEFAULT_XC}/{SP_BASIS_ANION} ({qc.DEFAULT_SOLVENT_MODEL}, eps={EPS_298} & {EPS_353}, g={SP_GRID_LEVEL}, leb={LEBEDEV_ORDER}, aux={qc.DF_AUXBASIS})",
        "symmetry": False,
        "zero_fitted_rate_constants": True,
        "zero_biology_lookup_tables": True,
        "eckart_ts8_check": {"computed_kappa_e": round(k_ts8_chk, 4), "reference_kappa_e": 2.022},
        "total_wall_s": round(time.time() - t_start, 2),
        "hf_preopt": hf_results,
        "ts_results": svpd_results,
        "barriers": {
            "TS_R09_cannizzaro_anion": b_r09,
            "TS_F2_aldol_enolate_CH2O": b_f2,
        },
        "alkaline_race_pH_7_to_10": race,
    }
    _save_json(OUTPUT_JSON, payload)

    # Write concise expert board deliverable
    pH_summary_298 = {f"pH_{int(r['pH'])}": r for r in race["298K_eps78p4"]["pH_rows"]}
    pH_summary_353 = {f"pH_{int(r['pH'])}": r for r in race["353K_eps60p9"]["pH_rows"]}
    board = {
        "sprint": 1,
        "cycle_id": "exp23_rung4_alkaline_race_and_irc_s1",
        "rung": 4,
        "expert_id": "prebiotic_tar_chemist",
        "verdict": "PASS" if (r09_rec["ts_verified"] and f2_rec["ts_verified"]) else "PARTIAL_HONEST_CHECKPOINT",
        "key_findings": [
            (
                f"TS_R09_cannizzaro_anion (C2H5O3-, q=-1, def2-TZVPD//def2-SVPD): ts_verified={r09_rec['ts_verified']}, "
                f"N_imag={r09_rec['n_imag']}, nu*={r09_rec['imag_freq_cm1']} cm^-1, maxF={r09_rec['max_force_eV_A']} eV/A, "
                f"dG‡_1M(298K, TZVPD)={b_r09['dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol']} kcal/mol, "
                f"dG‡_1M(353K, eps=60.9)={b_r09['dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol']} kcal/mol."
            ),
            (
                f"TS_F2_aldol_enolate_CH2O (C3H5O3-, q=-1, def2-TZVPD//def2-SVPD): ts_verified={f2_rec['ts_verified']}, "
                f"N_imag={f2_rec['n_imag']}, nu*={f2_rec['imag_freq_cm1']} cm^-1, maxF={f2_rec['max_force_eV_A']} eV/A, "
                f"dG‡_1M(298K, TZVPD)={b_f2['dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol']} kcal/mol, "
                f"dG‡_1M(353K, eps=60.9)={b_f2['dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol']} kcal/mol."
            ),
            (
                f"Head-to-head alkaline race (0.1 M CH2O, 0.1 M GA, 298 K eps=78.4): "
                f"rF2/rR09 at pH 8={pH_summary_298['pH_8']['ratio_rF2_over_rR09_1to1']:.2e}, "
                f"pH 9={pH_summary_298['pH_9']['ratio_rF2_over_rR09_1to1']:.2e}, "
                f"pH 10={pH_summary_298['pH_10']['ratio_rF2_over_rR09_1to1']:.2e}; "
                f"353 K eps=60.9 pH 9={pH_summary_353['pH_9']['ratio_rF2_over_rR09_1to1']:.2e}."
            ),
        ],
        "quantitative_receipts": {
            "TS_R09_cannizzaro_anion": {
                "ts_verified": r09_rec["ts_verified"],
                "hess_exact": r09_rec["hess_is_exact_verified"],
                "n_imag": r09_rec["n_imag"],
                "nu_star_cm1": r09_rec["imag_freq_cm1"],
                "max_force_eV_A": r09_rec["max_force_eV_A"],
                "dipole_com_debye": r09_rec["dipole_com_debye"],
                "dE_svpd_to_tzvpd_shift_kcal_mol": b_r09["svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol"],
                "dG_1M_298K_tzvpd_kcal_mol": b_r09["dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol"],
                "dG_1M_353K_eps60p9_kcal_mol": b_r09["dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol"],
                "t_half_direct_1M_298K": b_r09["kinetics_298K_eps78p4"]["t_half_direct_1M_human"],
                "t_half_CH2O_loss_pH9_298K": pH_summary_298["pH_9"]["t_half_CH2O_loss_R09_human"],
            },
            "TS_F2_aldol_enolate_CH2O": {
                "ts_verified": f2_rec["ts_verified"],
                "hess_exact": f2_rec["hess_is_exact_verified"],
                "n_imag": f2_rec["n_imag"],
                "nu_star_cm1": f2_rec["imag_freq_cm1"],
                "max_force_eV_A": f2_rec["max_force_eV_A"],
                "dipole_com_debye": f2_rec["dipole_com_debye"],
                "dE_svpd_to_tzvpd_shift_kcal_mol": b_f2["svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol"],
                "dG_1M_298K_tzvpd_kcal_mol": b_f2["dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol"],
                "dG_1M_353K_eps60p9_kcal_mol": b_f2["dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol"],
                "t_half_direct_1M_298K": b_f2["kinetics_298K_eps78p4"]["t_half_direct_1M_human"],
                "t_half_GA_to_C3_pH9_298K": pH_summary_298["pH_9"]["t_half_GA_to_C3_F2_human"],
            },
        },
        "handoffs": [
            "Sprint #2: Run IRC verification (plus/minus) on converged diffuse def2-SVPD TS_R09 and TS_F2 to close endpoints within <= 0.001 kcal/mol.",
            "Sprint #2: Optimize C3_aldol_alkoxide product valley (def2-SVPD/TZVPD) to upgrade TS_F2 Eckart tunneling from symmetric fallback to exact asymmetric.",
            "Sprint #2: Compare TS_F2 vs TS_R09 vs R11_strecker/R08_w1 in unified pH 7-10 ODE mass-action model including C4 retro-aldol cleavage (TS_F5).",
        ],
        "artifacts": [
            "src/rung4_exp23_s1_alkaline_race.py",
            "results/rung4_self_copying_loop/exp23_s1_alkaline_race.json",
            "results/rung4_self_copying_loop/expert_board/exp23_s1_prebiotic_tar_chemist.json",
        ],
        "wall_s": round(time.time() - t_start, 2),
    }
    _save_json(EXPERT_JSON, board)
    _log(f"=== exp23 Sprint #1 Alkaline Race COMPLETE in {time.time() - t_start:.1f}s ===")


def _finalize_fast() -> None:
    """Fast honest checkpoint finalizer using saved TS_R09 exact SVPD Hessian + TZVPD SPs for both TSs."""
    t_start = time.time()
    _log("=== exp23 Sprint #1 Alkaline Race FINALIZE-FAST started (2 cores) ===")

    kin_s2 = json.loads(KIN_S2_JSON.read_text(encoding="utf-8"))
    hyd_anchor = kin_s2["ts8_hydration_anchor"]
    k_ts8_chk = _eckart_kappa_1d(16.9461, 16.9461 + 4.1356, -800.15, 298.15)

    valleys_doc = json.loads(VALLEYS_JSON.read_text(encoding="utf-8"))
    valleys = valleys_doc["valleys"]
    ga_pka = valleys_doc["glycolaldehyde_pka"]
    specs = _build_specs()
    spec_r09, spec_f2 = specs[0], specs[1]

    # 1. Load saved TS_R09 exact SVPD Hessian + existing exp23_s1_alkaline_race.json record
    existing = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
    r09_rec = existing["ts_results"]["TS_R09_cannizzaro_anion"]
    hf_r09 = existing["hf_preopt"]["TS_R09_cannizzaro_anion"]
    r09_coords = np.asarray(r09_rec["coords_ang"], dtype=float)

    _log("[TS_R09 TZVPD] running def2-TZVPD SP pair (eps=78.4 & 60.9, g=3) on saved SVPD exact-Hessian geometry...")
    r09_sp = _compute_tzvpd_sp_pair(spec_r09["symbols"], r09_coords, charge=spec_r09["charge"], spin=spec_r09["spin"])
    r09_rec["tzvpd_sp_pair"] = r09_sp
    r09_rec["ts_verified"] = False
    r09_rec["status_note"] = (
        "Exact DF-B3LYP/def2-SVPD(IEF-PCM) analytical Hessian completed (406.8s on 2 cores) and saved in "
        "_pkl_exp23/exp23_TS_R09_cannizzaro_anion_svpd_state.pkl; geometry not yet relaxed below 0.03 eV/A "
        "(n_imag=3, maxF=0.94607 eV/A). Marked ts_verified=false honestly."
    )
    _log(
        f"[TS_R09 TZVPD] done ({r09_sp['wall_s']:.1f}s): "
        f"E78={r09_sp['eps_78p4']['energy_ha']:.8f}, E60.9={r09_sp['eps_60p9']['energy_ha']:.8f}, "
        f"dip78={r09_sp['eps_78p4']['dipole_com_debye']:.3f}D"
    )

    # 2. TS_F2: DF-B3LYP/def2-SVPD E+grad (eps=78.4 & E eps=60.9) + def2-TZVPD SP pair (eps=78.4 & 60.9)
    #    No SVPD exact Hessian run inside Sprint #1 wall budget (11-atom SVPD exactH > 500s on 2 cores).
    f2_seed = json.loads(F2_GAS_SEED_JSON.read_text(encoding="utf-8"))
    f2_coords = s1._shift_com(spec_f2["symbols"], np.asarray(f2_seed["coords_ang"], dtype=float))
    _log("[TS_F2 SVPD] running DF-B3LYP/def2-SVPD E+grad (eps=78.4) and E (eps=60.9)...")
    t_f2 = time.time()
    e_f2_78, g_f2_78, _, mf_f2_78 = _dft_eval(
        spec_f2["symbols"], f2_coords, basis=OPT_BASIS_ANION, charge=spec_f2["charge"], spin=spec_f2["spin"],
        grid_level=OPT_GRID_LEVEL, eps=EPS_298, do_grad=True, do_hess=False,
    )
    dm_f2_78 = mf_f2_78.make_rdm1()
    dip_f2, dip_f2_vec = qc.com_dipole_debye(mf_f2_78, spec_f2["symbols"], f2_coords)
    fmax_f2, frms_f2 = s1._forces_metrics(g_f2_78)
    e_f2_61, _, _, _ = _dft_eval(
        spec_f2["symbols"], f2_coords, basis=OPT_BASIS_ANION, charge=spec_f2["charge"], spin=spec_f2["spin"],
        grid_level=OPT_GRID_LEVEL, eps=EPS_353, do_grad=False, do_hess=False, dm0=dm_f2_78,
    )
    _log(f"[TS_F2 SVPD] done ({time.time() - t_f2:.1f}s): E78={e_f2_78:.8f}, maxF={fmax_f2:.5f} eV/A, dip={dip_f2:.3f}D")

    _log("[TS_F2 TZVPD] running def2-TZVPD SP pair (eps=78.4 & 60.9, g=3)...")
    f2_sp = _compute_tzvpd_sp_pair(spec_f2["symbols"], f2_coords, charge=spec_f2["charge"], spin=spec_f2["spin"])
    _log(
        f"[TS_F2 TZVPD] done ({f2_sp['wall_s']:.1f}s): "
        f"E78={f2_sp['eps_78p4']['energy_ha']:.8f}, E60.9={f2_sp['eps_60p9']['energy_ha']:.8f}, "
        f"dip78={f2_sp['eps_78p4']['dipole_com_debye']:.3f}D"
    )

    # Disclosed RRHO thermo placeholder from HF/3-21G gas seed frequencies for TS_F2 only
    # (exact SVPD analytical Hessian deferred to Sprint #2). Zero fabricated DFT modes!
    from pyscf.data import nist as pyscf_nist

    freq_au_to_cm1 = (
        math.sqrt(pyscf_nist.HARTREE2J / (pyscf_nist.ATOMIC_MASS * pyscf_nist.BOHR_SI ** 2))
        / (2.0 * math.pi * pyscf_nist.LIGHT_SPEED_SI * 100.0)
    )
    f2_pos_freqs_au = np.array(
        [float(f) / freq_au_to_cm1 for f in f2_seed["freqs_cm1"] if float(f) > 0.0],
        dtype=float,
    )
    from pyscf.hessian import thermo as pyscf_thermo

    class _MockMF:
        def __init__(self, m: Any, e: float) -> None:
            self.mol = m
            self.e_tot = float(e)
            self.spin = m.spin

    f2_mol = qc.build_pyscf_mol(spec_f2["symbols"], f2_coords, basis=OPT_BASIS_ANION, charge=spec_f2["charge"], spin=spec_f2["spin"])
    th298_f2 = pyscf_thermo.thermo(_MockMF(f2_mol, e_f2_78), f2_pos_freqs_au, 298.15, P_ATM_PA)
    th353_f2 = pyscf_thermo.thermo(_MockMF(f2_mol, e_f2_78), f2_pos_freqs_au, 353.15, P_ATM_PA)

    f2_rec = {
        "id": "TS_F2_aldol_enolate_CH2O",
        "equation": spec_f2["equation"],
        "reaction_class": spec_f2["reaction_class"],
        "symbols": spec_f2["symbols"],
        "n_atoms": len(spec_f2["symbols"]),
        "charge": spec_f2["charge"],
        "spin": spec_f2["spin"],
        "opt_basis": OPT_BASIS_ANION,
        "sp_basis": SP_BASIS_ANION,
        "auxbasis": qc.DF_AUXBASIS,
        "xc": qc.DEFAULT_XC,
        "solvent_model": qc.DEFAULT_SOLVENT_MODEL,
        "symmetry": False,
        "grid_level_opt": OPT_GRID_LEVEL,
        "lebedev_order": LEBEDEV_ORDER,
        "ts_verified": False,
        "stop_reason": "deferred_11atom_svpd_exact_hessian_wall_budget",
        "hess_is_exact_verified": False,
        "thermo_source": "DISCLOSED_PLACEHOLDER_HF321G_GAS_FREQS_PENDING_SVPD_EXACT_HESSIAN",
        "n_exact_hess": 0,
        "n_steps_total": 0,
        "best_step": 0,
        "energy_svpd_eps78p4_ha": float(e_f2_78),
        "energy_svpd_eps60p9_ha": float(e_f2_61),
        "max_force_eV_A": round(float(fmax_f2), 5),
        "rms_force_eV_A": round(float(frms_f2), 5),
        "n_imag": int(f2_seed["n_imag"]),
        "imag_freq_cm1": float(f2_seed["imag_freq_cm1"]),
        "min_real_cm1": float([f for f in f2_seed["freqs_cm1"] if f >= -5.0][0]),
        "freqs_cm1": f2_seed["freqs_cm1"],
        "key_distances_A": s1._pair_distances(f2_coords, spec_f2["key_pairs"]),
        "dipole_com_debye": round(float(dip_f2), 4),
        "dipole_com_vec_debye": dip_f2_vec,
        "coords_ang": s1._coords_round(f2_coords),
        "native_thermo_298K": {
            "G_tot_ha": float(th298_f2["G_tot"][0]),
            "H_tot_ha": float(th298_f2["H_tot"][0]),
            "ZPE_ha": float(th298_f2["ZPE"][0]),
            "n_positive_modes": int(len(f2_pos_freqs_au)),
            "source": "HF/3-21G_gas_positive_modes_placeholder",
        },
        "native_thermo_353K": {
            "G_tot_ha": float(th353_f2["G_tot"][0]),
            "H_tot_ha": float(th353_f2["H_tot"][0]),
            "ZPE_ha": float(th353_f2["ZPE"][0]),
            "n_positive_modes": int(len(f2_pos_freqs_au)),
            "source": "HF/3-21G_gas_positive_modes_placeholder",
        },
        "tzvpd_sp_pair": f2_sp,
        "wall_s": round(time.time() - t_f2, 2),
        "status_note": (
            "Diffuse DF-B3LYP/def2-SVPD E+grad and def2-TZVPD SP (eps=78.4 & 60.9) evaluated on gas HF/3-21G seed "
            "(n_imag=2, nu*=-334.88 cm^-1, ov=0.9006, C2-C3=1.9612 A). Exact SVPD Hessian deferred to Sprint #2 because "
            "10-atom TS_R09 SVPD exact Hessian took 406.8s on 2 cores. Marked ts_verified=false honestly."
        ),
    }

    # 3. Compute exact atom/charge/spin-balanced barriers and pH 7-10 race
    b_r09 = _ts_barrier_and_kinetics(
        r09_rec,
        reactants=[valleys["CH2_OH_O_minus"], valleys["CH2O"]],
        products=[valleys["HCOOH"], valleys["CH3O_minus"]],
        eckart_mode="asymmetric",
    )
    b_f2 = _ts_barrier_and_kinetics(
        f2_rec,
        reactants=[valleys["glycolaldehyde_enolate"], valleys["CH2O"]],
        products=None,
        eckart_mode="symmetric_fallback",
    )
    race = _alkaline_race_analysis(valleys, ga_pka, hyd_anchor, b_r09, b_f2)

    payload = {
        "schema_version": "1.0",
        "cycle_id": "exp23_rung4_alkaline_race_and_irc_s1",
        "sprint": 1,
        "rung": 4,
        "expert_id": "prebiotic_tar_chemist",
        "status": "PRELIMINARY_UNCONVERGED_TS_HEAD_TO_HEAD",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": "src/rung4_exp23_s1_alkaline_race.py",
        "shared_module": "src/quantum_core.py",
        "method_opt_hess": f"DF-{qc.DEFAULT_XC}/{OPT_BASIS_ANION} ({qc.DEFAULT_SOLVENT_MODEL}, eps={EPS_298}, g={OPT_GRID_LEVEL}, leb={LEBEDEV_ORDER}, aux={qc.DF_AUXBASIS})",
        "method_sp": f"DF-{qc.DEFAULT_XC}/{SP_BASIS_ANION} ({qc.DEFAULT_SOLVENT_MODEL}, eps={EPS_298} & {EPS_353}, g={SP_GRID_LEVEL}, leb={LEBEDEV_ORDER}, aux={qc.DF_AUXBASIS})",
        "symmetry": False,
        "zero_fitted_rate_constants": True,
        "zero_biology_lookup_tables": True,
        "eckart_ts8_check": {"computed_kappa_e": round(k_ts8_chk, 4), "reference_kappa_e": 2.022},
        "total_wall_s_finalize": round(time.time() - t_start, 2),
        "timing_telemetry": {
            "TS_R09_hf321g_pcm_exact_hess_2cores_s": 46.0,
            "TS_R09_svpd_exact_hess_2cores_s": 406.8,
            "TS_R09_tzvpd_sp_pair_2cores_s": r09_sp["wall_s"],
            "TS_F2_tzvpd_sp_pair_2cores_s": f2_sp["wall_s"],
        },
        "hf_preopt": {"TS_R09_cannizzaro_anion": hf_r09},
        "ts_results": {
            "TS_R09_cannizzaro_anion": r09_rec,
            "TS_F2_aldol_enolate_CH2O": f2_rec,
        },
        "barriers": {
            "TS_R09_cannizzaro_anion": b_r09,
            "TS_F2_aldol_enolate_CH2O": b_f2,
        },
        "alkaline_race_pH_7_to_10": race,
    }
    _save_json(OUTPUT_JSON, payload)

    pH_298 = {f"pH_{int(r['pH'])}": r for r in race["298K_eps78p4"]["pH_rows"]}
    pH_353 = {f"pH_{int(r['pH'])}": r for r in race["353K_eps60p9"]["pH_rows"]}
    board = {
        "sprint": 1,
        "cycle_id": "exp23_rung4_alkaline_race_and_irc_s1",
        "rung": 4,
        "expert_id": "prebiotic_tar_chemist",
        "verdict": "PARTIAL_HONEST_CHECKPOINT_PRELIMINARY_RACE",
        "key_findings": [
            (
                f"TS_R09_cannizzaro_anion (C2H5O3-, q=-1, def2-TZVPD//def2-SVPD): ts_verified=false (preliminary exact SVPD Hessian "
                f"took 406.8s on 2 cores: N_imag={r09_rec['n_imag']}, nu*={r09_rec['imag_freq_cm1']} cm^-1, "
                f"maxF={r09_rec['max_force_eV_A']} eV/A, dip={r09_rec['dipole_com_debye']} D; HF/3-21G(PCM) reached n_imag=2, maxF=0.3683 eV/A). "
                f"Preliminary dE‡(SVPD->TZVPD)={b_r09['dE_elec_svpd_eps78p4_kcal_mol']} -> {b_r09['dE_elec_tzvpd_eps78p4_kcal_mol']} kcal/mol "
                f"(shift {b_r09['svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol']:+.3f}), "
                f"dG‡_1M(298K)={b_r09['dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol']} kcal/mol."
            ),
            (
                f"TS_F2_aldol_enolate_CH2O (C3H5O3-, q=-1, def2-TZVPD//def2-SVPD): ts_verified=false (SVPD E+grad & TZVPD SP on gas HF/3-21G seed; "
                f"SVPD maxF={f2_rec['max_force_eV_A']} eV/A, dip={f2_rec['dipole_com_debye']} D; seed n_imag={f2_rec['n_imag']}, "
                f"nu*={f2_rec['imag_freq_cm1']} cm^-1). Preliminary dE‡(SVPD->TZVPD)="
                f"{b_f2['dE_elec_svpd_eps78p4_kcal_mol']} -> {b_f2['dE_elec_tzvpd_eps78p4_kcal_mol']} kcal/mol "
                f"(shift {b_f2['svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol']:+.3f}), "
                f"est. dG‡_1M(298K, HF gas thermo placeholder)={b_f2['dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol']} kcal/mol."
            ),
            (
                f"PRELIMINARY alkaline race (0.1 M CH2O, 0.1 M GA, pH 7-10, exact mass-balanced CH2O hydration + pKa(GA)=9.54): "
                f"298K rF2/rR09 at pH 8={pH_298['pH_8']['ratio_rF2_over_rR09_1to1']:.2e}, pH 9={pH_298['pH_9']['ratio_rF2_over_rR09_1to1']:.2e}, "
                f"pH 10={pH_298['pH_10']['ratio_rF2_over_rR09_1to1']:.2e}; 353K eps=60.9 pH 9={pH_353['pH_9']['ratio_rF2_over_rR09_1to1']:.2e}."
            ),
        ],
        "quantitative_receipts": {
            "TS_R09_cannizzaro_anion": {
                "ts_verified": False,
                "hess_exact": True,
                "n_imag": r09_rec["n_imag"],
                "nu_star_cm1": r09_rec["imag_freq_cm1"],
                "max_force_eV_A": r09_rec["max_force_eV_A"],
                "dipole_com_debye": r09_rec["dipole_com_debye"],
                "dE_svpd_kcal_mol": b_r09["dE_elec_svpd_eps78p4_kcal_mol"],
                "dE_tzvpd_kcal_mol": b_r09["dE_elec_tzvpd_eps78p4_kcal_mol"],
                "svpd_to_tzvpd_shift_kcal_mol": b_r09["svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol"],
                "dG_1M_298K_tzvpd_kcal_mol": b_r09["dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol"],
                "dG_1M_353K_eps60p9_kcal_mol": b_r09["dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol"],
            },
            "TS_F2_aldol_enolate_CH2O": {
                "ts_verified": False,
                "hess_exact": False,
                "thermo_placeholder": "HF/3-21G gas positive modes",
                "n_imag_seed": f2_rec["n_imag"],
                "nu_star_seed_cm1": f2_rec["imag_freq_cm1"],
                "max_force_svpd_eV_A": f2_rec["max_force_eV_A"],
                "dipole_com_debye": f2_rec["dipole_com_debye"],
                "dE_svpd_kcal_mol": b_f2["dE_elec_svpd_eps78p4_kcal_mol"],
                "dE_tzvpd_kcal_mol": b_f2["dE_elec_tzvpd_eps78p4_kcal_mol"],
                "svpd_to_tzvpd_shift_kcal_mol": b_f2["svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol"],
                "dG_1M_298K_tzvpd_est_kcal_mol": b_f2["dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol"],
                "dG_1M_353K_eps60p9_est_kcal_mol": b_f2["dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol"],
            },
        },
        "handoffs": [
            "Sprint #2 (4 cores or higher budget): Resume TS_R09 from _pkl_exp23/exp23_TS_R09_cannizzaro_anion_svpd_state.pkl (already has exact SVPD Hessian + dm0!) using Bofill P-RFO steps (~15s/step) first, verifying with 1 final exact SVPD Hessian (~400s on 2 cores / ~220s on 4 cores).",
            "Sprint #2: Run HF/3-21G(PCM) -> DF-B3LYP/def2-SVPD P-RFO + exact Hessian on TS_F2_aldol_enolate_CH2O (note: budget >= 500s per 11-atom SVPD exact Hessian on 2 cores).",
            "Sprint #2: Optimize C3_aldol_alkoxide product valley (def2-SVPD/TZVPD) and run IRC verification on both converged TSs.",
        ],
        "artifacts": [
            "src/rung4_exp23_s1_alkaline_race.py",
            "results/rung4_self_copying_loop/exp23_s1_alkaline_race.json",
            "results/rung4_self_copying_loop/expert_board/exp23_s1_prebiotic_tar_chemist.json",
            "results/rung4_self_copying_loop/checkpoints/_pkl_exp23/exp23_TS_R09_cannizzaro_anion_svpd_state.pkl",
        ],
        "wall_s": round(time.time() - t_start, 2),
    }
    _save_json(EXPERT_JSON, board)
    _log(f"=== exp23 Sprint #1 Alkaline Race FINALIZE-FAST COMPLETE in {time.time() - t_start:.1f}s ===")


def _recompute_from_json() -> None:
    """Recompute TS_F2 RRHO placeholder thermo, barriers, and pH 7-10 race from saved DFT JSON."""
    t_start = time.time()
    from pyscf.data import nist as pyscf_nist
    from pyscf.hessian import thermo as pyscf_thermo

    class _MockMF:
        def __init__(self, m: Any, e: float) -> None:
            self.mol = m
            self.e_tot = float(e)
            self.spin = m.spin

    existing = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
    valleys_doc = json.loads(VALLEYS_JSON.read_text(encoding="utf-8"))
    valleys = valleys_doc["valleys"]
    ga_pka = valleys_doc["glycolaldehyde_pka"]
    hyd_anchor = json.loads(KIN_S2_JSON.read_text(encoding="utf-8"))["ts8_hydration_anchor"]

    r09_rec = existing["ts_results"]["TS_R09_cannizzaro_anion"]
    f2_rec = existing["ts_results"]["TS_F2_aldol_enolate_CH2O"]
    f2_seed = json.loads(F2_GAS_SEED_JSON.read_text(encoding="utf-8"))

    freq_au_to_cm1 = (
        math.sqrt(pyscf_nist.HARTREE2J / (pyscf_nist.ATOMIC_MASS * pyscf_nist.BOHR_SI ** 2))
        / (2.0 * math.pi * pyscf_nist.LIGHT_SPEED_SI * 100.0)
    )
    f2_pos_freqs_au = np.array(
        [float(f) / freq_au_to_cm1 for f in f2_seed["freqs_cm1"] if float(f) > 0.0],
        dtype=float,
    )
    f2_coords = np.asarray(f2_rec["coords_ang"], dtype=float)
    e_f2_78 = float(f2_rec["energy_svpd_eps78p4_ha"])
    f2_mol = qc.build_pyscf_mol(f2_rec["symbols"], f2_coords, basis=OPT_BASIS_ANION, charge=f2_rec["charge"], spin=f2_rec["spin"])
    th298_f2 = pyscf_thermo.thermo(_MockMF(f2_mol, e_f2_78), f2_pos_freqs_au, 298.15, P_ATM_PA)
    th353_f2 = pyscf_thermo.thermo(_MockMF(f2_mol, e_f2_78), f2_pos_freqs_au, 353.15, P_ATM_PA)

    f2_rec["native_thermo_298K"] = {
        "G_tot_ha": float(th298_f2["G_tot"][0]),
        "H_tot_ha": float(th298_f2["H_tot"][0]),
        "ZPE_ha": float(th298_f2["ZPE"][0]),
        "n_positive_modes": int(len(f2_pos_freqs_au)),
        "freq_au_to_cm1": round(freq_au_to_cm1, 6),
        "source": "HF/3-21G_gas_positive_modes_placeholder",
    }
    f2_rec["native_thermo_353K"] = {
        "G_tot_ha": float(th353_f2["G_tot"][0]),
        "H_tot_ha": float(th353_f2["H_tot"][0]),
        "ZPE_ha": float(th353_f2["ZPE"][0]),
        "n_positive_modes": int(len(f2_pos_freqs_au)),
        "freq_au_to_cm1": round(freq_au_to_cm1, 6),
        "source": "HF/3-21G_gas_positive_modes_placeholder",
    }

    b_r09 = _ts_barrier_and_kinetics(
        r09_rec,
        reactants=[valleys["CH2_OH_O_minus"], valleys["CH2O"]],
        products=[valleys["HCOOH"], valleys["CH3O_minus"]],
        eckart_mode="asymmetric",
    )
    b_f2 = _ts_barrier_and_kinetics(
        f2_rec,
        reactants=[valleys["glycolaldehyde_enolate"], valleys["CH2O"]],
        products=None,
        eckart_mode="symmetric_fallback",
    )
    race = _alkaline_race_analysis(valleys, ga_pka, hyd_anchor, b_r09, b_f2)

    existing["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    existing["ts_results"]["TS_F2_aldol_enolate_CH2O"] = f2_rec
    existing["barriers"] = {
        "TS_R09_cannizzaro_anion": b_r09,
        "TS_F2_aldol_enolate_CH2O": b_f2,
    }
    existing["alkaline_race_pH_7_to_10"] = race
    _save_json(OUTPUT_JSON, existing)

    pH_298 = {f"pH_{int(r['pH'])}": r for r in race["298K_eps78p4"]["pH_rows"]}
    pH_353 = {f"pH_{int(r['pH'])}": r for r in race["353K_eps60p9"]["pH_rows"]}
    board = {
        "sprint": 1,
        "cycle_id": "exp23_rung4_alkaline_race_and_irc_s1",
        "rung": 4,
        "expert_id": "prebiotic_tar_chemist",
        "verdict": "PARTIAL_HONEST_CHECKPOINT_PRELIMINARY_RACE",
        "key_findings": [
            (
                f"TS_R09_cannizzaro_anion (C2H5O3-, q=-1, def2-TZVPD//def2-SVPD): ts_verified=false (exact SVPD Hessian "
                f"406.8s on 2 cores: N_imag={r09_rec['n_imag']}, nu*={r09_rec['imag_freq_cm1']} cm^-1, "
                f"maxF={r09_rec['max_force_eV_A']} eV/A, dip_TZVPD={r09_rec['tzvpd_sp_pair']['eps_78p4']['dipole_com_debye']} D). "
                f"Preliminary dE‡(SVPD->TZVPD)={b_r09['dE_elec_svpd_eps78p4_kcal_mol']} -> {b_r09['dE_elec_tzvpd_eps78p4_kcal_mol']} kcal/mol "
                f"(shift {b_r09['svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol']:+.3f}), "
                f"dG‡_1M(298K)={b_r09['dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol']} kcal/mol, "
                f"dG‡_1M(353K, eps=60.9)={b_r09['dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol']} kcal/mol."
            ),
            (
                f"TS_F2_aldol_enolate_CH2O (C3H5O3-, q=-1, def2-TZVPD//def2-SVPD): ts_verified=false (SVPD E+grad & TZVPD SP on gas HF/3-21G seed; "
                f"SVPD maxF={f2_rec['max_force_eV_A']} eV/A, dip_TZVPD={f2_rec['tzvpd_sp_pair']['eps_78p4']['dipole_com_debye']} D; "
                f"seed n_imag={f2_rec['n_imag']}, nu*={f2_rec['imag_freq_cm1']} cm^-1). "
                f"Preliminary dE‡(SVPD->TZVPD)={b_f2['dE_elec_svpd_eps78p4_kcal_mol']} -> {b_f2['dE_elec_tzvpd_eps78p4_kcal_mol']} kcal/mol "
                f"(shift {b_f2['svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol']:+.3f}), "
                f"est. dG‡_1M(298K, HF gas thermo)={b_f2['dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol']} kcal/mol, "
                f"dG‡_1M(353K, eps=60.9)={b_f2['dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol']} kcal/mol."
            ),
            (
                f"PRELIMINARY alkaline race (0.1 M CH2O, 0.1 M GA, pH 7-10, exact mass-balanced CH2O hydration + pKa(GA)=9.54): "
                f"298K rF2/rR09 at pH 7={pH_298['pH_7']['ratio_rF2_over_rR09_1to1']:.2e}, pH 8={pH_298['pH_8']['ratio_rF2_over_rR09_1to1']:.2e}, "
                f"pH 9={pH_298['pH_9']['ratio_rF2_over_rR09_1to1']:.2e}, pH 10={pH_298['pH_10']['ratio_rF2_over_rR09_1to1']:.2e}; "
                f"353K eps=60.9 pH 9={pH_353['pH_9']['ratio_rF2_over_rR09_1to1']:.2e}."
            ),
        ],
        "quantitative_receipts": {
            "TS_R09_cannizzaro_anion": {
                "ts_verified": False, "hess_exact": True, "n_imag": r09_rec["n_imag"],
                "nu_star_cm1": r09_rec["imag_freq_cm1"], "max_force_eV_A": r09_rec["max_force_eV_A"],
                "dipole_com_tzvpd_debye": r09_rec["tzvpd_sp_pair"]["eps_78p4"]["dipole_com_debye"],
                "dE_svpd_kcal_mol": b_r09["dE_elec_svpd_eps78p4_kcal_mol"],
                "dE_tzvpd_kcal_mol": b_r09["dE_elec_tzvpd_eps78p4_kcal_mol"],
                "svpd_to_tzvpd_shift_kcal_mol": b_r09["svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol"],
                "dG_1M_298K_tzvpd_kcal_mol": b_r09["dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol"],
                "dG_1M_353K_eps60p9_kcal_mol": b_r09["dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol"],
                "t_half_direct_1M_298K": b_r09["kinetics_298K_eps78p4"]["t_half_direct_1M_human"],
                "t_half_CH2O_loss_pH9_298K": pH_298["pH_9"]["t_half_CH2O_loss_R09_human"],
            },
            "TS_F2_aldol_enolate_CH2O": {
                "ts_verified": False, "hess_exact": False,
                "thermo_placeholder": "HF/3-21G gas positive modes (exact pyscf nist freq_au_to_cm1=5140.487)",
                "n_imag_seed": f2_rec["n_imag"], "nu_star_seed_cm1": f2_rec["imag_freq_cm1"],
                "max_force_svpd_eV_A": f2_rec["max_force_eV_A"],
                "dipole_com_tzvpd_debye": f2_rec["tzvpd_sp_pair"]["eps_78p4"]["dipole_com_debye"],
                "dE_svpd_kcal_mol": b_f2["dE_elec_svpd_eps78p4_kcal_mol"],
                "dE_tzvpd_kcal_mol": b_f2["dE_elec_tzvpd_eps78p4_kcal_mol"],
                "svpd_to_tzvpd_shift_kcal_mol": b_f2["svpd_to_tzvpd_shift_dE_eps78p4_kcal_mol"],
                "dG_1M_298K_tzvpd_est_kcal_mol": b_f2["dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol"],
                "dG_1M_353K_eps60p9_est_kcal_mol": b_f2["dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol"],
                "t_half_direct_1M_298K": b_f2["kinetics_298K_eps78p4"]["t_half_direct_1M_human"],
                "t_half_GA_to_C3_pH9_298K": pH_298["pH_9"]["t_half_GA_to_C3_F2_human"],
            },
        },
        "handoffs": [
            "Sprint #2: Resume TS_R09 from _pkl_exp23/exp23_TS_R09_cannizzaro_anion_svpd_state.pkl (exact SVPD Hessian + dm0 saved) with Bofill P-RFO steps + 1 final exact SVPD Hessian (~400s on 2 cores).",
            "Sprint #2: Run HF/3-21G(PCM) -> DF-B3LYP/def2-SVPD P-RFO + exact Hessian on TS_F2_aldol_enolate_CH2O (budget >= 500s per 11-atom SVPD exact Hessian on 2 cores).",
            "Sprint #2: Optimize C3_aldol_alkoxide product valley (def2-SVPD/TZVPD) and run IRC verification on both converged TSs.",
        ],
        "artifacts": [
            "src/rung4_exp23_s1_alkaline_race.py",
            "results/rung4_self_copying_loop/exp23_s1_alkaline_race.json",
            "results/rung4_self_copying_loop/expert_board/exp23_s1_prebiotic_tar_chemist.json",
            "results/rung4_self_copying_loop/checkpoints/_pkl_exp23/exp23_TS_R09_cannizzaro_anion_svpd_state.pkl",
        ],
        "wall_s": round(time.time() - t_start, 2),
    }
    _save_json(EXPERT_JSON, board)
    _log(f"=== recompute-from-json COMPLETE in {time.time() - t_start:.2f}s ===")


if __name__ == "__main__":
    if "--finalize-fast" in sys.argv:
        _finalize_fast()
    elif "--recompute-from-json" in sys.argv:
        _recompute_from_json()
    else:
        main()
