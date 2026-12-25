"""Focused <= 8-min damped Bofill P-RFO continuation on TS_R09_cannizzaro_anion (exp23 Sprint #1).

Resumes directly from BEST geometry (step 9) stored in
`checkpoints/_pkl_exp23/exp23_TS_R09_svpd_polished_state.pkl`:
  E_SVPD = -304.77135254 Ha, maxF = 0.23439 eV/A, n_imag = 2 ([-1082.68, -123.48, +84.0]).

Uses a tighter trust radius (0.028 -> 0.015 A) with overshoot backtracking to prevent the
step 7-11 zig-zag (0.23 <-> 0.50 eV/A) and cleanly relax the -123.48 cm^-1 CH2O torsion
plus O1-C0-O2-H3 dihedral toward maxF < 0.03 eV/A, n_imag = 1.

Runs the final exact DF-B3LYP/def2-SVPD Hessian ONLY if maxF <= 0.05 eV/A with n_imag == 1
is reached within ~135 s (so total runtime stays <= ~8-9 min); otherwise skips exactH cleanly,
saves the state .pkl, updates def2-TZVPD SPs (eps=78.4 & 60.9), and writes
`results/rung4_self_copying_loop/exp23_s1_r09_final.json`.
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
from typing import Any, Dict, List, Tuple

import numpy as np
from pyscf import lib

lib.num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import quantum_core as qc  # noqa: E402
from src import rung4_exp22_s1_ts_f1_r08taut as s1  # noqa: E402
from src import rung4_exp23_s1_alkaline_race as race_mod  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PKL_DIR = CKPT_DIR / "_pkl_exp23"
IN_PKL = PKL_DIR / "exp23_TS_R09_svpd_polished_state.pkl"
OUT_PKL = PKL_DIR / "exp23_TS_R09_final_state.pkl"
OUT_JSON = RESULTS_DIR / "exp23_s1_r09_final.json"
ORIG_RACE_JSON = RESULTS_DIR / "exp23_s1_alkaline_race.json"
VALLEYS_JSON = RESULTS_DIR / "exp22_s1_valleys.json"
KIN_S2_JSON = RESULTS_DIR / "exp22_s2_kinetics_and_fixes.json"
LOG_PATH = CKPT_DIR / "exp23_r09_final.log"

KEY_PAIRS = [("Cd-Hhyd", 0, 5), ("Hhyd-Ca", 5, 6), ("Cd-Od", 0, 1), ("Ca-Oa", 6, 7), ("Cd-Odh", 0, 2), ("Hdh-Oa", 3, 7)]


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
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


def _dihedral_deg(coords: np.ndarray, i: int, j: int, k: int, l: int) -> float:
    p0, p1, p2, p3 = coords[i], coords[j], coords[k], coords[l]
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / max(float(np.linalg.norm(b1)), 1e-12)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return round(float(math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w))))), 2)


def _window_ok(kd: Dict[str, float]) -> bool:
    return 1.05 <= kd["Cd-Hhyd"] <= 2.25 and 1.05 <= kd["Hhyd-Ca"] <= 2.25


def _score(is_exact: bool, n_im: int, fm: float) -> Tuple[int, int, float]:
    if is_exact and n_im == 1 and fm < 0.03:
        return (0, 0, fm)
    if is_exact and n_im == 1:
        return (1, 0, fm)
    if n_im == 1 and fm < 0.03:
        return (2, 0, fm)
    if n_im == 1:
        return (3, 0, fm)
    return (4, abs(n_im - 1), fm)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bofill-budget-s", type=float, default=330.0)
    parser.add_argument("--exact-hess-trigger-elapsed-s", type=float, default=145.0)
    parser.add_argument("--max-steps", type=int, default=22)
    args = parser.parse_args()

    t0 = time.time()
    opt_basis, sp_basis = qc.choose_basis_for_charge(-1)
    assert opt_basis == "def2-SVPD" and sp_basis == "def2-TZVPD"

    st = pickle.loads(IN_PKL.read_bytes())
    syms = list(st["symbols"])
    charge = int(st["charge"])
    spin = int(st["spin"])
    # Resume directly from BEST saved state (step 9: maxF=0.23439, n_imag=2)
    coords = s1._shift_com(syms, np.asarray(st["best_coords_ang"], dtype=float))
    e = float(st["best_energy_ha"])
    g = np.asarray(st["best_grad"], dtype=float)
    H = np.asarray(st["best_hess"], dtype=float)
    dm0 = np.asarray(st["best_dm0"], dtype=float)

    raw0 = s1._harmonic_analysis(syms, coords, H)
    har = race_mod._har_wrap(syms, coords, H)
    prev_mode = np.asarray(raw0["modes_mw"][:, 0], dtype=float).copy()
    fmax, frms = s1._forces_metrics(g)

    _log(
        f"=== TS_R09 Damped Bofill Continuation started from best step 9 === "
        f"E={e:.8f} maxF={fmax:.5f} rmsF={frms:.5f} n_imag={har['n_imag']} "
        f"freqs[:5]={har['freqs_cm1'][:5]} phi(O1C0O2H3)={_dihedral_deg(coords, 1, 0, 2, 3)} deg"
    )

    history: List[Dict[str, Any]] = [{
        "step": 0, "energy_ha": round(e, 9), "maxF_eV_A": round(fmax, 5), "rmsF_eV_A": round(frms, 5),
        "n_imag": har["n_imag"], "nu_star_cm1": har["imag_freq_cm1"], "freqs_first_5": har["freqs_cm1"][:5],
        "phi_O1C0O2H3_deg": _dihedral_deg(coords, 1, 0, 2, 3), "hess_exact": False, "wall_s": 0.0,
        "key_dist": s1._pair_distances(coords, KEY_PAIRS),
    }]
    best: Dict[str, Any] = {
        "step": 0, "coords": coords.copy(), "energy": e, "grad": g.copy(), "hess": H.copy(),
        "dm0": dm0.copy(), "har": har, "maxF": fmax, "rmsF": frms, "hess_exact": False,
        "dip": 3.55, "dip_vec": [0.0, 0.0, 0.0],
    }

    def _ckpt(step: int, status: str) -> None:
        OUT_PKL.write_bytes(pickle.dumps({
            "id": "TS_R09_cannizzaro_anion", "step": step, "status": status, "symbols": syms,
            "charge": charge, "spin": spin, "opt_basis": opt_basis,
            "coords_ang": coords, "energy_ha": e, "grad": g, "hess": H, "dm0": dm0,
            "best_coords_ang": best["coords"], "best_energy_ha": best["energy"],
            "best_grad": best["grad"], "best_hess": best["hess"], "best_dm0": best["dm0"],
            "best_har": best["har"], "best_maxF": best["maxF"], "best_rmsF": best["rmsF"],
            "best_hess_exact": best["hess_exact"], "history": history,
        }))

    stop_reason = "max_steps"
    trust_cap = 0.028  # tighter to eliminate step 7-11 overshoot zig-zag
    rejects_in_row = 0

    for step in range(1, args.max_steps + 1):
        if har["n_imag"] == 1 and fmax < 0.030 and step >= 2:
            stop_reason = "bofill_converged_fmax_0p03_n1"
            _log(f"[Bofill] TARGET HIT at step {step - 1}: maxF={fmax:.5f} < 0.03, n_imag=1!")
            break
        elapsed = time.time() - t0
        if elapsed > args.bofill_budget_s:
            stop_reason = "bofill_budget_reached"
            _log(f"[Bofill] budget {args.bofill_budget_s:.0f}s reached at step {step - 1} (elapsed={elapsed:.1f}s)")
            break

        max_step = min(trust_cap, 0.028 if fmax > 0.12 else (0.020 if fmax > 0.05 else 0.014))
        dx, chosen_mode, mode_k, ov, _ = s1._prfo_step(
            syms, coords, g, H, prev_mode_mw=prev_mode, max_step_A=max_step, min_mode_overlap=0.35,
        )
        # Keep geometry strictly sane
        cand = s1._shift_com(syms, coords + dx)
        kd_chk = s1._pair_distances(cand, KEY_PAIRS)
        if not _window_ok(kd_chk):
            cand = s1._shift_com(syms, coords + 0.5 * dx)
            if not _window_ok(s1._pair_distances(cand, KEY_PAIRS)):
                stop_reason = "geometry_window_guard"
                break

        ts = time.time()
        e_new, g_new, _, mf_new = race_mod._dft_eval(
            syms, cand, basis=opt_basis, charge=charge, spin=spin,
            grid_level=race_mod.OPT_GRID_LEVEL, eps=race_mod.EPS_298,
            do_grad=True, do_hess=False, dm0=dm0,
        )
        dt = time.time() - ts
        fmax_new, frms_new = s1._forces_metrics(g_new)
        dm_new = mf_new.make_rdm1()

        # Always update curvature gently when step is small and valid, but backtrack position if force jumps > 1.25x
        dx_bohr = (cand - coords).reshape(-1) * qc.ANG_TO_BOHR
        dg = (g_new - g).reshape(-1)
        H_cand = s1._bofill_update(H, dx_bohr, dg)

        if fmax_new > max(1.25 * fmax, fmax + 0.06) and rejects_in_row < 2:
            # Keep improved curvature information in H, tighten trust radius, retry from un-overshot coords!
            H = H_cand
            trust_cap = max(0.010, trust_cap * 0.55)
            rejects_in_row += 1
            har_chk = race_mod._har_wrap(syms, coords, H)
            _log(
                f"[Bofill] step {step:2d} ({dt:.1f}s) DAMPED REJECT: maxF {fmax:.4f}->{fmax_new:.4f}, "
                f"trust_cap={trust_cap:.3f}A (updated H: n_imag={har_chk['n_imag']}, freqs[:3]={har_chk['freqs_cm1'][:3]})"
            )
            history.append({
                "step": step, "rejected": True, "energy_ha": round(e_new, 9),
                "maxF_eV_A": round(fmax_new, 5), "trust_cap_A": round(trust_cap, 4), "wall_s": round(dt, 1),
            })
            continue

        rejects_in_row = 0
        if fmax_new < fmax * 0.90 and frms_new < frms * 0.95:
            trust_cap = min(0.036, trust_cap * 1.15)
        elif frms_new > frms * 1.05:
            trust_cap = max(0.012, trust_cap * 0.80)

        H = H_cand
        coords, e, g, dm0 = cand, e_new, g_new, dm_new
        prev_mode = chosen_mode
        fmax, frms = fmax_new, frms_new
        har = race_mod._har_wrap(syms, coords, H)
        dip, dip_vec = qc.com_dipole_debye(mf_new, syms, coords)
        kd_cur = s1._pair_distances(coords, KEY_PAIRS)
        phi = _dihedral_deg(coords, 1, 0, 2, 3)

        history.append({
            "step": step, "energy_ha": round(e, 9), "maxF_eV_A": round(fmax, 5), "rmsF_eV_A": round(frms, 5),
            "n_imag": har["n_imag"], "nu_star_cm1": har["imag_freq_cm1"], "freqs_first_5": har["freqs_cm1"][:5],
            "mode_k": int(mode_k), "ov": round(float(ov), 3), "trust_cap_A": round(trust_cap, 4),
            "phi_O1C0O2H3_deg": phi, "hess_exact": False, "wall_s": round(dt, 1), "key_dist": kd_cur,
        })
        _log(
            f"[Bofill] step {step:2d} ({dt:.1f}s): E={e:.8f} maxF={fmax:.5f} rmsF={frms:.5f} "
            f"n_imag={har['n_imag']} freqs[:4]={har['freqs_cm1'][:4]} ov={ov:.2f} "
            f"phi={phi:+.1f} Cd-H={kd_cur['Cd-Hhyd']:.4f} H-Ca={kd_cur['Hhyd-Ca']:.4f}"
        )

        if _score(False, har["n_imag"], fmax) < _score(best["hess_exact"], best["har"]["n_imag"], best["maxF"]):
            best = {
                "step": step, "coords": coords.copy(), "energy": e, "grad": g.copy(), "hess": H.copy(),
                "dm0": dm0.copy(), "har": har, "maxF": fmax, "rmsF": frms, "hess_exact": False,
                "dip": dip, "dip_vec": dip_vec,
            }
        _ckpt(step, "running")

    # Conditional final exact DF-B3LYP/def2-SVPD Hessian ONLY if maxF <= 0.05 & n_imag == 1 early enough
    ran_final_exact_hess = False
    exact_hess_wall_s = None
    elapsed_now = time.time() - t0
    if best["maxF"] <= 0.05 and best["har"]["n_imag"] == 1 and elapsed_now <= args.exact_hess_trigger_elapsed_s:
        _log(
            f"[ExactH] HIT maxF={best['maxF']:.5f} <= 0.05 & n_imag=1 at elapsed={elapsed_now:.1f}s "
            f"<= {args.exact_hess_trigger_elapsed_s:.0f}s! Running final exact DF-B3LYP/def2-SVPD Hessian..."
        )
        th = time.time()
        e_x, g_x, H_x, mf_x = race_mod._dft_eval(
            syms, best["coords"], basis=opt_basis, charge=charge, spin=spin,
            grid_level=race_mod.OPT_GRID_LEVEL, eps=race_mod.EPS_298,
            do_grad=True, do_hess=True, dm0=best["dm0"],
        )
        exact_hess_wall_s = round(time.time() - th, 2)
        ran_final_exact_hess = True
        har_x = race_mod._har_wrap(syms, best["coords"], H_x)
        fm_x, fr_x = s1._forces_metrics(g_x)
        dip_x, dv_x = qc.com_dipole_debye(mf_x, syms, best["coords"])
        best.update({
            "energy": e_x, "grad": g_x, "hess": H_x, "dm0": mf_x.make_rdm1(), "har": har_x,
            "maxF": fm_x, "rmsF": fr_x, "dip": dip_x, "dip_vec": dv_x, "hess_exact": True,
        })
        _log(
            f"[ExactH] DONE ({exact_hess_wall_s:.1f}s): E={e_x:.8f} maxF={fm_x:.5f} "
            f"n_imag={har_x['n_imag']} freqs[:5]={har_x['freqs_cm1'][:5]} dip={dip_x:.3f}D"
        )
    else:
        _log(
            f"[ExactH] SKIPPED cleanly (best step={best['step']}: maxF={best['maxF']:.5f}, "
            f"n_imag={best['har']['n_imag']}, elapsed={elapsed_now:.1f}s)"
        )

    ts_verified = bool(
        best["hess_exact"]
        and best["har"]["n_imag"] == 1
        and best["har"]["imag_freq_cm1"] is not None
        and float(best["har"]["imag_freq_cm1"]) < -50.0
        and float(best["maxF"]) < 0.03
    )

    th298 = qc.native_pyscf_thermo_summary(
        syms, best["coords"], best["energy"], best["hess"],
        basis=opt_basis, charge=charge, spin=spin, T_K=298.15, P_atm=1.0,
    )
    th353 = qc.native_pyscf_thermo_summary(
        syms, best["coords"], best["energy"], best["hess"],
        basis=opt_basis, charge=charge, spin=spin, T_K=353.15, P_atm=1.0,
    )

    e_svpd_609, _, _, _ = race_mod._dft_eval(
        syms, best["coords"], basis=opt_basis, charge=charge, spin=spin,
        grid_level=race_mod.OPT_GRID_LEVEL, eps=race_mod.EPS_353,
        do_grad=False, do_hess=False, dm0=best["dm0"],
    )
    _log(f"[TZVPD] running def2-TZVPD SP pair (eps=78.4 & 60.9, g=3) on best step {best['step']}...")
    sp_pair = race_mod._compute_tzvpd_sp_pair(syms, best["coords"], charge=charge, spin=spin)
    _log(
        f"[TZVPD] done ({sp_pair['wall_s']:.1f}s): E78={sp_pair['eps_78p4']['energy_ha']:.8f}, "
        f"E60.9={sp_pair['eps_60p9']['energy_ha']:.8f}, dip78={sp_pair['eps_78p4']['dipole_com_debye']:.3f}D"
    )

    _ckpt(history[-1]["step"], "converged" if ts_verified else stop_reason)

    valleys_doc = json.loads(VALLEYS_JSON.read_text(encoding="utf-8"))
    valleys = valleys_doc["valleys"]
    ga_pka = valleys_doc["glycolaldehyde_pka"]
    hyd_anchor = json.loads(KIN_S2_JSON.read_text(encoding="utf-8"))["ts8_hydration_anchor"]
    orig = json.loads(ORIG_RACE_JSON.read_text(encoding="utf-8"))

    r09_rec = {
        "id": "TS_R09_cannizzaro_anion",
        "equation": "CH2(OH)O- + CH2O -> HCOOH + CH3O-",
        "reaction_class": "parasitic_Cannizzaro_intermolecular_hydride_transfer",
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
        "grid_level_opt": race_mod.OPT_GRID_LEVEL,
        "lebedev_order": race_mod.LEBEDEV_ORDER,
        "ts_verified": ts_verified,
        "stop_reason": stop_reason,
        "hess_is_exact_verified": bool(best["hess_exact"]),
        "ran_final_exact_hess": bool(ran_final_exact_hess),
        "exact_hess_wall_s": exact_hess_wall_s,
        "best_step": int(best["step"]),
        "n_steps_bofill_attempted": len(history) - 1,
        "energy_svpd_eps78p4_ha": float(best["energy"]),
        "energy_svpd_eps60p9_ha": float(e_svpd_609),
        "max_force_eV_A": round(float(best["maxF"]), 5),
        "rms_force_eV_A": round(float(best["rmsF"]), 5),
        "n_imag": int(best["har"]["n_imag"]),
        "imag_freq_cm1": best["har"]["imag_freq_cm1"],
        "min_real_cm1": best["har"]["min_real_cm1"],
        "freqs_cm1": best["har"]["freqs_cm1"],
        "phi_O1C0O2H3_deg": _dihedral_deg(best["coords"], 1, 0, 2, 3),
        "key_distances_A": s1._pair_distances(best["coords"], KEY_PAIRS),
        "dipole_com_debye": round(float(best["dip"]), 4),
        "dipole_com_vec_debye": best["dip_vec"],
        "coords_ang": s1._coords_round(best["coords"]),
        "native_thermo_298K": th298,
        "native_thermo_353K": th353,
        "tzvpd_sp_pair": sp_pair,
        "history": history,
    }

    b_r09 = race_mod._ts_barrier_and_kinetics(
        r09_rec,
        reactants=[valleys["CH2_OH_O_minus"], valleys["CH2O"]],
        products=[valleys["HCOOH"], valleys["CH3O_minus"]],
        eckart_mode="asymmetric",
    )
    b_f2_orig = orig["barriers"]["TS_F2_aldol_enolate_CH2O"]
    race_updated = race_mod._alkaline_race_analysis(valleys, ga_pka, hyd_anchor, b_r09, b_f2_orig)

    payload = {
        "schema_version": "1.0",
        "cycle_id": "exp23_rung4_alkaline_race_and_irc_s1",
        "sprint": 1,
        "subtask": "TS_R09_cannizzaro_anion_damped_bofill_final",
        "expert_id": "prebiotic_tar_chemist",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": "src/rung4_exp23_s1_r09_final.py",
        "resumed_from_pkl": "results/rung4_self_copying_loop/checkpoints/_pkl_exp23/exp23_TS_R09_svpd_polished_state.pkl",
        "saved_final_pkl": "results/rung4_self_copying_loop/checkpoints/_pkl_exp23/exp23_TS_R09_final_state.pkl",
        "symmetry": False,
        "total_wall_s": round(time.time() - t0, 2),
        "progression": {
            "init_step0_maxF": 0.94607, "init_step0_n_imag": 3, "init_step0_dG_298K": 17.717,
            "polish_step9_maxF": 0.23439, "polish_step9_n_imag": 2, "polish_step9_dG_298K": 14.742,
            "final_best_step": int(best["step"]), "final_maxF": round(float(best["maxF"]), 5),
            "final_n_imag": int(best["har"]["n_imag"]), "final_nu_star_cm1": best["har"]["imag_freq_cm1"],
            "final_hess_exact": bool(best["hess_exact"]), "final_ts_verified": ts_verified,
            "final_dG_298K": b_r09["dG_dag_1M_298K_tzvpd_eps78p4_kcal_mol"],
            "final_dG_353K_eps60p9": b_r09["dG_dag_1M_353K_tzvpd_eps60p9_kcal_mol"],
        },
        "ts_R09_final": r09_rec,
        "barriers_R09_final": b_r09,
        "alkaline_race_vs_orig_TS_F2_prelim": race_updated,
    }
    _save_json(OUT_JSON, payload)
    _log(f"=== TS_R09 Final Continuation COMPLETE in {time.time() - t0:.1f}s (ts_verified={ts_verified}) ===")


if __name__ == "__main__":
    main()
