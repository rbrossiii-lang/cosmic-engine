#!/usr/bin/env python3
"""
Rung 4 (exp22) Sprint #1 — Targeted TS_F1_enol_w1 H7-rotamer polish & seed cleanup.

Diagnostic on exp22_TS_F1_enol_w1_state.pkl (step 12, exact DF-B3LYP/def2-SVP Hess):
  - Mode 0 (-1227.18 cm^-1, proton-relay coordinate): F_mw = -1e-5, NR disp = 0.0001 A (converged!)
  - Mode 1 (+31.24 cm^-1, spectator C2-O2-H7 OH torsion): phi(C1-C2-O2-H7) = -54.3 deg,
    dot(-grad_H7, +rot_tangent) = +0.754 -> driving H7 toward cis-syn O1/Ow H-bond.

This script:
  1. Scans H7 rigidly around C2(3)->O2(4) at DF-B3LYP/def2-SVP(IEF-PCM, eps=78.4, g=2, leb=17).
  2. Computes an exact HF/3-21G(IEF-PCM) Hessian at the minimum-energy H7 rotamer (for O2-H7 curvature).
  3. Runs damped Baker P-RFO at DF-B3LYP/def2-SVP(IEF-PCM) + final exact analytical Hessian.
  4. In `--mode finalize`, computes def2-TZVP SPs (eps=78.4 & 60.9) and updates exp22_s1_ts_f1_r08taut.json.
  5. In `--mode polish_seed --seed <id>`, resumes an HF/3-21G(IEF-PCM) seed to N_imag=1.

Imports strictly from src/quantum_core.py (and sibling exp22 script). Zero absolute paths.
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

RESULTS_DIR = s1.RESULTS_DIR
CKPT_DIR = s1.CKPT_DIR
PKL_DIR = s1.PKL_DIR
OUTPUT_JSON = s1.OUTPUT_JSON
SEEDS_JSON = s1.SEEDS_JSON
F1_STATE_PKL = PKL_DIR / "exp22_TS_F1_enol_w1_state.pkl"
F1_POLISHED_PKL = PKL_DIR / "exp22_TS_F1_enol_w1_polished.pkl"
POLISH_LOG = CKPT_DIR / "exp22_f1_polish.log"


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(POLISH_LOG, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass
    try:
        sys.stdout.write(line)
        sys.stdout.flush()
    except (BrokenPipeError, OSError):
        pass


def _rotate_atom_around_axis(coords: np.ndarray, p_pivot: int, p_axis_from: int, atom_idx: int, angle_deg: float) -> np.ndarray:
    """Rodrigues rotation of `atom_idx` around axis (p_pivot - p_axis_from) by angle_deg."""
    c = np.asarray(coords, dtype=float).copy()
    axis = c[p_pivot] - c[p_axis_from]
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    v = c[atom_idx] - c[p_pivot]
    th = math.radians(float(angle_deg))
    ct, st = math.cos(th), math.sin(th)
    v_rot = v * ct + np.cross(axis, v) * st + axis * np.dot(axis, v) * (1.0 - ct)
    c[atom_idx] = c[p_pivot] + v_rot
    return c


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / max(float(np.linalg.norm(b1)), 1e-12)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))))


def run_f1_polish() -> None:
    t0 = time.time()
    st = pickle.loads(F1_STATE_PKL.read_bytes())
    syms = st["result"]["symbols"]
    base_coords = s1._shift_com(syms, np.asarray(st["coords_np"], dtype=float))
    base_e = float(st["result"]["energy_ha"])
    base_phi = _dihedral_deg(base_coords[0], base_coords[3], base_coords[4], base_coords[7])
    _log(f"[F1-POLISH] Loaded step-12 exact state E={base_e:.7f} phi(C1-C2-O2-H7)={base_phi:.1f} deg")

    # 1. Rigid 1D torsion scan of H7 around C2(3)->O2(4) at DF-B3LYP/def2-SVP(IEF-PCM, g=2, leb=17)
    deltas = [0, 45, 90, 135, 180, -135, -90, -45]
    scan_results: List[Dict[str, Any]] = []
    dm0 = None
    best_delta = 0
    best_e = base_e
    best_c = base_coords.copy()

    for d_deg in deltas:
        cand = s1._shift_com(syms, _rotate_atom_around_axis(base_coords, 4, 3, 7, float(d_deg)))
        phi = _dihedral_deg(cand[0], cand[3], cand[4], cand[7])
        min_non_o4 = min(float(np.linalg.norm(cand[7] - cand[j])) for j in range(len(syms)) if j not in (4, 7))
        if min_non_o4 < 1.30:
            _log(f"  [scan d={d_deg:+4d} phi={phi:+6.1f}] SKIP clash min_d={min_non_o4:.2f} A")
            continue
        if d_deg == 0:
            e_val = base_e
            dt_s = 0.0
        else:
            ts = time.time()
            e_val, _, _, mf = s1._dft_eval(
                syms, cand, basis=s1.OPT_BASIS_NEUTRAL, charge=0, spin=0,
                grid_level=s1.OPT_GRID_LEVEL, eps=s1.EPS_298,
                do_grad=False, do_hess=False, dm0=dm0,
            )
            dm0 = mf.make_rdm1()
            dt_s = time.time() - ts
        dE_kcal = (e_val - base_e) * s1.HA_TO_KCAL_MOL
        scan_results.append({
            "delta_deg": int(d_deg),
            "phi_deg": round(phi, 2),
            "energy_ha": round(float(e_val), 8),
            "dE_kcal_mol": round(dE_kcal, 3),
            "min_d_H7_other_A": round(min_non_o4, 3),
            "wall_s": round(dt_s, 2),
        })
        _log(f"  [scan d={d_deg:+4d} phi={phi:+6.1f}] E={e_val:.7f} dE={dE_kcal:+.3f} kcal/mol min_d={min_non_o4:.2f}A dt={dt_s:.1f}s")
        if e_val < best_e:
            best_e = e_val
            best_delta = d_deg
            best_c = cand.copy()

    # Refine ±20 deg around best_delta
    if best_delta != 0:
        for off in (-20, +20):
            d_deg = best_delta + off
            cand = s1._shift_com(syms, _rotate_atom_around_axis(base_coords, 4, 3, 7, float(d_deg)))
            phi = _dihedral_deg(cand[0], cand[3], cand[4], cand[7])
            min_non_o4 = min(float(np.linalg.norm(cand[7] - cand[j])) for j in range(len(syms)) if j not in (4, 7))
            if min_non_o4 < 1.30:
                continue
            ts = time.time()
            e_val, _, _, mf = s1._dft_eval(
                syms, cand, basis=s1.OPT_BASIS_NEUTRAL, charge=0, spin=0,
                grid_level=s1.OPT_GRID_LEVEL, eps=s1.EPS_298,
                do_grad=False, do_hess=False, dm0=dm0,
            )
            dm0 = mf.make_rdm1()
            dE_kcal = (e_val - base_e) * s1.HA_TO_KCAL_MOL
            scan_results.append({
                "delta_deg": int(d_deg),
                "phi_deg": round(phi, 2),
                "energy_ha": round(float(e_val), 8),
                "dE_kcal_mol": round(dE_kcal, 3),
                "min_d_H7_other_A": round(min_non_o4, 3),
                "wall_s": round(time.time() - ts, 2),
            })
            _log(f"  [refine d={d_deg:+4d} phi={phi:+6.1f}] E={e_val:.7f} dE={dE_kcal:+.3f} kcal/mol")
            if e_val < best_e:
                best_e = e_val
                best_delta = d_deg
                best_c = cand.copy()

    best_phi = _dihedral_deg(best_c[0], best_c[3], best_c[4], best_c[7])
    _log(f"[F1-POLISH] Best rotamer: delta={best_delta:+d} deg phi={best_phi:.1f} deg dE={(best_e-base_e)*s1.HA_TO_KCAL_MOL:+.3f} kcal/mol")

    # 2. Fresh exact HF/3-21G(IEF-PCM) Hessian at best rotamer (captures new O2-H7 curvature fast!)
    thf = time.time()
    _, _, H_hf, _ = s1._hf_eval(syms, best_c, charge=0, spin=0, do_hess=True, solvent_model=s1.SOLVENT_MODEL, eps=s1.EPS_298)
    ha_hf = s1._harmonic_analysis(syms, best_c, H_hf)
    _log(
        f"[F1-POLISH] HF/3-21G(PCM) seed Hess ({time.time()-thf:.1f}s): "
        f"N_imag={ha_hf['n_imag']} freqs[:4]={[round(float(x),1) for x in ha_hf['freqs_cm1'][:4]]}"
    )

    # 3. Damped Baker P-RFO + final exact DF-B3LYP/def2-SVP(IEF-PCM) Hessian
    f1_pairs = [("C2-H2a", 3, 5), ("H2a-Ow", 5, 8), ("Ow-Hw1", 8, 9), ("Hw1-O1", 9, 1), ("C1-O1", 0, 1), ("C1-C2", 0, 3)]
    ts_f1 = s1._damped_prfo_converge_dft(
        "TS_F1_enol_w1",
        syms,
        best_c,
        charge=0,
        spin=0,
        key_pairs=f1_pairs,
        init_hess=H_hf,
        init_mode_mw=ha_hf["modes_mw"][:, 0],
        start_with_exact_hess=False,
        max_steps=16,
        init_trust_A=0.045,
        max_trust_A=0.060,
        min_trust_A=0.005,
        max_exact_hess=2,
        budget_s=140.0,
        ckpt_prefix="exp22_pol",
    )
    ts_f1["h7_torsion_scan"] = scan_results
    ts_f1["h7_rotamer_selected_phi_deg"] = round(_dihedral_deg(
        np.asarray(ts_f1["coords_ang"])[0], np.asarray(ts_f1["coords_ang"])[3],
        np.asarray(ts_f1["coords_ang"])[4], np.asarray(ts_f1["coords_ang"])[7]
    ), 2)
    ts_f1["h7_rotamer_dE_vs_step12_kcal_mol"] = round((ts_f1["energy_ha"] - base_e) * s1.HA_TO_KCAL_MOL, 3)
    ts_f1["equation"] = "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O"
    ts_f1["resumed_from"] = "checkpoints/s3_prfo_TS_F1_enol_w1_steps.json (step 12) + H7 C2-O2 torsion scan"
    ts_f1["spin_balance"] = qc.verify_reaction_spin_balance([0, 0], 0, [0, 0])

    # Load raw Hessian from exp22_pol pickle & save polished pkl
    pol_pkl = PKL_DIR / "exp22_pol_TS_F1_enol_w1_state.pkl"
    with open(pol_pkl, "rb") as fh:
        pdat = pickle.load(fh)
    pdat["result"] = ts_f1
    with open(F1_POLISHED_PKL, "wb") as fh:
        pickle.dump(pdat, fh)
    _log(
        f"[F1-POLISH] SAVED verified={ts_f1['ts_verified']} E={ts_f1['energy_ha']:.7f} "
        f"N_imag={ts_f1['n_imag']} nu*={ts_f1['imag_freq_cm1']} maxF={ts_f1['max_force_eV_A']} "
        f"phi={ts_f1['h7_rotamer_selected_phi_deg']} deg dE_vs_s12={ts_f1['h7_rotamer_dE_vs_step12_kcal_mol']:+.3f} "
        f"total={time.time()-t0:.1f}s"
    )


def run_finalize_f1() -> None:
    """Compute def2-TZVP SP (eps=78.4 & 60.9) on polished TS_F1 and update main output JSON."""
    pdat = pickle.loads(F1_POLISHED_PKL.read_bytes())
    ts_f1 = pdat["result"]
    syms = ts_f1["symbols"]
    coords = np.asarray(ts_f1["coords_ang"], dtype=float)
    _log("[F1-FINALIZE] Running def2-TZVP SP at eps=78.4 & eps=60.9 on polished TS_F1_enol_w1...")
    sp_f1 = s1._compute_tzvp_sp_pair(syms, coords, charge=0, spin=0)
    ts_f1["def2_tzvp_sp"] = sp_f1

    out = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
    out["transition_states"]["TS_F1_enol_w1_step12_unrotated_archive"] = {
        k: out["transition_states"]["TS_F1_enol_w1"][k]
        for k in ("energy_ha", "max_force_eV_A", "rms_force_eV_A", "n_imag", "imag_freq_cm1", "ts_verified", "def2_tzvp_sp")
        if k in out["transition_states"]["TS_F1_enol_w1"]
    }
    out["transition_states"]["TS_F1_enol_w1"] = ts_f1
    refs = out.get("reference_monomers", {})
    if "glycolaldehyde" in refs and "H2O" in refs:
        out["barriers_vs_separated"]["TS_F1_enol_w1"] = s1._barrier_summary(
            ts_f1, sp_f1, [refs["glycolaldehyde"], refs["H2O"]], water_partner_55M=True
        )
    s1._save_json(OUTPUT_JSON, out)
    _log(f"[F1-FINALIZE] Updated {OUTPUT_JSON.name} | barrier={out['barriers_vs_separated'].get('TS_F1_enol_w1',{}).get('dG_dag_eff_55p5M_H2O_298K_kcal_mol')} kcal/mol")


def run_polish_seed(seed_id: str) -> None:
    seeds_doc = json.loads(SEEDS_JSON.read_text(encoding="utf-8"))
    sv = seeds_doc["seeds"][seed_id]
    spec = next(sp for sp in s1._sprint2_seed_specs() if sp["id"] == seed_id)
    _log(f"[SEED-POLISH] Resuming {seed_id} from saved coords (n_imag={sv.get('n_imag')}, maxF={sv.get('max_force_eV_A')})...")
    res = s1._hf_pcm_preopt_seed(
        seed_id, sv["symbols"], np.asarray(sv["coords_ang"], dtype=float),
        sv["charge"], sv["spin"], spec["key_pairs"], spec["mode_break"], spec["mode_form"],
        max_steps=32, budget_s=240.0,
    )
    res["equation"] = sv.get("equation", spec["equation"])
    res["reaction_class"] = sv.get("reaction_class", spec["reaction_class"])
    res["sprint2_basis_note"] = sv.get("sprint2_basis_note", spec["sprint2_basis_note"])
    res["resumed_polish"] = True
    clean = {k: v for k, v in res.items() if not k.startswith("_raw")}
    seeds_doc["seeds"][seed_id] = clean
    s1._save_json(SEEDS_JSON, seeds_doc)
    if OUTPUT_JSON.exists():
        out = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        out.setdefault("sprint2_seeds_summary", {})[seed_id] = {
            "seed_n_imag_1_verified": clean.get("seed_n_imag_1_verified", False),
            "n_imag": clean.get("n_imag"),
            "imag_freq_cm1": clean.get("imag_freq_cm1"),
            "max_force_eV_A": clean.get("max_force_eV_A"),
            "energy_ha": clean.get("energy_ha"),
            "key_distances_A": clean.get("key_distances_A"),
            "wall_s": clean.get("wall_s"),
        }
        s1._save_json(OUTPUT_JSON, out)
    _log(f"[SEED-POLISH] {seed_id} DONE n_imag={clean['n_imag']} nu*={clean['imag_freq_cm1']} maxF={clean['max_force_eV_A']}")


def run_f1_step_a() -> None:
    """Exact DF-B3LYP/def2-SVP Hessian at exp22_pol latest coords + <=12 P-RFO steps (no 2nd Hess)."""
    t0 = time.time()
    prog = json.loads((CKPT_DIR / "exp22_pol_TS_F1_enol_w1_progress.json").read_text(encoding="utf-8"))
    syms = ["C", "O", "H", "C", "O", "H", "H", "H", "O", "H", "H"]
    f1_pairs = [("C2-H2a", 3, 5), ("H2a-Ow", 5, 8), ("Ow-Hw1", 8, 9), ("Hw1-O1", 9, 1), ("C1-O1", 0, 1), ("C1-C2", 0, 3)]
    cur = s1._shift_com(syms, np.asarray(prog["latest_coords_ang"], dtype=float))
    _log(f"[F1-STEP-A] Starting from exp22_pol latest (E={prog['latest_energy_ha']}, maxF={prog['latest_max_force_eV_A']})...")
    th = time.time()
    e_ha, grad, H_2d, mf = s1._dft_eval(
        syms, cur, basis=s1.OPT_BASIS_NEUTRAL, charge=0, spin=0,
        grid_level=s1.OPT_GRID_LEVEL, eps=s1.EPS_298, do_grad=True, do_hess=True,
    )
    dm0 = mf.make_rdm1()
    ha0 = s1._harmonic_analysis(syms, cur, H_2d)
    prev_mode = ha0["modes_mw"][:, 0]
    max_f, rms_f = s1._forces_metrics(grad)
    _log(
        f"[F1-STEP-A] Exact Hess ({time.time()-th:.1f}s) E={e_ha:.7f} maxF={max_f:.4f} rmsF={rms_f:.4f} "
        f"N_imag={ha0['n_imag']} freqs[:4]={[round(float(x),1) for x in ha0['freqs_cm1'][:4]]} "
        f"d={s1._pair_distances(cur, f1_pairs)}"
    )
    best_state = (cur.copy(), float(e_ha), grad.copy(), H_2d.copy(), True, prev_mode.copy(), dm0)
    best_f = max_f
    trust_A = 0.055
    history: List[Dict[str, Any]] = [{
        "step": 0, "energy_ha": round(float(e_ha), 9), "max_force_eV_A": round(max_f, 5),
        "rms_force_eV_A": round(rms_f, 5), "n_imag": int(ha0["n_imag"]),
        "nu_star_cm1": round(float(ha0["freqs_cm1"][0]), 2), "exact_hess": True,
        "key_distances_A": s1._pair_distances(cur, f1_pairs),
    }]
    step_a_pkl = PKL_DIR / "exp22_f1_step_a.pkl"
    for step in range(1, 13):
        if max_f <= 0.012 and rms_f <= 0.006:
            _log(f"[F1-STEP-A] Reached tight forces at step {step-1}: maxF={max_f:.4f} rmsF={rms_f:.4f}")
            break
        if time.time() - t0 > 460.0:
            _log(f"[F1-STEP-A] Soft cap 460s at step {step-1}")
            break
        dx_ang, chosen_mode, _, ov, n_neg = s1._prfo_step(
            syms, cur, grad, H_2d, prev_mode_mw=prev_mode, max_step_A=trust_A, min_mode_overlap=0.40
        )
        disp = float(np.max(np.linalg.norm(dx_ang, axis=1)))
        if disp < 1e-5:
            break
        cand = s1._shift_com(syms, cur + dx_ang)
        ts = time.time()
        e_new, g_new, _, mf_new = s1._dft_eval(
            syms, cand, basis=s1.OPT_BASIS_NEUTRAL, charge=0, spin=0,
            grid_level=s1.OPT_GRID_LEVEL, eps=s1.EPS_298, do_grad=True, do_hess=False, dm0=dm0,
        )
        nf, nr = s1._forces_metrics(g_new)
        if (abs(e_new - e_ha) > 0.01 or nf > max(max_f * 1.6, 0.08)) and trust_A > 0.008:
            _log(f"  [F1-A#{step}] REJECT dE={e_new-e_ha:+.6f} maxF={nf:.4f} (vs {max_f:.4f}) tr {trust_A:.4f}->{trust_A*0.5:.4f}")
            trust_A = max(0.006, trust_A * 0.5)
            continue
        dx_bohr = (cand - cur).reshape(-1) * qc.ANG_TO_BOHR
        dg = (g_new - grad).reshape(-1)
        cur, e_ha, grad, mf = cand, e_new, g_new, mf_new
        dm0 = mf.make_rdm1()
        prev_mode = chosen_mode
        H_2d = s1._bofill_update(H_2d, dx_bohr, dg)
        trust_A = min(0.070, trust_A * 1.15) if nf < max_f else max(0.006, trust_A * 0.72)
        max_f, rms_f = nf, nr
        history.append({
            "step": step, "energy_ha": round(float(e_ha), 9), "max_force_eV_A": round(nf, 5),
            "rms_force_eV_A": round(nr, 5), "disp_A": round(disp, 5), "ov": round(ov, 4),
            "neg": int(n_neg), "trust_A": round(trust_A, 4),
            "key_distances_A": s1._pair_distances(cur, f1_pairs), "wall_s": round(time.time() - ts, 2),
        })
        _log(
            f"  [F1-A#{step}] E={e_ha:.7f} maxF={nf:.4f} rmsF={nr:.4f} disp={disp:.4f} "
            f"ov={ov:.3f} neg={n_neg} tr={trust_A:.4f} d={history[-1]['key_distances_A']} dt={history[-1]['wall_s']:.1f}s"
        )
        if nf < best_f:
            best_f = nf
            best_state = (cur.copy(), float(e_ha), grad.copy(), H_2d.copy(), False, prev_mode.copy(), dm0)
    cur_b, e_b, g_b, H_b, ex_b, pm_b, dm_b = best_state
    with open(step_a_pkl, "wb") as fh:
        pickle.dump({
            "symbols": syms, "coords_np": cur_b, "energy_ha": e_b, "grad_ha_bohr": g_b,
            "hessian_ha_bohr2": H_b, "hess_is_exact": ex_b, "prev_mode_mw": pm_b,
            "max_force_eV_A": best_f, "history": history, "key_pairs": f1_pairs,
        }, fh)
    _log(f"[F1-STEP-A] SAVED best E={e_b:.7f} maxF={best_f:.4f} exact={ex_b} total={time.time()-t0:.1f}s")


def run_f1_step_b() -> None:
    """Final exact DF-B3LYP/def2-SVP Hessian + def2-TZVP SPs (eps=78.4 & 60.9) on f1_step_a best state."""
    t0 = time.time()
    d = pickle.loads((PKL_DIR / "exp22_f1_step_a.pkl").read_bytes())
    syms = d["symbols"]
    cur = s1._shift_com(syms, np.asarray(d["coords_np"], dtype=float))
    f1_pairs = d["key_pairs"]
    _log(f"[F1-STEP-B] Running FINAL EXACT DF-B3LYP/def2-SVP Hessian on E={d['energy_ha']:.7f}, est maxF={d['max_force_eV_A']:.4f}...")
    th = time.time()
    e_ha, grad, H_2d, mf = s1._dft_eval(
        syms, cur, basis=s1.OPT_BASIS_NEUTRAL, charge=0, spin=0,
        grid_level=s1.OPT_GRID_LEVEL, eps=s1.EPS_298, do_grad=True, do_hess=True,
    )
    dt_h = time.time() - th
    ha = s1._harmonic_analysis(syms, cur, H_2d)
    max_f, rms_f = s1._forces_metrics(grad)
    dip_mag, dip_vec = qc.com_dipole_debye(mf, syms, cur)
    imag_freq = float(ha["freqs_cm1"][0])
    ts_verified = bool(max_f < s1.FMAX_RUBRIC_EV_A and ha["n_imag"] == 1 and imag_freq <= s1.IMAG_CEILING_CM1)
    _log(
        f"[F1-STEP-B] Exact Hess DONE ({dt_h:.1f}s): ts_verified={ts_verified} E={e_ha:.7f} "
        f"N_imag={ha['n_imag']} nu*={imag_freq:.2f} maxF={max_f:.4f} rmsF={rms_f:.4f} "
        f"freqs[:4]={[round(float(x),1) for x in ha['freqs_cm1'][:4]]}"
    )

    sp_f1 = s1._compute_tzvp_sp_pair(syms, cur, charge=0, spin=0)
    imag_mw = ha["modes_mw"][:, 0].reshape(len(syms), 3)
    h_contrib = {str(i): round(float(np.sum(imag_mw[i] ** 2)), 4) for i, s in enumerate(syms) if s == "H"}
    native_298 = qc.native_pyscf_thermo_summary(syms, cur, e_ha, H_2d, basis=s1.OPT_BASIS_NEUTRAL, T_K=298.15)
    native_353 = qc.native_pyscf_thermo_summary(syms, cur, e_ha, H_2d, basis=s1.OPT_BASIS_NEUTRAL, T_K=353.15)
    phi_final = round(_dihedral_deg(cur[0], cur[3], cur[4], cur[7]), 2)
    step12_e = float(pickle.loads(F1_STATE_PKL.read_bytes())["result"]["energy_ha"])

    ts_f1 = {
        "id": "TS_F1_enol_w1",
        "equation": "HOCH2-CHO + H2O -> Z-HOCH=CHOH + H2O",
        "resumed_from": "checkpoints/s3_prfo_TS_F1_enol_w1_steps.json (step 12) + H7 torsion scan (+25 deg) + exact DFT Hess + damped P-RFO",
        "symbols": list(syms), "charge": 0, "spin": 0,
        "formula": s1._formula_counts(syms), "n_atoms": len(syms),
        "xc": s1.XC, "opt_basis": s1.OPT_BASIS_NEUTRAL, "auxbasis": s1.DF_AUXBASIS,
        "solvent_model": s1.SOLVENT_MODEL, "eps": s1.EPS_298,
        "grid_level": s1.OPT_GRID_LEVEL, "lebedev_order": s1.LEBEDEV_ORDER, "symmetry": False,
        "ts_verified": ts_verified,
        "converged_tight_0p015": bool(ts_verified and max_f <= s1.FMAX_TIGHT_EV_A and rms_f <= s1.RMS_TIGHT_EV_A),
        "converged_rubric_0p030": ts_verified,
        "exact_hess_final": True,
        "energy_ha": float(e_ha),
        "max_force_eV_A": round(max_f, 5), "rms_force_eV_A": round(rms_f, 5),
        "n_imag": int(ha["n_imag"]), "n_imag_strict_1cm1": int(ha["n_imag_strict_1cm1"]),
        "imag_freq_cm1": round(imag_freq, 2),
        "min_real_freq_cm1": round(float(next((f for f in ha["freqs_cm1"] if f > 0.0), 0.0)), 2),
        "freqs_cm1": [round(float(f), 2) for f in ha["freqs_cm1"]],
        "is_linear": bool(ha["is_linear"]), "inertia_amu_ang2": ha["inertia_amu_ang2"],
        "dipole_com_debye": round(dip_mag, 4), "dipole_com_vec_debye": dip_vec,
        "key_distances_A": s1._pair_distances(cur, f1_pairs),
        "h7_rotamer_selected_phi_deg": phi_final,
        "h7_rotamer_dE_vs_step12_kcal_mol": round((e_ha - step12_e) * s1.HA_TO_KCAL_MOL, 3),
        "h_imag_participation": h_contrib,
        "coords_ang": s1._coords_round(cur),
        "imag_mode_cart": [[round(float(x), 6) for x in row] for row in ha["modes_cart"][:, 0].reshape(len(syms), 3)],
        "imag_mode_mw_flat": [round(float(x), 6) for x in ha["modes_mw"][:, 0]],
        "native_thermo_298K": native_298, "native_thermo_353K": native_353,
        "def2_tzvp_sp": sp_f1,
        "spin_balance": qc.verify_reaction_spin_balance([0, 0], 0, [0, 0]),
        "opt_history_step_a": d["history"],
        "hess_wall_s": round(dt_h, 2), "wall_s": round(time.time() - t0, 2),
    }
    with open(F1_POLISHED_PKL, "wb") as fh:
        pickle.dump({"result": ts_f1, "coords_np": cur, "hessian_ha_bohr2": H_2d, "imag_mode_cart_np": ha["modes_cart"][:, 0], "imag_mode_mw_np": ha["modes_mw"][:, 0]}, fh)

    out = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
    if "TS_F1_enol_w1" in out.get("transition_states", {}) and "TS_F1_enol_w1_step12_unrotated_archive" not in out["transition_states"]:
        out["transition_states"]["TS_F1_enol_w1_step12_unrotated_archive"] = {
            k: out["transition_states"]["TS_F1_enol_w1"][k]
            for k in ("energy_ha", "max_force_eV_A", "rms_force_eV_A", "n_imag", "imag_freq_cm1", "ts_verified", "def2_tzvp_sp")
            if k in out["transition_states"]["TS_F1_enol_w1"]
        }
    out["transition_states"]["TS_F1_enol_w1"] = ts_f1
    refs = out.get("reference_monomers", {})
    if "glycolaldehyde" in refs and "H2O" in refs:
        out["barriers_vs_separated"]["TS_F1_enol_w1"] = s1._barrier_summary(
            ts_f1, sp_f1, [refs["glycolaldehyde"], refs["H2O"]], water_partner_55M=True
        )
    s1._save_json(OUTPUT_JSON, out)
    _log(
        f"[F1-STEP-B] SAVED {OUTPUT_JSON.name} | ts_verified={ts_verified} E_tzvp78={sp_f1['eps_78p4']['energy_ha']:.7f} "
        f"dG_eff_298={out['barriers_vs_separated'].get('TS_F1_enol_w1',{}).get('dG_dag_eff_55p5M_H2O_298K_kcal_mol')} kcal/mol"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["polish_f1", "finalize_f1", "polish_seed", "f1_step_a", "f1_step_b"])
    p.add_argument("--seed", default=None)
    args = p.parse_args()
    if args.mode == "polish_f1":
        run_f1_polish()
    elif args.mode == "finalize_f1":
        run_finalize_f1()
    elif args.mode == "polish_seed":
        assert args.seed is not None
        run_polish_seed(args.seed)
    elif args.mode == "f1_step_a":
        run_f1_step_a()
    elif args.mode == "f1_step_b":
        run_f1_step_b()


if __name__ == "__main__":
    main()
