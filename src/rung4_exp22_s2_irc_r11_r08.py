#!/usr/bin/env python3
"""
Rung 4 exp22 Sprint #2 — [SME-2] water_kinetics_physicist
Resume & complete full bidirectional GS2 IRC + endpoint relaxations (N_imag = 0)
+ def2-TZVP SP upgrades (eps=78.4 & 60.9) + closure error + Eyring/Wigner/Eckart
kinetics for:
  1) TS_R11_strecker_uncat: CH2O + HCN -> HOCH2CN (7 atoms, q=0, spin=0)
  2) TS_R08_w1:             HCN + 2 H2O -> HN=CHOH + H2O (9 atoms, q=0, spin=0)

Safdi S1 fixes incorporated:
  - Set `imag_freq_cm1` to None (JSON null) whenever n_imag == 0 (monomers & complexes).
  - Correct declared_assumptions prose to exact RT*ln(RT/P) (+1.8943 kcal/mol at 298.15 K,
    +2.3626 kcal/mol at 353.15 K) rather than RT*ln(24.46) (+2.2436 kcal/mol at 353.15 K).
  - Explicitly disclose PySCF DFT integration grid parity (original_becke, nwchem_prune,
    treutler_ahlrichs; grid=2 opt/Hess/IRC, grid=3 SP/BSSE; IEF-PCM lebedev_order=17).
  - Do NOT overwrite any exp22_s1_* or sprint3_* files.
  - Reuse relaxed N_imag=0 HOCH2CN endpoint directly as monomer if single connected
    component matches HOCH2CN bonds identically (avoids redundant Hessian).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import math
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyscf import dft, gto, lib

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.rung3_hill_referee as hr  # noqa: E402
import src.rung4_hcn_and_tar_races as r4  # noqa: E402
import src.rung4_exp22_irc_r11_r08 as s1  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
EXP22_CKPT_DIR = RESULTS_DIR / "checkpoints" / "exp22_irc"
S1_OUTPUT_JSON = RESULTS_DIR / "exp22_s1_irc_r11_r08.json"
OUTPUT_JSON = RESULTS_DIR / "exp22_s2_irc_r11_r08.json"
LOG_PATH = EXP22_CKPT_DIR / "exp22_s2_irc.log"

IRC_R11_JSON = RESULTS_DIR / "checkpoints" / "exp22_irc_r11.json"
IRC_R08_JSON = RESULTS_DIR / "checkpoints" / "exp22_irc_r08w1.json"
IRC_R11_PKL = EXP22_CKPT_DIR / "exp22_irc_r11.pkl"
IRC_R08_PKL = EXP22_CKPT_DIR / "exp22_irc_r08w1.pkl"


def _log_s2(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    EXP22_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as lf:
            lf.write(line)
    except OSError:
        pass
    sys.stdout.write(line)
    sys.stdout.flush()


# Route s1 logger into our s2 log + stdout
s1._log = _log_s2


def _detect_pyscf_grid_info() -> Dict[str, str]:
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-SVP", symmetry=False, verbose=0)
    mf = dft.RKS(mol)
    return {
        "becke_scheme": getattr(mf.grids.becke_scheme, "__name__", str(mf.grids.becke_scheme)),
        "prune": getattr(mf.grids.prune, "__name__", str(mf.grids.prune)),
        "radi_method": getattr(mf.grids.radi_method, "__name__", str(mf.grids.radi_method)),
    }


def _serialize_stationary_clean(res: Dict[str, Any]) -> Dict[str, Any]:
    out = r4._serialize_stationary(res)
    if int(res["n_imag"]) == 0:
        out["imag_freq_cm1"] = None
    else:
        out["imag_freq_cm1"] = round(float(res["freqs_cm1"][0]), 2)
    return out


def _serialize_monomer_clean(m: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": m["name"],
        "sigma": m["sigma"],
        "seed_source": m["seed_source"],
        "stationary": _serialize_stationary_clean(m["opt"]),
        "sp_eps78p4": m["sp"],
        "sp_eps60p9": m["sp_eps60p9"],
        "native_thermo_crosscheck": m["native_thermo_crosscheck"],
    }


def _count_connected_components(symbols: Sequence[str], coords_ang: np.ndarray) -> List[List[int]]:
    from ase.data import atomic_numbers, covalent_radii

    c = np.asarray(coords_ang, dtype=float)
    n = len(symbols)
    rad = [float(covalent_radii[atomic_numbers[s]]) for s in symbols]
    adj = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(c[i] - c[j])) <= 1.30 * (rad[i] + rad[j]):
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
        comps.append(sorted(comp))
    return comps


def _component_formulas(symbols: Sequence[str], comps: List[List[int]]) -> List[str]:
    out = []
    for comp in comps:
        cnt = Counter(symbols[i] for i in comp)
        parts = []
        for el in ("C", "H", "N", "O"):
            if cnt.get(el, 0) > 0:
                parts.append(f"{el}{cnt[el] if cnt[el] > 1 else ''}")
        for el in sorted(cnt.keys()):
            if el not in ("C", "H", "N", "O"):
                parts.append(f"{el}{cnt[el] if cnt[el] > 1 else ''}")
        out.append("".join(parts))
    return sorted(out)


def _std_state_check() -> Dict[str, Any]:
    out = {}
    for T in (298.15, 353.15):
        v_m = (hr.R_L_ATM_MOL_K * T) / 1.0
        rt_ln_rtp = hr.R_KCAL_MOL_K * T * math.log(v_m)
        rt_ln_2446 = hr.R_KCAL_MOL_K * T * math.log(24.46)
        out[f"{T:.2f}K"] = {
            "molar_volume_1atm_L_mol": round(v_m, 5),
            "RT_ln_RT_over_P_kcal_mol": round(rt_ln_rtp, 5),
            "RT_ln_24p46_incorrect_at_non298_kcal_mol": round(rt_ln_2446, 5),
            "diff_kcal_mol": round(rt_ln_rtp - rt_ln_2446, 5),
        }
    return out


def _verify_rrho_std_state_matches_code() -> Dict[str, Any]:
    """Assert compute_rrho_thermo matches exact RT*ln(RT/P) at both 298.15 K and 353.15 K."""
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    checks = {}
    for T in (298.15, 353.15):
        th = hr.compute_rrho_thermo(
            -1.0, ["H", "H"], coords, [4400.0], [0.0, 0.28, 0.28], True, T_K=T, P_atm=1.0, rot_sym=2, spin=0
        )
        expected = hr.R_KCAL_MOL_K * T * math.log((hr.R_L_ATM_MOL_K * T) / 1.0)
        got = float(th["std_1atm_to_1M_kcal_mol"])
        checks[f"{T:.2f}K"] = {
            "code_std_1atm_to_1M_kcal_mol": round(got, 6),
            "exact_RT_ln_RT_over_P_kcal_mol": round(expected, 6),
            "abs_err_kcal_mol": float(f"{abs(got - expected):.3e}"),
            "matches_exact": abs(got - expected) < 1e-6,
        }
    return checks


def _build_monomer_from_endpoint(
    name: str, ep_clean: Dict[str, Any], sigma: int = 1
) -> Dict[str, Any]:
    """Exact reuse of an N_imag=0 single-component endpoint as monomer (no duplicate Hessian)."""
    safe = name.replace("=", "_").replace("(", "").replace(")", "").replace("-", "m")
    pkl_path = EXP22_CKPT_DIR / f"mon_{safe}_svp_tzvp.pkl"
    with s1.isolated_env():
        sp_78 = r4.compute_sp(
            ep_clean["symbols"], ep_clean["coords_ang"],
            sp_basis=s1.SP_BASIS, charge=ep_clean["charge"], spin=ep_clean["spin"], eps=s1.EPS_298,
        )
        sp_61 = r4.compute_sp(
            ep_clean["symbols"], ep_clean["coords_ang"],
            sp_basis=s1.SP_BASIS, charge=ep_clean["charge"], spin=ep_clean["spin"], eps=s1.EPS_353,
        )
        tx = r4.native_pyscf_thermo_crosscheck(ep_clean, T_K=298.15, P_atm=1.0, rot_sym=sigma)
    rec = {
        "name": name,
        "sigma": int(sigma),
        "seed_source": f"reused_exact_irc_endpoint_{ep_clean['label']}",
        "opt": ep_clean,
        "sp": sp_78,
        "sp_eps60p9": sp_61,
        "native_thermo_crosscheck": tx,
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(rec, f)
    _log_s2(
        f"[mon {name}] REUSED endpoint {ep_clean['label']} | E_svp={ep_clean['energy_ha']:.6f} "
        f"E_tzvp_78={sp_78['energy_ha']:.6f} E_tzvp_61={sp_61['energy_ha']:.6f} N_imag={ep_clean['n_imag']}"
    )
    return rec


def _load_cached_monomers(mon_cache: Dict[str, Dict[str, Any]]) -> None:
    for name in ("HCN", "H2O", "HN=CHOH", "CH2O", "HOCH2CN"):
        if name in mon_cache:
            continue
        safe = name.replace("=", "_").replace("(", "").replace(")", "").replace("-", "m")
        pkl_path = EXP22_CKPT_DIR / f"mon_{safe}_svp_tzvp.pkl"
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                mon_cache[name] = pickle.load(f)
            _log_s2(f"[mon {name}] loaded cached {pkl_path.name} (N_imag={mon_cache[name]['opt']['n_imag']})")


def _finalize_reaction_s2(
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
    reuse_hoch2cn_ep: bool = False,
) -> Dict[str, Any]:
    """Relax both GS2 IRC endpoints, verify N_imag=0 & connectivity, TZVP SP(78.4/60.9), Eckart/Wigner."""
    t0 = time.time()
    syms = list(ts_res["symbols"])
    charge = int(ts_res["charge"])
    spin = int(ts_res["spin"])
    kdist_fn = s1._key_dist_fn(rxn_id)

    both_branches_done = (
        irc_state["branches"]["plus"]["status"] == "done"
        and irc_state["branches"]["minus"]["status"] == "done"
    )
    both_handoff = (
        bool(irc_state["branches"]["plus"]["converged_valley_handoff"])
        and bool(irc_state["branches"]["minus"]["converged_valley_handoff"])
    )

    # Relax both IRC endpoints (checkpoint each immediately!)
    endpoints: Dict[str, Dict[str, Any]] = {}
    for br_name in ("plus", "minus"):
        br = irc_state["branches"][br_name]
        ep_pkl = EXP22_CKPT_DIR / f"{rxn_id}_ep_{br_name}.pkl"
        if ep_pkl.exists():
            with open(ep_pkl, "rb") as f:
                ep_clean = pickle.load(f)
            _log_s2(
                f"[{rxn_id} ep {br_name}] cached E={ep_clean['energy_ha']:.6f} "
                f"N_imag={ep_clean['n_imag']} maxF={ep_clean['max_force_eV_A']:.5f} "
                f"bonds={s1._bond_list(syms, ep_clean['coords_ang'])}"
            )
            endpoints[br_name] = ep_clean
            continue
        last_coords = np.asarray(br["steps"][-1]["coords_ang"], dtype=float)
        _log_s2(
            f"[{rxn_id} ep {br_name}] relaxing IRC endpoint from step {len(br['steps']) - 1} "
            f"(E_rel={br['steps'][-1]['rel_TS_kcal_mol']:+.2f}, maxF={br['steps'][-1]['max_force_eV_A']:.4f})..."
        )
        ep = s1.relax_minimum_dm0(
            syms, last_coords, charge=charge, spin=spin,
            fmax_eV_A=0.008, max_steps=90, maxstep_A=0.14,
            dm0=br.get("dm0"), label=f"exp22_{rxn_id}_ep_{br_name}",
        )
        ep_clean = {k: v for k, v in ep.items() if k != "_dm0"}
        with open(ep_pkl, "wb") as f:
            pickle.dump(ep_clean, f)
        _log_s2(
            f"[{rxn_id} ep {br_name}] DONE E={ep_clean['energy_ha']:.6f} N_imag={ep_clean['n_imag']} "
            f"nu0={ep_clean['freqs_cm1'][0]:.2f} maxF={ep_clean['max_force_eV_A']:.5f} "
            f"bonds={s1._bond_list(syms, ep_clean['coords_ang'])} ({ep_clean['wall_s']:.1f}s)"
        )
        endpoints[br_name] = ep_clean

    # Ensure matched monomers exist
    for m in reactant_monomers:
        if m not in mon_cache:
            mon_cache[m] = s1.get_or_opt_monomer(m, s3_seed_coords=s3_mon_seeds.get(m))

    ba = Counter(hr.covalent_bond_signature(syms, endpoints["plus"]["coords_ang"]))
    bb = Counter(hr.covalent_bond_signature(syms, endpoints["minus"]["coords_ang"]))

    for m in product_monomers:
        if m not in mon_cache:
            if reuse_hoch2cn_ep and m == "HOCH2CN":
                ref_sig = Counter(hr.covalent_bond_signature(
                    r4.MONOMER_DEFS["HOCH2CN"]["symbols"],
                    np.asarray(r4.MONOMER_DEFS["HOCH2CN"]["coords"], dtype=float),
                ))
                reused = False
                for side, bcnt in (("minus", bb), ("plus", ba)):
                    ep_c = endpoints[side]
                    comps = _count_connected_components(syms, ep_c["coords_ang"])
                    if (
                        len(comps) == 1
                        and s1._bond_dist_score(bcnt, ref_sig) == 0
                        and ep_c["n_imag"] == 0
                        and ep_c["max_force_eV_A"] <= 0.008
                    ):
                        mon_cache[m] = _build_monomer_from_endpoint(m, ep_c, sigma=1)
                        reused = True
                        break
                if not reused:
                    da = s1._bond_dist_score(ba, ref_sig)
                    db = s1._bond_dist_score(bb, ref_sig)
                    so = endpoints["plus"]["coords_ang"] if (da == 0 and da <= db) else (
                        endpoints["minus"]["coords_ang"] if db == 0 else None
                    )
                    mon_cache[m] = s1.get_or_opt_monomer(m, seed_override=so, s3_seed_coords=s3_mon_seeds.get(m))
            else:
                mon_cache[m] = s1.get_or_opt_monomer(m, s3_seed_coords=s3_mon_seeds.get(m))

    # Orientation assignment by covalent bond signature matching
    r_sig = Counter()
    for m in reactant_monomers:
        mo = mon_cache[m]["opt"]
        r_sig.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))
    p_sig = Counter()
    for m in product_monomers:
        mo = mon_cache[m]["opt"]
        p_sig.update(hr.covalent_bond_signature(mo["symbols"], mo["coords_ang"]))

    score_pm = s1._bond_dist_score(ba, r_sig) + s1._bond_dist_score(bb, p_sig)
    score_mp = s1._bond_dist_score(bb, r_sig) + s1._bond_dist_score(ba, p_sig)
    if score_mp < score_pm:
        r_side, p_side = "minus", "plus"
        bond_mismatch = score_mp
    else:
        r_side, p_side = "plus", "minus"
        bond_mismatch = score_pm

    r_res = endpoints[r_side]
    p_res = endpoints[p_side]
    r_bonds = s1._bond_list(syms, r_res["coords_ang"])
    p_bonds = s1._bond_list(syms, p_res["coords_ang"])
    r_comps = _count_connected_components(syms, r_res["coords_ang"])
    p_comps = _count_connected_components(syms, p_res["coords_ang"])
    r_formulas = _component_formulas(syms, r_comps)
    p_formulas = _component_formulas(syms, p_comps)

    both_minima = bool(r_res["n_imag"] == 0 and p_res["n_imag"] == 0)
    distinct = bool(
        r_bonds != p_bonds
        or hr.sorted_element_distance_rmsd(syms, r_res["coords_ang"], p_res["coords_ang"]) > 0.20
    )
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
    acb_irc = hr.verify_atom_charge_balance(
        r_res["symbols"], r_res["charge"], r_res["spin"], syms, charge, spin,
        p_res["symbols"], p_res["charge"], p_res["spin"],
    )
    acb_irc["spin_strict_check"] = r4.verify_reaction_spin_balance([r_res["spin"]], spin, [p_res["spin"]])

    # TZVP SP upgrades at BOTH eps=78.4 and eps=60.9 (reuse SP if endpoint == HOCH2CN monomer!)
    _log_s2(f"[{rxn_id}] computing DF-{s1.XC}/{s1.SP_BASIS} IEF-PCM SPs at eps=78.4 and eps=60.9...")
    with s1.isolated_env():
        sp_r_78 = r4.compute_sp(syms, r_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_298)
        sp_t_78 = r4.compute_sp(syms, ts_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_298)
        if reuse_hoch2cn_ep and "HOCH2CN" in mon_cache and mon_cache["HOCH2CN"]["seed_source"] == f"reused_exact_irc_endpoint_{p_res['label']}":
            sp_p_78 = mon_cache["HOCH2CN"]["sp"]
            sp_p_61 = mon_cache["HOCH2CN"]["sp_eps60p9"]
        else:
            sp_p_78 = r4.compute_sp(syms, p_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_298)
            sp_p_61 = r4.compute_sp(syms, p_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_353)
        sp_r_61 = r4.compute_sp(syms, r_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_353)
        sp_t_61 = r4.compute_sp(syms, ts_res["coords_ang"], sp_basis=s1.SP_BASIS, charge=charge, spin=spin, eps=s1.EPS_353)

        tx_r = r4.native_pyscf_thermo_crosscheck(r_res, T_K=298.15, P_atm=1.0, rot_sym=1)
        tx_t = r4.native_pyscf_thermo_crosscheck(ts_res, T_K=298.15, P_atm=1.0, rot_sym=1)
        tx_p = r4.native_pyscf_thermo_crosscheck(p_res, T_K=298.15, P_atm=1.0, rot_sym=1)

    sep_mons = [mon_cache[m] for m in reactant_monomers]
    prod_mons = [mon_cache[m] for m in product_monomers]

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

    kin_svp = s1._enrich_kinetics_with_conc_table(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(298.15, 353.15), reactant_sigma=1, ts_sigma=1, product_sigma=1),
        rxn_id, sep_mons, ts_res, r_res, p_res, e_ov_svp, n_solvent_partners, partner_conc_M, s1.EPS_298, report_0p1M_and_1M,
    )
    kin_tzvp_78 = s1._enrich_kinetics_with_conc_table(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(298.15, 353.15), reactant_sigma=1, ts_sigma=1, product_sigma=1, energy_override_ha=e_ov_78),
        rxn_id, sep_mons, ts_res, r_res, p_res, e_ov_78, n_solvent_partners, partner_conc_M, s1.EPS_298, report_0p1M_and_1M,
    )
    kin_tzvp_61_353 = s1._enrich_kinetics_with_conc_table(
        hr.compute_eyring_tunneling_kinetics(r_res, ts_res, p_res, T_list_K=(353.15,), reactant_sigma=1, ts_sigma=1, product_sigma=1, energy_override_ha=e_ov_61),
        rxn_id, sep_mons, ts_res, r_res, p_res, e_ov_61, n_solvent_partners, partner_conc_M, s1.EPS_353, report_0p1M_and_1M,
    )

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

    dE_ts_rc_78 = (sp_t_78["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_ts_rc_61 = (sp_t_61["energy_ha"] - sp_r_61["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_ts_sep_78 = (sp_t_78["energy_ha"] - sum(m["sp"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dE_ts_sep_61 = (sp_t_61["energy_ha"] - sum(m["sp_eps60p9"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dE_rxn_rc_78 = (sp_p_78["energy_ha"] - sp_r_78["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_rxn_rc_61 = (sp_p_61["energy_ha"] - sp_r_61["energy_ha"]) * hr.HA_TO_KCAL_MOL
    dE_sep_svp = (ts_res["energy_ha"] - sum(m["opt"]["energy_ha"] for m in sep_mons)) * hr.HA_TO_KCAL_MOL
    dE_rc_svp = (ts_res["energy_ha"] - r_res["energy_ha"]) * hr.HA_TO_KCAL_MOL

    dielectric_shift_summary = {
        "eps_ref": s1.EPS_298,
        "eps_353K_real": s1.EPS_353,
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

    bsse_res = s1.run_boys_bernardi_bsse_r08w1(syms, ts_res["coords_ang"], mon_cache) if run_bsse else None

    k298 = kin_tzvp_78["by_temperature"]["298.15K"]
    k353_78 = kin_tzvp_78["by_temperature"]["353.15K"]
    k353_61 = kin_tzvp_61_353["by_temperature"]["353.15K"]
    closure_298 = float(k298["thermodynamic_closure_err_kcal_mol"])
    closure_353 = float(k353_78["thermodynamic_closure_err_kcal_mol"])
    closure_353_61 = float(k353_61["thermodynamic_closure_err_kcal_mol"])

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
        and closure_353_61 <= 0.001
    )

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

    # Clean serialization (imag_freq_cm1 = None when n_imag == 0!)
    rc_ser = _serialize_stationary_clean(r_res)
    ts_ser = _serialize_stationary_clean({k: v for k, v in ts_res.items() if k != "_dm0"})
    pc_ser = _serialize_stationary_clean(p_res)
    rc_ser["key_distances_A"] = kdist_fn(syms, r_res["coords_ang"])
    rc_ser["connected_components_formulas"] = r_formulas
    rc_ser["dipole_com_debye_tzvp_78p4"] = sp_r_78["dipole_com_debye"]
    ts_ser["key_distances_A"] = kdist_fn(syms, ts_res["coords_ang"])
    ts_ser["h_imag_participation"] = {str(k): round(float(v), 4) for k, v in ts_res["h_imag_participation"].items()}
    ts_ser["imag_mode_cart"] = [round(float(v), 7) for v in ts_res["imag_mode_cart"]]
    ts_ser["dipole_com_vec_debye"] = ts_res["dipole_com_vec_debye"]
    ts_ser["dipole_com_debye_tzvp_78p4"] = sp_t_78["dipole_com_debye"]
    pc_ser["key_distances_A"] = kdist_fn(syms, p_res["coords_ang"])
    pc_ser["connected_components_formulas"] = p_formulas
    pc_ser["dipole_com_debye_tzvp_78p4"] = sp_p_78["dipole_com_debye"]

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
            "checkpoint_file": str((IRC_R11_JSON if "R11" in rxn_id else IRC_R08_JSON).relative_to(REPO_ROOT)),
            "resume_pkl": str((IRC_R11_PKL if "R11" in rxn_id else IRC_R08_PKL).relative_to(REPO_ROOT)),
            "both_branches_done": both_branches_done,
            "both_branches_valley_handoff": both_handoff,
            "plus_status": irc_state["branches"]["plus"]["status"],
            "plus_stop_reason": irc_state["branches"]["plus"]["stop_reason"],
            "plus_n_macro_steps": len(irc_state["branches"]["plus"]["steps"]) - 1,
            "plus_n_scf_evals": int(irc_state["branches"]["plus"]["n_scf_evals"]),
            "plus_end_rel_TS_kcal_mol": irc_state["branches"]["plus"]["steps"][-1]["rel_TS_kcal_mol"],
            "minus_status": irc_state["branches"]["minus"]["status"],
            "minus_stop_reason": irc_state["branches"]["minus"]["stop_reason"],
            "minus_n_macro_steps": len(irc_state["branches"]["minus"]["steps"]) - 1,
            "minus_n_scf_evals": int(irc_state["branches"]["minus"]["n_scf_evals"]),
            "minus_end_rel_TS_kcal_mol": irc_state["branches"]["minus"]["steps"][-1]["rel_TS_kcal_mol"],
            "reactant_side_branch": r_side,
            "product_side_branch": p_side,
            "both_endpoints_n_imag_0": both_minima,
            "endpoints_distinct": distinct,
            "bond_change_observed": bond_change,
            "bond_signature_mismatch_score": int(bond_mismatch),
            "reactant_bonds": r_bonds,
            "product_bonds": p_bonds,
            "reactant_component_formulas": r_formulas,
            "product_component_formulas": p_formulas,
        },
        "atom_charge_balance": acb,
        "atom_charge_balance_irc": acb_irc,
        "reactant": rc_ser,
        "ts": ts_ser,
        "product": pc_ser,
        "xyz_blocks": {
            "reactant": r4._build_xyz_block(syms, r_res["coords_ang"], f"{rxn_id} RC {s1.OPT_BASIS} E={r_res['energy_ha']:.6f}"),
            "ts": r4._build_xyz_block(syms, ts_res["coords_ang"], f"{rxn_id} TS {s1.OPT_BASIS} nu*={ts_res['imag_freq_cm1']:.2f}cm-1 E={ts_res['energy_ha']:.6f}"),
            "product": r4._build_xyz_block(syms, p_res["coords_ang"], f"{rxn_id} PC {s1.OPT_BASIS} E={p_res['energy_ha']:.6f}"),
        },
        "sp_single_points_eps78p4": {"reactant": sp_r_78, "ts": sp_t_78, "product": sp_p_78},
        "sp_single_points_eps60p9": {"reactant": sp_r_61, "ts": sp_t_61, "product": sp_p_61},
        "dielectric_and_basis_shifts": dielectric_shift_summary,
        "native_thermo_crosscheck": {"reactant": tx_r, "ts": tx_t, "product": tx_p},
        "thermodynamic_closure_err_298K_kcal_mol": closure_298,
        "thermodynamic_closure_err_353K_eps78p4_kcal_mol": closure_353,
        "thermodynamic_closure_err_353K_eps60p9_kcal_mol": closure_353_61,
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

    _log_s2(
        f"[{rxn_id}] FINALIZED | irc_verified={irc_verified} (done={both_branches_done}, min={both_minima}, "
        f"bond_chg={bond_change}, mismatch={bond_mismatch}, R={r_formulas}, P={p_formulas}) | "
        f"298K dG‡_cx={k298['dG_dag_fwd_rrho_kcal_mol']:.3f} dG‡_1M={k298['separated_multimolecular']['dG_dag_1M_rrho_kcal_mol']:.3f} "
        f"dG_rxn_cx={k298['dG_rxn_rrho_kcal_mol']:.3f} kw={k298['kappa_wigner']:.4f} ke={k298['kappa_eckart']:.4f} "
        f"closure={max(closure_298, closure_353, closure_353_61):.1e}"
    )
    return record


def _partial_irc_record(
    rxn_id: str,
    equation: str,
    ts_res: Dict[str, Any],
    irc_state: Dict[str, Any],
    blocker_note: str,
) -> Dict[str, Any]:
    bp = irc_state["branches"]["plus"]
    bm = irc_state["branches"]["minus"]
    ts_ser = _serialize_stationary_clean({k: v for k, v in ts_res.items() if k != "_dm0"})
    ts_ser["key_distances_A"] = s1._key_dist_fn(rxn_id)(ts_res["symbols"], ts_res["coords_ang"])
    ts_ser["h_imag_participation"] = {str(k): round(float(v), 4) for k, v in ts_res["h_imag_participation"].items()}
    return {
        "id": rxn_id,
        "equation": equation,
        "n_atoms": len(ts_res["symbols"]),
        "charge": int(ts_res["charge"]),
        "spin": int(ts_res["spin"]),
        "ts_verified": bool(ts_res["ts_verified"]),
        "ts_converged_tight_0p008": bool(ts_res["max_force_eV_A"] <= 0.008),
        "irc_verified": False,
        "irc_verified_blocker": blocker_note,
        "ts": ts_ser,
        "irc_diagnostics": {
            "method": "Gonzalez-Schlegel 2nd-order (GS2) mass-weighted IRC (Bofill + Eckart TR projection)",
            "checkpoint_file": str((IRC_R11_JSON if "R11" in rxn_id else IRC_R08_JSON).relative_to(REPO_ROOT)),
            "resume_pkl": str((IRC_R11_PKL if "R11" in rxn_id else IRC_R08_PKL).relative_to(REPO_ROOT)),
            "both_branches_done": bool(bp["status"] == "done" and bm["status"] == "done"),
            "plus_status": bp["status"],
            "plus_stop_reason": bp["stop_reason"],
            "plus_n_macro_steps": len(bp["steps"]) - 1,
            "plus_n_scf_evals": int(bp["n_scf_evals"]),
            "plus_last_rel_TS_kcal_mol": bp["steps"][-1]["rel_TS_kcal_mol"],
            "plus_last_bonds": bp["steps"][-1]["bonds"],
            "plus_last_key_distances_A": bp["steps"][-1]["key_distances_A"],
            "minus_status": bm["status"],
            "minus_stop_reason": bm["stop_reason"],
            "minus_n_macro_steps": len(bm["steps"]) - 1,
            "minus_n_scf_evals": int(bm["n_scf_evals"]),
            "minus_last_rel_TS_kcal_mol": bm["steps"][-1]["rel_TS_kcal_mol"],
            "minus_last_bonds": bm["steps"][-1]["bonds"],
            "minus_last_key_distances_A": bm["steps"][-1]["key_distances_A"],
        },
    }


def _save_s2_payload(
    results: Dict[str, Any],
    mon_cache: Dict[str, Dict[str, Any]],
    r08_bsse_standalone: Optional[Dict[str, Any]],
    r08_eps_standalone: Optional[Dict[str, Any]],
    grid_info: Dict[str, str],
    std_state_check: Dict[str, Any],
    rrho_code_check: Dict[str, Any],
    t_start: float,
) -> Dict[str, Any]:
    with open(s1.S3_R08_JSON, "r", encoding="utf-8") as f:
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

    mon_ser = {k: _serialize_monomer_clean(v) for k, v in mon_cache.items()}
    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "rung": 4,
        "sprint": 2,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "expert_id": "water_kinetics_physicist",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": {
            "opt_hess_irc": f"DF-{s1.XC}/{s1.OPT_BASIS} (auxbasis={s1.AUXBASIS}) + {s1.SOLVENT_MODEL}(eps={s1.EPS_298}, leb={s1.LEB_ORDER}, grid={s1.OPT_GRID}, conv_tol={s1.CONV_FINAL})",
            "irc_algorithm": "Mass-weighted Gonzalez-Schlegel 2nd-order (GS2) with Bofill Hessian updates + Eckart TR projection + BFGS endpoint relaxation (N_imag=0)",
            "sp_upgrade_298K_353K": f"DF-{s1.XC}/{s1.SP_BASIS} (auxbasis={s1.AUXBASIS}) + {s1.SOLVENT_MODEL}(eps={s1.EPS_298}, leb={s1.LEB_ORDER}, grid={s1.SP_GRID}, conv_tol={s1.CONV_FINAL})",
            "sp_dielectric_353K": f"DF-{s1.XC}/{s1.SP_BASIS} (auxbasis={s1.AUXBASIS}) + {s1.SOLVENT_MODEL}(eps={s1.EPS_353}, leb={s1.LEB_ORDER}, grid={s1.SP_GRID}, conv_tol={s1.CONV_FINAL})",
            "bsse_method": f"Gas-phase Boys-Bernardi 3-body counterpoise DF-{s1.XC}/{{def2-SVP, def2-TZVP}} (auxbasis={s1.AUXBASIS}, grid=3, symmetry=False)",
            "dft_grid_scheme": grid_info,
            "symmetry": False,
            "frozen_atoms": False,
            "pyscf_threads": 1,
            "zero_fitted_rate_constants": True,
        },
        "safdi_s1_audit_fixes": {
            "standard_state_RT_ln_RT_over_P_verification": std_state_check,
            "compute_rrho_thermo_code_verification": rrho_code_check,
            "standard_state_fix_summary": (
                "Sprint #1 declared_assumptions prose mistakenly quoted RT*ln(24.46)=+2.243 kcal/mol at 353.15 K; "
                "verified compute_rrho_thermo always computed exact RT*ln(RT/P) = +1.89433 kcal/mol (298.15 K, V_m=24.4654 L/mol) "
                "and +2.36259 kcal/mol (353.15 K, V_m=28.9786 L/mol). Prose corrected here."
            ),
            "monomer_imag_freq_cm1_fix": "Set imag_freq_cm1 = null (JSON None) for all N_imag == 0 stationary points (monomers & relaxed IRC endpoints), overriding r4._serialize_stationary.",
            "grid_parity_disclosure": f"PySCF default integration grid is becke_scheme={grid_info['becke_scheme']} (NOT stratmann), prune={grid_info['prune']}, radi_method={grid_info['radi_method']}.",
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
            f"DFT integration grid parity: PySCF default becke_scheme={grid_info['becke_scheme']} (not stratmann), prune={grid_info['prune']}, radi_method={grid_info['radi_method']}; grid_level=2 for opt/Hess/IRC (def2-SVP), grid_level=3 for SP/BSSE (def2-TZVP); IEF-PCM lebedev_order=17.",
            "Standard-state 1 atm -> 1 M compression uses exact ideal-gas RT*ln(RT/P) in compute_rrho_thermo: +1.8943 kcal/mol at 298.15 K (V_m=24.4654 L/mol) and +2.3626 kcal/mol at 353.15 K (V_m=28.9786 L/mol), correcting the Sprint #1 prose typo RT*ln(24.46)=+2.243 kcal/mol at 353.15 K.",
            "353.15 K eps=60.9 sensitivity keeps DF-B3LYP/def2-SVP(eps=78.4) RRHO thermal corrections and swaps electronic energies to DF-B3LYP/def2-TZVP(eps=60.9).",
            "Boys-Bernardi 3-body counterpoise BSSE on TS_R08_w1 is evaluated strictly in gas phase (zero PCM/gas mixing) with ghost atoms using identical basis/auxbasis/grid=3.",
            "TS_R11_strecker_uncat Sprint 3 CCSD(T)/cc-pVDZ T1 diagnostic = 0.024566 (>0.020 preferred, <=0.025 hard flag in locked_rubric.json) — DFT zwitterionic barrier carries multi-reference/method caveat.",
            "k_diff(T) = 7e9 * (T/298.15) M^-1 s^-1 (ignores water viscosity drop at 353.15 K, conservative floor); imag_freq_cm1 is explicitly null for all N_imag=0 stationary points.",
        ],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT_JSON.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, OUTPUT_JSON)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-wall-min", type=float, default=11.0)
    parser.add_argument("--r11-irc-budget-min", type=float, default=4.5)
    parser.add_argument("--skip-r11", action="store_true")
    parser.add_argument("--skip-r08", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    hard_deadline = t_start + float(args.max_wall_min) * 60.0
    EXP22_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    grid_info = _detect_pyscf_grid_info()
    std_state_check = _std_state_check()
    rrho_code_check = _verify_rrho_std_state_matches_code()
    _log_s2(
        f"=== exp22 Sprint #2 [SME-2] water_kinetics_physicist | max_wall={args.max_wall_min:.1f} min | "
        f"grid={grid_info['becke_scheme']}/{grid_info['prune']}/{grid_info['radi_method']} ==="
    )
    _log_s2(
        f"[Safdi std-state check] 298.15K={rrho_code_check['298.15K']['code_std_1atm_to_1M_kcal_mol']} "
        f"(ok={rrho_code_check['298.15K']['matches_exact']}) | "
        f"353.15K={rrho_code_check['353.15K']['code_std_1atm_to_1M_kcal_mol']} "
        f"(ok={rrho_code_check['353.15K']['matches_exact']})"
    )

    s3_mon_seeds = s1._load_s3_r08_monomer_seeds()
    mon_cache: Dict[str, Dict[str, Any]] = {}
    _load_cached_monomers(mon_cache)

    results: Dict[str, Any] = {}
    r08_bsse_standalone: Optional[Dict[str, Any]] = None
    r08_eps_standalone: Optional[Dict[str, Any]] = None

    # Carry forward cached BSSE / S1 standalone eps block without modifying S1 file
    if S1_OUTPUT_JSON.exists():
        with open(S1_OUTPUT_JSON, "r", encoding="utf-8") as f:
            s1_data = json.load(f)
        r08_bsse_standalone = s1_data.get("r08_w1_boys_bernardi_bsse_3body")
        r08_eps_standalone = s1_data.get("r08_w1_eps60p9_and_separated_kinetics")
    if OUTPUT_JSON.exists():
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            prev = json.load(f)
        results = prev.get("transition_states", {})
        if prev.get("r08_w1_boys_bernardi_bsse_3body") is not None:
            r08_bsse_standalone = prev.get("r08_w1_boys_bernardi_bsse_3body")
        if prev.get("r08_w1_eps60p9_and_separated_kinetics") is not None:
            r08_eps_standalone = prev.get("r08_w1_eps60p9_and_separated_kinetics")

    # Also ensure BSSE cache loaded directly if present
    bsse_pkl = EXP22_CKPT_DIR / "r08w1_bsse_cp.pkl"
    if r08_bsse_standalone is None and bsse_pkl.exists():
        with open(bsse_pkl, "rb") as f:
            r08_bsse_standalone = pickle.load(f)

    # ------------------------------------------------------------------
    # 1) TS_R11_strecker_uncat: resume GS2 minus, relax BOTH endpoints, SPs, Eckart
    # ------------------------------------------------------------------
    if not args.skip_r11:
        syms11, c11, q11, sp11 = s1.load_xyz_from_s3_json(s1.S3_R11_JSON, ts_key="TS_R11_strecker_uncat")
        ts11 = s1.verify_ts_saddle(
            "TS_R11_strecker_uncat", syms11, c11, q11, sp11,
            tighten_if_gt_eV_A=None, accept_max_f_eV_A=0.008,
        )
        r11_irc_dl = min(hard_deadline, t_start + float(args.r11_irc_budget_min) * 60.0)
        irc11 = s1.run_gs2_irc_bidirectional(
            "TS_R11_strecker_uncat", ts11, IRC_R11_JSON, IRC_R11_PKL,
            s_init_mw=0.35, s_min_mw=0.05, s_max_mw=0.45,
            max_steps_per_branch=35, max_micro=2, perp_tol_mw=0.0020,
            deadline_epoch=r11_irc_dl,
        )
        bp11 = irc11["branches"]["plus"]
        bm11 = irc11["branches"]["minus"]
        if bp11["status"] == "done" and bm11["status"] == "done":
            results["TS_R11_strecker_uncat"] = _finalize_reaction_s2(
                "TS_R11_strecker_uncat", "CH2O + HCN -> HOCH2CN",
                ts11, irc11, ["CH2O", "HCN"], ["HOCH2CN"],
                mon_cache, s3_mon_seeds, n_solvent_partners=0, partner_conc_M=0.1,
                report_0p1M_and_1M=True, run_bsse=False, reuse_hoch2cn_ep=True,
            )
        else:
            results["TS_R11_strecker_uncat"] = _partial_irc_record(
                "TS_R11_strecker_uncat", "CH2O + HCN -> HOCH2CN", ts11, irc11,
                f"GS2 IRC incomplete (plus={bp11['status']}, minus={bm11['status']}); resume from {IRC_R11_PKL.relative_to(REPO_ROOT)}.",
            )
        _save_s2_payload(results, mon_cache, r08_bsse_standalone, r08_eps_standalone, grid_info, std_state_check, rrho_code_check, t_start)

    # ------------------------------------------------------------------
    # 2) TS_R08_w1: TS Hessian verify + bidirectional GS2 IRC + finalize if done
    # ------------------------------------------------------------------
    if not args.skip_r08:
        rem_s = hard_deadline - time.time()
        _log_s2(f"[TS_R08_w1] remaining wall-clock budget = {rem_s:.1f}s ({rem_s / 60.0:.2f} min)")
        if rem_s > 60.0:
            syms08, c08, q08, sp08 = s1.load_xyz_from_s3_json(s1.S3_R08_JSON, ts_key=None)
            ts08 = s1.verify_ts_saddle(
                "TS_R08_w1", syms08, c08, q08, sp08,
                tighten_if_gt_eV_A=None, accept_max_f_eV_A=0.030,
            )
            rem_after_hess = hard_deadline - time.time()
            _log_s2(f"[TS_R08_w1] remaining after TS Hessian = {rem_after_hess:.1f}s ({rem_after_hess / 60.0:.2f} min)")
            if rem_after_hess > 25.0:
                irc08 = s1.run_gs2_irc_bidirectional(
                    "TS_R08_w1", ts08, IRC_R08_JSON, IRC_R08_PKL,
                    s_init_mw=0.25, s_min_mw=0.05, s_max_mw=0.40,
                    max_steps_per_branch=28, max_micro=2, perp_tol_mw=0.0025,
                    deadline_epoch=hard_deadline,
                )
                bp08 = irc08["branches"]["plus"]
                bm08 = irc08["branches"]["minus"]
                if bp08["status"] == "done" and bm08["status"] == "done" and (hard_deadline - time.time()) > 30.0:
                    results["TS_R08_w1"] = _finalize_reaction_s2(
                        "TS_R08_w1", "HCN + 2 H2O -> HN=CHOH + H2O",
                        ts08, irc08, ["HCN", "H2O", "H2O"], ["HN=CHOH", "H2O"],
                        mon_cache, s3_mon_seeds, n_solvent_partners=2, partner_conc_M=s1.BULK_WATER_M,
                        report_0p1M_and_1M=False, run_bsse=True, reuse_hoch2cn_ep=False,
                    )
                else:
                    results["TS_R08_w1"] = _partial_irc_record(
                        "TS_R08_w1", "HCN + 2 H2O -> HN=CHOH + H2O", ts08, irc08,
                        f"GS2 IRC paused/awaiting endpoint relaxation (plus={bp08['status']} {len(bp08['steps'])-1} st, minus={bm08['status']} {len(bm08['steps'])-1} st); resume from {IRC_R08_PKL.relative_to(REPO_ROOT)}.",
                    )
            else:
                results["TS_R08_w1"] = {
                    "id": "TS_R08_w1",
                    "equation": "HCN + 2 H2O -> HN=CHOH + H2O",
                    "n_atoms": len(syms08),
                    "charge": int(q08),
                    "spin": int(sp08),
                    "ts_verified": bool(ts08["ts_verified"]),
                    "ts_converged_tight_0p008": bool(ts08["max_force_eV_A"] <= 0.008),
                    "irc_verified": False,
                    "irc_verified_blocker": "TS_R08_w1 Hessian freshly verified and cached; wall-clock budget reached before GS2 IRC steps.",
                    "ts": _serialize_stationary_clean({k: v for k, v in ts08.items() if k != "_dm0"}),
                }
            _save_s2_payload(results, mon_cache, r08_bsse_standalone, r08_eps_standalone, grid_info, std_state_check, rrho_code_check, t_start)

    payload = _save_s2_payload(results, mon_cache, r08_bsse_standalone, r08_eps_standalone, grid_info, std_state_check, rrho_code_check, t_start)
    _log_s2(
        f"=== DONE exp22 Sprint #2 | wrote {OUTPUT_JSON.relative_to(REPO_ROOT)} | "
        f"irc_verified={payload['summary']['irc_verified']} | wall={payload['summary']['total_wall_s']:.1f}s ==="
    )


if __name__ == "__main__":
    main()
